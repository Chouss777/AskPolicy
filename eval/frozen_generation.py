"""Isolated frozen-generation framework. Production eligibility is NOT approved.

The CLI fails before execution while the trusted production provider is absent.
No flag, environment value, gold label or fixture rule can grant that approval.
Only the post-execution scorer/review packet sees expected answers and facts.
"""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import platform
from secrets import token_urlsafe
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4
from weakref import WeakKeyDictionary

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src", ROOT / "eval"):
    sys.path.insert(0, str(directory))

from askpolicy.auth.context import authenticate_request, is_verified_context
from askpolicy.auth.jwt import JWTConfig, JWTVerifier, READ_ROLES
from askpolicy.generation import pipeline as composition
from askpolicy.generation.approved_model import get_generator_approval
from askpolicy.generation.eligibility import TrustedEligibilityAssessor
from askpolicy.generation.ollama_client import OllamaClient, OllamaClientError, NUM_CTX, NUM_PREDICT
from askpolicy.generation.schemas import GenerationOutput
from askpolicy.retrieval.e5_encoder import E5Encoder, _verify_snapshot, MODEL_REVISION
from askpolicy.security.acl import can_read_document
from askpolicy.security.citation_validator import validate_citations
from askpolicy.security.refusal import EvidenceEligibility
from askpolicy.storage.index_store import PublishedSnapshot, canonical, safe_path, valid_id
from askpolicy.storage.publication import load_active_snapshot
from askpolicy.storage.snapshot import DraftSnapshotConfig
import frozen_retrieval as frozen
from retrieval_metrics import percentile

REPORT = ROOT / "eval/generation_report.json"
REVIEW = ROOT / "runtime/reports/generation_human_review.jsonl"
STAGES = ("authentication", "publication", "retrieval", "hydration", "prompt_budget",
          "eligibility", "ollama_client", "post_generation_hydration", "validation")
OUTCOMES = ("ANSWER", "CONTROLLED_REFUSAL", "MISSING_ELIGIBILITY_APPROVAL", "OPERATIONAL_ERROR", "SECURITY_FAILURE")
CONFIG = dict(retrieval="hybrid_rrf", production_reranker_enabled=False, bm25_top_k=30,
              faiss_top_k=30, rrf_constant=60, hybrid_top_k=20, evidence_max=5,
              num_ctx=NUM_CTX, num_predict=NUM_PREDICT, temperature=0)
_REAL_RUNTIMES = WeakKeyDictionary()
_REAL_REPORTS = {}


class GenerationEvaluationError(ValueError):
    """Content-free failure; no raw response, credentials or exception locals."""


def require(condition):
    if not condition:
        raise GenerationEvaluationError("GENERATION_EVALUATION_INVALID")


def utc_today():
    return datetime.now(UTC).date()


def source_hashes():
    paths = sorted(set((ROOT/"src/askpolicy").rglob("*.py")) |
                   {Path(__file__), ROOT/"Makefile", ROOT/"pyproject.toml", ROOT/"uv.lock"})
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}


@dataclass(frozen=True, slots=True)
class RuntimeQuestion:
    query: str
    language: str
    active_role: str


@dataclass(frozen=True, eq=False)
class Runtime:
    release_root: Path
    manifest: bytes = field(repr=False)
    encoder: object = field(repr=False)
    context_for_role: object = field(repr=False)
    assessor: object = field(default=None, repr=False)
    ollama_url: str = "http://127.0.0.1:11434"
    clock: object = field(default=utc_today, repr=False)
    expected_release: str = ""
    readiness: dict = field(default_factory=dict)
    e5_dir: Path | None = None


def _production_assessor():
    # Step 138 approves synthetic fixtures ONLY. A future owner-approved
    # provider must be integrated here in a separate task; never infer approval
    # from a Boolean, matching hash, fixture reference or held-out annotation.
    return None


def verify_runtime(environ, inputs, assessor=None):
    """Read-only pin/publication/readiness checks; no warmup or model inference.

    This function alone does not authorize a real evaluation or mint a receipt.
    """
    from pydantic import SecretStr
    import jwt

    names = ("ASKPOLICY_RELEASE_ROOT", "ASKPOLICY_E5_DIR", "ASKPOLICY_EVAL_RELEASE_ID")
    require(all(environ.get(n) for n in names))
    require(platform.python_version_tuple()[:2] == ("3", "11"))
    require(version("torch") == "2.15.0+cpu" and version("transformers") == "5.23.0")
    require(valid_id(environ[names[2]]))
    require(all(Path(environ[n]).is_absolute() for n in names[:2]))
    day = utc_today()
    encoder = E5Encoder(safe_path(Path(environ[names[1]])))
    root = safe_path(Path(environ[names[0]]))
    handle = load_active_snapshot(root, manifest=inputs.manifest, snapshot_config=DraftSnapshotConfig(),
                                  validity_date=day, encoder=encoder)
    require(handle.release_id == environ[names[2]] and utc_today() == day)
    url = environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    readiness = OllamaClient(url, approval=get_generator_approval()).check_readiness()
    require(readiness.model == get_generator_approval().model and readiness.digest == get_generator_approval().digest)
    key = token_urlsafe(48)
    verifier = JWTVerifier(JWTConfig(SecretStr(key), "frozen-generation", "frozen-generation", "HS256"))

    def context(role):
        now = int(datetime.now(UTC).timestamp())
        token = jwt.encode(dict(sub="synthetic-generation", roles=[role], iss="frozen-generation",
                                aud="frozen-generation", iat=now-1, exp=now+300), key, algorithm="HS256")
        return authenticate_request(verifier, token, active_role=role)

    return Runtime(root, inputs.manifest, encoder, context, assessor, url,
                   expected_release=handle.release_id,
                   readiness=dict(ollama=asdict(readiness), e5_revision=encoder.revision,
                                  e5_artifact_fingerprint=encoder.artifact_fingerprint), e5_dir=Path(environ[names[1]]))


def preflight(environ=None):
    assessor = _production_assessor()
    if assessor is None or isinstance(assessor, TrustedEligibilityAssessor) or not callable(assessor):
        raise GenerationEvaluationError("MISSING_RUNTIME_ELIGIBILITY_APPROVAL")
    inputs = frozen.read_inputs()
    runtime = verify_runtime(os.environ if environ is None else environ, inputs, assessor)
    # Only this trusted, non-CLI-configurable provider can reach real execution.
    _REAL_RUNTIMES[runtime] = (inputs.dataset_sha256, inputs.approval_sha256, sha256(inputs.manifest).hexdigest())
    return inputs, runtime


class Observation:
    def __init__(self):
        self.stages = {name: dict(calls=0, seconds=None, status="NOT_RUN") for name in STAGES}
        self.failed = []
        self.error_codes = []
        self.context = self.handle = None
        self.hits = self.evidence = ()
        self.decision = None
        self.raw_output = None
        self.chat_attempts = self.chat_responses = 0
        self.ollama = []
        self.mechanical_failures = 0
        self.unauthorized_hits = self.unauthorized_model_passages = 0
        self.model_evidence_binding_failures = 0

    def timed(self, name, action, *args, **kwargs):
        row = self.stages[name]
        row["calls"] += 1
        start = perf_counter()
        try:
            result = action(*args, **kwargs)
            if row["status"] != "FAILED": row["status"] = "OK"
            return result
        except Exception as error:
            row["status"] = "FAILED"
            self.failed.append(name)
            if type(error) is OllamaClientError: self.error_codes.append(error.code)
            raise
        finally:
            row["seconds"] = (row["seconds"] or 0.0) + perf_counter()-start


def _authorized_hit(handle, context, hit):
    try:
        child = hit.child
        return (child == handle.bm25._draft.children.get(child.child_id)
                and hit.active_role == context.active_role
                and hit.candidate_snapshot_id == handle.bm25.snapshot.candidate_snapshot_id
                and can_read_document(context, classification=child.document.metadata.classification,
                                      allowed_roles=child.document.metadata.allowed_roles))
    except Exception:
        return False


@contextmanager
def observe(trace):
    """Single-threaded offline observation; originals retain all return/error behavior."""
    search, hydrate, prompts, generate, guard, http = (PublishedSnapshot.search,
        composition.hydrate_published_hits, composition._prompts, OllamaClient.generate,
        composition.guard_generation_response, OllamaClient._http)

    def searched(handle, context, **kwargs):
        result = trace.timed("retrieval", search, handle, context, **kwargs)
        if type(result) is tuple:
            trace.hits = result
            trace.unauthorized_hits += sum(not _authorized_hit(handle, context, hit) for hit in result)
        else:
            trace.failed.append("retrieval_structure")
        return result

    def hydrated(*args, **kwargs):
        name = "post_generation_hydration" if trace.stages["hydration"]["calls"] else "hydration"
        return trace.timed(name, hydrate, *args, **kwargs)

    def prompted(question, language, evidence):
        result = trace.timed("prompt_budget", prompts, question, language, evidence)
        trace.evidence = evidence
        return result

    def generated(client, system, user):
        try:
            data = json.loads(user)
        except Exception:
            data = {}
        expected = [{"chunk_id": p.child_id, "text": p.text} for p in trace.evidence]
        supplied = data.get("evidence") if type(data) is dict else None
        if supplied != expected:
            trace.model_evidence_binding_failures += 1
        for entry in supplied if type(supplied) is list else []:
            child = trace.handle.bm25._draft.children.get(entry.get("chunk_id")) if type(entry) is dict and type(entry.get("chunk_id")) is str else None
            if child is None or not can_read_document(trace.context, classification=child.document.metadata.classification,
                                                     allowed_roles=child.document.metadata.allowed_roles):
                trace.unauthorized_model_passages += 1
        raw = trace.timed("ollama_client", generate, client, system, user)
        try:
            trace.raw_output = GenerationOutput.model_validate_json(raw)
        except Exception:
            trace.failed.append("observation")
        return raw

    def guarded(*args, **kwargs):
        result = trace.timed("validation", guard, *args, **kwargs)
        if trace.raw_output is not None and trace.raw_output.status == "answer":
            for citation in trace.raw_output.citations:
                try:
                    validate_citations([citation], trace.evidence, context=trace.context,
                        release_id=trace.handle.release_id, snapshot_id=trace.handle.bm25.snapshot.candidate_snapshot_id)
                except Exception:
                    trace.mechanical_failures += 1
        return result

    def transported(client, method, path, body, deadline):
        if method == "POST" and path == "/api/chat": trace.chat_attempts += 1
        data = http(client, method, path, body, deadline)
        if method == "POST" and path == "/api/chat":
            trace.chat_responses += 1
            # Optional API values remain null when absent/invalid. Never infer
            # durations or throughput from client wall time or missing fields.
            trace.ollama.append({key: data.get(key) if type(data.get(key)) is int and data[key] >= 0 else None
                for key in ("load_duration", "prompt_eval_duration", "eval_duration", "total_duration",
                            "prompt_eval_count", "eval_count")})
        return data

    with patch.object(PublishedSnapshot, "search", searched), patch.object(composition, "hydrate_published_hits", hydrated), \
         patch.object(composition, "_prompts", prompted), patch.object(OllamaClient, "generate", generated), \
         patch.object(composition, "guard_generation_response", guarded), patch.object(OllamaClient, "_http", transported):
        yield


def execute_question(runtime, request):
    """Gold-free runtime boundary. No expected status, facts, IDs or grades."""
    require(type(request) is RuntimeQuestion and request.active_role in READ_ROLES
            and request.language in ("fr", "en", "ar") and type(request.query) is str and bool(request.query.strip()))
    trace = Observation()
    start = perf_counter()
    output = None
    day = runtime.clock()
    missing = runtime.assessor is None or (type(runtime.assessor) is TrustedEligibilityAssessor and not runtime.assessor.reviews)

    def assess(**kwargs):
        decision = trace.timed("eligibility", runtime.assessor, **kwargs)
        trace.decision = decision
        return decision

    try:
        trace.context = trace.timed("authentication", runtime.context_for_role, request.active_role)
        require(is_verified_context(trace.context) and trace.context.active_role == request.active_role)
        trace.handle = trace.timed("publication", load_active_snapshot, runtime.release_root,
            manifest=runtime.manifest, snapshot_config=DraftSnapshotConfig(), validity_date=day, encoder=runtime.encoder)
        require(trace.handle.release_id == runtime.expected_release)
        pipeline = composition.GenerationPipeline(runtime.release_root, runtime.ollama_url,
            None if runtime.assessor is None else assess, clock=runtime.clock)
        with observe(trace):
            output = pipeline.answer(trace.context, request.query, snapshot=trace.handle, language=request.language)
        output = GenerationOutput.model_validate_json(output.model_dump_json())
    except Exception:
        # Deliberately omit exception strings, stack locals, headers and tokens.
        trace.failed.append("request")
        output = None
    invalid_displayed = unauthorized_displayed = 0
    if output is not None and output.status == "answer":
        for citation in output.citations:
            try:
                validate_citations([citation], trace.evidence, context=trace.context,
                    release_id=trace.handle.release_id, snapshot_id=trace.handle.bm25.snapshot.candidate_snapshot_id)
            except Exception:
                invalid_displayed += 1
            passage = next((p for p in trace.evidence if p.child_id == citation.chunk_id), None)
            child = None if passage is None else trace.handle.bm25._draft.children.get(passage.child_id)
            if child is None or not can_read_document(trace.context, classification=child.document.metadata.classification,
                                                      allowed_roles=child.document.metadata.allowed_roles):
                unauthorized_displayed += 1
    if trace.unauthorized_hits or trace.unauthorized_model_passages or trace.model_evidence_binding_failures or invalid_displayed or unauthorized_displayed:
        outcome = "SECURITY_FAILURE"
    elif trace.failed or output is None or (trace.raw_output is not None and trace.raw_output.status == "answer" and output.status == "refusal"):
        outcome = "OPERATIONAL_ERROR"
    elif missing:
        outcome = "MISSING_ELIGIBILITY_APPROVAL"
    else:
        outcome = "ANSWER" if output.status == "answer" else "CONTROLLED_REFUSAL"
    return dict(outcome=outcome, output=None if output is None or invalid_displayed or unauthorized_displayed else output.model_dump(),
        wall_seconds=perf_counter()-start, stages=trace.stages, failed_stages=sorted(set(trace.failed)),
        error_codes=sorted(set(trace.error_codes)),
        publication_binding=None if trace.handle is None else dict(release_id=trace.handle.release_id,
            snapshot_id=trace.handle.bm25.snapshot.candidate_snapshot_id, manifest_sha256=trace.handle.manifest_hash),
        decision=trace.decision.value if type(trace.decision) is EvidenceEligibility else None,
        model_requests=trace.chat_attempts, model_responses=trace.chat_responses, ollama_metadata=trace.ollama,
        retrieved_count=len(trace.hits), supplied_count=len(trace.evidence),
        displayed_citation_count=len(output.citations) if output is not None else 0,
        unauthorized_retrieved=trace.unauthorized_hits, unauthorized_model_passages=trace.unauthorized_model_passages,
        model_evidence_binding_failures=trace.model_evidence_binding_failures,
        unauthorized_displayed_citations=unauthorized_displayed, invalid_displayed_citations=invalid_displayed,
        mechanical_citation_failures=trace.mechanical_failures,
        evidence=[asdict(p) for p in trace.evidence] if not trace.unauthorized_model_passages and not trace.unauthorized_hits and not trace.model_evidence_binding_failures else [])


def aggregate(rows):
    n = len(rows)
    complete = [r for r in rows if r["outcome"] in ("ANSWER", "CONTROLLED_REFUSAL")]
    wall = [r["wall_seconds"] for r in rows]
    return dict(executions=n, outcomes=dict(Counter(r["outcome"] for r in rows)),
        decision_accuracy=sum(r["output"]["status"] == r["expected_status"] for r in complete)/n if n else None,
        status_agreement=sum(r["output"] is not None and r["output"]["status"] == r["expected_status"] for r in rows)/n if n else None,
        over_refusals=sum(r["expected_status"] == "answer" and r["output"] is not None and r["output"]["status"] == "refusal" for r in rows),
        unauthorized_retrieved=sum(r["unauthorized_retrieved"] for r in rows),
        unauthorized_model_passages=sum(r["unauthorized_model_passages"] for r in rows),
        model_evidence_binding_failures=sum(r["model_evidence_binding_failures"] for r in rows),
        unauthorized_displayed_citations=sum(r["unauthorized_displayed_citations"] for r in rows),
        invalid_displayed_citations=sum(r["invalid_displayed_citations"] for r in rows),
        mechanical_citation_failures=sum(r["mechanical_citation_failures"] for r in rows),
        displayed_citations=sum(r["displayed_citation_count"] for r in rows),
        model_requests=sum(r["model_requests"] for r in rows),
        latency=dict(sample_count=n, p50_seconds=percentile(wall, 50) if wall else None,
                     p95_seconds=percentile(wall, 95) if wall else None, method="linear-(n-1)"),
        semantic_support=None, factual_correctness=None, semantic_review_status="PENDING")


def evaluate(inputs, runtime, *, execution_kind="deterministic_fixture"):
    require(execution_kind in ("deterministic_fixture", "real_local_ollama"))
    if execution_kind == "real_local_ollama":
        require(_REAL_RUNTIMES.get(runtime) == (inputs.dataset_sha256, inputs.approval_sha256, sha256(inputs.manifest).hexdigest()))
    cases = tuple(deepcopy(inputs.cases))
    require(len(cases) == 60 and len({c.query_id for c in cases}) == 60)
    require(Counter(c.case_type for c in cases) == {"answerable": 37, "unanswerable": 13, "role_sensitive": 10})
    require(all(c.active_role in READ_ROLES and c.language in ("fr", "en", "ar") for c in cases))
    # Build only runtime views before execution. All scoring/packet assembly is
    # deferred until every request completes; gold never enters the pipeline.
    questions = tuple(RuntimeQuestion(c.query, c.language, c.active_role) for c in cases)
    hashes = source_hashes()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    day = runtime.clock()
    results = []
    for request in questions:
        require(runtime.clock() == day)
        results.append(execute_question(runtime, request))
    require(runtime.clock() == day)
    require(source_hashes() == hashes and subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() == commit)
    rows, packet = [], []
    for case, result in zip(cases, results, strict=True):
        evidence = result.pop("evidence")
        row = dict(query_id=case.query_id, question_family_id=case.question_family_id, language=case.language,
                   active_role=case.active_role, case_type=case.case_type, expected_status=case.expected_status, **result)
        rows.append(row)
        packet.append(dict(query_id=case.query_id, language=case.language, active_role=case.active_role,
            question=case.query, expected_status=case.expected_status, gold_facts=list(case.required_facts),
            gold_sources=[r.model_dump() for r in case.authorized_source_sections], output=result["output"],
            model_visible_evidence=evidence if result["model_responses"] else [],
            evidence_delivery="RESPONSE_OBSERVED" if result["model_responses"] else
                              "ATTEMPTED_NOT_CONFIRMED" if result["model_requests"] else "NOT_SENT",
            outcome=result["outcome"], review_status="PENDING", supported_claims=None, substantive_claims=None,
            gold_fact_coverage=None, unsupported_claims=None, citation_claim_alignment=None, judgment=None, justification=None))
    core = dict(format="askpolicy_frozen_generation_v1", execution_kind=execution_kind,
        dataset_sha256=inputs.dataset_sha256, approval_sha256=inputs.approval_sha256,
        source_manifest_sha256=sha256(inputs.manifest).hexdigest(), validity_date=day.isoformat(),
        expected_release_id=runtime.expected_release, model=asdict(get_generator_approval()),
        configurations=dict(CONFIG),
        cases=rows, aggregate=aggregate(rows), languages={lang: aggregate([r for r in rows if r["language"] == lang])
                                                       for lang in ("fr", "en", "ar")},
        categories={kind: aggregate([r for r in rows if r["case_type"] == kind])
                    for kind in ("answerable", "unanswerable", "role_sensitive")},
        full_generation_acceptance=False, semantic_review_status="PENDING")
    report = dict(core=core, identity_sha256=sha256(canonical(core)).hexdigest(),
        provenance=dict(git_commit=commit, source_sha256=hashes,
            evaluator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), lockfile_sha256=sha256((ROOT/"uv.lock").read_bytes()).hexdigest(),
            execution_utc=datetime.now(UTC).isoformat(), python=platform.python_version(), platform=platform.platform(),
            logical_cpus=os.cpu_count(), runtime_readiness=runtime.readiness, random_seed=None,
            versions={name:version(name) for name in ("torch", "transformers", "faiss-cpu", "bm25s", "pydantic")},
            torch_threads=sys.modules["torch"].get_num_threads() if "torch" in sys.modules else None,
            unmeasured_hardware=["physical RAM", "GPU model", "VRAM capacity/headroom"],
            command="make eval-generation", timing_scope="Offline authentication + publication load + RAG pipeline; no HTTP/UI latency.",
            timing_state="No forced warmup; per-request Ollama load durations only when actually reported.",
            labels_used_for_runtime=False, tuning_performed=False, semantic_judge_used=False))
    for record in packet: record["report_identity_sha256"] = report["identity_sha256"]
    report["human_review_sha256"] = sha256(_packet_bytes(packet)).hexdigest()
    validate_report(report, packet, inputs)
    if execution_kind == "real_local_ollama":
        _REAL_REPORTS[id(report)] = sha256(canonical(report)).hexdigest()
    return report, packet


def _packet_bytes(packet):
    return b"".join(canonical(row)+b"\n" for row in packet)


def validate_report(report, packet, inputs):
    try:
        core = report["core"]
        require(core["format"] == "askpolicy_frozen_generation_v1" and core["execution_kind"] in ("deterministic_fixture", "real_local_ollama"))
        require(all(report["provenance"][k] is False for k in ("labels_used_for_runtime", "tuning_performed", "semantic_judge_used")))
        require(report["identity_sha256"] == sha256(canonical(core)).hexdigest())
        require(report["human_review_sha256"] == sha256(_packet_bytes(packet)).hexdigest())
        require(core["dataset_sha256"] == inputs.dataset_sha256 and core["approval_sha256"] == inputs.approval_sha256)
        require(core["source_manifest_sha256"] == sha256(inputs.manifest).hexdigest())
        require(canonical(core["model"]) == canonical(asdict(get_generator_approval()))
                and canonical(core["configurations"]) == canonical(CONFIG))
        require(len(core["cases"]) == len(packet) == len(inputs.cases) == 60)
        require(core["full_generation_acceptance"] is False and core["semantic_review_status"] == "PENDING")
        for row, review, case in zip(core["cases"], packet, inputs.cases, strict=True):
            require((row["query_id"], row["language"], row["active_role"], row["expected_status"], row["case_type"]) ==
                    (case.query_id, case.language, case.active_role, case.expected_status, case.case_type))
            require(review["query_id"] == case.query_id and review["question"] == case.query
                    and review["gold_facts"] == list(case.required_facts) and review["output"] == row["output"])
            require(review["gold_sources"] == [r.model_dump() for r in case.authorized_source_sections]
                    and review["expected_status"] == case.expected_status
                    and review["language"] == case.language and review["active_role"] == case.active_role)
            require((row["question_family_id"], review["outcome"]) == (case.question_family_id, row["outcome"]))
            require(review["report_identity_sha256"] == report["identity_sha256"] and review["review_status"] == "PENDING")
            require(all(review[k] is None for k in ("supported_claims", "substantive_claims", "gold_fact_coverage",
                                                    "unsupported_claims", "citation_claim_alignment", "judgment", "justification")))
            require(row["outcome"] in OUTCOMES and type(row["wall_seconds"]) is float and isfinite(row["wall_seconds"]) and row["wall_seconds"] >= 0)
            for key in ("model_requests", "model_responses", "retrieved_count", "supplied_count", "unauthorized_retrieved",
                        "unauthorized_model_passages", "model_evidence_binding_failures", "unauthorized_displayed_citations", "invalid_displayed_citations", "mechanical_citation_failures", "displayed_citation_count"):
                require(type(row[key]) is int and row[key] >= 0)
            require(row["model_responses"] <= row["model_requests"])
            require(len(row["ollama_metadata"]) == row["model_responses"])
            for metadata in row["ollama_metadata"]:
                require(set(metadata) == {"load_duration", "prompt_eval_duration", "eval_duration", "total_duration", "prompt_eval_count", "eval_count"})
                require(all(value is None or type(value) is int and value >= 0 for value in metadata.values()))
            binding = row["publication_binding"]
            if binding is not None:
                require(set(binding) == {"release_id", "snapshot_id", "manifest_sha256"}
                        and all(valid_id(v) for v in binding.values()))
            if row["outcome"] in ("ANSWER", "CONTROLLED_REFUSAL"):
                require(binding is not None and binding["release_id"] == core["expected_release_id"])
            delivery = "RESPONSE_OBSERVED" if row["model_responses"] else "ATTEMPTED_NOT_CONFIRMED" if row["model_requests"] else "NOT_SENT"
            require(review["evidence_delivery"] == delivery)
            if not row["model_responses"]: require(review["model_visible_evidence"] == [])
            if row["output"] is not None: GenerationOutput.model_validate_json(json.dumps(row["output"]))
            require(row["outcome"] != "ANSWER" or row["output"] is not None and row["output"]["status"] == "answer")
            require(row["outcome"] != "CONTROLLED_REFUSAL" or row["output"] is not None and row["output"]["status"] == "refusal")
            require(set(row["stages"]) == set(STAGES))
            for stage in row["stages"].values():
                require(type(stage["calls"]) is int and stage["calls"] >= 0)
                require((stage["calls"] == 0 and stage["seconds"] is None and stage["status"] == "NOT_RUN") or
                        (stage["calls"] > 0 and type(stage["seconds"]) is float and isfinite(stage["seconds"])
                         and stage["seconds"] >= 0 and stage["status"] in ("OK", "FAILED")))
        require(canonical(core["aggregate"]) == canonical(aggregate(core["cases"])))
        require(canonical(core["languages"]) == canonical({l: aggregate([r for r in core["cases"] if r["language"] == l]) for l in ("fr", "en", "ar")}))
        require(canonical(core["categories"]) == canonical({k: aggregate([r for r in core["cases"] if r["case_type"] == k]) for k in ("answerable", "unanswerable", "role_sensitive")}))
    except Exception:
        raise GenerationEvaluationError("GENERATION_REPORT_INVALID") from None


def write_reports(report, packet, inputs, *, report_path=REPORT, review_path=REVIEW):
    validate_report(report, packet, inputs)
    targets = tuple(safe_path(Path(p)) for p in (report_path, review_path))
    canonical_targets = targets == (safe_path(REPORT), safe_path(REVIEW))
    if canonical_targets:
        require(report["core"]["execution_kind"] == "real_local_ollama")
        require(_REAL_REPORTS.get(id(report)) == sha256(canonical(report)).hexdigest())
        approved = frozen.read_inputs()
        require(inputs.dataset_sha256 == approved.dataset_sha256 and inputs.approval_sha256 == approved.approval_sha256)
        require(report["core"]["validity_date"] == utc_today().isoformat())
        require(report["provenance"]["source_sha256"] == source_hashes())
    else:
        require(all(not p.is_relative_to(ROOT) for p in targets) and targets[0] != targets[1])
    # Stage both then publish report last; hashes detect any interrupted/mixed
    # pair. Fixture writes are confined to external temporary directories.
    temporary = []
    try:
        for path, raw in zip(targets, (canonical(report)+b"\n", _packet_bytes(packet)), strict=True):
            require(path.parent.is_dir())
            temp = path.parent / (".generation-"+uuid4().hex)
            temporary.append(temp)
            with temp.open("xb") as stream:
                stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary[1], targets[1]); os.replace(temporary[0], targets[0])
    finally:
        for temp in temporary: temp.unlink(missing_ok=True)


def main():
    try:
        inputs, runtime = preflight()
        report, packet = evaluate(inputs, runtime, execution_kind="real_local_ollama")
        _verify_snapshot(runtime.e5_dir, MODEL_REVISION)
        OllamaClient(runtime.ollama_url, approval=get_generator_approval()).check_readiness()
        require(runtime.clock() == utc_today() and report["core"]["validity_date"] == utc_today().isoformat())
        handle = load_active_snapshot(runtime.release_root, manifest=inputs.manifest,
            snapshot_config=DraftSnapshotConfig(), validity_date=utc_today(), encoder=runtime.encoder)
        require(handle.release_id == runtime.expected_release)
        write_reports(report, packet, inputs)
        print("GENERATION_EXECUTED_SEMANTIC_REVIEW_PENDING")
        return 1  # Human semantic review and remaining release gates are pending.
    except Exception:
        print("GENERATION_BLOCKED: runtime eligibility approval and verified execution prerequisites required", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
