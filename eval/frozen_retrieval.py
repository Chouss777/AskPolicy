"""Pinned, offline frozen retrieval ablation; never a production retrieval path.

Run `make eval-retrieval` with ASKPOLICY_RELEASE_ROOT, ASKPOLICY_E5_DIR,
ASKPOLICY_RERANKER_DIR and ASKPOLICY_EVAL_RELEASE_ID configured. Only an existing
publication valid on the actual UTC execution date is accepted. Nothing builds,
publishes, downloads, tunes or activates indexes/models. Gold is never encoded.
Synthetic fixture reports cannot be written to the contracted eval/report.json.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import platform
from secrets import token_urlsafe
import socket
import sqlite3
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from askpolicy.auth.context import authenticate_request
from askpolicy.auth.jwt import JWTConfig, JWTVerifier
from askpolicy.ingestion.chunking import extract_policy_chunks
from askpolicy.retrieval import e5_encoder, cross_encoder, role_bm25, role_faiss, hybrid
from askpolicy.retrieval.bm25_smoke import _read_cases
from askpolicy.retrieval.evidence_hydration import _verified_bytes
from askpolicy.retrieval.offline_reranking import rerank_published_hits, OfflineRerankError, _check_encoder
from askpolicy.security.index_selection import select_role_index
from askpolicy.storage.index_store import PublishedSnapshot, canonical, valid_id, safe_path
from askpolicy.storage.publication import load_active_snapshot
from askpolicy.storage.snapshot import DraftSnapshotConfig
from askpolicy.storage.eligibility import select_policy_versions
import dev_retrieval_diagnostic as base
from dev_four_way_diagnostic import _row, _ranking, _timing as _development_timing, MODES
from retrieval_metrics import macro_metrics, section_metrics

DATASET = Path("eval/datasets/held_out.jsonl")
APPROVAL = Path("eval/datasets/held_out_annotation_approval.json")
REPORT = Path("eval/report.json")
DATASET_SHA = "b07253830661a939a0c0c24e4bb289a0d3f155e806a57a26212135fb5b7e9a00"
APPROVAL_SHA = "f4edc3942d6a0fa38d377d4b633010969ee1bd9f1a8f86e2f2a21d4c54c8ec45"
DEV_SHA = "d3280f8570ca81f2f1b2c300e9e2c1385a1d5113f07d7f42d1f286331551dc5b"
KINDS = ("deterministic_fixture", "real_cpu_float32")
CONFIG = dict(bm25_top_k=30, faiss_top_k=30, rrf_constant=60, hybrid_top_k=20,
              rerank_top_k=20, joint_token_limit=512, overflow="reject_entire_request",
              rerank_order=["raw_logit_descending", "child_id_ascending"])


class EvaluationError(ValueError):
    """Stable content-free error; never attach raw exceptions to reports/logs."""


@dataclass(frozen=True)
class Inputs:
    cases: tuple
    gold: dict
    dataset_sha256: str
    approval_sha256: str
    manifest: bytes


def _require(condition):
    if not condition:
        raise EvaluationError("FROZEN_EVALUATION_INVALID")


def utc_today():
    return datetime.now(UTC).date()


def read_inputs(repository_root=ROOT):
    """Verify fixed hashes/source bytes without relaxing any development reader."""
    try:
        root = Path(repository_root)
        raw, approval_raw = (root / DATASET).read_bytes(), (root / APPROVAL).read_bytes()
        _require(sha256(raw).hexdigest() == DATASET_SHA and sha256(approval_raw).hexdigest() == APPROVAL_SHA)
        _require(raw.endswith(b"\n") and b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf"))
        approval = json.loads(approval_raw)
        cases = tuple(_read_cases(raw))  # Shared strict schema, not dev.read_cases.
        _require(len(cases) == 60 and [c.query_id for c in cases] == [f"heldout-candidate-{n:03}" for n in range(1, 61)])
        _require(Counter(c.case_type for c in cases) == {"answerable": 37, "unanswerable": 13, "role_sensitive": 10})
        _require(approval["status"] == "FROZEN" and approval["canonical_dataset_sha256"] == DATASET_SHA)
        devraw = (root / base.DATASET_PATH).read_bytes()
        _require(sha256(devraw).hexdigest() == DEV_SHA)
        dev = base.read_cases(devraw)
        _require(not {c.question_family_id for c in cases} & {c.question_family_id for c in dev})
        manifest = (root / "data/corpus_manifest.yaml").read_bytes()
        _require(sha256(manifest).hexdigest() == approval["source_manifest_sha256"])
        sections = {}
        for entry in approval["source_inventory"]:
            path = safe_path(root / entry["source_path"])
            _require(path.is_relative_to(root.resolve()))
            source = path.read_bytes()
            _require(sha256(source).hexdigest() == entry["sha256"])
            extracted = extract_policy_chunks(source.decode("utf-8"), source_path=entry["source_path"])
            _require(extracted.metadata.model_dump(mode="json") == entry["metadata"])
            for parent in extracted.parents:
                sections[(parent.document_id, parent.heading)] = parent.parent_id
        gold = {c.query_id: {(r.document_id, sections[(r.document_id, r.section_heading)]): r.relevance_grade
                             for r in c.authorized_source_sections} for c in cases}
        _require(sum(bool(g) for g in gold.values()) == 42)
        return Inputs(cases, gold, DATASET_SHA, APPROVAL_SHA, manifest)
    except Exception:
        pass
    raise EvaluationError("FROZEN_INPUTS_INVALID") from None


def _aggregate(rows):
    positives = sum(bool(r["gold_sections"]) for r in rows)
    failed = sum(r["status"] != "OK" for r in rows)
    return dict(executions=len(rows), positive_count=positives, failed_count=failed,
                metrics=None if any(r["status"] != "OK" and r["gold_sections"] for r in rows)
                else macro_metrics([r["metrics"] for r in rows]),
                returned_hit_count=sum(len(r["ranking"]) for r in rows),
                unauthorized_hit_count=0, violating_query_count=0,
                unauthorized_retrieval_rate=0.0 if any(r["ranking"] for r in rows) else None)


def _timing(rows):
    result = _development_timing(rows)
    result["interpretation"] = "Frozen offline retrieval samples; not application or generation latency"
    return result


def _models():
    return dict(e5=dict(model_id=e5_encoder.MODEL_ID, revision=e5_encoder.MODEL_REVISION,
                        artifact_fingerprint=e5_encoder.ARTIFACT_FINGERPRINT),
                cross_encoder=dict(model_id=cross_encoder.MODEL_ID, revision=cross_encoder.MODEL_REVISION,
                                   artifact_fingerprint=cross_encoder.ARTIFACT_FINGERPRINT))


def _verify_handle(handle, root, inputs, contexts, day):
    _require(type(handle) is PublishedSnapshot and handle.status == "PUBLISHED")
    _require(valid_id(handle.release_id) and valid_id(handle.manifest_hash))
    role_faiss._check_encoder(handle.faiss._encoder)
    lexical_config = role_bm25.RoleBM25Configuration(version("bm25s"), version("numpy"))
    _require(all(i.metadata.configuration == lexical_config for i in handle.bm25.indexes))
    _require(all(i.metadata.configuration == role_faiss.DenseConfiguration() for i in handle.faiss.indexes))
    checked_roles = set()
    for c in inputs.cases:
        context = contexts[c.query_id]
        _require(select_role_index(context).role == c.active_role)
        if c.active_role not in checked_roles:
            hybrid._gate(handle.bm25, handle.faiss, context, handle.bm25.snapshot.candidate_snapshot_id, day)
            checked_roles.add(c.active_role)
    image_bytes = _verified_bytes(handle, root)
    # Check every artifact, not just the SQLite image, even for fixture handles.
    directory = safe_path(Path(root) / "releases" / handle.release_id)
    publication = json.loads((directory / "manifest.json").read_bytes())
    for name, relative in publication["artifact_paths"].items():
        _require(sha256(safe_path(directory / relative).read_bytes()).hexdigest() == publication["artifacts"][name])
    with closing(sqlite3.connect(":memory:")) as image:
        image.deserialize(image_bytes)
        actual_gold = base._gold(image, inputs.cases, handle.bm25, contexts)
    _require(actual_gold == inputs.gold)
    from askpolicy.storage.snapshot import _manifest_documents, _digest
    documents = _manifest_documents(inputs.manifest)
    fingerprint = _digest("manifest/v1", {"documents": [
        {"source_path": d.source_path, "content_sha256": d.content_sha256, **d.metadata}
        for d in documents.values()]})
    _require(fingerprint == handle.bm25.snapshot.source_manifest_hash)


def _checked_ranking(hits, case, context, handle, mode):
    role = select_role_index(context).role
    lexical = next(i for i in handle.bm25.indexes if i.metadata.role == role)
    dense = next(i for i in handle.faiss.indexes if i.metadata.role == role)
    if mode.startswith("hybrid"):
        _require(all(h.active_role == context.active_role for h in hits))
    rows = _ranking(hits, case, context, handle, mode)
    for hit in hits:
        child = hit.child
        _require(child == handle.faiss._draft.children.get(child.child_id))
        _require(child.child_id in lexical.metadata.indexed_child_ids and child.child_id in dense.metadata.indexed_child_ids)
        if mode == "hybrid_rerank":
            _require(hit.release_id == handle.release_id and 0 < hit.token_count <= 512)
    return rows


def evaluate(handle, *, release_root, inputs, context_for_role, encoder,
             validity_date, execution_kind):
    """Run fixed modes sequentially; caller owns verified publication loading."""
    try:
        _require(type(validity_date) is date and execution_kind in KINDS)
        if execution_kind == "real_cpu_float32":
            _require(validity_date == utc_today())
        _require(len(inputs.cases) == 60 and set(inputs.gold) == {c.query_id for c in inputs.cases})
        _check_encoder(encoder)
        contexts = {c.query_id: context_for_role(c.active_role) for c in inputs.cases}
        _verify_handle(handle, release_root, inputs, contexts, validity_date)
        # Synthetic warmups; no gold facts or expected answers enter a model.
        tick = perf_counter()
        handle.faiss._encoder.encode_queries(["synthetic benchmark warmup"])
        encoder.score_pairs([("synthetic warmup", "synthetic passage")])
        warmup_seconds = perf_counter() - tick
        rows = {m: [] for m in MODES}
        times = {m: [] for m in MODES}
        snapshot = handle.bm25.snapshot.candidate_snapshot_id
        for case in inputs.cases:
            if execution_kind == "real_cpu_float32":
                _require(utc_today() == validity_date)
            context = contexts[case.query_id]
            for mode, search, bundle in (("bm25", role_bm25.search_role_bm25, handle.bm25),
                                         ("faiss", role_faiss.search_role_faiss, handle.faiss)):
                tick = perf_counter()
                hits = search(bundle, context, query=case.query, expected_snapshot_id=snapshot, validity_date=validity_date)
                seconds = perf_counter() - tick
                rows[mode].append(_row(case, _checked_ranking(hits, case, context, handle, mode), inputs.gold[case.query_id]))
                times[mode].append(dict(query_id=case.query_id, seconds=seconds))
            tick = perf_counter()
            candidates = handle.search(context, query=case.query, validity_date=validity_date)
            hybrid_seconds = perf_counter() - tick
            # Validate all candidates BEFORE any passage reaches the reranker.
            ranking = _checked_ranking(candidates, case, context, handle, "hybrid")
            rows["hybrid"].append(_row(case, ranking, inputs.gold[case.query_id]))
            times["hybrid"].append(dict(query_id=case.query_id, seconds=hybrid_seconds))
            stages = None
            try:
                reranked = rerank_published_hits(handle, context, case.query, candidates,
                    release_root=release_root, validity_date=validity_date, encoder=encoder)
                ranked = _checked_ranking(reranked.hits, case, context, handle, "hybrid_rerank")
                _require({h.child.child_id for h in candidates} == {r["child_id"] for r in ranked})
                row = _row(case, ranked, inputs.gold[case.query_id])
                stages = asdict(reranked.timings)
            except OfflineRerankError as error:
                if error.code != "TOKEN_LIMIT":
                    raise
                row = _row(case, [], inputs.gold[case.query_id], "FAILED_TOKEN_LIMIT")
            times["hybrid_rerank"].append(dict(query_id=case.query_id, seconds=perf_counter()-tick, stages=stages))
            rows["hybrid_rerank"].append(row)
        _verify_handle(handle, release_root, inputs, contexts, validity_date)
        if execution_kind == "real_cpu_float32":
            _require(utc_today() == validity_date)
        modes = {}
        languages = sorted({c.language for c in inputs.cases})
        for mode in MODES:
            modes[mode] = dict(cases=rows[mode], aggregate=_aggregate(rows[mode]),
                languages={lang: _aggregate([r for r in rows[mode] if r["language"] == lang]) for lang in languages},
                role_pairs=base._role_pairs(inputs.cases, inputs.gold, rows[mode]))
        core = dict(format="askpolicy_frozen_retrieval_v1", execution_kind=execution_kind,
            dataset_sha256=inputs.dataset_sha256, approval_sha256=inputs.approval_sha256,
            source_manifest_sha256=sha256(inputs.manifest).hexdigest(),
            release_id=handle.release_id, snapshot_id=snapshot, publication_manifest_sha256=handle.manifest_hash,
            validity_date=validity_date.isoformat(), configurations=deepcopy(CONFIG), models=_models(),
            evaluated_count=60, mode_order=list(MODES), production_reranker_enabled=False,
            full_ablation_complete=execution_kind == "real_cpu_float32" and all(r["status"] == "OK" for rs in rows.values() for r in rs),
            modes=modes)
        report = dict(deterministic=core, identity_sha256=sha256(canonical(core)).hexdigest(),
            measurements=dict(hardware=base.hardware(), warmup_seconds=warmup_seconds,
                modes={m: _timing(times[m]) for m in MODES},
                language_timings={m: {lang: _timing([t for t, c in zip(times[m], inputs.cases, strict=True)
                    if c.language == lang]) for lang in languages} for m in MODES},
                api_overhead_measured=False, scope="Offline retrieval; no generation, semantic support or refusal-accuracy measurement."))
        validate_report(report, inputs)
        return report
    except Exception:
        pass
    raise EvaluationError("FROZEN_EVALUATION_FAILED") from None


def validate_report(report, inputs):
    """Recompute row, aggregate and language metrics against trusted gold."""
    try:
        _require(set(report) == {"deterministic", "identity_sha256", "measurements"})
        core, measured = report["deterministic"], report["measurements"]
        expected_keys = set("format execution_kind dataset_sha256 approval_sha256 source_manifest_sha256 release_id snapshot_id publication_manifest_sha256 validity_date configurations models evaluated_count mode_order production_reranker_enabled full_ablation_complete modes".split())
        _require(set(core) == expected_keys and core["format"] == "askpolicy_frozen_retrieval_v1")
        _require(core["execution_kind"] in KINDS and core["evaluated_count"] == 60)
        _require(core["dataset_sha256"] == inputs.dataset_sha256 and core["approval_sha256"] == inputs.approval_sha256)
        _require(core["source_manifest_sha256"] == sha256(inputs.manifest).hexdigest())
        _require(all(valid_id(core[k]) for k in ("release_id", "snapshot_id", "publication_manifest_sha256")))
        day = date.fromisoformat(core["validity_date"])
        # A self-consistent metric/hash forgery must not invent source identity
        # or authorization. Reconstruct the frozen source catalog independently.
        from askpolicy.storage.snapshot import _manifest_documents
        source_catalog, metadata = {}, []
        for document in _manifest_documents(inputs.manifest).values():
            source = safe_path(ROOT / document.source_path).read_bytes()
            _require(sha256(source).hexdigest() == document.content_sha256)
            extracted = extract_policy_chunks(source.decode("utf-8"), source_path=document.source_path)
            metadata.append(extracted.metadata)
            source_catalog.update({c.child_id: c for c in extracted.children})
        eligible = set(select_policy_versions(metadata, validity_date=day).eligible_document_ids)
        _require(core["configurations"] == CONFIG and core["models"] == _models())
        _require(core["production_reranker_enabled"] is False and core["mode_order"] == list(MODES))
        _require(set(core["modes"]) == set(MODES) and set(measured["modes"]) == set(MODES))
        _require(set(measured) - {"provenance"} == {"hardware", "warmup_seconds", "modes", "language_timings", "api_overhead_measured", "scope"})
        _require(measured["api_overhead_measured"] is False)
        _require(measured["scope"] == "Offline retrieval; no generation, semantic support or refusal-accuracy measurement.")
        _require(set(measured["hardware"]) == {"os", "machine", "processor", "logical_cpus", "python", "torch_threads", "versions"})
        _require(set(measured["hardware"]["versions"]) == {"bm25s", "faiss-cpu", "torch", "transformers", "numpy"})
        if "provenance" in measured:
            provenance = measured["provenance"]
            _require(set(provenance) == set("git_commit lockfile_sha256 evaluator_sha256 evaluation_utc command models network_requests dtype device torch_threads random_seed generator_used selection_or_tuning_performed order".split()))
            _require(type(provenance["git_commit"]) is str and len(provenance["git_commit"]) == 40
                     and all(c in "0123456789abcdef" for c in provenance["git_commit"]))
            _require(valid_id(provenance["lockfile_sha256"]) and valid_id(provenance["evaluator_sha256"]))
            _require(datetime.fromisoformat(provenance["evaluation_utc"]).utcoffset().total_seconds() == 0)
            _require(provenance["command"] == "make eval-retrieval" and provenance["models"] == _models())
            _require(provenance["network_requests"] == 0 and provenance["dtype"] == "float32"
                     and provenance["device"] == "cpu" and provenance["torch_threads"] == 4)
            _require(provenance["random_seed"] is None and provenance["generator_used"] is False
                     and provenance["selection_or_tuning_performed"] is False)
            _require(provenance["order"] == "fixed query order; BM25, FAISS, Hybrid, then identical Hybrid candidates reranked")
        _require(type(measured["warmup_seconds"]) is float and isfinite(measured["warmup_seconds"]) and measured["warmup_seconds"] >= 0)
        all_ok = True
        for mode in MODES:
            data = core["modes"][mode]
            _require(set(data) == {"cases", "aggregate", "languages", "role_pairs"} and len(data["cases"]) == 60)
            for case, row in zip(inputs.cases, data["cases"], strict=True):
                _require(set(row) == set("query_id question_family_id active_role language case_type gold_sections gold_ranks status failure_code metrics exclusion_reason ranking unauthorized_hit_count".split()))
                for field in ("query_id", "question_family_id", "active_role", "language", "case_type"):
                    _require(row[field] == getattr(case, field))
                gold = inputs.gold[case.query_id]
                _require(row["gold_sections"] == [dict(document_id=d, parent_id=p, relevance_grade=g) for (d,p),g in sorted(gold.items())])
                _require(row["status"] in ("OK", "FAILED_TOKEN_LIMIT"))
                if row["status"] != "OK":
                    _require(mode == "hybrid_rerank" and row["ranking"] == [] and row["metrics"] is None)
                    all_ok = False
                ranking = row["ranking"]
                _require(len(ranking) <= (20 if mode.startswith("hybrid") else 30))
                _require(len({r["child_id"] for r in ranking}) == len(ranking))
                for n, r in enumerate(ranking, 1):
                    _require(set(r) == {"rank", "child_id", "document_id", "parent_id", "raw_score", "token_count"})
                    _require(r["rank"] == n and type(r["raw_score"]) is float and isfinite(r["raw_score"]))
                    child = source_catalog[r["child_id"]]
                    _require(child.document_id == r["document_id"] and child.parent_id == r["parent_id"])
                    _require(child.document_id in eligible and case.active_role in child.allowed_roles
                             and child.classification in ("PUBLIC", "INTERNAL", "RESTRICTED"))
                    _require(r["token_count"] is None if mode != "hybrid_rerank" else
                             type(r["token_count"]) is int and 0 < r["token_count"] <= 512)
                sections = [(r["document_id"], r["parent_id"]) for r in ranking]
                expected = section_metrics(sections, gold) if row["status"] == "OK" else None
                _require(row["metrics"] == expected and row["unauthorized_hit_count"] == 0)
                expected_ranks = [dict(document_id=d, parent_id=p, first_child_rank=next((i for i,s in enumerate(sections,1) if s == (d,p)), None)) for d,p in sorted(gold)]
                _require(row["gold_ranks"] == expected_ranks)
                _require(row["failure_code"] == (None if row["status"] == "OK" else "TOKEN_LIMIT"))
                _require(row["exclusion_reason"] == ("TOKEN_LIMIT" if row["status"] != "OK" else None if gold else "NO_POSITIVE_GOLD"))
            _require(data["aggregate"] == _aggregate(data["cases"]))
            _require(data["languages"] == {lang: _aggregate([r for r in data["cases"] if r["language"] == lang]) for lang in sorted({c.language for c in inputs.cases})})
            _require(data["role_pairs"] == base._role_pairs(inputs.cases, inputs.gold, data["cases"]))
            timing = measured["modes"][mode]
            samples = timing["per_case_seconds"]
            _require([r["query_id"] for r in samples] == [c.query_id for c in inputs.cases])
            for sample in samples:
                _require(set(sample) == ({"query_id", "seconds", "stages"} if mode == "hybrid_rerank" else {"query_id", "seconds"}))
                _require(type(sample["seconds"]) is float and isfinite(sample["seconds"]) and sample["seconds"] >= 0)
                if mode == "hybrid_rerank" and sample["stages"] is not None:
                    _require(set(sample["stages"]) == {"hydration_seconds", "token_validation_seconds", "scoring_seconds", "ranking_seconds", "total_seconds"})
                    _require(all(type(v) is float and isfinite(v) and v >= 0 for v in sample["stages"].values()))
            _require(timing == _timing(samples))
            _require(measured["language_timings"][mode] == {lang: _timing([sample for sample, c in zip(samples, inputs.cases, strict=True)
                if c.language == lang]) for lang in sorted({c.language for c in inputs.cases})})
        original = core["modes"]["hybrid"]["cases"]
        reranked = core["modes"]["hybrid_rerank"]["cases"]
        for before, after in zip(original, reranked, strict=True):
            if after["status"] == "OK":
                _require({r["child_id"] for r in before["ranking"]} == {r["child_id"] for r in after["ranking"]})
                _require(after["ranking"] == sorted(after["ranking"], key=lambda r: (-r["raw_score"], r["child_id"])))
        _require(core["full_ablation_complete"] is (all_ok and core["execution_kind"] == "real_cpu_float32"))
        _require(report["identity_sha256"] == sha256(canonical(core)).hexdigest())
    except Exception:
        raise EvaluationError("FROZEN_REPORT_INVALID") from None


def write_report(report, inputs, *, output_path=None):
    """Atomic replace after validation. Test reports can target external temp only."""
    validate_report(report, inputs)
    target = safe_path(ROOT / REPORT if output_path is None else output_path)
    if target == safe_path(ROOT / REPORT):
        approved = read_inputs()
        _require(report["deterministic"]["execution_kind"] == "real_cpu_float32")
        _require(inputs.dataset_sha256 == approved.dataset_sha256)
        validate_report(report, approved)
        _require(report["deterministic"]["validity_date"] == utc_today().isoformat())
        _require("provenance" in report["measurements"])
    else:
        _require(not target.is_relative_to(ROOT))
    temporary = target.parent / (".ablation-" + uuid4().hex)
    try:
        with temporary.open("xb") as stream:
            stream.write(canonical(report) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def preflight(environ=None):
    """Read-only runtime loading; verifies all prerequisites before warmups."""
    env = os.environ if environ is None else environ
    names = ("ASKPOLICY_RELEASE_ROOT", "ASKPOLICY_E5_DIR", "ASKPOLICY_RERANKER_DIR", "ASKPOLICY_EVAL_RELEASE_ID")
    missing = [name for name in names if not env.get(name)]
    if missing:
        raise EvaluationError("MISSING_CONFIGURATION: " + ", ".join(missing))
    try:
        _require(platform.python_version_tuple()[:2] == ("3", "11"))
        _require(version("torch") == "2.15.0+cpu" and version("transformers") == "5.23.0")
        _require(valid_id(env[names[3]]))
        for name in names[:3]:
            _require(Path(env[name]).is_absolute())
        inputs = read_inputs()
        day = utc_today()
        e5 = e5_encoder.E5Encoder(safe_path(env[names[1]]))
        cross = cross_encoder.CrossEncoder(safe_path(env[names[2]]))
        _check_encoder(cross)
        root = safe_path(env[names[0]])
        handle = load_active_snapshot(root, manifest=inputs.manifest,
            snapshot_config=DraftSnapshotConfig(), validity_date=day, encoder=e5)
        _require(handle.release_id == env[names[3]] and utc_today() == day)
        return inputs, root, handle, cross, day
    except Exception:
        pass
    raise EvaluationError("RUNTIME_PREREQUISITES_BLOCKED") from None


def _deny_network(*args, **kwargs):
    raise EvaluationError("NETWORK_FORBIDDEN")


def main():
    # No remote fallback, even if a library ignores its local_files_only flag.
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        import torch
        import jwt
        from pydantic import SecretStr
        torch.set_num_threads(4)
        with patch.object(socket.socket, "connect", _deny_network), patch.object(socket.socket, "connect_ex", _deny_network), patch.object(socket, "getaddrinfo", _deny_network):
            inputs, root, handle, cross, day = preflight()
            key = token_urlsafe(48)
            verifier = JWTVerifier(JWTConfig(SecretStr(key), "offline-ablation", "offline-ablation", "HS256"))
            now = int(datetime.now(UTC).timestamp())
            def context(role):
                token = jwt.encode(dict(sub="synthetic-ablation", iss="offline-ablation", aud="offline-ablation", iat=now-30, exp=now+3600, roles=[role]), key, algorithm="HS256")
                return authenticate_request(verifier, token, active_role=role)
            report = evaluate(handle, release_root=root, inputs=inputs, context_for_role=context,
                              encoder=cross, validity_date=day, execution_kind="real_cpu_float32")
            e5_encoder._verify_snapshot(Path(os.environ["ASKPOLICY_E5_DIR"]), e5_encoder.MODEL_REVISION)
            cross_encoder.verify_checkpoint(Path(os.environ["ASKPOLICY_RERANKER_DIR"]))
            report["measurements"]["provenance"] = dict(
                git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                lockfile_sha256=sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
                evaluator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                evaluation_utc=datetime.now(UTC).isoformat(), command="make eval-retrieval",
                models=report["deterministic"]["models"], network_requests=0,
                dtype="float32", device="cpu", torch_threads=4, random_seed=None,
                generator_used=False, selection_or_tuning_performed=False,
                order="fixed query order; BM25, FAISS, Hybrid, then identical Hybrid candidates reranked")
            write_report(report, inputs)
            print("FROZEN_ABLATION_COMPLETE" if report["deterministic"]["full_ablation_complete"] else "FROZEN_ABLATION_INCOMPLETE")
            return 0 if report["deterministic"]["full_ablation_complete"] else 1
    except EvaluationError as error:
        print(str(error), file=sys.stderr)
    except Exception:
        print("FROZEN_EVALUATION_BLOCKED", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
