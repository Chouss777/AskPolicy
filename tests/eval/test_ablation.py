"""Frozen ablation contracts with synthetic cases, fixture vectors and logits.

Never score the held-out questions here. Real benchmark results are not required
in routine CI, and synthetic reports may only be written outside the repository.
"""

from copy import deepcopy
from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
for directory in ("src", "eval", "tests"):
    sys.path.insert(0, str(ROOT / directory))
from unit.test_offline_reranking import session, release, dense_env, local, secured
from askpolicy.retrieval.bm25_smoke import _DevelopmentCase, _GoldLabel
import frozen_retrieval as evaluator

_CACHE = None
_ENGINE_CACHE = None


@pytest.fixture
def experiment(session, secured, monkeypatch):
    """60 entirely synthetic questions; canonical policies themselves are fiction."""
    cases, gold = [], {}
    day = session.handle.bm25.eligibility.validity_date
    for n in range(60):
        if n < 37:
            kind, status, role, family = "answerable", "answer", "employee", n
        elif n < 50:
            kind, status, role, family = "unanswerable", "refusal", "employee", n
        else:
            kind, status = "role_sensitive", "answer" if n % 2 == 0 else "refusal"
            role, family = ("hr" if status == "answer" else "employee"), 50 + (n-50)//2
        doc = "LEAVE-001-FR-V2" if kind == "role_sensitive" else "TRAVEL-001-FR-V1"
        heading = "1. Objet et périmètre RH" if kind == "role_sensitive" else "1. Objet et champ d’application"
        labels = [_GoldLabel(document_id=doc, section_heading=heading, relevance_grade=3)] if status == "answer" else []
        case = _DevelopmentCase(query_id=f"synthetic-{n:03}", question_family_id=f"synthetic-family-{family:03}",
            language=("fr", "en", "ar")[family % 3], active_role=role,
            query=f"Synthetic fixture question {family} about an approved policy.", expected_status=status,
            authorized_source_sections=labels, required_facts=["Synthetic reviewed fixture fact"] if labels else [],
            case_type=kind, annotation_review_status="human_approved", revalidation_required=False)
        cases.append(case)
        gold[case.query_id] = {}
        # Resolve the same section identity as the verified published catalog.
        for ref in labels:
            matches = {child.section.parent_id for child in session.handle.bm25._draft.children.values()
                       if child.section.document_id == ref.document_id and child.section.heading == ref.section_heading}
            # SectionIdentity stores the heading; resolution is checked against
            # the actual checksum-verified SQLite image by evaluate().
            assert len(matches) == 1
            gold[case.query_id][(ref.document_id, next(iter(matches)))] = 3
    inputs = evaluator.Inputs(tuple(cases), gold, "f" * 64, "e" * 64, (ROOT / "data/corpus_manifest.yaml").read_bytes())
    provider = lambda role: secured.authenticate(secured.sign(roles=[role]), role)
    # Fixed engine doubles keep 240 orchestration checks cheap. Populate them
    # once through the existing real engines/hydrator with fixture embeddings
    # and logits; never use held-out queries or actual model checkpoints.
    global _ENGINE_CACHE
    if _ENGINE_CACHE is None:
        _ENGINE_CACHE = {}
        for role in ("employee", "hr"):
            authority = provider(role)
            options = dict(query="congés mission", expected_snapshot_id=session.handle.bm25.snapshot.candidate_snapshot_id, validity_date=day)
            left = evaluator.role_bm25.search_role_bm25(session.handle.bm25, authority, **options)
            right = evaluator.role_faiss.search_role_faiss(session.handle.faiss, authority, **options)
            hits = session.handle.search(authority, query=options["query"], validity_date=day)
            reranked = evaluator.rerank_published_hits(session.handle, authority, options["query"], hits,
                release_root=session.root, validity_date=day, encoder=session.encoder)
            _ENGINE_CACHE[role] = (left, right, hits, reranked)
    monkeypatch.setattr(evaluator.role_bm25, "search_role_bm25", lambda bundle, context, **opts: _ENGINE_CACHE[context.active_role][0])
    monkeypatch.setattr(evaluator.role_faiss, "search_role_faiss", lambda bundle, context, **opts: _ENGINE_CACHE[context.active_role][1])
    monkeypatch.setattr(evaluator.PublishedSnapshot, "search", lambda handle, context, **opts: _ENGINE_CACHE[context.active_role][2])
    monkeypatch.setattr(evaluator, "rerank_published_hits", lambda handle, context, query, hits, **opts: _ENGINE_CACHE[context.active_role][3])
    def run(**changes):
        options = dict(release_root=session.root, inputs=inputs, context_for_role=provider,
                       encoder=session.encoder, validity_date=day, execution_kind="deterministic_fixture")
        options.update(changes)
        return evaluator.evaluate(session.handle, **options)
    return session, inputs, provider, day, run


@pytest.fixture
def recorded(experiment):
    global _CACHE
    if _CACHE is None:
        _CACHE = experiment[4]()
    return deepcopy(_CACHE), experiment[1]


def test_frozen_input_hashes_schema_and_source_provenance_without_scoring():
    inputs = evaluator.read_inputs()
    assert len(inputs.cases) == 60 and sum(bool(g) for g in inputs.gold.values()) == 42
    assert inputs.dataset_sha256 == "b07253830661a939a0c0c24e4bb289a0d3f155e806a57a26212135fb5b7e9a00"
    assert inputs.approval_sha256 == "f4edc3942d6a0fa38d377d4b633010969ee1bd9f1a8f86e2f2a21d4c54c8ec45"


@pytest.mark.parametrize("target", ["dataset", "approval", "development", "source"])
def test_tampered_frozen_inputs_fail_closed_before_models(monkeypatch, target):
    original = Path.read_bytes
    paths = {"dataset": ROOT / evaluator.DATASET, "approval": ROOT / evaluator.APPROVAL,
             "development": ROOT / evaluator.base.DATASET_PATH, "source": ROOT / "data/policies/fr/TRAVEL-001-FR-V1.md"}
    def changed(path):
        raw = original(path)
        return raw + b" " if path == paths[target] else raw
    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(evaluator.EvaluationError, match="FROZEN_INPUTS_INVALID"):
        evaluator.read_inputs()


def test_all_sixty_synthetic_executions_four_modes_and_languages(recorded):
    report, inputs = recorded
    core = report["deterministic"]
    assert core["evaluated_count"] == 60 and core["full_ablation_complete"] is False
    assert core["production_reranker_enabled"] is False
    for mode in evaluator.MODES:
        data = core["modes"][mode]
        assert len(data["cases"]) == data["aggregate"]["executions"] == 60
        assert data["aggregate"]["positive_count"] == 42
        assert data["aggregate"]["failed_count"] == 0
        assert data["aggregate"]["unauthorized_hit_count"] == 0
        assert len(data["role_pairs"]) == 5
        assert set(data["languages"]) == {"fr", "en", "ar"}
        assert sum(g["executions"] for g in data["languages"].values()) == 60
        assert report["measurements"]["modes"][mode]["sample_count"] == 60
    evaluator.validate_report(report, inputs)


def test_repeatable_rankings_and_deterministic_identity(experiment, recorded):
    second = experiment[4]()
    first = recorded[0]
    assert second["deterministic"] == first["deterministic"]
    assert second["identity_sha256"] == first["identity_sha256"]


def test_reranker_receives_identical_authorized_hybrid_candidates(experiment, monkeypatch):
    calls = []
    original = evaluator.rerank_published_hits
    def observed(handle, context, query, hits, **kwargs):
        calls.append((query, context.active_role, tuple(h.child.child_id for h in hits)))
        return original(handle, context, query, hits, **kwargs)
    monkeypatch.setattr(evaluator, "rerank_published_hits", observed)
    report = experiment[4]()
    assert len(calls) == 60
    for case, call, row in zip(experiment[1].cases, calls, report["deterministic"]["modes"]["hybrid"]["cases"], strict=True):
        assert call == (case.query, case.active_role, tuple(r["child_id"] for r in row["ranking"]))


@pytest.mark.parametrize("defect", ["role", "date", "snapshot", "release", "checkpoint"])
def test_untrusted_context_or_binding_never_reaches_scoring(experiment, monkeypatch, defect):
    session, inputs, provider, day, run = experiment
    options = {}
    if defect == "role": options["context_for_role"] = lambda role: provider("employee")
    elif defect == "date": options["validity_date"] = day + timedelta(days=1)
    elif defect == "snapshot":
        wrong = replace(session.handle.bm25.snapshot, candidate_snapshot_id="0" * 64)
        binding = replace(session.handle.bm25._draft, snapshot=wrong)
        session.handle = replace(session.handle, bm25=replace(session.handle.bm25, _draft=binding))
    elif defect == "release":
        monkeypatch.setattr(evaluator, "_verified_bytes", lambda *args: (_ for _ in ()).throw(ValueError("restricted marker")))
    else: monkeypatch.setattr(session.encoder, "revision", "main")
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid prerequisites reached inference")
    monkeypatch.setattr(session.encoder, "score_pairs", forbidden)
    with pytest.raises(evaluator.EvaluationError, match="^FROZEN_EVALUATION_FAILED$") as error:
        run(**options)
    assert "restricted marker" not in str(error.value)


def test_unauthorized_hit_aborts_before_reranking(experiment, monkeypatch):
    session, inputs, provider, day, run = experiment
    hr_hits = session.handle.search(provider("hr"), query="congés", validity_date=day)
    forbidden = next(h for h in hr_hits if h.child.section.document_id.startswith("LEAVE"))
    original = evaluator.role_bm25.search_role_bm25
    def injected(bundle, context, **options):
        if context.active_role == "employee":
            from askpolicy.retrieval.role_bm25 import RoleBM25Hit
            return (RoleBM25Hit(forbidden.child, forbidden.candidate_snapshot_id, 1.0),)
        return original(bundle, context, **options)
    monkeypatch.setattr(evaluator.role_bm25, "search_role_bm25", injected)
    monkeypatch.setattr(evaluator, "rerank_published_hits", lambda *a, **k: pytest.fail("Unauthorized candidate reached reranking"))
    with pytest.raises(evaluator.EvaluationError, match="FROZEN_EVALUATION_FAILED"):
        run()


def test_token_overflow_retains_denominators_and_cannot_complete(experiment, monkeypatch):
    def overflow(*args, **kwargs):
        raise evaluator.OfflineRerankError("TOKEN_LIMIT")
    monkeypatch.setattr(evaluator, "rerank_published_hits", overflow)
    report = experiment[4]()
    data = report["deterministic"]["modes"]["hybrid_rerank"]
    assert data["aggregate"]["positive_count"] == 42 and data["aggregate"]["failed_count"] == 60
    assert data["aggregate"]["metrics"] is None
    assert report["deterministic"]["full_ablation_complete"] is False
    assert all(r["status"] == "FAILED_TOKEN_LIMIT" and r["metrics"] is None for r in data["cases"])


@pytest.mark.parametrize("defect", ["hash", "gold", "case_order", "metric", "language", "timing", "model", "budget", "production", "false_completion", "payload", "duplicate_hit", "candidate_set"])
def test_forged_report_rejected_even_with_recomputed_identity(recorded, defect):
    report, inputs = recorded
    core = report["deterministic"]
    row = core["modes"]["hybrid"]["cases"][0]
    if defect == "hash": core["dataset_sha256"] = "0" * 64
    elif defect == "gold": row["gold_sections"] = []
    elif defect == "case_order": core["modes"]["bm25"]["cases"].reverse()
    elif defect == "metric": row["metrics"] = {"invented": 1.0}
    elif defect == "language": core["modes"]["faiss"]["languages"] = {}
    elif defect == "timing": report["measurements"]["modes"]["bm25"]["p95_seconds"] = -1.0
    elif defect == "model": core["models"]["e5"]["revision"] = "main"
    elif defect == "budget": core["configurations"] = core["configurations"] | {"rrf_constant": 1}
    elif defect == "production": core["production_reranker_enabled"] = True
    elif defect == "false_completion": core["full_ablation_complete"] = True
    elif defect == "payload": row["complete_prompt"] = "restricted marker"
    elif defect == "duplicate_hit": row["ranking"] += row["ranking"][:1]
    else: core["modes"]["hybrid_rerank"]["cases"][0]["ranking"] = []
    report["identity_sha256"] = sha256(evaluator.canonical(core)).hexdigest()
    with pytest.raises(evaluator.EvaluationError, match="FROZEN_REPORT_INVALID"):
        evaluator.validate_report(report, inputs)


def test_atomic_temporary_report_and_fixture_cannot_pollute_repository(recorded, tmp_path, monkeypatch):
    report, inputs = recorded
    target = tmp_path / "fixture.json"
    evaluator.write_report(report, inputs, output_path=target)
    assert json.loads(target.read_bytes()) == report
    original = target.read_bytes()
    monkeypatch.setattr(evaluator.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("replace failed")))
    with pytest.raises(OSError):
        evaluator.write_report(report, inputs, output_path=target)
    assert target.read_bytes() == original and not list(tmp_path.glob(".ablation-*"))
    for destination in (ROOT / "eval/report.json", ROOT / "runtime/forbidden.json"):
        with pytest.raises(evaluator.EvaluationError):
            evaluator.write_report(report, inputs, output_path=destination)


def test_self_consistent_unauthorized_source_forgery_rejected(recorded):
    report, inputs = recorded
    mode = report["deterministic"]["modes"]["bm25"]
    forbidden = next(r for r in mode["cases"][50]["ranking"] if r["document_id"].startswith("LEAVE"))
    row = mode["cases"][0]  # employee, not HR
    row["ranking"] = [dict(forbidden, rank=1)]
    row["metrics"] = evaluator.section_metrics([(forbidden["document_id"], forbidden["parent_id"])], inputs.gold[inputs.cases[0].query_id])
    row["gold_ranks"] = [dict(document_id=d, parent_id=p, first_child_rank=None) for d,p in sorted(inputs.gold[inputs.cases[0].query_id])]
    mode["aggregate"] = evaluator._aggregate(mode["cases"])
    mode["languages"] = {lang: evaluator._aggregate([r for r in mode["cases"] if r["language"] == lang]) for lang in mode["languages"]}
    report["identity_sha256"] = sha256(evaluator.canonical(report["deterministic"])).hexdigest()
    with pytest.raises(evaluator.EvaluationError, match="FROZEN_REPORT_INVALID"):
        evaluator.validate_report(report, inputs)


@pytest.mark.parametrize("missing", ["ASKPOLICY_RELEASE_ROOT", "ASKPOLICY_E5_DIR", "ASKPOLICY_RERANKER_DIR", "ASKPOLICY_EVAL_RELEASE_ID"])
def test_missing_configuration_fails_before_loader(monkeypatch, missing):
    env = {k: "placeholder" for k in ("ASKPOLICY_RELEASE_ROOT", "ASKPOLICY_E5_DIR", "ASKPOLICY_RERANKER_DIR", "ASKPOLICY_EVAL_RELEASE_ID")}
    del env[missing]
    monkeypatch.setattr(evaluator.e5_encoder, "E5Encoder", lambda *a: pytest.fail("Unverified configuration reached loader"))
    with pytest.raises(evaluator.EvaluationError, match=missing):
        evaluator.preflight(env)


def test_development_reader_and_make_contract_unchanged():
    inputs = evaluator.read_inputs()
    raw = (ROOT / evaluator.DATASET).read_bytes()
    with pytest.raises(evaluator.base.DiagnosticError):
        evaluator.base.read_cases(raw)
    assert len(inputs.cases) == 60 and evaluator.base.DATASET_PATH.as_posix() == "eval/datasets/dev_candidates.jsonl"
    assert "eval-retrieval:\n\tuv run --locked --no-sync python eval/frozen_retrieval.py" in (ROOT / "Makefile").read_text(encoding="utf-8")
