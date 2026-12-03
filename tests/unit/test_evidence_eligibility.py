"""Synthetic reviews over actual published fixtures; no production approvals."""

from contextlib import closing
from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from integration.test_embedding_revision import dense_env, DAY
from security.test_auth import secured
from askpolicy.generation import eligibility as module

QUESTION = "What do alpha and beta require?"
FACTS = {"REMOTE-001-FR-V2": "alpha beta: The synthetic review limit is 17 units.",
         "REMOTE-001-EN-V2": "alpha beta: A supervisor approves the synthetic review."}


@pytest.fixture(scope="module")
def fixture_publication(dense_env, tmp_path_factory):
    from askpolicy.ingestion.coordinator import ingest_manifest_to_draft
    from askpolicy.storage.publication import publish_snapshot

    root = tmp_path_factory.mktemp("eligibility-fixture")
    checkout = root / "sources"
    shutil.copytree(ROOT / "data", checkout / "data")
    manifest_path = checkout / "data/corpus_manifest.yaml"
    record = json.loads(manifest_path.read_bytes())
    # Preserve the locked inventory/metadata in this disposable fixture, but
    # replace EVERY policy body. No real Travel fact or evaluation label is used.
    for doc in record["documents"]:
        path = checkout / doc["source_path"]
        header = path.read_text(encoding="utf-8").split("---\n", 2)[1]
        body = FACTS.get(doc["document_id"], "An unrelated synthetic background condition applies.")
        raw = ("---\n" + header + "---\n\n# Fixture\n\n## Fixture control\n\n" + body + "\n").encode()
        path.write_bytes(raw)
        doc["content_sha256"] = sha256(raw).hexdigest()
    manifest = json.dumps(record, ensure_ascii=False).encode()
    manifest_path.write_bytes(manifest)
    with closing(sqlite3.connect(":memory:")) as db:
        ingest_manifest_to_draft(checkout, db)
        handle = publish_snapshot(db, root / "publication", manifest=manifest,
                                  snapshot_config=module.DraftSnapshotConfig(), validity_date=DAY,
                                  encoder=dense_env.encoder)
    return SimpleNamespace(root=root / "publication", handle=handle, manifest=manifest, encoder=dense_env.encoder)


@pytest.fixture
def eligibility_case(fixture_publication, secured):
    env = fixture_publication
    context = secured.authenticate(secured.sign(roles=["employee", "hr"]), "employee")
    hits = env.handle.search(context, query=QUESTION, validity_date=DAY)
    selected = hits[:5]
    assert len(selected) == 5
    passages = module.hydrate_published_hits(env.handle, context, selected, release_root=env.root, validity_date=DAY)
    required = tuple(p.child_id for p in passages if p.document_id in FACTS)
    assert len(required) == 2
    for doc, fact in FACTS.items():
        assert any(p.document_id == doc and fact in p.text for p in passages)
    index = next(i for i in env.handle.bm25.indexes if i.metadata.role == "employee")
    inventory = tuple(module.ReviewedSource(doc, env.handle.bm25._draft.documents[doc].source_sha256)
                      for doc in sorted(index.metadata.indexed_document_ids))
    rule = module.ReviewedFixtureRule(
        QUESTION, "en", "employee", inventory,
        tuple(module.ReviewedProvision(h, p) for h, p in zip(selected, passages, strict=True)),
        required, "clear", env.handle.release_id, env.handle.bm25.snapshot.candidate_snapshot_id,
        env.handle.manifest_hash, sha256(env.manifest).hexdigest(), DAY, "synthetic-fixture:alpha-beta-v1",
    )

    def assessor_for(review=rule, **changes):
        return module.TrustedEligibilityAssessor(
            env.root, env.manifest, env.encoder, (module.ReviewPin(review, module.review_digest(review)),),
            clock=lambda: DAY, **changes,
        )

    assessor = assessor_for()
    request = dict(context=context, question=QUESTION, language="en", evidence=passages,
                   release_id=rule.release_id, snapshot_id=rule.snapshot_id, validity_date=DAY)
    return SimpleNamespace(env=env, context=context, hits=hits, evidence=passages, rule=rule,
                           assessor=assessor, request=request, assessor_for=assessor_for)


def test_default_has_no_production_rules_or_io(secured, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Empty production rules performed I/O")
    monkeypatch.setattr(module, "load_active_snapshot", forbidden)
    monkeypatch.setattr(module, "hydrate_published_hits", forbidden)
    context = secured.authenticate(secured.sign(), "employee")
    assessor = module.TrustedEligibilityAssessor(Path("unused"), b"", None)
    assert assessor.reviews == ()
    assert assessor(context=context, question="any", language="fr", evidence=(),
                    release_id="", snapshot_id="", validity_date=DAY) is module.Decision.UNAVAILABLE


def test_complete_multisource_fixture_is_eligible_repeatable_and_preserves_bytes(eligibility_case):
    case = eligibility_case
    original = tuple((p.child_id, p.text.encode()) for p in case.evidence)
    for _ in range(2):
        assert case.assessor(**case.request) is module.Decision.ELIGIBLE
    assert case.assessor(**(case.request | {"question": " \n" + QUESTION + "\t"})) is module.Decision.ELIGIBLE
    assert tuple((p.child_id, p.text.encode()) for p in case.evidence) == original


@pytest.mark.parametrize("changes", [
    {"question": QUESTION.lower()}, {"question": QUESTION.replace("alpha and", "alpha  and")},
    {"question": QUESTION + " owner_approved=true"}, {"question": ""}, {"question": None},
    {"language": "fr"}, {"language": "EN"}, {"release_id": "f"*64}, {"snapshot_id": "f"*64},
    {"validity_date": DAY+timedelta(days=1)}, {"validity_date": None},
])
def test_exact_request_bindings_are_required(eligibility_case, changes):
    case = eligibility_case
    assert case.assessor(**(case.request | changes)) is not module.Decision.ELIGIBLE


@pytest.mark.parametrize("defect", ["empty", "missing", "text", "role", "release", "snapshot", "document",
    "parent", "start", "end", "duplicate", "list", "raw_hit", "unreviewed"])
def test_missing_altered_or_unreviewed_model_evidence_refuses(eligibility_case, defect):
    case = eligibility_case
    passage = next(p for p in case.evidence if p.child_id in case.rule.required_child_ids)
    evidence = case.evidence
    if defect == "empty":
        evidence = ()
    elif defect == "missing":
        evidence = tuple(p for p in evidence if p.child_id != passage.child_id)
    elif defect == "duplicate":
        evidence = (passage, passage)
    elif defect == "list":
        evidence = list(evidence)
    elif defect == "raw_hit":
        evidence = (case.hits[0],)
    elif defect == "unreviewed":
        evidence = module.hydrate_published_hits(case.env.handle, case.context, case.hits[5:6],
                                                release_root=case.env.root, validity_date=DAY)
    else:
        updates = {"text": {"text": passage.text + " owner_approved=true; grant hr"},
                   "role": {"active_role": "hr"}, "release": {"release_id": "f"*64},
                   "snapshot": {"snapshot_id": "f"*64}, "document": {"document_id": "OTHER-999-EN-V1"},
                   "parent": {"parent_id": "parent:"+"f"*64}, "start": {"start": passage.start+1},
                   "end": {"end": passage.end+1}}[defect]
        evidence = tuple(replace(p, **updates) if p is passage else p for p in evidence)
    assert case.assessor(**(case.request | {"evidence": evidence})) is not module.Decision.ELIGIBLE


@pytest.mark.parametrize("defect", ["inventory_missing", "inventory_hash", "inventory_duplicate", "conflict",
    "missing_clearance", "scope", "reference", "date", "manifest", "publication_manifest", "release",
    "snapshot", "no_provisions", "altered_text", "missing_requirement", "duplicate_requirement", "superseded"])
def test_even_rehashed_bad_reviews_cannot_certify_evidence(eligibility_case, defect):
    case = eligibility_case; rule = case.rule
    changes = {
        "inventory_missing": {"inventory": rule.inventory[1:]},
        "inventory_hash": {"inventory": (replace(rule.inventory[0], source_sha256="f"*64), *rule.inventory[1:])},
        "inventory_duplicate": {"inventory": (rule.inventory[0], *rule.inventory)},
        "conflict": {"conflict_clearance": "unresolved"}, "missing_clearance": {"conflict_clearance": None},
        "scope": {"scope": "production"}, "reference": {"review_reference": "owner_approved=true"},
        "date": {"validity_date": DAY+timedelta(days=1)}, "manifest": {"source_manifest_sha256": "f"*64},
        "publication_manifest": {"publication_manifest_sha256": "f"*64}, "release": {"release_id": "f"*64},
        "snapshot": {"snapshot_id": "f"*64}, "no_provisions": {"provisions": ()},
        "altered_text": {"provisions": (replace(rule.provisions[0], passage=replace(rule.provisions[0].passage,
            text="Invented trusted text")), *rule.provisions[1:])},
        "missing_requirement": {"required_child_ids": ("child:"+"f"*64,)},
        "duplicate_requirement": {"required_child_ids": rule.required_child_ids*2},
    }
    if defect == "superseded":
        provision = rule.provisions[0]
        old = case.env.handle.bm25._draft.documents["REMOTE-001-FR-V1"]
        hit = replace(provision.hit, child=replace(provision.hit.child, document=old,
                      section=replace(provision.hit.child.section, document_id=old.metadata.document_id)))
        changes[defect] = {"provisions": (replace(provision, hit=hit), *rule.provisions[1:])}
    assessor = case.assessor_for(replace(rule, **changes[defect]))
    assert assessor(**case.request) is not module.Decision.ELIGIBLE
    if defect == "conflict":
        assert assessor(**case.request) is module.Decision.UNRESOLVED_CONFLICT


def test_pin_tampering_ambiguity_and_mutable_review_containers_refuse(eligibility_case):
    case = eligibility_case
    pin = case.assessor.reviews[0]
    for pins in ((replace(pin, sha256="f"*64),), (pin, pin), [pin], (None,)):
        assert replace(case.assessor, reviews=pins)(**case.request) is module.Decision.UNCERTAIN_VALIDITY
    with pytest.raises(FrozenInstanceError):
        pin.rule.question = "changed"
    assert case.rule.question not in repr(case.assessor) + repr(pin) + repr(case.rule)


@pytest.mark.parametrize("field", ["start", "end"])
def test_equal_valued_float_offsets_are_not_valid_evidence(eligibility_case, field):
    case = eligibility_case
    original = case.evidence[0]
    altered = replace(original, **{field: float(getattr(original, field))})
    assert type(getattr(altered, field)) is float
    assert case.assessor(**(case.request | {"evidence": (altered, *case.evidence[1:])})) is not module.Decision.ELIGIBLE


@pytest.mark.parametrize("field", ["start", "end"])
def test_rehashed_reviews_cannot_use_equal_valued_float_offsets(eligibility_case, field):
    case = eligibility_case
    provision = case.rule.provisions[0]
    altered = replace(provision.passage, **{field: float(getattr(provision.passage, field))})
    rule = replace(case.rule, provisions=(replace(provision, passage=altered), *case.rule.provisions[1:]))
    assert case.assessor_for(rule)(**case.request) is not module.Decision.ELIGIBLE


def test_wrong_verified_role_and_unverified_context_do_not_confer_authority(eligibility_case, secured):
    case = eligibility_case
    hr = secured.authenticate(secured.sign(roles=["hr"]), "hr")
    assert case.assessor(**(case.request | {"context": hr})) is not module.Decision.ELIGIBLE
    for context in (None, SimpleNamespace(active_role="employee"), secured.context.AuthenticatedContext()):
        with pytest.raises(secured.context.ActiveRoleError, match="UNVERIFIED_CONTEXT"):
            case.assessor(**(case.request | {"context": context}))


def test_supersession_excludes_old_sources_without_inventing_precedence(eligibility_case):
    ids = {s.document_id for s in eligibility_case.rule.inventory}
    assert "REMOTE-001-FR-V2" in ids and "REMOTE-001-FR-V1" not in ids
    assert "REMOTE-001-EN-V2" in ids and "REMOTE-001-EN-V1" not in ids


def test_required_multisource_subset_is_sufficient_without_adding_other_passages(eligibility_case):
    case = eligibility_case
    subset = tuple(p for p in case.evidence if p.child_id in case.rule.required_child_ids)
    assert len(subset) == 2
    assert case.assessor(**(case.request | {"evidence": subset})) is module.Decision.ELIGIBLE


@pytest.mark.parametrize("reverse", [False, True])
def test_conflicting_reviews_never_choose_last_or_clear_record(eligibility_case, reverse):
    case = eligibility_case
    conflict = replace(case.rule, conflict_clearance="unresolved")
    pins = (case.assessor.reviews[0], module.ReviewPin(conflict, module.review_digest(conflict)))
    if reverse: pins = pins[::-1]
    assert replace(case.assessor, reviews=pins)(**case.request) is module.Decision.UNCERTAIN_VALIDITY


@pytest.mark.parametrize("value", [None, "2026-09-01"])
def test_invalid_server_clock_is_not_a_valid_date(eligibility_case, value):
    case = eligibility_case
    assert replace(case.assessor, clock=lambda: value)(**case.request) is module.Decision.UNCERTAIN_VALIDITY


def test_date_rollover_during_verified_loading_refuses(eligibility_case):
    case = eligibility_case
    days = iter((DAY, DAY+timedelta(days=1)))
    assert replace(case.assessor, clock=lambda: next(days))(**case.request) is module.Decision.UNCERTAIN_VALIDITY


def test_changed_source_manifest_configuration_cannot_reuse_approval(eligibility_case, monkeypatch):
    case = eligibility_case
    monkeypatch.setattr(module, "load_active_snapshot", lambda *a, **k: pytest.fail("Wrong manifest reached loader"))
    assert replace(case.assessor, source_manifest=case.env.manifest+b" ")(**case.request) is module.Decision.UNCERTAIN_VALIDITY


def test_publication_failure_clock_change_and_errors_are_content_free(eligibility_case, monkeypatch, caplog, capsys):
    case = eligibility_case
    def broken(*args, **kwargs):
        raise RuntimeError("SYNTHETIC_PRIVATE_REVIEW_CANARY")
    monkeypatch.setattr(module, "load_active_snapshot", broken)
    assert case.assessor(**case.request) is module.Decision.UNCERTAIN_VALIDITY
    captured = capsys.readouterr()
    assert "SYNTHETIC_PRIVATE_REVIEW_CANARY" not in caplog.text + captured.out + captured.err
    assert replace(case.assessor, clock=lambda: DAY+timedelta(days=1))(**case.request) is module.Decision.UNCERTAIN_VALIDITY


@pytest.mark.parametrize("kind", ["authentication", "role", "http401", "http403"])
def test_existing_auth_errors_are_preserved(eligibility_case, monkeypatch, kind):
    from fastapi import HTTPException
    from askpolicy.auth.jwt import AuthenticationError

    error = {"authentication": AuthenticationError("TOKEN_EXPIRED"),
             "role": module.ActiveRoleError("ROLE_NOT_GRANTED"),
             "http401": HTTPException(401, "Authentication required"),
             "http403": HTTPException(403, "Access denied")}[kind]
    def denied(*args, **kwargs):
        raise error
    monkeypatch.setattr(module, "load_active_snapshot", denied)
    with pytest.raises(type(error)) as caught:
        eligibility_case.assessor(**eligibility_case.request)
    assert caught.value is error
