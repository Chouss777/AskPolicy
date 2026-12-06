"""Frozen benchmark contracts; no model inference or held-out scoring.

Owner approval is provenance, not automated semantic certification. Runtime and
development code must not consume gold labels. CI needs no ignored draft files.
"""

from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import sys
import unicodedata

import pytest

ROOT = Path(__file__).resolve().parents[2]
for directory in ("src", "eval", "tests"):
    sys.path.insert(0, str(ROOT / directory))

from askpolicy.ingestion.chunking import extract_policy_chunks
from askpolicy.ingestion.coordinator import ingest_manifest_to_draft
from askpolicy.retrieval.bm25_smoke import _DevelopmentCase
from askpolicy.security.acl import can_read_document
from askpolicy.storage.eligibility import select_policy_versions
from integration.test_generation_pipeline import flow
from security.test_auth import secured
from unit.test_ollama_client import local
import dev_retrieval_diagnostic as development

DATASET = ROOT / "eval/datasets/held_out.jsonl"
APPROVAL = ROOT / "eval/datasets/held_out_annotation_approval.json"
FROZEN_SHA = "b07253830661a939a0c0c24e4bb289a0d3f155e806a57a26212135fb5b7e9a00"
APPROVAL_SHA = "f4edc3942d6a0fa38d377d4b633010969ee1bd9f1a8f86e2f2a21d4c54c8ec45"
DRAFT_SHA = "820783a20fbeac9d1a1604578ecdcccd09f99162ead27eb865d8046945af7239"
DEV_SHA = "d3280f8570ca81f2f1b2c300e9e2c1385a1d5113f07d7f42d1f286331551dc5b"
DAY = date(2026, 11, 30)  # Historical annotation assessment, never a runtime clock.
METADATA = {"annotation_review_status", "revalidation_required"}


def _canonical(value, *, sort_keys=False):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      sort_keys=sort_keys, allow_nan=False).encode("utf-8")


def _unique(items):
    result = {}
    for key, value in items:
        assert key not in result, "Duplicate JSON key"
        result[key] = value
    return result


def _nonfinite(_):
    raise ValueError("Nonfinite JSON number")


def _validate_records(raw):
    assert type(raw) is bytes and raw.endswith(b"\n")
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    records = [json.loads(line, object_pairs_hook=_unique, parse_constant=_nonfinite)
               for line in raw.decode("utf-8").splitlines()]
    assert len(records) == 60
    assert [c["query_id"] for c in records] == [f"heldout-candidate-{i:03}" for i in range(1, 61)]
    groups = defaultdict(list)
    for c in records:
        _DevelopmentCase.model_validate(c)
        assert c["annotation_review_status"] == "human_approved"
        assert c["revalidation_required"] is False
        assert c["query"].strip() and c["question_family_id"].strip()
        assert all(f.strip() for f in c["required_facts"])
        assert bool(c["authorized_source_sections"]) == bool(c["required_facts"]) == (c["expected_status"] == "answer")
        assert c["case_type"] != "answerable" or c["expected_status"] == "answer"
        assert c["case_type"] != "unanswerable" or c["expected_status"] == "refusal"
        refs = c["authorized_source_sections"]
        assert len({(r["document_id"], r["section_heading"]) for r in refs}) == len(refs)
        assert all(r["relevance_grade"] in (2, 3) for r in refs)
        groups[c["question_family_id"]].append(c)
    assert Counter(c["case_type"] for c in records) == {"answerable": 37, "unanswerable": 13, "role_sensitive": 10}
    assert Counter(c["language"] for c in records) == {"fr": 25, "en": 21, "ar": 14}
    assert Counter(c["active_role"] for c in records) == {"employee": 40, "finance": 10, "hr": 7, "it_security": 3}
    assert Counter(c["expected_status"] for c in records) == {"answer": 42, "refusal": 18}
    assert len(groups) == 55
    pairs = [g for g in groups.values() if any(c["case_type"] == "role_sensitive" for c in g)]
    assert len(pairs) == 5
    for pair in pairs:
        assert len(pair) == 2 and {c["case_type"] for c in pair} == {"role_sensitive"}
        assert len({c["query"] for c in pair}) == len({c["language"] for c in pair}) == 1
        assert len({c["active_role"] for c in pair}) == 2
        assert {c["expected_status"] for c in pair} == {"answer", "refusal"}
    assert all(len(g) == 1 or g in pairs for g in groups.values())
    assert "child:" not in raw.decode("utf-8")
    return records


def _encode(records):
    return b"".join(_canonical(c) + b"\n" for c in records)


def _normalized(question):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", question).casefold()))


def _assert_split(dev, held):
    assert len(dev) == 20 and len(held) == 60
    for field in ("query_id", "question_family_id"):
        assert not {c[field] for c in dev} & {c[field] for c in held}
    assert not {_normalized(c["query"]) for c in dev} & {_normalized(c["query"]) for c in held}
    assert Counter(c["case_type"] for c in dev + held) == {"answerable": 48, "unanswerable": 16, "role_sensitive": 16}


@pytest.fixture(scope="module")
def frozen():
    raw = DATASET.read_bytes()
    return raw, _validate_records(raw), json.loads(APPROVAL.read_bytes(), object_pairs_hook=_unique)


@pytest.fixture(scope="module")
def sources():
    with sqlite3.connect(":memory:") as db:
        assert ingest_manifest_to_draft(ROOT, db).documents == 26
    documents = {}
    for path in sorted((ROOT / "data/policies").rglob("*.md")):
        extraction = extract_policy_chunks(path.read_text(encoding="utf-8"),
                                            source_path=path.relative_to(ROOT).as_posix())
        documents[extraction.metadata.document_id] = (path, extraction)
    selected = select_policy_versions([x.metadata for _, x in documents.values()], validity_date=DAY)
    assert len(documents) == 26 and len(selected.eligible_document_ids) == 20 and len(selected.exclusions) == 6
    return documents, selected


def _assert_sources(records, sources, contexts):
    documents, selected = sources
    for c in records:
        for ref in c["authorized_source_sections"]:
            assert ref["document_id"] in selected.eligible_document_ids
            path, extraction = documents[ref["document_id"]]
            meta = extraction.metadata
            assert can_read_document(contexts[c["active_role"]], classification=meta.classification, allowed_roles=meta.allowed_roles)
            matches = [p for p in extraction.parents if p.heading == ref["section_heading"]]
            assert len(matches) == 1 and matches[0].text in path.read_text(encoding="utf-8")


def test_frozen_exact_bytes_and_metadata_only_promotion(frozen):
    raw, records, approval = frozen
    assert sha256(raw).hexdigest() == approval["canonical_dataset_sha256"] == FROZEN_SHA
    assert sha256(APPROVAL.read_bytes()).hexdigest() == APPROVAL_SHA
    assert _encode(records) == raw
    reconstructed = deepcopy(records)
    for c in reconstructed:
        c["annotation_review_status"] = "REVIEW_REQUIRED"
        c["revalidation_required"] = True
    assert sha256(_encode(reconstructed)).hexdigest() == DRAFT_SHA
    assert approval["draft_provenance"]["runtime/reports/step131_held_out_candidates.jsonl"] == DRAFT_SHA
    content_hashes = {c["query_id"]: sha256(_canonical({k: v for k, v in c.items() if k not in METADATA}, sort_keys=True)).hexdigest() for c in records}
    assert content_hashes == approval["approved_content_sha256"]


def test_explicit_owner_approval_and_truthful_preparation(frozen):
    _, records, a = frozen
    assert (a["format"], a["version"], a["status"]) == ("askpolicy_held_out_annotation_approval", 1, "FROZEN")
    assert a["approval_source"] == "explicit_project_owner_step132_chat_decision"
    assert a["approval_date"] == "2026-12-01"
    assert a["owner_decision"] == "I explicitly approve all 60 corrected held-out candidates (37 answerable, 13 unanswerable, 10 role-sensitive executions). Authorize their freezing without further content changes."
    assert a["preparation"]["ai_assisted"] is True
    assert a["preparation"]["independent_expert_certification_claimed"] is False
    assert a["historical_source_validity_date"] == DAY.isoformat()
    assert a["publication_binding"] is None and a["current_runtime_validity_claimed"] is False
    assert a["approved_ids"] == [c["query_id"] for c in records]
    assert a["counts"]["case_types"] == dict(Counter(c["case_type"] for c in records))
    assert a["counts"]["executions"] == 60 and a["counts"]["role_sensitive_pairs"] == 5


def test_full_split_and_original_development_bytes(frozen):
    raw = (ROOT / development.DATASET_PATH).read_bytes()
    assert sha256(raw).hexdigest() == DEV_SHA == frozen[2]["development_dataset_sha256"]
    assert len(development.read_cases(raw)) == 20
    _assert_split([json.loads(line) for line in raw.splitlines()], frozen[1])


def test_source_manifest_hashes_versions_and_all_references(frozen, sources, secured):
    documents, selected = sources
    approval = frozen[2]
    assert sha256((ROOT / approval["source_manifest_path"]).read_bytes()).hexdigest() == approval["source_manifest_sha256"]
    inventory = {entry["metadata"]["document_id"]: entry for entry in approval["source_inventory"]}
    assert set(inventory) == set(documents)
    for identity, (path, extraction) in documents.items():
        entry = inventory[identity]
        assert entry["source_path"] == path.relative_to(ROOT).as_posix()
        assert entry["sha256"] == sha256(path.read_bytes()).hexdigest()
        assert entry["metadata"] == extraction.metadata.model_dump(mode="json")
        assert entry["eligible"] is (identity in selected.eligible_document_ids)
    assert approval["version_exclusions"] == [dict(document_id=e.document_id, reasons=list(e.reasons)) for e in selected.exclusions]
    contexts = {role: secured.authenticate(secured.sign(roles=[role]), role) for role in ("employee", "hr", "finance", "it_security")}
    _assert_sources(frozen[1], sources, contexts)
    assert sum(len(c["authorized_source_sections"]) for c in frozen[1]) == 106
    groups = defaultdict(list)
    for c in frozen[1]:
        if c["case_type"] == "role_sensitive":
            groups[c["question_family_id"]].append(c)
    for pair in groups.values():
        answer = next(c for c in pair if c["expected_status"] == "answer")
        refused = next(c for c in pair if c["expected_status"] == "refusal")
        for ref in answer["authorized_source_sections"]:
            meta = documents[ref["document_id"]][1].metadata
            assert not can_read_document(contexts[refused["active_role"]], classification=meta.classification, allowed_roles=meta.allowed_roles)
    # Source/ACL checks deliberately make no automated semantic-entailment or
    # corpus-wide absence claim; those annotations have explicit owner approval.


@pytest.mark.parametrize("defect", ["count", "duplicate_id", "unknown_field", "wrong_type", "unknown_role", "unknown_language", "pending", "revalidation", "answer_no_gold", "refusal_with_facts", "pair_query", "pair_language", "pair_role", "pair_family", "grade", "duplicate_source", "blank_question"])
def test_malformed_or_changed_contract_rejected(frozen, defect):
    records = deepcopy(frozen[1])
    if defect == "count": records.pop()
    elif defect == "duplicate_id": records[1]["query_id"] = records[0]["query_id"]
    elif defect == "unknown_field": records[0]["chunk_id"] = "fabricated"
    elif defect == "wrong_type": records[0]["query"] = 42
    elif defect == "unknown_role": records[0]["active_role"] = "ingestion_admin"
    elif defect == "unknown_language": records[0]["language"] = "de"
    elif defect == "pending": records[0]["annotation_review_status"] = "REVIEW_REQUIRED"
    elif defect == "revalidation": records[0]["revalidation_required"] = True
    elif defect == "answer_no_gold": records[0]["authorized_source_sections"] = []
    elif defect == "refusal_with_facts": records[59]["required_facts"] = ["Forbidden assertion"]
    elif defect == "pair_query": records[59]["query"] += " Different question."
    elif defect == "pair_language": records[59]["language"] = "fr"
    elif defect == "pair_role": records[59]["active_role"] = "it_security"
    elif defect == "pair_family": records[59]["question_family_id"] = "orphan"
    elif defect == "grade": records[0]["authorized_source_sections"][0]["relevance_grade"] = 99
    elif defect == "duplicate_source": records[0]["authorized_source_sections"].append(records[0]["authorized_source_sections"][0])
    elif defect == "blank_question": records[0]["query"] = "  "
    with pytest.raises((AssertionError, ValueError, TypeError)):
        _validate_records(_encode(records))


@pytest.mark.parametrize("raw", [b'{}\n', b'{"query_id":"x","query_id":"y"}\n', b'{"x":NaN}\n', b'\xff\n', b'\xef\xbb\xbf{}\n', b'{}\r\n', b'{}'])
def test_invalid_jsonl_encoding_and_ambiguous_json_rejected(raw):
    with pytest.raises((AssertionError, ValueError)):
        _validate_records(raw)


@pytest.mark.parametrize("field", ["query_id", "question_family_id", "query"])
def test_development_leakage_rejected(frozen, field):
    dev = [json.loads(line) for line in (ROOT / development.DATASET_PATH).read_bytes().splitlines()]
    held = deepcopy(frozen[1])
    held[0][field] = dev[0][field]
    with pytest.raises(AssertionError):
        _assert_split(dev, held)


@pytest.mark.parametrize("defect", ["restricted", "superseded", "heading", "missing_document"])
def test_wrong_source_or_acl_rejected(frozen, sources, secured, defect):
    records = deepcopy(frozen[1])
    if defect == "restricted": records[0]["authorized_source_sections"] = records[58]["authorized_source_sections"]
    elif defect == "superseded": records[0]["authorized_source_sections"][0]["document_id"] = "REMOTE-001-FR-V1"
    elif defect == "heading": records[0]["authorized_source_sections"][0]["section_heading"] += " fabricated"
    else: records[0]["authorized_source_sections"][0]["document_id"] = "MISSING-999-FR-V1"
    contexts = {role: secured.authenticate(secured.sign(roles=[role]), role) for role in ("employee", "hr", "finance", "it_security")}
    with pytest.raises(AssertionError):
        _assert_sources(records, sources, contexts)


def test_development_reader_stays_fixed_and_rejects_frozen_or_combined_inputs(frozen):
    devraw = (ROOT / development.DATASET_PATH).read_bytes()
    assert development.DATASET_PATH == Path("eval/datasets/dev_candidates.jsonl")
    assert development.DAY == date(2026, 9, 1)
    assert len(development.read_cases(devraw)) == 20
    for raw in (frozen[0], devraw + frozen[0]):
        with pytest.raises(development.DiagnosticError):
            development.read_cases(raw)


@pytest.mark.parametrize("language", ["fr", "en", "ar"])
def test_runtime_prompt_path_cannot_read_heldout_gold(flow, monkeypatch, language):
    # Actual orchestration/client/guards with existing synthetic doubles. No
    # frozen question, gold fact, or label is sent to the mocked model.
    original = Path.open
    forbidden = {DATASET.resolve(), APPROVAL.resolve()}

    def guarded(path, *args, **kwargs):
        assert path.resolve() not in forbidden, "Runtime accessed frozen benchmark"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    response = flow.run(question="Explain this synthetic authorized fact.", language=language)
    assert response.status == "answer"
    chat = json.loads(next(c["body"] for c in flow.local.state.calls if c["path"] == "/api/chat"))
    user = json.loads(chat["messages"][1]["content"])
    assert set(user) == {"question", "language", "evidence"}
    assert user["question"] == "Explain this synthetic authorized fact."
    assert user["evidence"] == [{"chunk_id": f"E{i}", "text": p.text} for i, p in enumerate(flow.state.passages, 1)]
    assert all(set(item) == {"chunk_id", "text"} for item in user["evidence"])


def test_no_production_or_development_file_references_frozen_paths():
    paths = list((ROOT / "src").rglob("*.py")) + list((ROOT / "eval").glob("dev_*.py"))
    assert paths
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "held_out.jsonl" not in text and "held_out_annotation_approval.json" not in text
