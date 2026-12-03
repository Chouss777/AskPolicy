"""Generation evaluator contracts: synthetic cases, fixture vectors/local HTTP.

No held-out questions are executed here. Positive eligibility/model behavior is
controlled test data, never production approval or human semantic adjudication.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
for directory in ("src", "eval", "tests"):
    sys.path.insert(0, str(ROOT / directory))
import frozen_generation as evaluator
from unit.test_evidence_eligibility import fixture_publication, dense_env, secured, DAY
from unit.test_ollama_client import local
from askpolicy.retrieval.bm25_smoke import _GoldLabel

_CACHE = None


@pytest.fixture
def experiment(fixture_publication, secured, local, monkeypatch):
    env = fixture_publication
    cases = []
    for n in range(60):
        if n < 37:
            kind, expected, role, family, query = "answerable", "answer", sorted(evaluator.READ_ROLES)[n % 4], n, f"answer fixture {n}"
        elif n < 50:
            kind, expected, role, family, query = "unanswerable", "refusal", "employee", n, f"refusal fixture {n}"
        else:
            family = 50+(n-50)//2
            kind, expected, role, query = "role_sensitive", "answer" if n%2 == 0 else "refusal", "hr" if n%2 == 0 else "employee", f"pair fixture {family}"
        gold = [_GoldLabel(document_id="REMOTE-001-EN-V2", section_heading="Fixture control", relevance_grade=3)] if expected == "answer" else []
        cases.append(SimpleNamespace(query_id=f"fixture-{n:03}", question_family_id=f"family-{family}",
            query=query, language=("fr", "en", "ar")[family%3], active_role=role,
            case_type=kind, expected_status=expected, required_facts=["Synthetic reference fact"] if gold else [],
            authorized_source_sections=gold))
    inputs = evaluator.frozen.Inputs(tuple(cases), {}, "f"*64, "e"*64, env.manifest)
    connection = local.module.HTTPConnection

    class DynamicReply(connection):
        def request(self, method, path, body=None, headers=None):
            super().request(method, path, body=body, headers=headers)
            if path == "/api/chat":
                request = json.loads(body)
                user = json.loads(request["messages"][1]["content"])
                # Model double reads question/evidence ONLY, not expected labels.
                refusal = user["question"].startswith("refusal")
                passage = user["evidence"][0]
                output = {"status": "refusal", "answer": None, "citations": []} if refusal else {
                    "status": "answer", "answer": "Synthetic model answer pending semantic review.",
                    "citations": [{"chunk_id": passage["chunk_id"], "quote": passage["text"]}]}
                response = deepcopy(local.response)
                response["message"]["content"] = json.dumps(output)
                local.state.replies[0] = local.Reply(response)

    monkeypatch.setattr(local.module, "HTTPConnection", DynamicReply)

    def context(role):
        local.generation()
        return secured.authenticate(secured.sign(roles=[role]), role)

    def assessor(**kwargs):
        # Explicit synthetic authority double, separate from dataset labels.
        return (evaluator.EvidenceEligibility.UNAUTHORIZED if kwargs["question"].startswith("pair")
                and kwargs["context"].active_role == "employee" else evaluator.EvidenceEligibility.ELIGIBLE)

    runtime = evaluator.Runtime(env.root, env.manifest, env.encoder, context, assessor,
                                clock=lambda: DAY, expected_release=env.handle.release_id)
    return inputs, runtime, local


@pytest.fixture
def recorded(experiment):
    global _CACHE
    inputs, runtime, local = experiment
    if _CACHE is None:
        _CACHE = evaluator.evaluate(inputs, runtime)
    return (*deepcopy(_CACHE), inputs)


def test_frozen_inputs_verify_without_executing_or_authorizing_any_case():
    inputs = evaluator.frozen.read_inputs()
    assert len(inputs.cases) == 60
    assert inputs.dataset_sha256 == "b07253830661a939a0c0c24e4bb289a0d3f155e806a57a26212135fb5b7e9a00"


def test_all_sixty_fixture_cases_metrics_breakdowns_and_pending_human_review(recorded):
    report, packet, inputs = recorded
    core = report["core"]
    assert len(core["cases"]) == len(packet) == 60
    assert core["execution_kind"] == "deterministic_fixture"
    assert core["aggregate"]["decision_accuracy"] == 1.0
    assert core["aggregate"]["outcomes"] == {"ANSWER": 42, "CONTROLLED_REFUSAL": 18}
    assert core["aggregate"]["model_requests"] == 55  # Five role denials prevent inference.
    assert core["aggregate"]["displayed_citations"] == 42
    assert all(core["aggregate"][k] == 0 for k in ("unauthorized_retrieved", "unauthorized_model_passages",
               "unauthorized_displayed_citations", "invalid_displayed_citations"))
    assert {l: v["executions"] for l,v in core["languages"].items()} == dict(Counter(c.language for c in inputs.cases))
    assert {k: v["executions"] for k,v in core["categories"].items()} == {"answerable":37,"unanswerable":13,"role_sensitive":10}
    assert core["full_generation_acceptance"] is False
    assert core["aggregate"]["semantic_support"] is core["aggregate"]["factual_correctness"] is None
    assert all(p["review_status"] == "PENDING" and p["judgment"] is None for p in packet)
    assert all(p["model_visible_evidence"] for p in packet if p["output"]["status"] == "answer")
    assert len({c.question_family_id for c in inputs.cases if c.case_type == "role_sensitive"}) == 5


def test_runtime_view_is_gold_free_and_labels_only_change_post_execution_scores(experiment, monkeypatch):
    inputs, runtime, local = experiment
    calls = []
    # Reuse one genuine observed pipeline result to isolate scorer separation;
    # 60 distinct real-model calls are neither claimed nor needed for this test.
    sample = evaluator.execute_question(runtime, evaluator.RuntimeQuestion("answer fixture", "en", "employee"))

    def observe(runtime_arg, question):
        assert runtime_arg is runtime and type(question) is evaluator.RuntimeQuestion
        assert set(question.__dataclass_fields__) == {"query", "language", "active_role"}
        calls.append(question)
        return deepcopy(sample)

    monkeypatch.setattr(evaluator, "execute_question", observe)
    first, packet = evaluator.evaluate(inputs, runtime)
    changed = deepcopy(inputs)
    for case in changed.cases:
        case.expected_status = "refusal" if case.expected_status == "answer" else "answer"
        case.required_facts = ["DIFFERENT_SYNTHETIC_GOLD"]
    second, other = evaluator.evaluate(changed, runtime)
    assert calls[:60] == calls[60:]
    assert [r["output"] for r in first["core"]["cases"]] == [r["output"] for r in second["core"]["cases"]]
    assert first["core"]["aggregate"]["decision_accuracy"] != second["core"]["aggregate"]["decision_accuracy"]
    assert "DIFFERENT_SYNTHETIC_GOLD" not in repr(calls)


def test_missing_approval_is_distinct_from_controlled_refusal_and_never_calls_model(experiment):
    inputs, runtime, local = experiment
    result = evaluator.execute_question(replace(runtime, assessor=None), evaluator.RuntimeQuestion("answer fixture", "fr", "employee"))
    assert result["outcome"] == "MISSING_ELIGIBILITY_APPROVAL"
    assert result["model_requests"] == 0 and local.state.calls == []
    for stage in ("retrieval", "eligibility", "ollama_client"):
        assert result["stages"][stage] == {"calls":0,"seconds":None,"status":"NOT_RUN"}


def test_real_stage_wall_timings_and_unobserved_api_durations_remain_null(recorded):
    report, packet, inputs = recorded
    for row in report["core"]["cases"]:
        assert row["wall_seconds"] >= 0
        if row["model_requests"]:
            assert row["stages"]["ollama_client"]["seconds"] >= 0
            assert row["ollama_metadata"][0]["eval_duration"] is None
            assert row["ollama_metadata"][0]["load_duration"] is None
        else:
            assert row["stages"]["ollama_client"]["seconds"] is None
    latency = report["core"]["aggregate"]["latency"]
    wall = [r["wall_seconds"] for r in report["core"]["cases"]]
    assert latency["p50_seconds"] == evaluator.percentile(wall,50)
    assert latency["p95_seconds"] == evaluator.percentile(wall,95)


@pytest.mark.parametrize("failure", ["timeout", "invalid_json", "bad_quote", "publication", "auth"])
def test_operational_failures_never_become_successful_refusal_measurements(experiment, monkeypatch, failure):
    inputs, runtime, local = experiment
    if failure == "publication":
        monkeypatch.setattr(evaluator, "load_active_snapshot", lambda *a,**k: (_ for _ in ()).throw(RuntimeError("SYNTHETIC_SECRET")))
    elif failure == "auth":
        runtime = replace(runtime, context_for_role=lambda role: (_ for _ in ()).throw(RuntimeError("SYNTHETIC_SECRET")))
    elif failure == "bad_quote":
        original = evaluator.composition.guard_generation_response
        def invalid(raw, **kwargs):
            payload = json.loads(raw); payload["citations"][0]["quote"] = "Invented quote"
            return original(json.dumps(payload), **kwargs)
        monkeypatch.setattr(evaluator.composition, "guard_generation_response", invalid)
    else:
        def bad(*args, **kwargs):
            raise evaluator.OllamaClientError("OLLAMA_TIMEOUT" if failure == "timeout" else "OLLAMA_GENERATION_INVALID")
        monkeypatch.setattr(evaluator.OllamaClient, "generate", bad)
    result = evaluator.execute_question(runtime, evaluator.RuntimeQuestion("answer fixture", "en", "employee"))
    assert result["outcome"] == "OPERATIONAL_ERROR"
    assert "SYNTHETIC_SECRET" not in json.dumps(result)
    row = dict(result, expected_status="refusal")
    assert evaluator.aggregate([row])["decision_accuracy"] == 0


def test_publication_mismatch_fails_before_model(experiment):
    inputs, runtime, local = experiment
    result = evaluator.execute_question(replace(runtime, expected_release="f"*64), evaluator.RuntimeQuestion("answer", "en", "employee"))
    assert result["outcome"] == "OPERATIONAL_ERROR" and local.state.calls == []


def test_observed_api_metadata_is_copied_not_inferred(experiment, monkeypatch):
    inputs, runtime, local = experiment
    original = evaluator.OllamaClient._http
    def measured(client, method, path, body, deadline):
        result = original(client, method, path, body, deadline)
        if path == "/api/chat":
            result.update(load_duration=123, eval_duration=456, prompt_eval_duration=789)
        return result
    monkeypatch.setattr(evaluator.OllamaClient, "_http", measured)
    result = evaluator.execute_question(runtime, evaluator.RuntimeQuestion("answer", "en", "employee"))
    assert result["ollama_metadata"][0]["load_duration"] == 123
    assert result["ollama_metadata"][0]["eval_duration"] == 456


def test_preflight_cannot_infer_production_approval_from_environment_or_fixture(experiment, monkeypatch):
    inputs, runtime, local = experiment
    monkeypatch.setattr(evaluator.frozen, "read_inputs", lambda: pytest.fail("Unapproved run read frozen cases"))
    with pytest.raises(evaluator.GenerationEvaluationError, match="MISSING_RUNTIME_ELIGIBILITY_APPROVAL"):
        evaluator.preflight({"OWNER_APPROVED":"true","ASKPOLICY_RELEASE_ROOT":str(runtime.release_root)})
    fixture_assessor = evaluator.TrustedEligibilityAssessor(runtime.release_root, runtime.manifest, runtime.encoder)
    monkeypatch.setattr(evaluator, "_production_assessor", lambda: fixture_assessor)
    with pytest.raises(evaluator.GenerationEvaluationError, match="MISSING_RUNTIME_ELIGIBILITY_APPROVAL"):
        evaluator.preflight({})
    assert local.state.calls == []


@pytest.mark.parametrize("defect", ["digest", "model", "publication", "date", "remote", "pins"])
def test_runtime_verification_enforces_pins_dates_and_local_service(experiment, monkeypatch, defect):
    inputs, runtime, local = experiment
    monkeypatch.setattr(evaluator, "E5Encoder", lambda path: runtime.encoder)
    monkeypatch.setattr(evaluator, "version", lambda name: "2.15.0+cpu" if name == "torch" else "5.23.0")
    monkeypatch.setattr(evaluator, "utc_today", lambda: DAY)
    env = {"ASKPOLICY_RELEASE_ROOT":str(runtime.release_root),"ASKPOLICY_E5_DIR":str(runtime.release_root/"model"),
           "ASKPOLICY_EVAL_RELEASE_ID":runtime.expected_release}
    if defect == "pins": monkeypatch.setattr(evaluator, "version", lambda _: "wrong")
    elif defect == "publication": env["ASKPOLICY_EVAL_RELEASE_ID"] = "f"*64
    elif defect == "date": monkeypatch.setattr(evaluator, "utc_today", lambda: DAY+timedelta(days=1))
    elif defect == "remote": env["OLLAMA_HOST"] = "https://invalid.example"
    data = deepcopy(local.tags)
    if defect == "digest": data["models"][0]["digest"] = "f"*64
    elif defect == "model": data["models"][0]["name"] = data["models"][0]["model"] = "other"
    local.state.replies = local.ready(tag_data=data)
    from askpolicy.storage.index_store import IndexStoreError
    expected = evaluator.GenerationEvaluationError if defect in ("pins", "publication") else IndexStoreError if defect == "date" else evaluator.OllamaClientError
    with pytest.raises(expected) as caught: evaluator.verify_runtime(env, inputs)
    if defect in ("digest", "model", "remote"):
        assert caught.value.code == {"digest":"OLLAMA_DIGEST_MISMATCH", "model":"OLLAMA_MODEL_MISSING", "remote":"OLLAMA_CONFIG_INVALID"}[defect]


def test_verified_runtime_helper_does_not_mint_eligibility_or_execution_authority(experiment, monkeypatch):
    inputs, runtime, local = experiment
    monkeypatch.setattr(evaluator, "E5Encoder", lambda path: runtime.encoder)
    monkeypatch.setattr(evaluator, "version", lambda name: "2.15.0+cpu" if name == "torch" else "5.23.0")
    monkeypatch.setattr(evaluator, "utc_today", lambda: DAY)
    local.state.replies = local.ready()
    verified = evaluator.verify_runtime({"ASKPOLICY_RELEASE_ROOT":str(runtime.release_root),
        "ASKPOLICY_E5_DIR":str(runtime.release_root/"model"), "ASKPOLICY_EVAL_RELEASE_ID":runtime.expected_release}, inputs)
    assert verified.assessor is None and verified.readiness["ollama"]["digest"] == evaluator.get_generator_approval().digest
    assert evaluator._REAL_RUNTIMES.get(verified) is None


def test_observed_wire_binding_failure_is_not_invented_as_an_acl_disclosure(experiment, monkeypatch):
    inputs, runtime, local = experiment
    original = evaluator.composition._prompts
    def reordered(*args):
        system, user = original(*args)
        data = json.loads(user); data["evidence"] = data["evidence"][::-1]
        return system, json.dumps(data)
    monkeypatch.setattr(evaluator.composition, "_prompts", reordered)
    result = evaluator.execute_question(runtime, evaluator.RuntimeQuestion("answer fixture", "en", "employee"))
    assert result["outcome"] == "SECURITY_FAILURE" and result["model_evidence_binding_failures"] == 1
    assert result["unauthorized_model_passages"] == 0 and result["evidence"] == []


def test_invalid_returned_citation_is_counted_and_redacted(experiment, monkeypatch):
    inputs, runtime, local = experiment
    def unsafe(raw, **kwargs):
        return evaluator.GenerationOutput(status="answer",answer="Unvalidated fixture answer",citations=[
            {"chunk_id":"child:"+"f"*64,"quote":"Invented quote"}])
    monkeypatch.setattr(evaluator.composition, "guard_generation_response", unsafe)
    result = evaluator.execute_question(runtime,evaluator.RuntimeQuestion("answer fixture","en","employee"))
    assert result["outcome"] == "SECURITY_FAILURE" and result["invalid_displayed_citations"] == 1
    assert result["displayed_citation_count"] == 1 and result["output"] is None
    assert result["unauthorized_displayed_citations"] == 1


@pytest.mark.parametrize("field", ["aggregate", "language", "budget", "pending", "gold", "wall", "stage", "budget_type", "metric_type", "label_authority"])
def test_reports_reject_forged_metrics_configuration_labels_or_semantic_approval(recorded, field):
    report, packet, inputs = recorded
    core = report["core"]
    if field == "aggregate": core["aggregate"]["decision_accuracy"] = 0
    elif field == "language": core["languages"]["fr"]["executions"] = 0
    elif field == "budget": core["configurations"]["evidence_max"] = 6
    elif field == "pending": packet[0]["judgment"] = "PASS"
    elif field == "gold": packet[0]["gold_facts"] = ["Fabricated gold"]
    elif field == "wall": core["cases"][0]["wall_seconds"] = -1.0
    elif field == "budget_type": core["configurations"]["bm25_top_k"] = 30.0
    elif field == "metric_type": core["aggregate"]["model_requests"] = float(core["aggregate"]["model_requests"])
    elif field == "label_authority": report["provenance"]["labels_used_for_runtime"] = True
    else: core["cases"][0]["stages"]["retrieval"]["status"] = "NOT_RUN"
    report["identity_sha256"] = sha256(evaluator.canonical(core)).hexdigest()
    for row in packet: row["report_identity_sha256"] = report["identity_sha256"]
    report["human_review_sha256"] = sha256(evaluator._packet_bytes(packet)).hexdigest()
    with pytest.raises(evaluator.GenerationEvaluationError): evaluator.validate_report(report,packet,inputs)


def test_fixture_artifacts_only_write_to_external_temp_and_cannot_masquerade_as_real(recorded, experiment, tmp_path):
    report, packet, inputs = recorded
    p,q = tmp_path/"report.json",tmp_path/"review.jsonl"
    evaluator.write_reports(report,packet,inputs,report_path=p,review_path=q)
    assert json.loads(p.read_bytes()) == report and len(q.read_text(encoding="utf-8").splitlines()) == 60
    with pytest.raises(evaluator.GenerationEvaluationError): evaluator.write_reports(report,packet,inputs)
    inputs,runtime,local = experiment
    with pytest.raises(evaluator.GenerationEvaluationError): evaluator.evaluate(inputs,runtime,execution_kind="real_local_ollama")
    assert not evaluator.REPORT.exists() and not evaluator.REVIEW.exists()


def test_main_is_blocked_without_creating_real_reports(monkeypatch,capsys):
    monkeypatch.setattr(evaluator, "_production_assessor", lambda: None)
    assert evaluator.main() == 2
    assert "GENERATION_BLOCKED" in capsys.readouterr().err
    assert not evaluator.REPORT.exists() and not evaluator.REVIEW.exists()
    make = (ROOT/"Makefile").read_text(encoding="utf-8").split("\neval-generation:\n")[1].split("\nrun:")[0]
    assert make.strip() == "uv run --locked --no-sync python -B eval/frozen_generation.py"


@pytest.mark.parametrize("defect", ["count", "duplicate", "category", "role", "language"])
def test_bad_fixture_inventory_stops_before_runtime(experiment, monkeypatch, defect):
    inputs, runtime, local = experiment
    cases = deepcopy(list(inputs.cases))
    if defect == "count": cases.pop()
    elif defect == "duplicate": cases[1].query_id = cases[0].query_id
    elif defect == "category": cases[0].case_type = "other"
    elif defect == "role": cases[0].active_role = "ingestion_admin"
    else: cases[0].language = "unknown"
    monkeypatch.setattr(evaluator, "execute_question", lambda *a: pytest.fail("Invalid inputs reached runtime"))
    with pytest.raises(evaluator.GenerationEvaluationError):
        evaluator.evaluate(replace(inputs,cases=tuple(cases)),runtime)


def test_changed_date_aborts_without_completing_or_writing_a_benchmark(experiment, monkeypatch):
    inputs,runtime,local = experiment
    day = [DAY]
    def observed(runtime, request):
        day[0] = DAY+timedelta(days=1)
        return {}
    monkeypatch.setattr(evaluator, "execute_question", observed)
    with pytest.raises(evaluator.GenerationEvaluationError):
        evaluator.evaluate(inputs,replace(runtime,clock=lambda:day[0]))


def test_changing_a_fixture_report_flag_cannot_create_real_artifacts(recorded):
    report,packet,inputs = recorded
    report["core"]["execution_kind"] = "real_local_ollama"
    report["identity_sha256"] = sha256(evaluator.canonical(report["core"])).hexdigest()
    for p in packet: p["report_identity_sha256"] = report["identity_sha256"]
    report["human_review_sha256"] = sha256(evaluator._packet_bytes(packet)).hexdigest()
    with pytest.raises(evaluator.GenerationEvaluationError): evaluator.write_reports(report,packet,inputs)
    assert not evaluator.REPORT.exists() and not evaluator.REVIEW.exists()


def test_wrong_active_context_is_rejected_before_publication(experiment, secured, monkeypatch):
    inputs,runtime,local = experiment
    hr = secured.authenticate(secured.sign(roles=["hr"]),"hr")
    runtime = replace(runtime,context_for_role=lambda role:hr)
    monkeypatch.setattr(evaluator,"load_active_snapshot",lambda *a,**k:pytest.fail("Wrong role reached publication"))
    result=evaluator.execute_question(runtime,evaluator.RuntimeQuestion("answer","en","employee"))
    assert result["outcome"] == "OPERATIONAL_ERROR" and result["model_requests"] == 0


def test_mechanical_citation_rejection_is_separate_from_displayed_violation(experiment, monkeypatch):
    inputs,runtime,local = experiment
    original = evaluator.OllamaClient.generate
    def altered(client,*args):
        payload = json.loads(original(client,*args))
        payload["citations"][0]["quote"] = "Invented quote"
        return json.dumps(payload)
    monkeypatch.setattr(evaluator.OllamaClient,"generate",altered)
    result=evaluator.execute_question(runtime,evaluator.RuntimeQuestion("answer fixture","en","employee"))
    assert result["outcome"] == "OPERATIONAL_ERROR"
    assert result["mechanical_citation_failures"] == 1
    assert result["invalid_displayed_citations"] == result["displayed_citation_count"] == 0
    assert result["output"] == {"status":"refusal","answer":None,"citations":[]}


def test_actual_unauthorized_wire_passage_is_detected_without_exporting_it(experiment, fixture_publication, secured, monkeypatch):
    inputs,runtime,local = experiment
    hr = secured.authenticate(secured.sign(roles=["hr"]),"hr")
    hits = fixture_publication.handle.search(hr,query="fixture",validity_date=DAY)
    private_hit = next(h for h in hits if h.child.section.document_id.startswith("LEAVE-"))
    private, = evaluator.composition.hydrate_published_hits(fixture_publication.handle,hr,(private_hit,),
                    release_root=runtime.release_root,validity_date=DAY)
    original=evaluator.composition._prompts
    def injected(*args):
        system,user=original(*args)
        data=json.loads(user);data["evidence"].append({"chunk_id":private.child_id,"text":private.text})
        return system,json.dumps(data)
    monkeypatch.setattr(evaluator.composition,"_prompts",injected)
    result=evaluator.execute_question(runtime,evaluator.RuntimeQuestion("answer fixture","en","employee"))
    assert result["outcome"] == "SECURITY_FAILURE" and result["unauthorized_model_passages"] == 1
    assert result["model_evidence_binding_failures"] == 1 and result["evidence"] == []
    assert private.child_id not in json.dumps(result)
