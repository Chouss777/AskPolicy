"""Cross-boundary canaries at DEBUG level; no real credentials or model calls."""

import json
import logging

import pytest

from integration.test_generation_pipeline import flow
from security.test_auth import secured
from unit.test_ollama_client import local


@pytest.mark.parametrize("outcome", ["answer", "invalid_json", "invalid_citation", "transport", "denial"])
def test_pipeline_outcomes_never_emit_credentials_prompts_evidence_or_answers(flow, caplog, capsys, outcome):
    caplog.set_level(logging.DEBUG)
    token = flow.secured.sign()
    secret = flow.secured.key
    password = "SYNTHETIC_PASSWORD_CANARY_128"
    restricted = "SYNTHETIC_RESTRICTED_PASSAGE_CANARY_128"
    answer = "SYNTHETIC_GENERATED_ANSWER_CANARY_128"
    question = "SYNTHETIC_COMPLETE_PROMPT_CANARY_128 " + token + " " + secret + " " + password
    flow.seed((restricted,))
    payload = json.loads(flow.state.raw)
    payload["answer"] = answer
    flow.state.raw = json.dumps(payload)
    if outcome == "invalid_json":
        flow.state.raw = "not-json " + answer
    elif outcome == "invalid_citation":
        payload["citations"][0]["quote"] = "FABRICATED_QUOTE_CANARY_128"
        flow.state.raw = json.dumps(payload)
    elif outcome == "transport":
        flow.local.state.request_error = TimeoutError(question + restricted + answer)
    elif outcome == "denial":
        flow.state.decision = flow.module.EvidenceEligibility.UNAUTHORIZED

    result = flow.run(question=question, language="en")
    if outcome == "answer":
        assert result.answer == answer and result.citations[0].quote == restricted
    else:
        assert result.model_dump() == {"status": "refusal", "answer": None, "citations": []}
    if outcome == "denial":
        assert flow.local.state.calls == []
    elif outcome == "transport":
        assert flow.local.state.calls  # The transport error was actually exercised.
    else:
        chat = json.loads(next(c["body"] for c in flow.local.state.calls if c["path"] == "/api/chat"))
        data = json.loads(chat["messages"][1]["content"])
        assert data["question"] == question and data["evidence"][0]["text"] == restricted
    captured = capsys.readouterr()
    emitted = caplog.text + captured.out + captured.err
    for canary in (token, secret, password, question, restricted, answer, "FABRICATED_QUOTE_CANARY_128"):
        assert canary not in emitted
    # Records can carry sensitive args/exception state even if the rendered message hides them.
    assert caplog.records == []
    assert captured.out == captured.err == ""
