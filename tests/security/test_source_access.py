"""Unsupported HTTP source probes, not acceptance of a source-text endpoint.

Real ASGI requests compare existing restricted IDs with absent IDs. Uniform 404
is evidence of the bounded current surface only, not authentication of a future
source route. Published fixture indexes use controlled embeddings, no inference.
"""

import logging

import pytest

from integration.test_retrieval_api import api_env, api_release, request_api
from integration.test_embedding_revision import dense_env
from security.test_auth import secured


@pytest.mark.parametrize("prefix", ["/sources/", "/source/", "/retrieval/source/"])
@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("credential", ["missing", "employee", "hr", "expired", "admin"])
def test_unsupported_source_ids_are_indistinguishable_and_never_read_evidence(
    api_env, dense_env, secured, monkeypatch, caplog, prefix, method, credential,
):
    from askpolicy.api.retrieval_runtime import RetrievalRuntime
    from askpolicy.retrieval import evidence_hydration
    from askpolicy.storage import publication

    caplog.set_level(logging.DEBUG)
    handle = api_env.handle
    private = next(child for child in handle.bm25._draft.children.values()
                   if child.section.document_id == "LEAVE-001-FR-V2")
    document = private.document.metadata
    assert document.allowed_roles == ("hr",)
    private_texts = [row[0] for row in dense_env.db.execute(
        "SELECT text FROM draft_children WHERE document_id = ?", (document.document_id,))]
    assert private_texts and all(text.strip() for text in private_texts)
    missing_doc = "ABSENT-999-FR-V1"
    missing_child = "child:" + "f" * 64
    assert missing_doc not in handle.bm25._draft.documents
    assert missing_child not in handle.bm25._draft.children
    original_routes = {(r.path, frozenset(r.methods)) for r in api_env.app.routes}

    # Positive control: the actual shared authentication route is working.
    control = request_api(api_env.app, secured.sign(roles=["hr"]), "hr", path="/auth/verify", method="GET")
    assert control.status == 200 and control.json() == {"authenticated": True, "active_role": "hr"}
    token, role = None, "employee"
    if credential in ("employee", "hr"):
        role = credential
        token = secured.sign(roles=[role])
    elif credential == "expired":
        token = secured.sign(roles=["hr"], iat=secured.now-120, exp=secured.now-1)
        role = "hr"
    elif credential == "admin":
        token = secured.sign(roles=[], capabilities=["ingestion_admin"])
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(1)
        raise AssertionError("Unsupported source probe reached data access")

    monkeypatch.setattr(RetrievalRuntime, "search", forbidden)
    monkeypatch.setattr(RetrievalRuntime, "_load_encoder", forbidden)
    monkeypatch.setattr(publication, "load_active_snapshot", forbidden)
    monkeypatch.setattr(evidence_hydration, "hydrate_published_hits", forbidden)
    responses = []
    for identifier in (private.section.document_id, missing_doc, private.child_id, missing_child):
        response = request_api(api_env.app, token, role, path=prefix+identifier, method=method,
                               payload={"document_id": identifier, "active_role": "hr", "owner_approved": True})
        assert response.status == 404 and response.json() == {"detail": "Not Found"}
        responses.append(response)
        if prefix.startswith("/retrieval/"):
            assert response.headers[b"cache-control"] == b"no-store"
        visible = response.body.decode() + repr(response.headers) + caplog.text
        for secret in (private.child_id, document.document_id, document.title, secured.key, token or "unused-canary"):
            assert secret not in visible
        assert not any(text in visible for text in private_texts)
    assert len({r.body for r in responses}) == 1
    assert calls == []
    assert {(r.path, frozenset(r.methods)) for r in api_env.app.routes} == original_routes == {
        ("/auth/verify", frozenset({"GET"})), ("/retrieval/search", frozenset({"POST"})),
    }
