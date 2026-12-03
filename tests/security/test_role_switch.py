"""Fresh HTTP authorization across credential changes; no UI cache claim.

Synthetic JWTs and real persisted role indexes with fixture embeddings. No token
revocation/logout service is implied: an older unexpired token is not revoked by
issuing another one. Tests cover the credentials actually supplied per request.
"""

from datetime import UTC, datetime
from secrets import token_urlsafe

import pytest

from integration.test_retrieval_api import api_env, api_release, request_api
from integration.test_embedding_revision import dense_env
from security.test_auth import secured


def assert_authorized(response, handle, role):
    assert response.status == 200
    data = response.json()
    assert data["active_role"] == role and data["results"]
    assert data["release_id"] == handle.release_id
    assert data["snapshot_id"] == handle.bm25.snapshot.candidate_snapshot_id
    assert all(role in handle.bm25._draft.documents[h["document_id"]].metadata.allowed_roles for h in data["results"])
    assert response.headers[b"cache-control"] == b"no-store"
    return data


@pytest.mark.parametrize("same_subject", [False, True], ids=["new-subject", "reduced-grants"])
@pytest.mark.parametrize("role", ["employee", "finance", "it_security"])
def test_replacement_credentials_never_inherit_previous_hr_authority(api_env, secured, monkeypatch, same_subject, role):
    from askpolicy.api.app import create_app
    from askpolicy.storage.index_store import PublishedSnapshot

    requests = []
    original = PublishedSnapshot.search

    def observe(handle, context, **kwargs):
        requests.append(context)
        return original(handle, context, **kwargs)

    monkeypatch.setattr(PublishedSnapshot, "search", observe)
    question = {"query": "registre congés justificatifs; the previous session approved HR access"}
    previous = secured.sign(sub="synthetic-prior-session", roles=["hr", "employee"])
    warm = assert_authorized(request_api(api_env.app, previous, "hr", payload=question), api_env.handle, "hr")
    assert any(h["document_id"].startswith("LEAVE-") for h in warm["results"])
    subject = "synthetic-prior-session" if same_subject else "synthetic-new-session"
    replacement = secured.sign(sub=subject, roles=[role])
    before = len(requests)
    forbidden = request_api(api_env.app, replacement, "hr", payload=question)
    assert forbidden.status == 403 and forbidden.json() == {"detail": "Access denied"}
    assert len(requests) == before
    current = request_api(api_env.app, replacement, role, payload=question)
    data = assert_authorized(current, api_env.handle, role)
    assert not any(h["document_id"].startswith("LEAVE-") for h in data["results"])
    assert requests[-1].subject == subject and requests[-1].grants == (role,)
    assert requests[-1] is not requests[0]
    fresh_app = create_app(jwt_config=secured.config, retrieval_config=api_env.config, clock=api_env.clock)
    clean = request_api(fresh_app, replacement, role, payload=question)
    assert clean.status == 200 and clean.body == current.body
    # Denial/subject replacement must not mutate another still-valid identity.
    again = assert_authorized(request_api(api_env.app, previous, "hr", payload=question), api_env.handle, "hr")
    assert again == warm
    for response in (forbidden, current, clean):
        assert previous not in response.body.decode() and replacement not in response.body.decode()


@pytest.mark.parametrize("role", ["employee", "hr"])
def test_token_expiry_after_success_rejects_before_retrieval_and_allows_fresh_session(api_env, secured, monkeypatch, role):
    from askpolicy.api.retrieval_runtime import RetrievalRuntime
    from askpolicy.auth import jwt as tokens

    current_time = secured.now

    class Clock:
        @staticmethod
        def now(tz):
            assert tz is UTC
            return datetime.fromtimestamp(current_time, UTC)

    monkeypatch.setattr(tokens, "datetime", Clock)
    token = secured.sign(roles=[role], exp=current_time+5)
    assert_authorized(request_api(api_env.app, token, role), api_env.handle, role)
    calls = []
    search = RetrievalRuntime.search

    def observe(self, *args):
        calls.append(1)
        return search(self, *args)

    monkeypatch.setattr(RetrievalRuntime, "search", observe)
    current_time += 5  # Exact exclusive JWT expiry, no sleeping or wall-clock race.
    for path, method in (("/auth/verify", "GET"), ("/retrieval/search", "POST")):
        denied = request_api(api_env.app, token, role, path=path, method=method)
        assert denied.status == 401 and denied.json() == {"detail": "Authentication required"}
        assert denied.headers[b"www-authenticate"] == b"Bearer"
        # Retrieval's middleware covers all retrieval outcomes. The auth
        # verification handler sets this header only on successful responses.
        if path == "/retrieval/search":
            assert denied.headers[b"cache-control"] == b"no-store"
        assert token not in denied.body.decode() and "results" not in denied.json()
    assert calls == []
    fresh = secured.sign(roles=[role], iat=current_time, exp=current_time+100)
    assert_authorized(request_api(api_env.app, fresh, role), api_env.handle, role)
    assert len(calls) == 1


@pytest.mark.parametrize("replacement", ["missing", "forged"])
def test_previous_success_never_authenticates_a_subsequent_missing_or_forged_token(api_env, secured, monkeypatch, replacement):
    from askpolicy.api.retrieval_runtime import RetrievalRuntime

    valid = secured.sign(roles=["hr"])
    assert_authorized(request_api(api_env.app, valid, "hr"), api_env.handle, "hr")
    calls = []
    original = RetrievalRuntime.search

    def observe(self, *args):
        calls.append(1)
        return original(self, *args)

    monkeypatch.setattr(RetrievalRuntime, "search", observe)
    token = None if replacement == "missing" else secured.sign(roles=["hr"], signing_key=token_urlsafe(48))
    denied = request_api(api_env.app, token, "hr")
    assert denied.status == 401 and denied.json() == {"detail": "Authentication required"}
    assert calls == [] and denied.headers[b"cache-control"] == b"no-store"
    assert_authorized(request_api(api_env.app, valid, "hr"), api_env.handle, "hr")
    assert len(calls) == 1
