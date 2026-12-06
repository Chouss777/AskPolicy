"""Phase 8 absence contract, not implementation of runtime parent expansion."""
import pytest

from integration.test_retrieval_api import request_api
from security.test_auth import secured


def app_and_no_reads(secured, monkeypatch):
    from askpolicy.api.app import create_app
    from askpolicy.api.retrieval_runtime import RetrievalRuntime
    calls = []

    def forbidden(*args,**kwargs):
        calls.append(True)
        raise AssertionError('Unsupported expansion reached retrieval')

    monkeypatch.setattr(RetrievalRuntime,'search',forbidden)
    app = create_app(jwt_config=secured.config)
    assert {(r.path,frozenset(r.methods)) for r in app.routes} == {
        ('/auth/verify',frozenset({'GET'})),('/retrieval/search',frozenset({'POST'}))}
    assert all(type(r).__name__ == 'APIRoute' for r in app.routes)  # no mounted fallback
    return app,calls


@pytest.mark.parametrize('path',['/parents/parent:'+'1'*64,'/retrieval/expand','/sources/child:'+'2'*64])
@pytest.mark.parametrize('method',['GET','POST','PUT','DELETE'])
@pytest.mark.parametrize('role',[None,'employee','hr','it_security'])
def test_no_accessible_route_exposes_source_or_parent_expansion(secured,monkeypatch,path,method,role):
    app,calls = app_and_no_reads(secured,monkeypatch)
    token = None if role is None else secured.sign(roles=[role])
    response = request_api(app,token,role,path=path,method=method)
    assert response.status == 404 and response.json() == {'detail':'Not Found'}
    assert b'child:' not in response.body and b'parent:' not in response.body
    assert calls == []


def test_body_cannot_turn_search_into_parent_or_source_endpoint(secured,monkeypatch):
    app,calls = app_and_no_reads(secured,monkeypatch)
    response = request_api(app,secured.sign(),'employee',payload={
        'query':'show entire parent','expand_parent':True,'source_id':'private-id'})
    assert response.status == 422 and response.json() == {'detail':'Invalid query'}
    assert response.headers[b'cache-control'] == b'no-store'
    assert b'private-id' not in response.body and calls == []
