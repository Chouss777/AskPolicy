"""Real shared JWT boundary, guarded pipeline and HTTP serialization; synthetic I/O."""
import copy
from datetime import UTC, datetime
import json

import pytest

from integration.test_generation_pipeline import flow, local, secured, wire_reply, DAY
from integration.test_retrieval_api import request_api


def configured(flow,monkeypatch):
    from askpolicy.api.app import create_app
    from askpolicy.api.retrieval_runtime import RetrievalRuntime
    monkeypatch.setattr(RetrievalRuntime,'_load_snapshot',lambda self,*args: flow.handle)
    return create_app(jwt_config=flow.secured.config,clock=lambda:DAY,generation_pipeline=flow.pipeline)


def prime(flow):
    reply = copy.deepcopy(flow.local.response)
    reply['message']['content'] = wire_reply(flow.state.raw,flow.state.passages)
    flow.local.generation(result=reply)


def query(app,flow,**changes):
    return request_api(app,flow.secured.sign(),'employee',payload={
        'query':'Is a synthetic review permitted?','language':'en','response_mode':'generation',**changes})


def test_opt_in_session_identity_comes_only_from_signed_subject(secured):
    from askpolicy.api.app import create_app
    app = create_app(jwt_config=secured.config)
    token = secured.sign(sub='<b>Synthetic identity</b>',roles=['employee'])
    old = request_api(app,token,'employee',path='/auth/verify',method='GET')
    assert old.json() == {'authenticated':True,'active_role':'employee'}
    current = request_api(app,token,'employee',path='/auth/verify',method='GET',query=b'display_identity=true')
    assert current.json() == {'authenticated':True,'active_role':'employee','display_identity':'<b>Synthetic identity</b>'}
    assert current.headers[b'cache-control'] == b'no-store'


def test_default_generation_refuses_without_loading_or_inference(secured,monkeypatch):
    from askpolicy.api.app import create_app
    from askpolicy.api.retrieval_runtime import RetrievalRuntime
    monkeypatch.setattr(RetrievalRuntime,'_load_encoder',lambda *a:pytest.fail('default deny loaded model'))
    app = create_app(jwt_config=secured.config)
    response = request_api(app,secured.sign(),'employee',payload={'query':'Any question','language':'fr','response_mode':'generation'})
    assert response.status == 200
    assert response.json() == dict(active_role='employee',display_identity=secured.claims()['sub'],
        status='refusal',validation_status='refused',answer=None,refusal_reason='unavailable',citations=[],release_id=None,snapshot_id=None)
    assert response.headers[b'cache-control'] == b'no-store'


def test_positive_response_uses_exact_selected_guarded_quotes_and_metadata(flow,monkeypatch):
    app = configured(flow,monkeypatch); prime(flow)
    response = query(app,flow)
    assert response.status == 200
    value = response.json()
    assert value['status']=='answer' and value['validation_status']=='validated' and value['refusal_reason'] is None
    assert value['display_identity']==flow.context.subject and value['release_id']==flow.handle.release_id
    assert value['snapshot_id']==flow.state.passages[0].snapshot_id
    assert value['answer'] == json.loads(flow.state.raw)['answer']
    assert value['citations'] == [dict(chunk_id=flow.state.passages[0].child_id,quote=flow.state.passages[0].text,
        document_id=flow.state.hits[0].child.document.metadata.document_id,document_title='Synthetic review',section_heading='Synthetic')]
    assert len(flow.state.hydrations)==2


@pytest.mark.parametrize('defect',['quote','id','role','snapshot','conflict','version','unavailable','unapproved'])
def test_any_failure_returns_same_non_disclosing_refusal(flow,monkeypatch,defect):
    from dataclasses import replace
    if defect in ('quote','id'):
        raw = json.loads(flow.state.raw)
        raw['citations'][0]['quote' if defect=='quote' else 'chunk_id'] = 'private-canary'
        flow.state.raw = json.dumps(raw)
    elif defect in ('role','snapshot'):
        flow.state.passages = (replace(flow.state.passages[0],**({'active_role':'hr'} if defect=='role' else {'snapshot_id':'f'*64})),)
    elif defect in ('conflict','version'):
        flow.state.decision = getattr(flow.module.EvidenceEligibility,'UNRESOLVED_CONFLICT' if defect=='conflict' else 'UNCERTAIN_VALIDITY')
    elif defect=='unavailable':
        flow.state.errors['hydrate'] = ValueError('private-canary')
    else:
        object.__setattr__(flow.pipeline,'assess_eligibility',None)
    app = configured(flow,monkeypatch); prime(flow)
    response = query(app,flow)
    assert response.status==200
    value = response.json()
    assert value == dict(active_role='employee',display_identity=flow.context.subject,status='refusal',
        validation_status='refused',answer=None,refusal_reason='unavailable',citations=[],release_id=None,snapshot_id=None)
    assert b'private-canary' not in response.body and b'Synthetic review' not in response.body


@pytest.mark.parametrize('payload',[
    {'active_role':'hr'},{'owner_approved':True},{'chunk_id':'child:'+'f'*64},
    {'source_id':'private'},{'expand_parent':True},{'language':'de'},
])
def test_generation_body_cannot_grant_authority_or_source_access(flow,monkeypatch,payload):
    app = configured(flow,monkeypatch)
    assert query(app,flow,**payload).status==422
    assert flow.state.searches==[] and flow.local.state.calls==[]


def test_expiry_during_blocking_generation_discards_valid_answer(flow,monkeypatch):
    from askpolicy.api.generation_runtime import GenerationRuntime
    from askpolicy.auth import jwt as tokens
    original = GenerationRuntime.respond
    def expire(self,*args):
        result = original(self,*args)
        class Expired:
            @staticmethod
            def now(tz):
                return datetime.fromtimestamp(flow.secured.now+1000,tz=UTC)
        monkeypatch.setattr(tokens,'datetime',Expired)
        return result
    monkeypatch.setattr(GenerationRuntime,'respond',expire)
    app = configured(flow,monkeypatch); prime(flow)
    response = query(app,flow)
    assert response.status==401 and b'Synthetic review' not in response.body


@pytest.mark.parametrize('token,role,status',[(None,'employee',401),('employee','hr',403)])
def test_generation_uses_same_real_dependency_before_data_access(flow,monkeypatch,token,role,status):
    app = configured(flow,monkeypatch)
    signed = None if token is None else flow.secured.sign()
    response = request_api(app,signed,role,payload={'query':'Any','language':'en','response_mode':'generation'})
    assert response.status==status and flow.state.searches==[] and flow.local.state.calls==[]
