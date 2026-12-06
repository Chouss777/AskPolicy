"""HTTP shape acceptance first; authorization/mechanical checks tested separately."""
import json

import pytest
from pydantic import ValidationError

from askpolicy.api.generation_response import GenerationQuery, QueryResponse, SessionResponse


def response():
    return dict(active_role='hr', display_identity='synthetic-reviewer', status='answer',
                validation_status='validated', answer='Synthetic answer.', refusal_reason=None,
                release_id='a'*64, snapshot_id='b'*64, citations=({
                    'chunk_id':'child:'+'c'*64,'quote':'  Verbatim é العربية.\n',
                    'document_id':'FIXTURE-999-EN-V1','document_title':'Synthetic policy',
                    'section_heading':'4. Synthetic section'},))


def test_strict_answer_and_json_roundtrip_preserve_quotes():
    value = QueryResponse.model_validate(response())
    assert value.citations[0].quote == '  Verbatim é العربية.\n'
    assert QueryResponse.model_validate_json(value.model_dump_json()) == value


@pytest.mark.parametrize('changes',[
    {'answer':None}, {'answer':' \n'}, {'citations':()}, {'refusal_reason':'unavailable'},
    {'validation_status':'refused'}, {'snapshot_id':None}, {'release_id':None},
    {'status':'maybe'}, {'active_role':'admin'}, {'owner_approved':True},
    {'citations':({'chunk_id':'E1','quote':'text','document_id':'FIXTURE-999-EN-V1','document_title':'title','section_heading':None},)},
])
def test_invalid_display_answer_rejected(changes):
    with pytest.raises(ValidationError):
        QueryResponse.model_validate(response() | changes)


@pytest.mark.parametrize('changes',[
    {'answer':'private'}, {'citations':response()['citations']}, {'release_id':'a'*64},
    {'snapshot_id':'b'*64}, {'refusal_reason':'restricted-document-exists'}, {'validation_status':'validated'},
])
def test_refusal_cannot_disclose_source_or_partial_answer(changes):
    refusal = response() | dict(status='refusal', validation_status='refused', answer=None,
                                citations=(), refusal_reason='unavailable', release_id=None,snapshot_id=None)
    assert QueryResponse.model_validate(refusal).citations == ()
    with pytest.raises(ValidationError):
        QueryResponse.model_validate(refusal | changes)


def test_generation_request_is_explicit_and_cannot_supply_authority():
    request = dict(query='Synthetic?',language='en',response_mode='generation')
    assert GenerationQuery.model_validate(request).query == 'Synthetic?'
    for change in ({'active_role':'hr'},{'owner_approved':True},{'source_id':'private'},
                   {'language':'de'},{'response_mode':True},{'query':'  '}):
        with pytest.raises(ValidationError):
            GenerationQuery.model_validate(request | change)
    for missing in request:
        with pytest.raises(ValidationError):
            GenerationQuery.model_validate({k:v for k,v in request.items() if k!=missing})


def test_display_identity_is_required_backend_data_without_coercion():
    assert SessionResponse(authenticated=True,active_role='employee',display_identity='synthetic-subject').display_identity == 'synthetic-subject'
    for value in (1,None,{},[]):
        with pytest.raises(ValidationError):
            SessionResponse(authenticated=True,active_role='employee',display_identity=value)


def test_refusal_identity_cannot_be_constructed_from_unverified_context():
    from types import SimpleNamespace
    from askpolicy.api.generation_response import controlled_response
    from askpolicy.auth.context import ActiveRoleError
    for value in (None,SimpleNamespace(active_role='employee',subject='forged-display')):
        with pytest.raises(ActiveRoleError,match='UNVERIFIED_CONTEXT'):
            controlled_response(value)
