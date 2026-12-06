"""Real Streamlit script runs with controlled HTTP only; no inference or labels."""
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import pytest
from streamlit.testing.v1 import AppTest

from ui.client import ApiClient, BoundaryError
from ui.session import Session

APP = Path(__file__).resolve().parents[2] / 'ui/app.py'


@pytest.fixture
def controlled_api(monkeypatch):
    calls = []
    grants = {'user-a': ('hr', 'employee'), 'user-b': ('employee',)}

    def verify(self, token, role):
        calls.append(('verify', token, role))
        if token not in grants:
            raise BoundaryError(401)
        if role not in grants[token]:
            raise BoundaryError(403)
        return role

    def session(self,token,role):
        verify(self,token,role)
        return 'Synthetic identity A' if token=='user-a' else 'Synthetic identity B'

    def search(self, token, role, question, language='en'):
        verify(self, token, role)
        calls.append(('search', token, role))
        return {'release_id': 'a'*64, 'snapshot_id': 'b'*64, 'active_role': role,
                'display_identity':session(self,token,role),'status':'answer','validation_status':'validated',
                'answer':'Synthetic permitted response.','refusal_reason':None,
                'citations': [{'chunk_id': 'child:'+'c'*64, 'quote':'Synthetic exact quotation.',
                             'document_id': 'PRIVATE-999-EN-V1' if role == 'hr' else 'OPEN-999-EN-V1',
                             'document_title':'Synthetic policy','section_heading':'4. Synthetic section'}]}

    monkeypatch.setattr(ApiClient, 'verify', verify)
    monkeypatch.setattr(ApiClient, 'search', search)
    monkeypatch.setattr(ApiClient, 'session', session)
    monkeypatch.setattr(ApiClient, 'query', search)
    return grants, calls


def sign_in(at, token='user-a', role='hr'):
    at.text_input(key='credential').set_value(token)
    at.selectbox(key='signin_role').set_value(role)
    at.button[0].click().run()
    assert not at.exception
    return at


def ask(at):
    at.text_area(key='question').set_value('Synthetic question')
    next(b for b in at.button if b.label == 'Search authorized policies').click().run()
    deadline = monotonic()+3
    while at.session_state.dossier.pending and monotonic()<deadline:
        sleep(.01)
    at.run()
    assert not at.exception
    return at


@pytest.mark.parametrize('transition',['logout','role'])
def test_streamlit_stays_responsive_and_drops_delayed_reply(controlled_api,monkeypatch,transition):
    original = ApiClient.query
    started, finish = Event(), Event()
    def delayed(*args):
        started.set()
        assert finish.wait(5)
        return original(*args)
    monkeypatch.setattr(ApiClient,'query',delayed)
    at = sign_in(AppTest.from_file(APP,default_timeout=10).run())
    at.text_area(key='question').set_value('Delayed private question')
    next(b for b in at.button if b.label=='Search authorized policies').click().run()
    assert started.wait(2) and at.session_state.dossier.pending
    if transition=='logout':
        at.button(key='logout').click().run(timeout=3)
        assert at.session_state.dossier.token is None
    else:
        at.selectbox(key='role_change').set_value('employee').run(timeout=3)
        assert at.session_state.dossier.role=='employee'
    finish.set()
    sleep(.03)
    at.run()
    assert not at.exception and at.session_state.dossier.result is None
    assert 'PRIVATE-999' not in visible(at) and 'Delayed private question' not in visible(at)


def visible(at):
    return '\n'.join(str(x.value) for kind in ('text','code','caption','info') for x in at.get(kind))


def test_actual_streamlit_role_switch_clears_question_evidence_and_publication(controlled_api):
    at = ask(sign_in(AppTest.from_file(APP).run()))
    assert 'PRIVATE-999' in visible(at)
    assert at.session_state.dossier.result is not None
    at.selectbox(key='role_change').set_value('employee').run()
    assert not at.exception
    assert at.session_state.dossier.role == 'employee'
    assert at.session_state.dossier.result is None
    assert at.session_state.dossier.question == ''
    assert 'PRIVATE-999' not in visible(at) and 'a'*64 not in visible(at)
    assert at.text_area(key='question').value == ''
    labels = [b.label for b in at.button]
    assert 'Which remote-work procedures apply?' in labels
    assert 'What is the leave approval procedure?' not in labels
    ask(at)
    assert 'OPEN-999' in visible(at) and 'PRIVATE-999' not in visible(at)


@pytest.mark.parametrize('transition', ['logout', 'expiry', 'revoked-role', 'connection-failure'])
def test_actual_streamlit_invalid_session_removes_sensitive_output(controlled_api, monkeypatch, transition):
    at = ask(sign_in(AppTest.from_file(APP).run()))
    grants, _ = controlled_api
    if transition == 'logout':
        at.button(key='logout').click().run()
    else:
        if transition == 'expiry':
            del grants['user-a']
        elif transition == 'revoked-role':
            grants['user-a'] = ('employee',)
        else:
            monkeypatch.setattr(ApiClient, 'session', lambda *args: (_ for _ in ()).throw(BoundaryError()))
        at.run()  # same check also runs in the two-second browser fragment
    assert not at.exception
    assert at.session_state.dossier.token is None
    assert at.session_state.dossier.result is None
    assert 'PRIVATE-999' not in visible(at) and 'a'*64 not in visible(at)
    assert 'Synthetic question' not in visible(at)
    assert at.text_input(key='credential').value == ''


def test_two_actual_streamlit_sessions_and_relogin_never_share_state(controlled_api):
    first = ask(sign_in(AppTest.from_file(APP).run()))
    second = sign_in(AppTest.from_file(APP).run(), 'user-b', 'employee')
    assert first.session_state.dossier.identity != second.session_state.dossier.identity
    assert 'PRIVATE-999' not in visible(second)
    ask(second)
    assert 'OPEN-999' in visible(second) and 'PRIVATE-999' not in visible(second)
    first.button(key='logout').click().run()
    sign_in(first, 'user-b', 'employee')
    assert first.session_state.dossier.result is None
    assert 'PRIVATE-999' not in visible(first)
    assert second.session_state.dossier.result is not None


@pytest.mark.parametrize('transition', ['role', 'user', 'logout', 'expiry'])
def test_inflight_old_response_cannot_commit_after_any_transition(transition):
    session = Session()
    old = session.enter('old-user', 'hr')
    started, finish = Event(), Event()
    committed = []

    def late_response():
        started.set()
        assert finish.wait(3)
        committed.append(session.commit(old, {'private': 'canary'}, 'private question'))

    worker = Thread(target=late_response)
    worker.start()
    assert started.wait(3)
    if transition in ('role', 'user'):
        current = session.enter('old-user' if transition == 'role' else 'new-user', 'employee')
        assert session.commit(current, {'public': 'fresh'}, 'new question')
    else:
        session.clear()
    finish.set()
    worker.join(3)
    assert not worker.is_alive() and committed == [False]
    assert session.result != {'private': 'canary'}
    # A failure belonging to the old request cannot invalidate a new session.
    session.fail(old)
    if transition in ('role','user'):
        assert session.result == {'public': 'fresh'}
    assert not Session().current(old)


def test_session_and_request_repr_never_include_credentials():
    session = Session()
    ticket = session.enter('synthetic-credential-canary', 'hr')
    assert 'synthetic-credential-canary' not in repr(session)+repr(ticket)


def test_backend_response_for_another_identity_never_appears(controlled_api,monkeypatch):
    original = ApiClient.query
    def wrong(*args):
        return original(*args) | {'display_identity':'OTHER_USER_CANARY'}
    monkeypatch.setattr(ApiClient,'query',wrong)
    at = ask(sign_in(AppTest.from_file(APP,default_timeout=10).run()))
    assert not at.exception and at.session_state.dossier.result is None
    assert 'OTHER_USER_CANARY' not in visible(at) and 'PRIVATE-999' not in visible(at)
