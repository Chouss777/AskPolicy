"""Sovereign Dossier: HTTP-only non-production workbench."""
import os
from pathlib import Path
import sys

import streamlit as st

# Streamlit executes this file as a script; never import the backend package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ui.client import ApiClient, BoundaryError, ROLES
from ui.session import Session
from ui.views import COPY, STARTERS, protected, ruling


def reset_widgets():
    for key in ('credential', 'question', 'query_form', 'role_change'):
        st.session_state.pop(key, None)
    if 'dossier' in st.session_state:
        st.session_state.dossier.needs_reset = False


@st.fragment(run_every='2s')
def workbench():
    s = st.session_state.dossier
    if s.needs_reset:
        reset_widgets()
        s.needs_reset = False
    language = st.session_state.language
    c = COPY[language]
    try:
        api = ApiClient(os.environ.get('ASKPOLICY_API_URL', 'http://127.0.0.1:8000'))
    except BoundaryError:
        s.clear()
        protected(language)
        return
    if s.token is not None:
        ticket = s.ticket()
        try:
            if not s.identify(ticket,api.session(ticket.token,ticket.role)):
                return
        except BoundaryError:
            s.fail(ticket)
            reset_widgets()
            protected(language)
        if not s.current(ticket):
            # Clear already-rendered containers by replacing this fragment.
            if s.token is not None:
                return
    if s.token is None:
        if s.error:
            protected(language)
        _, center, _ = st.columns([1, 2, 1])
        with center, st.container(key='signin'):
            st.subheader(c['gate'])
            st.caption(c['posture'])
            st.caption('Existing JWT required · password login unavailable')
            with st.form('signin_form', clear_on_submit=True):
                token = st.text_input(c['token'], type='password', key='credential', max_chars=16384)
                role = st.selectbox(c['role'], ROLES, key='signin_role')
                submitted = st.form_submit_button(c['enter'])
            if submitted:
                ticket = s.enter(token, role)
                try:
                    s.identify(ticket,api.session(token,role))
                except BoundaryError:
                    s.fail(ticket)
                    protected(language)
                else:
                    if s.current(ticket):
                        st.rerun()
        return
    ticket = s.ticket()
    with st.container(key='masthead'):
        user, role_col, action = st.columns([4, 2, 1])
        user.text(s.display_identity)
        with role_col, st.container(key=f'role_{ticket.role}'):
            st.text(ticket.role)
        if s.result is not None and s.result.get('snapshot_id') is not None:
            user.caption('Last verified retrieval · '+s.result['snapshot_id'][:12])
        else:
            user.caption('Publication / snapshot: unavailable until verified retrieval')
        if action.button(c['logout'], key='logout'):
            s.clear()
            reset_widgets()
            st.rerun()
    role = st.selectbox(c['role'], ROLES, index=ROLES.index(ticket.role), key='role_change')
    if role != ticket.role:
        ticket = s.enter(ticket.token, role)
        reset_widgets()
        try:
            s.identify(ticket,api.session(ticket.token,role))
        except BoundaryError:
            s.fail(ticket)
            protected(language)
        st.rerun()
    st.caption(c['posture'])
    st.caption('Production eligibility remains default-deny. Quotes do not prove semantic support.')
    left, right = st.columns([62, 38], gap='large')
    with left, st.container(key='inquiry'):
        st.subheader(c['work'])
        if s.result is None:
            st.text(c['empty'])
            for index, prompt in enumerate((STARTERS[language][ticket.role], *c['chips'])):
                if st.button(prompt, key=f'starter_{ticket.role}_{index}'):
                    st.session_state.question = prompt
        with st.form('query_form'):
            question = st.text_area(c['question'], key='question', max_chars=4096, height=120)
            submitted = st.form_submit_button(c['send'],disabled=s.pending)
        if submitted:
            def work(request):
                subject = api.session(request.token,request.role)
                value = api.query(request.token,request.role,question,language.lower())
                if api.session(request.token,request.role)!=subject or value['display_identity']!=subject:
                    raise BoundaryError()
                return value
            s.start(work,question)
            ticket = s.ticket()
        if s.pending:
            st.status(c['protected'],state='running')
        elif s.error:
            protected(language)
        if s.current(ticket) and s.result is not None:
            st.text(s.question)
            ruling(s.result,language)
    with right, st.container(key='exhibit'):
        st.subheader(c['exhibit'])
        if not s.current(ticket) or s.result is None or s.result.get('status')!='answer':
            st.caption('—')
            return
        result = s.result
        st.caption('Backend retrieval publication / snapshot')
        st.code(result['release_id'], language=None)
        st.code(result['snapshot_id'], language=None)
        aliases = {}
        for rank, row in enumerate(result['citations'], 1):
            alias = aliases.setdefault(row['chunk_id'],f'E{len(aliases)+1}')
            with st.container(key=f'evidence_{rank}'):
                st.text(f"[{alias}] · {row['document_id']}")
                st.text(row['document_title'])
                if row['section_heading'] is not None:
                    st.text(row['section_heading'])
                st.text(row['quote'])
                st.code(row['chunk_id'], language=None)


def main():
    st.set_page_config(page_title='AskPolicy | Sovereign Dossier', page_icon='▤', layout='wide', initial_sidebar_state='collapsed')
    # This is the ONLY HTML sink. Content is a repository-owned static stylesheet.
    st.markdown('<style>'+Path(__file__).with_name('styles.css').read_text(encoding='utf-8')+'</style>', unsafe_allow_html=True)
    if 'dossier' not in st.session_state:
        st.session_state.dossier = Session()
    st.selectbox('Language / Langue / اللغة', ('EN', 'FR', 'AR'), key='language')
    language = st.session_state.language
    # Static allowlisted markup only; no question/metadata enters an HTML sink.
    if language == 'AR':
        st.html('<div id="rtl-marker" dir="rtl" aria-hidden="true"></div>')
    with st.container(key='dossier'):
        st.caption('ATLAS SERVICES  /  ASKPOLICY  /  NON-PRODUCTION')
        st.title(COPY[language]['title'])
        workbench()


if __name__ == '__main__':
    main()
