"""ISOLATED TEST ENTRYPOINT ONLY; never included in the production image.

Synthetic JWTs are minted and assigned to the actual login widget in memory.
The real UI still submits to the real backend JWT verifier. No clipboard use,
token logging, extra production route or client-side permission bypass.
"""
from datetime import UTC, datetime
import os
import sys

import jwt
import streamlit as st

from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ui import app


def load(user):
    if 'dossier' in st.session_state:
        st.session_state.dossier.clear()
    app.reset_widgets()
    now=int(datetime.now(UTC).timestamp())
    claims=dict(sub='Synthetic phase8D '+user.upper(),iss=os.environ['JWT_ISSUER'],aud=os.environ['JWT_AUDIENCE'],
                iat=now-60,exp=now+(-1 if user=='expired' else 900),
                roles=['employee','hr'] if user=='a' else ['employee'])
    st.session_state.credential=jwt.encode(claims,os.environ['JWT_SECRET'],algorithm='HS256')
    st.session_state.signin_role='employee'


app.main()
st.caption('ISOLATED TEST HARNESS — in-memory synthetic issuer; not normal application configuration')
for user in ('a','b','expired'):
    st.button('Load synthetic '+user.upper(),on_click=load,args=(user,))
