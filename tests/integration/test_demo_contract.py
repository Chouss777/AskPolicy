"""Execute the packaged test factory in a child so its mocks cannot leak to tests."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]


def test_packaged_factory_enforces_real_jwt_role_guard_quotes_and_refusal():
    code=r'''
import os,sys,json
from datetime import UTC,datetime
from secrets import token_urlsafe
from pathlib import Path
import jwt
sys.path.insert(0,str(Path('tests/demo').resolve()))
from integration.test_retrieval_api import request_api
os.environ.update(JWT_SECRET=token_urlsafe(64),JWT_ISSUER='synthetic-demo-test',JWT_AUDIENCE='synthetic-demo-test')
from api_fixture import create_app
app=create_app()
now=int(datetime.now(UTC).timestamp())
def signed(roles,expiry=60):
 return jwt.encode(dict(sub='Synthetic demo subject',roles=roles,iss='synthetic-demo-test',aud='synthetic-demo-test',iat=now-60,exp=now+expiry),os.environ['JWT_SECRET'],algorithm='HS256')
def query(token,role,text):
 return request_api(app,token,role,payload=dict(query=text,language='en',response_mode='generation'))
token=signed(['employee','hr'])
for role,other in [('employee','HR_ONLY_FIXTURE_CANARY'),('hr','EMPLOYEE_ONLY_FIXTURE_CANARY')]:
 r=query(token,role,'Fixture policy?');v=r.json()
 assert r.status==200 and v['status']=='answer' and v['validation_status']=='validated'
 assert v['active_role']==role and v['display_identity']=='Synthetic demo subject'
 assert len(v['citations'])==1 and v['citations'][0]['chunk_id'].startswith('child:')
 assert len(v['citations'][0]['chunk_id'])==70 and other not in json.dumps(v)
 assert v['citations'][0]['quote'].endswith(' — Synthetic review is required.')
for text in ('No approved synthetic rule?','Invalid quotation fixture?'):
 v=query(token,'employee',text).json()
 assert v['status']=='refusal' and v['answer'] is None and v['citations']==[] and v['release_id'] is None
assert query(signed(['employee']),'hr','Fixture policy?').status==403
assert query(signed(['employee'],-1),'employee','Fixture policy?').status==401
assert query(None,'employee','Fixture policy?').status==401
print(json.dumps(dict(status='PASS',positive_roles=2,refusal_cases=2,auth_denials=3,model_inference=False)))
'''
    result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,'Isolated demo failed; payload/credentials suppressed'
    assert json.loads(result.stdout)==dict(status='PASS',positive_roles=2,refusal_cases=2,auth_denials=3,model_inference=False)
