"""Operational authority stays explicit; dependencies and external effects are mocked."""
from datetime import date
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('operations', ROOT/'scripts/operations.py')
ops = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ops)


@pytest.fixture
def project(tmp_path):
    root=tmp_path/'repo';root.mkdir()
    (root/'.env.example').write_bytes(b'# nonfunctional template\n')
    return root


def test_setup_is_locked_idempotent_and_preserves_existing_env(project,monkeypatch):
    calls=[]
    monkeypatch.setattr(ops,'command',lambda args,**kwargs:calls.append(args))
    assert ops.setup(project)['status']=='PASS'
    assert (project/'.env').read_bytes()==b'# nonfunctional template\n'
    (project/'.env').write_bytes(b'PRIVATE_EXISTING_SENTINEL')
    assert ops.setup(project)['status']=='PASS'
    assert (project/'.env').read_bytes()==b'PRIVATE_EXISTING_SENTINEL'
    assert calls[:3]==calls[3:]
    assert calls[0]==['uv','sync','--locked','--python','3.11']
    assert calls[1][-2:]==['config','--quiet']
    assert calls[2][-2:]==['model-check','--provision-if-missing']


def test_setup_failure_keeps_env_and_does_not_provision(project,monkeypatch):
    (project/'.env').write_bytes(b'PRESERVE')
    calls=[]
    def command(args,**kwargs):
        calls.append(args)
        if 'docker' in args:raise ops.OperationError('CONFIG_FAILED')
    monkeypatch.setattr(ops,'command',command)
    with pytest.raises(ops.OperationError):ops.setup(project)
    assert len(calls)==2 and (project/'.env').read_bytes()==b'PRESERVE'


@pytest.mark.parametrize('code,provision,pulls',[
    (None,False,0),('OLLAMA_MODEL_MISSING',True,1),('OLLAMA_MODEL_MISSING',False,0),
    ('OLLAMA_DIGEST_MISMATCH',True,0),('OLLAMA_DAEMON_UNAVAILABLE',True,0),
    ('OLLAMA_MODEL_UNSUPPORTED',True,0)])
def test_only_a_missing_model_can_trigger_pinned_provisioning(monkeypatch,code,provision,pulls):
    from askpolicy.generation import ollama_client as client
    from askpolicy.generation.approved_model import get_generator_approval
    count=[];pulled=[];approval=get_generator_approval()
    class Fake:
        def __init__(self,url,record):assert record==approval
        def check_readiness(self):
            count.append(True)
            if code and len(count)==1:raise client.OllamaClientError(code)
            return SimpleNamespace(model=approval.model,digest=approval.digest)
    monkeypatch.setattr(client,'OllamaClient',Fake)
    monkeypatch.setattr(ops,'pull_model',lambda instance,model:pulled.append(model))
    if code and not (provision and code=='OLLAMA_MODEL_MISSING'):
        with pytest.raises(ops.OperationError,match=code):ops.model_check(provision=provision)
    else:
        value=ops.model_check(provision=provision)
        assert value['digest']==approval.digest and value['inference'] is False
    assert len(pulled)==pulls and all(model==approval.model for model in pulled)
    assert len(count)==1+pulls


def test_post_pull_digest_mismatch_is_not_repaired(monkeypatch):
    from askpolicy.generation import ollama_client as client
    calls=[]
    class Fake:
        def __init__(self,*args):pass
        def check_readiness(self):
            calls.append(True)
            raise client.OllamaClientError('OLLAMA_MODEL_MISSING' if len(calls)==1 else 'OLLAMA_DIGEST_MISMATCH')
    monkeypatch.setattr(client,'OllamaClient',Fake)
    pulled=[];monkeypatch.setattr(ops,'pull_model',lambda *args:pulled.append(True))
    with pytest.raises(ops.OperationError,match='OLLAMA_DIGEST_MISMATCH'):ops.model_check(provision=True)
    assert len(pulled)==1 and len(calls)==2


@pytest.mark.parametrize('kind',['missing','relative','existing','source','release','checkpoint'])
def test_ingest_rejects_unsafe_destinations_before_build(project,tmp_path,monkeypatch,kind):
    existing=tmp_path/'existing';existing.mkdir()
    for name in ('ASKPOLICY_RELEASE_ROOT','ASKPOLICY_E5_DIR','ASKPOLICY_RERANKER_DIR'):
        monkeypatch.delenv(name,raising=False)
    values=dict(missing=None,relative='relative',existing=str(existing),source=str(project/'data/new'),
                release=str(existing/'child'),checkpoint=str(existing/'child'))
    if kind=='release':monkeypatch.setenv('ASKPOLICY_RELEASE_ROOT',str(existing))
    if kind=='checkpoint':monkeypatch.setenv('ASKPOLICY_E5_DIR',str(existing))
    with pytest.raises(ops.OperationError):ops.fresh_destination(values[kind],root=project)
    assert list(existing.iterdir())==[]


def test_ingest_creates_new_output_and_leaves_previous_pointer_unchanged(project,tmp_path,monkeypatch):
    previous=tmp_path/'previous';previous.mkdir();pointer=previous/'active.json';pointer.write_bytes(b'OLD_VERIFIED_POINTER')
    e5=tmp_path/'model';e5.mkdir();dest=tmp_path/'new'
    monkeypatch.setenv('ASKPOLICY_RELEASE_ROOT',str(previous));monkeypatch.setenv('ASKPOLICY_E5_DIR',str(e5))
    monkeypatch.setenv('ASKPOLICY_INGEST_ROOT',str(dest))
    calls=[]
    def build(root,path,model,day):
        calls.append((root,path,model,day));(path/'synthetic-output').write_bytes(b'NEW')
        return SimpleNamespace(documents=26),SimpleNamespace(release_id='a'*64,bm25=SimpleNamespace(snapshot=SimpleNamespace(candidate_snapshot_id='b'*64)))
    monkeypatch.setattr(ops,'build_publication',build)
    monkeypatch.setattr(ops,'utc_day',lambda:date(2026,12,7))
    value=ops.ingest(project)
    assert value['release_id']=='a'*64 and value['snapshot_id']=='b'*64
    assert value['validity_date']=='2026-12-07' and value['application_activated'] is False
    assert calls==[(project,dest,e5,date(2026,12,7))]
    assert pointer.read_bytes()==b'OLD_VERIFIED_POINTER'
    with pytest.raises(ops.OperationError):ops.ingest(project)
    assert len(calls)==1


def test_date_transition_and_build_error_are_failures_without_cleanup_of_user_data(project,tmp_path,monkeypatch):
    e5=tmp_path/'model';e5.mkdir();dest=tmp_path/'new'
    monkeypatch.setenv('ASKPOLICY_E5_DIR',str(e5));monkeypatch.setenv('ASKPOLICY_INGEST_ROOT',str(dest))
    days=iter([date(2026,12,7),date(2026,12,8)])
    monkeypatch.setattr(ops,'utc_day',lambda:next(days))
    monkeypatch.setattr(ops,'build_publication',lambda *a:(None,None))
    with pytest.raises(ops.OperationError,match='UTC_DATE_CHANGED'):ops.ingest(project)
    assert dest.is_dir()  # Inspectable failed isolated output; never destructive cleanup.


def test_run_uses_exact_locked_services_and_waits_for_health(project,monkeypatch):
    calls=[];monkeypatch.setattr(ops,'command',lambda args,**kwargs:calls.append(args))
    readiness=[]
    def ready():readiness.append(True);return {'digest':'a'*64}
    monkeypatch.setattr(ops,'model_check',ready)
    assert ops.run(project)['eligibility']=='default-deny'
    assert calls[0][-2:]==['config','--quiet']
    assert calls[1][-7:]==['up','-d','--build','--wait','api','ui','ollama']
    assert not any('--scale' in args or '-v' in args for args in calls)
    assert readiness==[True]


def test_run_does_not_report_ready_or_provision_on_missing_model(project,monkeypatch):
    calls=[];monkeypatch.setattr(ops,'command',lambda args,**kwargs:calls.append(args))
    def ready():raise ops.OperationError('OLLAMA_MODEL_MISSING')
    monkeypatch.setattr(ops,'model_check',ready)
    with pytest.raises(ops.OperationError,match='OLLAMA_MODEL_MISSING'):ops.run(project)
    assert len(calls)==2 and all('pull' not in args for args in calls)


def test_command_failure_does_not_echo_private_subprocess_output(monkeypatch,capsys):
    monkeypatch.setattr(ops.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stdout=b'PRIVATE',stderr=b'PRIVATE'))
    with pytest.raises(ops.OperationError) as caught:ops.command(['synthetic'])
    assert 'PRIVATE' not in str(caught.value)+capsys.readouterr().out


def test_demo_start_failure_stops_only_owned_children_and_clears_test_environment(monkeypatch):
    class Socket:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def bind(self,address):assert address[0]=='127.0.0.1'
    monkeypatch.setattr(ops.socket,'socket',Socket)
    children=[];environments=[]
    class Child:
        stopped=False
        def poll(self):return 1 if self.stopped else None
        def terminate(self):self.stopped=True
        def wait(self,timeout):return 0
    def start(args,**kwargs):
        environments.append(kwargs['env'])
        assert len(kwargs['env']['JWT_SECRET'])>=64
        assert kwargs['env']['ASKPOLICY_API_URL']=='http://127.0.0.1:8000'
        assert args[0]==ops.sys.executable and '-m' in args
        if children:raise OSError('PRIVATE_STARTUP_SENTINEL')
        child=Child();children.append(child);return child
    monkeypatch.setattr(ops.subprocess,'Popen',start)
    with pytest.raises(OSError):ops.demo(smoke=True)
    assert len(children)==1 and children[0].stopped
    assert all(not any(k in e for k in ('JWT_SECRET','JWT_ISSUER','JWT_AUDIENCE')) for e in environments)


def test_demo_busy_port_never_stops_unrelated_services(monkeypatch):
    class Socket:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def bind(self,address):raise OSError
    monkeypatch.setattr(ops.socket,'socket',Socket)
    monkeypatch.setattr(ops.subprocess,'Popen',lambda *a,**k:pytest.fail('started a process despite busy port'))
    with pytest.raises(ops.OperationError,match='DEMO_PORT_BUSY'):ops.demo(smoke=True)


def test_main_never_exports_unexpected_private_failure_details(monkeypatch,capsys):
    def fail(**kwargs):raise OSError('PRIVATE_FAILURE_SENTINEL')
    monkeypatch.setattr(ops,'demo',fail)
    assert ops.main(['demo','--smoke'])==1
    captured=capsys.readouterr()
    assert 'OPERATION_FAILED' in captured.err and 'PRIVATE_FAILURE_SENTINEL' not in captured.out+captured.err


@pytest.mark.parametrize('argv',[['ingest','--smoke'],['run','--provision-if-missing']])
def test_misplaced_safety_flags_cannot_start_real_operations(monkeypatch,argv):
    monkeypatch.setattr(ops,'command',lambda *a,**k:pytest.fail('unsafe dispatch'))
    with pytest.raises(SystemExit) as caught:ops.main(argv)
    assert caught.value.code==2


@pytest.fixture
def evidence_project(tmp_path):
    root=tmp_path/'checkout';root.mkdir()
    bundle=ROOT/'docs/evidence/phase8b'
    receipt=json.loads((bundle/'phase8b_browser_checks.json').read_bytes())
    names=[*receipt['source_sha256'],'eval/security_evaluation.py','tests/demo/api_fixture.py']
    names += ['docs/evidence/phase8b/'+p.name for p in bundle.glob('*.json')]
    for name in names:
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
    return root


def test_clean_checkout_restores_genuine_historical_evidence_without_claiming_fresh_browser(evidence_project):
    root=evidence_project
    value=ops.security_evidence(root)
    assert value['status']=='PASS' and 'historical' in value['scope'] and 'not fresh' in value['scope']
    before={p.name:p.read_bytes() for p in (root/'runtime/reports').iterdir()}
    assert ops.security_evidence(root)['status']=='PASS'
    assert before=={p.name:p.read_bytes() for p in (root/'runtime/reports').iterdir()}


@pytest.mark.parametrize('defect',['source','fixture','existing'])
def test_evidence_restore_rejects_stale_or_conflicting_inputs_without_overwriting(evidence_project,defect):
    root=evidence_project
    if defect=='source':(root/'ui/styles.css').write_bytes(b'CHANGED')
    if defect=='fixture':(root/'tests/demo/api_fixture.py').write_bytes(b'CHANGED')
    if defect=='existing':
        output=root/'runtime/reports';output.mkdir(parents=True);(output/'phase8b_deployment.json').write_bytes(b'PRESERVE')
    with pytest.raises(ops.OperationError):ops.security_evidence(root)
    if defect=='existing':assert (root/'runtime/reports/phase8b_deployment.json').read_bytes()==b'PRESERVE'
    else:assert not (root/'runtime').exists()
