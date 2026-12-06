"""Synthetic receipt-validator controls only, never actual browser acceptance."""
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json

import pytest
from .test_security_evaluation import runner


@pytest.fixture
def receipt(tmp_path):
    out = tmp_path/'runtime/reports'; out.mkdir(parents=True)
    hashes = {}
    for name in runner.BROWSER_SOURCES:
        path = tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('synthetic validator control',encoding='utf-8')
        hashes[name] = sha256(path.read_bytes()).hexdigest()
    fixture = out/'phase8b_deployed_fixture.py';fixture.write_text('synthetic fixture control',encoding='utf-8')
    fixture_hash = sha256(fixture.read_bytes()).hexdigest()
    ids = dict(api='a'*64,ui='b'*64)
    value = dict(status='PASS',execution_kind='actual_deployed_browser',project='synthetic-validator-control',
        observed_utc=datetime.now(UTC).isoformat(),container_ids=ids,source_sha256=hashes,fixture_sha256=fixture_hash,
        cases={name:dict(status='PASS') for name in runner.BROWSER_CASES})
    deployment = dict(project=value['project'],browser_session_finished=True,cleanup_exit=0,existing_volumes_preserved=True)
    proof = dict(project=value['project'],status='PASS',container_sources_match=True,container_ids=ids,
                 fixture_sha256=fixture_hash,source_sha256=hashes)
    def save():
        for name,data in [('phase8b_browser_checks.json',value),('phase8b_deployment.json',deployment),('phase8b_image_proof.json',proof)]:
            (out/name).write_text(json.dumps(data),encoding='utf-8')
    save()
    return tmp_path,value,deployment,proof,save


def test_complete_receipt_shape_is_integrity_checked_but_not_an_attestation(receipt):
    root,*_ = receipt
    result = runner.deployed_browser_evidence(root)
    assert result and result['cases']==list(runner.BROWSER_CASES)
    assert 'synthetic' in result['scope']
    # No runtime authority, eligibility or synthetic testcase result is created.
    assert all(f.gap for f in runner.FAMILIES if f.id=='15')


@pytest.mark.parametrize('defect',['missing_case','skip','future','source','empty_hashes','container','fixture','project','cleanup','volumes'])
def test_incomplete_stale_or_failed_deployment_never_closes_ui_gap(receipt,defect):
    root,value,deployment,proof,save = receipt
    if defect=='missing_case':
        del value['cases']['expiry']
    elif defect=='skip':
        value['cases']['logout']['status']='SKIP'
    elif defect=='future':
        value['observed_utc']=(datetime.now(UTC)+timedelta(days=1)).isoformat()
    elif defect=='source':
        (root/'ui/app.py').write_text('changed control')
    elif defect=='empty_hashes':
        value['source_sha256']={}
    elif defect=='container':
        value['container_ids']={'api':'c'*64,'ui':'d'*64}
    elif defect=='fixture':
        value['fixture_sha256']='0'*64
    elif defect=='project':
        deployment['project']='another-control'
    elif defect=='cleanup':
        deployment['cleanup_exit']=1
    else:
        deployment['existing_volumes_preserved']=False
    save()
    assert runner.deployed_browser_evidence(root) is None


def test_missing_receipt_remains_closed(tmp_path):
    assert runner.deployed_browser_evidence(tmp_path) is None
