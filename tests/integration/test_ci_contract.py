"""Workflow syntax/command/authority checks; not hosted Actions execution."""
from pathlib import Path
import re

import yaml  # Already locked transitively; no new dependency introduced.

ROOT=Path(__file__).resolve().parents[2]


def test_workflow_is_valid_yaml_with_readonly_permissions_and_locked_runtime():
    value=yaml.safe_load((ROOT/'.github/workflows/ci.yml').read_text(encoding='utf-8'))
    assert set(value['on'])=={'push','pull_request','workflow_dispatch'}
    assert value['permissions']=={'contents':'read'}
    job=value['jobs']['deterministic']
    assert job['runs-on']=='ubuntu-24.04' and job['timeout-minutes']>=30
    steps=job['steps'];actions=[s for s in steps if 'uses' in s]
    assert all(re.fullmatch(r'actions/[a-z-]+@[0-9a-f]{40}',s['uses']) for s in actions)
    assert actions[0]['with']['persist-credentials'] is False
    assert any(s.get('with',{}).get('python-version')=='3.11' for s in actions)
    install='\n'.join(s.get('run','') for s in steps)
    assert 'uv sync --locked --python 3.11' in install and 'uv lock --check' in install
    assert 'uv==0.13.7' in install


def test_ci_uses_same_make_security_command_without_swallowing_failure_or_live_services():
    value=yaml.safe_load((ROOT/'.github/workflows/ci.yml').read_text(encoding='utf-8'))
    job=value['jobs']['deterministic'];steps=job['steps']
    security=[s for s in steps if s.get('run')=='make eval-security']
    assert len(security)==1 and security[0]['if']=='always()' and not security[0].get('continue-on-error')
    assert any(s.get('run')=='make test' for s in steps)
    assert any(s.get('run')=='uv run --locked --no-sync python scripts/operations.py security-evidence' for s in steps)
    assert not job.get('services')
    for step in steps:
        script=step.get('run','')
        assert '|| true' not in script and 'make setup' not in script and 'make ingest' not in script
        assert 'make eval-generation' not in script and 'ollama pull' not in script
        assert not step.get('continue-on-error')
    assert job['env']['HF_HUB_OFFLINE']=='1' and job['env']['TRANSFORMERS_OFFLINE']=='1'
    assert not any('secrets.' in str(s) for s in steps)
    assert any('git diff --exit-code -- pyproject.toml uv.lock eval/datasets .gitattributes'==s.get('run') for s in steps)


def test_portable_demo_is_explicit_test_entrypoint_not_in_product_image():
    docker=(ROOT/'Dockerfile').read_text(encoding='utf-8')
    assert 'COPY tests' not in docker and 'COPY scripts' not in docker and 'COPY . ' not in docker
    compose=(ROOT/'compose.yaml').read_text(encoding='utf-8')
    assert 'api_fixture' not in compose and 'ui_fixture' not in compose and 'JWT_SECRET' not in compose.split('  ui:')[1].split('  ollama:')[0]
    api=(ROOT/'tests/demo/api_fixture.py').read_text(encoding='utf-8')
    ui=(ROOT/'tests/demo/ui_fixture.py').read_text(encoding='utf-8')
    assert 'ISOLATED TEST' in api and 'ISOLATED TEST' in ui
    assert 'OllamaClient.generate = model_double' in api and 'st.session_state.credential=jwt.encode' in ui
    assert 'clipboard' not in ui.lower().replace('no clipboard use','')
