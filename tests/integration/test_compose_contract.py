"""Static deployment boundaries; actual Compose/build outcomes recorded separately."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_container_build_uses_lockfile_offline_runtime_nonroot_and_minimal_context():
    text = (ROOT/'Dockerfile').read_text(encoding='utf-8')
    assert 'python:3.11-slim' in text
    assert 'uv sync --locked --no-dev --no-install-project' in text
    assert 'USER askpolicy' in text and '--no-access-log' in text
    assert 'HF_HUB_OFFLINE=1' in text and 'TRANSFORMERS_OFFLINE=1' in text
    assert 'COPY . ' not in text and 'COPY .env' not in text
    ignored = (ROOT/'.dockerignore').read_text(encoding='utf-8').splitlines()
    assert ignored[0] == '**' and '!ui/**' in ignored and '!src/**' in ignored
    assert not any(x.startswith('!') and ('runtime' in x or 'eval' in x or '.env' in x) for x in ignored)


def test_compose_has_only_locked_services_ports_named_persistence_and_no_ui_storage():
    text = (ROOT/'compose.yaml').read_text(encoding='utf-8')
    services = text.split('\nvolumes:')[0]
    assert [line.strip() for line in services.splitlines() if line.startswith('  ') and not line.startswith('   ')] == ['api:','ui:','ollama:']
    for port in (8000,8501,11434):
        assert f'127.0.0.1:{port}:{port}' in text
    assert 'app_data:/app/data' in text and 'indexes:/app/indexes' in text and 'ollama_models:/root/.ollama' in text
    ui = services.split('\n  ui:')[1].split('\n  ollama:')[0]
    assert 'http://api:8000' in ui and 'streamlit' in ui
    assert 'volumes:' not in ui and 'JWT_SECRET' not in ui
    assert 'replicas:' not in services and 'phase8-placeholder' not in text
    assert 'JWT_SECRET: ${JWT_SECRET:?' in text
    assert 'OLLAMA_NO_CLOUD: "1"' in text
