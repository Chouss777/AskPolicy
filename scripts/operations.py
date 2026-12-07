"""Portable operational entrypoint. No import-time services, model or storage I/O."""
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from http.client import HTTPConnection
import argparse
import json
import os
from pathlib import Path
from secrets import token_urlsafe
import socket
import sqlite3
import stat
import subprocess
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


class OperationError(ValueError):
    """Only fixed actionable codes leave this boundary; never private payloads."""


def command(args, *, root=ROOT):
    try:
        result = subprocess.run(args, cwd=root, capture_output=True, timeout=1200)
    except FileNotFoundError:
        raise OperationError('MISSING_TOOL: install uv/Docker Compose and compatible Make') from None
    except (OSError, subprocess.TimeoutExpired):
        raise OperationError('OPERATION_UNAVAILABLE_OR_TIMEOUT') from None
    if result.returncode:
        raise OperationError('COMMAND_FAILED: check tool/service configuration; no output or secrets exported')


def compose(root=ROOT):
    env_file = '.env' if (root / '.env').exists() else '.env.example'
    return ['docker', 'compose', '--project-directory', str(root), '--env-file', env_file,
            '-f', str(root / 'compose.yaml')]


def setup(root=ROOT):
    command(['uv', 'sync', '--locked', '--python', '3.11'], root=root)
    try:
        with (root / '.env').open('xb') as target:
            target.write((root / '.env.example').read_bytes())
    except FileExistsError:
        pass  # An existing file/symlink/directory is never overwritten.
    command(compose(root) + ['config', '--quiet'], root=root)
    command(['uv', 'run', '--locked', '--no-sync', 'python', str(root / 'scripts/operations.py'),
             'model-check', '--provision-if-missing'], root=root)
    return {'status': 'PASS', 'operation': 'setup'}


def pull_model(client, model):
    # Constructor already enforces HTTP loopback:11434; no redirects/cloud fallback.
    from urllib.parse import urlsplit
    endpoint = urlsplit(client.base_url)
    with closing(HTTPConnection(endpoint.hostname, endpoint.port, timeout=900)) as connection:
        connection.request('POST', '/api/pull', body=json.dumps({'model': model, 'stream': False}),
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        raw = response.read(262145)
        if response.status != 200 or len(raw) > 262144:
            raise OperationError('MODEL_PROVISIONING_FAILED')
        value = json.loads(raw)
        if value.get('status') != 'success' or 'error' in value:
            raise OperationError('MODEL_PROVISIONING_FAILED')


def model_check(*, provision=False):
    from askpolicy.generation.approved_model import get_generator_approval
    from askpolicy.generation.ollama_client import OllamaClient, OllamaClientError
    approval = get_generator_approval()
    client = OllamaClient(os.environ.get('OLLAMA_HOST', 'http://127.0.0.1:11434'), approval)
    try:
        ready = client.check_readiness()
    except OllamaClientError as error:
        if not provision or error.code != 'OLLAMA_MODEL_MISSING':
            raise OperationError(error.code) from None
        pull_model(client, approval.model)  # Missing only; a mismatched tag is NEVER replaced.
        try:
            ready = client.check_readiness()
        except OllamaClientError as changed:
            raise OperationError(changed.code) from None
    return {'status': 'PASS', 'operation': 'model-check', 'model': ready.model,
            'digest': ready.digest, 'inference': False}


def utc_day():
    return datetime.now(UTC).date()


def fresh_destination(value, *, root=ROOT):
    if not value:
        raise OperationError('INGEST_ROOT_REQUIRED: set an absolute new ASKPOLICY_INGEST_ROOT')
    path = Path(value)
    if not path.is_absolute() or '..' in path.parts:
        raise OperationError('INVALID_INGEST_ROOT')
    for parent in (path, *path.parents):
        if parent.is_symlink() or (parent.exists() and getattr(parent.lstat(), 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
            raise OperationError('LINKED_INGEST_ROOT_DENIED')
    path = path.resolve()
    protected = [root.resolve() / 'data']
    protected.extend(Path(os.environ[n]).resolve() for n in
                     ('ASKPOLICY_RELEASE_ROOT', 'ASKPOLICY_E5_DIR', 'ASKPOLICY_RERANKER_DIR') if os.environ.get(n))
    if path.exists() or any(path == p or p in path.parents or path in p.parents for p in protected):
        raise OperationError('EXISTING_OR_PROTECTED_INGEST_ROOT_DENIED')
    return path


def build_publication(root, destination, e5_dir, day):
    from askpolicy.ingestion.coordinator import ingest_manifest_to_draft
    from askpolicy.retrieval.e5_encoder import E5Encoder
    from askpolicy.storage.publication import publish_snapshot
    from askpolicy.storage.snapshot import DraftSnapshotConfig
    encoder = E5Encoder(e5_dir)  # Existing checksum-pinned local-only encoder.
    with closing(sqlite3.connect(destination / 'corpus.sqlite3')) as connection:
        summary = ingest_manifest_to_draft(root, connection)
        handle = publish_snapshot(connection, destination / 'publication',
                                  manifest=(root / 'data/corpus_manifest.yaml').read_bytes(),
                                  snapshot_config=DraftSnapshotConfig(), validity_date=day, encoder=encoder)
    return summary, handle


def ingest(root=ROOT):
    destination = fresh_destination(os.environ.get('ASKPOLICY_INGEST_ROOT'), root=root)
    e5 = os.environ.get('ASKPOLICY_E5_DIR')
    if not e5 or not Path(e5).is_absolute() or not Path(e5).is_dir():
        raise OperationError('VERIFIED_LOCAL_E5_DIR_REQUIRED')
    day = utc_day()
    destination.mkdir(parents=True, exist_ok=False)
    try:
        summary, handle = build_publication(root, destination, Path(e5), day)
    except Exception:
        raise OperationError('INGEST_FAILED: verify canonical manifest, local E5 checksums and SQLite; isolated output retained') from None
    if utc_day() != day:
        raise OperationError('UTC_DATE_CHANGED: isolated output retained; not current-valid')
    return {'status': 'PASS', 'operation': 'ingest', 'release_id': handle.release_id,
            'documents': summary.documents,
            'snapshot_id': handle.bm25.snapshot.candidate_snapshot_id, 'validity_date': day.isoformat(),
            'output': str(destination), 'application_activated': False}


def run(root=ROOT):
    base = compose(root)
    command(base + ['config', '--quiet'], root=root)
    command(base + ['up', '-d', '--build', '--wait', 'api', 'ui', 'ollama'], root=root)
    ready = model_check()  # Metadata-only; run never provisions or infers.
    return {'status': 'PASS', 'operation': 'run', 'eligibility': 'default-deny',
            'model_digest': ready['digest'], 'inference': False,
            'shutdown': 'docker compose down (same environment/project); never -v'}


def security_evidence(root=ROOT):
    """Restore genuine recorded observations only; cannot certify a new browser run."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('packaged_security', root / 'eval/security_evaluation.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if module.deployed_browser_evidence(root):
        return {'status': 'PASS', 'operation': 'security-evidence', 'scope': 'existing recorded browser evidence'}
    bundle = root / 'docs/evidence/phase8b'
    output = root / 'runtime/reports'
    copies = {name: (bundle / name).read_bytes() for name in
              ('phase8b_browser_checks.json', 'phase8b_image_proof.json', 'phase8b_deployment.json')}
    copies['phase8b_deployed_fixture.py'] = (root / 'tests/demo/api_fixture.py').read_bytes()
    receipt = json.loads(copies['phase8b_browser_checks.json'])
    if (set(receipt['source_sha256']) != set(module.BROWSER_SOURCES)
        or any(sha256((root / name).read_bytes()).hexdigest() != value for name, value in receipt['source_sha256'].items())
        or sha256(copies['phase8b_deployed_fixture.py']).hexdigest() != receipt['fixture_sha256']):
        raise OperationError('RECORDED_BROWSER_EVIDENCE_STALE: real browser revalidation required')
    if any((output / name).exists() and (output / name).read_bytes() != raw for name, raw in copies.items()):
        raise OperationError('EXISTING_EVIDENCE_PRESERVED: refusing to replace historical records')
    output.mkdir(parents=True, exist_ok=True)
    for name, raw in copies.items():
        try:
            with (output / name).open('xb') as stream: stream.write(raw)
        except FileExistsError:
            pass
    if not module.deployed_browser_evidence(root):
        raise OperationError('RECORDED_BROWSER_EVIDENCE_INVALID')
    return {'status': 'PASS', 'operation': 'security-evidence', 'scope': 'packaged historical synthetic browser observations; not fresh CI browser execution'}


def demo(*, smoke=False, root=ROOT):
    """Explicit test-only host API/UI; no model, corpus, publication or Docker I/O."""
    for port in (8000, 8501):
        with socket.socket() as check:
            try: check.bind(('127.0.0.1', port))
            except OSError: raise OperationError('DEMO_PORT_BUSY: do not stop unrelated services') from None
    environment = dict(os.environ, JWT_SECRET=token_urlsafe(64), JWT_ISSUER='askpolicy-isolated-demo',
                       JWT_AUDIENCE='askpolicy-isolated-demo', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=os.pathsep.join(map(str, (root, root/'src', root/'tests'))),
                       ASKPOLICY_API_URL='http://127.0.0.1:8000')
    api = [sys.executable, '-m', 'uvicorn', 'api_fixture:create_app', '--factory', '--app-dir', str(root/'tests/demo'),
           '--host', '127.0.0.1', '--port', '8000', '--no-access-log']
    ui = [sys.executable, '-m', 'streamlit', 'run', str(root/'tests/demo/ui_fixture.py'),
          '--server.address=127.0.0.1', '--server.port=8501']
    children = []
    try:
        for args in (api, ui):
            children.append(subprocess.Popen(args, cwd=root, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        from urllib.request import build_opener, ProxyHandler
        opener = build_opener(ProxyHandler({}))
        deadline = monotonic()+45
        while monotonic() < deadline:
            if any(child.poll() is not None for child in children):
                raise OperationError('DEMO_START_FAILED')
            try:
                with opener.open('http://127.0.0.1:8501/_stcore/health', timeout=2) as response:
                    if response.status == 200:
                        with closing(HTTPConnection('127.0.0.1',8000,timeout=2)) as connection:
                            connection.request('GET','/auth/verify')
                            if connection.getresponse().status==401:break
            except OSError:pass
            sleep(.2)
        else: raise OperationError('DEMO_HEALTH_TIMEOUT')
        if smoke:
            return {'status': 'PASS', 'operation': 'demo-smoke', 'api_anonymous': 401, 'ui_health': 200,
                    'model_inference': False, 'scope': 'actual isolated test servers; no new browser acceptance'}
        print('ISOLATED SYNTHETIC DEMO http://127.0.0.1:8501 — Ctrl+C stops only owned child processes', flush=True)
        while all(child.poll() is None for child in children):sleep(1)
        raise OperationError('DEMO_SERVICE_EXITED')
    finally:
        cleanup_failed = False
        for child in reversed(children):
            try:
                if child.poll() is None:
                    child.terminate()
                    try: child.wait(timeout=15)
                    except subprocess.TimeoutExpired: child.kill();child.wait(timeout=5)
            except Exception:
                cleanup_failed = True
        for name in ('JWT_SECRET','JWT_ISSUER','JWT_AUDIENCE'):environment.pop(name,None)
        if cleanup_failed:raise OperationError('DEMO_CLEANUP_FAILED: inspect only owned processes')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('setup','ingest','run','model-check','security-evidence','demo'))
    parser.add_argument('--provision-if-missing', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    if args.smoke and args.operation != 'demo':parser.error('--smoke is only valid for demo')
    if args.provision_if_missing and args.operation != 'model-check':parser.error('--provision-if-missing is only valid for model-check')
    try:
        if args.operation == 'model-check': result=model_check(provision=args.provision_if_missing)
        elif args.operation == 'demo': result=demo(smoke=args.smoke)
        else:result=globals()[args.operation.replace('-','_')]()
    except KeyboardInterrupt:
        print('Owned demo processes stopped; no volumes removed')
        return 0
    except OperationError as error:
        print(str(error), file=sys.stderr)
        return 1
    except Exception:
        print('OPERATION_FAILED: inspect prerequisites; sensitive error details suppressed',file=sys.stderr)
        return 1
    print(json.dumps(result,sort_keys=True))
    return 0


if __name__=='__main__':raise SystemExit(main())
