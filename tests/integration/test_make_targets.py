"""Direct make dispatch and existing-ingestion/publication delegation, offline."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('make_operations',ROOT/'scripts/operations.py')
ops=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(ops)


@pytest.mark.parametrize('target,expected',[
    ('setup','uv run --no-project --python 3.11 python scripts/operations.py setup'),
    ('ingest','uv run --locked --no-sync python scripts/operations.py ingest'),
    ('run','uv run --locked --no-sync python scripts/operations.py run'),
    ('eval-security','uv run --locked --no-sync python -B eval/security_evaluation.py')])
def test_real_make_dry_run_dispatches_portable_commands_without_executing_them(target,expected):
    assert shutil.which('make'),'Install compatible GNU Make (also required on Windows)'
    # make test invokes pytest under Make: suppress only nested directory banners,
    # so the exact recipe assertion remains identical inside and outside Make.
    p=subprocess.run(['make','--no-print-directory','--dry-run',target],cwd=ROOT,capture_output=True,text=True)
    assert p.returncode==0 and expected in p.stdout
    assert 'Not implemented' not in p.stdout and 'cmd /c' not in p.stdout and 'powershell' not in p.stdout
    if target=='eval-security':assert p.stdout.strip()==expected


def test_helper_delegates_to_existing_ingestion_encoder_and_atomic_publication(tmp_path,monkeypatch):
    from askpolicy.ingestion import coordinator
    from askpolicy.retrieval import e5_encoder
    from askpolicy.storage import publication
    root=tmp_path/'repo';(root/'data').mkdir(parents=True);manifest=b'SYNTHETIC_MANIFEST'
    (root/'data/corpus_manifest.yaml').write_bytes(manifest)
    dest=tmp_path/'isolated';dest.mkdir();model=tmp_path/'model';model.mkdir()
    calls=[];encoder=object();handle=object();summary=object()
    monkeypatch.setattr(e5_encoder,'E5Encoder',lambda directory:calls.append(('encoder',directory)) or encoder)
    def ingest(repository,connection):
        assert repository==root
        connection.execute('CREATE TABLE synthetic(value INTEGER)');connection.commit()
        calls.append(('ingest',repository));return summary
    def publish(connection,path,**options):
        assert connection.execute('SELECT count(*) FROM synthetic').fetchone()==(0,)
        assert path==dest/'publication' and options['manifest']==manifest and options['encoder'] is encoder
        calls.append(('publish',options['validity_date']));return handle
    monkeypatch.setattr(coordinator,'ingest_manifest_to_draft',ingest)
    monkeypatch.setattr(publication,'publish_snapshot',publish)
    assert ops.build_publication(root,dest,model,ops.utc_day())==(summary,handle)
    assert [c[0] for c in calls]==['encoder','ingest','publish']
    assert (dest/'corpus.sqlite3').is_file()


def test_help_is_cold_and_performs_no_service_or_model_operations():
    result=subprocess.run([shutil.which('uv'),'run','--locked','--no-sync','python','scripts/operations.py','--help'],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0 and 'setup' in result.stdout and 'security-evidence' in result.stdout
