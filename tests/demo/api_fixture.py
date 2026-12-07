"""ISOLATED TEST FACTORY ONLY. Never copied into the production image.

Actual JWT/FastAPI/pipeline/guard/DTO; synthetic publication/hydration/model
stand-ins. No real inference, source files, dataset labels or approval records.
"""
from datetime import UTC, datetime
import json
from pathlib import Path
from threading import local
from time import sleep
from types import SimpleNamespace

from askpolicy.api.app import create_app as normal_factory
from askpolicy.api.retrieval_runtime import RetrievalRuntime
from askpolicy.generation import pipeline as mod
from askpolicy.generation.ollama_client import OllamaClient
from askpolicy.ingestion.metadata import PolicyMetadata
from askpolicy.retrieval.bm25_core import DraftDocument, SectionIdentity
from askpolicy.retrieval.role_bm25 import IndexedChild
from askpolicy.retrieval.hybrid import HybridHit
from askpolicy.security.acl import can_read_document

STATE = local()
RELEASE, SNAPSHOT = 'a'*64, 'b'*64


def today():
    return datetime.now(UTC).date()


def create_app():
    binding = SimpleNamespace(snapshot=SimpleNamespace(candidate_snapshot_id=SNAPSHOT))
    snapshot = mod.PublishedSnapshot(RELEASE,'c'*64,binding,binding)

    def search(handle,context,*,query,validity_date):
        role = context.active_role
        number = 901 if role=='hr' else 902
        text = ('HR_ONLY_FIXTURE_CANARY' if role=='hr' else 'EMPLOYEE_ONLY_FIXTURE_CANARY')+' — Synthetic review is required.'
        meta = PolicyMetadata(policy_id=f'FIXTURE-{number}',document_id=f'FIXTURE-{number}-EN-V1',version=1,
            language='en',title='Isolated synthetic '+role+' policy',department='Synthetic',classification='RESTRICTED',
            allowed_roles=(role,),effective_date=today(),expires_at=None,supersedes=None,approval_status='approved',
            source_type='synthetic',source_license='CC0-1.0')
        child = IndexedChild(f'child:{number:064x}',SectionIdentity(meta.document_id,f'parent:{number:064x}','4. Synthetic reviewed provision'),
                             DraftDocument(meta,'synthetic-fixture.md','d'*64),10)
        if not can_read_document(context,classification=meta.classification,allowed_roles=meta.allowed_roles):
            raise ValueError
        hit = HybridHit(child,SNAPSHOT,role,2/61,1,1)
        passage = mod.AuthorizedPassage(RELEASE,SNAPSHOT,role,child.child_id,child.section.parent_id,meta.document_id,10,10+len(text),text)
        STATE.role, STATE.question, STATE.hits, STATE.passages = role,query,(hit,),(passage,)
        return (hit,)

    def hydrate(handle,context,hits,*,release_root,validity_date):
        if handle is not snapshot or hits!=STATE.hits or context.active_role!=STATE.role or validity_date!=today():
            raise ValueError
        return STATE.passages

    def assessor(**request):
        approved = {'Fixture policy?','Delayed fixture policy?','Invalid quotation fixture?'}
        if request['question'] in approved and request['evidence']==STATE.passages and request['context'].active_role==STATE.role:
            return mod.EvidenceEligibility.ELIGIBLE
        return mod.EvidenceEligibility.INSUFFICIENT_EVIDENCE

    def model_double(client,system,user):
        if STATE.question=='Delayed fixture policy?':
            sleep(8)  # bounded synthetic in-flight test, not model inference
        passage = STATE.passages[0]
        return json.dumps({'status':'answer','answer':'Synthetic authorized '+STATE.role+' ruling.',
                           'citations':[{'chunk_id':passage.child_id,'quote':
                               'INVALID_QUOTE_CANARY' if STATE.question=='Invalid quotation fixture?' else passage.text}]})

    mod.PublishedSnapshot.search = search
    mod.hydrate_published_hits = hydrate
    OllamaClient.generate = model_double
    RetrievalRuntime._load_snapshot = lambda self,*args: snapshot
    pipeline = mod.GenerationPipeline(Path('/fixture'),'http://127.0.0.1:11434',assessor,today)
    # Default production factory is untouched; only this explicitly mounted
    # test factory injects a synthetic assessor and mocked model transport.
    return normal_factory(generation_pipeline=pipeline,clock=today)
