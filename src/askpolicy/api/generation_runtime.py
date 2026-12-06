"""HTTP projection of the existing guarded pipeline, no public approval switches."""
from datetime import date
import json

from .generation_response import QueryResponse, DisplayCitation, controlled_response


class GenerationRuntime:
    def __init__(self, retrieval, pipeline=None):
        self.retrieval = retrieval
        self.pipeline = pipeline  # trusted factory injection only; normal entrypoint supplies None

    def respond(self, context, payload):
        refused = controlled_response(context)
        if self.pipeline is None:
            return refused  # no index/model/client I/O or inference on default-deny configuration
        from fastapi import HTTPException
        from ..auth.context import ActiveRoleError
        from ..auth.jwt import AuthenticationError
        try:
            from ..generation.pipeline import GenerationPipeline, GenerationReceipt, _bound_evidence
            from ..security.citation_validator import validate_citations
            if type(self.pipeline) is not GenerationPipeline or self.pipeline.assess_eligibility is None:
                return refused
            with self.retrieval._lock:
                day = self.retrieval.clock()
                if type(day) is not date or self.pipeline.clock() != day:
                    return refused
                snapshot = self.retrieval._load_snapshot(day)
                result = self.pipeline.answer_with_evidence(context,payload.query,snapshot=snapshot,language=payload.language)
                if (type(result) is not GenerationReceipt or result.output.status != 'answer'
                    or result.release_id != snapshot.release_id
                    or result.snapshot_id != snapshot.bm25.snapshot.candidate_snapshot_id
                    or result.validity_date != day or self.retrieval.clock() != day):
                    return refused
                _bound_evidence(result.evidence,result.hits,context=context,
                                release_id=result.release_id,snapshot_id=result.snapshot_id)
                validate_citations(result.output.citations,result.evidence,context=context,
                                   release_id=result.release_id,snapshot_id=result.snapshot_id)
                details = {p.child_id:h.child for p,h in zip(result.evidence,result.hits,strict=True)}
                response = QueryResponse(active_role=context.active_role,display_identity=context.subject,
                    status='answer',validation_status='validated',answer=result.output.answer,refusal_reason=None,
                    release_id=result.release_id,snapshot_id=result.snapshot_id,
                    citations=tuple(DisplayCitation(chunk_id=c.chunk_id,quote=c.quote,
                        document_id=details[c.chunk_id].document.metadata.document_id,
                        document_title=details[c.chunk_id].document.metadata.title,
                        section_heading=details[c.chunk_id].section.heading) for c in result.output.citations))
                if len(response.model_dump_json().encode('utf-8')) > 65536:
                    return refused
                return response
        except (AuthenticationError,ActiveRoleError):
            raise
        except HTTPException as error:
            if error.status_code in (401,403):
                raise
        except Exception:
            pass
        return refused
