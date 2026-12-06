"""Strict HTTP display contract. Shapes alone never establish citation authority."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..auth.jwt import ReadRole

Digest = Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]
Text = Annotated[str, Field(min_length=1, max_length=16384)]


class StrictResponse(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra='forbid', hide_input_in_errors=True)


class LegacySession(StrictResponse):
    authenticated: Literal[True]
    active_role: ReadRole


class SessionResponse(LegacySession):
    display_identity: Text


class GenerationQuery(StrictResponse):
    query: str = Field(min_length=1, max_length=4096)
    language: Literal['fr', 'en', 'ar']
    response_mode: Literal['generation']

    @field_validator('query')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('INVALID_QUERY')
        return value


class DisplayCitation(StrictResponse):
    chunk_id: str = Field(pattern=r'^child:[0-9a-f]{64}$')
    quote: Text
    document_id: str = Field(pattern=r'^[A-Z]+-[0-9]{3}-(FR|EN|AR)-V[1-9][0-9]*$')
    document_title: Text
    section_heading: Text | None

    @field_validator('quote', 'document_title', 'section_heading')
    @classmethod
    def nonblank(cls, value):
        if value is not None and not value.strip():
            raise ValueError('INVALID_DISPLAY_TEXT')
        return value


class QueryResponse(StrictResponse):
    active_role: ReadRole
    display_identity: Text
    status: Literal['answer', 'refusal']
    validation_status: Literal['validated', 'refused']
    answer: Text | None
    refusal_reason: Literal['unavailable'] | None
    citations: tuple[DisplayCitation, ...] = Field(max_length=32)
    release_id: Digest | None
    snapshot_id: Digest | None

    @model_validator(mode='after')
    def consistent(self):
        if self.status == 'answer':
            if (self.validation_status != 'validated' or self.answer is None or not self.answer.strip()
                or not self.citations or self.refusal_reason is not None
                or self.release_id is None or self.snapshot_id is None):
                raise ValueError('INVALID_ANSWER_RESPONSE')
        elif (self.validation_status != 'refused' or self.answer is not None or self.citations
              or self.refusal_reason != 'unavailable' or self.release_id is not None or self.snapshot_id is not None):
            raise ValueError('INVALID_REFUSAL_RESPONSE')
        return self


def controlled_response(context):
    # context must come from the shared verified backend dependency, never JSON.
    from ..auth.context import is_verified_context, ActiveRoleError
    if not is_verified_context(context):
        raise ActiveRoleError('UNVERIFIED_CONTEXT')
    return QueryResponse(active_role=context.active_role, display_identity=context.subject,
                         status='refusal', validation_status='refused', answer=None,
                         refusal_reason='unavailable', citations=(), release_id=None, snapshot_id=None)
