"""Explicit trusted server configuration; zero production approvals by default.

Operators must verify a genuine owner decision before installing a record and
its authorization pin. Matching pins/reference strings are consistency checks,
not human signatures. Never populate either from requests, model output,
environment flags, evaluation annotations or runtime review dossiers.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path

from .approval_provider import OwnerApprovedReview, ProductionApprovalProvider
from .eligibility import _today, valid_id


@dataclass(frozen=True, slots=True, repr=False)
class OwnerAuthorization:
    """Trusted configuration's independently supplied pin for the owner decision.

    This object does not establish that the decision occurred. In particular,
    copying values from an unapproved review does not authorize that review.
    """

    review_sha256: str
    approval_reference: str


@dataclass(frozen=True, slots=True, repr=False)
class EvidenceApprovalConfiguration:
    records: tuple[OwnerApprovedReview, ...] = ()
    authorizations: tuple[OwnerAuthorization, ...] = ()


DEFAULT_CONFIGURATION = EvidenceApprovalConfiguration()


class EvidenceApprovalConfigurationError(ValueError):
    """Content-free configuration failure; no supplied values or nested errors."""

    def __init__(self):
        super().__init__("EVIDENCE_APPROVAL_CONFIG_INVALID")


def _configured_provider(release_root, source_manifest, encoder, configuration, clock):
    if (type(configuration) is not EvidenceApprovalConfiguration
        or type(configuration.records) is not tuple
        or type(configuration.authorizations) is not tuple):
        raise ValueError
    pins = []
    for authorization in configuration.authorizations:
        if (type(authorization) is not OwnerAuthorization
            or not valid_id(authorization.review_sha256)
            or type(authorization.approval_reference) is not str
            or not authorization.approval_reference.strip()
            or authorization.approval_reference.startswith("synthetic-fixture:")):
            raise ValueError
        pins.append((authorization.review_sha256, authorization.approval_reference))
    if len(set(pins)) != len(pins):
        raise ValueError
    for record in configuration.records:
        if type(record) is not OwnerApprovedReview:
            raise ValueError
    records = [(r.sha256, r.approval_reference) for r in configuration.records]
    # Neither a record alone nor an unrelated authorization pin is sufficient.
    if len(set(records)) != len(records) or set(records) != set(pins):
        raise ValueError
    provider = ProductionApprovalProvider(release_root, source_manifest, encoder,
                                          configuration.records, clock=clock)
    rules = provider._validated_reviews()
    if not rules:
        return provider  # No publication/model/dossier I/O or clock call.
    day = clock()
    if type(day) is not date or type(source_manifest) is not bytes:
        raise ValueError
    identities = [(r.question, r.language, r.active_role) for r in rules]
    if len(set(identities)) != len(identities):
        raise ValueError
    manifest_hash = sha256(source_manifest).hexdigest()
    if any(r.validity_date != day or r.source_manifest_sha256 != manifest_hash
           or r.conflict_clearance != "clear" for r in rules):
        raise ValueError
    return provider


def get_evidence_approval_provider(
    *, release_root: Path, source_manifest: bytes, encoder: object,
    configuration: EvidenceApprovalConfiguration = DEFAULT_CONFIGURATION,
    clock: Callable[[], date] = _today,
) -> ProductionApprovalProvider:
    """Build an opt-in provider for the existing pipeline callable interface.

    Configuration/pin/schema/day checks perform no I/O. The provider still
    verifies the actual published release, snapshot, inventory, ACLs and exact
    ordered evidence on every request. Construction is not publication readiness
    or semantic approval. This factory is not wired into runtime or evaluation.
    """
    try:
        return _configured_provider(release_root, source_manifest, encoder, configuration, clock)
    except Exception:
        pass
    # Raise outside the handler: do not attach private configuration exceptions.
    raise EvidenceApprovalConfigurationError()
