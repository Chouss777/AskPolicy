"""Shared bound-review checks and the restricted synthetic-fixture assessor.

Trusted server/test code supplies immutable review pins, never request data or
evaluation labels. A digest proves record integrity, not human review. The only
accepted scope of TrustedEligibilityAssessor is synthetic_fixture. Defaults
perform no I/O and refuse. The opt-in production provider is separate; no actual
production rules, configuration loader or runtime activation are provided.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path

from fastapi import HTTPException

from ..auth.context import ActiveRoleError, AuthenticatedContext, is_verified_context
from ..auth.jwt import AuthenticationError, READ_ROLES
from ..retrieval.evidence_hydration import AuthorizedPassage, hydrate_published_hits
from ..retrieval.hybrid import HybridHit
from ..security.refusal import EvidenceEligibility as Decision
from ..storage.index_store import canonical, valid_id
from ..storage.publication import load_active_snapshot
from ..storage.snapshot import DraftSnapshotConfig


def normalize_question(question: str) -> str:
    """Trim outer whitespace only; preserve case, internal spacing and Unicode."""
    if type(question) is not str or not question.strip():
        raise ValueError("INVALID_ELIGIBILITY_INPUT")
    return question.strip()


@dataclass(frozen=True, slots=True)
class ReviewedSource:
    document_id: str
    source_sha256: str


@dataclass(frozen=True, slots=True, repr=False)
class ReviewedProvision:
    # Original server-side hit and exact hydrated passage, not fabricated ranks.
    # Hydration rechecks catalog/ACL/artifact integrity; rank is not eligibility.
    hit: HybridHit
    passage: AuthorizedPassage


@dataclass(frozen=True, slots=True, repr=False)
class ReviewedFixtureRule:
    question: str
    language: str
    active_role: str
    inventory: tuple[ReviewedSource, ...]
    provisions: tuple[ReviewedProvision, ...]
    required_child_ids: tuple[str, ...]
    conflict_clearance: str
    release_id: str
    snapshot_id: str
    publication_manifest_sha256: str
    source_manifest_sha256: str
    validity_date: date
    review_reference: str
    scope: str = "synthetic_fixture"


def review_digest(rule: ReviewedFixtureRule) -> str:
    """Fingerprint all review data; this does not confer approval or authority."""
    if type(rule) is not ReviewedFixtureRule:
        raise ValueError("INVALID_ELIGIBILITY_REVIEW")
    return _review_digest(rule)


def _review_digest(rule) -> str:
    """Shared fingerprint mechanics; callers enforce their own record types."""
    provisions = []
    for provision in rule.provisions:
        hit = provision.hit
        child = hit.child
        provisions.append(dict(
            passage=asdict(provision.passage),
            hit=dict(child_id=child.child_id, section=asdict(child.section), start=child.start,
                     metadata=child.document.metadata.model_dump(mode="json"),
                     source_path=child.document.source_path, source_sha256=child.document.source_sha256,
                     snapshot=hit.candidate_snapshot_id, role=hit.active_role,
                     rrf_score=hit.rrf_score, bm25_rank=hit.bm25_rank, faiss_rank=hit.faiss_rank),
        ))
    record = {name: getattr(rule, name) for name in rule.__dataclass_fields__
              if name not in ("inventory", "provisions")}
    record.update(inventory=[asdict(source) for source in rule.inventory], provisions=provisions)
    return sha256(canonical(record)).hexdigest()


@dataclass(frozen=True, slots=True, repr=False)
class ReviewPin:
    rule: ReviewedFixtureRule
    sha256: str


def _today() -> date:
    return datetime.now(UTC).date()


def _valid_passage(passage):
    # Dataclass equality alone accepts values such as 402.0 == 402. Require
    # exact primitive types before comparing either review or request evidence.
    return (type(passage) is AuthorizedPassage
            and all(type(getattr(passage, key)) is str for key in (
                "release_id", "snapshot_id", "active_role", "child_id", "parent_id", "document_id", "text"))
            and type(passage.start) is int and type(passage.end) is int
            and 0 <= passage.start < passage.end
            and passage.end - passage.start == len(passage.text) and bool(passage.text.strip()))


def _check_review(pin):
    if type(pin) is not ReviewPin or type(pin.rule) is not ReviewedFixtureRule or not valid_id(pin.sha256):
        raise ValueError
    rule = pin.rule
    if (
        rule.scope != "synthetic_fixture" or type(rule.scope) is not str
        or type(rule.review_reference) is not str
        or not rule.review_reference.startswith("synthetic-fixture:")
        or not rule.review_reference.removeprefix("synthetic-fixture:").strip()
    ):
        raise ValueError
    return _check_review_fields(rule, pin.sha256)


def _check_review_fields(rule, expected_digest):
    """Validate a typed caller's complete immutable review, without approval inference."""
    if (
        rule.question != normalize_question(rule.question)
        or type(rule.language) is not str or rule.language not in ("fr", "en", "ar")
        or type(rule.active_role) is not str or rule.active_role not in READ_ROLES
        or type(rule.validity_date) is not date
        or type(rule.conflict_clearance) is not str or rule.conflict_clearance not in ("clear", "unresolved")
        or not all(valid_id(v) for v in (rule.release_id, rule.snapshot_id,
                                        rule.publication_manifest_sha256, rule.source_manifest_sha256))
        or type(rule.inventory) is not tuple or not rule.inventory
        or any(type(s) is not ReviewedSource or type(s.document_id) is not str
               or not s.document_id.strip() or not valid_id(s.source_sha256) for s in rule.inventory)
        or tuple(s.document_id for s in rule.inventory) != tuple(sorted({s.document_id for s in rule.inventory}))
        or type(rule.provisions) is not tuple or not 1 <= len(rule.provisions) <= 5
        or any(type(p) is not ReviewedProvision or type(p.hit) is not HybridHit
               or not _valid_passage(p.passage) for p in rule.provisions)
        or type(rule.required_child_ids) is not tuple or not rule.required_child_ids
        or any(type(cid) is not str for cid in rule.required_child_ids)
        or len(set(rule.required_child_ids)) != len(rule.required_child_ids)
        or _review_digest(rule) != expected_digest
    ):
        raise ValueError
    ids = tuple(p.passage.child_id for p in rule.provisions)
    if len(set(ids)) != len(ids) or not set(rule.required_child_ids) <= set(ids):
        raise ValueError
    return rule


@dataclass(frozen=True, slots=True, repr=False)
class TrustedEligibilityAssessor:
    """Callable for the existing pipeline; configuration is trusted server code.

    Empty reviews are the production default. Nonempty reviews are synthetic
    fixtures only. No owner approval is inferred from hashes, type, source_type,
    a rule reference, or an ELIGIBLE value. Future production rules need a new
    explicit owner decision and trusted configuration through the separate
    production provider; this fixture assessor never accepts production records.
    """

    release_root: Path
    source_manifest: bytes = field(repr=False)
    encoder: object = field(repr=False)
    reviews: tuple[ReviewPin, ...] = ()
    clock: Callable[[], date] = field(default=_today, repr=False)

    def _validated_reviews(self):
        return tuple(_check_review(pin) for pin in self.reviews)

    def _matches_selected_subset(self, rule, evidence, verified):
        # Fixture reviews permit any already-validated subset containing all
        # required provisions. Production approval requires exact ordered equality.
        return True

    def __call__(self, *, context: AuthenticatedContext, question: str, language: str,
                 evidence: tuple[AuthorizedPassage, ...], release_id: str,
                 snapshot_id: str, validity_date: date) -> Decision:
        if not is_verified_context(context):
            raise ActiveRoleError("UNVERIFIED_CONTEXT")
        try:
            return self._assess(context, question, language, evidence, release_id, snapshot_id, validity_date)
        except (AuthenticationError, ActiveRoleError):
            raise
        except HTTPException as error:
            if error.status_code in (401, 403):
                raise
            return Decision.UNCERTAIN_VALIDITY
        except Exception:
            # No source details, approval contents, logs or exception chains.
            return Decision.UNCERTAIN_VALIDITY

    def _assess(self, context, question, language, evidence, release_id, snapshot_id, validity_date):
        if type(self.reviews) is not tuple:
            return Decision.UNCERTAIN_VALIDITY
        if not self.reviews:
            return Decision.UNAVAILABLE
        rules = self._validated_reviews()
        day = self.clock()
        if (type(language) is not str or type(validity_date) is not date or type(day) is not date
            or not valid_id(release_id) or not valid_id(snapshot_id)
            or day != validity_date):
            return Decision.UNCERTAIN_VALIDITY
        question = normalize_question(question)
        matches = [r for r in rules if (r.question, r.language, r.active_role) ==
                   (question, language, context.active_role)]
        if not matches:
            return Decision.INSUFFICIENT_EVIDENCE
        if len(matches) != 1:
            return Decision.UNCERTAIN_VALIDITY
        rule = matches[0]
        if rule.conflict_clearance != "clear":
            return Decision.UNRESOLVED_CONFLICT
        if (release_id, snapshot_id, validity_date) != (rule.release_id, rule.snapshot_id, rule.validity_date):
            return Decision.UNCERTAIN_VALIDITY
        if (type(self.source_manifest) is not bytes
            or sha256(self.source_manifest).hexdigest() != rule.source_manifest_sha256):
            return Decision.UNCERTAIN_VALIDITY
        # Reuse the complete verified loader: no new storage reader, query
        # inference, ranking, publication, pointer mutation or global search.
        handle = load_active_snapshot(
            self.release_root, manifest=self.source_manifest, snapshot_config=DraftSnapshotConfig(),
            validity_date=validity_date, encoder=self.encoder,
        )
        if (handle.release_id != release_id or handle.manifest_hash != rule.publication_manifest_sha256
            or handle.bm25.snapshot.candidate_snapshot_id != snapshot_id):
            return Decision.UNCERTAIN_VALIDITY
        index = next(i for i in handle.bm25.indexes if i.metadata.role == context.active_role)
        inventory = tuple(ReviewedSource(doc, handle.bm25._draft.documents[doc].source_sha256)
                          for doc in sorted(index.metadata.indexed_document_ids))
        if inventory != rule.inventory:
            return Decision.UNCERTAIN_VALIDITY
        # Revalidate original provision references against the pinned published
        # catalog. These are review references, never newly retrieved support.
        verified = hydrate_published_hits(
            handle, context, tuple(p.hit for p in rule.provisions),
            release_root=self.release_root, validity_date=validity_date,
        )
        if verified != tuple(p.passage for p in rule.provisions):
            return Decision.UNCERTAIN_VALIDITY
        if type(evidence) is not tuple or not evidence or len(evidence) > 5:
            return Decision.INSUFFICIENT_EVIDENCE
        reviewed = {p.child_id: p for p in verified}
        seen = set()
        for passage in evidence:
            if not _valid_passage(passage):
                return Decision.UNCERTAIN_VALIDITY
            if passage.active_role != context.active_role:
                return Decision.UNAUTHORIZED
            if passage.child_id in seen or passage != reviewed.get(passage.child_id):
                return Decision.UNCERTAIN_VALIDITY
            seen.add(passage.child_id)
        if not set(rule.required_child_ids) <= seen:
            return Decision.INSUFFICIENT_EVIDENCE
        if not self._matches_selected_subset(rule, evidence, verified):
            return Decision.UNCERTAIN_VALIDITY
        final_day = self.clock()
        if type(final_day) is not date or final_day != validity_date:
            return Decision.UNCERTAIN_VALIDITY
        return Decision.ELIGIBLE
