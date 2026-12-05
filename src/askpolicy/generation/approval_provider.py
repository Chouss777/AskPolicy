"""Opt-in trusted server approval records; no built-in production approvals.

Only trusted application configuration may supply records after an independent
owner decision. Types, fingerprints and reference strings cannot establish that
a human decision occurred. No request/model/environment/file/dataset loader or
signature minting exists here. Empty configuration always refuses without I/O.
Synthetic tests simulate that trusted configuration; they approve no real case.
"""

from dataclasses import dataclass, field

from .eligibility import (
    ReviewedFixtureRule, TrustedEligibilityAssessor, _check_review_fields,
    _review_digest, valid_id,
)


@dataclass(frozen=True, slots=True, repr=False)
class ProductionReview(ReviewedFixtureRule):
    """Same immutable source bindings, with a distinct production record type.

    Provisions enumerate the COMPLETE allowed selected subset in exact order;
    required_child_ids additionally identify its indispensable support.
    """

    scope: str = "production"


def production_review_digest(review: ProductionReview) -> str:
    """Detect record changes only; never confer owner approval."""
    if type(review) is not ProductionReview:
        raise ValueError("INVALID_APPROVAL_RECORD")
    return _review_digest(review)


@dataclass(frozen=True, slots=True, repr=False)
class OwnerApprovedReview:
    """An externally approved review explicitly installed by trusted server code.

    approval_reference must identify the real owner decision for this exact
    fingerprint. Constructing this object is not a signature or approval process.
    No real instances are installed by the project; test instances are synthetic.
    """

    review: ProductionReview
    sha256: str
    approval_reference: str


@dataclass(frozen=True, slots=True, repr=False)
class ProductionApprovalProvider(TrustedEligibilityAssessor):
    """Existing callable interface and security checks; explicit configuration only.

    Caller-supplied request data must never populate reviews. The empty default
    is intentionally unchanged. This class is not wired into any runtime/evaluator.
    """

    reviews: tuple[OwnerApprovedReview, ...] = field(default=(), repr=False)

    def _validated_reviews(self):
        rules = []
        for record in self.reviews:
            if type(record) is not OwnerApprovedReview or type(record.review) is not ProductionReview:
                raise ValueError
            review = record.review
            if (
                not valid_id(record.sha256)
                or type(record.approval_reference) is not str
                or not record.approval_reference.strip()
                or record.approval_reference.startswith("synthetic-fixture:")
                or type(review.review_reference) is not str
                or review.review_reference != record.approval_reference
                or review.scope != "production" or type(review.scope) is not str
            ):
                raise ValueError
            rules.append(_check_review_fields(review, record.sha256))
        return tuple(rules)

    def _matches_selected_subset(self, rule, evidence, verified):
        # The shared boundary has already checked exact primitive types, ACLs,
        # unique identities, source text, all required IDs and published bindings.
        # No shorter/reordered/extra subset is authorized by this exact approval.
        return evidence == verified
