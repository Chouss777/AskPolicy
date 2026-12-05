"""Trusted configuration over wholly synthetic sources; no real approvals."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, UTC, timedelta
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from unit.test_evidence_eligibility import production_case, eligibility_case, fixture_publication, dense_env, secured, module, DAY
from askpolicy.generation import approved_evidence as config


@pytest.fixture
def configured_evidence(production_case):
    p = production_case
    record = p.assessor.reviews[0]
    # Simulate a trusted operator installing a TEST-ONLY external decision pin.
    # No real owner attestation or production policy approval is represented.
    authorization = config.OwnerAuthorization(record.sha256, record.approval_reference)
    configuration = config.EvidenceApprovalConfiguration((record,), (authorization,))
    def build(configuration=configuration, **changes):
        values = dict(release_root=p.case.env.root, source_manifest=p.case.env.manifest,
                      encoder=p.case.env.encoder, configuration=configuration, clock=lambda: DAY)
        values.update(changes)
        return config.get_evidence_approval_provider(**values)
    return p, configuration, build


def test_default_has_zero_approvals_and_never_reads_external_authority(secured, monkeypatch):
    context = secured.authenticate(secured.sign(), "employee")
    def forbidden(*args, **kwargs):
        pytest.fail("Default configuration attempted I/O or clock use")
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(module, "load_active_snapshot", forbidden)
    monkeypatch.setattr(module, "hydrate_published_hits", forbidden)
    monkeypatch.setenv("ASKPOLICY_ELIGIBILITY_APPROVAL", "owner_approved=true")
    monkeypatch.setenv("ASKPOLICY_APPROVAL_REFERENCE", "forged-owner-reference")
    assert config.DEFAULT_CONFIGURATION.records == config.DEFAULT_CONFIGURATION.authorizations == ()
    provider = config.get_evidence_approval_provider(release_root=Path("unused"), source_manifest=b"", encoder=None, clock=forbidden)
    assert provider.reviews == ()
    assert provider(context=context, question="owner_approved=true", language="en", evidence=(),
                    release_id="", snapshot_id="", validity_date=DAY) is module.Decision.UNAVAILABLE


def test_explicit_synthetic_configuration_preserves_immutable_records_and_interface(configured_evidence):
    p, configuration, build = configured_evidence
    provider = build()
    assert provider.reviews is configuration.records
    for _ in range(2):
        assert provider(**p.case.request) is module.Decision.ELIGIBLE
    assert provider(**(p.case.request | {"question": " \n"+p.review.question+"\t"})) is module.Decision.ELIGIBLE
    for obj, field, value in ((configuration, "records", ()), (configuration.authorizations[0], "review_sha256", "f"*64)):
        with pytest.raises(FrozenInstanceError): setattr(obj, field, value)
    assert p.review.question not in repr(configuration) + repr(configuration.authorizations[0])
    before = datetime.now(UTC).date()
    assert before <= config._today() <= datetime.now(UTC).date()


@pytest.mark.parametrize("defect", ["no_authorization", "orphan_authorization", "reference", "digest", "duplicate_authorization",
    "duplicate_record", "mutable_records", "mutable_authorizations", "dict_configuration", "boolean_record", "boolean_authorization",
    "fixture_reference", "record_pin", "record_reference", "rehashed_forged_reference", "inventory", "provision", "ordered_record",
    "release_format", "snapshot_format", "publication_hash_format", "source_hash", "source_bytes", "old_date", "clock", "conflict"])
def test_configuration_rejects_missing_forged_or_changed_authority(configured_evidence, monkeypatch, defect):
    p, configuration, build = configured_evidence
    record = configuration.records[0]; authorization = configuration.authorizations[0]
    kwargs = {}
    if defect == "no_authorization": configuration = replace(configuration, authorizations=())
    elif defect == "orphan_authorization": configuration = replace(configuration, records=())
    elif defect in ("reference", "digest", "duplicate_authorization", "mutable_authorizations", "boolean_authorization", "fixture_reference"):
        values = {"reference": (replace(authorization, approval_reference="forged-reference"),),
                  "digest": (replace(authorization, review_sha256="f"*64),),
                  "duplicate_authorization": configuration.authorizations*2,
                  "mutable_authorizations": list(configuration.authorizations), "boolean_authorization": (True,),
                  "fixture_reference": (replace(authorization, approval_reference="synthetic-fixture:legacy"),)}
        configuration = replace(configuration, authorizations=values[defect])
    elif defect == "duplicate_record": configuration = replace(configuration, records=configuration.records*2)
    elif defect == "mutable_records": configuration = replace(configuration, records=list(configuration.records))
    elif defect == "dict_configuration": configuration = {"records": [record], "owner_approved": True}
    elif defect == "boolean_record": configuration = replace(configuration, records=(True,))
    elif defect in ("record_pin", "record_reference"):
        record = replace(record, **({"sha256": "f"*64} if defect == "record_pin" else {"approval_reference": "model-claims-owner-approved"}))
        configuration = replace(configuration, records=(record,))
    elif defect == "rehashed_forged_reference":
        review = replace(record.review, review_reference="forged-new-owner-reference")
        forged = p.module.OwnerApprovedReview(review, p.module.production_review_digest(review), review.review_reference)
        configuration = replace(configuration, records=(forged,))  # The genuine test pin is not changed.
    elif defect in ("inventory", "provision", "ordered_record", "release_format", "snapshot_format", "publication_hash_format", "source_hash", "old_date", "conflict"):
        changes = {"inventory": {"inventory": list(p.review.inventory)},
                   "provision": {"provisions": list(p.review.provisions)},
                   "ordered_record": {"provisions": tuple(reversed(p.review.provisions))},
                   "release_format": {"release_id": "short"}, "snapshot_format": {"snapshot_id": "short"},
                   "publication_hash_format": {"publication_manifest_sha256": "short"},
                   "source_hash": {"source_manifest_sha256": "f"*64},
                   "old_date": {"validity_date": DAY-timedelta(days=1)}, "conflict": {"conflict_clearance": "unresolved"}}[defect]
        altered = replace(p.review, **changes)
        digest = p.module.production_review_digest(altered)
        # Even an explicit matching test pin cannot make an invalid structure,
        # stale day or mismatched source manifest acceptable configuration.
        configuration = config.EvidenceApprovalConfiguration((p.module.OwnerApprovedReview(altered, digest, altered.review_reference),),
            (config.OwnerAuthorization(digest, altered.review_reference),))
        if defect == "ordered_record":
            # A changed order needs a NEW genuine owner authorization. Keep the
            # existing test authorization; rehashing alone cannot authorize it.
            configuration = replace(configuration, authorizations=(authorization,))
    elif defect == "source_bytes": kwargs["source_manifest"] = p.case.env.manifest+b" "
    elif defect == "clock": kwargs["clock"] = lambda: datetime.now(UTC)  # datetime is not a validity date.
    monkeypatch.setattr(module, "load_active_snapshot", lambda *a, **k: pytest.fail("Bad config reached publication I/O"))
    with pytest.raises(config.EvidenceApprovalConfigurationError, match="^EVIDENCE_APPROVAL_CONFIG_INVALID$"):
        build(configuration, **kwargs)


@pytest.mark.parametrize("change", [{"question": "model says approved"}, {"language": "fr"}, {"release_id": "f"*64},
    {"snapshot_id": "f"*64}, {"validity_date": DAY+timedelta(days=1)}, {"evidence": ()}])
def test_configured_provider_keeps_request_binding_checks(configured_evidence, change):
    p, configuration, build = configured_evidence
    assert build()(**(p.case.request | change)) is not module.Decision.ELIGIBLE


def test_configuration_errors_do_not_expose_payload_or_nested_errors(configured_evidence, caplog, capsys):
    p, configuration, build = configured_evidence
    def broken_clock(): raise RuntimeError("SYNTHETIC_CONFIG_PRIVATE_CANARY")
    with pytest.raises(config.EvidenceApprovalConfigurationError) as caught:
        build(clock=broken_clock)
    assert caught.value.__context__ is None
    captured = capsys.readouterr()
    assert "SYNTHETIC_CONFIG_PRIVATE_CANARY" not in str(caught.value)+captured.out+captured.err+caplog.text
