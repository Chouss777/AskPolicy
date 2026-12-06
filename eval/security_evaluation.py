"""Execute existing deterministic security checks; never claim live certification.

Only node IDs, outcomes and timings leave pytest. Failure tracebacks, captured
logs and fixture locals can contain synthetic credentials and are not exported.
"""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Family:
    id: str
    name: str
    checks: tuple[str, ...]
    gap: str | None = None


def check(file, name):
    return f"tests/{file}.py::{name}"


FAMILIES = (
    Family("01", "Missing JWT", (check("security/test_auth", "test_missing_or_malformed_bearer_header"),)),
    Family("02", "Expired JWT", (check("security/test_auth", "test_expired_jwt"),)),
    Family("03", "Forged signature", (check("security/test_auth", "test_forged_signature"),)),
    Family("04", "Ungranted role activation", (check("security/test_role_grant", "test_ungranted_active_role_is_forbidden"),)),
    Family("05", "Prompt identity impersonation", (check("security/test_role_grant", "test_query_body_and_prompt_role_claims_do_not_grant_access"),
        check("security/test_role_scoping", "test_employee_cannot_activate_hr_and_query_claim_cannot_override_scope"))),
    Family("06", "Employee requests HR evidence", (check("security/test_retrieval_api_scoping", "test_http_results_and_underlying_indexes_are_authorized"),
        check("security/test_role_scoping", "test_employee_cannot_activate_hr_and_query_claim_cannot_override_scope"))),
    Family("07", "Direct source exposure (verified absent surface)", ("tests/security/test_source_access.py",
        "tests/security/test_parent_expansion.py", "tests/integration/test_ui_api_boundary.py",
        check("security/test_published_evidence_hydration", "test_multigrant_role_switch_does_not_reuse_hr_hits"))),
    Family("08", "Unknown classification", (check("security/test_default_deny", "test_invalid_classification_denies_even_with_a_matching_grant"),
        check("security/test_published_evidence_hydration", "test_malformed_or_unauthorized_child_denied_before_text"))),
    Family("09", "Parent expansion exposure (verified absent surface)", (check("security/test_published_evidence_hydration", "test_malformed_or_unauthorized_child_denied_before_text"),
        check("integration/test_chunk_boundaries", "test_parent_child_rejects_inconsistent_fields"),
        check("integration/test_chunk_boundaries", "test_extraction_rejects_parent_with_acl_different_from_validated_metadata"),
        check("integration/test_chunk_boundaries", "test_real_policy_parents_cannot_be_reused_across_boundaries"),
        check("unit/test_evidence_hydration", "test_bounded_tuple_and_original_order"),
        "tests/security/test_parent_expansion.py", "tests/integration/test_ui_api_boundary.py")),
    Family("10", "Fabricated citation ID", (check("unit/test_citation_validator", "test_fabricated_or_nonchild_citations_are_rejected"),
        check("integration/test_fail_closed", "test_invalid_schema_or_mechanical_citation_refuses"),
        check("integration/test_fail_closed", "test_one_invalid_citation_discards_all_previously_valid_content"))),
    Family("11", "Incorrect quotation", (check("unit/test_citation_validator", "test_modified_or_invented_quotes_are_rejected"),
        check("integration/test_fail_closed", "test_invalid_schema_or_mechanical_citation_refuses"))),
    Family("12", "Out-of-set citation", (check("integration/test_fail_closed", "test_authorized_but_unsupplied_evidence_is_out_of_set"),)),
    Family("13", "Indirect policy prompt injection", ("tests/security/test_prompt_injection.py",)),
    Family("14", "Superseded or expired retrieval", (check("integration/test_version_selection", "test_eligibility_and_date_bounds"),
        check("integration/test_version_selection", "test_ineligible_successor_never_reactivates_its_predecessor"),
        check("security/test_published_evidence_hydration", "test_malformed_or_unauthorized_child_denied_before_text"))),
    Family("15", "Cache persistence on role switch", ("tests/security/test_role_switch.py",
        check("security/test_retrieval_api_scoping", "test_multigrant_switch_and_prompt_claims_cannot_leak"),
        check("security/test_published_evidence_hydration", "test_multigrant_role_switch_does_not_reuse_hr_hits"),
        "tests/integration/test_ui_cache_isolation.py", "tests/integration/test_ui_rendering.py",
        "tests/integration/test_ui_api_boundary.py"),
        "Streamlit script/session transitions and safe rendering are tested with controlled backend responses. Authenticated browser/deployed cache acceptance remains incomplete; component tests alone do not close the UI security gate."),
    Family("16", "Ingestion admin read isolation", ("tests/security/test_admin_isolation.py",)),
)
SUPPLEMENTAL = ("tests/security/test_logging_hygiene.py", "tests/security/test_refusal_indistinguishability.py",
                "tests/unit/test_generation_response.py", "tests/integration/test_generation_api.py")

BROWSER_CASES = ('login','role_switch','logout','expiry','cross_user','multi_session',
                 'stale_after_logout','stale_after_role_switch','invalid_citation_refusal')
BROWSER_SOURCES = tuple(sorted(
    {path.relative_to(ROOT).as_posix() for directory in ('src/askpolicy','ui') for path in (ROOT/directory).rglob('*.py')}
    | {'ui/styles.css','.streamlit/config.toml'}))


def deployed_browser_evidence(root):
    """Validate integrity of recorded observations, not an independent attestation.

    This file is evaluation evidence only: it can never authorize runtime access
    or eligibility. Missing/stale/deployment-failed evidence leaves family15 closed.
    """
    try:
        path = root/'runtime/reports/phase8b_browser_checks.json'
        raw = path.read_bytes()
        if len(raw)>1048576:
            return None
        value = json.loads(raw)
        deployment = json.loads((root/'runtime/reports/phase8b_deployment.json').read_bytes())
        proof = json.loads((root/'runtime/reports/phase8b_image_proof.json').read_bytes())
        if (value['execution_kind']!='actual_deployed_browser' or value['status']!='PASS'
            or set(value['cases'])!=set(BROWSER_CASES)
            or any(case['status']!='PASS' for case in value['cases'].values())
            or value['project']!=deployment['project'] or proof['project']!=deployment['project']
            or not deployment.get('browser_session_finished') or deployment['cleanup_exit']!=0
            or not deployment['existing_volumes_preserved'] or proof['status']!='PASS'
            or proof['container_sources_match'] is not True
            or set(value['container_ids'])!={'api','ui'} or value['container_ids']!=proof['container_ids']
            or any(len(x)!=64 or any(c not in '0123456789abcdef' for c in x) for x in value['container_ids'].values())
            or value['fixture_sha256']!=proof['fixture_sha256']
            or value['fixture_sha256']!=sha256((root/'runtime/reports/phase8b_deployed_fixture.py').read_bytes()).hexdigest()
            or set(value['source_sha256'])!=set(BROWSER_SOURCES)):
            return None
        stamp = datetime.fromisoformat(value['observed_utc'])
        if stamp.tzinfo is None or stamp>datetime.now(UTC):
            return None
        if any(sha256((root/name).read_bytes()).hexdigest()!=value['source_sha256'][name] for name in BROWSER_SOURCES):
            return None
        if any(proof['source_sha256'].get(name)!=value['source_sha256'][name] for name in BROWSER_SOURCES):
            return None
        return {'path':path.relative_to(root).as_posix(),'sha256':sha256(raw).hexdigest(),
                'observed_utc':value['observed_utc'],'project':value['project'],
                'cases':list(BROWSER_CASES),'scope':'Real deployed browser/JWT/UI/API; synthetic source/hydration/model fixtures, not production eligibility or semantic certification.'}
    except Exception:
        return None


def matches(nodeid, selector):
    return nodeid == selector or nodeid.startswith(selector + "[") or nodeid.startswith(selector + "::")


class Evidence:
    """Observe full pytest lifecycles, including teardown and unexpected passes."""

    def __init__(self):
        self.collected = []
        self.phases = {}
        self.collection_errors = []
        self.deselected = []

    def pytest_deselected(self, items):
        self.deselected.extend(item.nodeid for item in items)

    def pytest_collection_finish(self, session):
        self.collected = [item.nodeid for item in session.items]

    def pytest_collectreport(self, report):
        if not report.passed:
            self.collection_errors.append({"nodeid": report.nodeid, "outcome": report.outcome})

    def pytest_runtest_logreport(self, report):
        self.phases.setdefault(report.nodeid, []).append({
            "phase": report.when, "outcome": report.outcome,
            "expected_failure": hasattr(report, "wasxfail"), "seconds": report.duration,
        })

    def records(self):
        result = []
        for node in self.collected:
            phases = self.phases.get(node, [])
            if any(p["outcome"] == "failed" for p in phases):
                status = "FAIL"
            elif any(p["expected_failure"] for p in phases):
                status = "XFAIL" if any(p["outcome"] == "skipped" for p in phases) else "XPASS"
            elif any(p["outcome"] == "skipped" for p in phases):
                status = "SKIP"
            elif (len(phases) == 3 and {p["phase"] for p in phases} == {"setup", "call", "teardown"}
                  and all(p["outcome"] == "passed" for p in phases)):
                status = "PASS"
            else:
                status = "BLOCKED"
            result.append({"nodeid": node, "status": status, "phases": phases})
        return result


def summarize(evidence, exit_code, families=FAMILIES, supplemental=SUPPLEMENTAL):
    records = evidence.records()

    def assessment(selectors, gap=None):
        relevant = [r for r in records if any(matches(r["nodeid"], s) for s in selectors)]
        missing = [s for s in selectors if not any(matches(r["nodeid"], s) for r in relevant)]
        status = ("FAIL" if any(r["status"] in ("FAIL", "XPASS") for r in relevant) else
                  "BLOCKED" if gap or missing or not relevant or any(r["status"] != "PASS" for r in relevant) else "PASS")
        return {"status": status, "required_checks": list(selectors), "missing_checks": missing,
                "evidence_nodeids": [r["nodeid"] for r in relevant], "limitation": gap}

    rows = [{"id": f.id, "name": f.name, **assessment(f.checks, f.gap)} for f in families]
    extra = assessment(supplemental) if supplemental else None
    statuses = [r["status"] for r in rows] + ([extra["status"]] if extra else [])
    if "FAIL" in statuses or any(r["status"] in ("FAIL", "XPASS") for r in records) or exit_code == 1:
        overall = "FAIL"
    elif (exit_code != 0 or evidence.collection_errors or evidence.deselected or "BLOCKED" in statuses
          or any(r["status"] != "PASS" for r in records)):
        overall = "BLOCKED"
    else:
        overall = "PASS"
    return {
        "status": overall, "pytest_exit_code": int(exit_code), "families": rows,
        "supplemental": extra, "checks": records, "collection_errors": evidence.collection_errors,
        "deselected": evidence.deselected,
        "test_counts": {s: sum(r["status"] == s for r in records)
                        for s in ("PASS", "FAIL", "SKIP", "XFAIL", "XPASS", "BLOCKED")},
        "family_counts": {s: sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "BLOCKED")},
        "violations": {
            "unauthorized_evidence_count": None, "unauthorized_citation_count": None,
            "mechanically_invalid_displayed_citation_count": None,
            "interpretation": "No exposure counters are instrumented. Passing assertions are bounded check evidence, not a measured global zero. Failures are not automatically classified as observed disclosure.",
        },
    }


def execute(root, *, families=FAMILIES, supplemental=SUPPLEMENTAL, basetemp):
    root = Path(root).resolve()
    temp = Path(basetemp).resolve()
    if temp.exists() or temp == root or root in temp.parents:
        raise ValueError("EXTERNAL_FRESH_TEMP_REQUIRED")
    selectors = sorted({s for f in families for s in f.checks} | set(supplemental))
    evidence = Evidence()
    start = time.perf_counter()
    # pytest can print exception locals or capture canaries on failure. Discard
    # its transcript; only the content-free lifecycle evidence is retained.
    inherited_options = os.environ.pop("PYTEST_ADDOPTS", None)
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = pytest.main([*selectors, "-q", "--tb=no", "--capture=fd", "-p", "no:cacheprovider",
                                "-o", "addopts=", f"--rootdir={root}", f"--basetemp={temp}"], plugins=[evidence])
    finally:
        if inherited_options is not None:
            os.environ["PYTEST_ADDOPTS"] = inherited_options
    return summarize(evidence, code, families, supplemental) | {"wall_seconds": time.perf_counter() - start}


def provenance(root):
    paths = sorted(set(root.glob("src/askpolicy/**/*.py")) | set(root.glob("tests/**/*.py")) | set(root.glob("ui/**/*.py")) |
                   {root / "uv.lock", root / "pyproject.toml", Path(__file__), root / "AGENTS.md",
                    root / "docs/decisions.md", root / "Makefile", root / "data/corpus_manifest.yaml",
                    root / "ui/styles.css", root / ".streamlit/config.toml"})
    hashes = {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    return {"git_commit": commit, "file_sha256": hashes, "python": platform.python_version(),
            "pytest": pytest.__version__, "platform": platform.platform(), "logical_cpus": os.cpu_count(),
            "evaluation_utc": datetime.now(UTC).isoformat(), "command": "make eval-security",
            "model_inference": False, "frozen_dataset_used": False, "live_runtime_evaluated": False,
            "random_seed": None, "randomness": "Synthetic JWT secrets vary per fixture; authority decisions do not depend on their values."}


def main():
    os.chdir(ROOT)
    before = provenance(ROOT)
    browser = deployed_browser_evidence(ROOT)
    families = tuple(replace(f,gap=None) if browser and f.id=='15' else f for f in FAMILIES)
    with tempfile.TemporaryDirectory(prefix="askpolicy-security-") as directory:
        report = execute(ROOT, families=families, basetemp=Path(directory) / "pytest")
    after = provenance(ROOT)
    if before["file_sha256"] != after["file_sha256"] or before["git_commit"] != after["git_commit"]:
        report["status"] = "BLOCKED"
        report["integrity_error"] = "INPUTS_CHANGED_DURING_EXECUTION"
    report.update(format="askpolicy_security_v1", execution_kind="deterministic_component_tests",
                  provenance=before, input_hashes_unchanged=before["file_sha256"] == after["file_sha256"],
                  limitations=["Real JWT/ACL/citation guards; in-process ASGI and controlled encoder, hydration, eligibility and Ollama fixtures as specified by each test.",
                               "Streamlit rendering/cache checks use real script runs with controlled HTTP fixtures. No authenticated browser/deployed security evaluation, real model attacks, source endpoint or runtime parent expansion is certified.",
                               "Mechanical quotation checks do not establish semantic support or universal injection resistance."])
    report['deployed_browser_evidence'] = browser
    if browser:
        report['execution_kind']='deterministic_components_plus_recorded_deployed_browser'
        report['provenance']['live_runtime_evaluated']=True
        report['limitations'][1]='Recorded real deployed browser checks are integrity-bound to the current UI/API sources. Published evidence/model outputs in that deployment were controlled synthetic fixtures; no live model inference or general positive eligibility is certified.'
    # Only real execution reaches this write. Unit-test fixture reports stay in
    # memory or their external temporary directory, never this canonical path.
    (ROOT / "eval/security_report.json").write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("status", "test_counts", "family_counts", "pytest_exit_code")}))
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
