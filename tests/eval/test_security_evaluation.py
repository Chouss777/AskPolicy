"""Runner regressions use synthetic lifecycles and a tiny external pytest suite."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("security_evaluation", ROOT / "eval/security_evaluation.py")
import sys
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def observed(status="passed", *, phase="call", expected=False, node="tests/test_fixture.py::test_safe"):
    report = SimpleNamespace(nodeid=node, when=phase, outcome=status, duration=0.01)
    if expected:
        report.wasxfail = "synthetic expected failure"
    return report


def recorded():
    e = runner.Evidence()
    e.collected = ["tests/test_fixture.py::test_safe"]
    for phase in ("setup", "call", "teardown"):
        e.pytest_runtest_logreport(observed(phase=phase))
    return e


FAMILY = (runner.Family("fixture", "Synthetic lifecycle", ("tests/test_fixture.py::test_safe",)),)


def summary(e, code=0):
    return runner.summarize(e, code, FAMILY, ())


def test_contract_has_sixteen_unique_families_and_explicit_unresolved_gaps():
    assert [f.id for f in runner.FAMILIES] == [f"{n:02}" for n in range(1, 17)]
    assert len({f.name for f in runner.FAMILIES}) == 16
    assert {f.id for f in runner.FAMILIES if f.gap} == {"15"}
    for identity in ("07", "09"):
        family = next(f for f in runner.FAMILIES if f.id == identity)
        assert 'verified absent surface' in family.name
        assert 'tests/security/test_parent_expansion.py' in family.checks
        assert 'tests/integration/test_ui_api_boundary.py' in family.checks
    for family in runner.FAMILIES:
        assert family.checks
        for selector in family.checks:
            file, *function = selector.split("::")
            source = (ROOT / file).read_text(encoding="utf-8")
            if function:
                assert f"def {function[0]}(" in source
    assert "tests/security/test_logging_hygiene.py" in runner.SUPPLEMENTAL


def test_complete_execution_passes_without_inventing_exposure_counts():
    result = summary(recorded())
    assert result["status"] == result["families"][0]["status"] == "PASS"
    assert result["test_counts"] == dict(PASS=1, FAIL=0, SKIP=0, XFAIL=0, XPASS=0, BLOCKED=0)
    assert all(result["violations"][key] is None for key in (
        "unauthorized_evidence_count", "unauthorized_citation_count", "mechanically_invalid_displayed_citation_count"))


@pytest.mark.parametrize("phase", ["setup", "call", "teardown"])
def test_failure_in_any_phase_fails_even_with_successful_other_phases(phase):
    e = recorded()
    e.phases[e.collected[0]][("setup", "call", "teardown").index(phase)]["outcome"] = "failed"
    result = summary(e, 1)
    assert result["status"] == result["families"][0]["status"] == "FAIL"
    assert result["test_counts"]["FAIL"] == 1
    assert result["violations"]["unauthorized_evidence_count"] is None


@pytest.mark.parametrize("outcome,expected,count,status", [
    ("skipped", False, "SKIP", "BLOCKED"), ("skipped", True, "XFAIL", "BLOCKED"),
    ("passed", True, "XPASS", "FAIL"),
])
def test_skips_and_expected_failures_never_satisfy_mandatory_coverage(outcome, expected, count, status):
    e = recorded(); e.phases[e.collected[0]][1].update(outcome=outcome, expected_failure=expected)
    result = summary(e)
    assert result["status"] == status
    assert result["test_counts"][count] == 1 and result["test_counts"]["PASS"] == 0


@pytest.mark.parametrize("defect", ["empty", "missing_call", "missing_teardown", "collection", "interrupted", "deselected"])
def test_missing_execution_or_collection_errors_block(defect):
    e = recorded(); code = 0
    if defect == "empty":
        e.collected = []
    elif defect.startswith("missing_"):
        e.phases[e.collected[0]] = [p for p in e.phases[e.collected[0]] if p["phase"] != defect[8:]]
    elif defect == "collection":
        e.collection_errors = [{"nodeid": "fixture", "outcome": "failed"}]
    elif defect == "interrupted":
        code = 2
    else:
        e.deselected = ["tests/test_fixture.py::test_safe[missing]"]
    assert summary(e, code)["status"] == "BLOCKED"


def test_a_missing_selector_cannot_be_hidden_by_another_passing_selector():
    f = (runner.Family("fixture", "Coverage", (*FAMILY[0].checks, "tests/test_fixture.py::test_missing")),)
    result = runner.summarize(recorded(), 0, f, ())
    assert result["status"] == "BLOCKED"
    assert result["families"][0]["missing_checks"] == ["tests/test_fixture.py::test_missing"]


def test_known_gap_stays_blocked_despite_passing_supporting_checks():
    f = (runner.Family("fixture", "Source endpoint", FAMILY[0].checks, "Source endpoint unavailable"),)
    result = runner.summarize(recorded(), 0, f, ())
    assert result["families"][0]["evidence_nodeids"]
    assert result["status"] == result["families"][0]["status"] == "BLOCKED"


@pytest.mark.parametrize("identity", ["15"])
def test_actual_feature_gap_remains_blocked_when_every_mapped_check_passes(identity):
    family = next(f for f in runner.FAMILIES if f.id == identity)
    evidence = runner.Evidence()
    for selector in family.checks:
        node = selector if "::" in selector else selector + "::test_synthetic_surface"
        evidence.collected.append(node)
        for phase in ("setup", "call", "teardown"):
            evidence.pytest_runtest_logreport(observed(phase=phase, node=node))
    result = runner.summarize(evidence, 0, (family,), ())
    assert result["test_counts"]["PASS"] == len(family.checks)
    assert result["families"][0]["missing_checks"] == []
    assert result["status"] == result["families"][0]["status"] == "BLOCKED"
    assert result["families"][0]["limitation"] == family.gap
    # All-or-nothing evidence: an actual failing surface probe still takes
    # precedence over BLOCKED, without inventing a disclosure classification.
    evidence.phases[evidence.collected[0]][1]["outcome"] = "failed"
    assert runner.summarize(evidence, 1, (family,), ())["families"][0]["status"] == "FAIL"


def test_surface_and_existing_parent_checks_are_selected_without_replacing_feature_gaps():
    by_id = {f.id: f for f in runner.FAMILIES}
    assert "tests/security/test_source_access.py" in by_id["07"].checks
    assert "tests/security/test_role_switch.py" in by_id["15"].checks
    assert runner.check("integration/test_chunk_boundaries", "test_parent_child_rejects_inconsistent_fields") in by_id["09"].checks
    assert runner.check("integration/test_chunk_boundaries", "test_extraction_rejects_parent_with_acl_different_from_validated_metadata") in by_id["09"].checks
    assert runner.check("integration/test_chunk_boundaries", "test_real_policy_parents_cannot_be_reused_across_boundaries") in by_id["09"].checks
    assert runner.check("unit/test_evidence_hydration", "test_bounded_tuple_and_original_order") in by_id["09"].checks
    assert by_id['15'].gap
    # Step 154/Phase 8 explicitly permits tested absence instead of invented
    # source/expansion capabilities; all original boundary selectors remain.
    assert all(not by_id[i].gap and 'verified absent surface' in by_id[i].name for i in ('07','09'))


@pytest.mark.parametrize('identity',['07','09'])
def test_absent_surface_family_requires_every_old_and_new_boundary_check(identity):
    family = next(f for f in runner.FAMILIES if f.id == identity)
    evidence = runner.Evidence()
    for selector in family.checks:
        node = selector if '::' in selector else selector+'::test_fixture_surface'
        evidence.collected.append(node)
        for phase in ('setup','call','teardown'):
            evidence.pytest_runtest_logreport(observed(phase=phase,node=node))
    assert runner.summarize(evidence,0,(family,),())['families'][0]['status'] == 'PASS'
    node = evidence.collected[-1]
    evidence.phases[node][1]['outcome'] = 'failed'
    assert runner.summarize(evidence,1,(family,),())['families'][0]['status'] == 'FAIL'
    evidence.collected.remove(node)
    assert runner.summarize(evidence,0,(family,),())['families'][0]['status'] == 'BLOCKED'


def test_supplemental_logging_failure_is_not_ignored():
    result = runner.summarize(recorded(), 0, FAMILY, ("tests/test_fixture.py::test_missing",))
    assert result["supplemental"]["status"] == result["status"] == "BLOCKED"


def test_lifecycle_export_never_retains_exception_text_or_captured_payload():
    e = runner.Evidence(); e.collected = ["tests/test_fixture.py::test_safe"]
    report = observed("failed")
    report.longrepr = report.capstdout = report.caplog = "SYNTHETIC_SECRET_PROMPT_136"
    e.pytest_runtest_logreport(report)
    assert "SYNTHETIC_SECRET_PROMPT_136" not in json.dumps(summary(e, 1))


def test_selector_matching_is_exact_and_includes_parameter_variants_only():
    assert runner.matches("t.py::test_one[a]", "t.py::test_one")
    assert runner.matches("t.py::test_one", "t.py")
    assert not runner.matches("t.py::test_one_more", "t.py::test_one")
    assert not runner.matches("t.py::test_one", "other/t.py")


def test_real_pytest_hooks_capture_pass_fail_skip_xfail_and_teardown(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k nonexistent_case")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_fixture.py").write_text('''import pytest
def test_pass(): assert 2 + 2 == 4
def test_fail(): assert False, "SYNTHETIC_SECRET_PROMPT_136"
@pytest.mark.skip(reason="fixture")
def test_skip(): pass
@pytest.mark.xfail(reason="fixture")
def test_xfail(): assert False
@pytest.fixture
def broken():
    yield
    raise RuntimeError("SYNTHETIC_SECRET_PROMPT_136")
def test_teardown(broken): pass
''', encoding="utf-8")
    result = runner.execute(tmp_path, families=(runner.Family("fixture", "External synthetic suite", ("tests/test_fixture.py",)),),
                            supplemental=(), basetemp=tmp_path.parent / (tmp_path.name + "-fixtures"))
    assert result["pytest_exit_code"] == 1 and result["status"] == "FAIL"
    assert result["test_counts"] == dict(PASS=1, FAIL=2, SKIP=1, XFAIL=1, XPASS=0, BLOCKED=0)
    assert "SYNTHETIC_SECRET_PROMPT_136" not in json.dumps(result)
    assert __import__("os").environ["PYTEST_ADDOPTS"] == "-k nonexistent_case"


def test_temp_path_cannot_be_existing_or_inside_repository(tmp_path):
    with pytest.raises(ValueError, match="EXTERNAL_FRESH_TEMP_REQUIRED"):
        runner.execute(tmp_path, basetemp=tmp_path / "inside")
    with pytest.raises(ValueError, match="EXTERNAL_FRESH_TEMP_REQUIRED"):
        runner.execute(tmp_path, basetemp=tmp_path.parent)


def test_make_target_uses_only_runner_and_documented_gaps_are_explicit():
    recipe = (ROOT / "Makefile").read_text(encoding="utf-8").split("\neval-security:\n")[1].split("\neval-generation:")[0]
    assert recipe.strip() == "uv run --locked --no-sync python -B eval/security_evaluation.py"
    text = (ROOT / "docs/threat-model.md").read_text(encoding="utf-8")
    for term in ("source endpoint", "parent expansion", "UI cache", "BLOCKED", "semantic", "controlled"):
        assert term in text
