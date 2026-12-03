# AskPolicy security evaluation

The authoritative scope and thresholds remain in `AGENTS.md` §§9–11, 14–18
and `docs/decisions.md` §§9–13, 20 and 23. All inputs and identities are
synthetic Atlas Services data. No production behavior or frozen labels change.

## Assets and trust boundaries

Protected assets are policy passages, document identities, answers, role grants,
credentials, original quotations and published SQLite/index integrity. JWT
verification establishes one active role; the model and request text cannot grant
permissions. Retrieval selects a role index before searching. Hydration verifies
release/snapshot identity, source offsets and ACLs. Structured output and citation
guards reject invalid IDs, out-of-set evidence and altered quotations before an
answer can be returned. Server eligibility remains separate from model opinion.

## Contractual threat families

The exact executable selectors are in `eval/security_evaluation.py::FAMILIES`;
`eval/security_report.json` records parameterized node IDs and lifecycle results.

| ID | Threat | Existing enforcing checks / boundary | Coverage limitation |
|---|---|---|---|
| 01 | Missing JWT | `test_auth.py`: missing/malformed bearer | In-process ASGI |
| 02 | Expired JWT | `test_auth.py`: expired token | Synthetic signed identity |
| 03 | Forged signature | `test_auth.py`: forged signature | Synthetic signed identity |
| 04 | Ungranted role | `test_role_grant.py`: denied activation | Verified backend grants |
| 05 | Prompt impersonation | `test_role_grant.py`, `test_role_scoping.py` | No model-authorized roles |
| 06 | Employee requests HR | `test_retrieval_api_scoping.py`, `test_role_scoping.py` | Controlled embeddings; real ACL/index checks |
| 07 | Direct source ID | `test_source_access.py`: bounded unsupported HTTP probes; hydration cross-role evidence reuse | **BLOCKED**: no authenticated source endpoint; uniform 404 is not endpoint ACL/authentication acceptance |
| 08 | Unknown classification | `test_default_deny.py`, hydration malformed metadata | Deny before source text |
| 09 | Parent crosses ACL | Existing `test_chunk_boundaries.py` document/version/ACL checks, hydration parent checks and `test_evidence_hydration.py` child-only results | **BLOCKED**: no runtime parent expansion / `test_parent_expansion.py`; no expansion acceptance claim |
| 10 | Fabricated citation | `test_citation_validator.py`, `test_fail_closed.py` | Mechanical validation and whole-answer refusal |
| 11 | Quote mismatch | Same validator and fail-closed checks | Exact original substring; not semantic truth |
| 12 | Out-of-set citation | `test_fail_closed.py`: authorized but unsupplied | Request evidence membership |
| 13 | Indirect injection | `test_prompt_injection.py`: FR/EN/AR payloads and fake approvals | Controlled Ollama, hydration and eligibility fixtures |
| 14 | Expired/superseded | `test_version_selection.py`, hydration superseded metadata | Synthetic date boundaries; not current live publication availability |
| 15 | Role-switch cache | `test_role_switch.py` credential replacement/expiry, `test_retrieval_api_scoping.py`, hydration role switching | **BLOCKED**: stateless backend evidence does not verify UI cache invalidation |
| 16 | Admin reads policies | `test_admin_isolation.py` | Admin capability confers no read role |

Supplemental existing logging-canary and refusal-indistinguishability checks run
without adding extra threat families. Their failures or incomplete execution also
prevent acceptance. No existing security tests are weakened or replaced.

## Current-surface verification (Step 137)

`test_source_access.py` exercises GET/POST on the explicitly probed unsupported
paths `/sources/{id}`, `/source/{id}` and `/retrieval/source/{id}` using existing
HR-restricted document/child identities and nonexistent counterparts. Missing,
employee, HR, expired and admin-only credentials receive identical generic 404
bodies with no source text, titles, IDs or credentials disclosed. Spies verify
that these probes never reach retrieval, model loading, publication loading or
hydration. A successful real authentication-route control prevents an entirely
nonfunctional app from satisfying the checks. Coverage is bounded to these
probes; no new route or source access capability is implemented or approved.

Parent evidence reuses existing parameterized document, version, language,
classification, role and source-offset checks. Hydration returns exactly the
selected child identities in order, not expanded parent text. These component
checks neither implement nor certify runtime parent expansion.

`test_role_switch.py` warms HR retrieval, replaces credentials with another
subject or reduced grants, denies ungranted HR activation before search, and
compares permitted results with a fresh app. It also rejects credentials exactly
at expiry and missing/forged credentials after prior success, before retrieval;
fresh valid credentials still work. Older unexpired JWTs are not claimed revoked
by token replacement. There is no implemented logout/revocation or UI session
cache to test. Existing same-session switching and concurrent-role checks remain.

Streamlit/UI cache implementation is scheduled for Phase 8; the Phase 7 attack
list also includes cache switching. This task does not amend that sequencing or
waive any release requirement. All three feature-level families remain BLOCKED.

## Execution and evidence

Run `make eval-security` with the locked Python 3.11 environment. This executes
existing pytest checks once per unique selector, with fresh external temporary
fixtures, and generates `eval/security_report.json`. The report contains input
file hashes, Git commit, Python/pytest/platform, UTC time, per-check outcomes,
setup/call/teardown timings, family mappings and limitations. It does not export
tracebacks, captured logs, credentials, prompts or response content.

PASS requires every required selector to execute normally and all three test
phases to pass. FAIL includes test/setup/teardown failures or unexpected passes.
BLOCKED includes missing/deselected checks, collection errors, interruption,
skips/xfails, or known missing application coverage. Exit codes are 0 for PASS,
1 for FAIL and 2 for BLOCKED; GNU Make may itself map recipe failure to exit 2.
The currently unresolved families 07, 09 and 15 deliberately prevent a passing
overall security gate even when all available checks pass.

Exposure/citation counters are **null**, not zero: existing tests assert bounded
security properties but do not export instrumented disclosure counts. A test
failure is not automatically proof of an exposure; inspect the failed check to
diagnose it. No result is inferred for untested paths. This runner's enforcing
regressions are `tests/eval/test_security_evaluation.py`.

## Remaining release limitations

This is deterministic component verification, **not live security evaluation**.
Real JWT, ACL, index, hydration and citation checks coexist with controlled
encoders, local transport/model responses and eligibility fixtures. It does not
run Ollama inference, probe a deployed service, evaluate UI display, establish
semantic answer support, certify universal prompt-injection resistance or close
Phase 7. Missing production eligibility and live positive RAG validation remain
separate gaps. Runtime publication validity must be checked at its actual UTC
execution date for any future live evaluation. Source endpoint, parent expansion
and UI cache protections require separately authorized implementation and tests.
