# Phase 8 — Sovereign Dossier implementation and acceptance

**BLOCKED for Phase 8 closure / portfolio release. Non-production bounded implementation ready for owner code review only.**

Baseline: `fcf0a554516cc10f94e6e19ad45fe2316c351c05` (main initially clean). Owner Step154 conditional acceptance is preserved, not reopened. No inference, publication, model/retrieval setting change, production approval activation, frozen-label change, commit or push.

## Acceptance matrix

| Requirement | Verdict | Actual evidence / limit |
|---|---|---|
| Offline theme and safe text | PASS | ui/app.py, views.py, styles.css and .streamlit/config.toml; AppTest plus observed browser sign-in/Arabic mobile layout. Static CSS/allowlisted RTL markup only; dynamic text/code is never HTML. |
| Existing FastAPI integration | PASS (bounded) | Only GET /auth/verify and POST /retrieval/search; local nonredirecting HTTP, no proxy/cloud fallback, bounded input/output, no-store contract and content-free errors. Real local HTTP fixtures and existing JWT/ACL tests; no live published retrieval run. |
| Session/role/user/logout/expiry and stale replies | PASS (component) | Real Streamlit AppTest runs, separate sessions, revoked/expired authority fixtures and cross-thread epoch tests. Backend authority rechecked before retained display and before/after search. Connected heartbeat every two seconds; no instantaneous clearing in a suspended browser or JWT revocation claim. |
| Authenticated deployed UI-cache acceptance | BLOCKED | Family15 stays BLOCKED. Browser observations cover only anonymous credential/language state; full authenticated answer/evidence/cache lifecycle in the deployed application is not established. |
| Source-access exposure | PASS (absent surface) | Exact actual factory route inventory with no mounts, role/method-negative probes, no data access, no UI source requests, plus all previous hydration/ACL checks. No source endpoint exists; no endpoint security implementation is claimed. |
| Parent-expansion exposure | PASS (absent surface) | No parent route, strict rejection of expansion/source fields before search, existing parent/document/version/ACL boundary tests and HTTP-only UI. No expansion feature exists or is invented. |
| Validated positive ruling UI | PASS (isolated fixtures) | Synthetic outputs first pass the real existing backend guard. Safe quotes, canonical IDs, consistent display-only E aliases, multiple quotes, explicit fixture label and protected refusals are checked. Normal UI never loads fixtures or displays a positive verification badge from retrieval IDs. |
| Live answer/source/name functionality | BLOCKED | Existing backend has no generation/source HTTP response or verified user-name metadata, nor password login. UI states unavailability; no invented evidence, metadata, authentication system or endpoint. A separately approved contract is needed for those branches. |
| EN/FR/AR and accessibility | PASS (bounded) | Language script tests; browser keyboard language selection and focus, AR dir=rtl,390px mobile sign-in with no horizontal overflow. No exhaustive screen-reader audit or authenticated workbench mobile/browser acceptance claim. |
| Docker configuration | PASS | Actual docker compose --env-file .env.example config --quiet exit 0. Three services, locked loopback ports, named persistence, no UI storage/secret mount, non-root API/UI, locked dependencies and offline model runtime. Synthetic process configuration only. |
| Docker build and smoke | BLOCKED | Actual build exit 1, smoke exit 1: Docker Desktop Linux daemon unavailable. No image build, container health, model volume provisioning or application activation is claimed. |
| Security evaluation | BLOCKED | Actual final make eval-security:273 PASS,0 FAIL/SKIP/XFAIL;15 PASS/1 BLOCKED families; exit2. Global exposure/citation counters remain null, not measured zero. Historical13/3 report archived unchanged; current absence PASS is explicitly owner-authorized, not retroactive relabeling. |
| Full deterministic regression | PASS | exit 0; counts {"PASS": 2749, "FAIL": 0, "SKIP": 0, "XFAIL": 0, "XPASS": 0}; raw summary: `====================== 2749 passed in 717.87s (0:11:57) =======================` |
| Frozen retrieval and broader generation limitations | RETAINED | Prior60×4 retrieval report untouched. No held-out tuning, model prompting or re-evaluation. Broader positive generation, independent runtime eligibility, multilingual semantics/refusal rates and representative end-to-end latency remain incomplete; production eligibility stays default-deny. |
| Overall Phase8/release acceptance | BLOCKED | No closure or release readiness: authenticated browser/deployment acceptance and unavailable API branches remain; setup/run/ingest placeholders, CI/clean-install/delivery artifacts are not completed by this bounded UI task. |

## Actual tests and environment

- Initial targeted run:43 PASS/3 FAIL. The failures read the wrong Streamlit protobuf properties (element.type vs proto.type, escaped protobuf repr vs proto.body). Corrected assertions inspect PASSWORD and exact RTL markup; no security assertion removed.
- Targeted UI/deployment/absence/evaluator regressions:121 PASS,0 FAIL/SKIP/XFAIL,18.57s,exit0 before final display-alias refinement. Final rendering/session subset:19 PASS,0 FAIL/SKIP/XFAIL,9.00s; final security execution includes all final UI tests.
- Final security run:273 PASS,0 FAIL/SKIP/XFAIL;15 PASS/1 BLOCKED families; expected exit2. Before the last display refinement an actual272-check run also stayed BLOCKED; its report is retained separately.
- Full `make test`: exit 0; counts {"PASS": 2749, "FAIL": 0, "SKIP": 0, "XFAIL": 0, "XPASS": 0}; raw summary: `====================== 2749 passed in 717.87s (0:11:57) =======================`.
- `uv lock --check`: exit 0.
- `git diff --check`: exit 0.
- A supplemental whole-file whitespace scan initially flagged existing Markdown hard-break spaces in decisions.md. Original contract bytes were preserved; changed tracked lines are checked by git diff --check, and new untracked text is checked separately. No unrelated reformatting was performed.
- Compose validation exit0; build/smoke exit1 because Docker daemon is unavailable. No daemon was started, firewall protection changed or existing volume replaced.

Streamlit1.67.0, Python3.11.18 and locked dependencies were reused. Fresh external test roots and exact parameters appear in runtime/reports/phase8_*_environment.json; complete logs and raw summaries are retained. No new dependencies. No new test is skipped/xfail to hide missing acceptance. Existing make test may verify frozen integrity under Step154 permission; no records are exposed or used for development.

## Browser observations

Actual local Streamlit health200/ok and browser render after restarting the preview with normal host process permissions. The first restricted-process preview timed out; this environmental attempt is not counted as a successful check. Observed desktop sign-in, offline styling and Arabic390×844 layout: RTL marker/direction, no horizontal overflow, masked token field, visible security text and keyboard controls. Two browser tabs retained independent EN/AR language and empty/filled synthetic credential state; the submitted test input cleared. This is anonymous UI evidence, not authenticated positive-cache/security closure. Preview processes were stopped after verification.

## Supported local workflow and blocked branches

Use existing trusted issuer credentials; this UI does not create JWTs or validate grants locally. Set JWT_SECRET/JWT_ISSUER/JWT_AUDIENCE in trusted API process configuration (never in UI). Start:

```powershell
uv run --locked --no-sync uvicorn askpolicy.api.app:create_app --factory --app-dir src --host 127.0.0.1 --port 8000 --no-access-log
uv run --locked --no-sync streamlit run ui/app.py --server.address=127.0.0.1 --server.port=8501
```

Or, with the Docker daemon available and server configuration supplied, validate `docker compose config --quiet`, build `docker compose build api ui`, then start the three-service deployment with `docker compose up`. Normal down preserves named volumes; never use down -v for ordinary shutdown. No model pull/digest substitution, checkpoint download or runtime publication is performed by this UI task. An unconfigured retrieval runtime returns503; a healthy daemon/available UI does not prove model or retrieval readiness.

Full generated answers/quoted-source exhibit, user-name display and password login cannot be integrated through the existing API. The branch is stopped: it requires a separately approved authenticated response/endpoint contract and associated exact-route/shared-auth test changes; it is not supplied by client-side reconstruction. No proposed path is silently registered. Future source/parent exposure must satisfy full authorization/snapshot rules. Production default-deny remains unchanged.

## Changes and preservation

New UI modules, stylesheet/theme, Dockerfile/minimal build context, deployment wiring and enforcing tests; security evaluator adds current-surface/UI checks and accurate scope. Existing exact gaps07/09 expectations are updated to the owner-approved absence criterion with mandatory-check/failure tests, retaining every prior ACL/hydration selector. No failing security assertion or backend authorization is weakened.

Prior canonical security report: runtime/reports/phase8_prior_security_report.json (byte-identical archive). Current eval/security_report.json is exclusively from actual final execution. Original decisions are recovered by removing just the new Phase8 block and match their baseline SHA-256; Steps150–154 remain unchanged. Retrieval, Step152/153/154 evidence, dependency and lock hashes are preserved. Exact changed paths, hashes and commands are in runtime/reports/phase8_verification.json.

Final Git status:
```text
 M compose.yaml
 M docs/decisions.md
 M docs/threat-model.md
 M eval/security_evaluation.py
 M eval/security_report.json
 M tests/eval/test_security_evaluation.py
?? .dockerignore
?? .streamlit/config.toml
?? Dockerfile
?? docs/phase8-ui-acceptance.md
?? tests/integration/test_compose_contract.py
?? tests/integration/test_ui_api_boundary.py
?? tests/integration/test_ui_cache_isolation.py
?? tests/integration/test_ui_rendering.py
?? tests/security/test_parent_expansion.py
?? ui/__init__.py
?? ui/app.py
?? ui/client.py
?? ui/session.py
?? ui/styles.css
?? ui/views.py
```

Stop for owner review. No automatic Phase8 closure or continuation.


## Phase 8B — authenticated generation response and deployed cache verification

This section supersedes only the corresponding current-status statements above;
the original Phase 8 document and `phase8_verification.json` remain historical
evidence. **Phase 8 closure / portfolio release remains BLOCKED.** Baseline HEAD:
`fcf0a554516cc10f94e6e19ad45fe2316c351c05`. The existing uncommitted Phase 8 work was preserved.

| Requirement | Verdict | Observed evidence / boundary |
|---|---|---|
| Strict authenticated response contract | PASS | 20 schema-first tests passed before endpoint implementation; final schema file has 21 cases. Legacy verification/retrieval shapes and the exact two shared-auth routes remain. Explicit generation mode returns backend-guarded answers/canonical citations or a metadata-free `unavailable` refusal. Display identity is the verified JWT subject, not a new identity database or password-login system. |
| Backend evidence/citation authority | PASS (bounded) | Real JWT, pipeline, eligibility, hydration/citation guard integration tests; metadata comes from the exact selected authorized evidence. The server-only receipt does not expose a global source reader. Expiry is rechecked after blocking work. Normal factory has no configured positive pipeline and refuses before model/publication I/O. |
| Live UI rendering of backend responses | PASS (isolated fixtures) | Actual deployed Streamlit/API response with canonical ID, exact quote, document/section metadata and display alias; HTML-like data remains text. Published evidence and model transport were synthetic stand-ins injected only through a read-only mounted test factory. No production fixture switch or live inference. |
| Authenticated deployed cache/session isolation | PASS (bounded) | Nine genuine browser scenarios: login, role switch, logout, expiry, same-tab cross-user replacement, separate sessions, delayed reply after logout, delayed reply after role switch and invalid-citation refusal. In-flight cases observed disabled submission before transition. All UI/API runtime sources in tested images matched the host byte-for-byte. Recorded observations are integrity evidence, not independent attestation or runtime approval. |
| Source access / runtime parent expansion | PASS (verified absent surface) | Existing method/role-negative API probes and UI HTTP-boundary tests continue enforcing exactly GET /auth/verify and POST /retrieval/search, with no mounts or arbitrary source/expansion input. Returning already-authorized citation quotes does not introduce source-ID lookup or parent expansion. Any future exposure requires the full security contract. |
| Docker API/UI build, health and normal default-deny smoke | PASS | Isolated Compose API/UI subset built and healthy; actual HTTP 401/403/verified-session and safe default-deny responses observed. Test fixture deployment was separate from the normal entrypoint smoke. |
| Complete three-service Docker up | BLOCKED | Actual `up -d --build` could not bind locked port 11434 because an existing host Ollama service owns it. API/UI subset success does not close the full-stack gate. The host service was not stopped; ports/model pins were not changed. Container-to-Ollama routing also needs explicit integration review because the existing client accepts loopback only. |
| Clean shutdown / data preservation | PASS (bounded) | All isolated test containers stopped with `down` without `-v`; cleanup exit 0; all pre-existing named volumes remain. No existing publication root or model checkpoint was mounted writable, rebuilt or activated. This is not a claim of whole-volume byte-hash certification. |
| Security evaluation | PASS (bounded) | Actual `make eval-security`: 327 PASS, 0 FAIL, 0 SKIP, 0 XFAIL; 16 PASS families, exit 0. Family 15 additionally requires recorded authenticated deployed evidence bound to source/image/fixture hashes and successful cleanup. Missing/stale evidence leaves it BLOCKED. Global violation counters remain null, not an inferred measured zero. |
| Full deterministic suite | PASS | Actual `make test`: 2815 PASS, 0 FAIL, 0 SKIP, 0 XFAIL, exit 0. `====================== 2815 passed in 766.54s (0:12:46) =======================` |
| Lock and whitespace checks | PASS | `uv lock --check` exit 0; final `git diff --check` and new-text scan recorded in `phase8b_verification.json`. No dependency/model changes. |
| Broader generation and remaining release gates | BLOCKED / retained | Phase 7 multi-case positive generation, representative multilingual semantic/refusal metrics and full application latency remain incomplete. No new Ollama call, held-out tuning, runtime eligibility activation or publication. Existing setup/ingest/run placeholders, CI/clean-install/delivery obligations are not completed by this task. |

Execution history is retained rather than overwritten: the first full suite had
2814 PASS / 1 FAIL (duplicate mechanical-citation failure measurement caused by
guarding a refusal twice). The existing assertion was unchanged; the receipt now
preserves the first guarded refusal. Its focused regression then passed (169
tests), followed by the full green suite above. Security evaluation initially
stopped at UI import collection (missing repository root in PYTHONPATH, no tests
executed); the corrected explicit root/src/tests path and external disposable
fixture directories are recorded with the successful rerun. Initial browser probes
that did not establish an in-flight request were not counted as stale-response
acceptance. No test or security assertion was removed to obtain a pass.

The first full Docker attempt and subsequent isolated attempts, logs, command
arguments, source hashes, browser checks and cleanup are retained under
`runtime/reports/phase8b_*`. The previous 273-check security report is preserved
byte-for-byte as `phase8b_prior_security_report.json`; current
`eval/security_report.json` is exclusively from actual execution. Existing frozen
retrieval report, lockfile, dependencies, Phase 8 report and pre-8B decisions
(including Steps 150–154) retain their recorded hashes.

No automatic Phase 8 closure, commit, push or continuation. Owner review must
resolve the port/service integration and remaining operational/release gates;
production eligibility remains default-deny.


## Phase 8C — three-service verification; closure recommendation BLOCKED

This is factual verification under the owner's Phase 8C instruction, not owner
closure approval or an acceptance-threshold change. All original Phase 8/8B
findings above and their JSON records remain historical evidence. HEAD remains
`fcf0a554516cc10f94e6e19ad45fe2316c351c05`; the prior uncommitted implementation was preserved.

| Requirement | Verdict | Actual evidence / limitation |
|---|---|---|
| Locked ports / JWT interpolation | PASS | Ports 8000/8501/11434 were available by actual bind before startup. Strong ephemeral non-production JWT settings were supplied only through the subprocess environment throughout config/up/checks/down, then cleared. No values printed or saved. |
| Full Compose build/start/health | PASS | Actual full `docker compose ... up -d --build`, exit 0. API, UI and Ollama all running/healthy, including their health checks. Isolated project `askpolicy-phase8c-3b471d97f9`; no changes to production Compose/source/configuration. |
| Endpoint and internal connectivity | PASS (network/daemon) | API missing-auth 401, UI health 200, and API-container GET to `http://ollama:11434/api/version` and `/api/tags` returned 200. Ollama reports version 0.40.21. This is not a live inference or production-client integration claim. |
| Approved model availability / digest | BLOCKED | Isolated Ollama model count is 0; `ollama show qwen3:4b-instruct` exit 1, model not found. Expected digest remains `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`; installed digest is unavailable, not a verified match. No automatic pull/copy/replacement/substitution. |
| Authenticated deployed API / default-deny | PASS (bounded) | Real signed synthetic subjects A/B, employee/HR switches, ungranted role 403, missing/expired JWT 401, and three controlled-generation refusals passed. Responses had no answer/citations/publication metadata and carried no-store. Normal production factory; no positive fixture or model call. |
| Fresh deployed UI authenticated smoke | BLOCKED | Actual sign-in screen was reachable. Copy-button/native-paste credential handoff had no virtual clipboard data. A clipboard-read attempt was rejected by automatic approval review and not bypassed. No authenticated Phase 8C browser pass is claimed. |
| Existing authenticated cache/session evidence | PASS (historical bounded evidence reused) | All runtime/test sources are unchanged from Phase 8B; its nine source-bound deployed browser scenarios remain historical evidence, not a new run. No need to repeat all nine to establish daemon connectivity, but they do not erase the fresh sign-in limitation. |
| Clean shutdown / preservation | PASS (bounded) | Both isolated attempts ended with down exit 0, no -v, no remaining own containers, pre-existing named volumes preserved. JWT values cleared after teardown; no unrelated service interrupted. No existing publication/model root mounted, rebuilt, copied or activated. Historical runtime/source files checked by SHA-256; this is not a whole-Docker-volume content certification. |
| Security evaluation | PASS (documented scope) | Actual `make eval-security`: 327 PASS, 0 FAIL, 0 SKIP, 0 XFAIL; 16 PASS / 0 FAIL / 0 BLOCKED families; exit 0. It reuses Phase 8B's recorded deployed browser checks alongside executed deterministic guards; not new live-model evaluation. Global violation counters remain null, not an inferred measured zero. |
| Full-suite evidence | PASS (reused, not rerun) | Phase 8B actual 2815 PASS / 0 FAIL / 0 SKIP / 0 XFAIL, exit 0. Source/test behavior and dependency/configuration files did not change; this task adds factual records and a disposable verification harness only. |
| Lock / whitespace | PASS | `uv lock --check` exit 0. Final `git diff --check` and UTF-8/added-text checks recorded in phase8c_verification.json. |
| Phase 8 technical/security closure | BLOCKED | Approved container model is absent and fresh authenticated browser smoke is incomplete. No fabricated owner closure. Broader multi-case positive generation/semantic/latency evaluation and other documented delivery/release obligations remain limitations. No production eligibility or portfolio-release readiness claimed. |

The first actual three-service run also reached healthy state, but the disposable
harness treated HTTP header names as case-sensitive. It stopped and safely tore
down. The corrected case-insensitive check then observed `cache-control: no-store`
and all API checks passed; no product code or assertions were weakened. The first
attempt is preserved under runtime/reports/phase8c_attempt1.

The Ollama named volume is separate from native Windows storage. The preserved
volume `askpolicy-phase8c-3b471d97f9_ollama_models` is empty of installed model entries.
Next owner authorization must identify a safe provisioning operation for the
exact approved model/digest (and the intended isolated volume); no existing
approval authorizes copying or pulling it here. A fresh UI check also needs a
working paste-only/manual synthetic-credential handoff. No JWT should be exposed
in chat or reports. Internal HTTP connectivity does not silently amend the
existing generation client's loopback-only service restriction.

Exact commands, health/model/API evidence, preservation hashes and limits are in
`runtime/reports/phase8c_verification.json`; current security output is real
execution, with the preceding report preserved byte-for-byte in
`runtime/reports/phase8c_prior_security_report.json`. No inference, new publication,
held-out tuning, production approval activation, feature change, commit or push.
Stop for owner review; no automatic Phase 8 closure or continuation.


## Phase 8D — exact-pin provisioning and full-stack smoke

**PASS_RECOMMENDATION_PENDING_OWNER_CLOSURE. Final owner closure acceptance remains pending.**
Historical Phase 8/8B/8C sections and records are preserved, including their actual
blockers/failures. Baseline HEAD: `fcf0a554516cc10f94e6e19ad45fe2316c351c05`. This task changes no production
source, dependencies, tests or runtime behavior.

| Gate | Verdict | Actual evidence and boundary |
|---|---|---|
| Full Docker lifecycle | PASS | Locked ports available before startup; full api/ui/ollama up -d --build and healthy. Strong ephemeral JWT process settings retained through config/up/checks/down; values never logged or written. |
| Approved model provisioning | PASS | Pull exit 0; installed digest `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`; independent manifest check PASS. Only qwen3:4b-instruct, no substitution. Preserved named volume askpolicy-phase8c-3b471d97f9_ollama_models. |
| Internal connectivity / zero inference | PASS | API-container metadata HTTP access to Ollama; no loaded models afterward; no chat/generate endpoint in collected daemon logs. Actual harness invokes no generation endpoint; positive fixtures mock model transport. This is not live inference readiness or client-routing certification. |
| Normal factory auth / default-deny | PASS | Real signed identities/roles, 401 missing/expired JWT, 403 ungranted role; controlled refusals omit answer/citations/source metadata. Normal production configuration contains no approval or fixture switch. |
| Fresh authenticated UI/API smoke | PASS | Real deployed browser checks in phase8d_browser_checks.json. Synthetic tokens minted in isolated test server memory and assigned to the actual login widget; normal UI and real backend authentication continue unchanged. No OS/browser clipboard, token readout or saved credentials. |
| Isolated deterministic positive rendering | PASS | Phase 8B read-only mounted test API factory; real JWT/pipeline/guard/DTO, controlled publication/hydration/model stand-ins only. Canonical citations, exact synthetic quotations and display aliases checked. No production eligibility approval or actual policy answer claim. |
| Source/image integrity | PASS | Product runtime source files byte-match the host; isolated test wrapper/factory hashes recorded separately. No test wrapper/factory is included in the production build context. |
| Security evaluation | PASS | 327 PASS / 0 FAIL / 0 SKIP / 0 XFAIL, 16/16 passing families, exit 0. Existing recorded Phase 8B browser evidence is distinguished from fresh Phase 8D smoke; violation counters are not fabricated global zeros. |
| Full suite | PASS (reused) | Actual Phase 8B 2815 PASS, 0 FAIL/SKIP/XFAIL, exit 0. Not rerun because production/runtime sources, tests, dependencies and enforced contracts remain unchanged; factual documentation and disposable harnesses only. |
| Teardown / preservation | PASS | down exit 0, no -v, existing volumes preserved, no own containers left. New model retained. JWT settings cleared only after teardown. Historical reports, published snapshots and source files remain unchanged except the explicitly reported factual records and new actual security report. |
| Lock / whitespace | PASS | uv lock --check exit 0; final git diff --check outcome in phase8d_verification.json. |

The temporary UI harness receives only the synthetic issuer key in the isolated
test configuration, not the normal UI deployment. It adds no production login,
permission, model-selection or fixture bypass. The normal UI still calls only
FastAPI; displayed identity/authorization/evidence comes from the backend. Earlier
Phase 8B cache/stale-request checks remain historical bounded evidence for the
unchanged product; Phase 8D does not claim to repeat every scenario or infer live
semantic support from fixture rendering.

Broader frozen multi-case positive generation, multilingual semantic/refusal and
representative end-to-end latency remain incomplete. Source-ID access and runtime
parent expansion remain absent, subject to the existing future-exposure contract.
No full evaluation completion, production eligibility or portfolio-release
readiness is claimed; other documented delivery obligations remain. The owner's
Step 154 conditional acceptance is neither expanded nor rewritten. Final owner
review is required. No commit, push, live inference, held-out access or automatic
phase closure occurred.

Initial disposable-harness probes are retained honestly: the first extra raw
wrapper-manifest hash assertion did not match the original model pin, so the
embedded original manifest/config/layer chain was inspected and independently
verified before acceptance. An initial browser probe expected a transient error
to persist; repeated in-memory issuer loads after form clearing also did not
populate the field. Those probes were not counted. Final positive and expired
cases used fresh sessions with masked-field population checks; no project test
or assertion was removed or weakened. Full details are in the browser and
manifest diagnostic artifacts. After-down model persistence is independently
recorded in phase8d_volume_persistence.json.
