# Phase 6 closeout — Generation

## Disposition and authority

Phase 6 component acceptance is complete under the existing contractual exit criteria. This Step 129 closure record is submitted for owner review; it does not establish operational or production readiness or authorize implementation of another task.

Verified baseline: `main` at `cd9f1d1741e3e4a2a66fd35124aeba17b9e6b0d8`, matching both `origin/main` and the remote `refs/heads/main`. The working tree and staging area were clean before this document was created. That commit contains both Step 128 security test files, so their commit and push prerequisite is satisfied.

Authority: [AGENTS.md](../AGENTS.md) §§10, 11, 16 and 18; [decisions.md](decisions.md) §§8, 11, 15, 17, 20 and 23; [completion checklist](codex-checklist.md). The exact Phase 6 criterion in decisions.md §15 is:

> **Phase 6 — Generation:** Ollama, Pydantic output, citations, refusal. Exit: valid citations pass, invalid citations refuse, structure and ACL tests pass.

The table below maps component acceptance to implementation and enforcing tests. Positive composition tests use synthetic evidence, controlled eligibility and mocked local HTTP. They demonstrate the mechanical answer path, not a production eligibility determination or a live grounded-answer benchmark.

## Acceptance evidence

| Requirement | Implemented boundary | Enforcing tests |
|---|---|---|
| Ollama integration | [Local client](../src/askpolicy/generation/ollama_client.py) bounds requests/responses, uses the structured schema, verifies readiness and the approved full digest, and has no cloud fallback. [Trusted approval](../src/askpolicy/generation/approved_model.py) binds the Step 125 decision. | [Client tests](../tests/unit/test_ollama_client.py), [readiness tests](../tests/integration/test_ollama_readiness.py), [approval tests](../tests/unit/test_model_approval.py). |
| Pydantic structure | [Schemas](../src/askpolicy/generation/schemas.py) forbid extra fields and coercion, require answer/citation fields, preserve quotation text, and enforce answer/refusal invariants. | [Schema tests](../tests/unit/test_generation_schema.py), including multilingual text, malformed nested objects and serialization. |
| Valid citations pass | [Citation validator](../src/askpolicy/security/citation_validator.py) checks membership in the exact supplied authorized subset, unique evidence identities, role/release/snapshot bindings and exact quotation substrings. | [Citation tests](../tests/unit/test_citation_validator.py); [fail-closed tests](../tests/integration/test_fail_closed.py), including `test_fully_valid_answer_and_citations_are_preserved`. |
| Invalid citations refuse | [Refusal guard](../src/askpolicy/security/refusal.py) rejects the complete response on any material validation failure; no unvalidated partial answer is returned. | [Fail-closed tests](../tests/integration/test_fail_closed.py), [pipeline tests](../tests/integration/test_generation_pipeline.py), [indistinguishability tests](../tests/security/test_refusal_indistinguishability.py). |
| Controlled refusals | Missing eligibility, unavailable/unauthorized evidence, unresolved conflicts, invalid output and transport failures remain closed. External refusals do not disclose restricted identities. | [Pipeline tests](../tests/integration/test_generation_pipeline.py), including `test_missing_eligibility_provider_fails_closed_without_search_or_inference`; [indistinguishability tests](../tests/security/test_refusal_indistinguishability.py). |
| RBAC and integrity | [Pipeline](../src/askpolicy/generation/pipeline.py) requires verified context, authorized Hybrid retrieval, verified hydration and pinned release/snapshot identities, and rechecks evidence after generation. Existing authentication failures propagate. | [Authentication tests](../tests/security/test_auth.py), [default-deny tests](../tests/security/test_default_deny.py), [Hybrid isolation tests](../tests/security/test_hybrid_role_scoping.py), [hydration tests](../tests/security/test_published_evidence_hydration.py), [pipeline tests](../tests/integration/test_generation_pipeline.py). |
| Untrusted input and logging | Question/evidence content cannot confer server authority; no prompt, credential, passage or answer logging is permitted. | [Prompt-injection tests](../tests/security/test_prompt_injection.py): six FR/EN/AR executions exercise preserved authority, fresh-request isolation and non-overridable server denial. [Logging tests](../tests/security/test_logging_hygiene.py): five success/failure executions check synthetic canaries, log records, stdout and stderr. |

The approved generator remains `qwen3:4b-instruct`, SHA-256 `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`. Hybrid RRF remains selected; production Cross-Encoder remains disabled. This record changes no stack, model, architecture, ranking, ACL, prompt, schema or evaluation label.

## Actual execution evidence and provenance

These are prior executed results, not tests rerun by the documentation-only Step 129 task:

| Execution | PASS | FAIL | SKIP | XFAIL | Exit | Observed summary |
|---|---:|---:|---:|---:|---:|---|
| Step 128: `uv run --locked --no-sync python -B -m pytest tests/security/test_prompt_injection.py tests/security/test_logging_hygiene.py -v --tb=long` | 11 | 0 | 0 | 0 | 0 | `11 passed in 2.71s` |
| Step 128: `make test` | 2220 | 0 | 0 | 0 | 0 | `2220 passed in 347.02s (0:05:47)` |
| Earlier Step 127D-R: `make test` | 2209 | 0 | 0 | 0 | 0 | `2209 passed in 344.24s (0:05:44)` |

The latest 2,220-test result is the Step 128 execution report accepted as the task baseline; it is not a checked-in benchmark or a fresh Step 129 execution. The committed Step 128 diff adds exactly the two security test files (126 lines); no production changes are included. Earlier recovery evidence is retained locally in `C:/Users/MSI/AppData/Local/Temp/askpolicy-step127dr-7mg3bic2/recovery-results.json` and `make-test.log`; those temporary files are not portable repository dependencies. The earlier full-suite log SHA-256 is `6ef77beb17104c3f206cd6db868dcc457fd140e4ef4672ee0fa46c801466ab6c`.

The earlier passing suite included 108 schema, 117 citation, 75 fail-closed, 42 refusal-indistinguishability, 103 client, 35 readiness, 35 approval and 97 pipeline cases. These are overlapping-suite component counts, not additional runs to add to the totals. Deterministic tests establish bounded behavior; they are not independent semantic certification or measured live-model injection resistance.

## Outstanding limitations — not waived by closure

- **Production eligibility is missing.** The pipeline accepts an assessor interface but supplies no production assessor. With no assessor it refuses before retrieval/inference. Synthetic positive tests do not certify evidence sufficiency, completeness, policy precedence or conflict resolution.
- **No validated live positive end-to-end RAG path is established.** Client integration and mocked positive composition do not establish actual policy answer quality, semantic support, deployed routing or live latency. Exact quotations alone do not prove entailment.
- **Travel review remains pending.** Owner coverage/conflict attestation and trusted snapshot binding are unresolved. The emergency-lodging interpretation remains unspecified and excluded; the approved non-emergency 850 MAD fact does not resolve it.
- **Actual pilot retrieval has coverage and budget blockers.** Step 127E reported one required chunk at Hybrid rank 9, outside the first five. Actual selected passages calculated to 4,967/4,096, an overflow of 871. The three-chunk feasibility fixture calculates to 4,068/4,096 with 28 headroom; it is neither actual first-five coverage nor a completeness attestation. No selection or ranking change is approved here.
- **Publication is isolated and date-bound.** Step 127D's root `runtime/step127d-2026-11-30` contains release `0469b83c6b2df017e5a5356fa03c6663a22394ac2e0b25ab6a79320edf73e271`, snapshot `ddd98004d41bc5fcd9021078c036e3b07cbe94066f528a9bbbc44eef45453794`, verified for November 30, 2026. It remains unactivated; artifact integrity does not prove active application configuration. No validity on another UTC date is claimed, and this task does not reload or activate it.

These gaps block operational claims and must be resolved wherever required for meaningful positive end-to-end evaluation or release. The exact Phase 6 component exit does not separately require a Travel-specific assessor, evidence-selector redesign, Travel attestation, active current-date publication or live positive inference. This distinction preserves the criteria; it does not relax fail-closed behavior or waive later acceptance gates.

## Phase 7 and release obligations preserved

The eight-phase order remains unchanged. Phase 6 closure does not complete Phase 7, authorize another atomic task, or claim portfolio release readiness.

- Full scope remains 80 query-role executions: 20 development and 60 frozen held-out; 48 answerable, 16 unanswerable and 16 role-sensitive executions (eight pairs). No fallback or label change is activated.
- All 60 held-out cases must complete four-way retrieval evaluation: BM25S, E5/FAISS, Hybrid RRF and Hybrid + Cross-Encoder, under identical snapshot, labels, roles and query conditions. Successful `make eval-retrieval`, implemented/passing `tests/eval/test_ablation.py` and generated `eval/report.json` remain mandatory and are not reported complete here.
- End-to-end generation, semantic citation support, refusal accuracy, FR/EN/AR breakdowns, error analysis, hardware-specific p50/p95 and per-stage latency, exact model/data/configuration provenance and reproducibility remain mandatory. `make eval-generation`, `make eval-security` and `tests/eval/test_e2e.py` are not reported passed by this closeout.
- The full 12–16 adversarial scenario families, zero unauthorized evidence/citation violations, zero mechanically invalid displayed citations, and normally passing mandatory security tests remain required. No release-critical skip or XFAIL is permitted. Step 128's deterministic tests do not replace the full adversarial evaluation.
- All decisions.md §23 release gates, frozen-set discipline, human semantic review, and Phase 8 delivery obligations remain intact. No held-out data was accessed for this record.

## Closeout scope

Only this Markdown document is added. No implementation, tests, contracts, dependencies, corpus, evaluation data or runtime artifacts are changed. Documentation verification checks UTF-8/whitespace, repository links and Git scope; the full suite and model inference are not rerun for this documentation-only task. Final command outcomes are reported with the Step 129 review submission.
