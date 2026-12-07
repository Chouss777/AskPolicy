# AskPolicy measured results and remaining acceptance gates

This report consolidates existing evidence; it does not claim a new benchmark or
full evaluation completion. The fixed v1 configuration is Hybrid RRF with
production Cross-Encoder disabled. Exactly eight phases remain. Phase 7 has the
limited Step 154 owner conditional acceptance; formal Phase 8/final project and
portfolio-release approval are pending.

## Historical frozen retrieval

Canonical evidence: `eval/report.json`, real CPU float32 run on a publication
valid **2026-12-03**, 60 executions ×4 modes, same deterministic snapshot
`ddd98004d41bc5fcd9021078c036e3b07cbe94066f528a9bbbc44eef45453794`.
Quality means cover 42 positive-gold cases; 18 no-positive cases are excluded.

| Mode | Recall@5 | MRR@10 | nDCG@10 | offline p50 s | offline p95 s |
|---|---:|---:|---:|---:|---:|
| BM25S | 0.412698 | 0.891534 | 0.509637 | 0.003377 | 0.003964 |
| E5/FAISS | 0.525794 | 0.877778 | 0.600581 | 0.022811 | 0.027381 |
| Hybrid RRF | 0.434524 | 0.890873 | 0.513290 | 0.048859 | 0.066809 |
| Hybrid + CE | 0.646825 | 0.976190 | 0.716650 | 0.494973 | 0.604935 |

Each mode recorded zero unauthorized returned hits in that run. These are
historical retrieval results, not current publication availability or generation
quality. No architecture/configuration is selected from them. Hardware recorded:
Windows AMD64, Intel Family 6 Model 186, 16 logical CPUs, four Torch threads,
Python 3.11.18, torch 2.15.0+cpu, transformers 5.23.0. Per-language/provenance fields
remain in the existing report; no held-out case questions/labels are reproduced.

## Generation evidence and error analysis

Step 150's supported-looking output mistyped an authorized child ID. The existing
guard correctly refused. Step 151 introduced exact model-local E references with
one-to-one canonical mapping, without fuzzy repair or weakened quote checks.

Step 152 then made exactly one separately authorized EN/it_security Candidate 011
call on 2026-12-06. E1/E2 mapped to the supplied Incident§4 canonical children and
exact quotations. It returned valid structured output without truncation:
233/512 tokens, completion reason stop. Pipeline wall **64.72s**; Ollama total
**61.96s**, load 9.82s, prompt evaluation 12.27s, output evaluation 39.78s. These are
n=1 local measurements, not API/RAG p50/p95. The four-passage conservative budget
was 3,826/4,096, including unchanged reserves.

Step 154 formally accepted that output's semantics: Incident§4 support, conditional
Data Handling external-transfer obligation, and Remote Work excluded as authority.
The original pilot's PENDING fields remain historical. The single-call permission
is spent and no general production approval was installed.

**Broader generation, independent FR/EN/AR semantic citation support, real-model
refusal accuracy and representative end-to-end latency remain BLOCKED/INCOMPLETE.**
The frozen generation framework/tests are not evidence of a completed real run;
`eval/generation_report.json` has not been generated from an approved execution.
Zero default approvals are an intentional safety boundary, not a quality score.

## Security, UI and deployment evidence

Phase 8B executed 2,815 deterministic tests with zero FAIL/SKIP/XFAIL and 327 security
checks/16 passing families within scope. Its nine authenticated deployed browser
checks cover role/user/session transitions, logout, expiry, stale in-flight
responses and invalid-citation refusal. Phase 8D added a distinct nine-case fresh
full-stack smoke with ephemeral in-memory credentials and isolated synthetic
positive transport; no live model inference. All three containers were healthy.

The approved qwen3:4b-instruct digest
`0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`
matched metadata and the embedded immutable manifest. Configuration and all five
referenced artifacts were independently verified; after-down hashes matched in
the preserved Docker named volume. No normal eligibility was activated.

Direct arbitrary source access and runtime parent expansion remain absent and
tested as absent under Step 154's explicit alternative. Future exposure must meet
full security contracts. Security counters without instrumentation remain null;
do not infer a global zero from component/mock checks. Mechanical citation
acceptance and independent semantic support remain separate.

Historical evidence: `runtime/reports/phase8b_verification.json`,
`phase8c_verification.json`, `phase8d_verification.json`, Step 152/154 artifacts and
`docs/phase8-ui-acceptance.md`. Closeout B's new command outcomes are recorded in
`runtime/reports/phase8_closeout_b.json`; this narrative does not predeclare their
counts, an actual hosted CI pass, new inference or a recorded video.

## Delivery and remaining work

Closeout B adds tested operator Make targets, a pinned deterministic CI workflow,
portable test-only demo entrypoints and architecture/methodology/demo material.
Setup provisions only an absent exact approved model when explicitly invoked;
Closeout B itself uses mocked provisioning and no model download. Ingestion
requires a new destination and reuses existing atomic publication machinery;
no production ingestion/publication was executed just to test it.

Real clean-machine bootstrap/publication/deployment of a positive RAG service is
not inferred from mocked operational checks. Production default-deny and the
existing loopback-only model client remain; no container model-routing allowance
or independent positive-eligibility coverage is silently introduced.

The actual hosted GitHub Actions result and three-minute video remain undelivered
until observed/reviewed. [Storyboard](demo-storyboard.md) is preparation only.
The complete updated 30-row acceptance matrix and owner approval-readiness packet
are in the Closeout B reports. No original release criterion, frozen label or
acceptance threshold is changed. A new bounded development observation cannot
replace the remaining full frozen-generation release gate.
