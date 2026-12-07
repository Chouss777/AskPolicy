# Evaluation methodology and evidence boundaries

Full scope remains 80 query-role executions: 20 development and 60 frozen held-out;
48 answerable, 16 unanswerable, 16 role-sensitive executions/eight pairs. No fallback
is activated. Gold annotations and related question-role families stay in one
split. Do not derive runtime eligibility from annotation approval or tune against
held-out results. Closeout B uses only the authorized development inventory and
existing aggregate report evidence; it does not open frozen cases for development.

## Retrieval

The existing frozen run evaluates all 60 cases across BM25S, E5/FAISS, Hybrid RRF
and Hybrid+Cross-Encoder on the same corpus snapshot, role grants, labels,
configurations and model revisions. Recall@5, MRR@10 and graded nDCG@10 are macro
means over positive-gold cases; no-positive cases are explicitly excluded from
quality means, not silently counted as successful retrieval. Report returned and
unauthorized hit/query counts and FR/EN/AR breakdowns. Normalized IndexFlatIP
scores are cosine similarity, not distances or calibrated confidence.

`make eval-retrieval` is a separately authorized frozen evaluation operation, not
a demo or development tuning command. It requires pinned local E5/CE, a verified
publication valid on the actual UTC date and the configured release identity.
Record source/dataset/configuration hashes, exact model revisions, hardware,
versions, date and stage timings. Retain negative findings; do not reselect the
v1 configuration from frozen results. Hybrid remains selected and production CE
disabled under the owner development-set decision.

## Generation, citations and refusal

Mechanical acceptance requires strict JSON plus every citation's membership in
the exact authorized supplied subset, correct role/release/snapshot and an exact
original substring. A single invalid citation produces controlled refusal with
no partial answer. E aliases are display/internal references only; canonical IDs
remain the external identity.

Semantic support requires independent human review: every required fact and
substantive claim, citation-to-claim alignment, unsupported claims, conditional
obligations, correct language/completeness and answer/refusal decision. Record
PASS/FAIL/UNCERTAIN with justification; missing review is PENDING, never PASS.
Do not use the generating model as its own judge. Exact quotes do not prove truth.

Distinguish an operational failure, missing eligibility approval and a genuine
evidence-insufficiency refusal. A default-deny request that never reaches Ollama
does not measure model refusal accuracy. No user/model claim, retrieval score or
gold label may establish source completeness, conflict clearance or permission.
Only explicit existing supersession establishes policy precedence.

The frozen generation framework exists, but `_production_assessor()` remains
unconfigured and its real report is absent. Do not run `make eval-generation`
until independently approved runtime coverage/integration and execution authority
are verified. A small development pilot cannot satisfy the full frozen gate.
Step 154 conditionally accepts Phase 7 with these limitations; it does not erase
the original release criteria or approve new inference.

## Security and CI

`make eval-security` retains its original exact runner command and failure status.
It executes 16 scenario families plus supplemental hygiene/guard checks; missing,
skipped, xfailed or failed mandatory coverage cannot pass. Violation counters
without instrumentation remain null; successful assertions are bounded evidence,
not a measured universal zero or live-model attack certification.

The implemented UI has actual historical authenticated browser checks. For clean
CI, `scripts/operations.py security-evidence` can restore the genuine source-bound
Phase 8B observations from `docs/evidence/phase8b` without replacing existing
records. The deployment projection omits unrelated private host inventory and
records its source artifact hash. Current product-source/fixture hashes must
match; changed UI/backend requires a new real browser review, not hash editing to
obtain PASS. These records are evaluation provenance, never runtime authority.
CI then runs the **same `make eval-security` command verified locally**. It does
not claim a new hosted browser run. Hosted execution remains NOT RUN until an
actual GitHub run is observed; syntax/local tests cannot manufacture that result.

Deterministic `make test` includes the unchanged frozen integrity/split contracts
under Step 154's existing permission. No cases are exposed for model development,
passed to inference, relabeled or tuned. CI checks lock/frozen-input mutation,
uses no production credentials and keeps model-loading APIs offline. Python
package installation is separate from model-weight provisioning.

## Latency, provenance and approval readiness

Report cold/load versus warm timings and wall/stage measurements separately;
stage percentiles do not add to an end-to-end percentile. Offline retrieval,
Ollama API duration, pipeline wall and deployed application latency are different
quantities. One pilot does not establish p50/p95 or multilingual reliability.

Candidate 011 has one historical owner-accepted EN output and a spent call
authorization. There are zero active positive approvals and no currently
executable multi-case inference batch. A future owner packet must bind exact
questions/roles/languages, complete reviewed source inventories/hashes, required
provisions and every selected passage, conflict clearance, publication/release/
snapshot/manifests/actual UTC day, pins and maximum call count. Renew only through
a genuine owner decision; no fabricated signatures or automatic date renewal.
Readiness and a proposed runtime estimate do not authorize execution.

See [results and limitations](evaluation-report.md) and the current Closeout B
owner packet in `runtime/reports/phase8_closeout_b_approval_packet.json`.
