# AskPolicy architecture

This describes the implemented prototype, not production certification. The
locked choices and eight phases remain in [decisions](decisions.md). Phase 7 is
conditionally accepted; Phase 8/final owner acceptance remains pending.

## Components and trust boundaries

```mermaid
flowchart LR
    MD[Canonical synthetic Markdown] --> Manifest[Manifest and source validation]
    Manifest --> DB[SQLite draft and deterministic snapshot]
    DB --> Index[Role-scoped BM25S and normalized FAISS]
    Index --> Pub[Verified atomic publication]
    UI[Streamlit] -->|HTTP JWT plus active role| API[FastAPI shared auth dependency]
    API --> Pub
    Pub --> RRF[Hybrid RRF and verified hydration]
    RRF --> Budget[Whole ranked prefix within budget]
    Budget --> Eligibility[Trusted server eligibility]
    Eligibility --> Ollama[Exact approved local model]
    Ollama --> Guard[Pydantic and citation guard]
    Guard --> API
```

| Location | Responsibility |
|---|---|
| `src/askpolicy/api` | Exactly GET `/auth/verify`, POST `/retrieval/search`; strict request/response shapes, shared JWT dependency and metadata-safe projection |
| `auth` | Verify signature, issuer/audience/expiry, grants and one active read role; no LLM or UI permission decisions |
| `ingestion` | Markdown metadata/structure/offsets, canonical manifest validation, SQLite draft import |
| `storage` | Snapshot identities, SQLite source of truth, verified index persistence and atomic release publication |
| `retrieval` | Role-scoped BM25S/E5-FAISS, deterministic RRF, optional offline Cross-Encoder and authorized hydration |
| `generation` | Pinned Ollama client, bounded prompts, default-deny source-reviewed eligibility and model-local reference mapping |
| `security` | Default-deny ACL, exact supplied-evidence citations and all-or-nothing controlled refusals |
| `observability` | Bounded metadata/timings; no credentials, complete prompts or sensitive answers |
| `ui` | Presentation over FastAPI HTTP only; text rendering and per-session state/epoch invalidation |
| `scripts/operations.py` | Explicit operator bootstrap, new-output ingestion, Compose startup and isolated test-demo lifecycle; no import-time I/O |
| `tests/demo` | Explicit synthetic API/UI entrypoints; not copied into production images or selected by normal configuration |

## Canonical source, snapshot and release

The 26 Markdown policies (20 active, six superseded) and `data/corpus_manifest.yaml`
are canonical. `ingest_manifest_to_draft()` validates inventory, 14 metadata keys,
source hashes and version links before importing into an empty SQLite draft.
Chunk records retain original text/offsets, section hierarchy, IDs and ACLs.

Snapshot identity is deterministic canonical content/configuration, not a wall
clock, temporary path or release activation. A publication separately binds its
validity date, source manifest, embedding configuration, SQLite and eight
role-scoped lexical/dense artifacts. `publish_snapshot()` stages, verifies and
finalizes before atomically replacing that publication root's active pointer.
Previous finalized releases remain intact on failure. Readers pin a release and
reject hash, role, chunk, embedding revision or SQLite/index disagreement.

Only approved, effective, unexpired, non-superseded policies are searchable on
the server's UTC validity date. A time transition requires valid republication
or refusal; historical artifact presence does not prove current activation.
Historical as-of search remains out of scope.

The operator `make ingest` wrapper deliberately requires a **new absolute**
`ASKPOLICY_INGEST_ROOT`; it never replaces an existing publication or application
configuration. It uses the existing ingestion/E5/publication APIs and writes
`corpus.sqlite3` and `publication/` beneath that destination. Checksum-verified
local E5 files are required; no model download is performed. Explicit operator
execution includes E5 passage inference; Closeout B verifies the wrapper with
mocks and temporary synthetic stores rather than running production ingestion.

## Request, authority and display

1. FastAPI's single verifier/dependency validates JWT and selected role. Read
   roles are employee/hr/finance/it_security. `ingestion_admin` grants no reading.
2. Legacy retrieval searches only the active authorized role index. BM25/dense
   budgets are 30 each, RRF constant 60/top 20; production CE stays disabled.
3. Hydration rechecks immutable publication, original SQLite text and ACLs.
   No global lookup fallback, source-ID endpoint or runtime parent expansion.
4. Generation takes the longest complete contiguous prefix of ranks 1–5 that
   fits the existing conservative 4,096 bound and unchanged reserves. It never
   skips, truncates, reorders or fetches replacement evidence.
5. A trusted server assessor must establish exact question/language/role,
   independently reviewed complete source inventory, provisions, conflict
   clearance, ordered selected evidence and publication/date bindings.
   The default configuration contains **zero approvals**; scores, labels,
   arbitrary reference strings and the model grant no authority.
6. Only eligible requests may call the approved local model. E1…En are internal
   exact references to the supplied ordered subset, mapped back to canonical
   child IDs before the existing citation guard. All citations and JSON must
   validate; any material failure discards the entire answer.
7. The API's server-only generation receipt projects document/section metadata
   from that same validated subset. Refusal is non-disclosing (`unavailable`,
   null answer/release/snapshot, empty citations). JWT is rechecked after blocking
   work. UI gets signed subject identity, never invented profile metadata.

Exact quotation matching is mechanical, not proof of semantic entailment. The
Step 152 output has separate owner semantic acceptance in Step 154; this does
not establish broader model correctness or renew the spent single-call authority.

## Deployment and recovery

Docker Compose has API 8000, UI 8501 and Ollama 11434, loopback host bindings, one API
replica and named DB/index/model persistence. Normal UI has no storage mounts or
signing secret. `make run` validates configuration, waits for the three services
and checks model readiness without provision/inference. Keep required JWT values
in the caller's environment through ordinary `docker compose down`; never use -v.
Setup uses locked uv/Python 3.11, copies `.env` exclusively when absent, validates
Compose and checks the loopback daemon. It pulls only a missing approved model;
an installed mismatch fails without replacement. This task did not perform a pull.

The existing Ollama client is loopback-only; API-container-to-Ollama network
metadata connectivity has been measured separately from live generation routing.
No new network allowance or production positive pipeline is activated here.
Default-deny deployment is not a complete operational positive RAG service.

On failed startup, retain configuration for diagnosis and stop only the intended
Compose project; do not delete volumes. On failed ingestion, inspect the retained
new isolated output; the previous application publication was never touched.
Do not remove a writer lock until independently confirming its writer stopped.
Existing snapshot/publication tests cover rollback and pinned reader behavior;
do not edit pointers or index files manually to bypass validation.

See [demo/operations instructions](reproducible-demo.md),
[threat model](threat-model.md), [methodology](evaluation-methodology.md) and
[measured results](evaluation-report.md). CI, tests, demonstrations and semantic
review have distinct evidence scopes; none alone certifies release readiness.
