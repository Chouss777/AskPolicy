# AskPolicy

Secure multilingual policy QA for **Atlas Services**, a fictional Moroccan company
with 200 employees. All policies, identities and examples are synthetic.

**Status:** Phase 7 has owner-approved conditional acceptance. Phase 8D supports a
bounded technical/security PASS recommendation; formal Phase 8 and final project
acceptance remain pending. Production eligibility is **default-deny**. A healthy
deployment is not permission to generate answers.

The project has exactly eight contractual phases. This documentation is part of
Phase 8 delivery. [AGENTS.md](AGENTS.md), [decisions](docs/decisions.md) and the
[completion checklist](docs/codex-checklist.md) govern changes and acceptance.

## Architecture and security

```mermaid
flowchart LR
    Sources[Canonical Markdown and manifest] --> Ingest[Validation and chunking]
    Ingest --> SQLite[Validated SQLite snapshot]
    SQLite --> Indexes[Role-scoped BM25S and FAISS indexes]
    Indexes --> Release[Verified atomic publication]
    UI[Streamlit presentation] -->|HTTP with JWT and active role| API[FastAPI]
    API --> Auth[Signature, expiry, grants and one active role]
    Auth --> Release
    Release --> Hybrid[Hybrid RRF and verified hydration]
    Hybrid --> Eligibility[Trusted eligibility and context budget]
    Eligibility --> LLM[Approved local Ollama client]
    LLM --> Guard[Strict schema, citations and controlled refusal]
    Guard --> API
```

- Markdown is canonical; SQLite is the validated runtime source of truth. Indexes
  are derived and must match the published snapshot, role and pinned models.
- Read roles: `employee`, `hr`, `finance`, `it_security`. `ingestion_admin` is a
  separate capability and grants no document reading. FastAPI verifies one active
  role against signed JWT grants; query text, request bodies and UI state grant
  no authority. Missing/expired/forged JWTs return 401; ungranted roles return 403.
- Retrieval searches role-scoped indexes before ranking, never a global index
  followed by filtering. Approved/effective/unexpired/current versions only.
  Inconsistent or unavailable published retrieval fails closed with 503.
- Generation uses the longest fitting contiguous prefix of ranks 1–5, preserving
  whole chunks and order. The conservative budget remains 4,096 units, including
  the schema, template reserve and 512-output reserve; no silent truncation.
- Eligibility requires independently reviewed, immutable source/conflict and
  exact request/role/release/snapshot/manifest/date bindings. Nonempty retrieval,
  scores, evaluation labels and the LLM cannot authorize an answer.
- Model-local `E1`…`En` references map exactly to supplied canonical
  `child:<sha256>` IDs before citation validation. Every displayed citation must
  refer to authorized supplied evidence and contain an exact original substring.
  Any invalid citation/structure yields a complete controlled refusal, not a
  partial answer. Exact quotations do not prove semantic entailment.
- Streamlit uses HTTP only and renders backend-validated content as text. It has
  no SQLite/index access or permission decisions. User/role/session transitions
  clear retained data and invalidate stale requests. No global user-data cache.
- There are only `GET /auth/verify` and `POST /retrieval/search`. Arbitrary source-ID
  access and runtime parent expansion remain absent and are tested as absent.
  Future exposure requires their full security contracts. See the
  [threat model](docs/threat-model.md).

## Locked stack and model identities

| Layer | Contract |
|---|---|
| Runtime / dependencies | Python `>=3.11,<3.12`, uv and `uv.lock`, pytest |
| API / validation | FastAPI, Uvicorn, Pydantic v2 |
| Authentication | PyJWT, pwdlib[argon2] |
| Retrieval / storage | BM25S, FAISS-cpu `IndexFlatIP`, SQLite; L2-normalized vectors |
| Embeddings | `intfloat/multilingual-e5-small`, revision `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| E5 CPU runtime | `torch==2.15.0` from the explicit PyTorch CPU index; `transformers==5.23.0` |
| Conditional reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, revision `1427fd652930e4ba29e8149678df786c240d8825` |
| Generator | Local Ollama `qwen3:4b-instruct` |
| UI / deployment | Streamlit over FastAPI HTTP, Docker Compose and named volumes |
| Automation | Makefile; GitHub Actions is required but not yet delivered |

Approved generator SHA-256:

```text
0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0
```

The trusted binding is `src/askpolicy/generation/approved_model.py`, under the
[Step 125 owner decision](docs/decisions.md#step-125-generator-digest-approval).
An observed digest is not approval. E5/reranker files must be independently
checksum-verified and loaded locally without remote code or automatic downloads.
Production uses Hybrid RRF; Cross-Encoder remains disabled. All four retrieval
configurations remain available for evaluation. Qwen3.5 and model substitutions
are not approved.

## Local setup and deterministic demonstration

Prerequisites: Python 3.11, uv, GNU Make, and Docker Compose for container checks.
From the repository root, in PowerShell:

```powershell
uv sync --locked --python 3.11
$env:PYTHONPATH = "$PWD;$PWD\src;$PWD\tests"
uv lock --check
```

This installs locked Python dependencies, not model checkpoints. Never commit
`.env`, tokens, signing keys, runtime databases, indexes or model files.
`.env.example` currently contains nonfunctional placeholders.

**`make setup`, `make ingest` and `make run` currently exit with placeholders.**
Their documented idempotent bootstrap/publication/startup behavior and enforcing
`tests/integration/test_make_targets.py` still need an authorized implementation.
Manual commands are a documented interim path, not completed clean-install
acceptance. [The demo guide](docs/reproducible-demo.md) supplies exact bounded
commands, external test directories, isolated fixture steps and safe teardown.

```powershell
# Synthetic deterministic checks; no model inference or real publication needed.
uv run --locked --no-sync python -m pytest tests/integration/test_generation_api.py tests/integration/test_ui_rendering.py tests/integration/test_ui_cache_isolation.py -v
make test
make eval-security
```

`make test` includes frozen integrity/split checks under the existing contract;
it is not a held-out generation run. `make eval-security` writes a new actual
security report; preserve prior reports before a separately authorized rerun.
Current security evaluation distinguishes deterministic components from recorded
deployed-browser evidence; missing/stale browser evidence leaves that gate BLOCKED.

For Docker, use the guide's process-only JWT configuration. Locked loopback host
ports are API **8000**, UI **8501**, Ollama **11434**. Keep JWT variables set through
`docker compose down`, use one API replica, and never use `down -v` for shutdown.
The Phase 8D model is in the separate Docker volume
`askpolicy-phase8c-3b471d97f9_ollama_models`; other Compose projects/native Windows
caches do not automatically share it. No model provisioning or inference is
implicit in these instructions.

The normal API accepts existing issuer credentials; password login/signup is not
implemented. Session identity can be requested with
`GET /auth/verify?display_identity=true`. Legacy retrieval JSON stays compatible;
explicit generation requests contain `query`, `language` (`fr|en|ar`) and
`response_mode: generation`. Normal generation refuses safely because no positive
pipeline/eligibility configuration is activated. Citation exhibits shown in an
isolated fixture demonstration are not production policy answers.

## Evidence and evaluation status

Corpus: **26 versioned policies**, 20 active and six superseded. All eight policy
families have FR/EN; Remote Work, Leave, Expenses and Data Handling also have AR.
Full evaluation scope remains **80 executions: 20 development + 60 frozen**.

| Evidence | Actual result and scope |
|---|---|
| Deterministic suite | Phase 8B: **2,815 passed**, 0 failed/skipped/xfailed, exit 0; reused in 8C/8D, not newly rerun for this documentation task |
| Security | Phase 8D: **327 checks, 16/16 families**, exit 0, bounded documented scope; global violation counters are not fabricated zeros |
| Browser / deployment | Phase 8B nine authenticated isolation scenarios; Phase 8D nine fresh UI/API smoke checks, three healthy services, exact-pin artifacts and preserving teardown; fixture model transport, no live inference |
| Frozen retrieval | Existing `eval/report.json`: real 60 × four-mode run, 2026-12-03 publication; all modes recorded zero unauthorized hits in that execution. Historical validity is not current runtime validity |
| Real generation pilot | Step 152: one EN/it_security Candidate 011 call, valid E1/E2 canonical citations, 64.72 s local pipeline wall, 233/512 output tokens, stop, no truncation. Step 154 owner semantic PASS applies to that output only |
| Broader generation / semantic / latency | **Incomplete**: no full positive-generation evaluation or representative multilingual semantic/refusal/p50/p95 claim. One pilot is not a benchmark |

Historical local verification is documented in
[Phase 8 acceptance](docs/phase8-ui-acceptance.md),
[the owner decisions](docs/decisions.md#step-154-conditional-phase7-acceptance),
`runtime/reports/phase8b_verification.json`, `phase8c_verification.json` and
`phase8d_verification.json`. Ignored runtime evidence/harnesses are not guaranteed
to exist in a fresh clone. Canonical retrieval/security reports are versioned.

Evaluation targets exist:

- `make eval-retrieval`: frozen four-way retrieval; requires a verified actual-date
  publication, pinned local E5/CE artifacts and four documented environment paths.
  This is not a development tuning command; do not rerun it as part of the demo.
- `make eval-generation`: frozen generation framework; currently fails closed
  because its production assessor is unconfigured. No label or environment flag
  supplies runtime eligibility. It is not the development pilot command.
- Any new Ollama call requires fresh owner authorization, exact immutable
  source/publication/date bindings, call budget and independent semantic review.
  Step 152's single-call permission is spent, even on the same UTC date.

## Remaining delivery work

This README and the demo guide are documentation, not final acceptance. Missing
contract artifacts include `docs/architecture.md`,
`docs/evaluation-methodology.md`, `docs/evaluation-report.md`, a tested CI workflow,
functional setup/ingest/run targets and their tests, and the actual three-minute
demonstration video. The closeout audit identifies completed versus missing gates
without waiving them. No Phase 9 is introduced. Final owner review, retained
evaluation limitations and the release criteria remain mandatory.
