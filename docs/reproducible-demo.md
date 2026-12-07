# Reproducible operations and demonstration

This is existing Phase 8 delivery, not a new phase or final acceptance. Read
AGENTS.md, decisions.md and the checklist. Use synthetic data only. Never print
JWTs, keys, expanded Compose config or private payloads. Documentation does not
authorize a new inference, publication or positive eligibility rule.

## Bootstrap and operator targets

Install Python 3.11, uv and compatible GNU Make (including on Windows). Docker
Compose and a reachable loopback Ollama daemon are prerequisites for setup/run,
not deterministic CI or the portable fixture demo.

```powershell
uv sync --locked --python 3.11
$env:PYTHONPATH = "$PWD;$PWD\src;$PWD\tests"
uv lock --check
```

- `make setup` bootstraps with uv/Python 3.11 without assuming project installation,
  performs locked sync, exclusively copies `.env.example` only when `.env` is
  absent, validates Compose quietly and checks the approved daemon/model profile.
  Configure trusted JWT values in caller environment/private `.env`; placeholders
  fail. Explicit setup may pull only a missing approved model. An installed
  mismatch fails without replacement. Closeout B tests provisioning with mocks;
  it does not download a model.
- `make ingest` requires an absolute verified local `ASKPOLICY_E5_DIR` and a new,
  absolute `ASKPOLICY_INGEST_ROOT`. It rejects existing/linked/protected paths,
  uses canonical ingestion and the existing atomic publisher, and writes
  `corpus.sqlite3` plus `publication/` under that new root. Actual execution includes
  E5 passage inference. It never activates the app or replaces an existing release.
  UTC rollover or failures retain inspectable isolated output; no user data is
  deleted. Closeout B uses mocked dependencies/temporary stores, not production
  ingestion/publication, to verify this wrapper.
- `make run` validates Compose, starts exactly api/ui/ollama with health waiting,
  then checks exact model metadata without provisioning or inference. Keep locked
  ports 8000/8501/11434 available and one API replica. A missing model can leave
  a healthy daemon but a failed readiness result; never report it as model-ready.

A fresh Docker model volume is separate from native Windows storage. With proper
operator configuration/authorization, start the Ollama service first, run setup
against its exposed loopback port, then run the full stack. All Compose commands,
even ones selecting only Ollama, require JWT interpolation. Phase 8D's preserved
`askpolicy-phase8c-3b471d97f9_ollama_models` volume may be selected by an explicit
operator-owned external-volume override; do not silently modify canonical Compose
or copy weights from another cache. No new loopback/client routing exception is
introduced; normal production positive generation remains unconfigured/default-deny.

For shutdown retain the same environment/project/files and use `docker compose
down`, never `-v`. Clear JWT variables only afterward or after a documented teardown
failure. Do not kill unrelated services or delete volumes on startup failure.
Confirm a writer stopped before manual lock recovery; never edit indexes/pointers
to bypass snapshot validation. [Architecture](architecture.md) details boundaries.

## Deterministic verification and clean CI

Use fresh external disposable paths, outside Git, publications and checkpoints:

```powershell
$fixtureRoot = Join-Path ([IO.Path]::GetTempPath()) ('askpolicy-check-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $fixtureRoot | Out-Null
$env:TEMP = $fixtureRoot
$env:TMP = $fixtureRoot
$env:UV_CACHE_DIR = Join-Path $fixtureRoot 'uv-cache'
$env:PYTEST_ADDOPTS = '--capture=sys --tb=short -p no:cacheprovider --basetemp="' + $fixtureRoot + '\pytest"'
make test
uv run --locked --no-sync python scripts/operations.py security-evidence
make eval-security
uv lock --check
git diff --check
```

Archive the previous actual `eval/security_report.json` in a fresh ignored run
namespace before a separately authorized rerun. The evidence helper restores
only genuine source-bound historical Phase 8B observations from
`docs/evidence/phase8b`, preserves conflicting history and rejects changed source
or fixture bytes. It does not claim new CI/browser acceptance or runtime authority.
The security Make recipe and failure/BLOCKED behavior remain unchanged.

CI uses the same `make test` and `make eval-security` commands, locked Python 3.11,
pinned uv, no production secrets, no deployment service or live model download.
Existing frozen integrity/split guards remain under Step 154; no records are
exposed for model development, prompts or tuning. Hosted CI is NOT RUN until an
actual run is observed. Action commit provenance:
[checkout](https://github.com/actions/checkout/commit/11bd71901bbe5b1630ceea73d27597364c9af683),
[setup-python](https://github.com/actions/setup-python/commit/a26af69be951a213d495a4c3e4e4022e16d87065).
Never edit browser hashes/results merely to force CI PASS; changed UI/backend
requires separately authorized real browser verification and review.

## Portable offline synthetic UI/API demo

All fixture code is tracked in `tests/demo`, excluded from the production image
and normal configuration. It requires locked Python packages, not ignored runtime
harnesses, model weights, corpus ingestion, Docker or an Ollama daemon.

```powershell
uv run --locked --no-sync python scripts/operations.py demo --smoke
uv run --locked --no-sync python scripts/operations.py demo
```

The first starts real test-only API/UI processes, checks anonymous API 401 and UI
health 200, then stops its children. This is not a fresh browser acceptance pass.
Interactive demo runs until Ctrl+C, which stops only owned processes and clears
their ephemeral issuer environment. Busy ports are rejected, not reclaimed. No
volumes are mounted/deleted. Tokens are minted in test-process memory into the
real login widget; no clipboard, token readout or persisted issuer key. Backend
signature/grant verification and citation guarding remain real.

At `http://127.0.0.1:8501`:

1. In a fresh session load A, confirm the masked field is populated without
   reading its value, and verify signed display identity. A grants employee/HR.
   Use fresh sessions per profile; the test wrapper's repeated post-form-clear
   preload is not a production login mechanism.
2. Ask exactly `Fixture policy?`: expect synthetic employee ruling, exact quote,
   E1 alias/canonical fixture `child:…0386`. Switch to HR: previous evidence clears;
   the same question produces HR-only quote/fixture `child:…0385`.
3. In a separate B session (employee only), verify isolated identity/evidence;
   B→HR must deny and clear state. Logout after a positive ruling clears identity,
   quote and IDs. Existing stale-response/cache tests remain mandatory.
4. An unknown fixture question refuses with no metadata. `Invalid quotation
   fixture?` refuses through the real citation guard; never repair its output.
5. In a fresh EXPIRED session verify field population, submit and observe denial
   with no authenticated identity/evidence.
6. Switch EN/FR/AR chrome and inspect AR RTL. Fixed synthetic answer/question text
   is not a multilingual LLM result or semantic language-quality measurement.

Normal factories never load these test entrypoints. Production still has zero
positive approvals. Docker's three-service/exact-pin evidence is separate; a host
fixture smoke does not reverify Docker or inference readiness.

## Real evaluation and recording boundaries

Never replay `step152_pilot.py --execute` or its spent authorization. Step 154
accepted one historical EN/it_security Candidate 011 output only. Any new live
call needs fresh genuine owner authorization: exact question/role/language,
complete source/conflict review, ordered evidence, actual-UTC publication/release/
snapshot/manifest bindings, pins, call budget/no retries and independent semantic
review. No currently executable positive or multilingual batch is approved.

The DRAFT owner packet and conditional runtime estimate are in
`runtime/reports/phase8_closeout_b_approval_packet.json`. A small development run
cannot replace full frozen generation or establish representative p50/p95.
`make eval-retrieval` and `make eval-generation` are separately authorized frozen
evaluation operations, not demo commands. Never use frozen content to prompt,
approve eligibility or tune. See [methodology](evaluation-methodology.md) and
[results/limitations](evaluation-report.md).

[Storyboard/checklist](demo-storyboard.md) prepares the three-minute video; no
actual reviewed recording is claimed. Final Phase 8/project acceptance requires
owner review and honest remaining evaluation/CI/operational-readiness limitations.
