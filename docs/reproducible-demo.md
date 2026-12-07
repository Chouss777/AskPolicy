# Reproducible AskPolicy demonstration

This guide describes existing bounded workflows. Commands below were **not run by
Closeout A**, except its reported lock/whitespace verification. No new inference,
production approval, publication or formal closure is authorized by documentation.
Use a reviewed checkout and a fresh isolated run namespace. Preserve all old
reports. There are exactly eight phases; this is Phase 8 delivery documentation.

## 1. Scope, prerequisites and safety

Use Python 3.11, uv, GNU Make and Docker Compose. Read `AGENTS.md`,
`docs/decisions.md` and `docs/codex-checklist.md`. Verify a clean intended baseline.
Use synthetic identities only. Never print credentials, expanded Compose config,
request headers or complete prompts. UI/API positive fixtures must stay in an
explicit isolated test entrypoint, outside the normal production image/config.

`make setup`, `make ingest`, `make run` are placeholders; this manual procedure
does not establish their contractual implementation or a clean-clone acceptance
test. The architectural/evaluation report files, CI and video remain separate
delivery work. Do not run frozen evaluation as a demonstration or tuning loop.

## 2. Deterministic demo from tracked tests

These tests exercise real schemas/JWT/guards and the real Streamlit script with
controlled synthetic evidence/transport. They do not call Ollama. They can run
without the ignored historical browser harnesses.

```powershell
uv sync --locked --python 3.11
$env:PYTHONPATH = "$PWD;$PWD\src;$PWD\tests"
$demoTemp = Join-Path ([IO.Path]::GetTempPath()) ('askpolicy-demo-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $demoTemp | Out-Null
$env:TEMP = $demoTemp
$env:TMP = $demoTemp
$env:UV_CACHE_DIR = Join-Path $demoTemp 'uv-cache'
$pytestRoot = Join-Path $demoTemp 'pytest' # Fresh, not inside Git/model/publication roots.
$env:PYTEST_ADDOPTS = '--capture=sys -p no:cacheprovider --basetemp="' + $pytestRoot + '"'
uv run --locked --no-sync python -m pytest tests/integration/test_generation_api.py tests/integration/test_ui_rendering.py tests/integration/test_ui_cache_isolation.py tests/security/test_source_access.py tests/security/test_parent_expansion.py -v
```

Check actual counts/exit status. Relevant assertions include signed display
identity; missing/expired/ungranted JWT outcomes; metadata-free controlled refusal;
canonical IDs/quotes and stable E aliases; logout/role changes and stale-response
discard; absent source/parent routes. Positive fixtures are guard-validated
synthetic outputs, not manually certified semantic answers or real publications.
Do not silently mark a skipped/failing check passed. Environment settings above
are process-local; retain logs in a newly authorized ignored evidence namespace.

The full deterministic/security commands are `make test` and `make eval-security`.
The latter regenerates `eval/security_report.json`: first archive its previous
bytes to a fresh ignored report path. Its deployed-browser gate also needs the
recorded source/image/fixture-bound browser evidence; a fresh clone without that
evidence must report BLOCKED rather than infer a browser pass from component tests.

## 3. Normal Docker deployment: default-deny demonstration

First obtain authorization for a new isolated deployment run. Ports 8000, 8501 and
11434 must be available; do not stop unrelated services. The example creates fresh
project volumes and does not select the historically provisioned model volume.

```powershell
$demoProject = 'askpolicy-demo-' + [guid]::NewGuid().ToString('N').Substring(0,10)
$keyBytes = [byte[]]::new(64)
$keyGenerator = [Security.Cryptography.RandomNumberGenerator]::Create()
try { $keyGenerator.GetBytes($keyBytes) } finally { $keyGenerator.Dispose() }
$env:JWT_SECRET = [Convert]::ToBase64String($keyBytes)
$env:JWT_ISSUER = 'askpolicy-demo-' + [guid]::NewGuid().ToString('N')
$env:JWT_AUDIENCE = 'askpolicy-demo-api-' + [guid]::NewGuid().ToString('N')
try {
    docker compose --project-name $demoProject --env-file .env.example config --quiet
    if ($LASTEXITCODE -ne 0) { throw 'Compose configuration failed' }
    docker compose --project-name $demoProject --env-file .env.example up -d --build
    if ($LASTEXITCODE -ne 0) { throw 'Compose startup failed' }
    docker compose --project-name $demoProject --env-file .env.example ps
    Invoke-RestMethod http://127.0.0.1:8501/_stcore/health
    # GET /auth/verify without credentials must be 401, not a successful session.
    # Inspect Ollama metadata only; these operations do not invoke inference.
    docker compose --project-name $demoProject --env-file .env.example exec -T ollama ollama list
    docker compose --project-name $demoProject --env-file .env.example exec -T ollama ollama show qwen3:4b-instruct
} finally {
    # Required JWT interpolation remains available even after an earlier failure.
    docker compose --project-name $demoProject --env-file .env.example down
    $downExit = $LASTEXITCODE
    Remove-Item Env:JWT_SECRET,Env:JWT_ISSUER,Env:JWT_AUDIENCE -ErrorAction SilentlyContinue
    if ($downExit -ne 0) { Write-Warning 'Teardown failed: report it and stop; do not delete volumes' }
}
```

Never append `-v`; no scaling or extra product services. Keep the same project
and environment for the whole lifecycle. Report cleanup failure explicitly.
Normal generation is default-deny and may be demonstrated as a controlled
refusal; legacy retrieval without a configured publication returns 503.
The normal UI requires an existing issuer JWT and cannot create credentials.

Daemon readiness, installed-model availability and inference readiness are
separate. A fresh model volume may be empty. **Do not automatically pull/copy a
model.** Under a separately approved provisioning operation only, the existing
command is `docker compose ... exec -T ollama ollama pull qwen3:4b-instruct`.
Check `/api/tags` against the full Step 125 digest and reject mismatch; inspect
`ollama show` independently. Do not call `/api/chat` or `/api/generate` for smoke.

Phase 8D provisioned `askpolicy-phase8c-3b471d97f9_ollama_models` and verified its
original pinned manifest plus all five artifacts. Reusing it requires an explicit
isolated Compose override mapping `volumes.ollama_models` to that external volume.
It is separate from native Windows storage and other project volumes. Verify
presence/readiness anew; historical success does not prove current availability.
Do not mutate canonical `compose.yaml` to reuse a local test volume.

## 4. Interactive deterministic UI/API demo with isolated fixtures

The tracked-test demonstration above is portable. The actual Phase 8D browser
procedure additionally uses ignored local evidence/harnesses:

- `runtime/reports/phase8d_deploy.py` — controller, ephemeral issuer environment,
  health/model/default-deny checks and preserving teardown;
- `runtime/reports/phase8d_ui_harness.py` — synthetic A/B/expired profiles, JWTs
  minted directly into the real login widget in test-process memory;
- `runtime/reports/phase8b_deployed_fixture.py` — real backend auth/pipeline/guard
  with controlled publication/hydration/model stand-ins.

They must exist and match the Phase 8D recorded hashes. They are not promised in
a clean clone; do not reconstruct unrestricted positive fixtures from prose or
add production switches. Their packaging/reproduction from a clean checkout is
an open delivery item requiring an approved file/test allowlist.

**Never rerun the historical controller unchanged:** it writes fixed historical
report paths and performs an authorized model pull. For a newly authorized local
repeat, review it, copy the controller/wrapper into a new `demo_<GUID>_*` namespace
under `runtime/reports`, and replace only the controller's `phase8d` artifact/
project prefix with that namespace. Keep the API fixture reference unchanged and
read-only; copy the UI wrapper to the matching new `<prefix>_ui_harness.py` name.
The current files assume the external model volume above. Owner permission must
cover any repeated provisioning; if absent, do not execute this controller.

After that separate authorization, prepare fresh copies without touching history:

```powershell
$demoPrefix = 'demo_' + [guid]::NewGuid().ToString('N')
$controllerSource = Join-Path $PWD 'runtime/reports/phase8d_deploy.py'
$wrapperSource = Join-Path $PWD 'runtime/reports/phase8d_ui_harness.py'
$apiFixture = Join-Path $PWD 'runtime/reports/phase8b_deployed_fixture.py'
foreach ($required in ($controllerSource,$wrapperSource,$apiFixture)) {
    if (-not (Test-Path -LiteralPath $required)) { throw 'Reviewed local harness missing; stop' }
}
$controllerCopy = Join-Path $PWD ('runtime/reports/' + $demoPrefix + '_deploy.py')
$wrapperCopy = Join-Path $PWD ('runtime/reports/' + $demoPrefix + '_ui_harness.py')
if ((Test-Path -LiteralPath $controllerCopy) -or (Test-Path -LiteralPath $wrapperCopy)) {
    throw 'Run namespace already exists; stop'
}
$controllerText = [IO.File]::ReadAllText($controllerSource).Replace('phase8d',$demoPrefix)
[IO.File]::WriteAllText($controllerCopy,$controllerText,[Text.UTF8Encoding]::new($false))
[IO.File]::WriteAllBytes($wrapperCopy,[IO.File]::ReadAllBytes($wrapperSource))
.venv/Scripts/python.exe -B $controllerCopy
```

Then run the copied controller with `.venv/Scripts/python.exe -B` and that copied
path. It records a loopback control URL in `<prefix>_deployment.json`. It retains
JWT environment for all Compose operations and stops on `/stop`. This recipe is
documented from the existing implementation, not a newly executed Closeout A run.

In a browser at `http://127.0.0.1:8501`:

1. Before enabling API fixtures, load synthetic A into a fresh test session;
   confirm the masked field is populated without reading its value. Verify the
   session and signed `Synthetic phase8D A` identity. Ask
   `Synthetic deployment check?`; expect controlled refusal and no source metadata.
2. Logout; identity/evidence must disappear. In a fresh session, load EXPIRED,
   confirm field population and submit; backend rejection must retain sign-in,
   with no authenticated identity or evidence.
3. At the controller's loopback control page choose **Enable isolated API
   fixtures**. This mounts a test factory only; the normal application remains
   default-deny. All three services must remain healthy.
4. In a fresh A session, ask `Fixture policy?`. Expect a backend-validated
   synthetic ruling, exact employee quote, `[E1]` alias, and canonical
   `child:…0386` ID. This ID is a fixture identity, not a corpus chunk.
5. Switch A to granted `hr`: retained employee evidence must clear. Ask the same
   fixture question; expect only the HR quote and fixture canonical `child:…0385`.
6. In a separate fresh B session, verify signed B identity and employee evidence
   only; A must remain separate. Switching B to ungranted `hr` must deny/clear it.
7. Logout A after displaying HR evidence; identity, quotes and IDs must disappear.
   Historical Phase 8B checks additionally cover in-flight stale responses and
   token expiry; do not represent unexecuted fresh cases as rerun.

Use a fresh browser session per credential profile: the disposable wrapper's
repeated post-form-clear preload was unreliable in Phase 8D. Do not bypass
authentication to hide a harness issue. Never use the OS clipboard, expose JWTs,
grant new production approvals or invoke Ollama. Request the controller's `/stop`
after testing; verify `cleanup_exit: 0`, no own containers remain and prior/model
volumes persist. If the controller fails, retain its environment until safe down
has been attempted; never terminate it prematurely and lose the teardown settings.

## 5. Historical real pilot and any future inference

Do not rerun `step152_pilot.py --execute` or reuse its authorization. Step 152
performed exactly one EN/it_security Candidate 011 call on 2026-12-06. Step 154
accepted that output semantically; the saved pilot report's pending status is
historical, not an outstanding review of that same accepted output.

A new call requires a new owner decision specifying the exact question, role,
language, maximum calls/no retries, UTC day, approved source inventory/conflict
scope, complete ordered evidence and immutable release/snapshot/manifest hashes.
Review/verify the publication on the actual UTC day, E5 artifacts and Ollama full
digest, the unchanged production prefix/budget and trusted isolated approval
configuration. Reject any mismatch; never renew approval silently or activate a
general production rule. A source hash or an arbitrary approval reference is not
proof of human authorization.

Candidate 011 historically used 17 reviewed active sources, four selected
passages, both Incident §4 provisions and a **3,826/4,096** conservative bound.
Data Handling external-transfer approval remains conditional; Remote Work is
non-supporting. Historical pipeline wall was **64.72 s** (Ollama total 61.96 s,
load 9.82 s). One future call is roughly 65 s of model/pipeline work as an estimate,
not a p50/p95 or duration guarantee; publication, verification and human review
take additional unmeasured time. Respect the existing 90-second request timeout.

No currently reusable positive inference permission exists. The smallest proposed
future measurement, only after renewal, is Candidate 011 plus EN refusal case
015: two pipeline executions, **at most one Ollama call**, no retries. The second
checks default-deny refusal before inference, not the model's semantic refusal
accuracy. It provides no FR/AR positive or general quality claim. All broader
positive/semantic evaluation requires independently approved source-based rules.

## 6. Evaluation and presentation artifacts

`make eval-retrieval` and `make eval-generation` are **frozen evaluation**, not
this development demo. Do not execute them here. Retrieval requires
`ASKPOLICY_RELEASE_ROOT`, `ASKPOLICY_E5_DIR`, `ASKPOLICY_RERANKER_DIR`,
`ASKPOLICY_EVAL_RELEASE_ID`, actual-date verified publication and pinned files.
Generation additionally needs a separately integrated owner-approved runtime
assessor; its current `_production_assessor()` returns None and preflight refuses.
Never turn labels, flags or dossiers into that authority.

The canonical report still needed is `docs/evaluation-report.md`, alongside
`docs/evaluation-methodology.md` and `docs/architecture.md`. Plan to summarize
existing retrieval aggregates, bounded security evidence, the accepted single
pilot, failures and all unresolved coverage/latency limits. No invented metrics.

The actual three-minute video is not delivered. Proposed future artifact path:
`demo/askpolicy-demo.mp4` (requires owner path/storage approval). Suggested script:
0:00–0:30 architecture/pins/default-deny; 0:30–1:30 isolated fixture identity,
verified citation and role isolation; 1:30–2:15 refusal/logout/expired-token checks;
2:15–3:00 measured retrieval/security evidence, accepted historical pilot and
remaining limitations. Label fixture footage and historical pilot output; do not
present it as a new live model call. Redact all credentials before recording.
Final owner review must accept both the recording and its accuracy.
