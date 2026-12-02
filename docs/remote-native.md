# Remote Native

This document covers both halves of Remote Native: the standalone worker
process (below) and the `native.remote` backend driver that runs inside the
main PotionUI process and talks to it. Skip to "Core side" for the latter.

# Remote Native worker

The Remote Native worker is a standalone FastAPI process that executes an
`ExecutionPackageV1` (`src/platform/worker_protocol/`) off the main PotionUI
process - on rented compute, a second machine, or just a separate process on
the same host. It speaks worker protocol v1 over HTTP + Server-Sent Events,
runs one execution at a time, and decides its own device/dtype/VRAM budget.
It has **no PotionUI database access** - that boundary is what makes it safe
to run on hardware PotionUI's operator does not otherwise control.

## Running it

Bare metal, via the `worker` install preset (checks the GPU, the port,
`POTIONUI_WORKER_DIR`, and `POTIONUI_WORKER_TOKEN`, then execs `python
worker.py`):

```bash
./potionui worker doctor   # environment checks for this preset
./potionui worker start    # create the venv, install the full CUDA stack, launch worker.py
```

Or run `worker.py` directly:

```bash
POTIONUI_WORKER_TOKEN=<shared-secret> python worker.py
```

Containerized, via the reference `docker/worker.Dockerfile` image — the path
a remote-execution provider plugin (e.g. `runpod-provider`, which talks to RunPod's REST API v2) expects; see
`docker/README.md`'s "RunPod worker image" section.

`worker.py` is a thin wrapper (mirrors `api.py`): it loads `.env` and exposes
the `app` object `src.bootstrap.worker_app.create_worker_app()` builds. The
composition root is `src/bootstrap/worker_container.py`
(`build_worker_container()`), which constructs the worker's process
singletons - a `PipeCatalog`, `GpuMonitor`, `SystemMonitor`, a `WorkerJournal`,
and the `WorkerCoordinator` that ties them together - the same one-function,
dependency-ordered pattern `src/bootstrap/container.py` uses for the main app,
scaled down to what a worker actually needs.

### Configuration (environment only - no settings table)

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `POTIONUI_WORKER_TOKEN` | yes | - | Bearer token every route requires. The process refuses to start without it. |
| `POTIONUI_WORKER_DIR` | no | `./worker_data` | Journal + artifacts + staged-assets root. |
| `POTIONUI_WORKER_ID` | no | generated once | Stable id to report in the handshake. |
| `POTIONUI_WORKER_PROVIDER` | no | `manual` | Opaque provider name (core never enumerates legal values). |
| `POTIONUI_WORKER_HOST` | no | `127.0.0.1` | Bind address. Never defaults to `0.0.0.0`. |
| `POTIONUI_WORKER_PORT` | no | `7690` | Bind port. |
| `POTIONUI_WORKER_TLS_CERT` / `POTIONUI_WORKER_TLS_KEY` | no | unset | PEM certificate and private key. Both set: the worker serves HTTPS. Neither set: plain HTTP, as before. Only one set, or a pair that does not match: the process refuses to start. A literal `\n` in the value is read as a newline, so a PEM fits on one line of an environment form. A rented pod gets a fresh pair per rental from the provider plugin, and the app pins that certificate on the backend (`tls_certificate`) instead of trusting the system store. |
| `POTIONUI_WORKER_DEVICE` / `_DTYPE` / `_VRAM_GB` | no | probed | Override what the worker injects into every pipe's config - see "Device injection" below. |
| `POTIONUI_BUILD_ID` | no | none | Fed into `compute_build_fingerprint`; absent degrades to a protocol-version-only fingerprint. |
| `POTIONUI_WORKER_MODEL_DIR` | no | `/models` | Model depot root. Models are looked up at `<root>/<type directory>/<filename>` - the same one-folder-per-type layout as the host's models folder (`src/platform/filesystem/model_types.py`). Files placed there by hand are found as long as the filename matches; a `.digest` sidecar is written on first inventory. |
| `POTIONUI_CUDA_DRIVER_OOM` | no | fatal under WSL2, retry elsewhere | What a driver-error OOM does to this worker - see "GPU allocator damage" below. |

Engine switches (fp8/nvfp4 fast multiply, LoRA fusing, `torch.compile`, stream
prefetch, fp8 quantize-at-load, the attention pin, the LTX decode tiles, Sol-Attn
and its debug logging) are not part of this table. They live in the remote native
backend's own configuration on the host (Admin → Backends → *backend* →
Optimizations), and every `ExecutionPackageV1` carries them in its
`engine_flags` field, so the worker applies its backend's values for each job and
its own environment never decides them. The old `NATIVE_*` variables are not read
on a worker either. A change to `native_sol_attn_backend` applies after the worker
restarts.

## Route table

All routes below require `Authorization: Bearer <POTIONUI_WORKER_TOKEN>`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/v1/worker` | Handshake: an enveloped `WorkerInfoV1` with probed capabilities and all three fingerprint domains. |
| `POST` | `/v1/executions` | Submit an enveloped `ExecutionPackageV1`. Idempotent on `execution_id` (same `request_digest` → current status/200; a different digest → 409). A per-pipe contract mismatch (or, for a package without `pipe_contracts`, a whole-catalog mismatch) or an expired package → `REJECTED`, never executed. A second submit while one is running → 429 (single-slot). Otherwise → 202, runs on a background thread. |
| `POST` | `/v1/executions/{id}/assets/{logical_id}` | Stream-upload one input asset ahead of execution; verified against the package's `input_assets` manifest before it is accepted. See "Input assets" below. |
| `POST` | `/v1/models/inventory` | Enveloped `ModelBundleManifestV1` in, enveloped `ModelInventoryResponseV1` out - which entries this worker's model depot already has (`present`), is missing, or has a size/digest `mismatch` for. Registers the manifest so a following staging upload can look an entry up by `(bundle_id, logical_id)`. 503 if this worker has no configured model depot. See "Models" below. |
| `POST` | `/v1/models/{bundle_id}/{logical_id}` | Stream-upload one model file into the depot, verified by size and digest against the entry registered via the inventory call above. `404` if that bundle/logical_id was never inventoried first. A re-upload of already-correct bytes is a safe no-op. |
| `GET` | `/v1/models` | `{"depot_dir": "<resolved POTIONUI_WORKER_MODEL_DIR>", "entries": [...]}` - the depot's own listing, keyed by `relative_path`. 503 if this worker has no configured model depot. See "Models" below. |
| `GET` | `/v1/executions/{id}/events?after=N` | SSE stream of enveloped `JobEventV1`s: journaled events with `cursor > N` first, then live events, until a terminal event closes the stream. |
| `POST` | `/v1/executions/{id}/cancel` | `{"result": "accepted" \| "already_terminal" \| "not_found"}`. Cooperative - a pipe mid-`process()` finishes its current step first. |
| `GET` | `/v1/artifacts/{artifact_id}` | Streams a produced file from the worker's scoped artifacts directory. `artifact_id` is validated as a bare 32-hex-char id before it ever reaches a path. |

## How a pipeline is reconstructed and run

`src/features/remote_execution/worker/executor.py` (`WorkerPipelineExecutor`)
turns a `ProcessedPipelineV1` back into running pipe instances. The
instantiation algorithm is not invented for the worker - it is the same one
`PipelineExecutor` uses locally (`src/features/generation/generation.py:
601-624`): a pipe's class defaults (`get_default_config()`), deep-merged under
its shipped config (`deep_update`), then `validate_pipe_configuration` fills
any spec default still missing. Both functions are imported directly from
`src.features.generation.generation` rather than reimplemented.

What the worker does **not** reconstruct: `GenerationEngine`'s SERVICE-input
injection (GPU/SYSTEM/MEMORY/LLM/MODELS/ASSETS/SETTINGS/MEDIA_TOOLS) and its plugin
before/after-execute hooks. A worker has no PotionUI database, settings table,
or model-lifecycle cache to back MEMORY/MODELS/LLM/ASSETS/SETTINGS with, so
only `GPU` (a bare `GpuMonitor()`) and `SYSTEM` (a bare `SystemMonitor()`) -
the two that need no such state - are wired; a pipe requesting anything else
gets `None` injected, with a warning logged (`MEDIA_TOOLS` gets `None` without one: the `media_tool` pipe then runs the core tools only). This is a real gap for a pipe
that needs a real model-lifecycle cache to run for real, tracked here rather
than faked.

### Device injection

A package's pipe config already carries every pipe-class default merged in
(`src.features.generation.effective_config.merge_pipe_defaults`, run on the
dispatching side) *except* `device`/`dtype`/`vram_limit_gb` - core
deliberately leaves those three for whichever host actually executes the
pipeline. `device_injection.py` mirrors
`NativeBackend.prepare_pipes`'s `setdefault` injection exactly: the worker's
own device/dtype/vram wins only where the preset didn't set one explicitly.
`tests/features/remote_execution/worker/test_device_injection.py` proves this
against the real `NativeBackend` class, not a re-description of it.

One known, narrow gap inherited from core (not fixed here - out of this
card's owned files): a pipe whose own `configuration()` declares
`device`/`dtype`/`vram_limit_gb` as a real spec parameter with a literal
default (`tiled_refiner` is the one shipped example) gets that literal baked
into its config by `merge_pipe_defaults` before the worker ever sees it, which
makes the worker's `setdefault` a no-op for that one pipe. This is the "36-key
trap" `effective_config.py`'s docstring warns about; it lives in
`src/features/generation/effective_config.py` /
`src/features/generation/package_assembly.py`, both outside this worker's
owned files.

## GPU allocator damage

Under WSL2 with expandable segments on, a card running out of VRAM raises
`CUDA driver error: device not ready` or `CUDA driver error: out of memory`, and
that error leaves the process's GPU allocator unusable until it restarts
([Native Engine](/admin?tab=docs&doc=dev/native-engine) has the mechanism). A worker
started with `./potionui worker start` under WSL2 is concerned, and so is the worker
image under Docker Desktop on Windows, whose container sees the WSL2 kernel. A worker
under native Linux, a RunPod pod included, retries that error instead and never enters
this state, unless `POTIONUI_CUDA_DRIVER_OOM=fatal` is set on it.
`POTIONUI_CUDA_DRIVER_OOM=retry` keeps a WSL2 worker retrying.

From the first such error, and until the worker process restarts:

- that execution fails under `worker_gpu_restart_required`, `retryable: false`;
- every later enabled pipe on `cuda` is refused before it is built, under the same code. A pipe
  whose `device` is absent or blank counts as `cuda`, after the worker's own device was injected,
  so on a CPU worker only a pipe pinned to `cuda` is refused, and a pipe pinned to `cpu` still runs;
- `GET /health`, which takes no token, answers 200 with `"status": "degraded"` and a `reason` quoting
  the driver error;
- the handshake carries the token `allocator_damaged` in `capabilities.features`.

The exception any pipe raises is classified on the worker with the host's own classifier, so the
failure's code is a category the host knows (`cuda_oom`, `host_ram_oom`, `missing_model_file`, ...),
and `pipe_failed` only when nothing classifies. Those stay `retryable: true`, as `pipe_failed` was.

The `native.remote` backend reads the token: its health reports `degraded`, naming the worker and
asking for its restart, and a pipeline with an enabled pipe on `cuda` is refused before submit. A
token says that the damage happened, not which error caused it: the driver's words are on the
worker's own `GET /health`, in its log and on the failure that caused the damage. Administrators read
that the worker needs a restart, other users that they should ask an administrator to restart it.

**To get out**, restart the worker process or its container, or stop and start the pod. The state
lives only in the process's memory, so the new process starts healthy. The host handshakes on every
health check and every dispatch, so it sees the restart at its next one. Restart Backend on the host
does nothing for a worker, and nothing a worker sends can damage the host or make it ask for its own
restart (`worker_failure_category`).

**Mixed versions.** The damage travels as a token rather than a new field because `ProtocolModel`
forbids unknown fields: a host without that field would refuse the whole handshake, even from a
healthy worker. `WORKER_PROTOCOL_VERSION` does not change.

- An older host ignores the token, so it reports the worker as healthy and keeps sending; the worker
  refuses each CUDA pipe itself. That host reads the refusal's text, which names the worker's restart,
  and classifies it as `cuda_oom`, from the driver error it quotes.
- An older worker sends no token and fails every pipe as `pipe_failed` with the driver's text. A newer
  host reads that text as `cuda_oom`: it cannot tell that the worker needs a restart.

## Journal

`src/features/remote_execution/worker/journal.py` (`WorkerJournal`) keeps one
append-only JSONL file per execution under
`POTIONUI_WORKER_DIR/executions/<execution_id>.jsonl`: line 0 is
`{"request_digest": ...}`, every following line is a `JobEventV1`. This is the
worker's own state - it has no PotionUI database and never reads or writes
`src/features/remote_execution/{records,repository,policy}.py`, which is
core's row for the same execution. A new `WorkerJournal` instance over the
same directory (a process restart) recovers every execution's request digest
and full event history, which is what makes idempotency survive a restart.

## Input assets

`ExecutionPackageV1.input_assets` carries an
`src.platform.worker_protocol.input_asset.InputAssetManifestV1` when the
dispatching side collected any (`src.features.generation.input_assets`,
outside this worker's owned files) - `None` for a package with nothing to
stage. A pipe's `config`/`inputs` then carries `asset://<logical_id>` tokens
in place of the real host path.

`src/features/remote_execution/worker/assets.py` (`AssetStager`) is created
per execution (`WorkerCoordinator.submit`) and staged against that manifest:
`entry_for(package, logical_id)` looks the entry up via
`InputAssetManifestV1.asset()`, and `stage(entry, chunks)` writes the upload to
`execution_dir / entry.relative_path` under a temp name, hashing and
size-checking as bytes arrive, and only renaming into place once both match.
The upload route (`POST /v1/executions/{id}/assets/{logical_id}`) enforces the
declared size while still streaming the body in, so an oversized or runaway
upload is rejected (422) before it is fully buffered. A re-upload of an
already-staged asset is safe - the destination is content-addressed by the
entry, so re-staging identical bytes is a no-op overwrite.

Before running, `WorkerCoordinator._run` emits a `staging` event and blocks
(`_wait_for_assets`) until every logical id the manifest names has been
staged (or the package carries no manifest, in which case this is immediate).
A client polling `/v1/executions/{id}/events` sees `staging` as the current
status for as long as any asset remains unstaged, and only then `running`.
`WorkerPipelineExecutor` resolves `asset://<logical_id>` tokens found anywhere
in a pipe's *config* (recursively, through nested dicts/lists) to the staged
path at execution time, via the same `AssetStager.resolve`.

Unknown `execution_id` or `logical_id` on upload is a 404; a digest or size
mismatch is a 422 carrying the stager's reason.

**Across a process restart**, only the journal survives - `WorkerCoordinator`
keeps in-flight packages and their `AssetStager`s in process memory only (like
`_running_execution_id` and `_cancel_flags`). `submit()` answers *any*
execution id already present in the journal with `duplicate` (same digest) or
`digest_conflict` (different digest) without re-entering the run path, whether
or not that execution had reached a terminal state before the restart - so an
execution that restarted mid-staging is not resumed or restaged automatically.
Its `package_for`/`stager_for` are gone with the old process, so the upload
route 404s ("unknown execution") for it from then on: previously staged files
are not rediscovered from disk on the new process, they are honestly
unreachable rather than silently trusted. This mirrors the coordinator's
existing terminal-only restart contract
(`test_a_new_app_instance_over_the_same_work_dir_is_idempotent`); making a
restart mid-flight resumable is a larger change than this asset-staging fix.

## Core side

`src/features/backends/native_remote_backend.py` (`RemoteNativeBackend`) is
the `native.remote` driver: a configured instance of `NativeRemoteBackendConfig`
(`src/features/backends/backend_config.py` - `base_url`, a secret
`worker_token`, connect/request timeouts). Registered as a core builtin
alongside `native.local` in `BackendRegistry._register_builtin_backends`, so
it needs no plugin to exist. Unlike `NativeBackend`/`ComfyUIBackend` (both
`InProcessBackend`s executing pipes through a local `PipelineExecutor`), it
extends `BaseBackend` directly and never touches a `PipelineExecutor` - the
whole pipeline runs on the worker's hardware, not this host's.

### Collaborators

`RemoteNativeBackend` needs the process's `PipeCatalog` and `PluginRegistry`
to compute its own compatibility fingerprints. These are late-bound via
`bind_remote_context(pipe_catalog, plugin_registry)` rather than constructor
injection: `BackendRegistry._create_backend_instance` builds every backend the
same uniform way (`backend_class(backend_config=config)`), then duck-type
checks `hasattr(backend, "bind_remote_context")` the same way it already
checks `isinstance(backend, InProcessBackend)` to hand an in-process backend its executor
(`set_generation_engine`). `BackendRegistry` itself gained an optional
`pipe_catalog` constructor parameter for this (`src/bootstrap/container.py`
passes the container's one `PipeCatalog` instance).

Fingerprints (`pipe_catalog`/`plugin_bundle`/`build` - see
`src/pipelines/remote_fingerprint.py`) are computed once at bind time and
cached, per that module's own guidance (`compute_pipe_catalog_fingerprint`
forces eager pipe discovery the first time it runs).

### Dispatch flow (`start_generation` -> `_dispatch`)

1. Build a `ProcessedPipelineV1` from the orchestrator's raw pipe list
   (`build_processed_pipeline`, `src/features/generation/package_assembly.py`
   - the same merge-defaults logic the local executor and the worker both
   use, made public for this caller) and call `collect_input_assets` on it to
   get the `logical_id -> local source Path` map the transport needs later.
   `collect_input_assets` (`src/features/generation/input_assets.py`) now
   returns that map as a third element alongside the rewritten pipes and the
   manifest - it always resolved these paths internally, this only surfaces
   them.
2. `assemble_execution_package` builds the real `ExecutionPackageV1` (this
   re-runs `collect_input_assets` internally, on the same deterministic
   input, to produce the actual token-rewritten pipes and digest - a small,
   accepted duplication of file digesting rather than threading a
   precomputed manifest through the assembly API).
3. Create the `RemoteExecution` row (`RemoteExecutionRepository.create`,
   `id == generation_id`, idempotent on that key).
4. **Handshake + build pre-gate.** `GET /v1/worker`, compare the `build`
   domain against this backend's cached value only - `pipe_catalog`/
   `plugin_bundle` are whole-catalog and no longer gate here, since a worker
   missing a host-only plugin's pipe should not block a pipeline that never
   uses it. A build mismatch or an unreachable worker fails the row
   immediately (`error_code` `fingerprint_mismatch` / `worker_unreachable`)
   and returns *without ever calling submit*, and so does a worker advertising
   a damaged GPU allocator (`worker_gpu_restart_required`, see "GPU allocator
   damage" above), unless every enabled pipe is pinned away from `cuda`. The real pipe-catalog check is
   the worker's own per-package gate (`WorkerCoordinator._fingerprint_mismatch`):
   the package carries `pipe_contracts` (pipe_type -> contract fingerprint,
   one entry per pipe the pipeline actually uses); the worker rejects only if
   one of those types is missing from its catalog or its contract differs -
   never for a pipe the pipeline doesn't touch. A package built before this
   field existed (`pipe_contracts` empty) falls back to the old whole-catalog
   comparison across all three domains.
5. `RemoteExecutionRepository.claim_specific` leases the row directly by id
   (PENDING -> DISPATCHING), a single-row analogue of `claim_for_dispatch`
   added because the single-slot dispatch path (an execution is claimed the
   instant it's created, never queued behind another) has no pool to select
   from - reusing `claim_for_dispatch`'s oldest-first query would risk
   claiming a *different* row. A background task renews this lease every
   `lease_seconds / 2` for the life of the dispatch.
6. `POST /v1/executions`, then stream every declared input asset's real bytes
   up via `POST /v1/executions/{id}/assets/{logical_id}` (source path from
   step 1's map).
7. Consume `GET /v1/executions/{id}/events` to completion. Every event goes
   through `RemoteExecutionRepository.apply_job_event` (persist +, if the
   kind implies a state, transition the row) - the one place a worker event
   becomes row state, shared with the reconciler (below). An event carrying
   `payload["output"]` is a pipe's own `GenerationOutput`, encoded generically
   by `src/features/remote_execution/output_codec.py` (`encode_output` on the
   worker, walking the output's dataclass fields via
   `dataclasses.fields`/`typing.get_type_hints` rather than a per-type
   whitelist, so nothing a pipe emits - core's output types or a plugin's -
   needs separate wiring to cross the wire); its `event.artifacts` are
   downloaded first (`WorkerTransport.download_artifact`, sha256 + size
   verified against the `ArtifactRefV1`, written under
   `<storage>/remote_imports/<generation_id>/`), then `decode_output`
   reconstructs the identical dataclass instance from the payload plus the
   `{artifact_id: local_path}` map those downloads produced, and it is handed
   to the same `emit` callback a local pipe would call - so the normal
   handler pipeline (gallery/video/audio/param/models/...) persists it
   exactly as it would a local generation's output. `pipe_progress` events are
   always one of these (a pipe's own `ProgressGenerationOutput`, icon/title
   included); the worker-lifecycle kinds without a payload
   (`staging`/`running`/`pipe_started`) are instead synthesized into a
   `ProgressGenerationOutput` here with the `<<PIPE:name>>` title convention.
   A failed/rejected event's `JobErrorV1` becomes an `ErrorGenerationOutput`
   carrying its code; `worker_failure_category` keeps a code the host knows and
   otherwise reads the message, without the checks that would ask for this
   host's own restart.
8. Any exception between claiming the row and a terminal event (submit
   failing, an upload failing, an artifact failing digest verification, the
   connection dying) marks the row FAILED (`error_code: dispatch_error`)
   before re-raising, so nothing is left stuck DISPATCHING/STAGING/RUNNING
   forever - this single-slot MVP has no separate loop that would otherwise
   retry and eventually notice.

**The submit answer is checked** (`src/features/remote_execution/submit.py`,
`submit_checked`). `accepted` (202) and `duplicate` (200) mean the worker has the job.
`rejected` and `expired` (200) are passed on: the worker journaled a `rejected` event with the
structured reason, so no assets are uploaded and the event stream reports it. Everything else fails
the generation with a plain reason and frees the backend's slot: a body that is not JSON or not an
object, an HTTP 200 whose body has no usable `outcome`, an answer for a different `execution_id`, 409
`digest_conflict`, any other status than 200/202. A submit is retried (3 attempts, 0.5 s then 1 s
apart) only for a connection failure or timeout, HTTP 5xx, a gateway error page or 429 `busy`; that is
safe because the worker keys every submit on `execution_id` and answers a repeat with `duplicate`
(or 409 for a different digest). When the attempts run out the failure says the job "may or may not
have reached" the worker. A job that never reports back is bounded: the worker acknowledged the submit
but sent no event for `first_event_timeout_seconds` (120), or went silent for
`event_idle_timeout_seconds` (900) once events were flowing (`RemoteExecutionPolicy`). Rule: the
generation is failed (`backend_unreachable`), a cancel is sent to the worker, and it is never
re-routed, because the worker may already be running it.

**`cancel_generation`** calls `POST .../cancel` and, on `"accepted"`, also
moves the row PENDING-adjacent state to `CANCELLING` itself
(`RemoteExecutionRepository.apply_state`) - required because the state
machine only allows a worker's eventual `cancelled` event to land the row
*from* `CANCELLING`, never straight from `RUNNING`/`STAGING`/`DISPATCHING`
(`src/features/remote_execution/records.py`'s `LEGAL_TRANSITIONS`). One
consequence: the worker keeps emitting its own ordinary progress events right
up until it notices the cancel, so one of those can legitimately be
journaled *after* core has already moved the row to `CANCELLING`.
`apply_job_event` treats that as a stale, dropped state implication (logged,
not raised) rather than an `IllegalStateTransition` - the event is still
persisted, only the (now-superseded) state transition is skipped.

**Models.** `RemoteNativeBackend` builds a real `ModelBundleManifestV1`
(`src/features/remote_execution/model_bundle_builder.py`, `build_model_bundle`)
from the processed pipeline's own model references before dispatch: it walks
every pipe's `config` for the `{"file_path": ..., "name": ...}` shape every
model-picker field writes (diffusion model, text encoder, VAE, LoRA stack,
...), resolves each file against the models feature's own index
(`ModelRepository.get_by_file_path`), and turns it into one
`ModelBundleEntryV1` - `logical_id`/`role` from the model's own identity
(`model_type/filename`, the same identity `get_by_identity` matches models by
across backends), `relative_path` from `MODEL_TYPE_TO_DIRECTORY`, and
`digest`/`size_bytes` from the model's already-recorded `sha256`/`file_size`.
Identical files referenced from more than one pipe collapse to one entry;
entries are sorted by `logical_id` before the bundle digest is computed, so
the same pipeline always produces the same manifest bytes.

**Digests are never computed at dispatch time.** A model with no recorded
digest (never indexed, or an HF-layout directory model - digesting a
directory model isn't implemented, since it needs per-shard entries rather
than a single file digest) fails the dispatch immediately with an actionable
`ModelBundleResolutionError` naming the file and telling the operator to
re-index it, rather than hashing a multi-gigabyte checkpoint on the hot
dispatch path or silently shipping a bundle nothing can verify.

**A worker gets the models a generation needs by itself.** Before
`POST /v1/executions`, `RemoteNativeBackend._dispatch` checks worker inventory
- `model_bundle_staging.find_unstaged_entries` posts the bundle manifest to
`POST /v1/models/inventory` and returns whatever the worker reports missing or
mismatched. When something is missing and the system setting
`remote.auto_fetch_models` is on (the default), `RemoteModelStager`
(`src/features/remote_execution/model_stager.py`) gets each missing file onto
the worker, and the generation shows "Getting models onto the remote GPU" until
they have all arrived. For every file it first asks the worker to download it
from its original source: the model's recorded provider URL is handed to the
Downloads queue with the worker as destination, so the worker pulls it at
data-centre speed (`POST /v1/models/fetch`, `src/features/downloads/worker.py`)
and checks it against the local digest. When the model has no recorded source
(a hand-copied file), or the fetch fails or arrives with a different digest,
the local file is pushed instead (`stage_model_bundle`, streamed to
`POST /v1/models/{bundle_id}/{logical_id}`). Several generations needing the
same file on the same worker share one transfer, and a download already
running for that file in Downloads is joined rather than repeated. Transfers
started this way are registered with `RemotePushTracker`, so a rented pod that
is receiving models is never stopped as idle. Cancelling a generation that is
waiting for models stops the waiting at once; the transfer carries on for
other jobs. A file is never transferred twice at the same time, whichever
workers need it: a second worker waits for the running transfer (or Downloads
entry) of that file, then checks its own inventory again, so workers sharing one
storage volume end up with one transfer and workers with separate volumes
transfer one after the other. If the download is cancelled in Downloads, the
local file is not pushed in its place and the generation fails saying so; a
download that is paused, or makes no progress for 15 minutes, is given up on
(the Downloads entry is left alone) and the local file is pushed instead, as
after any other failed fetch. When the push fails too, the generation's error
names both reasons. A model with a source URL but no recorded digest and no
local file is not counted as obtainable. If a file cannot be obtained either way, the generation fails
(`error_code="models_not_staged"`, no submit) naming the filenames and
pointing at Admin -> Backends -> `<name>` -> Models, where the admin can still
push by hand (`src/features/remote_execution/ops.py`,
`POST /api/admin/remote-models/{backend_id}/push`). With
`remote.auto_fetch_models` off, nothing is fetched or pushed at dispatch and a
missing model fails immediately as before.

Routing follows the same rule: a remote worker that lacks a selected model but
can obtain it (the setting is on, and each missing model has a recorded source
with a recorded hash and size, or a local file) stays eligible in `ModelAvailability`, marked as needing models.
Among otherwise equally loaded backends the ones that already hold everything
are preferred, so the fetching worker takes the job only when the others are
busier. A pipeline referencing
an HF-layout directory model still cannot dispatch (see below) -
`build_model_bundle`/`resolve_bundle_entry` refuse it before a manifest is
ever built, and `RemoteNativeBackend` turns that refusal into a failed
generation. The user sees only the safe `generation_error` message; the
refusal naming the preset and the offending model file is kept as the
generation's failure detail, readable by administrators at
`GET /api/generations/{id}/failure`.

**"Where do I put models on a worker?"** is answered by the sync view itself:
`GET /api/admin/remote-models/{backend_id}` returns `depot_dir` (the worker's
resolved `POTIONUI_WORKER_MODEL_DIR`) and `layout` (`MODEL_TYPE_TO_DIRECTORY`)
alongside `models`, and each row's `relative_path` is that model's exact
`<depot_dir>/<layout[model_type]>/<filename>` - Admin -> Backends ->
`<name>` -> Models shows this per file, so an admin copying a checkpoint onto
rented compute by hand (scp, a mounted volume) knows precisely where it has
to land. On RunPod, a provisioned network volume is mounted at that same
default root (`/models`), so files placed on the volume are found without
any extra configuration.

A pipe's config still carries the *dispatching host's* absolute path
verbatim (`package_assembly`'s "model paths stay verbatim" design) - staging
does not rewrite it. It is `remap_model_paths` (worker-side,
`src/features/remote_execution/worker/path_remap.py`), run by
`WorkerCoordinator._run` immediately before execution, that resolves each
`file_path` to its depot location by matching the model bundle's entries on
filename, so the pipe actually reads the just-staged depot copy, never the
unreachable original path.

### Transport (`src/features/remote_execution/transport.py`)

`WorkerTransport` wraps `httpx.AsyncClient` per call (mirrors
`ComfyUIBackend`'s per-call `aiohttp.ClientSession`), one method per worker
route, translating HTTP outcomes into typed results
(`SubmitResponse`/`WorkerInfoV1`/`JobEventV1`) or one of three exceptions
(`WorkerUnreachableError`, `WorkerProtocolError`,
`ArtifactVerificationError`). Accepts an optional `transport=` override
(`httpx.AsyncBaseTransport`) purely for tests - real usage never sets it.
Note for anyone testing against it: `httpx.ASGITransport` fully drains an ASGI
response before handing bytes back to the client rather than truly streaming
it as the app produces it, so a genuinely still-in-flight SSE connection
can't be exercised through it the way a real socket allows - tests that need
that either target a pipe that finishes quickly (the response completes and
the whole buffered history is delivered at once) or a cancel-aware pipe that
notices promptly. That draining is not perfectly reliable for a very fast,
fully-synchronous burst of events (observed under `ASGITransport` specifically:
the response can close one event short of the worker's actual terminal event) -
`RemoteNativeBackend._consume_events` treats a stream that closes without ever
delivering a terminal event as a dropped connection, not a finished execution,
and reconnects with `GET .../events?after=<last cursor seen>` (bounded retries)
rather than leaving the row stuck non-terminal. This is a real production
concern too, not just a test artifact - the same thing can happen to a real
SSE connection over a flaky link to rented compute.

### Reconciliation

`src/features/remote_execution/reconciler.py` (`RemoteExecutionReconciler`)
makes the `remote_executions` table honest again after a restart:
`requeue_expired_leases` + `expire_overdue` + `fail_exhausted` (pure
repository sweeps, no network), then a bounded, best-effort resume of the
event stream for any row still non-terminal whose `backend_id` resolves to a
`native.remote` config - each row gets `event_pull_timeout_seconds`
(default 5s) via `asyncio.wait_for`; an unreachable or slow worker is counted
and logged, never allowed to block the sweep or (see below) app startup.
Deliberately does **not** re-wire an `emit` callback into a resumed row: the
generation-side WebSocket bridge that owned one lived in the process that
died, and nothing here can hand a resumed output to it - this only keeps the
row and its persisted event history correct. A generation left non-terminal
by the restart is reconciled the same way a local one is
(`GenerationRepository.reconcile_interrupted_generations`, called alongside
this), not resurrected here.

Wired at `src/bootstrap/app.py`'s lifespan startup, right after the existing
`reconcile_interrupted_generations()` call, wrapped in its own try/except so
a reconciliation failure never prevents the app from starting.

### Known gaps

- **An admin push does not survive a worker restart mid-upload.**
  `ModelDepot` keeps a registered bundle manifest (`bundle_id -> entries`) in
  process memory only - if the worker restarts between an inventory call and
  the staging uploads that follow it, that in-flight push's uploads 404
  ("no such model entry ... call /v1/models/inventory with this bundle
  first"). Already-staged files on disk are untouched (digest sidecars
  persist); the fix is re-running the push from Admin -> Backends ->
  `<name>` -> Models, which re-registers via a fresh inventory call and
  resumes correctly (an entry already `present` is never re-sent).
- **Ephemeral/serverless compute defeats the depot's whole premise.** Staging
  is a real optimization only because a worker's depot persists across
  dispatches (an entry already `present` is never re-sent). A worker whose
  disk doesn't survive between invocations (a serverless/per-job container)
  would re-stage its full model set on every single dispatch - staging would
  still be correct, just no better than re-uploading from scratch each time.
- **HF-layout directory models are not bundled.** `build_model_bundle`
  refuses to build an entry for a directory-layout model (`Model.is_directory`)
  rather than emit a wrong one - a pipeline that references one cannot
  dispatch to `native.remote` today.
- **Reconciliation resume fidelity.** A resumed row's persisted event history
  is correct, but no live output is re-emitted to any UI - by design (see
  above), but worth knowing if a "what happened while I was down" view is
  ever built on top of this.
- **`list_models`/model listing** is not implemented for `native.remote`
  (`supports_model_listing()` stays at `BaseBackend`'s default `False`) -
  model availability routing does not yet consider a remote worker's models.

## Liveness

Provisioned compute (a `native.remote` backend filled in through a
`ComputeProvisioner` plugin) is kept honest by two things, both generic across
providers:

- **Bring-up feedback.** `POST /api/admin/provisioning` returns at once with the
  row in `provisioning`; the provisioner runs in a background task and reports
  each phase it can see (`preparing`, `creating`, `starting`, `waiting_worker`,
  `ready`). Every report lands on the row's `progress` timeline and goes out
  on `/ws/admin` as `{"type": "compute_status", "row": {...}}` — the whole row,
  every time. The Infrastructure tab renders the timeline live; a failure lands
  as `failed` with the provider's message, and can be provisioned again or
  terminated. Terminating deletes the row, so it is announced once as
  `{"type": "compute_removed", "row_id": "...", "backend_id": "..."}`; open
  pages drop the card and the backend returns to "Not configured".
- **Heartbeat.** `ComputeStatusMonitor` (started in the app lifespan) asks each
  provisioner for `status(handle)` every `provisioning.status_interval_seconds`
  (settings table; default 15, minimum 5). A pod paused or deleted in the
  provider's own console shows up within one interval as `stopped`/`missing`,
  its backend is disabled so no generation routes to it, and every open admin
  page gets the `compute_status` push. When the pod comes back the row returns
  to `running` but the backend stays disabled — the tab offers "Enable
  backend" rather than guessing. `GET /api/admin/provisioning/{row_id}` runs
  the same reconcile on demand. A row left in `provisioning` by a server
  restart is marked `failed` on the first tick, since nothing will finish it.
- **Start again.** A `stopped` (or `unreachable`/`unknown`) row has a "Start"
  action: `POST /api/admin/provisioning/{row_id}/start` sets it to `starting`
  and runs the provisioner's `start(handle)` in the background with the same
  live timeline (`starting`, `waiting_worker`, `ready`). When the worker
  answers, the backend gets the (possibly new) connection details and is
  enabled — this is an explicit operator start, so unlike the heartbeat it
  does re-enable. A failure lands as `failed` with the provider's message and
  the backend stays disabled.

State vocabulary: `provisioning | starting | running | stopped | missing |
unreachable | paused | failed | unknown` — see the "Contributing a compute provisioner"
section of `docs/plugin-api.md` for what a provisioner returns and when.

## Interruptible rentals

A provider whose machines can be rented at a bid (Vast.ai's interruptible
instances) reports two generic values on the row: `rental_type`
(`"interruptible"`) and `bid_price` (USD per hour). Both come from the
provisioner (`ProvisionResult.values`, merged onto the row's stored values) and
show in the row JSON and on the Infrastructure tab as "Interruptible · bid
$0.25/hr".

- **Paused.** When the provider takes the machine away for a higher bid but
  keeps it and its disk, `status()` returns `paused` instead of `unreachable`.
  The heartbeat never terminates or idle-stops a paused row; it disables the
  linked backend so no generation routes to it, and the tab says "Paused –
  outbid. Resumes automatically when your bid has priority again; storage
  still bills." When the provider resumes the machine the row returns to
  `running` on its own and the backend is enabled again (the one case where the
  heartbeat re-enables). A paused row cannot be started; raise the bid instead.
  A generation running when the machine is taken fails like any other lost
  worker ("Remote worker unreachable"); the error does not yet say the machine
  was outbid.
- **Change bid.** A provisioner that sets `supports_bid_change = True` and
  implements `change_bid(handle, price)` gets
  `POST /api/admin/provisioning/{row_id}/bid` with `{"price": 0.4}`, which the
  tab exposes as "Change bid" for interruptible rows. The provisioner returns
  the values to merge (`{"bid_price": 0.4}`). A provider without it gets a 409
  `bid_not_supported`.

## Renting more than one GPU

Rented compute is not limited to one pod. Each pod belongs to its own
`native.remote` backend, so you can have as many as you like at once; the only
rule is that every pod's name must differ from every other backend's and pod's
name. A name already in use is refused with `409`.

- **Rent GPU in one step.** `POST /api/admin/provisioning/rent` takes a
  provider id, the provider's form values and an optional name. It creates the
  backend, links it to the rented compute and starts the bring-up in the
  background, so there is no separate "add a backend, then provision it" stage.
  With no name the provider's label is used, numbered ("RunPod 2") when taken.
  The backend is created disabled and is enabled once the worker answers.
- **The Rent GPU dialog.** The dialog is two panes. The left pane is the decision: a
  provider switch, filters (minimum VRAM, in stock only, and whatever filters the
  provider declares, such as a region), the provider's offer table with price and
  availability per GPU, then storage, model packages and a collapsed Advanced section.
  The right pane, "Your rental", shows the running price per hour and per day, the
  chosen location and storage, what keeps billing while the machine is stopped and
  the optional name. A provider without an offer table keeps the plain list of
  fields. An out-of-stock GPU stays selectable: choosing it turns on "Keep trying"
  below and the button reads "Rent when available". See "Offer tables" in
  `docs/plugin-api.md` for how a provider describes its offers.
- **Rent another on the same storage.** `POST /api/admin/provisioning/{row_id}/clone`
  rents a second pod with the same options as an existing one. The provider may
  adjust them: the RunPod provider attaches the first pod's existing network
  volume instead of creating a new one, so both pods see the same models. Only
  compute that still exists at the provider can be copied, otherwise the call
  answers `409`. An optional name is accepted; otherwise one is derived
  ("RunPod 2", "RunPod 3").
- **Keep trying until a GPU is free.** When a rent fails because the provider has
  no capacity for the chosen GPU, the rent form's "Keep trying until a GPU is
  available" option makes core try again every N seconds (at least 10, 30 by
  default) until it succeeds, a different error occurs, the "give up after"
  minutes pass (60 by default, `0` for never) or you terminate the pending row.
  Nothing is billed while waiting, and the progress shows the attempt count. The
  waiting lives in the running app only: restarting it ends the wait and the
  row fails.
- **Pod status and controls on the Backends list.** Each rented pod's state
  (`running`, `stopped`, `starting`, ...) and its Start, Stop and Terminate
  actions are shown against its backend on Admin -> Backends, with the same live
  `compute_status` updates as the Infrastructure tab.
- **Idle auto-stop.** The system setting `provisioning.idle_stop_minutes` stops a
  running pod once its backend has had no queued or running generation for that
  many minutes. It is `0` (off) by default. The stop is the normal Stop action,
  so the backend is disabled and the volume is kept. A model transfer to the pod
  counts as work: a pod that is receiving models is never stopped as idle.
  A single rental can override the setting: `idle_stop_minutes` on
  `POST /api/admin/provisioning/rent` and `POST /api/admin/provisioning` sets it at
  rent time, and `PUT /api/admin/provisioning/{row_id}/idle-stop` with
  `{"idle_stop_minutes": 15}` changes it later (`0` never stops this rental, `null`
  goes back to the system setting). While a rental is idle the row carries
  `idle_since` and `idle_stop_at`, which the Infrastructure tab shows as a live
  countdown.
- **Cost, uptime and spend.** A provider may report the rate it bills. A row carries
  `price_per_hour` (while the resource runs), `stopped_price_per_hour` (what keeps
  billing while it is stopped or paused, usually storage), `started_at`,
  `billing_rate` (what the row bills right now), `billed_since` and `accrued_cost`.
  Every one of them is `null` when the provider reported nothing, and the pages hide
  what is `null`. Core accrues the cost itself: each status update charges the time
  since the last one at the rate of the state the row was in, so a stopped row
  accrues only its storage rate and a failed row that never got a machine accrues
  nothing. The same amounts are added to a small per-day ledger that outlives the
  rows, so `GET /api/admin/provisioning/spend` can answer
  `{"today": 1.25, "month": 12.5, "currency": "USD"}` even after a rental was
  terminated (days follow the server's local time). The Backends list shows a Cost
  column and a Rented / Billing now / Today / This month strip from these fields.
  The accrued figure is an estimate from the provider-reported rate: it does not
  include a network volume's storage while the pod runs.
- **Model download progress.** While a rent's model packages are fetched onto the
  worker the row carries `package_progress`, replaced whole and broadcast on every
  change: `{total, finished, failed, downloaded_bytes, total_bytes,
  speed_bytes_per_sec, complete, files: [{name, state, downloaded_bytes, total_bytes,
  speed_bytes_per_sec}]}` with `state` one of `pending`, `active`, `done`, `failed`.
  The Infrastructure tab turns it into the step list and per-file bars.
- **Remote GPUs fetch their own models.** The system setting
  `remote.auto_fetch_models` (on by default) lets a generation get the models a
  worker is missing onto it, instead of failing; see "A worker gets the models a
  generation needs by itself" above. Turn it off to keep model sync purely
  admin-driven.

## Model packages

A model package is a named list of things a rented GPU should already have when
you start using it, so the first generation does not wait for downloads.
Packages are defined in the admin area and picked when renting; they are stored
in the `model_packages` table (`src/features/model_packages/`).

An item is one of:

- `{"kind": "mode", "preset_id": "...", "modes": ["...", "..."]}` - every file
  those modes of one preset need (at least one mode, each must exist on the
  preset). The modes are expanded together through the same mode planner the
  install recipes use, targeting the rented worker, so the file variant (fp8,
  bf16, ...) is the one that fits that GPU, files the worker already holds are
  left out, and files the modes share (the diffusion model, VAE, text encoder)
  are downloaded once. A package holds one such item per preset: saving two
  items for the same preset merges their modes. The older single-`mode` form is
  still accepted on input and in stored packages, and is always returned as
  `modes`.
- `{"kind": "model", "model_id": "...", "url": "https://..."}` - one model from
  this installation's library, fetched from its recorded source. With the
  optional `url` the worker downloads that library model's file from your link
  instead (the file name and type still come from the library entry).
- `{"kind": "link", "url": "https://...", "model_type": "vae", "filename": "...",
  "sha256": "..."}` - a file that is not in the library, such as a custom VAE.
  `url` must be `http` or `https`. `model_type` is one of the model types the
  library knows (`GET /api/models/types`) and decides which model folder on the
  worker the file goes into. `filename` is optional and must be a bare name with
  no folders; when it is empty the name is found when the package is fetched,
  the way the Downloads queue finds it: from the link itself (a name in the path
  or in a `response-content-disposition` query), else from the provider that owns
  the link (CivitAI, Hugging Face), else from the `Content-Disposition` header
  the server answers with. If none of those yields a name the file is reported
  as not fetched and asks for a file name. `sha256` is optional, 64 hex digits;
  when given the worker checks the download against it.

Links to a provider (CivitAI, Hugging Face) are resolved with the provider keys
set in Administration -> Plugins, and the worker only ever receives a URL with no
credential in it. A gated or private file with no valid key is reported as a
warning line that names where to add the key. A link that names the same type and
file name as a file a preset needs replaces it; two links to the same file are
downloaded once. A link whose file is already on the worker is not downloaded again; when the link
gives a sha256 and the worker reports one for that file, a different digest downloads it afresh.

Admin API (admin only; responses use the usual `{success, data}` envelope):

- `GET /api/admin/model-packages` returns `{"packages": [...]}`. Each package also carries its
  sizes: `size_bytes` (the largest of the GPU classes below, `null` when nothing in it has a
  known size), `files`, `complete` (false when some file's size is unknown, so `size_bytes` is a
  lower bound), `by_gpu` (the same three numbers per GPU class, keyed by VRAM in GB) and
  `item_sizes`, one entry per item in `items` order. Create and update responses do not carry sizes.
- `GET /api/admin/model-packages/{id}/summary` returns the same size fields plus `used_by`, the
  rented compute rows that picked the package (`id`, `backend_id`, `profile_name`, `status`).
- `POST /api/admin/model-packages` and `PUT /api/admin/model-packages/{id}` take
  `{name, description?, items}` and return the package
  `{id, name, description, items, created_at, updated_at}`. A name already in
  use, a preset or mode that does not exist, a model that does not exist, a link
  that is not `http(s)`, an unknown model type, a file name with folders in it or
  a malformed SHA-256 is refused with `422` and a message saying which.
- `DELETE /api/admin/model-packages/{id}` answers `204`.

Sizes are estimates. A library model uses its recorded file size. A preset's files are sized by
the same variant choice the fetcher makes, evaluated for a 24 GB and a 48 GB GPU, so a smaller
GPU shows the lighter weights; files shared by several modes or items count once. A link is
sized by a `HEAD` request for its `Content-Length`, cached for an hour (a failed lookup is
retried after a minute); a link that does not report a length is unknown. The admin page shows
download time at 200 Mbps and 1 Gbps from these sizes, not from a measured speed.

Renting takes an optional `package_ids` list (`POST /api/admin/provisioning/rent`
and `POST /api/admin/provisioning`); a request without it behaves as before. The
ids are stored on the provisioned-compute row and returned as `package_ids` on
it. Once the worker answers its handshake, core fetches the packages in the
background: the row is already `running` and the backend already enabled, so a
generation may start meanwhile. The files are downloaded by the worker itself
(the Downloads queue with the worker as destination, see above), at most as many
at a time as Downloads allows, and a generation that needs a file still being
downloaded joins that download instead of starting another. A file with no
download link the worker can use is sent from this machine when a copy exists
here. This happens whether or not `remote.auto_fetch_models` is on, since you
asked for it explicitly. The pod counts as busy while packages are being fetched,
so idle auto-stop does not stop it.

Progress appears on the compute row's timeline under the `model_packages` stage
("Fetching model packages: 3 of 8 files"), ending with a summary line. A file or
item that cannot be fetched (a missing API key for a gated source, no link, a
deleted package or preset) is a warning line naming it; it never fails the rent.
Cloning a pod gives the clone the same packages, and starting a stopped pod runs
them again - a no-op on a persistent volume, and the way a fresh disk gets its
models back.
