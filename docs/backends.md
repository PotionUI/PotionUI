---
category: Presets / Models
category_order: 70
order: 25
---

# Backends and Engines

PotionUI runs a generation by handing a processed pipeline to a **backend**. Which backend it picks
is decided by the preset. This document explains the two concepts that decision rests on, how an
admin configures backends, and how a plugin contributes a new one.

This is the authoritative reference for the subsystem. Where a detail depends on a source file, that
file is named so you can double-check.

The same rule governs [providers](providers.md): core names no marketplace, and each
provider owns its own credentials.

## Engine vs backend

These two words used to be conflated. They are now strictly separate.

- An **engine** is a *protocol* — the language a pipeline speaks. `native` means the pipes are
  in-process diffusers code from `src/pipelines/pipes/`. `comfyui` means the pipeline is a ComfyUI workflow
  that gets submitted to a ComfyUI server. A preset declares its engine, because a preset's pipes
  are engine-specific: a preset built on the `comfyui` pipe can only ever speak ComfyUI; one built
  on `generator/sdxl` can only ever speak diffusers. You cannot run one on the other.

- A **backend** is a configured *instance* of an engine. An admin creates it. It carries the
  connection details (host, port, api key), plus `enabled`, `priority`, and `is_default`.

The join between them is a single field comparison: `preset.engine == backend.engine`.

| Backend (an instance) | Engine (its protocol) | Where it runs |
|---|---|---|
| Local GPU | `native` | in-process, this Python process |
| ComfyUI Desktop | `comfyui` | `127.0.0.1:8188` |
| ComfyUI RunPod | `comfyui` | a pod's public host |

The last two rows are the point. Both are the *same engine* — the same wire protocol, the same
pipes, the same workflow JSON. They differ only in where the socket points. That is a backend
concern, not an engine concern.

### Where a rented or remote GPU fits

"RunPod" is a hosting provider and "Remote HTTP" is a transport; neither is an engine, and neither is a
backend type. A GPU on another machine is reached one of two ways:

- Run a **Remote Native worker** there and add a `native.remote` backend that points at it (see
  [Remote Native](remote-native.md); renting several GPUs, idle auto-stop and automatic model fetching
  are covered under "Renting more than one GPU" there). The preset stays `engine: native`; the worker runs the same pipes.
  The `runpod-provider` plugin can provision such a worker for you, through RunPod's REST API v2.
- Run ComfyUI there and add a `comfyui` backend whose `host` points at it. Any preset that declares
  `engine: comfyui` runs there unmodified.

Engine is an **open string set**, not a closed enum. `native` is built in; `comfyui` is contributed
by the `comfyui-backend` marketplace plugin; anything else arrives the same way (see
"Contributing an engine from a plugin"). Disabling a plugin removes its engine, and with it every
preset that declares that engine.

## The backend object

A backend, as it appears in the database and over REST:

```json
{
  "id": "comfyui-1",
  "name": "ComfyUI Desktop",
  "engine": "comfyui",
  "enabled": true,
  "is_default": true,
  "priority": 1,
  "timeout_seconds": 300,
  "host": "127.0.0.1",
  "port": 8188,
  "secure": false,
  "api_key": null,
  "client_id": null
}
```

`id`, `name`, `engine`, `enabled`, `priority`, `timeout_seconds` are the base fields
(`BaseBackendConfig` in `src/features/backends/backend_config.py`). Everything from `host` down is
ComfyUI-specific and comes from that plugin's config subclass.

A `native` backend has no connection fields — it *is* this process — but it does carry
`device`, `dtype`, `gpu_max_vram`, and `text_encoder_placement`.

### Defaults are hardware-derived, not hardcoded

`device`, `dtype`, and `gpu_max_vram` used to default to `cuda`/`float16`/`8` unconditionally — a
GPU-less host silently got a `cuda` config that only failed once a generation was attempted, and a
90GB-class card was capped at 8GB. `NativeBackendConfig` (`src/features/backends/backend_config.py`)
now derives these via `detect_native_hardware_defaults()`
(`src/features/backends/native_hardware.py`), which probes the host once per process (no
allocation): no CUDA device → `cpu`/`float32`; CUDA present → `cuda`, `bfloat16` on Ampere-or-newer
(SM80+, else `float16`), and `gpu_max_vram` = total VRAM minus the same reserve the native engine
already keeps free at inference time (`minimum_inference_memory_gb()`). An explicit admin-set value
in a backend's persisted config always wins — the hardware probe only fills in what's missing, so the
example `"default": "cuda"` below is illustrative, not a guaranteed constant across hosts.

### Why GPU settings live on the native backend

These three used to be global `SYSTEM` settings. They never were global: only `content/presets/marketplace/**`
pipelines and `GpuMonitor`'s budget ever read them, and no ComfyUI preset could — a ComfyUI server
picks its own device and manages its own VRAM. They configure *one engine*, so they belong to that
engine's backend. (`file_storage_directory` genuinely is global — both engines write files to this
host — and stays a setting. `attention_mechanism` was dead and was deleted.)

`NativeBackend.prepare_pipes` injects them into every pipe's config as `device`, `dtype`, and
`vram_limit_gb`, exactly as `ComfyUIBackend.prepare_pipes` injects `host`/`port`. Both answer the
same question: how should this engine instance be driven? Injection uses `setdefault`, so a preset
that pins `device` on a particular pipe still wins.

`GpuMonitor` remains a host-level service and holds no budget of its own. The backend that owns the
GPU calls `set_vram_cap_gb()` before each run, so services that consult the GPU manager directly
(`MemoryAdvisor`, `ModelLifecycle`) see the same cap the pipes do. This is a **model-loading and
placement planning budget** — it steers load-time decisions like offload tier and fp8-quantize —
not an OS-enforced process VRAM quota, and reaching it is not a measured guarantee that a given
generation will fit. `effective_vram_budget_gb()` (`src/platform/runtime/gpu.py`) composes it as the
**stricter** of the backend's configured cap and an explicit `vram_limit_gb` argument (e.g. a
preset's pipe-level hint), then bounds that by available hardware: a pipe hint can lower the budget
below the backend's configured maximum, but can never raise it above that maximum, regardless of
which of the two is supplied first. `None` on either source means "no cap from that source"; a cap
`<= 0` is invalid configuration and is ignored (logged), never read as "unlimited" or as a
larger budget. With both absent, only available hardware bounds the budget.

Current native-v2 boundary: the cap reaches model loaders and can influence FP8/load decisions,
but the standard flow generator does not yet pass it into `NativeGenerator`. Runtime placement for
those generators therefore falls back to physical device total memory; `gpu_max_vram` is not yet a
hard native-v2 runtime cap. See [Model Inference Path](/admin?tab=docs&doc=dev/model-inference-path).

### Text encoder placement

`text_encoder_placement` (`auto` | `gpu` | `stream`, default `auto`) decides how the native engine
puts the text encoder on the GPU for the prompt encode. `auto` moves it whole when it fits and, when
it does not, keeps as much of it on the GPU as fits and streams the rest per forward from pinned RAM,
the way an oversized DiT is already placed; `gpu` always moves it whole (the behaviour before this
option); `stream` always streams. The text encoder is placed by the engine itself, not by a pipe, so
`NativeBackend.prepare_pipes` hands the mode to the engine before each run
(`configure_text_encoder_placement`), next to `set_vram_cap_gb()`, rather than as a pipe config key.
It also passes `gpu_max_vram`, which only caps the resident share of an encoder that is already
being streamed: it never decides whether the encoder fits. The option is part of
`GET /api/backends/{id}` and is changed with `PUT /api/backends/{id}` like any other field (an
unknown value is a `400 backend_validation_failed`); a config saved before the option existed loads
as `auto`. Only the in-process `native.local` driver carries it. The formula, the decision and the
limits are in [Native Engine → Memory tiers & low-VRAM](/admin?tab=docs&doc=dev/native-engine).

Consequence: with more than one GPU, `device` is per-backend rather than per-installation. The
native engine is a singleton today, so that is latent, not useful — but it is the right shape.

`is_default` is scoped **per engine**: at most one default `native` backend and at most one default
`comfyui` backend, not one default overall. It is **only** mutated through
`POST /api/backends/{id}/set-default` — a plain `PUT /api/backends/{id}` cannot flip it, because
clearing the flag on the backend's siblings has to happen in the same transaction.

A backend runs one generation at a time unless its class says otherwise. The queue asks each
backend for `max_concurrent_runs` (default `1`) and dispatches up to that many generations onto it
at once; the rest wait in the usual queue order. A cloud backend returns its `max_parallel` setting
(default 4, 1 to 32). Native, remote-native and ComfyUI backends keep a single slot.
`max_concurrent_generations` is not a setting; do not reintroduce it.

## Drivers and the `cloud` engine

An engine can have more than one **driver**: an implementation of the engine's protocol, registered
under a key. A backend stores its `driver`, and instantiation is driver-scoped. `native` has two
(`native.local`, the always-present singleton, and `native.remote`); an engine that registered
once (`comfyui`) has exactly one driver, itself. A config class defaults `driver` to its engine name
when the field is blank, and `BaseBackendConfig.effective_driver` returns that resolved value: use it
wherever code needs "the driver this backend uses" instead of repeating the fallback.

The `cloud` engine is the extreme case. It speaks to a hosted provider over HTTPS, and every provider
is one driver of the same engine: `cloud.<provider key>`. A plugin registers a driver with
`register_cloud_provider` (see [Cloud Models](cloud-models.md)), and `GET /api/backends/engines` then
lists it as a creatable driver with the provider's config fields. What differs from the other engines:

- **The join is engine plus driver.** A cloud preset declares `driver: cloud.acme` next to
  `engine: cloud`. The [`PresetDriver` routing rule](generation-routing.md) keeps only backends of
  that driver, and the model picker lists only that driver's models. Presets of other engines may
  declare a `driver` too; one that does not is unaffected.
- **Nothing runs on this host.** A cloud backend reports `execution_device: "remote"`, never claims a
  GPU or VRAM, and a host with no GPU is a first-class cloud host.
- **Parallel jobs are a real setting.** A cloud backend returns its `max_parallel` (default 4, 1 to 32)
  from `max_concurrent_runs`, so that many generations run at once on it; `timeout_seconds` (default
  1800) is enforced as the job's deadline.
- **Its models come from a catalog.** `list_models()` returns the *enabled* catalog entries as model
  type `cloud`, and the backend is authoritative about them: once a cloud backend exists, a model it
  does not list is unavailable rather than "not indexed yet", so disabling the last model empties the
  picker instead of showing everything. Health is the provider's own `check()`, cached for a minute.
- **The Catalog tab.** In **Admin → Backends**, a backend of the `cloud` engine has a **Catalog** tab
  to refresh the provider's model list, filter it, enable or disable models and see prices (admin-only),
  plus the provider's data notice. See [Cloud Models](cloud-models.md#the-catalog-tab).

## Declaring the engine on a preset

`preset.yml` carries a scalar `engine:` field:

```yaml
schema: 1
id: "01K0W24A3RADXXABH16YQ7KF00"
name: "[Native/QwenImage] T2I"
version: "1.0.0"
category: "image"
engine: "native"
modes:
  - txt2img
```

It replaces the old list-valued `supported_backends:`. A preset has exactly one engine — the list
was always a lie, because a preset's pipe list cannot be executed by two different protocols. There
is no backward compatibility with `supported_backends:`; a preset that still uses it fails manifest
validation.

`engine` is a required, non-empty string in the manifest (`PresetManifest` in
`src/features/presets/schema.py`). `PresetTemplate.engine` (`src/features/presets/templates.py`) defaults to `"native"`
when unset, and `PresetInfo.engine` (`src/features/presets/dto.py`) exposes it over the preset API.

### The linter checks the engine against the pipes

The engine must agree with the pipes in `modes/<mode>/pipeline.yml`. `engine: comfyui` means the
pipeline drives the `comfyui` pipe (registered by the `comfyui-backend` plugin); `engine: native`
means it drives pipes from `src/pipelines/pipes/` such as `checkpoint_loader/sdxl`, `generator/sdxl`,
`model_loader/qwen_image`.

`PresetLinter._lint_engine_matches_pipes` (`src/features/presets/linter.py`) enforces the half of that
rule which is structurally detectable, since `comfyui` is the one engine identifiable from the
pipeline alone — it is the only one that requires a pipe literally named `comfyui`. Two errors:

- `engine: comfyui` but no mode's `pipeline.yml` declares a `comfyui` pipe.
- a `comfyui` pipe is present but the preset declares some other engine.

A plugin engine whose pipes are named arbitrarily cannot be checked this way; for those, the engine
declaration is on the author.

```bash
python scripts/preset_lint.py content/plugins/marketplace/comfyui-backend/presets/QwenImage
```

The same check is exposed at `GET /api/developer/presets/lint`. See
[Preset Authoring Guide](presets.md) for everything else in `preset.yml`.

### The directory name is convention only

Presets live under `content/presets/marketplace/<Model>/<variant>/` (shipped, tracked) or
`content/presets/local/<Model>/<variant>/` (yours, `.gitignored`) — e.g. `content/presets/marketplace/SDXL/`.
**Nothing parses the directory at all.** The loader reads `engine:` out of `preset.yml` and ignores
where the preset lives — a preset under `content/presets/marketplace/` that declares `engine: comfyui` will
happily run on ComfyUI. A plugin's own `presets:` root (e.g. `comfyui-backend`'s) works the same way.

## Configuring backends (admin)

Admin → **Backends** (`frontend/src/routes/admin/components/BackendsTab.svelte`). Backends are
grouped by engine. For each one you set:

- **enabled** — a disabled backend is never a selection candidate and is not even instantiated.
- **priority** — an integer; higher wins. Only consulted when no default is set for the engine.
- **default** — the preferred backend for its engine. `POST /api/backends/{id}/set-default` makes a
  backend the default for its engine, clearing the flag on its siblings.
- **timeout_seconds** — per-generation request timeout.
- **scheduling_policy** / **scheduling_max_consecutive_same_model** — FIFO or fair dispatch order
  among this backend's own queued work; see [Scheduling policy](#scheduling-policy) below.
- connection fields, if the engine has any.
- for a `native` backend (local or a remote native worker), the engine switches on its
  **Optimizations** tab, in three sections: Speed (`native_fp8_matmul`, `native_nvfp4_matmul`,
  `native_fused_elementwise`, `native_lora_fused`, `native_torch_compile`, `native_qwen3_te_bf16`, `native_sol_attn_backend`),
  Memory (`native_stream_prefetch`, `native_park_experts`, `native_model_cache_scope`, `native_weight_read_mode`, `native_weight_read_threads`, `native_fp8_quantize`, `native_min_inference_memory_gb`,
  `native_ltx_decode_tile_px`, `native_ltx_decode_tile_frames`) and Debug logging
  (`native_sol_attn_debug`), plus the existing attention pin (`native_attention_backend`). They are
  stored in that backend's config, so each native backend has its own values, and they replace the
  old `NATIVE_*` environment variables, which are no longer read. On the first boot after the update every
  existing native backend is seeded once from whichever of those variables were set; backends created
  later start from the defaults, and a variable that is still set only logs a startup line saying it
  is ignored and where its setting now lives. What each switch does, which variable it replaces, and when a
  change applies is listed in the admin guide (`docs/user/admin.md`, "Optimizations (native backends)").

Two backends of the same engine are a normal setup: a ComfyUI Desktop instance for local work and a
ComfyUI pod for heavy jobs, one of them flagged default. Two backends of *different* engines never
compete — a preset picks its engine, and only that engine's backends are considered.

### REST API

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/backends` | all backends (administrators also get `queued`, `running`, `max_concurrent_runs`, `unhealthy_reason` per backend) |
| `GET` | `/api/backends/enabled` | enabled only, priority descending |
| `GET` | `/api/backends/default?engine=native` | default for an engine; `engine` is required |
| `GET` | `/api/backends/engines` | one descriptor per registered engine (see below) |
| `GET` | `/api/backends/health` | health of every backend (admin only) |
| `POST` | `/api/backends` | create; the body carries `engine` |
| `GET` `PUT` `DELETE` | `/api/backends/{id}` | read / update / delete |
| `POST` | `/api/backends/{id}/test` | test the connection |
| `GET` | `/api/backends/{id}/health` | health of one backend (admin only) |
| `GET` | `/api/backends/{id}/system-info` | GPU / memory / disk info (admin only) |
| `GET` | `/api/system/backends` | live hardware, status and job counts of every enabled backend in one normalized list (admin only; each backend has a 4 second budget and reports `unreachable` past it) |
| `POST` | `/api/backends/{id}/set-default` | make this the default for its engine |

Router: `src/features/backends/routes.py` (prefix `/api/backends`). Health payloads carry
`backend_engine`.

### Engines describe themselves

`GET /api/backends/engines` returns a descriptor per driver (the `driver` key, next to `engine`), not a
bare name; an engine with one driver has one descriptor:

```json
[
  {"engine": "native",  "label": "Native",  "singleton": true,  "fields": [
    {"name": "device", "label": "Device", "type": "string", "required": false,
     "default": "cuda", "description": "Torch device used to load and run models",
     "secret": false, "options": ["cpu", "cuda:0", "cuda"]}
  ]},
  {"engine": "comfyui", "label": "ComfyUI", "singleton": false, "fields": [
    {"name": "host", "label": "Host", "type": "string", "required": false,
     "default": "127.0.0.1", "description": "Hostname or IP of the ComfyUI server", "secret": false},
    {"name": "api_key", "label": "API Key", "type": "string", "required": false,
     "default": null, "description": "Optional. For authenticated instances", "secret": true}
  ]}
]
```

`fields` comes from `BaseBackendConfig.engine_fields()`, which reports every field a config class
declares beyond the base ones (`BASE_CONFIG_FIELDS`). `type` is `string`, `number`, or `boolean`;
`secret: true` (set via `Field(json_schema_extra={"secret": True})`) means render a password input;
`options` (a fixed list via `Field(json_schema_extra={"options": [...]})`, or a host-dependent one
via `engine_field_options()`) means render a `<select>`; `label` comes from the field's `title`. A config class sets `engine_label` and `engine_singleton`
as `ClassVar`s.

This exists so that **no frontend or core code hardcodes an engine's settings**. `comfyui` is
supplied by a plugin and may be absent entirely; the admin UI builds its create/edit form purely
from these descriptors, and a `singleton` engine is never offered in the create form.

Engine-specific settings (ComfyUI's `host`, `port`, `secure`, `api_key`, `client_id`) are **flat
top-level fields** on the request and response bodies, not nested under a `config` key — the request
models allow extra fields and hand them to the engine's registered config class, which validates
them. `PUT /api/backends/{id}` is a partial update: it is merged onto the stored config, so omitted
fields keep their values. `engine` is **immutable** — it decides which config class validates the
backend, so changing it means deleting and recreating. `is_default` is likewise not writable here;
only `POST /api/backends/{id}/set-default` moves it.

## Backend selection

When a generation starts, `src/features/generation/orchestrator.py` asks its
**`GenerationRouter`** which backend should run it — a chain of composable rules that narrows the
engine's enabled backends down to the eligible ones (does it hold every selected model? does it meet
the preset's requirements?) before picking among them. See
**[Generation Routing](generation-routing.md)** for the full picture — this section covers only the
fallback pick used when the router has no load information (standalone tooling), and by any other caller:

```python
BackendRegistry.select_backend_for_generation(engine: str, allowed_backend_ids: list[str] | None = None) -> BaseBackend
```

(`src/features/backends/backend_registry.py`). The algorithm, in order:

1. **Candidates** — every backend whose `engine` equals the preset's `engine` *and* is `enabled`,
   sorted by descending `priority`. If the list is empty, raise.
2. If the router supplied **`allowed_backend_ids`** (the candidates its rules kept), narrow to
   those. An empty intersection raises.
3. Otherwise, the candidate flagged **`is_default`** for that engine.
4. Otherwise, the highest-`priority` candidate.

It returns a `BaseBackend` and never `None`. The failure path raises **`NoBackendForEngineError`**
(defined in `backend_registry.py`, a `RuntimeError` subclass):

```
No enabled backend provides engine 'comfyui'. Available engines: ['native'].
Is the plugin providing 'comfyui' enabled, and a backend configured for it?
```

There is no cross-engine fallback. A `comfyui` preset never quietly runs on the native GPU when the
ComfyUI server is down — the pipes would not exist. The failure is loud by design.

By default a generation request does not name a backend. The backend is the router's decision; an
administrator with two ComfyUI backends sees which one won and why in Admin → Generations.

### Pinning a generation to one backend

A request may name the backend it must run on with the optional `backend` field (a backend id or its
display name; `POST /api/generations/start`, MCP `start_generation`, saved-session generation
`overrides.backend`, an editor run's `setup.backend`, and the `backend` of an elixir template's request). Leaving it out changes
nothing. A pinned generation is a hard pin:

- it only ever runs on that backend. If the backend is down the job **waits** for it to recover; it
  is never moved or spread to another backend, and never falls back to one;
- the request is refused at submit when the backend is unknown (`404 backend_not_found`), ambiguous by
  name (`422 backend_pin_ambiguous`; use the id), disabled, of another engine than the preset, or
  unable to run this generation (a missing model, a preset `driver:`, a hard-missing requirement)
  (`409 backend_pin_unusable`);
- if the backend is disabled or deleted while the job is still queued, the job fails with "the server
  this job was pinned to was disabled or deleted, so the job was cancelled" instead of moving;
- a grid, an editor run with several parts, and a saved session pass the pin to every job they start.
  Each job is checked again, so a grant revoked or a backend disabled partway through fails the next
  job with the error above rather than running elsewhere.

Administrators may always pin. Other users may pin only when an administrator turns on the system
setting `generation.backend_pin_users` (Admin → Settings, default off), and then only to the backends
listed in `generation.backend_pin_allowed_ids` (a list of backend ids; empty means every enabled
backend). Without that permission a pinned request is refused with `403 backend_pin_forbidden`. An API
key that lacks the `admin` scope counts as a regular user even when it belongs to an administrator.

`GET /api/backends/pickable` lists what the caller may pin to (`id`, `name`, `engine`; never an address),
and the MCP tool `list_backends` returns the same. The generation record keeps the resolved id as
`pinned_backend_id`.

Not covered yet: a brew-wide pin for elixirs (only a `backend` inside a template's request is honoured,
per invocation) and the chat `run_generation` tool.

### Spreading jobs across backends of one engine

With several enabled backends of the same engine the router does not stick to the default one: it
sends each job to the **least loaded** eligible backend, where load is `(queued + running) /
max_concurrent_runs` (a backend that runs two jobs at once counts half per job). Ties go to the
engine's default backend, then to higher `priority`. The constraints above still apply first: a
preset's `driver:`, a model that only some backends hold, a hard-missing requirement. With one
backend nothing changes.

Backends that do not run on this host's GPU (a Remote Native worker, a ComfyUI server, a cloud
provider) are health-probed in the background at most every 30 seconds while jobs are being routed.
A backend whose probe is not `healthy`/`available` is skipped. If every backend of the engine is down
the job is still accepted and **waits** (its status shows a "waiting for a server to come back
online" reason; admins also see the backend's own reason); it starts when a probe succeeds again (a
down backend is probed every 30 seconds while jobs wait for it) or is moved to another backend.

When a backend stops being eligible, its **queued** (not yet started) jobs move to another eligible
backend and are re-resolved against it (a model the new backend lacks keeps the job where it is,
or fails it when the old backend is gone):

- disabled or deleted in Admin → Backends: queued jobs move, or fail with "the server this job was
  waiting for was taken offline and no other server can run it"; **running** jobs fail with "the
  server running this job was taken offline". A job pinned to that backend (see "Pinning a generation
  to one backend") never moves: it always fails with "the server this job was pinned to was disabled
  or deleted, so the job was cancelled".
- found down by a health probe: queued jobs move or keep waiting (a pinned job always waits); running jobs are left to their
  backend, which fails them itself (a Remote Native worker fails a job whose connection is lost).

### Queue position

Every backend has its own queue. `queue_position` (zero-based, `null` while running) is the place in
the queue of the backend that will run the job, after the backend's scheduling policy is applied
(see below), not a place in one global list. It is sent in the `queue_update` WebSocket message and
returned by `GET /api/generations/queue`, `GET /api/generations/{id}/status` (while pending) and the
start response. Added fields, all additive:

| Field | Who | Meaning |
|---|---|---|
| `queue_depth` | everyone | jobs waiting on the same backend |
| `waiting_reason` | everyone | plain text when the backend cannot start work right now, else `null` |
| `admin_detail` (`queue_update`) | administrators only | `{backend_id, backend_name, waiting_detail?}`; stripped from the copy regular users receive |
| `backend_id`, `backend_name`, `waiting_detail` (status route) | administrators only | same detail, flat |
| `backend_name`, `queue_depth`, `waiting_detail` (admin queue snapshot) | administrators | `GET /api/admin/generations` queue view |

`GET /api/backends` adds `queued`, `running`, `max_concurrent_runs` and `unhealthy_reason` to each
backend for administrators.

## Scheduling policy

Backend selection (above) picks *which* backend runs a generation; scheduling picks *when*, among
everything already queued for that one backend. Every backend still executes exactly one generation
at a time (`src/features/generation/queue.py`) — scheduling only decides which pending item gets that
slot next, via a per-backend `scheduling_policy` setting, editable in Admin → Backends' "Scheduling"
group for every engine (it is a `BaseBackendConfig` field, not an engine-specific one):

- **`fifo`** (default) — arrival order. Exactly the behaviour before this setting existed: a backend
  with a single user, or with no reason to care which user goes next, is unaffected either way.
- **`fair`** — round-robins between users, with a model-affinity override: `scheduling_max_consecutive_same_model`
  (an integer, default 3) caps how many jobs for the backend's currently loaded model may run
  back-to-back before a waiting job for a *different* model is forced to the front regardless of
  whose turn it is.

The algorithm (`src/features/generation/scheduling.py`, `select_next`) is a pure function of the
pending set and a small per-backend state (a rotation cursor, the loaded model, and a consecutive-hit
counter) — no timers, no estimated durations, nothing that claims to know how long a reload costs.
For each idle backend:

1. Group its pending items by user, preserving each user's own arrival order.
2. Compute rotation order: users who have pending work, ordered starting right after whichever user
   was served last, wrapping around. A brand-new arrival is appended to this ordering when first
   seen, but a user already due for a turn keeps that turn — a late arrival never queue-jumps someone
   already waiting.
3. If the backend has a loaded model and hasn't hit the allowance, scan rotation order for the first
   user whose *head* job wants that model, and dispatch it instead of strict rotation — this is what
   lets a same-model job from a different user cut in line ahead of a different-model job from a user
   earlier in rotation.
4. Otherwise, if the allowance **is** used up: force the front the head job — of any user, anywhere in
   rotation — that has waited longest (by enqueue time, ties by rotation order) for anything other than
   the loaded model (a job with no `model_key` at all counts as "other" here too). The allowance is a
   promise to whoever's waiting for something else, not a countdown to a forced user-rotation switch —
   if nobody is waiting for a different model, there is no one to yield to, and service of the loaded
   model simply continues (the counter keeps climbing past the configured cap).
5. Otherwise (no match under allowance) dispatch the rotation's first ready user's head job.

The consecutive-model counter itself never resets because of *which* of the branches above fired — only
because of *what actually got dispatched*: it increments when the chosen job's model matches what was
already loaded, and resets to 1 (recording the new model) whenever it doesn't, including a job with no
`model_key`.

Worked example (allowance 2): user 1 is running model X and has 3 more X jobs queued; user 2 queues a
model Y job; user 3 queues a model X job. Dispatch order after the running job: user 3's X job (same
model, other user — the allowance is now spent, one running plus this one), then user 2's Y job (forced
front, since the allowance is spent and Y is the only job waiting for something else), then user 1's
three X jobs in order (a fresh streak: nothing else is left waiting once Y has gone, so the allowance
never forces another yield, even once the counter climbs past it again on the third of these).

A generation's `model_key` — what "the same model" means for the affinity check — is a conservative
load-compatibility signature stamped by the orchestrator at enqueue time
(`GenerationOrchestrator._resolve_model_key`, delegating the actual computation to
`src/features/generation/model_identity.py`'s `resolve_model_identity`). The bound form (still
carrying `model:<id>` references) is run through the same `PipelineBuilder` the dispatcher uses to
build the same pipes the request would actually run, and only the processed pipes that are both
*enabled* and belong to a model-loading pipe family (`model_loader`, `checkpoint_loader` — the same
grouping `PIPE_FAMILY_TITLES` in `src/pipelines/contracts.py` uses for the "Loading model" display
title) contribute: a preset can carry a pipe that echoes the same `model:<id>` references purely for
tracking or display regardless of whether the loader that would really load them is enabled — Wan's
`param_emitter` is always enabled and unconditionally lists all four Wan22 expert refs even when only
one loader's `enabled:` gate is true — so trusting any active pipe would let a disabled, unused
selection leak into the key, or key two jobs the same when they need different loader sets. Every
`model:<id>` reference inside an active loader pipe's config is looked up in the model index; the
ones whose `model_type` is one the depot taxonomy uses for a base/checkpoint weight file
(`checkpoint`, `diffusion_model`, `unet`) become identity, keyed by digest (or id, for a model not yet
hashed) — a LoRA, VAE, text encoder, ControlNet or other auxiliary reference must still resolve to
count as "known" but never contributes identity itself. The signature folds together the sorted set of
checkpoint identities across every active loader pipe plus any load-relevant setting those same pipes'
configs expose (`dtype`, any `quant*`-named key), so the same weights loaded under a different dtype
or quantization scheme key differently. Affinity is disabled (`model_key=None`) whenever the
identity can't be derived with confidence: the pipeline fails to build at enqueue time, any referenced
id inside an active loader pipe doesn't resolve in the model index, or no checkpoint-class reference
exists among the active loader pipes at all (no model picker, one whose model is baked into the
preset). The preset id is never used as a fallback (two presets can target the same checkpoint, which
a preset-id key would hide from the scheduler). This is a scheduling hint, not a residency claim — a
match says two jobs *want* the same model, not that it is actually resident in VRAM. What the
algorithm above calls a backend's "currently loaded model" is likewise only the `model_key` of the
last job dispatched to it, tracked as a hint for the affinity check — never a claim of actual VRAM
residency.

`GenerationQueue.position()`, `pending_items()` and `snapshot()` report the *projected* global
dispatch order — a pure simulation (`scheduling.project_order`) over the same real state
`select_next` reads, so a fair backend's reported queue positions match what will actually run. This
projection is per-backend, but the report it produces is global, and independent backends must never
appear to block each other in it: every item keeps the global arrival slot it queued into, and only a
fair backend's own items move — among their own slots, per that backend's projection — while a FIFO
backend's slots always hold exactly what they started with. With every backend FIFO, the report is
therefore always the exact global arrival order, never grouped by backend.

There is no throughput measurement or reload-cost estimate anywhere in this — a fair backend
trades some users' wait time for fewer model reloads on the assumption that a reload is expensive
relative to a turn; whether that trade is worth it for a given deployment's models and users is an
admin's call, made by choosing `fifo` or `fair` and the allowance, not something this code verifies.

## Runtime classes

```
BaseBackend                     src/features/backends/base_backend.py
└── InProcessBackend            src/features/backends/in_process_backend.py
    ├── NativeBackend           src/features/backends/native_backend.py
    └── ComfyUIBackend          content/plugins/marketplace/comfyui-backend/backend/comfyui_backend.py
```

`BaseBackend` is the abstract contract: `start_generation(pipeline_data, emit)`,
`cancel_generation(generation_id)`, `health_check()`, `get_system_info()`. Backends are **stateless
executors** — they start and cancel work and report health. Generation state (status, progress,
listing, subscription) is owned by `GenerationStatusTracker` on the orchestrator side, never by a
backend.

`BaseBackend` carries one class-level declaration, `execution_device` (an `ExecutionDevice` —
`"this_host_gpu"` | `"remote"` | `"unestablished"`, the default), plus one instance method,
`resolve_execution_device() -> ExecutionDeviceEvidence`. They answer two different questions:

- `execution_device` (the class tag) is the coarse "does this backend CLASS ever run inference on
  this process's own GPU at all" - `NativeBackend` overrides it to `"this_host_gpu"`; the Remote
  Native worker backend overrides it to `"remote"`. Every other backend, core or plugin, is left at
  `"unestablished"` - an `InProcessBackend` that only coordinates a pipeline talking to some other
  server (`ComfyUIBackend` included) does not thereby run inference on this host's GPU, so it must
  not read as local. Read directly by consumers that only need that coarse question (e.g.
  `src/features/generation/memory_advisory.py`'s `resolve_device_evidence`, via
  `getattr(backend, "execution_device", "unestablished")`).
- `resolve_execution_device()` is the precise, INSTANCE-level answer: WHICH physical device, if any.
  A `native` backend's actual device is admin-configured (`NativeBackendConfig.device` - `cpu`, or
  any `cuda:N`), so the class tag alone can't say which GPU (or whether one at all) applies -
  `NativeBackend` overrides this to read `self.config.device` and returns `kind="no_gpu"` for `cpu`
  or `kind="this_host_gpu"` with the parsed `gpu_index` AND a resolved `identity` for `cuda:N`. The
  base implementation simply wraps the class tag with no index/identity, which is already correct
  for `RemoteNativeBackend` and every `"unestablished"` backend.

  `gpu_index` is display/log only - an NVML enumeration index and a CUDA ordinal are independently
  remappable (driver enumeration order; `CUDA_VISIBLE_DEVICES`), so "index 0" agreeing on both sides
  is never proof of the same physical card. What a correspondence check actually trusts is
  `identity` (`src.platform.runtime.gpu.DeviceIdentity` - a stable UUID, resolved once at
  `GpuMonitor` init via NVML and, for a native backend's CUDA ordinal, via
  `native_backend._cuda_device_identity()` reading `torch.cuda.get_device_properties(idx).uuid`,
  normalised to NVML's `"GPU-xxxx"` string form). `None` on either side (torch/CUDA unavailable, the
  ordinal out of range, or NVML unable to report a UUID) is never treated as a match.
  `src/features/presets/requirements/context_builder.py`'s `vram_min_gb` path is what actually
  compares the two (`RequirementBackendInfo.execution_device.identity` against
  `GpuMonitor.device_identity`) and only trusts a local reading when both are present and equal -
  a `native` backend configured for `cuda:1`, or one whose CUDA ordinal has been remapped to a
  different physical card than the one this process's `GpuMonitor` watches, must never be judged by
  that monitor's reading just because a GPU happens to be present somewhere.

  **A bare `"cuda"` (no explicit `:N`) never resolves an identity, by design.** That string is
  forwarded unchanged to the pipe that actually runs inference (`prepare_pipes`, below), and torch
  resolves it at *execution* time to `torch.cuda.current_device()` for whichever thread runs it -
  not knowable in advance, and reading some other thread's current device would prove nothing.
  `resolve_execution_device()` returns `gpu_index=None`, `identity=None`, and a specific `reason`
  ("configured device 'cuda' has no explicit ordinal...") for this case, without calling
  `_cuda_device_identity()` or `torch.cuda.current_device()` at all - `ExecutionDeviceEvidence.reason`
  is the additive field a caller (the `vram_min_gb` path, or MEM-03's advisory) surfaces verbatim
  in its own `unknown` explanation instead of a generic "identity could not be established". An
  explicit `cuda:N` is unaffected.

`InProcessBackend` factors out what every backend so far actually does: it owns the `_active` set of
in-flight generation ids, the `_run` coroutine that drives `GenerationEngine` on a worker thread and
emits completion, and `cancel_generation`. Before executing it calls `self.prepare_pipes(pipes)`, the
one hook subclasses override. **`InProcessBackend` is plugin-facing API** — its constructor and
`prepare_pipes` signature are a contract that plugin engines depend on.

(`LocalBackend` / `local_backend.py` no longer exist; `NativeBackend` is the rename.)

- `NativeBackend.prepare_pipes` fills missing `device`, `dtype`, and `vram_limit_gb` values in
  every pipe config. It uses `setdefault`, so a preset that deliberately pins one of those values
  still wins. It also hands `text_encoder_placement` (and `gpu_max_vram`) to the engine for the
  prompt encode — not a pipe config key.
- `NativeBackend.health_check` reports on the *configured* device, not just whether the host has any
  GPU: `device: cpu` is always `"healthy"` (no CUDA dependency); `device: cuda`/`cuda:N` is
  `"healthy"` only when `torch.cuda.is_available()` is true and the requested index exists on this
  host, otherwise it reports `"degraded"` with a `reason` string explaining what's wrong and what to
  do, since every generation on that backend would otherwise fail at load time. This reuses the
  existing three-tier `healthy`/`degraded`/`error` status vocabulary the admin UI
  (`BackendsTab.svelte::getHealthVariant`) already renders, rather than inventing a new status the
  frontend doesn't recognize. A raised exception during the check itself still reports `"error"`.
  A CUDA-configured backend also reports `"degraded"` once a driver-error OOM has damaged the
  process's GPU allocator (see [Troubleshooting](#troubleshooting)).
- `ComfyUIBackend.prepare_pipes` writes the connection config into each pipe's
  `config['backend_config']`, which is how `ComfyUIPipe`
  (`content/plugins/marketplace/comfyui-backend/backend/pipes/comfyui/main.py`) learns which server to talk
  to. It also overrides `health_check`, `get_system_info`, and cancellation (ComfyUI cancels via its
  own interrupt endpoint, not by flipping a local flag).

### The `native.local` driver has exactly one backend

There is one GPU and one `GenerationEngine` in this process, and `GenerationEngine` supports one
in-flight generation at a time (`cancel()` flips a single `_cancelled` flag). A second `native.local`
backend would be a second name for the same hardware, competing for the same lock — pure confusion
with no capability gained.

So the `native.local` backend is a singleton: auto-provisioned on first boot, not deletable, and with no
connection config to edit. `BackendConfigStore` rejects a second one, and the admin UI does not
offer to create it. A second GPU box is a different machine: run a Remote Native worker on it and add a
`native.remote` backend (any number of those can exist), or run its own PotionUI or ComfyUI and reach it
as a `comfyui` backend.

**Never key off the native backend's row `id`.** The engine was renamed (`local` → `native`) without
renaming the row id, so that existing generation history keeps resolving its backend. A database
created before the rename therefore has the native backend at `id = "local"`; a fresh install
auto-provisions it at `id = "native"`. Both are correct. The
invariant to test is `backend.engine == "native"`.

## Contributing an engine from a plugin

Everything a plugin imports comes from `src.plugin_api` — see [the Plugin API](plugin-api.md).

Engines are registered through the `backend.register` hook. It fires once at `BackendRegistry`
init with two empty, mutable dicts; you add your classes to both.

`manifest.yml`:

```yaml
hooks:
  backend:
    - hook: "backend.register"
      handler: "hooks.backend_hooks.register_backend"
```

`hooks/backend_hooks.py`:

```python
from src.plugin_api import HookContext

def register_backend(context: HookContext) -> HookContext:
    from ..backend.comfyui_backend import ComfyUIBackend
    from ..backend.comfyui_config import ComfyUIBackendConfig

    context.data["backend_types"]["comfyui"] = ComfyUIBackend
    context.data["config_types"]["comfyui"] = ComfyUIBackendConfig
    return context
```

The dict key is the engine name. That string is what presets put in `engine:`, what
`GET /api/backends/engines` returns, and what the admin UI offers when creating a backend.

Your config class **must subclass `BaseBackendConfig`** rather than re-declaring `id`, `name`,
`engine`, `enabled`, `priority`, `timeout_seconds` by hand — hand-copied base fields drift the moment
a base field is added or removed. Add only what your engine actually needs:

```python
from src.plugin_api import BaseBackendConfig
from pydantic import Field

class ComfyUIBackendConfig(BaseBackendConfig):
    engine: str = Field(default="comfyui")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8188)
    secure: bool = Field(default=False)
    api_key: str | None = None
    client_id: str | None = None
```

Your backend class should subclass `InProcessBackend` and override `prepare_pipes` (plus
`health_check` / `get_system_info`, which have no sensible default for a remote service). If it
needs the `GenerationEngine`, expose a `set_generation_engine(manager)` method — the registry
calls it after construction when present.

Leave `execution_device` alone unless your backend genuinely runs inference on this host's own GPU
in-process (it almost never does — talking to an external server, even one on `localhost`, does
not count). The inherited `"unestablished"` default is correct for that case and keeps a
`vram_min_gb` requirement reading `unknown` against your engine rather than silently attributing
this host's VRAM to whatever server your backend is actually configured to reach.

A plugin that provides an engine will normally also provide the pipes that speak it (manifest
`pipes:` section) and ship the presets that declare it (manifest `presets:` section — a directory,
relative to the plugin, scanned recursively for `preset.yml` like the core tree when the plugin is
enabled). The `comfyui-backend` plugin is the reference implementation of all three: its `comfyui`
presets live under `content/plugins/marketplace/comfyui-backend/presets/`, useless without the plugin
installed. Presets keep the `id:` from their own `preset.yml`, so a preset is identified the same
way wherever it lives.

### Other backend hooks

`src/features/backends/hooks.py` also declares `before_create` / `after_create`, `before_update` /
`after_update`, and `before_delete` / `after_delete`, fired around admin CRUD on backend
configurations. The `before_*` variants can rewrite the submitted `backend_data`; note that
`before_delete` is advisory — the controller does not currently honour a `blocked` flag from it. The
live catalog of every hook, including payload shapes, is served at
`GET /api/plugins/hooks/catalog`.

## Troubleshooting

**`NoBackendForEngineError: No enabled backend provides engine 'comfyui'.`**
Selection found zero enabled backends whose `engine` matches the preset. Either no backend of that
engine exists (admin → Backends → create one), every one of them is disabled, or — most often — the
plugin that registers the engine is disabled, in which case the engine is not registered at all and
`GET /api/backends/engines` will not list it. Enable the plugin and restart; engines are collected
once at `BackendRegistry` init. The error message itself prints the engines that *are* available.

**Generation fails immediately with a connection error on a ComfyUI backend.**
Use `POST /api/backends/{id}/test` (the "Test" button in the admin tab). Check that the ComfyUI
server is actually listening on the configured `host:port`, that `secure` matches how it is served
(`http` vs `https`), and that an `api_key` is set if the server requires one. `host` must be
reachable *from the PotionUI process* — `127.0.0.1` means the PotionUI machine, which is not the
pod.

**A preset runs on the wrong backend.**
Selection ignores directory names entirely. Read `engine:` in the preset's `preset.yml`, then check
which candidate won: the least loaded eligible backend wins; on equal load a backend that already holds the selected models beats one that would fetch them first, then the `is_default` backend breaks ties
before priority does. `GET /api/backends/enabled` shows the candidate list in priority order and
Admin → Backends shows each backend's queued and running counts.

**An engine disappeared after a plugin update.**
Backends persist in the database even when their engine is no longer registered. Such a backend is
skipped at init and never becomes a candidate, with a warning naming it:
`Backend '<id>' declares unknown engine '<engine>' (is its plugin enabled?)`. Re-enable or reinstall
the plugin, or delete the orphaned backend.

**A generation fails with `gpu_restart_required`, and `GET /health` says `"degraded"`.**
Under WSL2, with expandable segments on (the default there), the card running out of VRAM raises
`CUDA driver error: device not ready` or `CUDA driver error: out of memory`, and that error leaves
the process's GPU allocator unusable until it restarts. Docker Desktop on Windows counts as WSL2: its
containers see the WSL2 kernel. So the first such error is fatal to the process, by default:

- it is not retried, and the generation that hit it fails;
- every later run with an enabled pipe on `cuda`, which a pipe naming no `device` counts as, is refused
  before its first pipe, under the same error code, including a run already waiting in the queue. A
  run whose enabled pipes all target `cpu` still runs.
  `prepare_pipes` gives every pipe the backend's `device`, so on a `device: cuda` backend that means
  only pipes a preset pins to `cpu`;
- `GET /health` answers 200 with `"status": "degraded"` and a `reason`, and the native backend's health
  reports `degraded` with the same reason. It stays a 200 on purpose: a 503 could make an orchestrator
  restart the container, and nothing here restarts on its own.

To get out, use **Restart Backend** (Administration → Backends, `POST /api/admin/restart`), which
replaces the process in place, or restart the container. Either also stops anything else running
in that process. The state lives only in the process's memory, so the new process starts healthy.

Set `POTIONUI_CUDA_DRIVER_OOM=retry` to keep retrying in the same process, as before: the OOM
fallbacks run, and an allocation that later grows over the damaged range can fail on the assertion
`!handles_.at(i)`, until the process restarts, with nothing to tell you why.
`POTIONUI_CUDA_DRIVER_OOM=fatal` applies the fatal path outside WSL2 too. With expandable segments
off, a driver-error OOM is always retried: PotionUI turns them on under WSL2 only, and only unless one
of `PYTORCH_CUDA_ALLOC_CONF`, `PYTORCH_HIP_ALLOC_CONF` or `PYTORCH_ALLOC_CONF` is already set, and
it never overrides a value you set there. Native Linux gets no default: torch 2.12 leaks about
36 GiB of virtual address space per CUDA OOM under expandable segments, until large `mmap`s fail
with `ENOMEM`. Native Linux and native Windows retry by default; only
the error's classification differs from before. The mechanism is in
[Native Engine → Memory tiers & low-VRAM](/admin?tab=docs&doc=dev/native-engine).

**`GET /health` answers 503 with `"status": "starting"` just after a start.**
The process is up and still warming up in the background: it loads the preset catalogue and
resolves every backend's execution device, which for the native backend imports torch and queries
CUDA. Without it, the first request needing either paid for both, 13 to 16 seconds after a restart
under WSL2, enough for a client with a 15-second timeout to get no answer. Health turns 200 once the
warm-up is done, also when a step of it failed (the failure is logged). Anything waiting for a
started instance (`./potionui start`, the restart dialogs, the Docker health check) polls `/health`
until it answers 200. `./potionui start` reads the 503 body: while it says `"starting"`, the process
is alive and answering, so the CLI keeps waiting (and says so once) instead of counting those seconds
against its `--timeout`, which only bounds the time the backend gives no answer at all; a large
preset catalogue or a cold torch cache on a slow disk therefore no longer gets the backend stopped
mid-warm-up. The Docker health check (`start-period` 120 s, then 3 × 30 s) and the onboarding
sandbox watcher only poll and print; neither stops the process on a long warm-up.

## See also

- [Generation Routing](generation-routing.md) — the rule chain that decides WHICH backend a
  generation runs on, above the plain algorithm this document covers.
- [Preset Authoring Guide](presets.md) — `preset.yml`, pipelines, forms.
- Hooks Catalog (developer docs, live) — every hook and its payload, including `backend.*`.
