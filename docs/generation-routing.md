---
category: Presets / Models
category_order: 71
order: 26
---

# Generation Routing

`src/features/generation/routing/` decides which **enabled backend of a preset's engine** executes
one generation. It exists because "which backend" stopped being a one-line question the moment more
than one backend can provide the same engine: a selected model can live on only one of several
backends, and a backend can be missing something the preset needs (a ComfyUI custom node, say).
`GenerationRouter` answers all of that in one pass, and explains itself — every candidate it
considered, kept or dropped, carries a reason.

The router sits directly above `BackendRegistry.select_backend_for_generation` (docs/backends.md
"Backend selection"), which stays the single, tested implementation of the final "default backend,
else highest priority" tie-break — the router narrows the field down to who's *eligible*, then hands
the survivors to that method rather than re-deciding the tie-break a second way.

## The rule chain

A `GenerationRouter` is a list of `RoutingRule`s folded over a candidate list, one rule at a time.
The first rule seeds the list from every enabled backend of the request's engine; every rule after
that either **drops** a candidate (recording why) or **annotates** it (a preference, a caveat) —
never adds one back. What's left when the chain ends is who gets to compete for the actual pick.

```mermaid
flowchart TD
    Start(["Generation request\nengine + preset + form_data"]) --> Seed

    subgraph Chain["GenerationRouter.route() — one pass"]
        direction TB
        Seed["1 · EnabledForEngine\nseed: every enabled backend of the engine"]
        Pin["2 · PinnedBackend\nwhen the request names a backend, drop every other one"]
        Drv["3 · PresetDriver\ndrop backends whose driver is not the preset's"]
        Avail["4 · ModelAvailability\ndrop backends missing a selected model\nunless they can fetch it"]
        Req["5 · RequirementsEligibility\ndrop backends with a hard-missing requirement"]
        Health["6 · HealthEligibility\ndrop backends whose last health probe failed"]
        Pref["7 · Preference\nannotate the default / highest-priority survivor"]
        Seed --> Pin --> Drv --> Avail --> Req --> Health --> Pref
    end

    Pref --> AnyLeft{"any candidate\nstill kept?"}
    AnyLeft -- "no" --> Fail(["raise NoEligibleBackendError\n(names each drop reason)"])
    AnyLeft -- "yes" --> Pick["least loaded survivor\n(queued + running per slot; ties: already holds the models, then default, then priority)"]
    Pick --> Decision(["RoutingDecision\nchosen + candidates + rule_trace"])

    style Fail fill:#4a1f1f,stroke:#a33,color:#fff
    style Decision fill:#1f3a1f,stroke:#3a3,color:#fff
```

Every rule can see every candidate still in play and the full request, so a later rule's decision
can depend on an earlier one implicitly (e.g. `Preference` only ever annotates *survivors*) — but no
rule ever needs to know what an earlier or later rule does. That's what makes the chain
composable: a plugin drops its own rule in anywhere without touching the others.

## Sequence: one generation start

```mermaid
sequenceDiagram
    participant C as Caller (API)
    participant O as GenerationOrchestrator
    participant R as GenerationRouter
    participant Rules as Rule chain
    participant BR as BackendRegistry
    participant RC as RequirementsCache

    C->>O: start_generation(request, user_id)
    O->>R: route(RoutingRequest)
    R->>Rules: EnabledForEngine.apply([])
    Rules->>BR: get_backends_for_engine(engine)
    BR-->>Rules: [backend_a, backend_b, ...]
    Rules-->>R: candidates
    R->>Rules: PinnedBackend.apply(candidates)
    Note over Rules: no pin on the request → untouched;<br/>a pin → only that backend survives (not a candidate → PinnedBackendUnavailableError)
    R->>Rules: ModelAvailability.apply(candidates)
    R->>Rules: RequirementsEligibility.apply(candidates)
    Rules->>RC: peek_backend_missing(preset, backend_id) — per candidate, cache read only
    RC-->>Rules: [] / [names] / None (unknown)
    Note over Rules,RC: unknown → kept + a background refresh is scheduled,<br/>never awaited here
    R->>Rules: HealthEligibility.apply(candidates)
    Note over Rules: last probe failed → dropped (unless every survivor is down);<br/>a stale probe is refreshed in the background, never awaited here
    R->>Rules: Preference.apply(candidates)
    R->>R: least loaded survivor, reserve one slot of load for it
    R-->>O: RoutingDecision
    O-->>C: {generation_id, status, queue_position}
    Note over O: RoutingDecision is persisted to the generation record<br/>(Admin → Generations "Routing" panel) - never returned to the caller
```

## Decision table: what each rule does

| Rule | Can it drop? | Can it annotate? | Why it exists | When it fires | Example reason text |
|---|---|---|---|---|---|
| `EnabledForEngine` | no (seeds) | no | Every other rule needs a starting candidate list | Always, first | *(none — it only seeds)* |
| `PinnedBackend` | yes | yes | A request may name the one backend it must run on (`backend` field, see docs/backends.md "Pinning a generation to one backend"). Placed right after the seed so every later rule reasons about the pinned backend only, and its drop reasons become the text of the `409 backend_pin_unusable` error. There is no fallback: a later rule dropping the pinned backend fails the request instead of choosing another. A pinned backend that is merely down stays and the job waits for it | The request carries a `pinned_backend_id` | `"the request is pinned to 'GPU B'"` (the others, dropped) / `"pinned by the request"` (kept) |
| `PresetDriver` | yes | no | A preset that declares `driver:` (every `engine: cloud` preset does) must run on a backend of that driver, never on another provider's backend of the same engine | The preset declares a `driver:` | `"preset requires driver cloud.openrouter; this backend uses cloud.fal"` |
| `ModelAvailability` | yes | no | A selected checkpoint/LoRA may only be downloaded to one backend. A remote GPU that lacks a model but can obtain it by itself (automatic model fetching is on, and each missing model has a recorded source with a recorded hash and size, or a local file) is kept and marked as fetching first | The form references `model:<id>` values AND at least one backend of the engine has been indexed, or is authoritative about its models (cloud backends are) | `"does not hold every selected model"` (dropped) / `"fetches the selected models first"` (kept) |
| `RequirementsEligibility` | yes | yes | A backend can lack something the preset needs (a ComfyUI custom node, a model file) — see [Preset Authoring Guide](presets.md) "Requirements" | The preset declares `requirements:` AND a requirements cache is wired | `"missing requirement(s): FaceDetailer node"` (dropped) / `"requirements not yet checked"` (kept, refresh scheduled) / `"requirements satisfied"` |
| `HealthEligibility` | yes | yes | A backend whose worker or server is down would only fail the job. Probes run in the background for backends that do not run on this host's GPU, at most once per 30 seconds | The router has a health tracker bound (the application always binds one) | `"unhealthy: connection refused"` (dropped) / `"unhealthy (...); the job waits for it to recover"` (kept: every survivor was down, so the job waits instead of failing) |
| `Preference` | no | yes | Annotates the engine's default backend, or the highest priority one | At least one candidate survived | `"default backend for this engine"` / `"highest priority (5) among eligible backends"` |

### The final pick

Among the survivors the router picks the **least loaded** backend: `(queued + running + in-flight
submissions) / max_concurrent_runs`, compared exactly. Ties go first to a backend that already holds every selected model (one that has to fetch models
ranks after it), then to the engine's default backend, then to the higher `priority`. The pick and its one-slot reservation happen together with no `await`
between them, so two jobs arriving at once never both count the same free slot; the orchestrator
gives the reservation back as soon as the job is queued (or its submit failed). A router with no load
source bound (standalone tooling, most tests) falls back to
`BackendRegistry.select_backend_for_generation` (default, else highest priority), limited to backends that already hold the models when any do. The chosen
candidate's reasons then include `"least loaded of N eligible backend(s): 2 queued or running on 1
slot(s)"`.

`ModelAvailability` and `RequirementsEligibility` never treat "can't tell from here" as a reason to
drop — an unindexed backend or an unchecked requirement is **unknown**, not missing, and stays a
candidate. The exception is a backend that lists its own models authoritatively (every `cloud`
backend): a model it does not list is *unavailable*, not "never indexed", so a model an admin has
disabled is refused instead of routed anywhere.

`PresetDriver` never asks the model index anything. It reads only the preset's `driver:` and each
candidate's `effective_driver`, drops every candidate that differs, and records the reason on it. It
runs right after `EnabledForEngine` so that later rules only weigh backends the preset could use at all;
a preset with no `driver:` passes through untouched. Both are pure reads: `ModelAvailability` reads the model-availability index,
`RequirementsEligibility` reads the requirements cache's *last evaluated* verdict — neither ever
blocks the chain on live work. See "Requirements interplay" below.

## Worked examples

**Single backend.** One enabled `native` backend, no model refs, no requirements. Every rule
after `EnabledForEngine` is a no-op; `Preference` annotates it as the only survivor (there being no
other candidate to prefer over); the final pick returns it. `rule_trace` shows `before == after == 1`
for every rule.

**Two ComfyUI backends, one lacking a node.** `comfy-a` and `comfy-b` are both enabled for `comfyui`;
the preset's `requirements:` includes `{type: comfyui_node, class_type: FaceDetailer}`, and the
requirements cache's last check found the node on `comfy-a` but not `comfy-b`.
`RequirementsEligibility` drops `comfy-b` (`"missing requirement(s): FaceDetailer node"`) and leaves
`comfy-a` the only survivor — chosen regardless of which one is marked default or has higher
priority. If `comfy-b` is the default and BOTH backends were missing the node, the candidate list
empties and `route()` raises `NoEligibleBackendError` naming both backends and the node they lack.

**Two providers, one engine.** `acme` and `zenith` are both `cloud` backends. A preset declaring
`driver: cloud.acme` drops the Zenith backend in `PresetDriver` (`"preset requires driver cloud.acme;
this backend uses cloud.zenith"`). If the form also carries a Zenith model, `ModelAvailability` finds no
remaining backend that holds it and the request fails with both drops listed. It is never run on the
wrong provider. A preset whose driver has no enabled backend fails the same way, naming the driver.

**Pinned backend.** `gpu-a` (default, priority 10) and `gpu-b` are both enabled for `native`, and the
request names `gpu-b`. `PinnedBackend` drops `gpu-a` (`"the request is pinned to 'GPU B'"`) and annotates
`gpu-b` (`"pinned by the request"`); the later rules weigh only `gpu-b`, and the pick returns it
whatever the load or priority. If `gpu-b` is the one a later rule drops (the preset's `driver:`, say),
`route()` raises `NoEligibleBackendError` naming `gpu-b`'s reasons and the orchestrator reports
`409 backend_pin_unusable`; `gpu-a` is never used instead.

**Pinned backend down.** Same request, but the last probe of `gpu-b` failed. It is the only live
candidate, so `HealthEligibility` keeps it (`"unhealthy (...); the job waits for it to recover"`) and the
job queues behind `gpu-b` until a probe succeeds. The balancer never moves a pinned job; only disabling
or deleting `gpu-b` fails it.

## Reading the trace

`RoutingDecision.rule_trace` is a list of `{rule, before, after, ms}` — how many *live* (non-dropped)
candidates existed before and after each rule ran, and how long it took. `decision.to_trace_dict()`
renders the whole decision as plain JSON:

```json
{
  "chosen": {"backend_id": "comfy-a", "backend_name": "Comfy A"},
  "candidates": [
    {"backend_id": "comfy-a", "backend_name": "Comfy A", "dropped": false,
     "reasons": ["requirements satisfied", "default backend for this engine"]},
    {"backend_id": "comfy-b", "backend_name": "Comfy B", "dropped": true,
     "reasons": ["missing requirement(s): FaceDetailer node"]}
  ],
  "rule_trace": [
    {"rule": "enabled_for_engine", "before": 0, "after": 2, "ms": 0.04},
    {"rule": "preset_driver", "before": 2, "after": 2, "ms": 0.01},
    {"rule": "model_availability", "before": 2, "after": 2, "ms": 0.12},
    {"rule": "requirements_eligibility", "before": 2, "after": 1, "ms": 0.08},
    {"rule": "preference", "before": 1, "after": 1, "ms": 0.005}
  ]
}
```

`decision.summary()` is the compact form the orchestrator folds into the `rule_trace` persisted via
`generation_repo.update_routing_decision` — the chosen candidate's last annotation, e.g. `"default
backend for this engine"`. This is admin-only data (Admin → Generations "Routing" panel and the
persisted run report); which backend ran a generation is never surfaced to the user who started it.

## Adding a rule from a plugin

Engines are registered through `backend.register` (docs/backends.md "Contributing an engine from a
plugin"); routing rules go through the sibling `backend.register_routing_rules` hook, fired once
when the router is built:

```yaml
# manifest.yml
hooks:
  backend:
    - hook: "backend.register_routing_rules"
      handler: "hooks.routing_hooks.register_rules"
```

```python
# hooks/routing_hooks.py
from src.plugin_api import HookContext
from src.plugin_api.backends import Candidate, RoutingRequest, RoutingRule, register_routing_rule


class PreferCheapestBackend:
    """A RoutingRule is a plain class: `name` plus an async `apply`."""

    name = "prefer_cheapest"

    async def apply(self, candidates: list[Candidate], request: RoutingRequest, ctx) -> list[Candidate]:
        for c in candidates:
            if not c.dropped:
                c.annotate("considered for cost")
        return candidates


def register_rules(context: HookContext) -> HookContext:
    register_routing_rule(context, PreferCheapestBackend(), position="after:preference")
    return context
```

`position` is `"before:<rule name>"`, `"after:<rule name>"`, or omitted to append at the end — the
name is any built-in's (`enabled_for_engine`, `pinned_backend`, `preset_driver`, `model_availability`,
`requirements_eligibility`, `health_eligibility`, `preference`) or another plugin rule's. An anchor that can't be found
(a typo, or a rule from a since-disabled plugin) falls back to appending, logged, rather than
silently dropping your rule. A rule should stay fast and side-effect-free the same way the built-ins
are: read `ctx` (which carries `backend_registry`/`requirements_cache`/`model_index`/`gpu_monitor`),
never do real network I/O inline, and use `ctx.schedule_background(coro)` for anything that needs
one — the router tracks the task for you.

## Requirements interplay

`RequirementsEligibility` only ever reads what's already been evaluated — see [Preset Authoring
Guide](presets.md) "Requirements" for the full evaluation model. Two things matter for routing
specifically:

- **Host- vs backend-scoped requirements.** A `"host"`-scoped entry (the default — a binary on
  `PATH`, this host's VRAM) is evaluated once for the whole preset, so a miss there would exclude
  every backend identically; it never narrows routing, only the requirements panel surfaces it. A
  `"backend"`-scoped entry (a ComfyUI custom node/model) is evaluated per backend, so a miss there
  narrows routing exactly the way you'd expect — one backend can be eligible while another isn't.
- **Cache-only, never blocking.** `RequirementsEligibility.apply()` calls
  `RequirementsCache.peek_backend_missing()` — a read, never an evaluation. A backend with no cached
  verdict yet reads as **unknown**, stays a candidate, and a refresh is scheduled via
  `ctx.schedule_background` (fire-and-forget, tracked by the router the same way
  `GenerationOrchestrator` tracks its own background tasks) so the NEXT generation on that engine
  sees a real verdict. `?refresh=1` on `GET /api/presets/{id}/requirements` (the admin panel) is what
  actually warms this cache in the common case — routing's own background refresh is the fallback
  for a backend nobody has opened that panel for yet.

## See also

- [Backends and Engines](backends.md) — engine vs backend, `BaseBackendConfig`, `select_backend_for_generation`'s own algorithm.
- [Preset Authoring Guide](presets.md) — "Requirements", including checker `scope` and the per-backend evaluation model.
- `src/features/generation/routing/contracts.py` — the full data model (`RoutingRequest`, `Candidate`, `RoutingDecision`, `RoutingRule`).
- Hooks Catalog (developer docs, live) — `backend.register_routing_rules`'s payload shape alongside every other hook.
