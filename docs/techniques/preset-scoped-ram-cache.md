---
type: technique
title: Preset-Scoped Model RAM Cache
category_group: Memory
status: stable
families: [all-native]
authors: []
paper: null
reference_impl: null
knobs: []
related: []
---

# Preset-Scoped Model RAM Cache

Loading a model's weights from disk into host RAM is slow — for a large checkpoint, tens of
seconds. To avoid re-reading a model from disk on every generation, PotionUI keeps recently loaded
models cached in host RAM (not VRAM) between generations, keyed by a fingerprint of everything that
would make the cached copy stale (file paths, LoRA configuration, dtype, and so on). A generation
that reuses the same model with the same configuration gets it back from RAM immediately instead of
reloading from disk; GPU placement of a cached model is decided separately, at the moment it's
actually needed on the GPU.

By default, this cache is scoped to the currently active preset: switching to a different native
preset evicts every RAM-cached model that belonged to the previous preset, so host RAM holds only
the active preset's models rather than accumulating every model you've ever touched in a session.
Models loaded outside a native generation (for example by the ComfyUI backend, or during a warmup)
are never tagged with a preset owner and are never auto-evicted by this policy — only genuine LRU
pressure removes them. Independent of preset switching, the cache also evicts on plain host-RAM
pressure: before a new model load, PotionUI checks live free system RAM and evicts least-recently-used
entries until there's enough headroom, so a single large load can't push the box into a
near-freeze even if nothing has changed presets.

## When to use it

This isn't something you turn on — it runs automatically for every native generation. It matters
most when you're iterating repeatedly on the same preset/model (fast, no reload) versus switching
between different presets in the same session (each switch evicts the previous preset's cached
models from RAM, so the next generation on the old preset reloads from disk).

## How to enable it

Set **Model RAM cache** to *Keep all presets* in Admin → Backends → the backend → Optimizations
(`native_model_cache_scope`, `preset` by default). It is a per-backend setting, so a remote GPU
backend can keep every preset's models in RAM while the local one does not. The older
`model_cache_scope` system setting (`PUT /api/settings/model_cache_scope`, `{"value": "global"}`) still
works and applies to the local backend; either one set to `global` keeps every preset cached.

## Tradeoffs and limitations

- Switching presets mid-session costs a reload the next time you switch back, since the previous
  preset's models are evicted from RAM (not just VRAM) on the switch.
- Eviction under RAM pressure is LRU-based and can still evict a model you're about to reuse if
  enough other large loads intervene first.
- This is host-RAM caching only; it says nothing about whether a model is resident on the GPU at
  any given moment — that's a separate placement decision made at generation time.
