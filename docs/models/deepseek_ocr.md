---
title: DeepSeek-OCR / Unlimited-SVG
category: Presets / Models
---

# DeepSeek-OCR / Unlimited-SVG (native architecture)

`src/platform/runtime/native/arch/deepseek_ocr/` ports the DeepSeek-OCR architecture to the native
engine. The target checkpoint is `baidu/Unlimited-SVG`, a fine-tune of DeepSeek-OCR that turns an
image into an SVG document: one safetensors file, BF16, 6.21 GiB, 3.34 B parameters, MIT licence.
The engine detects it as the `deepseek_ocr` family, and the `model_loader/deepseek_ocr` and
`generator/deepseek_ocr` pipes drive it (see "Engine and pipes" below). The preset and the recipe
are described in [Unlimited-SVG](unlimited_svg.md).

## What the model is

| Part | Shape | Module |
|---|---|---|
| SAM ViT-B | 12 blocks, width 768, 12 heads, patch 16, windows of 14, global blocks 2/5/8/11, decomposed relative positions, neck to 256 channels, two stride-2 convolutions to 1024 channels | `sam.py` |
| CLIP-L | 24 layers, width 1024, 16 heads, `quick_gelu`, no patch embedding at run time: SAM's 1024-channel map is its token grid | `clip.py` |
| Projector | one linear layer, 2048 (CLIP + SAM channels) to 1280 | `projector.py` |
| Language model | DeepSeek-V2, 12 layers, hidden 1280, 10 heads of 128, plain multi-head attention (no MLA), RoPE theta 10000, layer 0 dense (6848), layers 1 to 11 MoE: 64 routed experts of 896, 2 shared, greedy softmax top-6, no renormalisation, vocabulary 129,280, 32,768 positions | `lm.py` |

Unlimited-SVG's input is fixed (`preprocess.py`): the EXIF orientation is applied, 16-bit greyscale
(`I;16`) is scaled to 8 bits, transparency is flattened onto white, and the image is padded onto a
square grey canvas (127) at 2048 pixels with bicubic resampling, normalised to [-1, 1], never tiled.
At 2048 the SAM grid is 128 x 128, CLIP sees 32 x 32 tokens, and the prompt holds 32 rows of 32
image tokens each followed by an `image_newline` token, then a `view_seperator` token: 1,057 image
tokens. The prompt is `<BOS>`, those tokens, then ` SVG:` (`tokenizer.py`, 1,060 ids, from the
vendored `text_encoders/assets/deepseek_ocr_tokenizer/tokenizer.json`). The output is always an SVG
with `viewBox="0 0 1024 1024"` covering the padded square.

## Detection and loading

`detect.py` recognises a checkpoint by five keys (SAM patch embedding, CLIP class embedding,
projector, view separator, token embeddings) and reads what the shapes fix: SAM width, depth and
head width (from `rel_pos_h`), the global blocks (those whose relative table spans the whole
pretraining grid), the window size, CLIP width and grid, the projector, the dense and MoE layers,
the expert counts and widths. It cannot read the LM head count or the experts per token from
shapes; `load_deepseek_ocr` takes them from `config.json` beside the weights when that file is a
DeepSeek-OCR one (`model_type` `deepseek_vl_v2`, or `architectures` naming `DeepseekOCRForCausalLM`
or `UnlimitedSVGForCausalLM`, with a `language_config`), and otherwise assumes heads of 128 and 6
experts per token, DeepSeek-OCR's layout. Any other `config.json` is ignored. A checkpoint that
lacks a tensor detection needs, a config that contradicts the weights, multi-head latent attention,
RoPE scaling and non-greedy or non-softmax routing are refused with a `ValueError`.

The load allowlist (`DEEPSEEK_OCR_SPEC`) is exact: every checkpoint key must map to a parameter and
every parameter must be in the checkpoint. The tolerated extra keys are
`model.vision_model.embeddings.position_ids`, a buffer other DeepSeek-OCR exports save, and the
quantisation sidecars and `model_sampling.*` schedule buffer that every native family tolerates.

## Numerics

The reference runs under `torch.autocast("cuda", dtype=torch.bfloat16)` with
`attn_implementation="eager"`. The port reproduces what autocast does instead of relying on it:

- every layer norm computes in float32; in CLIP the residual stream therefore stays float32, as in
  the reference, and the CLIP output is float32;
- the reference's `quick_gelu` is a TorchScript function, which autocast runs entirely in float32;
- `LayerNorm2d` in the SAM neck squares and divides in float32 after a bfloat16 mean;
- the MoE gate logits are a bfloat16 matrix product, then a float32 softmax;
- RoPE frequencies are computed on the CPU in float32, as the reference does at construction
  (computing them on the GPU changes the last bit and was enough to change tokens), and are
  recomputed after every move or cast of the module, so `.to(torch.bfloat16)` does not round them.

The LM attention defaults to `eager`, the reference's: bfloat16 scores divided by the square root of
the head width, float32 softmax. `set_attention("sdpa")` switches to the engine's dispatcher with
the SDPA backend; it is as fast here and mathematically the same, but its rounding differs and greedy
outputs drift from the reference after 69 to 122 tokens.

The global SAM blocks at 2048 would need a relative-position bias of 12 x 16,384 x 16,384 bfloat16
values (6 GiB). `SamAttention` builds it for `query_rows` rows of the token grid at a time and runs
attention on that band of queries; the result is bit-identical to the full bias whatever the band
(`DEFAULT_QUERY_ROWS = 16`). Window blocks are small and are not split.

## Decoding

Prefill and prompts of several tokens go through the reference's MoE dispatch: sort the token-expert
pairs, read the per-expert counts on the host, run each used expert on its rows. That is one host
sync per MoE layer and several hundred small kernel launches per token, about 55 tokens/s. The
single-token step avoids both:

- **Stacked experts.** Each MoE layer's 64 `gate_proj`, `up_proj` and `down_proj` weights are held as
  one `[experts, out, in]` tensor per projection, and each expert's parameter is a view of its row,
  so the checkpoint keys, the state dict and the memory are unchanged. The stacks are a plain
  attribute (`MoE.stacks`), not a buffer or a parameter: `parameters()`, `module_size_gb` and the
  partial-residency streamer count each expert once. `load_deepseek_ocr` stacks while it reads the
  checkpoint; any other load leaves the experts as they are until the first single-token step packs
  them (`MoE.pack_experts`). Any `_apply` (`.to(device)`, `.to(dtype)`, `.half()`) and
  `release_derived_caches` drop the stacks, so a move converts each expert once and the next step
  repacks on the new device. Experts with LoRA deltas, a cast-on-forward, streamed or quantised
  layout are not packed and take the dispatch path. A token's six experts are gathered on the GPU by
  index, with no host sync, and run the same `F.linear` calls as the dispatch path: the result is
  bit-identical.
- **CUDA graphs.** `DecodeGraph` captures everything between two attention cores (embedding, norms,
  projections, RoPE, the KV write, the MoE, the LM head) as 13 graphs sharing one memory pool. The
  attention core, whose key length grows every step, runs outside the graphs between two replays.
  The graphs are captured at the first decode step of each `generate` call (45 to 65 ms), because
  they bake in the addresses of that call's KV cache. Before every replay `DecodeGraph.step` checks
  that the decoder weights it reads are still the same tensors at the same addresses (the packed
  stacks by identity); if the model was moved or offloaded during the generation it raises
  `WeightsMovedError` instead of replaying kernels on freed memory. The graphed decode reproduces the
  stepped decode token for token, greedy and sampled, eager and SDPA.

`generate`:

- `GenerationParams.max_new_tokens` defaults to 30,000, the model card's budget. The KV cache is
  allocated for the whole prompt plus budget before prefill: 31,060 tokens, 1.78 GiB, for the
  default.
- `temperature` must be finite and non-negative, `top_p` finite in (0, 1]; 0 decodes greedily.
- `on_token(step, token)` is called once per returned token; a stop id is neither returned nor
  reported. `should_stop(token)` ends the generation after a token, which is kept.
- Cancellation is checked before each step and between the layers of an eager step; the
  `SamplingCancelled` it raises carries the step it stopped at.
- The cache and the graphs are released when generation ends, including on an exception.

## Parity

`tests/platform/runtime/native/arch/fixtures/deepseek_ocr/` holds four synthetic drawings (a
flowchart, a bar chart, an icon and a plate drawing, drawn by `make_reference.py --draw`) and
`reference.json`, produced by the reference code with `transformers` 4.46.3 and `trust_remote_code`
in an isolated venv on torch 2.12.1, the version `constraints.txt` pins. For each image it records
the hash of the padded pixels, sampled values of the SAM, CLIP and projector outputs, the prompt
ids, the greedy output (all four end with EOS, after 211 to 453 tokens), the decoded text and the
top-5 logits of the first steps. The reference's vision encoder does not fit beside its own weights
on a 12 GB card, so the script runs it first with the language model on the CPU, then replays those
outputs through the reference's own forward. To regenerate:

```
<venv with transformers 4.46.3>/bin/python -I make_reference.py --model-dir <snapshot> --fixture-dir <checkout>/tests/platform/runtime/native/arch/fixtures/deepseek_ocr --tokens 512
```

`test_parity_gpu.py` needs `POTIONUI_GPU_TESTS=1`, `POTIONUI_MODEL_TESTS=1` and
`POTIONUI_DEEPSEEK_OCR_WEIGHTS` set to the safetensors file. On the fixture's torch it requires exact
equality: the sampled vision features, the first-token top-5 logits, and the whole greedy output of
every image in eager mode. On another torch version it falls back to tolerances (2 %, 5 % and 10 %
relative error on the vision features, 32 shared greedy tokens): with torch 2.6 the reference
itself diverges from its torch 2.12 run after 67 to 131 tokens.

## Memory and speed

RTX 4070 Ti 12 GB under WSL2, torch 2.12.1+cu130, model resident in BF16, graphed decode:

| Measure | Value |
|---|---|
| Weights | 6.21 GiB (3.336 B parameters) |
| `load_deepseek_ocr` straight to the GPU | peak 6.44 GiB; 1.9 s with the file in the page cache |
| Encode activation peak at 2048, query bands of 16 rows | 0.92 GiB, 0.3 s (6.31 GiB without bands) |
| KV cache, 60 KiB per token | 0.47 GiB at 8k, 0.94 GiB at 16k, 1.88 GiB at 32k tokens |
| Time to first token (encode + 1,060-token prefill) | 0.35 to 0.37 s once warm |
| Decode, short context | eager 160 tokens/s, SDPA 165 (stepped, without graphs: 55 to 70) |
| Decode near a full 8k / 16k / 32k cache, eager | 141 / 122 / 95 tokens/s |
| Peak while generating, cache for 1,024 / 30,000 new tokens | 7.2 / 8.2 GiB |

## Engine and pipes

The family is registered like the other native models:

- `model_headers/signatures.py` recognises a DeepSeek-OCR file from the five signature keys
  (`DEEPSEEK_OCR_SIGNATURE_KEYS`) and returns `FamilyMatch("deepseek_ocr")`, without torch. The
  `core.native_dit` classifier is at version 3, so files indexed before the family existed are
  classified again.
- `detect_unet_config` sends a state dict that has the SAM patch embedding and the projector to
  `detect_deepseek_ocr_config`, and turns a partial or contradictory checkpoint into
  `NativeEngineUnsupportedError`. It reads no `config.json`, so it uses DeepSeek-OCR's own head
  width (128) and experts per token (6).
- `arch_registry` holds the `deepseek_ocr/deepseek_ocr_3b` spec, which is also the load allowlist
  `load.py` uses. `NativeEngineLoader.load(path, "diffusion_model")` builds `DeepseekOcrModel` like
  any DiT: read to the CPU, built on the meta device, assign-loaded through `load_into_module`,
  moved to the GPU by `NativeModel.move_to`. The experts are packed by the first single-token step
  on the GPU, not at load.

Two pipes use it:

- `model_loader/deepseek_ocr` takes one `model` file, loads it through the engine with load-time fp8
  quantisation off (the auto policy would also quantise the experts and the 129,280-row LM head, a
  path this family has not been checked on), refuses any other family, attaches the vendored
  tokenizer and outputs a `DeepseekOcrModelBundle` whose model is held weakly by the `MODELS`
  lifecycle service, as the other bundles are. It reads the VRAM budget from the `GPU` service and
  `vram_limit_gb`, like the other loaders. When the BF16 file fits that budget it builds the standard
  ops: handed the budget, `plan_placement` can pick `manual_cast` for headroom the generator does not
  need (it keeps every weight on the GPU while it decodes), and under `manual_cast` the experts are
  never packed and decoding falls to about 55 tokens/s. A budget the file does not fit goes to
  placement as is. The configured cap (the backend's VRAM cap and `vram_limit_gb`, without the
  free-memory term) rides on the bundle for the generator. It has no `dtype` option.
- `generator/deepseek_ocr` takes the bundle and one or more `IMAGE` inputs. A need over the
  bundle's VRAM cap fails before anything moves. Before moving the model it asks the residency registry to offload other models until its need fits in free VRAM: the
  weights, the KV cache for 1,100 prompt tokens plus `max_new_tokens` (at most 31,668, which with
  the prompt fills the 32,768 positions), 1 GB for the encode peak and
  `minimum_inference_memory_gb()`. For each image it encodes, prompts with `<image> SVG:` and
  decodes, greedy by default, with progress every 64 tokens and cancellation between steps. Greedy
  decoding ignores the seed, so no seed is reported then: no `SeedGenerationOutput`, a `None` seed on
  the vector and an empty `seed` output. Decoding stops where the first `<svg>` element closes,
  counting nested `<svg>` start and end tags (a self-closing one counts as both), so a drawing with an
  inner `<svg>` is not cut at the inner `</svg>`. Tags inside comments, CDATA sections and quoted
  attribute values are not counted. If the model stops on its own while the count is still open, the
  drawing runs to the last `</svg>`. The generator keeps that element, crops its viewBox
  back to the source image's own rectangle (`crop_to_image`, on by default; a drawing without a
  valid viewBox is cropped in its own `width` x `height`, otherwise in the model's 1024 x 1024
  view; only `viewBox`, `width` and `height` change, so geometry outside the crop stays in the file
  and is merely not shown), sanitises it with `sanitize_svg`, and emits it at once as a `VectorGenerationOutput` in
  its own `GalleryGenerationOutput`, so an error or a cancellation on a later image keeps the
  earlier drawings. A drawing still open when `max_new_tokens` runs out, an output with no complete
  `<svg>` element, one the sanitizer refuses, or an image too elongated to pad fails with an
  explanation. `attention` picks eager (the default, reference-exact) or SDPA for this run only. The
  model goes back to the CPU when the generator ends, on success or failure, an out-of-memory move
  included.

## Limits

- The generator does not expose DeepSeek-OCR's other prompts (OCR to Markdown).
- `media_loader` converts an image to 8-bit RGB itself before the generator sees it, so the 16-bit
  scaling of `preprocess.py` only serves a caller that hands the architecture a 16-bit image.
- The engine has no residency pin: another thread can still offload the model during a generation,
  which then stops with `WeightsMovedError`.
- Partial residency (streamed experts) works through the dispatch path but was not measured; on a
  12 GB card the model sits resident.
- DeepSeek-OCR's crop mode (tiled local views beside the global view) is not ported; Unlimited-SVG
  never uses it.
- Batch size is 1, and there is no quantised path.
- The original `deepseek-ai/DeepSeek-OCR` checkpoint has the same key layout but was not loaded.
