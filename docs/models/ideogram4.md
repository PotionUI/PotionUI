---
type: model
title: Ideogram 4.6
family_key: ideogram4
modes: [txt2img, edit]
spec:
  arch: Single-stream DiT (34 blocks, hidden size 4608, 18 heads of 256, SwiGLU 12288, scale-only tanh-gated AdaLN, interleaved 3-axis MRoPE)
  latent: FLUX 2 VAE latent packed 2x2 into 128 channels (16x downscale), normalised with Ideogram's own per-channel statistics
  vae: flux2_ae (the FLUX 2 / MOSS-Image file)
  te: Qwen3-VL-8B, 13 hidden layers concatenated per token (53,248 features)
  guidance: "none (distilled to 12 steps, one pass per step)"
  shift: "resolution-aware logit-normal schedule (mu 1.25, std 2.25, alpha 0.25)"
  engine: native
files:
  - role: dit
    dir: models/diffusion_models
    note: int8 ConvRot or bf16 from ideogram-ai/Ideogram-4.6-dev-Comfy (gated)
  - role: text_encoder
    dir: models/text_encoders
    note: Qwen3-VL-8B, int8 ConvRot or bf16, the Qwen-Image 2.1 files
  - role: vae
    dir: models/vae
    note: flux2-vae.safetensors, shared with MOSS-Image and FLUX 2
---

# Ideogram 4.6

Ideogram 4.6 dev (`src/platform/runtime/native/arch/ideogram4/`) is Ideogram's open-weight image model, built for precise editing and lettering. It does text to image and editing with one or more reference images. It is distilled to 12 steps without classifier-free guidance, so there is no guidance scale and no negative prompt, and it renders any size up to 4096×4096 pixels in total.

## Files & detection

`ideogram-ai/Ideogram-4.6-dev-Comfy` ships two DiT files with one architecture, both **gated** (accept the agreement on the model page and give the `huggingface-provider` plugin a token):

- `ideogram_4.6_bf16.safetensors`: 18.6 GB.
- `ideogram_4.6_int8_convrot.safetensors`: 9.6 GB. The block projections (`attention.qkv`, `attention.o`, `feed_forward.w1/w2/w3` and, in Ideogram 4.0's file of the same format, `adaln_modulation`) are int8 ConvRot with group 256; everything else keeps its source precision.

A DiT is recognised as Ideogram when it has `embed_image_indicator.weight` and `llm_cond_proj.weight`. Ideogram 4.6 adds `ref_latent_proj` (512 → 4608) and `reference_latent_indicator`; a file without them is Ideogram 4.0, which is detected and named but refused: 4.0 needs a separate unconditional model and 20 to 48 guided steps, and this preset runs 4.6 only. The ComfyUI layout (fused `attention.qkv`, `attention.o`) loads as is; a bf16 file in the diffusers layout (`to_q/to_k/to_v`, `to_out.0`) is fused at load. A quantised file with split q/k/v is refused, as Ideogram's own loader refuses it.

The text encoder is Qwen3-VL-8B: the `qwen3vl_8b_int8_convrot` or `qwen3vl_8b_bf16` file Qwen-Image 2.1 uses (the same bytes Ideogram ships). Ideogram concatenates the output of decoder layers 0, 3, 6, …, 33 and 35, without the final norm, interleaved per hidden unit (feature `h·13 + layer`). It is cached under its own key (`|ideogram4`), so it never returns Qwen-Image 2.1's last-layer features.

The VAE is the FLUX 2 file (`flux2-vae.safetensors`). Ideogram does not use the VAE's batch-norm statistics: its latents are normalised with its own 128 shift and scale values (one per 2×2 patch slot and channel, `arch/ideogram4/latents.py`, from Ideogram's code). The generator undoes the file's batch norm and applies Ideogram's, so whichever statistics the VAE file carries, the model sees the same latents.

## Presets & modes

<!-- modes:start -->
_Generated from the preset definitions by `scripts/model_modes_reference.py`; edit the presets, not this list._

- `txt2img`: Text to Image
- `edit`: Edit

<!-- modes:end -->

The shipped **Ideogram 4.6** preset has `txt2img` and `edit`. The pipes are `model_loader/ideogram4` and `generator/ideogram4`.

**Edit** takes up to ten images in order. Image 1 is the image being edited. The text encoder reads only the prompt (Ideogram's edit template has no assistant turn); the generator VAE-encodes each image, scaled down to at most 4096×4096 pixels with sides in steps of 32, into reference tokens that each hold a 4×4 patch of latent (512 values) placed between the prompt and the image being generated. All images together may use at most 20,480 reference tokens; a larger request is refused with the sizes it needed. *Same size as image 1* (on by default) generates at image 1's size snapped to 32 and resizes the result to its exact size; *Keep unchanged pixels* (on by default) then copies back from image 1 the pixels the edit left alone, Ideogram's "snapback", so repeated edits do not drift.

**Prompts.** The model reads plain prompts, but it was trained on structured JSON captions and follows them more closely. The preset sets `vars.literal_json_prompts`, so a prompt that is a whole JSON object reaches the model untouched instead of being read as dynamic-prompt syntax. The preset's `llm.guide` tells the assistant to write the text-to-image caption (`high_level_description`, `style_description`, `compositional_deconstruction`) and, for an edit, the instruction caption (`instruction_caption` with its five lists), in PotionUI's own words. Ideogram's magic-prompt LoRA and its system prompts are not bundled.

## LoRA

Both modes have a LoRA tab. The loader applies LoRAs to the DiT when it loads (`build_ideogram4_lora_key_map` in `src/platform/runtime/native/lora/key_mapping.py`): ComfyUI and ai-toolkit keys (`diffusion_model.layers.N.attention.qkv`, `.attention.o`, `.feed_forward.w1/w2/w3`, `.adaln_modulation`) map one to one, and diffusers keys (`attention.to_q/to_k/to_v`, `attention.to_out.0`) land on the matching row slices of the fused `qkv` and on `o`. Changing LoRAs reloads the DiT file.

## Sampling

Twelve Euler steps on Ideogram's logit-normal schedule (`ideogram_logit_normal`): the mean is `mu + alpha·ln(pixels / 512²)` with mu 1.25, std 2.25 and alpha 0.25, clamped to log-SNR −15…18, so the schedule starts at sigma 0.99988 and ends at 0.00055 as Ideogram's sampler does. The model is called with `t = 1 − sigma`, rounded to the model's precision before the time embedding, and its output is negated to the engine's velocity sign. The packed sequence is `[text | references | image]`: text tokens at positions (k, k, k); reference tokens continue from the text, each image one position past the previous one's longest side; image tokens at (65536, 65536 + row, 65536 + column). The rotary table is built in float32 because those positions collapse in bfloat16.

Resolutions are multiples of 16, each side 256 to 8192 pixels, at most 4096×4096 pixels in total, aspect up to 6:1. The preset lists Ideogram's recommended sizes from 1 to 16 megapixels; 1024×1024 is the default.

## Memory

Estimates, not measured. The int8 DiT (9.6 GB) stays resident on a 16 GB card and the int8 text encoder (9.4 GB) is swapped in only when the prompt changes; on 24 GB and above both stay resident. Activations grow with the token count: about 4,600 tokens at 1 MP, 17,000 at 4 MP and 66,000 at 16 MP, where attention dominates. The bf16 DiT streams part of its blocks from system RAM on smaller cards. Caching the three files takes about 19.3 GB of system RAM with the int8 files.

An fp8 DiT for Ada and Blackwell fp8 matmuls can be made locally from the bf16 file with Model Tools (the `ideogram4` keep list leaves the embeddings, AdaLN, input and output projections in bf16 and quantises the block attention and feed-forward). Ideogram's own `Ideogram-4.6-dev-fp8` repo uses a per-row scale layout in sharded diffusers files, which this engine does not load.

## Limitations

- **No GPU run has been performed.** The transformer, packing, reference tokens and latent statistics are checked on CPU against Ideogram's own code with tiny dimensions; nothing has run with real weights.
- Steps, sampler and guidance are fixed; other step counts follow the schedule but are untested.
- Ideogram 4.0 files are refused, and the magic-prompt LoRA is not supported.
- **The weights are under a non-commercial agreement.** Ideogram 4.6 is published under the Ideogram 4.6 Non-Commercial Model Agreement, not an open-source license. It allows non-commercial use, and commercial use (including of the generated images) only while your annual revenue together with your affiliates is under US$1,000,000; if you run the model for an employer or client, their revenue must be under that limit too. Offering the model or its functionality to others commercially as an API, hosting or inference service, or selling access to the weights, needs a separate written agreement with Ideogram; people who use your own product through its interface, without a copy of the model or programmatic access, do not make it such a service. Outputs may not train a competing model, outputs must be disclosed as AI-generated where the law requires it, and the model's watermarks and safety measures must not be removed. Redistribution needs the agreement and the NOTICE line "Ideogram 4.6 is provided under and subject to the Ideogram Non-Commercial Model Agreement available at https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL. All rights reserved. Copyright © Ideogram, Inc." Ideogram claims no rights over outputs. PotionUI ships no weights. The architecture is ported from Ideogram's own code (Apache-2.0), which carries none of these terms.
