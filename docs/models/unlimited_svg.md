---
type: model
title: Unlimited-SVG
family_key: deepseek_ocr
modes: [vectorize]
spec:
  arch: DeepSeek-OCR fine-tune — SAM ViT-B and CLIP-L vision encoders, a linear projector, a DeepSeek-V2 mixture-of-experts decoder (12 layers, 64 routed + 2 shared experts, top-6)
  params: 3.34 B in total, about 0.5 B active per token
  latent: "none — the decoder writes SVG text token by token"
  vae: "none"
  te: "none — the vision encoders are part of the checkpoint and the prompt is fixed (<image> SVG:)"
  guidance: "none; greedy decoding, or temperature + top-p sampling with a seed"
  shift: null
  engine: native
files:
  - role: dit
    dir: models/diffusion_models
    note: one BF16 safetensors file, 6.21 GiB (6,672,547,088 bytes), vision encoders and decoder together
---

# Unlimited-SVG

Unlimited-SVG (`baidu/Unlimited-SVG`, MIT) redraws an image as a structured, editable SVG document.
It is a fine-tune of DeepSeek-OCR: the vision encoders read the whole image at 2048 pixels into
1,057 tokens, and a mixture-of-experts decoder writes the SVG. PotionUI runs it on the native
engine; the architecture, its numerics and the pipes are described in
[DeepSeek-OCR / Unlimited-SVG](deepseek_ocr.md). This page is about using it.

## Getting it

The **Unlimited-SVG Starter** recipe (`content/recipes/marketplace/unlimited-svg-starter.yml`)
installs the preset and downloads the one file it needs: `model-00001-of-000001.safetensors` from
`baidu/Unlimited-SVG` at snapshot `b639846504cd82058351bd2db65da17c4a848b6c`, saved as
`unlimited_svg_bf16.safetensors` with the diffusion models and checked against its sha256
`50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc`. A copy already on disk is found
by the recipe's indexing step instead of being downloaded again. The file is recognised from its
header as a `diffusion_model` of the `deepseek_ocr` family, and the preset's model picker lists only
that family.

## Presets & modes

<!-- modes:start -->
_Generated from the preset definitions by `scripts/model_modes_reference.py`; edit the presets, not this list._

- `vectorize`: Image to SVG
- `trace`: Trace to SVG

<!-- modes:end -->

`content/presets/marketplace/UnlimitedSVG` has two modes, neither with a prompt.

**Image to SVG** (`vectorize`) runs the model. Its pipeline is `media_loader` → `param_emitter` →
`model_loader/deepseek_ocr` → `generator/deepseek_ocr`; the generator emits each SVG as a vector
output of the gallery.

| Field | Default | What it does |
|---|---|---|
| Image | required | The image to redraw. Transparency is flattened onto white, the image is padded onto a grey 2048 px square and read whole, never tiled. |
| Image type | Diagram / CAD | Diagram / CAD decodes greedily: the same drawing on every run. Photo / illustration samples at the photo temperature with the seed. |
| Token budget | 30,000 (256 to 31,668) | The longest SVG allowed; 31,668 is what the model's 32,768 positions leave after 1,100 kept for the image and the prompt. Its KV cache is reserved up front, about 60 KiB per token. A drawing still open when it runs out fails. |
| Seed | -1 (random) | Only used by Photo / illustration. |
| Photo temperature (Advanced) | 0.6 | Sampling temperature for Photo / illustration. |
| Top P (Advanced) | 1.0 | Nucleus threshold for Photo / illustration. |
| Crop to the image (Advanced) | on | Crops the SVG's viewBox from the padded 1024 x 1024 square back to the image's own shape. |
| Decoder attention (Advanced) | Eager | Eager matches the reference token for token; SDPA is a few percent faster and may change the drawing. |
| Sharpen small images (Advanced) | off | An image under 1024 px is enlarged with Lanczos instead of the reference's bicubic padding and, when it is made of flat colors, snapped back to its own palette, so the model reads sharp edges. Changes the drawing; not measured against the reference yet. |
| Live preview (Advanced) | on | Shows the drawing as it is written, about twice a second: the SVG so far, closed and sanitized, replaces the previous one in the workbench. The kept SVG is the same either way. |

The live preview decodes the tokens written so far, cuts the text after its last complete tag,
closes the elements still open and sends the result as a temporary vector. Decoding and sanitizing
take about 3 ms at 2,000 tokens, 12 ms at 10,000 and 45 ms at 25,000 (measured on a CPU), and the
next preview waits until that cost is under 2% of the time spent, so a long drawing previews less
often instead of slowing down. Each new preview file replaces the previous one in temporary storage,
and the last one is removed when the generation ends.

**Trace to SVG** (`trace`) does not use the model: `media_loader` → `param_emitter` →
`vector_trace`. The `vector_trace` pipe reads the image's palette from the pixels inside flat areas,
so anti-aliasing shades along the edges do not count as colors, enlarges a small image with Lanczos
to about 1024 px, shrinks one larger than 2048 px on its long side to 2048 px, snaps every pixel to that palette and traces the result with
[vtracer](https://github.com/visioncortex/vtracer) (MIT or Apache-2.0). The SVG keeps the source
image's size, with the traced drawing in its viewBox. A 267 x 189 two-color emblem traces in about
150 ms on a CPU.

An image too detailed for the 2 MiB an SVG may weigh, such as a noisy scan, is traced again with half
the colors and four times the speckle size, up to three times. If it still does not fit, the mode
stops and says so: that image is a photo, and Image to SVG is the mode for it.

| Field | Default | What it does |
|---|---|---|
| Image | required | The image to trace; transparency is flattened onto white. |
| Most colors | 16 (2 to 64) | Upper limit on the palette. A black-on-white logo keeps 2 colors whatever the limit; lower it to merge close colors. |
| Outlines | Smooth | Smooth fits curves; Straight keeps segments, for pixel art and plans. |
| Speckle size (Advanced) | 4 | Shapes smaller than this many source pixels across are dropped as noise. |
| Corner angle (Advanced) | 60 | A turn sharper than this many degrees stays a corner. |

The two image types follow the model card: keep the temperature low (0 to 0.3) for CAD, diagrams,
charts and other images that need exact detail, raise it (0.5 to 0.8) for natural scenes and
photos to avoid repetitive loops. The preset uses 0 and 0.6.

## What it is good at

Observed on 13 images decoded greedily with these weights, outside PotionUI and before the native
port: all 13 gave a valid SVG, none was cut short.

| Image | Result |
|---|---|
| CAD drawings, charts, tables, flowcharts | Very good: geometry, text and layout come back faithfully, in a few hundred to a few thousand tokens |
| Photos | Stylized illustrations, not faithful traces |
| Dense dark interface screenshot | Invented content: text and widgets that are not in the image |
| Light logo on a transparent background | Disappears: transparency is flattened onto white before the model sees the image, so a white logo vanishes |
| Logos, emblems, icons with organic shapes | Redrawn, not traced: overlapping shapes and white strokes stand in for thin gaps, and small parts are guessed. Use Trace to SVG for an exact copy |

For a light logo with transparency, put it on a dark background first. For an interface
screenshot, check the result against the image; do not trust its text.

## Limits

- One image in, one SVG out; the prompt is fixed and there is no text instruction.
- The model always draws on the padded square (`viewBox="0 0 1024 1024"`); the crop is done
  afterwards from the image's size.
- The SVG is sanitised before it is kept: only allowlisted elements and attributes stay, links may
  only point inside the document, and an output with a DOCTYPE or entity declarations is refused,
  which fails the generation.
- Decoding is sequential: a long drawing takes time in proportion to its length.
- No quantised version; the model needs about 8.2 GiB of VRAM with the default budget.
- DeepSeek-OCR's other prompts (OCR to Markdown) and its tiled crop mode are not exposed.

## Hardware and speed

Measured on an RTX 4070 Ti (12 GB) under WSL2, torch 2.12.1, BF16, eager attention, CUDA-graphed
decode:

| Measure | Value |
|---|---|
| Peak VRAM while drawing, default budget of 30,000 tokens | 8.23 GiB |
| Peak VRAM with a 1,024-token budget | 7.26 GiB |
| Decode | 150 to 163 tokens/s on short drawings; 141 / 122 / 95 tokens/s near an 8k / 16k / 32k context |
| Time per image | 1.5 to 3.0 s for the four test images (210 to 452 tokens: a chart, a flowchart, an icon, a plate drawing) |
| Same, with 3 GB of VRAM already taken by something else | 151 to 163 tokens/s, unchanged |

A 10,000-token drawing therefore takes a little over a minute. Load time, time to first token and
the weights' own size are in [DeepSeek-OCR / Unlimited-SVG](deepseek_ocr.md). The generator frees VRAM held by
other models before it moves in; on a card where the weights, the KV cache for the budget and the
encode peak (about 1 GB) do not fit, lower the token budget.

## License

The weights are published under the MIT licence (Copyright 2026 Baidu) at `baidu/Unlimited-SVG`.
PotionUI ships the preset and the recipe, not the weights.
