from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from .config import DEEPSEEK_OCR

__all__ = [
    "HF_ARCHITECTURES",
    "HF_MODEL_TYPE",
    "SIGNATURE_KEYS",
    "detect_deepseek_ocr_config",
    "is_deepseek_ocr_checkpoint",
    "is_deepseek_ocr_hf_config",
]

HF_MODEL_TYPE = "deepseek_vl_v2"
HF_ARCHITECTURES = frozenset({"DeepseekOCRForCausalLM", "UnlimitedSVGForCausalLM"})

SAM_PREFIX = "model.sam_model."
CLIP_PREFIX = "model.vision_model."
LM_PREFIX = "model.layers."

SIGNATURE_KEYS = (
    "model.sam_model.patch_embed.proj.weight",
    "model.vision_model.embeddings.class_embedding",
    "model.projector.layers.weight",
    "model.view_seperator",
    "model.embed_tokens.weight",
)

_DEFAULT_LM_HEAD_DIM = 128
_DEFAULT_CLIP_HEAD_DIM = 64
_DEFAULT_EXPERTS_PER_TOKEN = 6


def is_deepseek_ocr_checkpoint(keys: Iterable[str]) -> bool:
    present = set(keys)
    return all(key in present for key in SIGNATURE_KEYS)


def _indices(keys: Iterable[str], pattern: str) -> list[int]:
    expression = re.compile(pattern)
    found = set()
    for key in keys:
        match = expression.match(key)
        if match:
            found.add(int(match.group(1)))
    return sorted(found)


def _count(keys: Iterable[str], pattern: str) -> int:
    found = _indices(keys, pattern)
    if found != list(range(len(found))):
        raise ValueError(f"block indexes matching {pattern!r} are not contiguous from 0: {found}")
    return len(found)


def is_deepseek_ocr_hf_config(hf_config: Any) -> bool:
    if not isinstance(hf_config, Mapping) or not isinstance(hf_config.get("language_config"), Mapping):
        return False
    architectures = hf_config.get("architectures")
    named = isinstance(architectures, (list, tuple)) and bool(HF_ARCHITECTURES.intersection(map(str, architectures)))
    return hf_config.get("model_type") == HF_MODEL_TYPE or named


def _language_config(hf_config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return hf_config["language_config"] if is_deepseek_ocr_hf_config(hf_config) else {}


def detect_deepseek_ocr_config(
    shapes: Mapping[str, tuple[int, ...]],
    hf_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        return _detect(shapes, hf_config)
    except (KeyError, IndexError, TypeError, ArithmeticError) as exc:
        raise ValueError(
            f"not a complete DeepSeek-OCR checkpoint or config: {type(exc).__name__}: {exc}"
        ) from exc


def _detect(shapes: Mapping[str, tuple[int, ...]], hf_config: Mapping[str, Any] | None) -> dict[str, Any]:
    keys = list(shapes)
    if not is_deepseek_ocr_checkpoint(keys):
        missing = [key for key in SIGNATURE_KEYS if key not in shapes]
        raise ValueError(f"not a DeepSeek-OCR checkpoint: missing {missing}")

    patch = shapes[SAM_PREFIX + "patch_embed.proj.weight"]
    sam_width, _, sam_patch, _ = (int(v) for v in patch)
    sam_depth = _count(keys, r"model\.sam_model\.blocks\.(\d+)\.")
    pos = shapes[SAM_PREFIX + "pos_embed"]
    sam_grid = int(pos[1])
    rel_lengths = [int(shapes[f"{SAM_PREFIX}blocks.{i}.attn.rel_pos_h"][0]) for i in range(sam_depth)]
    sam_head_dim = int(shapes[SAM_PREFIX + "blocks.0.attn.rel_pos_h"][1])
    global_length = 2 * sam_grid - 1
    global_indexes = tuple(i for i, length in enumerate(rel_lengths) if length == global_length)
    window_lengths = {length for length in rel_lengths if length != global_length}
    if len(window_lengths) > 1:
        raise ValueError(f"SAM blocks disagree on their window size: rel-pos lengths {sorted(window_lengths)}")
    window_size = (window_lengths.pop() + 1) // 2 if window_lengths else 0
    neck = _indices(keys, r"model\.sam_model\.neck\.(\d+)\.weight")
    out_chans = int(shapes[f"{SAM_PREFIX}neck.{neck[0]}.weight"][0])
    downsample = tuple(
        int(shapes[f"{SAM_PREFIX}net_{i}.weight"][0])
        for i in _indices(keys, r"model\.sam_model\.net_(\d+)\.weight")
    )

    clip_width = int(shapes[CLIP_PREFIX + "embeddings.class_embedding"][0])
    clip_patch = int(shapes[CLIP_PREFIX + "embeddings.patch_embedding.weight"][-1])
    clip_positions = int(shapes[CLIP_PREFIX + "embeddings.position_embedding.weight"][0])
    clip_grid = int(round((clip_positions - 1) ** 0.5))
    if clip_grid * clip_grid + 1 != clip_positions:
        raise ValueError(f"CLIP position table of {clip_positions} rows is not a square grid plus a class token")
    clip_layers = _count(keys, r"model\.vision_model\.transformer\.layers\.(\d+)\.")
    clip_mlp = int(shapes[CLIP_PREFIX + "transformer.layers.0.mlp.fc1.weight"][0])

    projector = shapes["model.projector.layers.weight"]
    hidden_size = int(projector[0])
    projector_input = int(projector[1])
    vocab_size, embed_width = (int(v) for v in shapes["model.embed_tokens.weight"])
    if embed_width != hidden_size:
        raise ValueError(f"projector width {hidden_size} != token embedding width {embed_width}")

    num_layers = _count(keys, r"model\.layers\.(\d+)\.")
    dense = [i for i in range(num_layers) if f"{LM_PREFIX}{i}.mlp.gate_proj.weight" in shapes]
    moe = [i for i in range(num_layers) if f"{LM_PREFIX}{i}.mlp.gate.weight" in shapes]
    if sorted(dense + moe) != list(range(num_layers)):
        raise ValueError(f"LM layers are neither dense nor MoE: dense {dense}, MoE {moe}")
    first_dense_replace = len(dense) if dense == list(range(len(dense))) else 0
    if dense != list(range(first_dense_replace)):
        raise ValueError(f"dense LM layers {dense} do not all precede the MoE layers")
    intermediate = int(shapes[f"{LM_PREFIX}{dense[0]}.mlp.gate_proj.weight"][0]) if dense else 0
    if moe:
        first_moe = moe[0]
        routed = _count(keys, rf"model\.layers\.{first_moe}\.mlp\.experts\.(\d+)\.")
        moe_intermediate = int(shapes[f"{LM_PREFIX}{first_moe}.mlp.experts.0.gate_proj.weight"][0])
        shared_key = f"{LM_PREFIX}{first_moe}.mlp.shared_experts.gate_proj.weight"
        shared = int(shapes[shared_key][0]) // moe_intermediate if shared_key in shapes else 0
    else:
        routed, moe_intermediate, shared = 0, 0, 0

    language = _language_config(hf_config)
    if language.get("use_mla"):
        raise ValueError("multi-head latent attention (use_mla) is not supported by the DeepSeek-OCR port")
    if str(language.get("topk_method", "greedy")) not in ("greedy", "gready"):
        raise ValueError(f"MoE routing {language.get('topk_method')!r} is not supported, only greedy top-k")
    if str(language.get("scoring_func", "softmax")) != "softmax":
        raise ValueError(f"MoE scoring {language.get('scoring_func')!r} is not supported, only softmax")
    if language.get("rope_scaling"):
        raise ValueError("RoPE scaling is not supported by the DeepSeek-OCR port")
    if int(language.get("moe_layer_freq", 1)) < 1:
        raise ValueError(f"config.json says moe_layer_freq={language['moe_layer_freq']}, which must be at least 1")
    q_out = int(shapes[f"{LM_PREFIX}0.self_attn.q_proj.weight"][0])
    k_out = int(shapes[f"{LM_PREFIX}0.self_attn.k_proj.weight"][0])
    heads = int(language.get("num_attention_heads", q_out // _DEFAULT_LM_HEAD_DIM))
    if heads <= 0 or q_out % heads:
        raise ValueError(f"q_proj width {q_out} is not a multiple of {heads} heads")
    head_dim = q_out // heads
    if head_dim % 2 or k_out % head_dim:
        raise ValueError(f"a head width of {head_dim} does not fit q_proj {q_out} and k_proj {k_out}")
    kv_heads = k_out // head_dim
    for key, found in (
        ("hidden_size", hidden_size), ("num_hidden_layers", num_layers), ("vocab_size", vocab_size),
        ("num_key_value_heads", kv_heads), ("head_dim", head_dim), ("n_routed_experts", routed),
        ("moe_intermediate_size", moe_intermediate), ("first_k_dense_replace", first_dense_replace),
    ):
        if key in language and language[key] is not None and int(language[key]) != found:
            raise ValueError(f"config.json says {key}={language[key]} but the weights give {found}")

    return {
        "image_model": DEEPSEEK_OCR,
        "arch_type": DEEPSEEK_OCR,
        "sam": {
            "width": sam_width,
            "depth": sam_depth,
            "heads": sam_width // sam_head_dim,
            "patch_size": sam_patch,
            "image_size": sam_grid * sam_patch,
            "window_size": window_size,
            "global_attn_indexes": global_indexes,
            "mlp_dim": int(shapes[SAM_PREFIX + "blocks.0.mlp.lin1.weight"][0]),
            "out_chans": out_chans,
            "downsample_channels": downsample,
        },
        "clip": {
            "width": clip_width,
            "layers": clip_layers,
            "heads": clip_width // _DEFAULT_CLIP_HEAD_DIM,
            "mlp_dim": clip_mlp,
            "image_size": clip_grid * clip_patch,
            "patch_size": clip_patch,
        },
        "lm": {
            "hidden_size": hidden_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "intermediate_size": intermediate,
            "moe_intermediate_size": moe_intermediate,
            "n_routed_experts": routed,
            "n_shared_experts": shared,
            "num_experts_per_tok": int(
                language.get("num_experts_per_tok", min(_DEFAULT_EXPERTS_PER_TOKEN, routed) if routed else 0)
            ),
            "first_k_dense_replace": first_dense_replace,
            "moe_layer_freq": int(language.get("moe_layer_freq", 1)),
            "routed_scaling_factor": float(language.get("routed_scaling_factor", 1.0)),
            "norm_topk_prob": bool(language.get("norm_topk_prob", False)),
            "vocab_size": vocab_size,
            "rms_norm_eps": float(language.get("rms_norm_eps", 1e-6)),
            "rope_theta": float(language.get("rope_theta", 10000.0)),
            "max_position_embeddings": int(language.get("max_position_embeddings", 32768)),
        },
        "projector_input": projector_input,
        "image_size": 2048,
    }
