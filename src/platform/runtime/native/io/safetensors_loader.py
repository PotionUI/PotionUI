"""Single entry point for loading model weights from disk.

v1 supports safetensors only (``.safetensors`` / ``.sft``). GGUF and pickle
(``.pt``/``.ckpt``) are explicitly rejected — the native engine never runs
untrusted pickle and GGUF dequant is a later slice.
"""

from __future__ import annotations

import json
import logging
import struct
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from src.platform.runtime.model_headers.signatures import detect_denoiser_prefix

from ..errors import NativeEngineUnsupportedError
from . import weight_reader
from .quant_formats import extract_convrot_config, parse_comfy_quant

logger = logging.getLogger(__name__)

_SAFETENSORS_SUFFIXES = {".safetensors", ".sft"}
_DESCRIPTOR_SUFFIX = ".comfy_quant"
CONVROT_W4A4 = "convrot_w4a4"


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    nibbles = packed.view(torch.uint8).to(torch.int16)
    codes = torch.stack((nibbles & 0x0F, nibbles >> 4), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return (codes - ((codes & 0x08) << 1)).to(torch.int8)


def _int8_convrot_descriptor(groupsize: int) -> torch.Tensor:
    raw = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": groupsize})
    return torch.tensor(list(raw.encode("utf-8")), dtype=torch.uint8)


def expand_int4_layers(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    for key in [k for k in state_dict if k.endswith(_DESCRIPTOR_SUFFIX)]:
        conf = parse_comfy_quant(state_dict[key])
        if conf is None or conf.get("format") != CONVROT_W4A4:
            continue
        base = key[: -len(_DESCRIPTOR_SUFFIX)]
        weight = state_dict.get(base + ".weight")
        scale = state_dict.get(base + ".weight_scale")
        if weight is None or scale is None:
            raise NativeEngineUnsupportedError(f"int4 layer '{base}' is missing its weight or weight_scale")
        _, groupsize = extract_convrot_config(conf, base)
        state_dict[base + ".weight"] = unpack_int4(weight)
        state_dict[base + ".weight_scale"] = scale.to(torch.float32).reshape(-1, 1)
        state_dict[key] = _int8_convrot_descriptor(groupsize)
    return state_dict


def _require_safetensors(path: str | Path) -> Path:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in _SAFETENSORS_SUFFIXES:
        raise NativeEngineUnsupportedError(
            f"native engine loads safetensors only; got '{suffix}' ({path.name}). "
            "GGUF / pickle checkpoints are not supported."
        )
    if not path.is_file():
        raise NativeEngineUnsupportedError(f"checkpoint not found: {path}")
    return path


def _read_metadata(path: Path) -> dict[str, str]:
    """Read the ``__metadata__`` header block without loading any tensors."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    meta = header.get("__metadata__", {})
    return {str(k): str(v) for k, v in meta.items()}


def _metadata_of(header: dict) -> dict[str, str]:
    return {str(k): str(v) for k, v in header.get("__metadata__", {}).items()}


def _load_selected(
    path: Path,
    header: dict,
    data_start: int,
    keys: list[str],
    device: str,
    *,
    whole_file: bool,
) -> dict[str, torch.Tensor]:
    nbytes = weight_reader.tensor_bytes(header, keys)
    plan = weight_reader.plan_read(path, nbytes)
    started = time.perf_counter()
    if plan.mode == weight_reader.MODE_EAGER:
        tensors = weight_reader.read_tensors(path, header, data_start, keys, threads=plan.threads)
        if device != "cpu":
            tensors = {k: v.to(device) for k, v in tensors.items()}
        state_dict = {k: tensors[k] for k in keys}
    elif whole_file:
        state_dict = load_file(str(path), device=device)
    else:
        with safe_open(str(path), framework="pt", device=device) as f:
            state_dict = {k: f.get_tensor(k) for k in keys}
    weight_reader.log_read(path, nbytes, plan, time.perf_counter() - started)
    return state_dict


def load_torch_file(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load a safetensors checkpoint into a state dict.

    Returns ``(state_dict, metadata)`` where ``metadata`` is the raw
    ``__metadata__`` header (string→string), e.g. ``format`` or a
    ``_quantization_metadata`` JSON blob for fp8 checkpoints.

    Raises ``NativeEngineUnsupportedError`` for non-safetensors files.
    """
    path = _require_safetensors(path)

    device_str = str(device)
    logger.debug("loading safetensors %s onto %s", path.name, device_str)
    header, data_start = weight_reader.read_header(path)
    keys = [k for k in header if k != "__metadata__"]
    state_dict = _load_selected(path, header, data_start, keys, device_str, whole_file=True)
    return expand_int4_layers(state_dict), _metadata_of(header)


def load_torch_file_prefixed(
    path: str | Path,
    prefix: str,
    *,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load only the ``prefix``-matching tensors out of a safetensors checkpoint.

    For an all-in-one checkpoint (LTX ships DiT + VAE(s) + vocoder in one file)
    this reads ONLY the wanted component's tensors instead of materializing the
    whole state dict (tens of GB) and discarding most of it. Uses the
    ``safe_open`` + ``get_tensor(key)`` idiom (see
    ``src/pipelines/pipes/model_loader/ltx/projection.py``), which never touches
    non-matching tensor storage.

    Returned keys keep ``prefix`` intact (callers strip it themselves if their
    contract expects bare keys — see ``NativeEngineLoader._load_vae``).

    Falls back to a full read when no key matches ``prefix`` (a standalone
    single-component file, e.g. a bare-keyed VAE/audio-VAE/vocoder file) so
    this is a safe drop-in for callers that used to call :func:`load_torch_file`
    unconditionally.
    """
    path = _require_safetensors(path)

    device_str = str(device)
    logger.debug("loading safetensors %s (prefix=%r) onto %s", path.name, prefix, device_str)
    header, data_start = weight_reader.read_header(path)
    keys = [k for k in header if k != "__metadata__"]
    matched = [k for k in keys if k.startswith(prefix)]
    wanted = matched if matched else keys
    state_dict = _load_selected(path, header, data_start, wanted, device_str, whole_file=False)
    return expand_int4_layers(state_dict), _metadata_of(header)


def load_torch_file_stripped(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    path = _require_safetensors(path)
    header, data_start = weight_reader.read_header(path)
    keys = [k for k in header if k != "__metadata__"]
    prefix = detect_denoiser_prefix(keys) or ""
    wanted = [k for k in keys if k.startswith(prefix)]
    loaded = _load_selected(path, header, data_start, wanted, str(device), whole_file=False)
    state_dict = {k[len(prefix):]: loaded[k] for k in wanted}
    return expand_int4_layers(state_dict), _metadata_of(header)
