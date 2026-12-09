# Derived from: src/ideogram4/modeling_ideogram4_6.py and src/ideogram4/pipeline_ideogram4_6.py (ideogram-oss/ideogram4.6, Apache-2.0) - the reference transformer and packing helpers, comments and docstrings removed, used only as the numerical-parity oracle
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

SEQUENCE_PADDING_INDICATOR = -1
OUTPUT_IMAGE_INDICATOR = 2
LLM_TOKEN_INDICATOR = 3
INPUT_IMAGE_LATENT_INDICATOR = 5
IMAGE_POSITION_OFFSET = 65536
QWEN3_VL_ACTIVATION_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)


def reference_position_ids(grids, start_position):
    blocks = []
    next_start = 0
    for grid_h, grid_w in grids:
        offset = next_start + 1
        h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        blocks.append(torch.stack([t_idx, h_idx, w_idx], dim=1) + offset)
        next_start = offset + max(grid_h, grid_w)
    position_ids = torch.cat(blocks, dim=0)
    return position_ids - int(position_ids.min()) + start_position


def encode_reference_latent(z, shift, scale, patch_size=2, reference_patch_size=4):
    ae_channels = z.shape[1]
    shift = shift.view(patch_size, patch_size, ae_channels).permute(2, 0, 1)
    scale = scale.view(patch_size, patch_size, ae_channels).permute(2, 0, 1)
    _, _, latent_h, latent_w = z.shape
    tiles = (1, latent_h // patch_size, latent_w // patch_size)
    z = (z - shift.repeat(tiles)) / scale.repeat(tiles)
    grid_h = latent_h // reference_patch_size
    grid_w = latent_w // reference_patch_size
    z = z.view(1, ae_channels, grid_h, reference_patch_size, grid_w, reference_patch_size)
    z = z.permute(0, 2, 4, 3, 5, 1).reshape(grid_h * grid_w, ae_channels * reference_patch_size ** 2)
    return z, (grid_h, grid_w)


def decode_latent(z, grid_h, grid_w, shift, scale, patch_size=2):
    batch_size = z.shape[0]
    z = z * scale + shift
    ae_channels = z.shape[-1] // (patch_size * patch_size)
    z = z.view(batch_size, grid_h, grid_w, patch_size, patch_size, ae_channels)
    z = z.permute(0, 5, 1, 3, 2, 4).contiguous()
    return z.view(batch_size, ae_channels, grid_h * patch_size, grid_w * patch_size)


def build_inputs(num_text, ref_grids, grid_h, grid_w):
    num_ref = sum(h * w for h, w in ref_grids)
    cond_len = num_text + num_ref
    total = cond_len + grid_h * grid_w
    h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
    w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
    image_pos = torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET
    position_ids = torch.zeros(1, total, 3, dtype=torch.long)
    indicator = torch.full((1, total), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
    text_pos = torch.arange(num_text)
    position_ids[0, :num_text] = torch.stack([text_pos, text_pos, text_pos], dim=1)
    position_ids[0, cond_len:] = image_pos
    indicator[0, :num_text] = LLM_TOKEN_INDICATOR
    indicator[0, cond_len:] = OUTPUT_IMAGE_INDICATOR
    if num_ref:
        position_ids[0, num_text:cond_len] = reference_position_ids(ref_grids, num_text)
        indicator[0, num_text:cond_len] = INPUT_IMAGE_LATENT_INDICATOR
    segment_ids = torch.ones(1, total, dtype=torch.long)
    return position_ids, segment_ids, indicator, cond_len


@dataclass
class Ideogram4_6Config:
    emb_dim: int = 4608
    num_layers: int = 34
    num_heads: int = 18
    intermediate_size: int = 12288
    adanln_dim: int = 512
    in_channels: int = 128
    ref_in_channels: int = 512
    llm_features_dim: int = 4096 * len(QWEN3_VL_ACTIVATION_LAYERS)
    rope_theta: int = 5000000
    mrope_section: tuple[int, ...] = (24, 20, 20)
    norm_eps: float = 1e-05

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)

def _apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = q * cos + _rotate_half(q) * sin
    k_embed = k * cos + _rotate_half(k) * sin
    return (q_embed, k_embed)

class Ideogram4_6MRoPE(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, head_dim: int, base: int, mrope_section: tuple[int, ...]) -> None:
        super().__init__()
        inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        self.mrope_section = tuple(mrope_section)
        self.head_dim = head_dim

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert position_ids.ndim == 3 and position_ids.shape[-1] == 3
        batch_size, seq_len, _ = position_ids.shape
        pos = position_ids.permute(2, 0, 1).to(dtype=torch.float32)
        inv_freq = self.inv_freq.to(dtype=torch.float32)[None, None, :, None].expand(3, batch_size, -1, 1)
        freqs = inv_freq @ pos.unsqueeze(2)
        freqs = freqs.transpose(2, 3)
        freqs_t = freqs[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            length = self.mrope_section[axis] * 3
            idx = torch.arange(offset, length, 3, device=freqs_t.device)
            freqs_t[..., idx] = freqs[axis][..., idx]
        emb = torch.cat((freqs_t, freqs_t), dim=-1)
        return (emb.cos(), emb.sin())

class Ideogram4_6RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float=1e-06) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, self.weight.shape, self.weight, self.eps)

class Ideogram4_6Attention(nn.Module):

    def __init__(self, hidden_size: int, num_heads: int, eps: float=1e-05) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.norm_q = Ideogram4_6RMSNorm(self.head_dim, eps=eps)
        self.norm_k = Ideogram4_6RMSNorm(self.head_dim, eps=eps)
        self.o = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, segment_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.norm_q(q)
        k = self.norm_k(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)
        attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, self.hidden_size)
        return self.o(out)

class Ideogram4_6MLP(nn.Module):

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class Ideogram4_6TransformerBlock(nn.Module):

    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, norm_eps: float, adanln_dim: int) -> None:
        super().__init__()
        self.attention = Ideogram4_6Attention(hidden_size, num_heads, eps=1e-05)
        self.feed_forward = Ideogram4_6MLP(hidden_size, intermediate_size)
        self.attention_norm1 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm1 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)
        self.attention_norm2 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm2 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)
        self.adaln_modulation = nn.Linear(adanln_dim, 4 * hidden_size, bias=True)

    def forward(self, x: torch.Tensor, segment_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, adaln_input: torch.Tensor) -> torch.Tensor:
        mod = self.adaln_modulation(adaln_input)
        scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
        gate_msa = torch.tanh(gate_msa)
        gate_mlp = torch.tanh(gate_mlp)
        scale_msa = 1.0 + scale_msa
        scale_mlp = 1.0 + scale_mlp
        attn_out = self.attention(self.attention_norm1(x) * scale_msa, segment_ids=segment_ids, cos=cos, sin=sin)
        x = x + gate_msa * self.attention_norm2(attn_out)
        x = x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))
        return x

def _sinusoidal_embedding(t: torch.Tensor, dim: int, scale: float=10000.0) -> torch.Tensor:
    t = t.to(torch.float32)
    half = dim // 2
    freq = math.log(scale) / (half - 1)
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -freq)
    emb = t.unsqueeze(-1) * freq
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb

class Ideogram4_6EmbedScalar(nn.Module):

    def __init__(self, dim: int, input_range: tuple[float, float]) -> None:
        super().__init__()
        self.dim = dim
        self.range_min, self.range_max = input_range
        assert self.range_max > self.range_min
        self.mlp_in = nn.Linear(dim, dim, bias=True)
        self.mlp_out = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float32)
        scaled = 10000.0 * (x - self.range_min) / (self.range_max - self.range_min)
        emb = _sinusoidal_embedding(scaled, self.dim)
        emb = emb.to(getattr(self.mlp_in, 'compute_dtype', None) or self.mlp_in.weight.dtype)
        emb = F.silu(self.mlp_in(emb))
        return self.mlp_out(emb)

class Ideogram4_6FinalLayer(nn.Module):

    def __init__(self, hidden_size: int, out_channels: int, adanln_dim: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-06, elementwise_affine=False)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaln_modulation = nn.Linear(adanln_dim, hidden_size, bias=True)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        scale = 1.0 + self.adaln_modulation(F.silu(c))
        return self.linear(self.norm_final(x) * scale)

class Ideogram4_6Transformer(nn.Module):

    def __init__(self, config: Ideogram4_6Config) -> None:
        super().__init__()
        self.config = config
        head_dim = config.emb_dim // config.num_heads
        self.input_proj = nn.Linear(config.in_channels, config.emb_dim, bias=True)
        self.ref_latent_proj = nn.Linear(config.ref_in_channels, config.emb_dim, bias=True)
        self.llm_cond_norm = Ideogram4_6RMSNorm(config.llm_features_dim, eps=1e-06)
        self.llm_cond_proj = nn.Linear(config.llm_features_dim, config.emb_dim, bias=True)
        self.t_embedding = Ideogram4_6EmbedScalar(config.emb_dim, input_range=(0.0, 1.0))
        self.adaln_proj = nn.Linear(config.emb_dim, config.adanln_dim, bias=True)
        self.embed_image_indicator = nn.Embedding(2, config.emb_dim)
        self.reference_latent_indicator = nn.Embedding(2, config.emb_dim)
        self.rotary_emb = Ideogram4_6MRoPE(head_dim=head_dim, base=config.rope_theta, mrope_section=config.mrope_section)
        self.layers = nn.ModuleList([Ideogram4_6TransformerBlock(hidden_size=config.emb_dim, intermediate_size=config.intermediate_size, num_heads=config.num_heads, norm_eps=config.norm_eps, adanln_dim=config.adanln_dim) for _ in range(config.num_layers)])
        self.final_layer = Ideogram4_6FinalLayer(hidden_size=config.emb_dim, out_channels=config.in_channels, adanln_dim=config.adanln_dim)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, *, llm_features: torch.Tensor, x: torch.Tensor, ref_latents: torch.Tensor, t: torch.Tensor, position_ids: torch.Tensor, segment_ids: torch.Tensor, indicator: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, in_channels = x.shape
        assert in_channels == self.config.in_channels
        param_dtype = getattr(self.input_proj, 'compute_dtype', None) or self.input_proj.weight.dtype
        assert ref_latents.shape[-1] == self.config.ref_in_channels
        x = x.to(param_dtype)
        t = t.to(param_dtype)
        llm_features = llm_features.to(param_dtype)
        ref_latents = ref_latents.to(param_dtype)
        indicator = indicator.to(torch.long)
        llm_token_mask = (indicator == LLM_TOKEN_INDICATOR).to(x.dtype).unsqueeze(-1)
        output_image_mask = (indicator == OUTPUT_IMAGE_INDICATOR).to(x.dtype).unsqueeze(-1)
        ref_latent_mask = (indicator == INPUT_IMAGE_LATENT_INDICATOR).to(x.dtype).unsqueeze(-1)
        llm_features = llm_features * llm_token_mask
        x = x * output_image_mask
        ref_latents = ref_latents * ref_latent_mask
        x = self.input_proj(x) * output_image_mask
        ref_latents = self.ref_latent_proj(ref_latents) * ref_latent_mask
        t_cond = self.t_embedding(t)
        if t.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.adaln_proj(t_cond))
        llm_features = self.llm_cond_norm(llm_features)
        llm_features = self.llm_cond_proj(llm_features) * llm_token_mask
        h = x + llm_features + ref_latents
        image_indicator_embedding = self.embed_image_indicator((indicator == OUTPUT_IMAGE_INDICATOR).to(torch.long))
        h = h + image_indicator_embedding
        ref_latent_indicator_embedding = self.reference_latent_indicator((indicator == INPUT_IMAGE_LATENT_INDICATOR).to(torch.long))
        h = h + ref_latent_indicator_embedding
        cos, sin = self.rotary_emb(position_ids)
        cos = cos.to(h.dtype)
        sin = sin.to(h.dtype)
        for layer in self.layers:
            h = layer(h, segment_ids=segment_ids, cos=cos, sin=sin, adaln_input=adaln_input)
        out = self.final_layer(h, c=adaln_input)
        return out.to(torch.float32)
