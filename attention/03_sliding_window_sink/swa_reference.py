"""Reference Sliding Window Attention + StreamingLLM Sink + Qwen Gated Attention Oracle."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class SWAConfig:
    """Real GQA + QK-Norm + optional Qwen Gated Attention config."""

    hidden_size: int = 128
    num_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 32
    window_size: int = 6
    num_sink_tokens: int = 0
    use_output_gate: bool = False  # Qwen NeurIPS 2025 Best Paper: head-specific sigmoid gate after SDPA
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        return self.weight * (x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (cos, sin) of shape [*position_ids.shape, head_dim]."""
        freqs = position_ids.to(device=x.device, dtype=torch.float32).unsqueeze(-1) * self.inv_freq.to(
            device=x.device, dtype=torch.float32
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor,    # [B, H_q, S, D]
    k: torch.Tensor,    # [B, H_kv, S, D]
    cos: torch.Tensor,  # [B, S, D]
    sin: torch.Tensor,  # [B, S, D]
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    return (q * cos_u) + (rotate_half(q) * sin_u), (k * cos_u) + (rotate_half(k) * sin_u)


def repeat_kv(x: torch.Tensor, num_kv_groups: int) -> torch.Tensor:
    if num_kv_groups == 1:
        return x
    B, H_kv, S, D = x.shape
    return x[:, :, None, :, :].expand(B, H_kv, num_kv_groups, S, D).reshape(B, H_kv * num_kv_groups, S, D)


class SWAAttentionModule(nn.Module):
    """Attention weights supporting SWA, StreamingLLM sinks, and Qwen Gated Attention."""

    def __init__(self, config: SWAConfig) -> None:
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_heads // config.num_kv_heads
        self.head_dim = config.head_dim
        self.scaling = config.head_dim**-0.5

        self.q_proj = nn.Linear(config.hidden_size, config.num_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_heads * config.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.head_dim, base=config.rope_theta)

        # Qwen NeurIPS 2025 Best Paper: query-dependent head-specific sigmoid gate applied after SDPA
        self.g_proj = (
            nn.Linear(config.hidden_size, config.num_heads * config.head_dim, bias=False)
            if config.use_output_gate
            else None
        )

    @torch.inference_mode()
    def reference_full_forward(
        self,
        hidden_states: torch.Tensor,  # [B, S, hidden_size]
        position_ids: torch.Tensor,   # [B, S], int64
    ) -> torch.Tensor:
        """Golden Oracle: exact full-sequence masked SWA (+ optional Sink + optional Output Gate)."""
        B, S, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(B, S, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(hidden_states, position_ids)
        q, k = apply_rope(q, k, cos, sin)
        k_exp = repeat_kv(k, self.num_kv_groups)
        v_exp = repeat_kv(v, self.num_kv_groups)

        # Exact allowed mask: j <= i AND (j < num_sink_tokens OR i - j < window_size)
        q_pos = position_ids[0].unsqueeze(1)  # [S, 1]
        k_pos = position_ids[0].unsqueeze(0)  # [1, S]
        allowed = (k_pos <= q_pos) & (
            (k_pos < self.config.num_sink_tokens) | ((q_pos - k_pos) < self.config.window_size)
        )

        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scaling
        scores = scores.masked_fill(~allowed.view(1, 1, S, S), float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(probs, v_exp).transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim)

        if self.g_proj is not None:
            out = out * torch.sigmoid(self.g_proj(hidden_states))
        return self.o_proj(out)
