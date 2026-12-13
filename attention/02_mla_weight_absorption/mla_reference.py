"""Reference DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) architecture & Uncompressed Oracle.

Implements the exact DeepSeek MLA layer topology:
  - Low-rank Q projection (`q_a_proj` -> `q_a_layernorm` -> `q_b_proj`) split into (q_nope, q_pe)
  - Joint KV compression (`kv_a_proj_with_mqa`) split into compressed latent `c_kv` and decoupled `k_pe`
  - `kv_a_layernorm` applied ONLY to `c_kv`; RoPE applied ONLY to `(q_pe, k_pe)`
  - Up-projection `kv_b_proj` (`W_UK` and `W_UV`) used directly in uncompressed prefill,
    and algebraically ABSORBED into Q and O in the user's `mla_weight_absorption.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class MLAConfig:
    """DeepSeek-V2 / DeepSeek-V3 MLA configuration (scaled dimensions by default)."""

    hidden_size: int = 256
    num_heads: int = 8
    q_lora_rank: int = 96         # d_c'
    kv_lora_rank: int = 64        # d_c (compressed KV latent dimension)
    qk_nope_head_dim: int = 24    # d_h^c (content head dim, absorbs W_UK)
    qk_rope_head_dim: int = 16    # d_h^R (decoupled RoPE head dim, shared across heads for K)
    v_head_dim: int = 32          # d_h^V (value head dim, absorbs W_UV)
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        return self.weight * (x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)).to(orig_dtype)


class DecoupledRotaryEmbedding(nn.Module):
    """RoPE applied ONLY to the `qk_rope_head_dim` slice of Q and K."""

    inv_freq: torch.Tensor

    def __init__(self, rope_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, rope_dim, 2, dtype=torch.int64).float() / rope_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (cos, sin) of shape [B, S, rope_dim]."""
        freqs = position_ids.to(device=x.device, dtype=torch.float32).unsqueeze(-1) * self.inv_freq.to(
            device=x.device, dtype=torch.float32
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_single(
    x: torch.Tensor,    # [..., S, rope_dim] (e.g. [B, H, S, d_r] or [B, S, d_r])
    cos: torch.Tensor,  # [B, S, rope_dim]
    sin: torch.Tensor,  # [B, S, rope_dim]
) -> torch.Tensor:
    if x.ndim == 4:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


@dataclass
class MLALatentCache:
    """Headless compressed KV cache for MLA: stores ONLY `[c_kv, k_pe]` per token!

    Notice there is NO `num_heads` dimension:
      c_kv_cache: [B, max_seq_len, kv_lora_rank]
      k_pe_cache: [B, max_seq_len, qk_rope_head_dim]
    """

    c_kv_cache: torch.Tensor
    k_pe_cache: torch.Tensor
    seq_len: int = 0

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        max_seq_len: int,
        config: MLAConfig,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> MLALatentCache:
        return cls(
            c_kv_cache=torch.zeros((batch_size, max_seq_len, config.kv_lora_rank), dtype=dtype, device=device),
            k_pe_cache=torch.zeros((batch_size, max_seq_len, config.qk_rope_head_dim), dtype=dtype, device=device),
            seq_len=0,
        )

    def append(
        self,
        new_c_kv: torch.Tensor,  # [B, q_len, kv_lora_rank]
        new_k_pe: torch.Tensor,  # [B, q_len, qk_rope_head_dim]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_len = new_c_kv.shape[1]
        end = self.seq_len + q_len
        if end > self.c_kv_cache.shape[1]:
            raise RuntimeError(f"MLALatentCache overflow: {end} > {self.c_kv_cache.shape[1]}")
        self.c_kv_cache[:, self.seq_len : end, :] = new_c_kv
        self.k_pe_cache[:, self.seq_len : end, :] = new_k_pe
        self.seq_len = end
        return self.c_kv_cache[:, :end, :], self.k_pe_cache[:, :end, :]


class MLAModule(nn.Module):
    """DeepSeek-V2/V3 MLA weights + uncompressed reference forward (Golden Oracle)."""

    def __init__(self, config: MLAConfig) -> None:
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.scaling = self.qk_head_dim**-0.5

        # Query low-rank projections
        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = nn.Linear(config.q_lora_rank, config.num_heads * self.qk_head_dim, bias=False)

        # Joint KV latent + decoupled RoPE key projection
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size, config.kv_lora_rank + config.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = RMSNorm(config.kv_lora_rank, eps=config.rms_norm_eps)
        # Up-projection W_UK (first qk_nope_head_dim) and W_UV (last v_head_dim) per head
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank, config.num_heads * (config.qk_nope_head_dim + config.v_head_dim), bias=False
        )

        self.o_proj = nn.Linear(config.num_heads * config.v_head_dim, config.hidden_size, bias=False)
        self.rotary_emb = DecoupledRotaryEmbedding(config.qk_rope_head_dim, base=config.rope_theta)

    @torch.inference_mode()
    def reference_uncompressed_forward(
        self,
        hidden_states: torch.Tensor,  # [B, S, hidden_size]
        position_ids: torch.Tensor,   # [B, S], int64
    ) -> torch.Tensor:
        """Golden Oracle: standard materialized (uncompressed) full-sequence causal MLA forward."""
        B, S, _ = hidden_states.shape
        cos, sin = self.rotary_emb(hidden_states, position_ids)

        # Q branch -> split into (q_nope, q_pe)
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(B, S, self.num_heads, self.qk_head_dim).transpose(1, 2)  # [B, H, S, d_nope + d_r]
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_pe = apply_rope_single(q_pe, cos, sin)

        # KV branch -> materialize full K and V across all heads (the expensive path!)
        kv_a = self.kv_a_proj_with_mqa(hidden_states)
        c_kv, k_pe = torch.split(kv_a, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        c_kv = self.kv_a_layernorm(c_kv)
        k_pe = apply_rope_single(k_pe, cos, sin)  # [B, S, d_r]

        kv_up = self.kv_b_proj(c_kv).view(B, S, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
        kv_up = kv_up.transpose(1, 2)  # [B, H, S, d_nope + d_v]
        k_nope, v = torch.split(kv_up, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        k_pe_expanded = k_pe.unsqueeze(1).expand(B, self.num_heads, S, self.qk_rope_head_dim)
        q_full = torch.cat([q_nope, q_pe], dim=-1)
        k_full = torch.cat([k_nope, k_pe_expanded], dim=-1)

        scores = torch.matmul(q_full, k_full.transpose(-2, -1)) * self.scaling
        causal = torch.triu(torch.ones((S, S), dtype=torch.bool, device=hidden_states.device), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1).to(q_full.dtype)

        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, S, self.num_heads * self.v_head_dim)
        return self.o_proj(out)
