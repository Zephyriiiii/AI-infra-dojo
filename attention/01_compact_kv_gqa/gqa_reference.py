"""Reference Qwen3-style Attention & Static KV Cache for MHA / MQA / GQA kata.

- 100% weight-compatible with HuggingFace `transformers.models.qwen3.modeling_qwen3.Qwen3Attention`.
- Supports MHA (`num_kv_heads == num_heads`), GQA (`1 < num_kv_heads < num_heads`), and MQA (`num_kv_heads == 1`).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention as HFQwen3Attention
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as HFQwen3RotaryEmbedding


def make_qwen3_attn_config(num_heads: int = 8, num_kv_heads: int = 2, head_dim: int = 32) -> Qwen3Config:
    """Create a real Qwen3Config with configurable MHA / GQA / MQA head ratio."""
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=num_heads * head_dim,
        intermediate_size=num_heads * head_dim * 2,
        num_hidden_layers=2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        max_position_embeddings=512,
        attention_bias=False,
    )
    cfg._attn_implementation = "eager"
    return cfg


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        var = x_f32.pow(2).mean(dim=-1, keepdim=True)
        return self.weight * (x_f32 * torch.rsqrt(var + self.variance_epsilon)).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        rope_params = getattr(config, "rope_parameters", None)
        if isinstance(rope_params, dict) and "rope_theta" in rope_params:
            base = float(rope_params["rope_theta"])
        else:
            base = float(getattr(config, "rope_theta", 1000000.0))
        dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (cos, sin) of shape [B, S, head_dim] matching HF Qwen3RotaryEmbedding."""
        freqs = position_ids.to(device=x.device, dtype=torch.float32).unsqueeze(-1) * self.inv_freq.to(
            device=x.device, dtype=torch.float32
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,    # [B, H_q, S, D]
    k: torch.Tensor,    # [B, H_kv, S, D]
    cos: torch.Tensor,  # [B, S, D]
    sin: torch.Tensor,  # [B, S, D]
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    return (q * cos_u) + (rotate_half(q) * sin_u), (k * cos_u) + (rotate_half(k) * sin_u)


@dataclass
class StaticKVCache:
    """Contiguous single-layer KV cache storing ONLY `num_kv_heads` heads (not `num_heads`).

    Tensor layout:
      k_cache: [B, num_kv_heads, max_seq_len, head_dim]
      v_cache: [B, num_kv_heads, max_seq_len, head_dim]
    """

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    seq_len: int = 0

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> StaticKVCache:
        shape = (batch_size, num_kv_heads, max_seq_len, head_dim)
        return cls(
            k_cache=torch.zeros(shape, dtype=dtype, device=device),
            v_cache=torch.zeros(shape, dtype=dtype, device=device),
            seq_len=0,
        )

    def update(
        self,
        new_k: torch.Tensor,  # [B, num_kv_heads, q_len, head_dim]
        new_v: torch.Tensor,  # [B, num_kv_heads, q_len, head_dim]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append `new_k, new_v` at `[seq_len : seq_len + q_len]` and return full prefix views."""
        q_len = new_k.shape[2]
        end = self.seq_len + q_len
        if end > self.k_cache.shape[2]:
            raise RuntimeError(f"StaticKVCache overflow: {end} > {self.k_cache.shape[2]}")
        self.k_cache[:, :, self.seq_len : end, :] = new_k
        self.v_cache[:, :, self.seq_len : end, :] = new_v
        self.seq_len = end
        return self.k_cache[:, :, :end, :], self.v_cache[:, :, :end, :]


@torch.inference_mode()
def hf_qwen3_attention_oracle(
    hf_attn: HFQwen3Attention,
    hidden_states: torch.Tensor,  # [B, S, hidden_size]
    position_ids: torch.Tensor,   # [B, S]
) -> torch.Tensor:
    """Golden Oracle: exact full-sequence causal output from HuggingFace Qwen3Attention."""
    B, S, _ = hidden_states.shape
    rotary = HFQwen3RotaryEmbedding(hf_attn.config).to(hidden_states.device)
    cos, sin = rotary(hidden_states, position_ids)
    # Build additive causal mask [1, 1, S, S] (0 for allowed, -inf for masked)
    mask = torch.full((S, S), float("-inf"), dtype=hidden_states.dtype, device=hidden_states.device)
    mask = torch.triu(mask, diagonal=1).view(1, 1, S, S)
    out, _ = hf_attn(
        hidden_states=hidden_states,
        position_embeddings=(cos, sin),
        attention_mask=mask,
    )
    return out
