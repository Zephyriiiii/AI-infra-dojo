"""Compact KV Attention Kata (MHA / MQA / GQA) — Implement the 3 core components below.

Read `guide.ipynb` for paper background, memory/bandwidth derivations, and interactive probes.
Run `uv run pytest attention/01_compact_kv_gqa -v` to verify progress.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from einops import einsum, rearrange
from gqa_reference import Qwen3RMSNorm, RotaryEmbedding, StaticKVCache, apply_rope
from transformers import Qwen3Config

# ---------------------------------------------------------------------------
# 1. GQA / MQA Key-Value Head Expansion
# ---------------------------------------------------------------------------


def repeat_kv(
    x: torch.Tensor,    # [B, num_kv_heads, S, head_dim]
    num_kv_groups: int,
) -> torch.Tensor:
    """Expand KV heads to match query heads: [B, num_kv_heads, S, D] -> [B, num_kv_heads * num_kv_groups, S, D].

    Invariants:
      - If `num_kv_groups == 1` (MHA), return `x` directly without copying.
      - For `num_kv_groups > 1` (GQA / MQA), each KV head `h_kv` MUST be repeated
        contiguously `num_kv_groups` times (i.e. Q heads `[h_kv * g .. (h_kv + 1) * g - 1]`
        share KV head `h_kv`, matching HuggingFace `repeat_kv` / `repeat_interleave`).
      - Preserve dtype and device.
    """
    if num_kv_groups == 1:
        return x
    return x.repeat_interleave(num_kv_groups, dim=1)


# ---------------------------------------------------------------------------
# 2. Unified MHA / MQA / GQA Layer (Real Qwen3 QK-Norm + RoPE + StaticKVCache)
# ---------------------------------------------------------------------------


class CompactKVAttention(nn.Module):
    """Unified MHA / MQA / GQA attention layer 1:1 compatible with HF Qwen3Attention weights.

    Weight names (`state_dict` keys match `transformers.Qwen3Attention`):
      - `q_proj`: [num_heads * head_dim, hidden_size]
      - `k_proj`: [num_kv_heads * head_dim, hidden_size]
      - `v_proj`: [num_kv_heads * head_dim, hidden_size]
      - `o_proj`: [hidden_size, num_heads * head_dim]
      - `q_norm`: Qwen3RMSNorm(head_dim)
      - `k_norm`: Qwen3RMSNorm(head_dim)
    """

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.config = config
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})")
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = getattr(config, "head_dim", None) or (config.hidden_size // self.num_heads)
        self.scaling = self.head_dim**-0.5

        bias = bool(getattr(config, "attention_bias", False))
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)

    def forward(
        self,
        hidden_states: torch.Tensor,          # [B, q_len, hidden_size]
        position_ids: torch.Tensor,           # [B, q_len], int64
        kv_cache: StaticKVCache | None = None,
    ) -> torch.Tensor:
        """Compute causal MHA/MQA/GQA output `[B, q_len, hidden_size]`.

        Invariants & Order of Operations (must match real Qwen3Attention):
          1. Project `hidden_states` via `q_proj`, `k_proj`, `v_proj` and reshape to
             `[B, q_len, H, head_dim]`.
          2. Apply `q_norm` on Q and `k_norm` on K BEFORE RoPE, then transpose to `[B, H, q_len, D]`.
          3. Compute `(cos, sin) = self.rotary_emb(hidden_states, position_ids)` and apply
             `apply_rope(q, k, cos, sin)`.
          4. If `kv_cache is not None`: call `k, v = kv_cache.update(k, v)` BEFORE expanding KV heads!
             (Notice `kv_cache` stores ONLY `num_kv_heads`, never expanded `num_heads`.)
             Let `k_len = k.shape[2]` and `past_len = k_len - q_len`.
          5. Expand `k, v` via `repeat_kv(..., self.num_kv_groups)`.
          6. Compute scaled dot-product attention with **bottom-right causal mask**
             (query `t` in `[0, q_len)` attends to keys `0 <= j <= past_len + t`),
             computing softmax in `float32` and casting weights back to `q.dtype`.
          7. Reshape `[B, num_heads, q_len, head_dim]` -> `[B, q_len, num_heads * head_dim]`
             and project with `self.o_proj`.
        """
        q = rearrange(self.q_proj(hidden_states), "B q_len (H head_dim) -> B q_len H head_dim", head_dim=self.head_dim)
        k = rearrange(self.k_proj(hidden_states), "B q_len (H head_dim) -> B q_len H head_dim", head_dim=self.head_dim)
        v = rearrange(self.v_proj(hidden_states), "B q_len (H head_dim) -> B H q_len head_dim", head_dim=self.head_dim)

        q = rearrange(self.q_norm(q), 'B q_len H head_dim -> B H q_len head_dim')
        k = rearrange(self.k_norm(k), 'B q_len H head_dim -> B H q_len head_dim')
        (cos, sin) = self.rotary_emb(hidden_states, position_ids)
        q, k = apply_rope(q,k,cos,sin)
        if kv_cache is not None:
            k, v = kv_cache.update(k,v)
        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)
        s = einsum(q, k, 'B H q_len head_dim, B H k_len head_dim -> B H q_len k_len') * self.scaling
        q_len = q.shape[2]
        k_len = k.shape[2]
        past_len = k_len - q_len
        mask = torch.triu(torch.ones((q_len, k_len), dtype=torch.bool, device=q.device), diagonal=past_len + 1)
        s = s.masked_fill(mask, float("-inf"))
        s = torch.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)
        out = einsum(s, v, 'B H q_len k_len, B H k_len head_dim -> B H q_len head_dim')
        out = rearrange(out, 'B H q_len head_dim -> B q_len (H head_dim)')
        return self.o_proj(out)


# ---------------------------------------------------------------------------
# 3. Per-Token KV Cache Memory Accounting
# ---------------------------------------------------------------------------


def kv_cache_bytes_per_token(config: Qwen3Config, dtype: torch.dtype = torch.bfloat16) -> int:
    """Return exact total KV cache bytes per token across ALL layers for `config` and `dtype`.

    Formula contract:
      - Must account for both K and V (factor of 2), `num_hidden_layers`, `num_key_value_heads`,
        `head_dim`, and `torch.tensor([], dtype=dtype).element_size()`.
    """
    head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    return 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * elem_bytes
