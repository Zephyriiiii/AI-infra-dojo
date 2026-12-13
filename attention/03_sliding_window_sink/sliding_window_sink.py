"""Sliding Window Attention + O(W) Circular Sink KV Cache + Qwen Gated Attention Kata.

Read `guide.ipynb` for SWA, StreamingLLM Attention Sink, and Qwen Gated Attention (NeurIPS 2025).
Run `uv run pytest attention/03_sliding_window_sink -v` to verify progress.
"""

from __future__ import annotations

import torch
from swa_reference import SWAAttentionModule, apply_rope, repeat_kv  # noqa: F401

# ---------------------------------------------------------------------------
# 1. Fixed-Capacity O(num_sink + window_size) Circular KV Cache
# ---------------------------------------------------------------------------


class CircularSinkKVCache:
    """Fixed-memory KV cache holding `num_sink_tokens` permanent slots + `window_size` ring slots.

    Physical layout:
      capacity = num_sink_tokens + window_size
      k_cache:  [B, num_kv_heads, capacity, head_dim]
      v_cache:  [B, num_kv_heads, capacity, head_dim]
      slot_pos: [capacity], int64 — stores the absolute sequence position currently held in each
                physical slot (`-1` if that slot has not been written yet).

    Placement & Eviction Invariants (for a token at absolute sequence position `pos >= 0`):
      - If `pos < num_sink_tokens`:
          Store permanently at physical slot `slot = pos`. Never overwritten!
      - If `pos >= num_sink_tokens`:
          Store in the rolling ring buffer at physical slot:
            `slot = num_sink_tokens + ((pos - num_sink_tokens) % window_size)`.
      - After writing a new chunk of length `q_len`, every token with `pos < num_sink_tokens` OR
        in the most recent `window_size` positions MUST be present in the cache.
        (Assume `q_len <= window_size` per call so no newly written token overwrites another
         token from the SAME call.)
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        window_size: int,
        num_sink_tokens: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if num_sink_tokens < 0:
            raise ValueError("num_sink_tokens must be non-negative")
        self.window_size = window_size
        self.num_sink_tokens = num_sink_tokens
        self.capacity = num_sink_tokens + window_size
        self.device = torch.device(device)

        shape = (batch_size, num_kv_heads, self.capacity, head_dim)
        self.k_cache = torch.zeros(shape, dtype=dtype, device=self.device)
        self.v_cache = torch.zeros(shape, dtype=dtype, device=self.device)
        self.slot_pos = torch.full((self.capacity,), -1, dtype=torch.long, device=self.device)
        self.total_tokens_seen: int = 0

    def update(
        self,
        new_k: torch.Tensor,      # [B, num_kv_heads, q_len, head_dim]
        new_v: torch.Tensor,      # [B, num_kv_heads, q_len, head_dim]
        positions: torch.Tensor,  # [q_len], int64 — absolute positions for the new tokens
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Write `(new_k, new_v)` into sink/ring slots and return all valid cached `(k, v, k_positions)`.

        Returns:
          - `k_valid`:     [B, num_kv_heads, k_valid_len, head_dim] (only slots with `slot_pos >= 0`)
          - `v_valid`:     [B, num_kv_heads, k_valid_len, head_dim]
          - `k_positions`: [k_valid_len], int64 — exact absolute position of each entry in `k_valid`
                           (note: after wraparound, `k_positions` need NOT be sorted!)
        """
        raise NotImplementedError("TODO(1): Implement CircularSinkKVCache.update()")


# ---------------------------------------------------------------------------
# 2. Position-Based Sliding Window + Sink Causal Mask
# ---------------------------------------------------------------------------


def build_swa_sink_mask(
    q_positions: torch.Tensor,  # [q_len], int64
    k_positions: torch.Tensor,  # [k_len], int64 (may be unsorted after ring wraparound!)
    window_size: int,
    num_sink_tokens: int,
) -> torch.Tensor:
    """Return boolean mask `[q_len, k_len]` where True means query `t` is ALLOWED to attend to key `j`.

    Rule:
      Query at absolute position `q` may attend to key at absolute position `k` IFF:
        1. Causal: `k <= q`, AND
        2. Within window OR sink: `(k < num_sink_tokens) OR ((q - k) < window_size)`.
    """
    raise NotImplementedError("TODO(2): Implement build_swa_sink_mask()")


# ---------------------------------------------------------------------------
# 3. Unified SWA + Circular Sink Cache + Optional Qwen Gated Attention Forward
# ---------------------------------------------------------------------------


def sliding_window_attention_forward(
    module: SWAAttentionModule,
    hidden_states: torch.Tensor,  # [B, q_len, hidden_size]
    position_ids: torch.Tensor,   # [B, q_len], int64 (assume batch shares positions `position_ids[0]`)
    cache: CircularSinkKVCache,
) -> torch.Tensor:
    """Compute incremental Sliding Window (+ Sink + optional Qwen Output Gate) attention `[B, q_len, hidden_size]`.

    Invariants:
      1. Project Q, K, V, apply `module.q_norm` and `module.k_norm` BEFORE RoPE, then apply RoPE
         at the TRUE absolute `position_ids` (never reset positions modulo `window_size`!).
      2. Update `cache` via `cache.update(k, v, position_ids[0])` -> `(k_valid, v_valid, k_positions)`.
      3. Expand KV heads with `repeat_kv(..., module.num_kv_groups)`.
      4. Build allowed mask with
         `build_swa_sink_mask(position_ids[0], k_positions, cache.window_size, cache.num_sink_tokens)`.
      5. Compute scaled dot-product attention with float32 softmax and reshape to `[B, q_len, H * D]`.
      6. If `module.g_proj is not None` (Qwen Gated Attention): multiply the SDPA output elementwise
         by `torch.sigmoid(module.g_proj(hidden_states))` BEFORE `module.o_proj`.
      7. Project with `module.o_proj` and return `[B, q_len, hidden_size]`.
    """
    raise NotImplementedError("TODO(3): Implement sliding_window_attention_forward()")
