"""YOCO (You Only Cache Once: Decoder-Decoder) Kata — Implement the 3 core components below.

Read `guide.ipynb` for why YOCO needs only ONE global KV cache and enables lossless Prefill Early-Exit.
Run `uv run pytest attention/04_yoco_decoder_decoder -v` to verify progress.
"""

from __future__ import annotations

import torch
from yoco_reference import YOCOCache, YOCOConfig, YOCOModel, apply_rope_single  # noqa: F401

# ---------------------------------------------------------------------------
# 1. Midpoint Single Global KV Production & Cache Append
# ---------------------------------------------------------------------------


def compute_and_cache_global_kv(
    model: YOCOModel,
    self_decoder_hidden: torch.Tensor,  # [B, q_len, hidden_size]
    cos: torch.Tensor,                  # [B, q_len, head_dim]
    sin: torch.Tensor,                  # [B, q_len, head_dim]
    cache: YOCOCache,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project Self-Decoder output into the model's SINGLE global (K, V) and append to `cache`.

    Invariants:
      1. Normalize `self_decoder_hidden` with `model.kv_norm`.
      2. Project via `model.global_k_proj` and `model.global_v_proj` to shape
         `[B, num_kv_heads, q_len, head_dim]`.
      3. Apply RoPE (`apply_rope_single`) to `global_k` using `(cos, sin)`.
      4. Call `cache.append_global_kv(global_k, global_v)` and return the full prefix
         `(global_k_all: [B, H_kv, total_len, D], global_v_all: [B, H_kv, total_len, D])`.
    """
    raise NotImplementedError("TODO(1): Implement compute_and_cache_global_kv()")


# ---------------------------------------------------------------------------
# 2. YOCO Lossless Prefill with Cross-Decoder Early-Exit
# ---------------------------------------------------------------------------


def yoco_prefill_early_exit(
    model: YOCOModel,
    prompt_ids: torch.Tensor,  # [B, P], int64
    cache: YOCOCache,
) -> torch.Tensor:
    """Prefill `prompt_ids` while skipping Cross-Decoder on tokens `0 .. P-2` (Lossless Early-Exit!).

    Invariants & Requirements:
      1. Embed all `P` prompt tokens (`positions = 0 .. P-1`), compute `(cos, sin)`, and run
         ALL `P` tokens through every layer in `model.self_layers` (passing `cache.self_caches[i]`).
      2. Call `compute_and_cache_global_kv(...)` on ALL `P` Self-Decoder outputs so the single
         global KV cache holds keys/values for all `0 .. P-1`.
      3. **Early-Exit Optimization**:
         Slice ONLY the LAST token's hidden state (`h_last = h[:, -1:, :]`, position `P - 1`,
         and corresponding `cos[:, -1:, :]`, `sin[:, -1:, :]`), and run ONLY that 1 token through
         all `model.cross_layers` attending to `(global_k_all, global_v_all)`.
         (Tests will verify Cross-Decoder layers receive `q_len == 1`, NOT `P`!)
      4. Apply `model.final_norm` and `model.lm_head` -> return next-token logits `[B, 1, vocab_size]`.
    """
    raise NotImplementedError("TODO(2): Implement yoco_prefill_early_exit()")


# ---------------------------------------------------------------------------
# 3. YOCO Single-Token Decode Step
# ---------------------------------------------------------------------------


def yoco_decode_step(
    model: YOCOModel,
    token_ids: torch.Tensor,  # [B, 1], int64
    position: int,            # Exact absolute sequence position of `token_ids`
    cache: YOCOCache,
) -> torch.Tensor:
    """Decode ONE new token at `position`, returning next-token logits `[B, 1, vocab_size]`.

    Invariants:
      1. Build `position_ids` of shape `[B, 1]` filled with `position`, embed `token_ids`,
         and compute `(cos, sin) = model.rotary_emb(h, position_ids)`.
      2. Run `h` through every `model.self_layers[i]` using `cache.self_caches[i]` (O(W) rolling SWA).
      3. Append the new midpoint global KV via `compute_and_cache_global_kv(...)`.
      4. Run `h` through every `model.cross_layers` sharing that single `(global_k_all, global_v_all)`.
      5. Return `model.lm_head(model.final_norm(h))` of shape `[B, 1, vocab_size]`.
    """
    raise NotImplementedError("TODO(3): Implement yoco_decode_step()")
