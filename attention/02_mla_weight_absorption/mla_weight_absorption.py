"""DeepSeek MLA (Multi-Head Latent Attention) & Weight Absorption Kata.

Read `guide.ipynb` for the Decoupled RoPE & Matrix Absorption algebra.
Run `uv run pytest attention/02_mla_weight_absorption -v` to verify progress.
"""

from __future__ import annotations

import torch
from mla_reference import MLAConfig, MLALatentCache, MLAModule, apply_rope_single  # noqa: F401

# ---------------------------------------------------------------------------
# 1. Latent KV Compression & Headless Cache Update
# ---------------------------------------------------------------------------


def compress_and_cache_kv(
    module: MLAModule,
    hidden_states: torch.Tensor,  # [B, q_len, hidden_size]
    position_ids: torch.Tensor,   # [B, q_len], int64
    latent_cache: MLALatentCache,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress KV into `[c_kv, k_pe]`, apply norm & decoupled RoPE, and append to `latent_cache`.

    Invariants:
      1. Project `hidden_states` with `module.kv_a_proj_with_mqa` and split along last dim into:
         - `c_kv`: `[B, q_len, kv_lora_rank]`
         - `k_pe`: `[B, q_len, qk_rope_head_dim]`
      2. Apply `module.kv_a_layernorm` ONLY to `c_kv`.
      3. Apply RoPE (`module.rotary_emb` + `apply_rope_single`) ONLY to `k_pe`.
      4. Call `latent_cache.append(c_kv, k_pe)` and return the full cached prefix:
         `(c_kv_cached: [B, k_len, kv_lora_rank], k_pe_cached: [B, k_len, qk_rope_head_dim])`.
      5. MUST NOT invoke `module.kv_b_proj` here (keep cache headless!).
    """
    raise NotImplementedError("TODO(1): Implement compress_and_cache_kv()")


# ---------------------------------------------------------------------------
# 2. Weight-Absorbed MLA Attention (No Materialized Full K/V!)
# ---------------------------------------------------------------------------


def mla_absorbed_attention(
    module: MLAModule,
    hidden_states: torch.Tensor,  # [B, q_len, hidden_size]
    position_ids: torch.Tensor,   # [B, q_len], int64
    latent_cache: MLALatentCache,
) -> torch.Tensor:
    """Compute exact MLA output `[B, q_len, hidden_size]` via Matrix Absorption (W_UK -> Q, W_UV -> Out).

    Algebraic & Structural Invariants:
      1. Compute `(c_kv_all, k_pe_all) = compress_and_cache_kv(module, hidden_states, position_ids, latent_cache)`.
         Let `k_len = c_kv_all.shape[1]` and `past_len = k_len - q_len`.
      2. Compute Q branch: `q_a_proj` -> `q_a_layernorm` -> `q_b_proj` -> split into
         `q_nope: [B, H, q_len, d_nope]` and `q_pe: [B, H, q_len, d_r]`, and apply RoPE to `q_pe`.
      3. Extract per-head up-projection weights from `module.kv_b_proj.weight`
         (shape `[H * (d_nope + d_v), d_c]` -> reshape `[H, d_nope + d_v, d_c]`):
         - `w_uk`: `[H, d_nope, d_c]`
         - `w_uv`: `[H, d_v, d_c]`
      4. **Absorb W_UK into q_nope** (`q_abs: [B, H, q_len, d_c]`) so attention scores are computed
         directly against the headless `c_kv_all: [B, k_len, d_c]` plus `q_pe @ k_pe_all^T`,
         scaled by `module.scaling`, with **bottom-right causal mask** (`j <= past_len + t`).
      5. Compute softmax in `float32`, cast back to `q_nope.dtype`, aggregate directly over
         compressed `c_kv_all` (`o_latent: [B, H, q_len, d_c]`), project via `w_uv` to
         `[B, H, q_len, d_v]`, reshape to `[B, q_len, H * d_v]`, and apply `module.o_proj`.
      6. Output MUST match `module.reference_uncompressed_forward` to `atol=1e-5` (fp32) WITHOUT
         calling `module.kv_b_proj(c_kv_all)`!
    """
    raise NotImplementedError("TODO(2): Implement mla_absorbed_attention()")


# ---------------------------------------------------------------------------
# 3. KV Cache Compression Ratio vs. Standard MHA
# ---------------------------------------------------------------------------


def mla_kv_compression_ratio(config: MLAConfig) -> float:
    """Return how many times smaller MLA's KV cache is compared to standard MHA of the same head dims.

    Formula contract:
      - Standard MHA stores per token per layer: `num_heads * (qk_head_dim + v_head_dim)` elements
        (K has `qk_nope_head_dim + qk_rope_head_dim`, V has `v_head_dim`).
      - MLA stores per token per layer: `kv_lora_rank + qk_rope_head_dim` elements.
      - Return `mha_elements / mla_elements` as a float.
    """
    raise NotImplementedError("TODO(3): Implement mla_kv_compression_ratio()")
