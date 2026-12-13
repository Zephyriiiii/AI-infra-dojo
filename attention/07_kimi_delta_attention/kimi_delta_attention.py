"""Kimi Delta Attention (KDA) Kata — Channel-Wise Gated DPLR Recurrence + Chunkwise WY.

Read `guide.ipynb` for how KDA generalizes GDN from scalar decay to channel-wise DPLR transitions.
Run `uv run pytest attention/07_kimi_delta_attention -v` to verify progress.
"""

from __future__ import annotations

import torch

# ---------------------------------------------------------------------------
# 1. O(1) Single-Token KDA Recurrent Decode Step (Channel-Wise Decay)
# ---------------------------------------------------------------------------


def kda_recurrent_step(
    q_t: torch.Tensor,    # [B, H, d_k]
    k_t: torch.Tensor,    # [B, H, d_k]
    v_t: torch.Tensor,    # [B, H, d_v]
    g_t: torch.Tensor,    # [B, H, d_k] (PER-CHANNEL log-decay <= 0)
    beta_t: torch.Tensor, # [B, H] in (0, 1]
    state: torch.Tensor,  # [B, H, d_k, d_v] (float32 state S_{t-1})
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance KDA state by ONE token using Diagonal-Plus-Low-Rank (DPLR) transition.

    Recurrence:
      alpha_t   = exp(g_t)                                        # [B, H, d_k]
      S_decayed = Diag(alpha_t) @ state                           # row-wise scaling along d_k!
      v_pred    = k_t^T S_decayed
      S_new     = S_decayed + beta_t * k_t (v_t - v_pred)^T
      o_t       = q_t^T S_new

    Returns:
      o_t:        [B, H, d_v] (same dtype as `q_t`)
      next_state: [B, H, d_k, d_v] (float32)
    """
    raise NotImplementedError("TODO(1): Implement kda_recurrent_step()")


# ---------------------------------------------------------------------------
# 2. Numerically Stable Channel-Wise DPLR Chunk WY Factors
# ---------------------------------------------------------------------------


def compute_kda_chunk_wy(
    k_chunk: torch.Tensor,     # [B, H, C, d_k]
    v_chunk: torch.Tensor,     # [B, H, C, d_v]
    g_chunk: torch.Tensor,     # [B, H, C, d_k] (per-channel log-decay <= 0)
    beta_chunk: torch.Tensor,  # [B, H, C]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact channel-wise WY factors `(W, U, gamma)` for a chunk of length `C` (float32).

    Mathematical Definition (see `guide.ipynb` Section 2.2):
      - `gamma`: [B, H, C, d_k] — per-channel cumulative log-decay `gamma[r, d] = sum_{j=0}^{r} g[j, d]`.
      - Strictly lower-triangular matrix `L` of shape `[B, H, C, C]`:
            L[r, j] = beta[r] * sum_d (k[r, d] * exp(gamma[r, d] - gamma[j, d]) * k[j, d])
        for `r > j`, and `0` for `r <= j`.
      - Unit lower-triangular linear system `(I + L)`:
            (I + L) @ U = Diag(beta) @ V                          -> U: [B, H, C, d_v]
            (I + L) @ W = Diag(beta) @ (K * exp(gamma))           -> W: [B, H, C, d_k]

    Numerical Stability Warning:
      - `gamma` can become strongly negative (e.g. `-80.0`) inside a chunk!
      - Do NOT factor `exp(gamma[r] - gamma[j])` naively as `exp(gamma[r]) * exp(-gamma[j])`,
        which overflows float32 (`exp(+80)` -> `inf` / `nan`)!
      - Compute `exp(gamma[r] - gamma[j])` directly on the non-positive difference `(r > j)`!
    """
    raise NotImplementedError("TODO(2): Implement compute_kda_chunk_wy()")


# ---------------------------------------------------------------------------
# 3. Full Chunkwise Parallel Kimi Delta Attention
# ---------------------------------------------------------------------------


def kda_chunkwise_parallel(
    q: torch.Tensor,                           # [B, H, T, d_k]
    k: torch.Tensor,                           # [B, H, T, d_k]
    v: torch.Tensor,                           # [B, H, T, d_v]
    g: torch.Tensor,                           # [B, H, T, d_k] (per-channel log-decay <= 0)
    beta: torch.Tensor,                        # [B, H, T]
    chunk_size: int = 8,
    initial_state: torch.Tensor | None = None,  # [B, H, d_k, d_v]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact KDA output & final state via Channel-Wise DPLR Chunkwise WY Parallelization.

    Algorithmic Contract:
      1. Handle arbitrary `T` (right-pad with zeros to a multiple of `chunk_size`; padded steps
         have `g=0` and `beta=0` so `final_state` is untouched).
      2. For each chunk `c = 0 .. K-1` with chunk start state `S` (`[B, H, d_k, d_v]`):
         - `(W, U, gamma) = compute_kda_chunk_wy(k_c, v_c, g_c, beta_c)`
         - `U_tilde = U - W @ S` (`[B, H, C, d_v]`)
         - Causal intra-chunk attention matrix `A` (`[B, H, C, C]`):
               `A[r, j] = sum_d (q[r, d] * exp(gamma[r, d] - gamma[j, d]) * k[j, d])` for `r >= j`, else `0`
           (again: compute safely on `gamma[r] - gamma[j] <= 0` so strong decays never overflow!).
         - Chunk output:
               `O_c = (Q_c * exp(gamma)) @ S + A @ U_tilde`
         - Advance inter-chunk state to chunk end:
               `S = exp(gamma[:, :, -1, :])[..., None] * S`
                   `+ (K_c * exp(gamma[:, :, -1:, :] - gamma))^T @ U_tilde`
      3. Slice concatenated outputs back to length `T` and return `(o: [B, H, T, d_v], final_state: [B, H, d_k, d_v])`.
         Must match `reference_kda_recurrent` to `atol=1e-4` (including under strong decay `g ~ -10.0`!).
    """
    raise NotImplementedError("TODO(3): Implement kda_chunkwise_parallel()")
