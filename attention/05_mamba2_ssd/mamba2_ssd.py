"""Mamba-2 SSD (Structured State Space Duality) Kata — Implement the 3 dual forms below.

Read `guide.ipynb` for the 1-semiseparable matrix duality and 4-step Chunkwise SSD derivation.
Run `uv run pytest attention/05_mamba2_ssd -v` to verify progress.
"""

from __future__ import annotations

import torch

# ---------------------------------------------------------------------------
# 1. O(1) Single-Token Recurrent Decode Step
# ---------------------------------------------------------------------------


def mamba2_recurrent_step(
    x_t: torch.Tensor,    # [B, H, P]
    dt_t: torch.Tensor,   # [B, H]
    A: torch.Tensor,      # [H] (< 0)
    B_t: torch.Tensor,    # [B, H, N]
    C_t: torch.Tensor,    # [B, H, N]
    D: torch.Tensor,      # [H]
    state: torch.Tensor,  # [B, H, N, P] (float32 recurrent state h_{t-1})
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance Mamba-2 SSM state by ONE token (constant O(H*N*P) memory & compute).

    Recurrence:
      alpha_t = exp(dt_t * A)
      next_state = alpha_t * state + (dt_t * B_t) (x_t)^T
      y_t = (C_t)^T next_state + D * x_t

    Returns:
      y_t:        [B, H, P] (same dtype as `x_t`)
      next_state: [B, H, N, P] (float32)
    """
    raise NotImplementedError("TODO(1): Implement mamba2_recurrent_step()")


# ---------------------------------------------------------------------------
# 2. Quadratic Masked Linear Attention Dual Form (Zero-State Sequence View)
# ---------------------------------------------------------------------------


def mamba2_quadratic_dual(
    x: torch.Tensor,      # [B, T, H, P]
    dt: torch.Tensor,     # [B, T, H]
    A: torch.Tensor,      # [H] (< 0)
    B_ssm: torch.Tensor,  # [B, T, H, N]
    C_ssm: torch.Tensor,  # [B, T, H, N]
    D: torch.Tensor,      # [H]
) -> torch.Tensor:
    """Compute Mamba-2 output `[B, T, H, P]` via the O(T^2) Structured Masked Attention dual form.

    Mathematical Invariant (with initial_state = 0):
      Let g_t = dt_t * A <= 0, and define the 1-semiseparable causal decay matrix L in R^{B x H x T x T}:
        L[t, s] = exp(sum_{r=s+1}^{t} g_r)  for t >= s,  and  0  for t < s.
      Let M = L * (C_ssm @ B_ssm^T)  (causal decayed attention matrix of shape [B, H, T, T]).
      Then:
        Y = M @ (dt * x) + D * x.

    Requirement:
      - Must use matrix multiplications (NO Python loop over `t in range(T)`).
      - Must match `reference_mamba2_scan(..., initial_state=None)[0]` to `atol=1e-4`.
    """
    raise NotImplementedError("TODO(2): Implement mamba2_quadratic_dual()")


# ---------------------------------------------------------------------------
# 3. Hardware-Efficient 4-Step Chunkwise Parallel SSD
# ---------------------------------------------------------------------------


def mamba2_chunkwise_ssd(
    x: torch.Tensor,                           # [B, T, H, P]
    dt: torch.Tensor,                          # [B, T, H]
    A: torch.Tensor,                           # [H] (< 0)
    B_ssm: torch.Tensor,                       # [B, T, H, N]
    C_ssm: torch.Tensor,                       # [B, T, H, N]
    D: torch.Tensor,                           # [H]
    chunk_size: int = 8,
    initial_state: torch.Tensor | None = None,  # [B, H, N, P]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact Mamba-2 output & final state via 4-step Chunkwise SSD (Dao & Gu 2024).

    Algorithmic Contract:
      1. Handle arbitrary `T` (if `T % chunk_size != 0`, right-pad with zeros to a multiple of
         `chunk_size`, run chunkwise SSD, and slice output back to `T` — careful: make sure
         padded steps have `g = 0` and `x = 0` so `final_state` is NOT decayed by padding!).
      2. Partition into `K = T_pad // chunk_size` chunks of length `C = chunk_size`:
         - Step 1 (Intra-chunk diagonal blocks): compute intra-chunk outputs `Y_diag` via GEMM.
         - Step 2 (Local chunk-end states): compute each chunk's contribution `S_local` to end state.
         - Step 3 (Inter-chunk state recurrence): propagate chunk start states `h_start` across
           only `K` chunks starting from `initial_state` (or zeros), yielding `final_state`.
         - Step 4 (Off-diagonal state readout + skip `D * x`): combine `Y_diag + Y_off + D * x`.
      3. Returns `(y: [B, T, H, P], final_state: [B, H, N, P] float32)` matching
         `reference_mamba2_scan` to `atol=1e-4` for ANY `chunk_size >= 1` and ANY `initial_state`.
    """
    raise NotImplementedError("TODO(3): Implement mamba2_chunkwise_ssd()")
