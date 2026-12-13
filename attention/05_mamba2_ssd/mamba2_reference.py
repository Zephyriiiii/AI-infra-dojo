"""Reference Mamba-2 SSD (Structured State Space Duality) config & Exact Recurrent Oracle.

Reference paper:
  Dao & Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms
  Through Structured State Space Duality", ICML 2024 (arXiv:2405.21060).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Mamba2SSDConfig:
    """Compact Mamba-2 SSD multi-head configuration."""

    num_heads: int = 4     # H
    head_dim: int = 32     # P (value / channel dim per head)
    state_dim: int = 16    # N (SSM state dimension)
    chunk_size: int = 8    # C (block size for chunkwise SSD)


def make_random_ssd_inputs(
    batch_size: int,
    seq_len: int,
    config: Mamba2SSDConfig,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate well-conditioned random Mamba-2 SSD tensors `(x, dt, A, B_ssm, C_ssm, D)`."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    H, P, N = config.num_heads, config.head_dim, config.state_dim

    x = torch.randn((batch_size, seq_len, H, P), generator=gen, dtype=dtype).to(device) * 0.5
    # Positive step sizes dt in ~[0.05, 0.5] and negative decay rates A in [-1.0, -0.1]
    dt = (torch.rand((batch_size, seq_len, H), generator=gen, dtype=dtype) * 0.45 + 0.05).to(device)
    A = -(torch.rand((H,), generator=gen, dtype=dtype) * 0.9 + 0.1).to(device)
    B_ssm = torch.randn((batch_size, seq_len, H, N), generator=gen, dtype=dtype).to(device) * (N**-0.5)
    C_ssm = torch.randn((batch_size, seq_len, H, N), generator=gen, dtype=dtype).to(device) * (N**-0.5)
    D = torch.randn((H,), generator=gen, dtype=dtype).to(device) * 0.5
    return x, dt, A, B_ssm, C_ssm, D


@torch.inference_mode()
def reference_mamba2_scan(
    x: torch.Tensor,                      # [B, T, H, P]
    dt: torch.Tensor,                     # [B, T, H] (> 0)
    A: torch.Tensor,                      # [H] (< 0)
    B_ssm: torch.Tensor,                  # [B, T, H, N]
    C_ssm: torch.Tensor,                  # [B, T, H, N]
    D: torch.Tensor,                      # [H]
    initial_state: torch.Tensor | None = None,  # [B, H, N, P]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Golden Oracle: exact step-by-step Mamba-2 recurrence in float32.

    Recurrence at step t = 0 .. T-1:
      g_t = dt[:, t, :] * A                             # [B, H] (<= 0)
      alpha_t = exp(g_t)                                # [B, H] in (0, 1]
      h_t = alpha_t[..., None, None] * h_{t-1}
            + (dt[:, t, :, None] * B_ssm[:, t])[:, :, :, None] * x[:, t, :, None, :]
      y_t = einsum('bhn,bhnp->bhp', C_ssm[:, t], h_t) + D[None, :, None] * x[:, t]

    Returns:
      y:           [B, T, H, P] (same dtype as x)
      final_state: [B, H, N, P] (float32)
    """
    B, T, H, P = x.shape
    N = B_ssm.shape[-1]
    state = (
        torch.zeros((B, H, N, P), dtype=torch.float32, device=x.device)
        if initial_state is None
        else initial_state.to(dtype=torch.float32, device=x.device).clone()
    )

    x_f, dt_f, A_f = x.float(), dt.float(), A.float()
    B_f, C_f, D_f = B_ssm.float(), C_ssm.float(), D.float()

    ys = []
    for t in range(T):
        g_t = dt_f[:, t, :] * A_f[None, :]  # [B, H]
        alpha_t = torch.exp(g_t)  # [B, H]
        dB_t = dt_f[:, t, :, None] * B_f[:, t, :, :]  # [B, H, N]
        # Outer product update: state [B, H, N, P]
        state = alpha_t[:, :, None, None] * state + dB_t[:, :, :, None] * x_f[:, t, :, None, :]
        y_t = torch.einsum("bhn,bhnp->bhp", C_f[:, t, :, :], state) + D_f[None, :, None] * x_f[:, t, :, :]
        ys.append(y_t)

    y = torch.stack(ys, dim=1).to(dtype=x.dtype)
    return y, state
