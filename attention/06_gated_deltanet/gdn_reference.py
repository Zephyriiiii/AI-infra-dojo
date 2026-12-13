"""Reference Gated DeltaNet (GDN) config & Exact Recurrent Delta-Rule Oracle.

Reference paper:
  Yang, Kautz, Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule",
  ICLR 2025 (arXiv:2412.06464).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class GatedDeltaNetConfig:
    """Compact multi-head Gated DeltaNet configuration."""

    num_heads: int = 4     # H
    key_dim: int = 32      # d_k
    value_dim: int = 32    # d_v
    chunk_size: int = 8    # C


def make_random_gdn_inputs(
    batch_size: int,
    seq_len: int,
    config: GatedDeltaNetConfig,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate well-conditioned Gated DeltaNet inputs `(q, k, v, g, beta)`.

    - `q, k` are L2-normalized along `d_k` (matching real GDN / FLA stability requirements).
    - `g` is scalar log-decay per head & token in `[-0.5, -0.02]` (so `alpha = exp(g) in (0, 1)`).
    - `beta` is delta-rule learning rate in `(0.05, 0.95)`.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    H, Dk, Dv = config.num_heads, config.key_dim, config.value_dim

    q = F.normalize(torch.randn((batch_size, H, seq_len, Dk), generator=gen, dtype=dtype), p=2, dim=-1).to(device)
    k = F.normalize(torch.randn((batch_size, H, seq_len, Dk), generator=gen, dtype=dtype), p=2, dim=-1).to(device)
    v = (torch.randn((batch_size, H, seq_len, Dv), generator=gen, dtype=dtype) * 0.5).to(device)
    g = -(torch.rand((batch_size, H, seq_len), generator=gen, dtype=dtype) * 0.48 + 0.02).to(device)
    beta = (torch.rand((batch_size, H, seq_len), generator=gen, dtype=dtype) * 0.9 + 0.05).to(device)
    return q, k, v, g, beta


@torch.inference_mode()
def reference_gdn_recurrent(
    q: torch.Tensor,                          # [B, H, T, d_k]
    k: torch.Tensor,                          # [B, H, T, d_k] (L2-normalized)
    v: torch.Tensor,                          # [B, H, T, d_v]
    g: torch.Tensor,                          # [B, H, T] (log-decay <= 0)
    beta: torch.Tensor,                       # [B, H, T] in (0, 1]
    initial_state: torch.Tensor | None = None,  # [B, H, d_k, d_v]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Golden Oracle: exact step-by-step Gated Delta Rule recurrence in float32.

    Recurrence at step t = 0 .. T-1:
      alpha_t = exp(g[:, :, t])                                  # [B, H]
      S_decayed = alpha_t[..., None, None] * S_{t-1}             # [B, H, d_k, d_v]
      retrieved_v = einsum('bhk,bhkv->bhv', k_t, S_decayed)      # [B, H, d_v]
      delta = beta_t[..., None] * (v_t - retrieved_v)            # [B, H, d_v]
      S_t = S_decayed + einsum('bhk,bhv->bhkv', k_t, delta)      # [B, H, d_k, d_v]
      o_t = einsum('bhk,bhkv->bhv', q_t, S_t)                    # [B, H, d_v]

    Equivalently:
      S_t = alpha_t * (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T.

    Returns:
      o:           [B, H, T, d_v] (same dtype as q)
      final_state: [B, H, d_k, d_v] (float32)
    """
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    state = (
        torch.zeros((B, H, Dk, Dv), dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.to(dtype=torch.float32, device=q.device).clone()
    )

    q_f, k_f, v_f, g_f, beta_f = q.float(), k.float(), v.float(), g.float(), beta.float()
    outs = []
    for t in range(T):
        alpha_t = torch.exp(g_f[:, :, t])  # [B, H]
        k_t = k_f[:, :, t, :]  # [B, H, Dk]
        v_t = v_f[:, :, t, :]  # [B, H, Dv]
        q_t = q_f[:, :, t, :]  # [B, H, Dk]
        b_t = beta_f[:, :, t]  # [B, H]

        state = state * alpha_t[:, :, None, None]
        v_pred = torch.einsum("bhk,bhkv->bhv", k_t, state)
        delta = b_t[:, :, None] * (v_t - v_pred)
        state = state + torch.einsum("bhk,bhv->bhkv", k_t, delta)
        o_t = torch.einsum("bhk,bhkv->bhv", q_t, state)
        outs.append(o_t)

    o = torch.stack(outs, dim=2).to(dtype=q.dtype)
    return o, state
