"""Reference Kimi Delta Attention (KDA / Kimi Linear) config & Exact Channel-Wise DPLR Oracle.

Reference paper:
  Moonshot AI (Kimi Team), "Kimi Linear: An Expressive, Efficient Attention Architecture",
  2025 (arXiv:2510.26692).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class KDAConfig:
    """Compact multi-head Kimi Delta Attention configuration."""

    num_heads: int = 4     # H
    key_dim: int = 32      # d_k (each channel has its OWN decay gate!)
    value_dim: int = 32    # d_v
    chunk_size: int = 8    # C


def make_random_kda_inputs(
    batch_size: int,
    seq_len: int,
    config: KDAConfig,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    max_neg_log_decay: float = 0.6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate well-conditioned KDA inputs `(q, k, v, g, beta)`.

    Key difference vs. Gated DeltaNet:
      `g` has shape `[B, H, T, d_k]` (PER-CHANNEL log-decay <= 0) instead of `[B, H, T]`!
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    H, Dk, Dv = config.num_heads, config.key_dim, config.value_dim

    q = F.normalize(torch.randn((batch_size, H, seq_len, Dk), generator=gen, dtype=dtype), p=2, dim=-1).to(device)
    k = F.normalize(torch.randn((batch_size, H, seq_len, Dk), generator=gen, dtype=dtype), p=2, dim=-1).to(device)
    v = (torch.randn((batch_size, H, seq_len, Dv), generator=gen, dtype=dtype) * 0.5).to(device)
    g = -(torch.rand((batch_size, H, seq_len, Dk), generator=gen, dtype=dtype) * (max_neg_log_decay - 0.02) + 0.02).to(
        device
    )
    beta = (torch.rand((batch_size, H, seq_len), generator=gen, dtype=dtype) * 0.9 + 0.05).to(device)
    return q, k, v, g, beta


@torch.inference_mode()
def reference_kda_recurrent(
    q: torch.Tensor,                          # [B, H, T, d_k]
    k: torch.Tensor,                          # [B, H, T, d_k] (L2-normalized)
    v: torch.Tensor,                          # [B, H, T, d_v]
    g: torch.Tensor,                          # [B, H, T, d_k] (per-channel log-decay <= 0)
    beta: torch.Tensor,                       # [B, H, T] in (0, 1]
    initial_state: torch.Tensor | None = None,  # [B, H, d_k, d_v]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Golden Oracle: exact step-by-step KDA channel-wise DPLR recurrence in float32.

    Recurrence at step t = 0 .. T-1:
      alpha_t   = exp(g[:, :, t, :])                              # [B, H, d_k] in (0, 1]
      S_decayed = alpha_t[..., None] * S_{t-1}                    # Diag(alpha_t) @ S_{t-1}
      v_pred    = einsum('bhk,bhkv->bhv', k_t, S_decayed)         # k_t^T Diag(alpha_t) S_{t-1}
      delta     = beta_t[..., None] * (v_t - v_pred)              # [B, H, d_v]
      S_t       = S_decayed + einsum('bhk,bhv->bhkv', k_t, delta) # (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + ...
      o_t       = einsum('bhk,bhkv->bhv', q_t, S_t)               # [B, H, d_v]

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
        alpha_t = torch.exp(g_f[:, :, t, :])  # [B, H, Dk]
        k_t = k_f[:, :, t, :]  # [B, H, Dk]
        v_t = v_f[:, :, t, :]  # [B, H, Dv]
        q_t = q_f[:, :, t, :]  # [B, H, Dk]
        b_t = beta_f[:, :, t]  # [B, H]

        state = state * alpha_t.unsqueeze(-1)
        v_pred = torch.einsum("bhk,bhkv->bhv", k_t, state)
        delta = b_t[:, :, None] * (v_t - v_pred)
        state = state + torch.einsum("bhk,bhv->bhkv", k_t, delta)
        o_t = torch.einsum("bhk,bhkv->bhv", q_t, state)
        outs.append(o_t)

    o = torch.stack(outs, dim=2).to(dtype=q.dtype)
    return o, state
