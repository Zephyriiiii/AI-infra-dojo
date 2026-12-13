"""Test suite & Exact Channel-Wise DPLR Oracle for Kimi Delta Attention (KDA) kata."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_KATA_DIR = str(Path(__file__).resolve().parent)
if _KATA_DIR not in sys.path:
    sys.path.insert(0, _KATA_DIR)

from kda_reference import KDAConfig, make_random_kda_inputs, reference_kda_recurrent  # noqa: E402
from kimi_delta_attention import (  # noqa: E402
    compute_kda_chunk_wy,
    kda_chunkwise_parallel,
    kda_recurrent_step,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 0. Scaffold Sanity Check (Passes BEFORE editing kimi_delta_attention.py)
# ---------------------------------------------------------------------------


def test_scaffold_kda_reference_selective_channel_retention() -> None:
    """Verify KDA's channel-wise gate retains channel 0 while erasing channel 1 independently."""
    dev = _device()
    # Initial state has v=[10, 20] on channel 0 and v=[30, 40] on channel 1
    init = torch.tensor([[[[10.0, 20.0], [30.0, 40.0]]]], device=dev)  # [1, 1, d_k=2, d_v=2]
    q = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]], device=dev)  # step 0 queries ch0, step 1 queries ch1
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    # Channel 0 has g=0 (alpha=1, keep!); Channel 1 has g=-100 (alpha~0, erase!)
    g = torch.tensor([[[[0.0, -100.0], [0.0, -100.0]]]], device=dev)
    beta = torch.zeros((1, 1, 2), device=dev)

    o, _ = reference_kda_recurrent(q, k, v, g, beta, initial_state=init)
    assert torch.allclose(o[0, 0, 0], torch.tensor([10.0, 20.0], device=dev), atol=1e-6)
    assert torch.allclose(o[0, 0, 1], torch.tensor([0.0, 0.0], device=dev), atol=1e-6)


# ---------------------------------------------------------------------------
# 1. Unit Test: kda_recurrent_step
# ---------------------------------------------------------------------------


def test_kda_recurrent_step_matches_reference() -> None:
    dev = _device()
    cfg = KDAConfig()
    B, T = 2, 15
    q, k, v, g, beta = make_random_kda_inputs(B, T, cfg, device=dev, seed=11)
    init = torch.randn(B, cfg.num_heads, cfg.key_dim, cfg.value_dim, device=dev) * 0.1
    o_ref, s_ref = reference_kda_recurrent(q, k, v, g, beta, initial_state=init)

    state = init.clone()
    outs = []
    for t in range(T):
        o_t, state = kda_recurrent_step(q[:, :, t], k[:, :, t], v[:, :, t], g[:, :, t], beta[:, :, t], state)
        outs.append(o_t)

    o_ours = torch.stack(outs, dim=2)
    assert torch.allclose(o_ours, o_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(state, s_ref, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 2. Unit Test: compute_kda_chunk_wy (Including Strong-Decay Overflow Guard)
# ---------------------------------------------------------------------------


def test_compute_kda_chunk_wy_identity_and_numerical_stability() -> None:
    dev = _device()
    cfg = KDAConfig(chunk_size=12)
    # Strong per-step decay (up to -10 per step -> cumulative -120 inside chunk!) catches naive exp(-gamma)!
    q, k, v, g, beta = make_random_kda_inputs(2, 12, cfg, device=dev, seed=29, max_neg_log_decay=10.0)

    W, U, gamma = compute_kda_chunk_wy(k, v, g, beta)
    assert torch.isfinite(W).all(), "W contains NaN/Inf under strong channel decay!"
    assert torch.isfinite(U).all(), "U contains NaN/Inf under strong channel decay!"
    assert W.shape == (2, cfg.num_heads, 12, cfg.key_dim)
    assert U.shape == (2, cfg.num_heads, 12, cfg.value_dim)
    assert gamma.shape == (2, cfg.num_heads, 12, cfg.key_dim)

    _, s_ref = reference_kda_recurrent(q, k, v, g, beta)
    k_scaled = k.float() * torch.exp(gamma[:, :, -1:, :] - gamma)
    s_from_wy = torch.einsum("bhck,bhcv->bhkv", k_scaled, U)
    assert torch.allclose(s_from_wy, s_ref, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. Duality Equivalence: Chunkwise Parallel KDA == Exact Recurrent KDA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 4, 7, 16])
@pytest.mark.parametrize("use_initial_state", [False, True])
def test_kda_chunkwise_parallel_matches_reference(chunk_size: int, use_initial_state: bool) -> None:
    dev = _device()
    cfg = KDAConfig()
    B, T = 2, 23
    q, k, v, g, beta = make_random_kda_inputs(B, T, cfg, device=dev, seed=42 + chunk_size)
    init = (
        torch.randn(B, cfg.num_heads, cfg.key_dim, cfg.value_dim, device=dev) * 0.2
        if use_initial_state
        else None
    )

    o_ref, s_ref = reference_kda_recurrent(q, k, v, g, beta, initial_state=init)
    o_ours, s_ours = kda_chunkwise_parallel(q, k, v, g, beta, chunk_size=chunk_size, initial_state=init)

    assert o_ours.shape == o_ref.shape
    assert s_ours.shape == s_ref.shape
    assert torch.allclose(o_ours, o_ref, atol=1e-4, rtol=1e-4), f"o max_diff={(o_ours - o_ref).abs().max().item()}"
    assert torch.allclose(s_ours, s_ref, atol=1e-4, rtol=1e-4), f"s max_diff={(s_ours - s_ref).abs().max().item()}"


def test_kda_strong_decay_no_overflow_and_decode_continuity() -> None:
    """Stress test: strong channel decays + chunked prefill -> recurrent decode continuity."""
    dev = _device()
    cfg = KDAConfig()
    B, T_pre, T_dec = 2, 19, 5
    q, k, v, g, beta = make_random_kda_inputs(
        B, T_pre + T_dec, cfg, device=dev, seed=101, max_neg_log_decay=8.0
    )
    o_ref, s_ref = reference_kda_recurrent(q, k, v, g, beta)

    o_pre, state = kda_chunkwise_parallel(
        q[:, :, :T_pre], k[:, :, :T_pre], v[:, :, :T_pre], g[:, :, :T_pre], beta[:, :, :T_pre], chunk_size=10
    )
    o_decs = []
    for t in range(T_pre, T_pre + T_dec):
        ot, state = kda_recurrent_step(q[:, :, t], k[:, :, t], v[:, :, t], g[:, :, t], beta[:, :, t], state)
        o_decs.append(ot)

    o_all = torch.cat([o_pre, torch.stack(o_decs, dim=2)], dim=2)
    assert torch.isfinite(o_all).all() and torch.isfinite(state).all()
    assert torch.allclose(o_all, o_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(state, s_ref, atol=1e-4, rtol=1e-4)
