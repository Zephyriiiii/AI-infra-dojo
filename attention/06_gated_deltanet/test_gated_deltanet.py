"""Test suite & Recurrent Delta-Rule Oracle for Gated DeltaNet (GDN) kata."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_KATA_DIR = str(Path(__file__).resolve().parent)
if _KATA_DIR not in sys.path:
    sys.path.insert(0, _KATA_DIR)

from gated_deltanet import (  # noqa: E402
    compute_chunk_wy_factors,
    gdn_chunkwise_parallel,
    gdn_recurrent_step,
)
from gdn_reference import GatedDeltaNetConfig, make_random_gdn_inputs, reference_gdn_recurrent  # noqa: E402


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 0. Scaffold Sanity Check (Passes BEFORE editing gated_deltanet.py)
# ---------------------------------------------------------------------------


def test_scaffold_gdn_reference_exact_erase_and_overwrite() -> None:
    """Verify the Delta Rule property: with alpha=1, beta=1, writing (k, v_new) overwrites old value for k."""
    dev = _device()
    k = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]], device=dev)  # unit key e_0
    v1 = torch.tensor([[[[10.0, 20.0, 30.0, 40.0]]]], device=dev)
    v2 = torch.tensor([[[[-1.0, -2.0, -3.0, -4.0]]]], device=dev)

    q = torch.cat([k, k], dim=2)
    ks = torch.cat([k, k], dim=2)
    vs = torch.cat([v1, v2], dim=2)
    g = torch.zeros((1, 1, 2), device=dev)     # alpha = 1 (no decay)
    beta = torch.ones((1, 1, 2), device=dev)   # beta = 1 (full overwrite!)

    o, _ = reference_gdn_recurrent(q, ks, vs, g, beta)
    # Step 0 reads v1; Step 1 completely erases v1 along k and reads exact v2!
    assert torch.allclose(o[:, :, 0], v1[:, :, 0], atol=1e-6)
    assert torch.allclose(o[:, :, 1], v2[:, :, 0], atol=1e-6)


# ---------------------------------------------------------------------------
# 1. Unit Test: gdn_recurrent_step
# ---------------------------------------------------------------------------


def test_gdn_recurrent_step_matches_reference() -> None:
    dev = _device()
    cfg = GatedDeltaNetConfig()
    B, T = 2, 16
    q, k, v, g, beta = make_random_gdn_inputs(B, T, cfg, device=dev, seed=11)
    init = torch.randn(B, cfg.num_heads, cfg.key_dim, cfg.value_dim, device=dev) * 0.1
    o_ref, s_ref = reference_gdn_recurrent(q, k, v, g, beta, initial_state=init)

    state = init.clone()
    outs = []
    for t in range(T):
        o_t, state = gdn_recurrent_step(q[:, :, t], k[:, :, t], v[:, :, t], g[:, :, t], beta[:, :, t], state)
        outs.append(o_t)

    o_ours = torch.stack(outs, dim=2)
    assert torch.allclose(o_ours, o_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(state, s_ref, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 2. Unit Test: compute_chunk_wy_factors
# ---------------------------------------------------------------------------


def test_compute_chunk_wy_factors_shapes_and_algebraic_identity() -> None:
    dev = _device()
    cfg = GatedDeltaNetConfig(chunk_size=6)
    q, k, v, g, beta = make_random_gdn_inputs(2, 6, cfg, device=dev, seed=21)

    W, U, gamma = compute_chunk_wy_factors(k, v, g, beta)
    assert W.shape == (2, cfg.num_heads, 6, cfg.key_dim)
    assert U.shape == (2, cfg.num_heads, 6, cfg.value_dim)
    assert gamma.shape == (2, cfg.num_heads, 6)
    assert torch.allclose(gamma, torch.cumsum(g.float(), dim=-1), atol=1e-6)

    # Algebraic identity: with S_0 = 0, chunk end state equals (K * exp(gamma_end - gamma))^T @ U
    _, s_ref = reference_gdn_recurrent(q, k, v, g, beta)
    k_scaled = k.float() * torch.exp(gamma[:, :, -1:] - gamma).unsqueeze(-1)
    s_from_wy = torch.einsum("bhck,bhcv->bhkv", k_scaled, U)
    assert torch.allclose(s_from_wy, s_ref, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. Duality Equivalence: Chunkwise WY Parallel == Exact Recurrent GDN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 4, 7, 16])
@pytest.mark.parametrize("use_initial_state", [False, True])
def test_gdn_chunkwise_parallel_matches_reference(chunk_size: int, use_initial_state: bool) -> None:
    dev = _device()
    cfg = GatedDeltaNetConfig()
    B, T = 2, 23  # Non-divisible length tests padding invariance!
    q, k, v, g, beta = make_random_gdn_inputs(B, T, cfg, device=dev, seed=42 + chunk_size)
    init = (
        torch.randn(B, cfg.num_heads, cfg.key_dim, cfg.value_dim, device=dev) * 0.2
        if use_initial_state
        else None
    )

    o_ref, s_ref = reference_gdn_recurrent(q, k, v, g, beta, initial_state=init)
    o_ours, s_ours = gdn_chunkwise_parallel(q, k, v, g, beta, chunk_size=chunk_size, initial_state=init)

    assert o_ours.shape == o_ref.shape
    assert s_ours.shape == s_ref.shape
    assert torch.allclose(o_ours, o_ref, atol=1e-4, rtol=1e-4), f"o max_diff={(o_ours - o_ref).abs().max().item()}"
    assert torch.allclose(s_ours, s_ref, atol=1e-4, rtol=1e-4), f"s max_diff={(s_ours - s_ref).abs().max().item()}"


def test_gdn_chunked_prefill_plus_recurrent_decode_continuity() -> None:
    dev = _device()
    cfg = GatedDeltaNetConfig()
    B, T_pre, T_dec = 2, 18, 6
    q, k, v, g, beta = make_random_gdn_inputs(B, T_pre + T_dec, cfg, device=dev, seed=88)
    o_ref, s_ref = reference_gdn_recurrent(q, k, v, g, beta)

    o_pre, state = gdn_chunkwise_parallel(
        q[:, :, :T_pre], k[:, :, :T_pre], v[:, :, :T_pre], g[:, :, :T_pre], beta[:, :, :T_pre], chunk_size=8
    )
    o_decs = []
    for t in range(T_pre, T_pre + T_dec):
        ot, state = gdn_recurrent_step(q[:, :, t], k[:, :, t], v[:, :, t], g[:, :, t], beta[:, :, t], state)
        o_decs.append(ot)

    o_all = torch.cat([o_pre, torch.stack(o_decs, dim=2)], dim=2)
    assert torch.allclose(o_all, o_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(state, s_ref, atol=1e-4, rtol=1e-4)
