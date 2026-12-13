"""Test suite & Recurrent Scan Oracle for Mamba-2 SSD kata."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_KATA_DIR = str(Path(__file__).resolve().parent)
if _KATA_DIR not in sys.path:
    sys.path.insert(0, _KATA_DIR)

from mamba2_reference import Mamba2SSDConfig, make_random_ssd_inputs, reference_mamba2_scan  # noqa: E402
from mamba2_ssd import mamba2_chunkwise_ssd, mamba2_quadratic_dual, mamba2_recurrent_step  # noqa: E402


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 0. Scaffold Sanity Check (Passes BEFORE editing mamba2_ssd.py)
# ---------------------------------------------------------------------------


def test_scaffold_mamba2_reference_causality_and_state_continuity() -> None:
    dev = _device()
    cfg = Mamba2SSDConfig()
    x, dt, A, B_ssm, C_ssm, D = make_random_ssd_inputs(2, 16, cfg, device=dev, seed=0)

    y_full, s_full = reference_mamba2_scan(x, dt, A, B_ssm, C_ssm, D)
    y1, s1 = reference_mamba2_scan(x[:, :9], dt[:, :9], A, B_ssm[:, :9], C_ssm[:, :9], D)
    y2, s2 = reference_mamba2_scan(x[:, 9:], dt[:, 9:], A, B_ssm[:, 9:], C_ssm[:, 9:], D, initial_state=s1)

    assert torch.allclose(torch.cat([y1, y2], dim=1), y_full, atol=1e-6)
    assert torch.allclose(s2, s_full, atol=1e-6)


# ---------------------------------------------------------------------------
# 1. Unit Test: mamba2_recurrent_step
# ---------------------------------------------------------------------------


def test_mamba2_recurrent_step_matches_reference() -> None:
    dev = _device()
    cfg = Mamba2SSDConfig()
    B, T = 2, 17
    x, dt, A, B_ssm, C_ssm, D = make_random_ssd_inputs(B, T, cfg, device=dev, seed=11)
    init = torch.randn(B, cfg.num_heads, cfg.state_dim, cfg.head_dim, device=dev) * 0.1
    y_ref, s_ref = reference_mamba2_scan(x, dt, A, B_ssm, C_ssm, D, initial_state=init)

    state = init.clone()
    ys = []
    for t in range(T):
        y_t, state = mamba2_recurrent_step(x[:, t], dt[:, t], A, B_ssm[:, t], C_ssm[:, t], D, state)
        ys.append(y_t)

    y_ours = torch.stack(ys, dim=1)
    assert torch.allclose(y_ours, y_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(state, s_ref, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 2. Unit Test: mamba2_quadratic_dual
# ---------------------------------------------------------------------------


def test_mamba2_quadratic_dual_matches_reference() -> None:
    dev = _device()
    cfg = Mamba2SSDConfig()
    x, dt, A, B_ssm, C_ssm, D = make_random_ssd_inputs(2, 23, cfg, device=dev, seed=22)
    y_ref, _ = reference_mamba2_scan(x, dt, A, B_ssm, C_ssm, D)

    y_dual = mamba2_quadratic_dual(x, dt, A, B_ssm, C_ssm, D)
    max_diff = (y_dual - y_ref).abs().max().item()
    assert torch.allclose(y_dual, y_ref, atol=1e-4, rtol=1e-4), f"max_diff={max_diff}"


# ---------------------------------------------------------------------------
# 3. Duality Equivalence: Chunkwise SSD == Exact Recurrent Scan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 4, 7, 16])
@pytest.mark.parametrize("use_initial_state", [False, True])
def test_mamba2_chunkwise_ssd_matches_reference(chunk_size: int, use_initial_state: bool) -> None:
    dev = _device()
    cfg = Mamba2SSDConfig()
    B, T = 2, 25  # Intentionally prime-ish length not divisible by 4, 7, 16!
    x, dt, A, B_ssm, C_ssm, D = make_random_ssd_inputs(B, T, cfg, device=dev, seed=42 + chunk_size)
    init = (
        torch.randn(B, cfg.num_heads, cfg.state_dim, cfg.head_dim, device=dev) * 0.2
        if use_initial_state
        else None
    )

    y_ref, s_ref = reference_mamba2_scan(x, dt, A, B_ssm, C_ssm, D, initial_state=init)
    y_ours, s_ours = mamba2_chunkwise_ssd(x, dt, A, B_ssm, C_ssm, D, chunk_size=chunk_size, initial_state=init)

    assert y_ours.shape == y_ref.shape
    assert s_ours.shape == s_ref.shape
    assert torch.allclose(y_ours, y_ref, atol=1e-4, rtol=1e-4), f"y max_diff={(y_ours - y_ref).abs().max().item()}"
    assert torch.allclose(s_ours, s_ref, atol=1e-4, rtol=1e-4), f"s max_diff={(s_ours - s_ref).abs().max().item()}"


def test_mamba2_chunked_prefill_plus_decode_continuity() -> None:
    """Verify Chunkwise SSD prefill -> Recurrent Decode step-by-step matches full scan."""
    dev = _device()
    cfg = Mamba2SSDConfig()
    B, T_pre, T_dec = 2, 19, 6
    x, dt, A, B_ssm, C_ssm, D = make_random_ssd_inputs(B, T_pre + T_dec, cfg, device=dev, seed=77)
    y_ref, s_ref = reference_mamba2_scan(x, dt, A, B_ssm, C_ssm, D)

    y_pre, state = mamba2_chunkwise_ssd(
        x[:, :T_pre], dt[:, :T_pre], A, B_ssm[:, :T_pre], C_ssm[:, :T_pre], D, chunk_size=8
    )
    y_decs = []
    for t in range(T_pre, T_pre + T_dec):
        yt, state = mamba2_recurrent_step(x[:, t], dt[:, t], A, B_ssm[:, t], C_ssm[:, t], D, state)
        y_decs.append(yt)

    y_all = torch.cat([y_pre, torch.stack(y_decs, dim=1)], dim=1)
    assert torch.allclose(y_all, y_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(state, s_ref, atol=1e-4, rtol=1e-4)
