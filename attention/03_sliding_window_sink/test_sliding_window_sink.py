"""Test suite & Full-Masked SWA/Sink/Gated-Attention Oracle."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_KATA_DIR = str(Path(__file__).resolve().parent)
if _KATA_DIR not in sys.path:
    sys.path.insert(0, _KATA_DIR)

from sliding_window_sink import (  # noqa: E402
    CircularSinkKVCache,
    build_swa_sink_mask,
    sliding_window_attention_forward,
)
from swa_reference import SWAAttentionModule, SWAConfig  # noqa: E402


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 0. Scaffold Sanity Check (Passes BEFORE editing sliding_window_sink.py)
# ---------------------------------------------------------------------------


def test_scaffold_swa_oracle_window_and_sink_semantics() -> None:
    torch.manual_seed(0)
    dev = _device()

    # Pure SWA (window=4, sink=0): mutating token 0 must NOT affect token 4 (distance 4 >= window 4)
    cfg_swa = SWAConfig(window_size=4, num_sink_tokens=0)
    mod_swa = SWAAttentionModule(cfg_swa).to(dev).eval()
    x1 = torch.randn(1, 8, cfg_swa.hidden_size, device=dev)
    x2 = x1.clone()
    x2[:, 0, :] += 5.0
    pos = torch.arange(8, device=dev).unsqueeze(0)

    y1 = mod_swa.reference_full_forward(x1, pos)
    y2 = mod_swa.reference_full_forward(x2, pos)
    assert torch.allclose(y1[:, 4:], y2[:, 4:], atol=1e-6)

    # StreamingLLM (window=4, sink=2): mutating token 0 MUST affect token 4 because token 0 is a sink!
    cfg_sink = SWAConfig(window_size=4, num_sink_tokens=2)
    mod_sink = SWAAttentionModule(cfg_sink).to(dev).eval()
    ys1 = mod_sink.reference_full_forward(x1, pos)
    ys2 = mod_sink.reference_full_forward(x2, pos)
    assert not torch.allclose(ys1[:, 4:], ys2[:, 4:], atol=1e-3)


# ---------------------------------------------------------------------------
# 1. Unit Tests: CircularSinkKVCache & build_swa_sink_mask
# ---------------------------------------------------------------------------


def test_circular_sink_kv_cache_wraparound_preserves_sinks_and_window() -> None:
    dev = _device()
    cache = CircularSinkKVCache(
        batch_size=1, num_kv_heads=2, window_size=4, num_sink_tokens=2, head_dim=8, device=dev
    )
    assert cache.capacity == 6

    # Feed 15 tokens in chunks of size <= window_size (forces multiple ring wraparounds!)
    for start in range(0, 15, 3):
        pos = torch.arange(start, start + 3, device=dev, dtype=torch.long)
        # Encode absolute position directly into k values so we can verify exact contents
        k = pos.view(1, 1, 3, 1).float().expand(1, 2, 3, 8).clone()
        v = k * 2.0
        k_valid, v_valid, k_pos = cache.update(k, v, pos)

    assert cache.total_tokens_seen == 15
    assert k_valid.shape == (1, 2, 6, 8)
    # Sinks {0, 1} + latest 4 tokens {11, 12, 13, 14} MUST be present
    assert set(k_pos.tolist()) == {0, 1, 11, 12, 13, 14}
    # Verify values stored at each position match their recorded k_pos
    for idx, p in enumerate(k_pos.tolist()):
        assert torch.allclose(k_valid[0, 0, idx], torch.full((8,), float(p), device=dev))
        assert torch.allclose(v_valid[0, 0, idx], torch.full((8,), float(2 * p), device=dev))


def test_build_swa_sink_mask_with_unsorted_ring_positions() -> None:
    # Unsorted k_positions after wraparound: sinks [0, 1], ring [8, 9, 6, 7]
    q_pos = torch.tensor([8, 9], dtype=torch.long)
    k_pos = torch.tensor([0, 1, 8, 9, 6, 7], dtype=torch.long)
    mask = build_swa_sink_mask(q_pos, k_pos, window_size=3, num_sink_tokens=2)
    assert mask.dtype == torch.bool
    assert mask.shape == (2, 6)
    # q=8: allowed k in {0, 1} U {6, 7, 8} -> k=9 masked out
    assert mask[0].tolist() == [True, True, True, False, True, True]
    # q=9: allowed k in {0, 1} U {7, 8, 9} -> k=6 masked out
    assert mask[1].tolist() == [True, True, True, True, False, True]


# ---------------------------------------------------------------------------
# 2. End-to-End Parity: Incremental Circular SWA / Sink / Gated vs Full Oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("window_size", "num_sink_tokens", "use_output_gate"),
    [
        (6, 0, False),  # Pure Mistral/Gemma Sliding Window
        (5, 2, False),  # StreamingLLM (Sink + Rolling Window)
        (5, 0, True),   # Qwen Gated Attention + SWA
        (4, 2, True),   # Combined Sink + SWA + Output Gate
    ],
)
def test_sliding_window_attention_incremental_matches_full_oracle(
    window_size: int,
    num_sink_tokens: int,
    use_output_gate: bool,
) -> None:
    torch.manual_seed(42 + window_size * 10 + num_sink_tokens)
    dev = _device()
    cfg = SWAConfig(
        window_size=window_size,
        num_sink_tokens=num_sink_tokens,
        use_output_gate=use_output_gate,
    )
    mod = SWAAttentionModule(cfg).to(dev).eval()

    B, total_len = 2, 24  # > 4x window wraparounds!
    x = torch.randn(B, total_len, cfg.hidden_size, device=dev)
    pos_full = torch.arange(total_len, device=dev).unsqueeze(0).expand(B, total_len)
    expected = mod.reference_full_forward(x, pos_full)

    cache = CircularSinkKVCache(
        batch_size=B,
        num_kv_heads=cfg.num_kv_heads,
        window_size=window_size,
        num_sink_tokens=num_sink_tokens,
        head_dim=cfg.head_dim,
        dtype=x.dtype,
        device=dev,
    )

    # Feed in mixed chunks (each <= window_size) + single-token decode steps
    chunks = [window_size, window_size - 1, 3]
    rem = total_len - sum(chunks)
    chunks.extend([1] * rem)

    outs = []
    offset = 0
    with torch.inference_mode():
        for c in chunks:
            x_c = x[:, offset : offset + c]
            pos_c = pos_full[:, offset : offset + c]
            outs.append(sliding_window_attention_forward(mod, x_c, pos_c, cache))
            offset += c

    actual = torch.cat(outs, dim=1)
    assert cache.k_cache.shape[2] == num_sink_tokens + window_size
    max_diff = (actual - expected).abs().max().item()
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-4), f"max_diff={max_diff}"
