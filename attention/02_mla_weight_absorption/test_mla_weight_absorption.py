"""Test suite & Uncompressed MLA Golden Oracle for DeepSeek MLA Weight Absorption kata."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_KATA_DIR = str(Path(__file__).resolve().parent)
if _KATA_DIR not in sys.path:
    sys.path.insert(0, _KATA_DIR)

from mla_reference import MLAConfig, MLALatentCache, MLAModule  # noqa: E402
from mla_weight_absorption import (  # noqa: E402
    compress_and_cache_kv,
    mla_absorbed_attention,
    mla_kv_compression_ratio,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 0. Scaffold Sanity Checks (Must pass BEFORE editing mla_weight_absorption.py)
# ---------------------------------------------------------------------------


def test_scaffold_uncompressed_mla_is_causal() -> None:
    torch.manual_seed(0)
    dev = _device()
    cfg = MLAConfig()
    mla = MLAModule(cfg).to(dev).eval()

    B, S = 2, 16
    x1 = torch.randn(B, S, cfg.hidden_size, device=dev)
    x2 = x1.clone()
    x2[:, 10:, :] = torch.randn_like(x2[:, 10:, :])  # Mutate future tokens
    pos = torch.arange(S, device=dev).unsqueeze(0).expand(B, S)

    y1 = mla.reference_uncompressed_forward(x1, pos)
    y2 = mla.reference_uncompressed_forward(x2, pos)

    assert y1.shape == (B, S, cfg.hidden_size)
    assert torch.allclose(y1[:, :10], y2[:, :10], atol=1e-6), "Future tokens leaked into past outputs!"


# ---------------------------------------------------------------------------
# 1. Unit Test: compress_and_cache_kv
# ---------------------------------------------------------------------------


def test_compress_and_cache_kv_shapes_and_headless_layout() -> None:
    torch.manual_seed(7)
    dev = _device()
    cfg = MLAConfig()
    mla = MLAModule(cfg).to(dev).eval()
    cache = MLALatentCache.allocate(batch_size=2, max_seq_len=32, config=cfg, device=dev)

    x = torch.randn(2, 10, cfg.hidden_size, device=dev)
    pos = torch.arange(10, device=dev).unsqueeze(0).expand(2, 10)

    with torch.inference_mode():
        c1, kpe1 = compress_and_cache_kv(mla, x[:, :6], pos[:, :6], cache)
        assert c1.shape == (2, 6, cfg.kv_lora_rank)
        assert kpe1.shape == (2, 6, cfg.qk_rope_head_dim)
        assert cache.seq_len == 6

        c2, kpe2 = compress_and_cache_kv(mla, x[:, 6:], pos[:, 6:], cache)
        assert c2.shape == (2, 10, cfg.kv_lora_rank)
        assert kpe2.shape == (2, 10, cfg.qk_rope_head_dim)
        assert cache.seq_len == 10
        assert torch.allclose(c2[:, :6], c1, atol=1e-6)
        assert torch.allclose(kpe2[:, :6], kpe1, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Exact Equivalence: Weight-Absorbed MLA == Uncompressed MLA (Prefill + Decode)
# ---------------------------------------------------------------------------


def test_mla_absorbed_prefill_matches_uncompressed_oracle() -> None:
    torch.manual_seed(42)
    dev = _device()
    cfg = MLAConfig()
    mla = MLAModule(cfg).to(dev).eval()

    B, S = 2, 18
    x = torch.randn(B, S, cfg.hidden_size, device=dev)
    pos = torch.arange(S, device=dev).unsqueeze(0).expand(B, S)

    expected = mla.reference_uncompressed_forward(x, pos)

    # Guard: ensure mla_absorbed_attention NEVER calls kv_b_proj.forward() to materialize full K/V!
    def _forbid_materialize(*args, **kwargs):
        raise AssertionError("Do NOT call kv_b_proj(c_kv) directly — absorb W_UK and W_UV instead!")

    mla.kv_b_proj.forward = _forbid_materialize  # type: ignore[method-assign]

    cache = MLALatentCache.allocate(batch_size=B, max_seq_len=32, config=cfg, device=dev)
    with torch.inference_mode():
        actual = mla_absorbed_attention(mla, x, pos, cache)

    max_diff = (actual - expected).abs().max().item()
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-4), f"max_diff={max_diff}"


def test_mla_absorbed_chunked_and_decode_matches_uncompressed_oracle() -> None:
    torch.manual_seed(123)
    dev = _device()
    cfg = MLAConfig()
    mla = MLAModule(cfg).to(dev).eval()

    B, total_len = 2, 22
    x = torch.randn(B, total_len, cfg.hidden_size, device=dev)
    pos = torch.arange(total_len, device=dev).unsqueeze(0).expand(B, total_len)
    expected = mla.reference_uncompressed_forward(x, pos)

    cache = MLALatentCache.allocate(batch_size=B, max_seq_len=32, config=cfg, device=dev)
    chunks = [10, 6, 1, 1, 1, 1, 1, 1]
    assert sum(chunks) == total_len

    outs = []
    offset = 0
    with torch.inference_mode():
        for c in chunks:
            outs.append(mla_absorbed_attention(mla, x[:, offset : offset + c], pos[:, offset : offset + c], cache))
            offset += c

    actual = torch.cat(outs, dim=1)
    assert cache.seq_len == total_len
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. Compression Ratio Check (DeepSeek-V3 Real Proportions)
# ---------------------------------------------------------------------------


def test_mla_kv_compression_ratio_deepseek_v3_dims() -> None:
    # Real DeepSeek-V3 MLA dimensions: H=128, d_c=512, d_nope=128, d_rope=64, d_v=128
    v3_cfg = MLAConfig(
        hidden_size=7168,
        num_heads=128,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
    )
    ratio = mla_kv_compression_ratio(v3_cfg)
    expected = (128 * (192 + 128)) / (512 + 64)  # 40960 / 576 ≈ 71.11x
    assert abs(ratio - expected) < 1e-6
