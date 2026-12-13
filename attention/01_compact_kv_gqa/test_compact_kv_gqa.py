"""Test suite & HuggingFace Oracle for MHA / MQA / GQA kata."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention as HFQwen3Attention

_KATA_DIR = str(Path(__file__).resolve().parent)
if _KATA_DIR not in sys.path:
    sys.path.insert(0, _KATA_DIR)

from compact_kv_gqa import CompactKVAttention, kv_cache_bytes_per_token, repeat_kv  # noqa: E402
from gqa_reference import (  # noqa: E402
    StaticKVCache,
    hf_qwen3_attention_oracle,
    make_qwen3_attn_config,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 0. Scaffold Sanity Check (Passes BEFORE editing compact_kv_gqa.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_kv_heads", [8, 2, 1])
def test_scaffold_hf_oracle_and_state_dict_parity(num_kv_heads: int) -> None:
    """Verify HF Qwen3Attention oracle runs and shares exact state_dict keys with CompactKVAttention."""
    torch.manual_seed(0)
    dev = _device()
    cfg = make_qwen3_attn_config(num_heads=8, num_kv_heads=num_kv_heads, head_dim=32)
    hf_attn = HFQwen3Attention(cfg, layer_idx=0).to(dev).eval()
    ours = CompactKVAttention(cfg).to(dev).eval()

    # Exact 1:1 weight compatibility
    ours.load_state_dict(hf_attn.state_dict(), strict=True)

    x = torch.randn(2, 11, cfg.hidden_size, device=dev)
    pos = torch.arange(11, device=dev).unsqueeze(0).expand(2, 11)
    out = hf_qwen3_attention_oracle(hf_attn, x, pos)
    assert out.shape == (2, 11, cfg.hidden_size)


# ---------------------------------------------------------------------------
# 1. Unit Tests: repeat_kv
# ---------------------------------------------------------------------------


def test_repeat_kv_mha_gqa_mqa() -> None:
    x = torch.arange(2 * 2 * 3 * 4, dtype=torch.float32).view(2, 2, 3, 4)

    # MHA: groups=1 should return identical tensor without modifying values
    y1 = repeat_kv(x, num_kv_groups=1)
    assert y1.shape == (2, 2, 3, 4)
    assert torch.equal(y1, x)

    # GQA: groups=3 -> heads [0,1,2] equal kv head 0; heads [3,4,5] equal kv head 1
    y3 = repeat_kv(x, num_kv_groups=3)
    assert y3.shape == (2, 6, 3, 4)
    for g in range(3):
        assert torch.equal(y3[:, g], x[:, 0])
        assert torch.equal(y3[:, 3 + g], x[:, 1])

    # MQA: 1 KV head expanded to 4 Q heads
    x_mqa = x[:, :1]
    y_mqa = repeat_kv(x_mqa, num_kv_groups=4)
    assert y_mqa.shape == (2, 4, 3, 4)
    for h in range(4):
        assert torch.equal(y_mqa[:, h], x_mqa[:, 0])


# ---------------------------------------------------------------------------
# 2. Full Prefill Parity vs HuggingFace Qwen3Attention (MHA / GQA / MQA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_kv_heads", [8, 2, 1], ids=["MHA_8_8", "GQA_8_2", "MQA_8_1"])
def test_compact_kv_attention_prefill_matches_hf(num_kv_heads: int) -> None:
    torch.manual_seed(42 + num_kv_heads)
    dev = _device()
    cfg = make_qwen3_attn_config(num_heads=8, num_kv_heads=num_kv_heads, head_dim=32)
    hf_attn = HFQwen3Attention(cfg, layer_idx=0).to(dev).eval()
    ours = CompactKVAttention(cfg).to(dev).eval()
    ours.load_state_dict(hf_attn.state_dict(), strict=True)

    B, S = 2, 19
    x = torch.randn(B, S, cfg.hidden_size, device=dev)
    pos = torch.arange(S, device=dev).unsqueeze(0).expand(B, S)

    expected = hf_qwen3_attention_oracle(hf_attn, x, pos)
    with torch.inference_mode():
        actual = ours(x, pos, kv_cache=None)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. Incremental Prefill + Chunked + Decode with StaticKVCache vs HF Full Forward
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_kv_heads", [8, 2, 1], ids=["MHA_8_8", "GQA_8_2", "MQA_8_1"])
def test_compact_kv_attention_cached_decode_matches_hf(num_kv_heads: int) -> None:
    torch.manual_seed(100 + num_kv_heads)
    dev = _device()
    cfg = make_qwen3_attn_config(num_heads=8, num_kv_heads=num_kv_heads, head_dim=32)
    hf_attn = HFQwen3Attention(cfg, layer_idx=0).to(dev).eval()
    ours = CompactKVAttention(cfg).to(dev).eval()
    ours.load_state_dict(hf_attn.state_dict(), strict=True)

    B, total_len = 2, 20
    x = torch.randn(B, total_len, cfg.hidden_size, device=dev)
    pos_full = torch.arange(total_len, device=dev).unsqueeze(0).expand(B, total_len)
    expected_full = hf_qwen3_attention_oracle(hf_attn, x, pos_full)

    # Feed as: prefill 9 tokens -> mid-chunk 5 tokens -> 6 single-token decode steps
    cache = StaticKVCache.allocate(
        batch_size=B,
        num_kv_heads=num_kv_heads,
        max_seq_len=32,
        head_dim=cfg.head_dim,
        dtype=x.dtype,
        device=dev,
    )
    chunks = [9, 5, 1, 1, 1, 1, 1, 1]
    assert sum(chunks) == total_len

    outputs = []
    offset = 0
    with torch.inference_mode():
        for c in chunks:
            x_c = x[:, offset : offset + c, :]
            pos_c = pos_full[:, offset : offset + c]
            outputs.append(ours(x_c, pos_c, kv_cache=cache))
            offset += c

    actual_full = torch.cat(outputs, dim=1)
    assert cache.seq_len == total_len
    assert cache.k_cache.shape[1] == num_kv_heads
    assert torch.allclose(actual_full, expected_full, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. KV Cache Memory Accounting
# ---------------------------------------------------------------------------


def test_kv_cache_bytes_per_token() -> None:
    # Qwen3-8B-like proportions: 36 layers, 32 Q heads, 8 KV heads, head_dim=128
    cfg_gqa = make_qwen3_attn_config(num_heads=32, num_kv_heads=8, head_dim=128)
    cfg_gqa.num_hidden_layers = 36
    cfg_mha = make_qwen3_attn_config(num_heads=32, num_kv_heads=32, head_dim=128)
    cfg_mha.num_hidden_layers = 36
    cfg_mqa = make_qwen3_attn_config(num_heads=32, num_kv_heads=1, head_dim=128)
    cfg_mqa.num_hidden_layers = 36

    b_mha = kv_cache_bytes_per_token(cfg_mha, torch.bfloat16)
    b_gqa = kv_cache_bytes_per_token(cfg_gqa, torch.bfloat16)
    b_mqa = kv_cache_bytes_per_token(cfg_mqa, torch.bfloat16)

    assert b_mha == 2 * 36 * 32 * 128 * 2  # 589,824 bytes/token
    assert b_gqa == b_mha // 4
    assert b_mqa == b_mha // 32
    assert kv_cache_bytes_per_token(cfg_gqa, torch.float32) == b_gqa * 2


# ---------------------------------------------------------------------------
# 5. Adversarial & Real-World Edge-Case Tests
# ---------------------------------------------------------------------------


def test_adversarial_qwen3_0_6b_decoupled_head_dim_ne_hidden_size() -> None:
    """Real Qwen3-0.6B has hidden_size=1024 < num_heads*head_dim=16*128=2048!"""
    torch.manual_seed(2026)
    dev = _device()
    cfg = make_qwen3_attn_config(num_heads=8, num_kv_heads=2, head_dim=32)
    cfg.hidden_size = 128  # Intentionally != num_heads * head_dim (256)

    hf_attn = HFQwen3Attention(cfg, layer_idx=0).to(dev).eval()
    ours = CompactKVAttention(cfg).to(dev).eval()
    ours.load_state_dict(hf_attn.state_dict(), strict=True)

    B, S = 2, 13
    x = torch.randn(B, S, cfg.hidden_size, device=dev)
    pos = torch.arange(S, device=dev).unsqueeze(0).expand(B, S)

    expected = hf_qwen3_attention_oracle(hf_attn, x, pos)
    cache = StaticKVCache.allocate(B, cfg.num_key_value_heads, 32, cfg.head_dim, x.dtype, dev)
    with torch.inference_mode():
        o1 = ours(x[:, :1], pos[:, :1], cache)  # Also stresses q_len == 1 prefill!
        o2 = ours(x[:, 1:9], pos[:, 1:9], cache)
        o3 = torch.cat([ours(x[:, i : i + 1], pos[:, i : i + 1], cache) for i in range(9, S)], dim=1)
    actual = torch.cat([o1, o2, o3], dim=1)

    assert actual.shape == (B, S, cfg.hidden_size)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-4)


def test_adversarial_bfloat16_precision_and_dtype_preservation() -> None:
    """Verify bf16 forward + KV cache stays in bf16 (no silent fp32 leak) and matches HF."""
    torch.manual_seed(314)
    dev = _device()
    cfg = make_qwen3_attn_config(num_heads=8, num_kv_heads=2, head_dim=32)
    hf_attn = HFQwen3Attention(cfg, layer_idx=0).to(device=dev, dtype=torch.bfloat16).eval()
    ours = CompactKVAttention(cfg).to(device=dev, dtype=torch.bfloat16).eval()
    ours.load_state_dict(hf_attn.state_dict(), strict=True)

    B, S = 2, 16
    x = torch.randn(B, S, cfg.hidden_size, device=dev, dtype=torch.bfloat16)
    pos = torch.arange(S, device=dev).unsqueeze(0).expand(B, S)

    expected = hf_qwen3_attention_oracle(hf_attn, x, pos)
    cache = StaticKVCache.allocate(B, cfg.num_key_value_heads, 32, cfg.head_dim, torch.bfloat16, dev)
    with torch.inference_mode():
        o_pre = ours(x[:, :10], pos[:, :10], cache)
        o_dec = torch.cat([ours(x[:, i : i + 1], pos[:, i : i + 1], cache) for i in range(10, S)], dim=1)
    actual = torch.cat([o_pre, o_dec], dim=1)

    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    assert torch.allclose(actual, expected, atol=2e-2, rtol=2e-2)


def test_adversarial_nonzero_rope_position_offset() -> None:
    """Verify RoPE strictly respects non-zero starting `position_ids` (e.g. offset=50)."""
    torch.manual_seed(777)
    dev = _device()
    cfg = make_qwen3_attn_config(num_heads=8, num_kv_heads=2, head_dim=32)
    hf_attn = HFQwen3Attention(cfg, layer_idx=0).to(dev).eval()
    ours = CompactKVAttention(cfg).to(dev).eval()
    ours.load_state_dict(hf_attn.state_dict(), strict=True)

    B, S = 2, 12
    x = torch.randn(B, S, cfg.hidden_size, device=dev)
    pos_shifted = (torch.arange(S, device=dev) + 50).unsqueeze(0).expand(B, S)

    expected = hf_qwen3_attention_oracle(hf_attn, x, pos_shifted)
    cache = StaticKVCache.allocate(B, cfg.num_key_value_heads, 32, cfg.head_dim, x.dtype, dev)
    with torch.inference_mode():
        o1 = ours(x[:, :7], pos_shifted[:, :7], cache)
        o2 = ours(x[:, 7:], pos_shifted[:, 7:], cache)
    actual = torch.cat([o1, o2], dim=1)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-4)


def test_adversarial_per_batch_different_position_ids() -> None:
    """Verify RoPE handles different `position_ids` per sample in the same batch."""
    torch.manual_seed(888)
    dev = _device()
    cfg = make_qwen3_attn_config(num_heads=8, num_kv_heads=2, head_dim=32)
    hf_attn = HFQwen3Attention(cfg, layer_idx=0).to(dev).eval()
    ours = CompactKVAttention(cfg).to(dev).eval()
    ours.load_state_dict(hf_attn.state_dict(), strict=True)

    S = 10
    x = torch.randn(2, S, cfg.hidden_size, device=dev)
    pos = torch.stack([torch.arange(S, device=dev), torch.arange(S, device=dev) + 37], dim=0)

    expected = hf_qwen3_attention_oracle(hf_attn, x, pos)
    with torch.inference_mode():
        actual = ours(x, pos, kv_cache=None)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-4)


def test_adversarial_kv_cache_bytes_head_dim_none_fallback() -> None:
    """Some HF configs omit `head_dim` or set it to None (implying `hidden_size // num_attention_heads`)."""
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        num_hidden_layers=36,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=None,
    )
    assert kv_cache_bytes_per_token(cfg, torch.bfloat16) == 2 * 36 * 8 * 128 * 2  # type: ignore[arg-type]
