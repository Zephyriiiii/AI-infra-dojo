"""Test suite & Full-Forward Oracle for YOCO (You Only Cache Once) kata."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_KATA_DIR = str(Path(__file__).resolve().parent)
if _KATA_DIR not in sys.path:
    sys.path.insert(0, _KATA_DIR)

from yoco_decoder_decoder import (  # noqa: E402
    compute_and_cache_global_kv,
    yoco_decode_step,
    yoco_prefill_early_exit,
)
from yoco_reference import YOCOCache, YOCOConfig, YOCOModel  # noqa: E402


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 0. Scaffold Sanity Check (Passes BEFORE editing yoco_decoder_decoder.py)
# ---------------------------------------------------------------------------


def test_scaffold_yoco_reference_is_causal() -> None:
    torch.manual_seed(0)
    dev = _device()
    cfg = YOCOConfig()
    model = YOCOModel(cfg).to(dev).eval()

    ids1 = torch.randint(0, cfg.vocab_size, (2, 14), device=dev)
    ids2 = ids1.clone()
    ids2[:, 9:] = torch.randint(0, cfg.vocab_size, (2, 5), device=dev)

    y1 = model.reference_full_forward(ids1)
    y2 = model.reference_full_forward(ids2)
    assert y1.shape == (2, 14, cfg.vocab_size)
    assert torch.allclose(y1[:, :9], y2[:, :9], atol=1e-6)


# ---------------------------------------------------------------------------
# 1. Unit Test: compute_and_cache_global_kv
# ---------------------------------------------------------------------------


def test_compute_and_cache_global_kv() -> None:
    torch.manual_seed(11)
    dev = _device()
    cfg = YOCOConfig()
    model = YOCOModel(cfg).to(dev).eval()
    cache = YOCOCache.allocate(cfg, batch_size=2, max_seq_len=32, device=dev)

    h = torch.randn(2, 10, cfg.hidden_size, device=dev)
    pos = torch.arange(10, device=dev).unsqueeze(0).expand(2, 10)
    cos, sin = model.rotary_emb(h, pos)

    with torch.inference_mode():
        k1, v1 = compute_and_cache_global_kv(model, h[:, :6], cos[:, :6], sin[:, :6], cache)
        assert k1.shape == (2, cfg.num_kv_heads, 6, cfg.head_dim)
        assert v1.shape == (2, cfg.num_kv_heads, 6, cfg.head_dim)
        assert cache.seq_len == 6

        k2, v2 = compute_and_cache_global_kv(model, h[:, 6:], cos[:, 6:], sin[:, 6:], cache)
        assert k2.shape == (2, cfg.num_kv_heads, 10, cfg.head_dim)
        assert torch.allclose(k2[:, :, :6], k1, atol=1e-6)
        assert torch.allclose(v2[:, :, :6], v1, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Lossless Prefill Early-Exit (Verifies Cross-Decoder sees ONLY q_len == 1!)
# ---------------------------------------------------------------------------


def test_yoco_prefill_early_exit_exact_and_actually_skips_cross_tokens() -> None:
    torch.manual_seed(42)
    dev = _device()
    cfg = YOCOConfig(num_self_layers=2, num_cross_layers=3, window_size=5)
    model = YOCOModel(cfg).to(dev).eval()

    B, P = 2, 17
    prompt = torch.randint(0, cfg.vocab_size, (B, P), device=dev)
    ref_logits = model.reference_full_forward(prompt)[:, -1:, :]

    # Spy on CrossDecoderLayer inputs to verify Early-Exit really feeds q_len == 1!
    seen_cross_q_lens: list[int] = []
    handles = [
        layer.register_forward_pre_hook(lambda _mod, args: seen_cross_q_lens.append(args[0].shape[1]))
        for layer in model.cross_layers
    ]
    try:
        cache = YOCOCache.allocate(cfg, batch_size=B, max_seq_len=32, device=dev)
        with torch.inference_mode():
            logits = yoco_prefill_early_exit(model, prompt, cache)
    finally:
        for h in handles:
            h.remove()

    assert logits.shape == (B, 1, cfg.vocab_size)
    assert cache.seq_len == P
    assert seen_cross_q_lens == [1] * cfg.num_cross_layers, (
        f"Early-Exit violated! Cross-Decoder received q_lens={seen_cross_q_lens}, expected [1]*{cfg.num_cross_layers}."
    )
    max_diff = (logits - ref_logits).abs().max().item()
    assert torch.allclose(logits, ref_logits, atol=1e-5, rtol=1e-4), f"max_diff={max_diff}"


# ---------------------------------------------------------------------------
# 3. End-to-End Prefill Early-Exit + Multi-Step Decode vs Reference Rollout
# ---------------------------------------------------------------------------


def test_yoco_prefill_plus_decode_rollout_matches_full_oracle() -> None:
    torch.manual_seed(99)
    dev = _device()
    cfg = YOCOConfig(num_self_layers=2, num_cross_layers=4, window_size=5)
    model = YOCOModel(cfg).to(dev).eval()

    B, P, max_new = 2, 13, 10  # Prompt > window_size and decode > window_size (tests rolling wraparound!)
    prompt = torch.randint(0, cfg.vocab_size, (B, P), device=dev)

    # Golden Reference: naive full recompute every step
    ref_ids = prompt.clone()
    ref_step_logits = []
    with torch.inference_mode():
        for _ in range(max_new):
            step_l = model.reference_full_forward(ref_ids)[:, -1:, :]
            ref_step_logits.append(step_l)
            next_tok = step_l.argmax(dim=-1)
            ref_ids = torch.cat([ref_ids, next_tok], dim=1)

    # YOCO cached Early-Exit Prefill + Decode
    cache = YOCOCache.allocate(cfg, batch_size=B, max_seq_len=32, device=dev)
    ours_ids = prompt.clone()
    with torch.inference_mode():
        l0 = yoco_prefill_early_exit(model, prompt, cache)
        assert torch.allclose(l0, ref_step_logits[0], atol=1e-5, rtol=1e-4)
        next_tok = l0.argmax(dim=-1)
        ours_ids = torch.cat([ours_ids, next_tok], dim=1)

        for step in range(1, max_new):
            pos = P + step - 1
            lt = yoco_decode_step(model, next_tok, position=pos, cache=cache)
            assert torch.allclose(lt, ref_step_logits[step], atol=1e-5, rtol=1e-4)
            next_tok = lt.argmax(dim=-1)
            ours_ids = torch.cat([ours_ids, next_tok], dim=1)

    assert torch.equal(ours_ids, ref_ids)
    assert cache.seq_len == P + max_new - 1
