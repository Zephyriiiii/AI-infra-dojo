"""Test suite & HuggingFace Oracle for Chunked Prefill kata.

Run fast tests (from repo root or this kata directory):
    pytest inference/01_chunked_prefill -m "not real_model" -v

Run with a real local Qwen3 checkpoint (e.g. Qwen3-0.6B in bf16 on GPU):
    QWEN3_MODEL_PATH=/path/to/Qwen3-0.6B pytest inference/01_chunked_prefill -m real_model -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config
from transformers import Qwen3ForCausalLM as HFQwen3ForCausalLM

# Allow running pytest either from repo root (`uv run pytest inference/01_chunked_prefill`)
# or from inside this kata directory (`cd inference/01_chunked_prefill && uv run pytest`).
_KATA_DIR = str(Path(__file__).resolve().parent)
if _KATA_DIR not in sys.path:
    sys.path.insert(0, _KATA_DIR)

from chunked_prefill import (  # noqa: E402
    ChunkedPrefillEngine,
    ChunkedPrefillScheduler,
    chunked_prefill_attention,
    prepare_step_batch,
)
from qwen3_model import PagedKVCache, Qwen3ForCausalLM, ScheduledChunk, SeqState  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers & Fixtures (Real Qwen3 architecture with compact dimensions)
# ---------------------------------------------------------------------------


def make_small_qwen3_config(tie_word_embeddings: bool = False) -> Qwen3Config:
    """Real Qwen3 architecture (GQA 4:2, QK-Norm, RoPE, SwiGLU) scaled down for fast tests."""
    return Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,  # Real GQA (2 Q heads per KV head)
        head_dim=32,
        rms_norm_eps=1e-6,
        max_position_embeddings=512,
        tie_word_embeddings=tie_word_embeddings,
    )


def get_test_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def hf_and_local_qwen3() -> tuple[HFQwen3ForCausalLM, Qwen3ForCausalLM, torch.device]:
    torch.manual_seed(42)
    device = get_test_device()
    cfg = make_small_qwen3_config(tie_word_embeddings=False)
    hf_model = HFQwen3ForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()
    local_model = Qwen3ForCausalLM.from_hf_model(hf_model).to(device=device, dtype=torch.float32).eval()
    return hf_model, local_model, device


@torch.inference_mode()
def hf_greedy_generate(
    hf_model: HFQwen3ForCausalLM,
    prompt_token_ids: list[int],
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> list[int]:
    """Golden Reference: exact single-sequence greedy decoding via HF transformers."""
    device = next(hf_model.parameters()).device
    ids = list(prompt_token_ids)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        logits = hf_model(input_ids=inp, use_cache=False).logits[0, -1]
        next_tok = int(torch.argmax(logits).item())
        generated.append(next_tok)
        ids.append(next_tok)
        if eos_token_id is not None and next_tok == eos_token_id:
            break
    return generated


# ---------------------------------------------------------------------------
# 0. Scaffold & Baseline Sanity Checks (Must pass BEFORE editing chunked_prefill.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_scaffold_qwen3_matches_hf_transformers(tie_word_embeddings: bool) -> None:
    """Verify our flat Qwen3ForCausalLM matches HuggingFace Qwen3ForCausalLM 1:1."""
    torch.manual_seed(123)
    device = get_test_device()
    cfg = make_small_qwen3_config(tie_word_embeddings=tie_word_embeddings)
    hf_model = HFQwen3ForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()
    local_model = Qwen3ForCausalLM.from_hf_model(hf_model).to(device=device, dtype=torch.float32).eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 29), device=device, dtype=torch.long)
    with torch.inference_mode():
        hf_logits = hf_model(input_ids=input_ids, use_cache=False).logits
        local_logits = local_model.forward_full_nocache(input_ids)

    max_diff = (hf_logits - local_logits).abs().max().item()
    assert torch.allclose(local_logits, hf_logits, atol=1e-5, rtol=1e-4), f"max_diff={max_diff}"


def test_scaffold_paged_kv_cache_allocator() -> None:
    cache = PagedKVCache(num_layers=2, num_blocks=4, block_size=4, num_kv_heads=2, head_dim=32)
    seq = SeqState(seq_id=0, prompt_token_ids=list(range(10)))
    assert cache.num_free_blocks == 4

    cache.ensure_blocks(seq, target_num_tokens=5)
    assert len(seq.block_table) == 2
    assert cache.num_free_blocks == 2

    cache.ensure_blocks(seq, target_num_tokens=10)
    assert len(seq.block_table) == 3
    assert cache.num_free_blocks == 1

    cache.free_seq(seq)
    assert seq.block_table == []
    assert cache.num_free_blocks == 4


# ---------------------------------------------------------------------------
# 1. Unit Tests: ChunkedPrefillScheduler
# ---------------------------------------------------------------------------


def test_scheduler_splits_long_prompt_into_chunks() -> None:
    sched = ChunkedPrefillScheduler(max_num_batched_tokens=10, max_num_seqs=4)
    seq = SeqState(seq_id=1, prompt_token_ids=list(range(25)), max_new_tokens=4)
    sched.add_request(seq)

    # Chunk 1: 10 tokens (intermediate -> needs_logits=False)
    c1 = sched.schedule()
    assert len(c1) == 1
    assert (c1[0].seq.seq_id, c1[0].num_tokens, c1[0].needs_logits) == (1, 10, False)
    seq.num_computed_tokens += 10

    # Chunk 2: 10 tokens (intermediate -> needs_logits=False)
    c2 = sched.schedule()
    assert len(c2) == 1
    assert (c2[0].seq.seq_id, c2[0].num_tokens, c2[0].needs_logits) == (1, 10, False)
    seq.num_computed_tokens += 10

    # Chunk 3: remaining 5 tokens (final prefill chunk -> needs_logits=True)
    c3 = sched.schedule()
    assert len(c3) == 1
    assert (c3[0].seq.seq_id, c3[0].num_tokens, c3[0].needs_logits) == (1, 5, True)
    seq.num_computed_tokens += 5
    seq.output_token_ids.append(99)

    # Step 4: now in decode mode -> 1 token, needs_logits=True
    c4 = sched.schedule()
    assert len(c4) == 1
    assert (c4[0].seq.seq_id, c4[0].num_tokens, c4[0].needs_logits) == (1, 1, True)


def test_scheduler_decode_first_and_mixed_budget() -> None:
    sched = ChunkedPrefillScheduler(max_num_batched_tokens=6, max_num_seqs=3)

    # seq 1: already decoding (prompt=5, computed=5, output=[10])
    s_decode = SeqState(seq_id=1, prompt_token_ids=[1, 2, 3, 4, 5], output_token_ids=[10], num_computed_tokens=5)
    # seq 2: running prefill with 12 tokens left
    s_prefill = SeqState(seq_id=2, prompt_token_ids=list(range(20)), num_computed_tokens=8)
    # seq 3: waiting with 4 tokens
    s_wait = SeqState(seq_id=3, prompt_token_ids=[7, 8, 9, 10])

    # Place s_prefill BEFORE s_decode in running to verify decode-first priority!
    sched.running = [s_prefill, s_decode]
    sched.add_request(s_wait)

    chunks = sched.schedule()
    assert sum(c.num_tokens for c in chunks) == 6
    # Decode must be scheduled (1 token, needs_logits=True), remaining 5 go to running prefill.
    assert [(c.seq.seq_id, c.num_tokens, c.needs_logits) for c in chunks] == [
        (1, 1, True),
        (2, 5, False),
    ]
    # Waiting seq should not have been admitted yet because budget was exhausted.
    assert len(sched.waiting) == 1


# ---------------------------------------------------------------------------
# 2. Unit Tests: prepare_step_batch
# ---------------------------------------------------------------------------


def test_prepare_step_batch_metadata_and_slots() -> None:
    device = get_test_device()
    kv_cache = PagedKVCache(num_layers=2, num_blocks=16, block_size=4, num_kv_heads=2, head_dim=32, device=device)

    # Seq A: mid-prefill, already computed 5 tokens (2 blocks), scheduling 4 more -> total 9 (3 blocks)
    seq_a = SeqState(seq_id=10, prompt_token_ids=list(range(100, 112)), num_computed_tokens=5)
    kv_cache.ensure_blocks(seq_a, 5)
    # Seq B: decode step, prompt len 3, computed 3, output=[200], scheduling 1 token -> total 4 (1 block)
    seq_b = SeqState(seq_id=20, prompt_token_ids=[10, 11, 12], output_token_ids=[200], num_computed_tokens=3)
    kv_cache.ensure_blocks(seq_b, 3)

    scheduled = [
        ScheduledChunk(seq=seq_b, num_tokens=1, needs_logits=True),
        ScheduledChunk(seq=seq_a, num_tokens=4, needs_logits=False),
    ]
    batch = prepare_step_batch(scheduled, kv_cache, device=device)

    assert batch.input_ids.tolist() == [200, 105, 106, 107, 108]
    assert batch.position_ids.tolist() == [3, 5, 6, 7, 8]
    assert batch.cu_seqlens_q.tolist() == [0, 1, 5]
    assert batch.cache_seqlens.tolist() == [4, 9]
    assert batch.max_seqlen_q == 4
    assert batch.max_seqlen_k == 9
    assert batch.logit_indices.tolist() == [0]
    assert batch.emit_seq_ids == [20]

    # Verify block table shape & -1 padding
    assert batch.block_tables.shape == (2, 3)
    assert batch.block_tables[0, 0].item() == seq_b.block_table[0]
    assert batch.block_tables[0, 1:].tolist() == [-1, -1]
    assert batch.block_tables[1].tolist() == seq_a.block_table

    # Verify physical slots match block_table[pos // 4] * 4 + (pos % 4)
    expected_slots = [
        seq_b.block_table[0] * 4 + 3,
        seq_a.block_table[1] * 4 + 1,
        seq_a.block_table[1] * 4 + 2,
        seq_a.block_table[1] * 4 + 3,
        seq_a.block_table[2] * 4 + 0,
    ]
    assert batch.slot_mapping.tolist() == expected_slots


# ---------------------------------------------------------------------------
# 3. Unit Tests: chunked_prefill_attention (Exact Logit Parity with HF)
# ---------------------------------------------------------------------------


def test_chunked_prefill_attention_matches_hf_logits(
    hf_and_local_qwen3: tuple[HFQwen3ForCausalLM, Qwen3ForCausalLM, torch.device],
) -> None:
    hf_model, local_model, device = hf_and_local_qwen3
    cfg = local_model.config
    prompt = [int(x) for x in torch.randint(0, cfg.vocab_size, (29,)).tolist()]

    with torch.inference_mode():
        hf_logits = hf_model(
            input_ids=torch.tensor([prompt], dtype=torch.long, device=device), use_cache=False
        ).logits[0, -1]

    kv_cache = PagedKVCache(
        num_layers=cfg.num_hidden_layers,
        num_blocks=16,
        block_size=4,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=torch.float32,
        device=device,
    )
    seq = SeqState(seq_id=0, prompt_token_ids=prompt)

    # Feed prompt in 3 uneven chunks: 10, 9, 10
    chunk_sizes = [10, 9, 10]
    last_logits = None
    for idx, c_len in enumerate(chunk_sizes):
        is_last = idx == len(chunk_sizes) - 1
        batch = prepare_step_batch([ScheduledChunk(seq=seq, num_tokens=c_len, needs_logits=is_last)], kv_cache, device)
        logits = local_model.forward_packed(batch, kv_cache, chunked_prefill_attention)
        seq.num_computed_tokens += c_len
        if is_last:
            assert logits.shape == (1, cfg.vocab_size)
            last_logits = logits[0]
        else:
            assert logits.shape == (0, cfg.vocab_size)

    assert last_logits is not None
    max_diff = (last_logits - hf_logits).abs().max().item()
    assert torch.allclose(last_logits, hf_logits, atol=1e-5, rtol=1e-4), f"max_diff={max_diff}"


# ---------------------------------------------------------------------------
# 4. End-to-End Engine Tests (Chunked Prefill + Mixed Decode vs HF Oracle)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_num_batched_tokens", [1, 7, 16, 64])
def test_engine_single_long_prompt_various_budgets(
    hf_and_local_qwen3: tuple[HFQwen3ForCausalLM, Qwen3ForCausalLM, torch.device],
    max_num_batched_tokens: int,
) -> None:
    hf_model, local_model, device = hf_and_local_qwen3
    cfg = local_model.config
    torch.manual_seed(7)
    prompt = torch.randint(0, cfg.vocab_size, (37,)).tolist()
    max_new_tokens = 10

    expected = hf_greedy_generate(hf_model, prompt, max_new_tokens=max_new_tokens)

    kv_cache = PagedKVCache(
        num_layers=cfg.num_hidden_layers,
        num_blocks=32,
        block_size=4,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=torch.float32,
        device=device,
    )
    sched = ChunkedPrefillScheduler(max_num_batched_tokens=max_num_batched_tokens, max_num_seqs=4)
    engine = ChunkedPrefillEngine(local_model, kv_cache, sched)

    seq = engine.add_request(seq_id=0, prompt_token_ids=prompt, max_new_tokens=max_new_tokens)
    engine.run_to_completion()

    assert seq.finished
    assert seq.output_token_ids == expected
    assert kv_cache.num_free_blocks == 32, "KV cache block leak detected!"


def test_engine_mixed_prefill_and_decode_matches_hf(
    hf_and_local_qwen3: tuple[HFQwen3ForCausalLM, Qwen3ForCausalLM, torch.device],
) -> None:
    """Simultaneously mix long prefill, short prefill, active decode, and mid-flight arrivals."""
    hf_model, local_model, device = hf_and_local_qwen3
    cfg = local_model.config
    torch.manual_seed(99)

    prompts = {
        0: torch.randint(0, cfg.vocab_size, (43,)).tolist(),
        1: torch.randint(0, cfg.vocab_size, (5,)).tolist(),
        2: torch.randint(0, cfg.vocab_size, (19,)).tolist(),
        3: torch.randint(0, cfg.vocab_size, (31,)).tolist(),  # Arrives mid-flight!
    }
    max_new = {0: 8, 1: 12, 2: 6, 3: 7}
    expected = {sid: hf_greedy_generate(hf_model, prompts[sid], max_new[sid]) for sid in prompts}

    kv_cache = PagedKVCache(
        num_layers=cfg.num_hidden_layers,
        num_blocks=64,
        block_size=4,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=torch.float32,
        device=device,
    )
    sched = ChunkedPrefillScheduler(max_num_batched_tokens=12, max_num_seqs=3)
    engine = ChunkedPrefillEngine(local_model, kv_cache, sched)

    seqs = {
        0: engine.add_request(0, prompts[0], max_new[0]),
        1: engine.add_request(1, prompts[1], max_new[1]),
        2: engine.add_request(2, prompts[2], max_new[2]),
    }

    # Run 4 steps so seq 1 is already decoding while seq 0/2 are mid-prefill, then inject seq 3.
    for _ in range(4):
        engine.step()
    seqs[3] = engine.add_request(3, prompts[3], max_new[3])
    engine.run_to_completion()

    for sid, seq in seqs.items():
        assert seq.finished, f"seq {sid} did not finish"
        assert seq.output_token_ids == expected[sid], f"Mismatch on seq {sid}"
    assert kv_cache.num_free_blocks == 64, "KV cache block leak detected!"


def test_engine_eos_stops_early_and_frees_blocks(
    hf_and_local_qwen3: tuple[HFQwen3ForCausalLM, Qwen3ForCausalLM, torch.device],
) -> None:
    hf_model, local_model, device = hf_and_local_qwen3
    cfg = local_model.config
    torch.manual_seed(2026)
    prompt = torch.randint(0, cfg.vocab_size, (15,)).tolist()

    full_out = hf_greedy_generate(hf_model, prompt, max_new_tokens=8)
    # Pick the 3rd generated token as EOS so generation must stop at length 3.
    eos_id = full_out[2]
    expected = hf_greedy_generate(hf_model, prompt, max_new_tokens=8, eos_token_id=eos_id)
    assert len(expected) <= 3

    # Tight block budget (only 8 blocks of size 4 = 32 slots), run 2 requests sequentially.
    kv_cache = PagedKVCache(
        num_layers=cfg.num_hidden_layers,
        num_blocks=8,
        block_size=4,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=torch.float32,
        device=device,
    )
    sched = ChunkedPrefillScheduler(max_num_batched_tokens=6, max_num_seqs=1)
    engine = ChunkedPrefillEngine(local_model, kv_cache, sched)

    s0 = engine.add_request(0, prompt, max_new_tokens=8, eos_token_id=eos_id)
    s1 = engine.add_request(1, prompt, max_new_tokens=8, eos_token_id=eos_id)
    engine.run_to_completion()

    assert s0.output_token_ids == expected
    assert s1.output_token_ids == expected
    assert kv_cache.num_free_blocks == 8


# ---------------------------------------------------------------------------
# 5. Optional Real Checkpoint Verification (e.g., Qwen3-0.6B in bf16 on GPU)
# ---------------------------------------------------------------------------


@pytest.mark.real_model
def test_real_qwen3_checkpoint_end_to_end() -> None:
    model_path = os.environ.get("QWEN3_MODEL_PATH")
    if not model_path:
        pytest.skip("Set QWEN3_MODEL_PATH=/path/to/Qwen3-0.6B to run real checkpoint verification.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    hf_model = HFQwen3ForCausalLM.from_pretrained(model_path, torch_dtype=dtype).to(device).eval()
    local_model = Qwen3ForCausalLM.from_hf_model(hf_model).to(device=device, dtype=dtype).eval()
    cfg = local_model.config

    texts = [
        "Explain how chunked prefill reduces inter-token latency in LLM serving in two sentences:",
        "1 + 1 =",
    ]
    prompts = [tokenizer.encode(t) for t in texts]
    max_new_tokens = 24

    expected = [
        hf_greedy_generate(hf_model, p, max_new_tokens=max_new_tokens, eos_token_id=tokenizer.eos_token_id)
        for p in prompts
    ]

    kv_cache = PagedKVCache(
        num_layers=cfg.num_hidden_layers,
        num_blocks=128,
        block_size=16,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
        dtype=dtype,
        device=device,
    )
    sched = ChunkedPrefillScheduler(max_num_batched_tokens=8, max_num_seqs=4)
    engine = ChunkedPrefillEngine(local_model, kv_cache, sched)

    seqs = [
        engine.add_request(i, p, max_new_tokens=max_new_tokens, eos_token_id=tokenizer.eos_token_id)
        for i, p in enumerate(prompts)
    ]
    engine.run_to_completion()

    for i, seq in enumerate(seqs):
        assert seq.output_token_ids == expected[i], (
            f"Prompt {i} diverged!\n"
            f"Ours: {tokenizer.decode(seq.output_token_ids)!r}\n"
            f"HF:   {tokenizer.decode(expected[i])!r}"
        )
    assert kv_cache.num_free_blocks == 128
