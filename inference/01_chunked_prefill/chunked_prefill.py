"""Chunked Prefill Kata — Implement the 4 core components below.

Read `guide.ipynb` for paper background, math derivations, and interactive diagnostics.
Run `pytest -m "not real_model" -v` (in this directory or from repo root) to verify progress.
"""

from __future__ import annotations

from collections import deque

import torch

from qwen3_model import PagedKVCache, Qwen3ForCausalLM, ScheduledChunk, SeqState, StepBatch


# ---------------------------------------------------------------------------
# 1. Unified Token-Budget Scheduler (Decode-first + Chunked Prefill)
# ---------------------------------------------------------------------------


class ChunkedPrefillScheduler:
    """Schedules decode tokens and chunked prefill slices under a single token budget.

    Policy & Invariants:
      1. `max_num_batched_tokens`: total scheduled tokens across all chunks in one step
         MUST satisfy `sum(c.num_tokens for c in scheduled) <= max_num_batched_tokens`.
      2. `max_num_seqs`: `len(self.running) <= max_num_seqs` at all times.
      3. Priority order within each step:
         a) Running DECODE sequences (`not seq.is_prefilling`): 1 token each (protects ITL/TPOT).
         b) Running PREFILL sequences (`seq.is_prefilling`, already admitted):
            allocate `min(seq.num_uncomputed_tokens, remaining_budget)` tokens.
         c) Waiting sequences (FIFO from `self.waiting`): while `len(self.running) < max_num_seqs`
            and `remaining_budget > 0`, move the front sequence to `self.running` and allocate
            `min(seq.num_uncomputed_tokens, remaining_budget)` tokens.
      4. `needs_logits`:
         - For decode: ALWAYS `True`.
         - For prefill: `True` IFF `seq.num_computed_tokens + num_tokens == seq.num_prompt_tokens`
           (i.e. this chunk finishes the prompt). Intermediate prefill chunks MUST set `needs_logits=False`.
      5. Finished sequences must NOT be scheduled (removed via `remove_finished()`).
    """

    def __init__(self, max_num_batched_tokens: int, max_num_seqs: int) -> None:
        if max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
        if max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.waiting: deque[SeqState] = deque()
        self.running: list[SeqState] = []

    def add_request(self, seq: SeqState) -> None:
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def remove_finished(self) -> list[SeqState]:
        """Remove finished sequences from `self.running` and return them."""
        finished = [s for s in self.running if s.finished]
        self.running = [s for s in self.running if not s.finished]
        return finished

    def schedule(self) -> list[ScheduledChunk]:
        """Build the list of `ScheduledChunk`s for the current engine step.

        Note:
          - Do NOT mutate `seq.num_computed_tokens` here; state advances after the model
            forward completes in `ChunkedPrefillEngine.step()`.
          - If `self.waiting` and `self.running` are both empty, return `[]`.
        """
        raise NotImplementedError("TODO(1): Implement ChunkedPrefillScheduler.schedule()")


# ---------------------------------------------------------------------------
# 2. Packed Batch & Metadata Construction
# ---------------------------------------------------------------------------


def prepare_step_batch(
    scheduled: list[ScheduledChunk],
    kv_cache: PagedKVCache,
    device: torch.device | str,
) -> StepBatch:
    """Pack scheduled chunks into a 1D ragged `StepBatch` and allocate needed KV blocks.

    Args:
        scheduled: Non-empty list of `ScheduledChunk`s from `scheduler.schedule()`.
        kv_cache:  Physical `PagedKVCache` pool. You MUST call `kv_cache.ensure_blocks(...)`
                   for each scheduled sequence so enough physical blocks exist for
                   `seq.num_computed_tokens + chunk.num_tokens` tokens.
        device:    Target device for all tensors in the returned `StepBatch`.

    Required Tensor Shapes, Dtypes & Invariants:
        Let T = sum(c.num_tokens for c in scheduled), B = len(scheduled).
        - `input_ids`:      [T], int64 — slice `seq.all_token_ids[start : start + num_tokens]`
                            where `start = seq.num_computed_tokens`.
        - `position_ids`:   [T], int64 — exact sequence positions `[start, start + 1, ..., start + num_tokens - 1]`.
        - `slot_mapping`:   [T], int64 — physical KV slot for each position `pos`:
                            `block_id * block_size + (pos % block_size)` where
                            `block_id = seq.block_table[pos // block_size]`.
        - `cu_seqlens_q`:   [B + 1], int32 — cumulative query lengths starting at 0, ending at T.
        - `cache_seqlens`:  [B], int32 — total KV length of each sequence AFTER this step's write
                            (`start + num_tokens`).
        - `max_seqlen_q`:   int — max `chunk.num_tokens` across `scheduled`.
        - `max_seqlen_k`:   int — max `cache_seqlens`.
        - `block_tables`:   [B, max_num_blocks_per_seq], int32 — each row holds `seq.block_table`,
                            right-padded with `-1` to `max_num_blocks_per_seq`.
        - `logit_indices`:  [num_emit], int64 — 0-based index in `[0, T)` of the LAST token of every
                            chunk with `chunk.needs_logits == True` (in order). Empty tensor if none.
        - `emit_seq_ids`:   list[int] — `chunk.seq.seq_id` aligned 1-to-1 with `logit_indices`.
    """
    raise NotImplementedError("TODO(2): Implement prepare_step_batch()")


# ---------------------------------------------------------------------------
# 3. Unified Chunked-Prefill & Decode Attention (with Paged KV Cache + GQA)
# ---------------------------------------------------------------------------


def chunked_prefill_attention(
    layer_idx: int,
    q: torch.Tensor,          # [T, num_heads, head_dim]
    k: torch.Tensor,          # [T, num_kv_heads, head_dim]
    v: torch.Tensor,          # [T, num_kv_heads, head_dim]
    kv_cache: PagedKVCache,
    batch: StepBatch,
    scaling: float,
) -> torch.Tensor:
    """Write new K/V into PagedKVCache and compute exact causal attention for mixed batches.

    Invariants & Real-World Semantics:
      1. KV Cache Write:
         Write `k` and `v` for all `T` packed tokens into `kv_cache.k_cache(layer_idx)` and
         `kv_cache.v_cache(layer_idx)` at physical flat indices `batch.slot_mapping`.
         (Note: `k_cache(layer_idx)` has shape `[num_blocks, block_size, num_kv_heads, head_dim]`.)
      2. Per-Sequence Variable-Length Attention (GQA + Bottom-Right Causal Mask):
         For sequence `i` in `0 .. B-1`:
         - Queries are `q[q_start:q_end]` of length `q_len = q_end - q_start`, where
           `q_start = cu_seqlens_q[i]`, `q_end = cu_seqlens_q[i + 1]`.
         - Keys/Values are the FIRST `k_len = cache_seqlens[i]` tokens gathered from
           `kv_cache` using `batch.block_tables[i]`. Note `k_len == past_len + q_len >= q_len`.
         - **Bottom-Right Causal Constraint**:
           Query token at local index `t` (`0 <= t < q_len`) corresponds to absolute position
           `past_len + t`, so it MUST attend ONLY to key positions `0 <= j <= past_len + t`
           (masking out `j > past_len + t`).
           Watch out: PyTorch `F.scaled_dot_product_attention(..., is_causal=True)` uses
           TOP-LEFT alignment when `q_len < k_len`, which is WRONG for chunked prefill & decode!
         - **GQA**: `num_heads` may be an integer multiple of `num_kv_heads`
           (e.g. Qwen3 uses GQA). Each KV head group serves `num_heads // num_kv_heads` Q heads.
      3. Precision & Output:
         - Compute softmax in `float32` (or use `flash_attn` / SDPA) and return output with
           the exact shape `[T, num_heads, head_dim]` and same `dtype`/`device` as `q`.
    """
    raise NotImplementedError("TODO(3): Implement chunked_prefill_attention()")


# ---------------------------------------------------------------------------
# 4. Chunked Prefill Inference Engine Step Loop
# ---------------------------------------------------------------------------


class ChunkedPrefillEngine:
    """Minimal serving engine driving Qwen3ForCausalLM with Chunked Prefill."""

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        kv_cache: PagedKVCache,
        scheduler: ChunkedPrefillScheduler,
    ) -> None:
        self.model = model
        self.kv_cache = kv_cache
        self.scheduler = scheduler
        self.device = next(model.parameters()).device

    def add_request(
        self,
        seq_id: int,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> SeqState:
        if not prompt_token_ids:
            raise ValueError("prompt_token_ids must be non-empty")
        seq = SeqState(
            seq_id=seq_id,
            prompt_token_ids=list(prompt_token_ids),
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )
        self.scheduler.add_request(seq)
        return seq

    def step(self) -> dict[int, int]:
        """Execute ONE unified chunked-prefill / decode step (greedy decoding).

        Expected Flow & Invariants:
          1. Call `self.scheduler.schedule()`. If empty, return `{}`.
          2. Call `prepare_step_batch(scheduled, self.kv_cache, self.device)`.
          3. Run `logits = self.model.forward_packed(batch, self.kv_cache, chunked_prefill_attention)`.
             Note: `logits` has shape `[num_emit, vocab_size]` aligned with `batch.emit_seq_ids`.
          4. Advance EVERY scheduled sequence's `num_computed_tokens += chunk.num_tokens`.
          5. For each sequence that emitted logits (`chunk.needs_logits == True`):
             - Pick `next_token = int(torch.argmax(logits[emit_idx]).item())`.
             - Append `next_token` to `seq.output_token_ids`.
             - Record `emitted[seq.seq_id] = next_token`.
             - Mark `seq.finished = True` if `len(seq.output_token_ids) >= seq.max_new_tokens`
               OR (`seq.eos_token_id is not None and next_token == seq.eos_token_id`).
          6. Remove finished sequences via `self.scheduler.remove_finished()` and release their
             physical blocks via `self.kv_cache.free_seq(seq)`.
          7. Return `emitted` (`dict[seq_id, sampled_token_id]` for sequences that emitted this step;
             may be empty `{}` if this step only processed intermediate prefill chunks).
        """
        raise NotImplementedError("TODO(4): Implement ChunkedPrefillEngine.step()")

    def run_to_completion(self, max_steps: int = 10_000) -> int:
        """Run steps until all queued & running requests finish. Returns total steps executed."""
        steps = 0
        while self.scheduler.has_unfinished():
            if steps >= max_steps:
                raise RuntimeError(f"Engine did not finish within {max_steps} steps (possible infinite loop).")
            self.step()
            steps += 1
        return steps
