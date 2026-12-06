"""Real Qwen3 architecture (HF state_dict compatible) + PagedKVCache + step dataclasses.

Design goals:
- 100% faithful to HuggingFace `transformers.Qwen3ForCausalLM` (RMSNorm, RoPE, GQA, QK-Norm, SwiGLU).
- Flat, readable single-file model (~280 lines) with zero framework boilerplate.
- Exposes `forward_packed(batch, kv_cache, attn_fn)` so the user's `chunked_prefill_attention`
  plugs directly into real Qwen3 Decoder Layers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Config


# ---------------------------------------------------------------------------
# Explicit State & Batch Contracts (No untyped dicts / **kwargs)
# ---------------------------------------------------------------------------


@dataclass
class SeqState:
    """Per-request state tracked across unified chunked-prefill & decode steps.

    Core Invariant (vLLM V1 style unified representation):
      - `num_computed_tokens` is the count of tokens whose K/V are ALREADY in `PagedKVCache`.
      - During prefill:
            0 <= num_computed_tokens < len(prompt_token_ids)
            output_token_ids == []
      - During decode (after the final prefill chunk emits the 1st generated token):
            num_computed_tokens == len(prompt_token_ids) + len(output_token_ids) - 1
            (i.e. the newest generated token has not been fed through the model yet,
             so `num_uncomputed_tokens == 1`).
    """

    seq_id: int
    prompt_token_ids: list[int]
    output_token_ids: list[int] = field(default_factory=list)
    max_new_tokens: int = 16
    num_computed_tokens: int = 0
    block_table: list[int] = field(default_factory=list)
    finished: bool = False
    eos_token_id: int | None = None

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_total_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def is_prefilling(self) -> bool:
        return self.num_computed_tokens < self.num_prompt_tokens

    @property
    def num_uncomputed_tokens(self) -> int:
        return self.num_total_tokens - self.num_computed_tokens


@dataclass
class ScheduledChunk:
    """One sequence's scheduled token slice in a single engine step."""

    seq: SeqState
    # Number of tokens of `seq` to run through the model in this step.
    # - For decode: always 1.
    # - For prefill: 1 <= num_tokens <= seq.num_uncomputed_tokens.
    num_tokens: int
    # True iff we should extract logits & sample a next token for `seq` after this step:
    # - False for intermediate prefill chunks (num_computed_tokens + num_tokens < num_prompt_tokens).
    # - True for the final prefill chunk AND for every decode step.
    needs_logits: bool


@dataclass
class StepBatch:
    """Packed (ragged) 1D inputs & attention metadata for one unified forward step.

    Notation:
      T        = sum(chunk.num_tokens for chunk in scheduled)
      B        = len(scheduled)
      num_emit = count(chunk.needs_logits for chunk in scheduled)
    """

    # Flattened token IDs of all scheduled chunks concatenated back-to-back.
    input_ids: torch.Tensor  # [T], int64
    # Exact RoPE position index of each token (starts at seq.num_computed_tokens, NOT 0).
    position_ids: torch.Tensor  # [T], int64
    # Physical flat KV slot index for each token:
    #   slot = block_id * block_size + block_offset
    slot_mapping: torch.Tensor  # [T], int64
    # Cumulative query lengths: [0, q_0, q_0 + q_1, ..., T].
    cu_seqlens_q: torch.Tensor  # [B + 1], int32
    # Total KV length per sequence AFTER writing this step's K/V:
    #   cache_seqlens[i] == seq_i.num_computed_tokens + q_len_i
    cache_seqlens: torch.Tensor  # [B], int32
    max_seqlen_q: int
    max_seqlen_k: int
    # Padded block table for all sequences in this step (unused columns padded with -1).
    #   block_tables[i, b] = physical block ID for logical block b of sequence i.
    block_tables: torch.Tensor  # [B, max_num_blocks_per_seq], int32
    # Indices into [0, T) of the LAST token of each sequence with `needs_logits == True`,
    # preserving their order in `scheduled`.
    logit_indices: torch.Tensor  # [num_emit], int64
    # Sequence IDs aligned 1-to-1 with `logit_indices`.
    emit_seq_ids: list[int]


# ---------------------------------------------------------------------------
# Paged KV Cache Pool (Real physical layout, ready-made block allocator)
# ---------------------------------------------------------------------------


class PagedKVCache:
    """Physical Paged KV Cache pool with a simple free-block allocator.

    Physical layout:
      pool: [num_layers, 2, num_blocks, block_size, num_kv_heads, head_dim]
      where dim 1 index 0 is Key cache and index 1 is Value cache.

    Flat-slot view per layer:
      k_cache(layer_idx).view(-1, num_kv_heads, head_dim)  # [num_blocks * block_size, H_kv, D]
      slot = block_id * block_size + offset_in_block
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        self.pool = torch.zeros(
            (num_layers, 2, num_blocks, block_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=self.device,
        )
        # Stack of free physical block IDs (pop from right -> allocates 0, 1, 2, ... first).
        self._free_blocks: list[int] = list(reversed(range(num_blocks)))

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    def k_cache(self, layer_idx: int) -> torch.Tensor:
        """Return Key cache for `layer_idx`: [num_blocks, block_size, num_kv_heads, head_dim]."""
        return self.pool[layer_idx, 0]

    def v_cache(self, layer_idx: int) -> torch.Tensor:
        """Return Value cache for `layer_idx`: [num_blocks, block_size, num_kv_heads, head_dim]."""
        return self.pool[layer_idx, 1]

    def blocks_needed(self, num_tokens: int) -> int:
        if num_tokens <= 0:
            return 0
        return (num_tokens + self.block_size - 1) // self.block_size

    def ensure_blocks(self, seq: SeqState, target_num_tokens: int) -> None:
        """Allocate additional physical blocks into `seq.block_table` so it holds `target_num_tokens`."""
        needed = self.blocks_needed(target_num_tokens)
        additional = needed - len(seq.block_table)
        if additional <= 0:
            return
        if additional > len(self._free_blocks):
            raise RuntimeError(
                f"KV cache OOM: seq {seq.seq_id} needs {additional} more blocks, "
                f"but only {len(self._free_blocks)} free."
            )
        for _ in range(additional):
            seq.block_table.append(self._free_blocks.pop())

    def free_seq(self, seq: SeqState) -> None:
        """Release all physical blocks owned by `seq` back to the free pool."""
        while seq.block_table:
            self._free_blocks.append(seq.block_table.pop())


# Type signature of the user-implemented attention hook called inside Qwen3Attention.
AttnFn = Callable[
    [
        int,            # layer_idx
        torch.Tensor,   # q: [T, num_heads, head_dim]
        torch.Tensor,   # k: [T, num_kv_heads, head_dim]
        torch.Tensor,   # v: [T, num_kv_heads, head_dim]
        PagedKVCache,   # kv_cache
        StepBatch,      # batch
        float,          # scaling (head_dim ** -0.5)
    ],
    torch.Tensor,       # attn_out: [T, num_heads, head_dim]
]


# ---------------------------------------------------------------------------
# Real Qwen3 Model Layers (1:1 HF state_dict compatible)
# ---------------------------------------------------------------------------


def _get_rope_theta(config: Qwen3Config) -> float:
    rope_params = getattr(config, "rope_parameters", None)
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        return float(rope_params["rope_theta"])
    return float(getattr(config, "rope_theta", 1000000.0))


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class Qwen3RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        base = _get_rope_theta(config)
        dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (cos, sin) matching HF Qwen3RotaryEmbedding exactly.

        Args:
            x: reference tensor for dtype & device.
            position_ids: [T] or [B, S], int64.
        Returns:
            cos, sin: [*position_ids.shape, head_dim], x.dtype.
        """
        freqs = position_ids.to(device=x.device, dtype=torch.float32).unsqueeze(-1) * self.inv_freq.to(
            device=x.device, dtype=torch.float32
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_packed(
    q: torch.Tensor,    # [T, num_heads, head_dim]
    k: torch.Tensor,    # [T, num_kv_heads, head_dim]
    cos: torch.Tensor,  # [T, head_dim]
    sin: torch.Tensor,  # [T, head_dim]
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)  # [T, 1, head_dim]
    sin = sin.unsqueeze(1)  # [T, 1, head_dim]
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen3MLP(nn.Module):
    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Attention(nn.Module):
    def __init__(self, config: Qwen3Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
        self.scaling = self.head_dim**-0.5

        bias = bool(getattr(config, "attention_bias", False))
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=bias)

        # Qwen3-specific per-head QK-Norm (applied BEFORE RoPE)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward_packed(
        self,
        hidden_states: torch.Tensor,  # [T, hidden_size]
        cos: torch.Tensor,            # [T, head_dim]
        sin: torch.Tensor,            # [T, head_dim]
        kv_cache: PagedKVCache,
        batch: StepBatch,
        attn_fn: AttnFn,
    ) -> torch.Tensor:
        T = hidden_states.shape[0]
        q = self.q_norm(self.q_proj(hidden_states).view(T, self.num_heads, self.head_dim))
        k = self.k_norm(self.k_proj(hidden_states).view(T, self.num_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(T, self.num_kv_heads, self.head_dim)

        q, k = apply_rotary_pos_emb_packed(q, k, cos, sin)

        attn_out = attn_fn(self.layer_idx, q, k, v, kv_cache, batch, self.scaling)
        return self.o_proj(attn_out.reshape(T, self.num_heads * self.head_dim))

    def forward_full_nocache(
        self,
        hidden_states: torch.Tensor,  # [B, S, hidden_size]
        cos: torch.Tensor,            # [B, S, head_dim]
        sin: torch.Tensor,            # [B, S, head_dim]
    ) -> torch.Tensor:
        """Simple full-sequence causal attention without KV cache (for HF parity self-check only)."""
        B, S, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(B, S, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos_b = cos.unsqueeze(1)
        sin_b = sin.unsqueeze(1)
        q = (q * cos_b) + (_rotate_half(q) * sin_b)
        k = (k * cos_b) + (_rotate_half(k) * sin_b)

        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=self.scaling, enable_gqa=(self.num_heads != self.num_kv_heads)
        )
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config: Qwen3Config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward_packed(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: PagedKVCache,
        batch: StepBatch,
        attn_fn: AttnFn,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn.forward_packed(
            self.input_layernorm(hidden_states), cos, sin, kv_cache, batch, attn_fn
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + hidden_states

    def forward_full_nocache(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn.forward_full_nocache(self.input_layernorm(hidden_states), cos, sin)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + hidden_states


class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)

    def forward_packed(
        self,
        batch: StepBatch,
        kv_cache: PagedKVCache,
        attn_fn: AttnFn,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(batch.input_ids)  # [T, hidden_size]
        cos, sin = self.rotary_emb(hidden_states, batch.position_ids)  # [T, head_dim]
        for layer in self.layers:
            hidden_states = layer.forward_packed(hidden_states, cos, sin, kv_cache, batch, attn_fn)
        return self.norm(hidden_states)

    def forward_full_nocache(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)
        position_ids = torch.arange(S, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, S)
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer.forward_full_nocache(hidden_states, cos, sin)
        return self.norm(hidden_states)


class Qwen3ForCausalLM(nn.Module):
    """Minimal, HF-compatible Qwen3ForCausalLM for chunked prefill serving."""

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    @torch.inference_mode()
    def forward_packed(
        self,
        batch: StepBatch,
        kv_cache: PagedKVCache,
        attn_fn: AttnFn,
    ) -> torch.Tensor:
        """Run one unified chunked-prefill / decode step.

        Returns:
            logits: [num_emit, vocab_size] computed ONLY at `batch.logit_indices`
                    (returns shape [0, vocab_size] if no sequence needs logits this step).
        """
        hidden_states = self.model.forward_packed(batch, kv_cache, attn_fn)  # [T, hidden_size]
        if batch.logit_indices.numel() == 0:
            return hidden_states.new_empty((0, self.config.vocab_size))
        selected = hidden_states.index_select(0, batch.logit_indices)  # [num_emit, hidden_size]
        return self.lm_head(selected)  # [num_emit, vocab_size]

    @torch.inference_mode()
    def forward_full_nocache(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Standard [B, S] forward without KV cache, used to verify 1:1 parity with HF."""
        return self.lm_head(self.model.forward_full_nocache(input_ids))

    @classmethod
    def from_hf_model(cls, hf_model: nn.Module) -> "Qwen3ForCausalLM":
        """Create a `Qwen3ForCausalLM` by directly loading weights from a HF `Qwen3ForCausalLM`."""
        model = cls(hf_model.config)
        model.load_state_dict(hf_model.state_dict(), strict=True)
        model.eval()
        return model
