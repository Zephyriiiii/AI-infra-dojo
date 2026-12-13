"""Reference YOCO (You Only Cache Once: Decoder-Decoder) architecture & Full-Forward Oracle.

Architecture (Sun et al., Microsoft 2024, arXiv:2405.05254):
  1. Self-Decoder (`num_self_layers` layers): uses Sliding Window Self-Attention (constant O(W) cache per layer).
  2. Single Global KV Projection at the midpoint: produces ONE shared (K_global, V_global) pair for the entire model!
  3. Cross-Decoder (`num_cross_layers` layers): every layer ONLY cross-attends to (K_global, V_global),
     storing ZERO per-layer KV caches and enabling lossless Prefill Early-Exit (only the final prompt token
     needs to pass through Cross-Decoder during prefill!).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class YOCOConfig:
    vocab_size: int = 256
    hidden_size: int = 128
    intermediate_size: int = 256
    num_self_layers: int = 2
    num_cross_layers: int = 3
    num_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 32
    window_size: int = 6
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        return self.weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(orig)


class RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.to(device=x.device, dtype=torch.float32).unsqueeze(-1) * self.inv_freq.to(
            device=x.device, dtype=torch.float32
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos.unsqueeze(1)) + (_rotate_half(x) * sin.unsqueeze(1))


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    B, H_kv, S, D = x.shape
    return x[:, :, None, :, :].expand(B, H_kv, n_rep, S, D).reshape(B, H_kv * n_rep, S, D)


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


@dataclass
class SelfLayerRollingCache:
    """Ready-made O(window_size) rolling cache for one Self-Decoder layer."""

    k_buf: torch.Tensor  # [B, H_kv, W, D]
    v_buf: torch.Tensor  # [B, H_kv, W, D]
    pos_buf: torch.Tensor  # [W], int64
    window_size: int

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        num_kv_heads: int,
        window_size: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> SelfLayerRollingCache:
        return cls(
            k_buf=torch.zeros((batch_size, num_kv_heads, window_size, head_dim), dtype=dtype, device=device),
            v_buf=torch.zeros((batch_size, num_kv_heads, window_size, head_dim), dtype=dtype, device=device),
            pos_buf=torch.full((window_size,), -1, dtype=torch.long, device=device),
            window_size=window_size,
        )

    def update(
        self, new_k: torch.Tensor, new_v: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update with arbitrary `q_len` (keeps latest `window_size` tokens when `q_len > window_size`)."""
        q_len = positions.shape[0]
        if q_len <= self.window_size:
            slots = positions % self.window_size
            self.k_buf[:, :, slots, :] = new_k
            self.v_buf[:, :, slots, :] = new_v
            self.pos_buf[slots] = positions
        else:
            # Keep only the final `window_size` entries for future decode steps
            tail_pos = positions[-self.window_size :]
            slots = tail_pos % self.window_size
            self.k_buf[:, :, slots, :] = new_k[:, :, -self.window_size :, :]
            self.v_buf[:, :, slots, :] = new_v[:, :, -self.window_size :, :]
            self.pos_buf[slots] = tail_pos
        valid = self.pos_buf >= 0
        return self.k_buf[:, :, valid, :], self.v_buf[:, :, valid, :], self.pos_buf[valid]


@dataclass
class YOCOCache:
    """Complete YOCO inference cache: O(W) per self-layer + ONE global (K, V) shared across ALL cross-layers."""

    self_caches: list[SelfLayerRollingCache]
    global_k: torch.Tensor  # [B, H_kv, max_seq_len, D]
    global_v: torch.Tensor  # [B, H_kv, max_seq_len, D]
    seq_len: int = 0

    @classmethod
    def allocate(
        cls,
        config: YOCOConfig,
        batch_size: int,
        max_seq_len: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> YOCOCache:
        self_caches = [
            SelfLayerRollingCache.allocate(
                batch_size, config.num_kv_heads, config.window_size, config.head_dim, dtype, device
            )
            for _ in range(config.num_self_layers)
        ]
        g_shape = (batch_size, config.num_kv_heads, max_seq_len, config.head_dim)
        return cls(
            self_caches=self_caches,
            global_k=torch.zeros(g_shape, dtype=dtype, device=device),
            global_v=torch.zeros(g_shape, dtype=dtype, device=device),
            seq_len=0,
        )

    def append_global_kv(self, new_k: torch.Tensor, new_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_len = new_k.shape[2]
        end = self.seq_len + q_len
        if end > self.global_k.shape[2]:
            raise RuntimeError(f"YOCOCache global KV overflow: {end} > {self.global_k.shape[2]}")
        self.global_k[:, :, self.seq_len : end, :] = new_k
        self.global_v[:, :, self.seq_len : end, :] = new_v
        self.seq_len = end
        return self.global_k[:, :, :end, :], self.global_v[:, :, :end, :]


class SelfDecoderLayer(nn.Module):
    """First-half layer: Sliding Window Self-Attention + SwiGLU."""

    def __init__(self, config: YOCOConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_heads // config.num_kv_heads
        self.head_dim = config.head_dim
        self.window_size = config.window_size
        self.scaling = config.head_dim**-0.5

        self.input_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.q_proj = nn.Linear(config.hidden_size, config.num_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_heads * config.head_dim, config.hidden_size, bias=False)
        self.post_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, q_len, hidden_size]
        position_ids: torch.Tensor,   # [B, q_len]
        cos: torch.Tensor,            # [B, q_len, D]
        sin: torch.Tensor,            # [B, q_len, D]
        layer_cache: SelfLayerRollingCache | None = None,
    ) -> torch.Tensor:
        B, q_len, _ = hidden_states.shape
        h = self.input_norm(hidden_states)
        q = apply_rope_single(self.q_proj(h).view(B, q_len, self.num_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope_single(self.k_proj(h).view(B, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(h).view(B, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q_pos = position_ids[0]
        if layer_cache is None:
            k_used, v_used, k_pos = k, v, q_pos
        elif q_len > self.window_size:
            # Full prefill prompt longer than window: compute over full prompt, then populate rolling tail cache!
            layer_cache.update(k, v, q_pos)
            k_used, v_used, k_pos = k, v, q_pos
        else:
            k_used, v_used, k_pos = layer_cache.update(k, v, q_pos)

        k_exp = repeat_kv(k_used, self.num_kv_groups)
        v_exp = repeat_kv(v_used, self.num_kv_groups)
        allowed = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)) & (
            (q_pos.unsqueeze(1) - k_pos.unsqueeze(0)) < self.window_size
        )
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scaling
        scores = scores.masked_fill(~allowed.view(1, 1, q_len, k_pos.shape[0]), float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        attn_out = (
            torch.matmul(probs, v_exp)
            .transpose(1, 2)
            .contiguous()
            .view(B, q_len, self.num_heads * self.head_dim)
        )

        x = hidden_states + self.o_proj(attn_out)
        return x + self.mlp(self.post_norm(x))


class CrossDecoderLayer(nn.Module):
    """Second-half layer: Cross-Attention over the SINGLE shared global KV + SwiGLU (ZERO per-layer KV cache!)."""

    def __init__(self, config: YOCOConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_heads // config.num_kv_heads
        self.head_dim = config.head_dim
        self.scaling = config.head_dim**-0.5

        self.input_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.q_proj = nn.Linear(config.hidden_size, config.num_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_heads * config.head_dim, config.hidden_size, bias=False)
        self.post_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, q_len, hidden_size]
        q_positions: torch.Tensor,    # [q_len], int64
        cos: torch.Tensor,            # [B, q_len, D]
        sin: torch.Tensor,            # [B, q_len, D]
        global_k: torch.Tensor,       # [B, H_kv, k_len, D] (already RoPE-rotated)
        global_v: torch.Tensor,       # [B, H_kv, k_len, D]
    ) -> torch.Tensor:
        B, q_len, _ = hidden_states.shape
        k_len = global_k.shape[2]
        h = self.input_norm(hidden_states)
        q = apply_rope_single(self.q_proj(h).view(B, q_len, self.num_heads, self.head_dim).transpose(1, 2), cos, sin)

        k_exp = repeat_kv(global_k, self.num_kv_groups)
        v_exp = repeat_kv(global_v, self.num_kv_groups)

        k_pos = torch.arange(k_len, device=hidden_states.device, dtype=torch.long)
        allowed = k_pos.unsqueeze(0) <= q_positions.unsqueeze(1)  # Causal cross-attention!
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scaling
        scores = scores.masked_fill(~allowed.view(1, 1, q_len, k_len), float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        attn_out = (
            torch.matmul(probs, v_exp)
            .transpose(1, 2)
            .contiguous()
            .view(B, q_len, self.num_heads * self.head_dim)
        )

        x = hidden_states + self.o_proj(attn_out)
        return x + self.mlp(self.post_norm(x))


class YOCOModel(nn.Module):
    """Complete YOCO Decoder-Decoder causal LM with reference full forward Oracle."""

    def __init__(self, config: YOCOConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary_emb = RotaryEmbedding(config.head_dim, base=config.rope_theta)

        self.self_layers = nn.ModuleList([SelfDecoderLayer(config) for _ in range(config.num_self_layers)])
        # Single midpoint projection producing the ONLY global KV cache in the whole model!
        self.kv_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.global_k_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False)
        self.global_v_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False)

        self.cross_layers = nn.ModuleList([CrossDecoderLayer(config) for _ in range(config.num_cross_layers)])
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @torch.inference_mode()
    def reference_full_forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Golden Oracle: naive full-sequence forward through Self-Decoder -> Global KV -> ALL Cross-Decoder tokens."""
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, S)
        h = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(h, pos)

        for layer in self.self_layers:
            h = layer(h, pos, cos, sin, layer_cache=None)

        h_kv = self.kv_norm(h)
        g_k = apply_rope_single(
            self.global_k_proj(h_kv).view(B, S, self.config.num_kv_heads, self.config.head_dim).transpose(1, 2),
            cos,
            sin,
        )
        g_v = self.global_v_proj(h_kv).view(B, S, self.config.num_kv_heads, self.config.head_dim).transpose(1, 2)

        for layer in self.cross_layers:
            h = layer(h, pos[0], cos, sin, g_k, g_v)

        return self.lm_head(self.final_norm(h))
