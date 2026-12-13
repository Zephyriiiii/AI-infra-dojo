# AI-infra-dojo

> 剥离生产框架的工程胶水，用**真实模型架构 + 极简自包含代码**亲手敲一遍 AI Infra 核心机制。

本仓库用于系统性锻炼大模型底层（推理 / 训练 / RL / 算子）的核心编码能力。每个练习（kata）严格遵守以下原则：
- **架构真实，负担极低**：使用与 HuggingFace 权重 1:1 兼容的真实架构（如 Qwen3 的 RMSNorm / RoPE / GQA / QK-Norm / SwiGLU）和真实系统张量排布，但剥离多层抽象、注册表、多后端兼容等工程胶水。
- **完全自包含，绝不抽 `common/`**：每个 kata 目录独立包含 4 个平铺文件（`guide.ipynb`、模型底座、练习 `.py`、验收 `test_*.py`），打开即见全貌。
- **导读与实战分离（No-Spoiler）**：`guide.ipynb` 提供论文溯源、数学原理、思考题与交互式探针；核心逻辑留空在 `.py` 文件中手写，通过对比 HuggingFace / 朴素参考实现的 `pytest` 验收。

---

## 目录结构

```text
AI-infra-dojo/
├── README.md                     # 本文件：总目录 + 进度清单 + 环境说明
├── AGENTS.md                     # 固化的 AI Coding Agent 陪练与出题规范
├── pyproject.toml                # 统一 pytest / ruff 配置
├── prompts/
│   └── new_kata.md               # 开新题模板（只需填顶部【任务输入】）
├── attention/                    # 注意力机制专题（KV 压缩 / 窗口跨层 / Linear-SSM / 稀疏 / 并行）
│   ├── 01_compact_kv_gqa/
│   ├── 02_mla_weight_absorption/
│   ├── 03_sliding_window_sink/
│   ├── 04_yoco_decoder_decoder/
│   ├── 05_mamba2_ssd/
│   ├── 06_gated_deltanet/
│   └── 07_kimi_delta_attention/
├── inference/                    # 推理侧（对标 vLLM / SGLang）
│   └── 01_chunked_prefill/
├── training/                     # 训练侧（对标 Megatron / FSDP）
├── rl/                           # RL / Post-Training 侧（对标 VeRL / Molt）
└── kernels/                      # 算子侧（Triton / FlashAttention / FP8）
```

---

## 练习进度清单（Roadmap）

### 0. Attention（注意力机制专题）
- **主线 A：单层 KV 压缩**
  - [x] `attention/01_compact_kv_gqa` — MHA / MQA / GQA 统一实现与 Decode KV Cache 对比（真实 Qwen3 QK-Norm + RoPE）
  - [ ] `attention/02_mla_weight_absorption` — DeepSeek MLA：低秩压缩 + Decoupled RoPE + 推理侧矩阵吸收
- **主线 B：窗口、Sink 与跨层 KV 共享**
  - [ ] `attention/03_sliding_window_sink` — Sliding Window + Circular $O(W)$ KV Cache + StreamingLLM Sink vs. Qwen Gated Attention
  - [ ] `attention/04_yoco_decoder_decoder` — YOCO：Self-Decoder + Cross-Decoder 全局单份 KV + Prefill Early-Exit
- **主线 C：线性注意力与 SSM（Recurrent ↔ Chunkwise 对偶）**
  - [ ] `attention/05_mamba2_ssd` — Mamba-2 SSD：状态空间递归 vs. Chunkwise 矩阵对偶
  - [ ] `attention/06_gated_deltanet` — GDN（Gated DeltaNet）：门控遗忘 + Delta Rule + Chunkwise WY 并行化
  - [ ] `attention/07_kimi_delta_attention` — KDA（Kimi Delta Attention）：Channel-wise 门控 + DPLR 转移 + Chunkwise WY 并行化
- **主线 D：前沿硬件友好稀疏注意力（待搭建）**
  - [ ] `attention/08_nsa_native_sparse` — DeepSeek NSA：压缩 + 精选 + 窗口三分支门控
  - [ ] `attention/09_dsa_lightning_indexer` — DeepSeek-V3.2 DSA (IndexAttn)：Lightning Indexer + Token-level Top-K
  - [ ] `attention/10_qsa_microblock_sparse` — QSA（Qwen Sparse Attention）：Micro-Block 聚合打分 + Block Top-K
  - [ ] `attention/11_msa2_lookahead_sparse` — MSA2（MiniMax Sparse Attention 2）：Softmax Pooling + 宽 MQA + 2-Layer Lookahead
- **主线 E：系统级并行与量化 Attention（待搭建）**
  - [ ] `attention/12_flash_decoding_splitkv` — FlashDecoding Split-KV 并行 Decode + LSE 归约
  - [ ] `attention/13_ring_attention_cp` — 多卡 Context Parallel Ring Attention + ZigZag 负载均衡
  - [ ] `attention/14_kv_quant_kivi` — 非对称 KV 量化（Key Per-Channel / Value Per-Token）

### 1. Inference（推理侧）
- [ ] `inference/01_chunked_prefill` — Unified Packed Batch + Paged KV Cache + Decode-First Chunked Prefill（真实 Qwen3）
- [ ] `inference/02_radix_prefix_cache` — RadixAttention 前缀树缓存与 LRU 淘汰
- [ ] `inference/03_dflash_speculative` — DFlash Block Diffusion Draft + Target Parallel Verify & KV Rollback
- [ ] `inference/04_cuda_graph_decode` — Static Buffer Capture & Replay for Decode

### 2. Training（训练侧）
- [ ] `training/01_tensor_parallel_qwen3` — Column/Row Parallel Linear + 真实 Qwen3 TP 前反向对齐
- [ ] `training/02_zero_sharded_optim` — ZeRO-1/2 梯度与优化器状态分片
- [ ] `training/03_1f1b_pipeline` — 1F1B Pipeline Parallel 调度与微批流水线

### 3. RL / Post-Training（强化学习侧）
- [ ] `rl/01_grpo_rollout_loss` — GRPO 组内优势估计 + Clipped Surrogate & KL Penalty
- [ ] `rl/02_dflash_rl_rollout` — RL Rollout 推理侧接入 DFlash 前向与 On-Policy Logprobs 对齐
- [ ] `rl/03_weight_sync_colocate` — 训练与推理引擎间权重同步

### 4. Kernels（算子侧）
- [ ] `kernels/01_flash_attention_triton` — Triton Online Softmax + Tiled FlashAttention-2

---

## 环境与运行（`uv` 管理）

本仓库使用 [`uv`](https://docs.astral.sh/uv/) 维护独立的 `.venv` 与 `uv.lock`（Python 3.12 + PyTorch CUDA + Transformers + Pytest + Ruff）：

```bash
cd ~/AI-infra-dojo

# 0. 初始化 / 同步依赖（首次会创建 .venv 并安装依赖）
uv sync

# （可选）注册 Jupyter Kernel，方便在 IDE / Jupyter 中直接运行 guide.ipynb
uv run python -m ipykernel install --user --name ai-infra-dojo --display-name "AI-infra-dojo (.venv)"

# 1. 运行单个 kata 的快速测试（推荐，几秒跑完）
uv run pytest inference/01_chunked_prefill -m "not real_model" -v

# 2. 按进度逐个模块跑测试
uv run pytest inference/01_chunked_prefill -k test_scheduler -v

# 3. （可选）使用本地真实 Qwen3 权重做 bf16 端到端对齐
QWEN3_MODEL_PATH=/path/to/Qwen3-0.6B uv run pytest inference/01_chunked_prefill -m real_model -v

# 4. 代码检查
uv run ruff check .
```

---

## Git 提交规范（保留题面 vs. 解答）

- 开新题脚手架：`scaffold: <domain>/<kata>`（例如 `scaffold: inference/01_chunked_prefill`）
- 自己写完并通过验收：`solve: <domain>/<kata>`（例如 `solve: inference/01_chunked_prefill`）
- 补充对抗测试或复盘笔记：`review: <domain>/<kata>`

这样任何时候都能通过 `git show` 清晰对比“原题面”与“自己的实现”。
