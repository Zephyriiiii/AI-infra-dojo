请严格遵守仓库根目录的 `AGENTS.md` 规范，为我新建一个高保真、低工程负担的练习 kata。

先执行 **阶段 1（设计对齐）**，不要直接创建文件，等我确认方案后再搭脚手架。

---
### 【任务输入】（每次开新题只需修改这里）
- **目标路径**：`<domain>/<nn>_<topic>`（例如：`inference/03_dflash_speculative`）
- **练习主题**：<例如：在真实 Qwen3 推理栈上实现 DFlash Block Diffusion Draft + Parallel Verify>
- **我想亲手实现的核心模块**：
  1. <模块 1>
  2. <模块 2>
  3. <模块 3>
- **模型与真实度要求**：
  - 基础架构：<例如：真实 Qwen3（RMSNorm / RoPE / GQA / QK-Norm / SwiGLU），兼容 HF `state_dict`>
  - 规模与权重：<例如：默认用缩减层数/宽度的真实 `Qwen3Config` 秒跑单测；预留 `QWEN3_MODEL_PATH` 跑真实小权重 `bf16` 对齐>
- **参考基准 / 论文（可选）**：<例如：对齐 `transformers` 前向输出 / 参考论文 arXiv:... 或本地参考路径 ...>
- **运行环境**：仓库专属 `uv` `.venv`（`uv run pytest`，NVIDIA H20 GPU，PyTorch CUDA / Transformers / Triton）
- **预计手写代码量**：150~300 行
---
