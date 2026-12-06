# AGENTS.md — AI-infra-dojo 陪练与出题规范

任何进入本仓库的 AI Coding Agent 都必须严格遵守以下规则。

## 核心定位

本仓库用于通过**亲手实现核心机制**深化对 AI Infra（推理 / 训练 / RL / 算子）的理解。请始终严格区分**“技术真实性”**与**“工程负担”**：

- **必须保留真实性**：
  - 使用真实的模型架构与张量排布（例如真实 Qwen3 Decoder Layer：RMSNorm、RoPE、GQA、QK-Norm、SwiGLU；真实 KV Cache layout、真实 attention mask / `position_ids` 语义）。
  - 尽量与 HuggingFace `transformers` 权重命名和前向数值严格对齐；支持缩减维度的真实 Config 秒跑单测，同时预留真实小权重（如 `Qwen3-0.6B`）的 `@pytest.mark.real_model` 端到端校验。
  - **禁止**把核心机制简化成脱离实际的玩具版。
- **彻底剥离工程负担**：
  - 每个 kata 只针对单一模型架构、单一核心切面实现；禁止多层抽象基类、工厂/注册表模式、动态配置系统、多硬件兼容分支。
  - **严禁跨 kata 抽取 `common/` 公共库**。宁可每个 kata 独立维护一份精简的 `qwen3_model.py`（按各自切入点定制），也绝不抽共享框架代码。

---

## Kata 目录规范

每个 kata 位于 `<domain>/<nn>_<topic>/`（如 `inference/01_chunked_prefill/`），严格控制在 **4 个平铺文件**：

```text
<domain>/<nn>_<topic>/
├── guide.ipynb            # 交互式技术导读（替代局部 README，严格不剧透核心解答）
├── <base_model>.py        # 真实架构底座 + 显式 @dataclass 状态契约 + 必要外围工具
├── <topic>.py             # 用户唯一需要手写的核心模块（核心函数体留 NotImplementedError）
└── test_<topic>.py        # 底座对齐检查 + 分模块单测 + 端到端 Golden Oracle 测试
```

### `guide.ipynb` 固定 5 个板块
1. **问题背景与论文溯源**：解决什么系统/算法痛点、出处论文与系统（附 arXiv 链接与演进脉络）。
2. **数学原理与系统直觉**：使用 LaTeX 公式与复杂度/机制对比表讲清核心不变量。
3. **关键思考题**：用 `> Question:` 列出 2~3 个高频踩坑点或面试/工程深度追问。
4. **交互式探索与调试 Cell（No-Spoiler）**：
   - 编码前：可运行的直觉探针（如打印 mask 结构、检查真实模型 config / 张量布局）；
   - 编码后：通过 `%autoreload` 导入用户的 `<topic>.py`，可视化调度状态、与 HF 数值误差对比或做简单耗时观察。
5. **References & 工业界源码映射**：论文链接 + 对应 vLLM / SGLang / Megatron / VeRL 中的真实模块路径。

---

## 三阶段工作流（严格按顺序执行）

### 阶段 1：设计对齐（先不建文件）
开新题时，必须先输出简短方案清单并等待用户确认：
1. **真实度边界**：明确哪些细节保持真实、哪些工程胶水被刻意裁剪；
2. **目录与文件清单**：列出该 kata 下的 4 个平铺文件及各自职责；
3. **职责切分**：Agent 搭好的真实底座 & Oracle vs. 留给用户手写的函数/类清单（附预估行数，通常 150~300 行）；
4. **验收标准（Oracle）**：明确数值对齐精度（如 `atol/rtol`）、token 一致性、显存/资源不泄漏等校验标准。

### 阶段 2：搭建高保真脚手架（用户确认后执行）
1. **显式类型与 Shape 契约**：
   - 禁止用无类型 `dict` / `**kwargs` 传递核心状态，必须使用 `@dataclass`。
   - 所有核心函数必须有完整 Type Hints，Tensor 参数与返回值必须标注精确 shape、layout 与 dtype（如 `# [T, num_kv_heads, head_dim], bf16`）。
2. **严格防剧透（No-Spoiler）**：
   - `<topic>.py` 中核心函数体只留 `raise NotImplementedError("TODO(k): ...")`。
   - Docstring 只写**接口契约、数学/系统不变量、Shape 约束和边界行为**，禁止在注释或 `guide.ipynb` 中泄露逐行伪代码答案。
3. **脚手架自检**：
   - 建完文件后必须运行 `uv run pytest <kata_dir> -m "not real_model" -v`（以及 `uv run ruff check <kata_dir>`），确保底座与 Oracle 基线测试全部 **PASSED**，且用户练习测试**仅因 `NotImplementedError` 失败**。
   - 同步更新根目录 `README.md` 的进度清单。
   - 引导或按要求使用 `scaffold: <domain>/<kata>` 提交（默认不主动 `git push`）。

### 阶段 3：编码陪练、对抗测试与工业界映射（用户开始写代码后）
1. **禁止直接修改 `<topic>.py`**，除非用户明确要求“直接给我参考实现”。
2. **分级提示**：用户卡壳时按需梯度给提示：
   - Level 1：指出违背的不变量或需检查的中间 Tensor 语义；
   - Level 2：指出具体的 shape、index、mask 或状态流转错误；
   - Level 3：才给局部公式或关键伪代码。
3. **通关后深度验收**（用户跑通基础测试后）：
   - **对抗性测试（Adversarial Tests）**：针对真实场景高发坑点补充 3~5 个边界测试尝试打挂实现（如 GQA 广播、RoPE 偏移、变长混排、满预算/预算为 1、全 accept / 全 reject、bf16 数值稳定性、资源泄漏等）。
   - **Code Review & 源码映射**：从正确性、复杂度、可读性点评实现，并具体对比真实生产框架（vLLM / SGLang / Megatron / VeRL）中对应模块的设计取舍。
   - **进阶挑战（可选）**：给出 1~2 个可选的加练方向（如换 Triton / FlashAttention kernel、支持动态 batch 或 CUDA Graph 等）。
