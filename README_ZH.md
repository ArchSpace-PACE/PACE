<h1 align="center">PACE：脑启发模块化基础模型架构与软硬协同加速框架</h1>

<p align="center">
  <a href="README.md">English</a> |
  <a href="README_ZH.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-1D56B5">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-0B7A6E">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.5%2B-C86D10">
  <img alt="Backbones" src="https://img.shields.io/badge/支持架构-5%20大开源%20Dense%20%26%20MoE-1D56B5">
  <img alt="H800 Speedup" src="https://img.shields.io/badge/H800%20无损推理-8.8x--10.7x%20提速-0B7A6E">
</p>

<p align="center">
  <img src="assets/hero_teaser_zh.png" alt="PACE 架构与核心实测总览" width="100%">
</p>

**PACE** 是面向新一代基础大模型的脑启发模块化架构与软硬协同加速开源框架。项目将**可寻址持续记忆与快权重轨迹记忆**、**皮层专家分区与局部树突门控**、**跨层切片残差聚合与共享词元表示**以及**面向现代 GPU 的无损图优化与算子融合**贯通为统一底座，在 **全尺度 MoE 缩放律（`3e17`–`1e19` FLOPs）** 与 **5 大主流开源 Dense / MoE 架构** 上均取得显著且稳定的精度与效率双重提升。

---

## 核心亮点

- **全尺度脑启发 MoE 架构占优（`3e17`–`1e19` FLOPs）**：在四档预训练计算预算上全面领先标准 MoE 基线（评测集 BPB 降低 **9.6%–4.9%**，由 `1.104 -> 0.998` 延伸至 `0.900 -> 0.856`，四档综合 BPB 达 **0.9222**）；配合 **H200 INT8 融合专家算子（提速 7.65×**，BPB 漂移 `< 1.6e-5`）与 **H800 矩匹配免重训稠密化（参数归一化效率提升 4.60×**，BPB 偏差 `< 0.0034`），形成架构与硬件协同闭环。
- **跨 5 大主流开源 Dense / MoE 架构即插即用降损**：在统一预训练配置下（`Dolma3` 语料、`64k` 词表、峰值学习率 `4.5e-4`、严格等训练 FLOPs），PACE 核心模块在 **5/5** 主流开源架构上实现验证集 BPB 下降 **5.5%–12.8%**，覆盖稠密 GQA（**InternLM3**）、稠密线性混合（**Qwen3.5-0.8B**）、稀疏 MoE（**Intern-S1-Pro**）、KDA+MLA+mHC 稀疏混合（**GLM-5.3-Flash**）与 128 极细粒度专家混合（**Qwen3.8-Flash-Next**）。
- **跨数学、代码、科研文献与常识推理全面提效**：`GSM8K` 数学解题 BPB 降低 **14.2%–24.4%**，`HumanEval` 代码 BPB 降低 **11.1%–20.6%**，`MBPP` 降低 **5.1%–14.6%**，`arXiv` 科研文献降低 **8.3%–44.6%**，零样本 `HellaSwag` 常识准确率全线提升 **+1.73 至 +2.69 pp**（三项常识均值全线提升 **+0.54 至 +1.82 pp**）。
- **4 倍上下文长度外推鲁棒性**：在 `2k` 窗口预训练、`8k` 长度离线评测下，PACE 彻底消除 `InternLM3` 纯 GQA 基线的长上下文退化，将 `Dolma3 Holdout` 8k BPB 从 `1.5413` 降至 `1.0304`（**-33.2%**），`arXiv` BPB 从 `1.6548` 降至 `0.9172`（**-44.6%**）。
- **无损 Hopper 推理加速引擎（单卡 H800 提速 `8.83×–10.66×`）**：结合静态缓存 + 全模型 CUDA Graph（`graph` 模式）与 SM90 BF16 FlashAttention-3（`head_dim=64/128/256`）+ L2 常驻轨迹记忆图 + MoE/残差融合（`optimized` 模式），将完整版 PACE 单步解码延迟压至 **3.01–4.71 ms/tok**（反超原生 PyTorch 基线 **3.40×–7.42×**），`b=64` 并发吞吐达 **7,110–11,341 tok/s**；语料级优化前后 BPB 最大漂移仅 **`1.92e-5`**，全 24 组模型零回退通过，`32k` 上下文峰值显存仅 `4.68–8.23 GiB`。

---

## 脑启发机制与代码模块映射

| 脑启发架构理念 | 核心计算机制 | 对应可运行代码模块 |
|---|---|---|
| **可寻址持续记忆与多时间尺度记忆** | 块长 16 快权重轨迹记忆（$\Delta W_1, \Delta W_2$）、四态动态激活记忆库（`AMB`：复用/融合/写入/替换）、2/3-gram 哈希词表记忆与因果前缀复制头 | [`pace/core/modules.py`](pace/core/modules.py)、[`pace/scaling/modeling_pace_moe.py`](pace/scaling/modeling_pace_moe.py)、[`pace/scaling/cortical_memory.py`](pace/scaling/cortical_memory.py) |
| **皮层专家分区与局部树突门控** | 平衡皮层专家聚类（`CEC`）、`SquaredReLU` 无丢弃稀疏 MoE 与计算量课程路由、逐头注意力门控与三抽头因果深度卷积 | [`pace/core/modules.py`](pace/core/modules.py)、[`pace/scaling/cortical_memory.py`](pace/scaling/cortical_memory.py)、[`pace/scaling/muon.py`](pace/scaling/muon.py) |
| **跨层共享表示与模块化插件配置** | 跨层共享词元 Value 矩阵、64 维切片键 `DepthAttention` 跨层残差聚合（$\sum_i \alpha_i \mathcal{F}_i$）及模块化组合配置（`baseline` / `lite` / `core` / `core_moe` / `full`） | [`pace/backbones/registry.py`](pace/backbones/registry.py)、[`pace/core/accounting.py`](pace/core/accounting.py)、[`configs/backbones.json`](configs/backbones.json) |
| **物理承载协同推理与无损校验闭环** | 静态 GPU 游标 CUDA Graph + SM90 FA3（`graph` / `optimized`）、H200 无符号偏移 SquaredReLU INT8 融合专家（`7.65×`）、H800 零阶/二阶矩匹配免重训稠密化（`4.60×`）与词簇连续词表头 | [`pace/infer/engine.py`](pace/infer/engine.py)、[`pace/kernels/int8_experts.py`](pace/kernels/int8_experts.py)、[`pace/kernels/moment_densify.py`](pace/kernels/moment_densify.py)、[`pace/kernels/segmented_vocab.py`](pace/kernels/segmented_vocab.py) |

详细公式推导与模块接口见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 核心实测结果

### 1. 五大主流开源 Dense / MoE 架构跨架构泛化验证

<p align="center">
  <img src="assets/fig_cross_arch_domains.png" alt="五大主流开源架构多领域 BPB 降幅与零样本常识提升" width="100%">
</p>

| 主流开源架构 | 架构类型 | 训练预算 | 验证集 `Val BPB`（基线 → 本项目） | `GSM8K` 数学 BPB | `HumanEval` 代码 BPB | `MBPP` 代码 BPB | `arXiv` 科研 BPB | `HellaSwag` 准确率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **InternLM3** | Dense GQA | `1e19` | `1.0763 -> 1.0036`（**-6.8%**） | **-16.0%** | **-13.4%** | **-7.4%** | **-44.6%**† | **+2.06 pp** |
| **Qwen3.5-0.8B** | Dense 3:1 GDN | `1e19` | `1.0349 -> 0.9779`（**-5.5%**） | **-14.2%** | **-11.1%** | **-5.1%** | **-8.3%** | **+2.27 pp** |
| **Intern-S1-Pro** | MoE 64E top-4 | `3e18` | `1.1444 -> 1.0424`（**-8.9%**） | **-19.4%** | **-15.1%** | **-12.1%** | **-13.6%** | **+2.18 pp** |
| **GLM-5.3-Flash** | MoE KDA+MLA+mHC | `3e18` | `1.1978 -> 1.0448`（**-12.8%**） | **-24.4%** | **-20.6%** | **-14.6%** | **-25.9%** | **+2.69 pp** |
| **Qwen3.8-Flash-Next**‡ | MoE 128E GDN+QSA | `3e18` | `1.1052 -> 1.0283`（**-7.0%**） | **-14.4%** | **-16.1%** | **-11.5%** | **-10.7%** | **+1.73 pp** |

- **模块化单调增益**：仅接入骨干核心模块（`lite` / `core` / `core_moe`，不含词表与复制头插件）已在全部 5 类架构上稳定降损，完整版 PACE（`full`）取得最优表现；在 `Qwen3.8-Flash-Next` 上，完整版 PACE（`1.0283`）显著优于其原生内置 `Engram` 查表基线（`1.1156`）。
- † `InternLM3` 在 `2k` 预训练、`8k` 长度评测（4 倍外推）下，PACE 彻底消除了纯 GQA 基线的外推退化（`Dolma3 Holdout: 1.5413 -> 1.0304`，降幅 `-33.2%`）。
- ‡ `Qwen3.8-Flash-Next` 在 4 流残差分支统一采用标准前置 `RMSNorm`，保证基线与 PACE 变体在统一峰值学习率 `4.5e-4` 下稳定收敛。

### 2. 单卡 H800 无损推理加速与帕累托配置

<p align="center">
  <img src="assets/fig_h800_decode_speedup.png" alt="单卡 H800 无损解码提速与吞吐实测" width="100%">
</p>

| 主流开源架构 | 原生基线 Eager (ms) | 本项目 Eager (ms) | 本项目 Static Graph (ms) | **本项目全优化 (ms)** | 提速比（相对 Eager / 反超基线） | `b=64` 吞吐 (tok/s) | `32k` 显存 (GiB) | 语料漂移 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **InternLM3** | 12.20 | 33.46 | 5.25 | **3.58** | **9.33×** / **3.40×** | **11,341**（`6.1×`） | 4.68 | `8.75e-6` |
| **Qwen3.5-0.8B** | 18.92 | 31.74 | 5.39 | **3.01** | **10.56×** / **6.30×** | **10,688**（`5.5×`） | 4.73 | `3.02e-6` |
| **Intern-S1-Pro** | 21.96 | 39.75 | 4.94 | **3.73** | **10.66×** / **5.89×** | **9,865**（`6.4×`） | 5.99 | `3.34e-6` |
| **GLM-5.3-Flash** | 34.28 | 44.11 | 8.13 | **4.62** | **9.54×** / **7.42×** | **7,505**（`5.3×`） | 8.23 | `1.41e-5` |
| **Qwen3.8-Flash-Next** | 31.93 | 41.59 | 7.65 | **4.71** | **8.83×** / **6.78×** | **7,110**（`4.9×`） | 7.71 | `4.48e-6` |

- **极致延迟选型**：对时延极度敏感的场景可直接选用轻量帕累托配置——`Qwen3.5-0.8B (PACE-Lite)` 单步解码仅 **2.28 ms/tok**（`b=64` 达 `12,109 tok/s`），`GLM-5.3-Flash (Core + DepthAttn 替换)` 仅 **3.60 ms/tok**（`b=64` 达 `8,911 tok/s`）。

### 3. 全尺度 PACE-MoE 缩放律与硬件协同实测

| 计算预算 | 总参数量 (`N`) | 激活参数量 (`N_a`) | 标准 MoE 基线 BPB ↓ | **本项目 (PACE) BPB ↓** | 相对降幅 |
|---|---:|---:|---:|---:|---:|
| `3e17` FLOPs | 3.20 亿 | 0.37 亿 | 1.104 | **0.998**（`0.9975`） | **-9.6%** |
| `1e18` FLOPs | 5.00 亿 | 0.57 亿 | 1.009 | **0.939**（`0.9392`） | **-6.9%** |
| `3e18` FLOPs | 9.78 亿 | 1.11 亿 | 0.950 | **0.900**（`0.9004`） | **-5.2%** |
| `1e19` FLOPs | 17.06 亿 | 1.96 亿 | 0.900 | **0.856**（`0.8558`） | **-4.9%** |

- **四档综合指标**：445.9 MB 评测集（`66,042` 篇文档）综合 BPB 达 **0.9222**。
- **H200 INT8 算子核融合**：采用无符号偏移 SquaredReLU INT8/INT32 精确累加与词簇连续词表缓存，保持激活参数与路由不变，实测端到端提速 **7.65×**（归一化评测耗时 `63.93 -> 8.36`，BPB 漂移 `< 1.6e-5`）。
- **H800 矩匹配免重训稠密化**：通过严格保持零阶与二阶矩的仿射门控映射，将稀疏专家合并为无路由连续 BF16 GEMM，参数归一化效率提升 **4.60×**（归一化评测耗时 `32.89 -> 7.14`，四档 BPB 偏差 `< 0.0034`）。

完整 24 组架构配置明细与 11 项离线基准数据见 [results/SUMMARY.md](results/SUMMARY.md) 及 [`results/`](results/) JSON 归档。

---

## 快速开始与复现验证

```bash
git clone https://github.com/ArchSpace-PACE/PACE.git
cd PACE
pip install -e ".[dev]"

# 1. 运行全套 CPU 单元测试（零外部数据依赖，覆盖核心模块、5 大架构、PACE-MoE、CEC/AMB、Muon 与加速算子）
pytest -v tests/

# 2. 校验 5 大架构 31 组标准基准配置的参数量与 FLOPs 账本
python3 scripts/verify_accounting.py

# 3. 从 results/*.json 一键重绘全部高清矢量与位图图表
python3 scripts/plot_figures.py
```

完整多卡训练、11 项离线评测、单卡 H800 测速、无损等价校验与 `v1.0-weights` 权重合并指南请参见 [docs/REPRODUCTION.md](docs/REPRODUCTION.md)。

---

## 开源路线图

- [x] 全尺度脑启发 `PACE-MoE` 架构（`3e17`–`1e19`）、`CEC`/`AMB` 皮层记忆与 `Muon+AdamW` 复合优化
- [x] 5 大主流开源 Dense / MoE 架构跨架构泛化验证（`InternLM3`、`Qwen3.5-0.8B`、`Intern-S1-Pro`、`GLM-5.3-Flash`、`Qwen3.8-Flash-Next`）
- [x] 单卡 Hopper 无损推理引擎（静态 CUDA Graph + SM90 FA3 + L2 轨迹融合）与 INT8 / 矩匹配算子库
- [ ] 弹性多尺寸共享骨干派生（增强 / 均衡 / 紧凑部署配置）
- [ ] 内生不确定性校准与自校正推理机制
- [ ] 面向异构硬件与端侧加速平台的资源感知自适应推理调度

---

## 引用与许可

本项目采用 [Apache License 2.0](LICENSE) 开源许可。如在研究或工程中使用本仓库，欢迎引用：

```bibtex
@misc{pace2026,
  title  = {PACE: Brain-Inspired Modular Architecture and Hardware-Aware Acceleration for Foundation Models},
  author = {ArchSpace-PACE Team},
  year   = {2026},
  url    = {https://github.com/ArchSpace-PACE/PACE}
}
```
