<h1 align="center">PACE: Brain-Inspired Modular Architecture & Hardware-Aware Acceleration for Foundation Models</h1>

<p align="center">
  <a href="README.md"><strong>English</strong></a> |
  <a href="README_ZH.md">简体中文</a>
</p>

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-1D56B5">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-0B7A6E">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.5%2B-C86D10">
  <img alt="Backbones" src="https://img.shields.io/badge/Backbones-5%20Dense%20%26%20MoE-1D56B5">
  <img alt="H800 Speedup" src="https://img.shields.io/badge/H800%20Decode-8.8x--10.7x%20Lossless-0B7A6E">
</p>

<p align="center">
  <img src="assets/hero_teaser.png" alt="PACE Hero Teaser" width="100%">
</p>

**PACE** is a brain-inspired modular architecture and hardware-aware acceleration suite for next-generation foundation models. By unifying **persistent fast-weight & addressable activation memory**, **cortical expert routing with local dendritic gating**, **cross-layer sliced-key residual aggregation with shared value representations**, and **Hopper-native lossless operator/graph co-design**, PACE delivers consistent accuracy and quality–latency Pareto gains across both full-scale sparse MoE pretraining (`3e17`–`1e19` FLOPs) and five frontier open-source Dense and MoE architectures.

---

## Highlights

- **Full-Scale Brain-Inspired MoE Scaling (`3e17`–`1e19` FLOPs)**: Outperforms standard MoE baselines across all four compute budgets (**-9.6% to -4.9%** holdout BPB, `1.104 -> 0.998` down to `0.900 -> 0.856`, composite **0.9222 BPB**), paired with **H200 INT8 fused expert execution (7.65× speedup**, max drift `< 1.6e-5`) and **H800 training-free 0th/2nd-moment affine densification (4.60× parameter-normalized efficiency**, `< 0.0034` BPB consistency).
- **Universal Plug-and-Play Gains Across 5 Frontier Open-Source Backbones**: Under a unified scratch pretraining protocol (`Dolma3`, `64k` vocab, peak LR `4.5e-4`, matched training FLOPs), PACE reduces validation BPB by **5.5%–12.8%** on **5/5** architectures — spanning Dense GQA (**InternLM3**), Dense Linear-Hybrid (**Qwen3.5-0.8B**), Sparse MoE (**Intern-S1-Pro**), Sparse KDA+MLA+mHC (**GLM-5.3-Flash**), and Fine-Grained 128-Expert GDN+QSA Hybrid (**Qwen3.8-Flash-Next**).
- **Strong Reasoning & Scientific Gains Beyond Text Compression**: Cuts `GSM8K` math solution BPB by **14.2%–24.4%**, `HumanEval` code BPB by **11.1%–20.6%**, `MBPP` code BPB by **5.1%–14.6%**, `arXiv` scientific BPB by **8.3%–44.6%**, and lifts zero-shot `HellaSwag` accuracy by **+1.73 to +2.69 pp** (3-task commonsense average **+0.54 to +1.82 pp**) on every backbone.
- **4× Length Extrapolation Robustness**: Evaluated at `8k` context after `2k` pretraining, PACE eliminates GQA extrapolation breakdown on `InternLM3`, reducing `Dolma3 Holdout` BPB from `1.5413` to `1.0304` (**-33.2%**) and `arXiv` BPB from `1.6548` to `0.9172` (**-44.6%**).
- **Lossless Hopper Inference Engine (`8.83×–10.66×`)**: Static KV/state caching + full-model CUDA Graph (`graph` mode) combined with offline-compiled SM90 BF16 FlashAttention-3 (`head_dim=64/128/256`), L2-resident trajectory kernels, and fused MoE/residual operators (`optimized` mode) bring full `+PACE` single-stream H800 decode down to **3.01–4.71 ms/tok** (**3.40×–7.42×** faster than eager native baselines) and batched (`b=64`) throughput to **7,110–11,341 tok/s** with max corpus BPB drift **`1.92e-5`** (zero fallback across all 24 evaluated models, `32k` peak memory `4.68–8.23 GiB`).

---

## Conceptual Architecture to Code Mapping

PACE bridges brain-inspired computational principles directly into modular, hardware-friendly PyTorch and Triton components:

| Brain-Inspired Principle | Core Mechanism | Runnable Modules |
|---|---|---|
| **Addressable Persistent & Multi-Timescale Memory** | Chunk-16 fast-weight trajectory memory ($\Delta W_1, \Delta W_2$), four-state persistent activation bank (`AMB`: reuse/fuse/write/evict), multi-order hashed lexical memory (`2/3-gram`), and causal prefix pointer copy | [`pace/core/modules.py`](pace/core/modules.py), [`pace/scaling/modeling_pace_moe.py`](pace/scaling/modeling_pace_moe.py), [`pace/scaling/cortical_memory.py`](pace/scaling/cortical_memory.py) |
| **Cortical Expert Partitioning & Dendritic Gating** | Balanced cortical expert clustering (`CEC`), dropless `SquaredReLU` sparse MoE with compute-curriculum routing, head-wise attention gating, and 3-tap causal depthwise temporal filtering | [`pace/core/modules.py`](pace/core/modules.py), [`pace/scaling/cortical_memory.py`](pace/scaling/cortical_memory.py), [`pace/scaling/muon.py`](pace/scaling/muon.py) |
| **Cross-Layer Shared Basis & Modular Variants** | Cross-layer shared `TokenValueEmbedding` bank, 64-dim sliced-key `DepthAttention` ($\sum_i \alpha_i \mathcal{F}_i$), and modular plug-in profiles (`baseline` / `lite` / `core` / `core_moe` / `full`) | [`pace/backbones/registry.py`](pace/backbones/registry.py), [`pace/core/accounting.py`](pace/core/accounting.py), [`configs/backbones.json`](configs/backbones.json) |
| **Hardware-Aware Pareto Inference & Equivalence Assurance** | Static GPU-cursor CUDA Graphs + SM90 FA3 (`graph` / `optimized`), shifted-unsigned SquaredReLU INT8 MoE GEMMs (`7.65×` on H200), 0th/2nd-moment affine densification (`4.60×` normalized efficiency on H800), and cluster-contiguous vocabulary projection | [`pace/infer/engine.py`](pace/infer/engine.py), [`pace/kernels/int8_experts.py`](pace/kernels/int8_experts.py), [`pace/kernels/moment_densify.py`](pace/kernels/moment_densify.py), [`pace/kernels/segmented_vocab.py`](pace/kernels/segmented_vocab.py) |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for mathematical formulations and subsystem diagrams.

---

## Experimental Results

### 1. Cross-Architecture Generalization Across 5 Frontier Open-Source Backbones

All 24 model configurations are trained from random initialization under a unified protocol (`Dolma3`, `64k` vocab, `2048` context, peak LR `4.5e-4`, matched FLOPs per architecture family) and evaluated across **11 offline benchmarks** (`8192` context) plus single-GPU `NVIDIA H800` BF16 inference.

<p align="center">
  <img src="assets/fig_cross_arch_domains.png" alt="PACE Cross-Architecture Multi-Domain Gains" width="100%">
</p>

| Frontier Backbone | Family | Budget | `Val BPB` (Baseline -> +PACE) | `GSM8K` Math BPB | `HumanEval` Code BPB | `MBPP` Code BPB | `arXiv` Sci. BPB | `HellaSwag` Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **InternLM3** | Dense GQA | `1e19` | `1.0763 -> 1.0036` (**-6.8%**) | **-16.0%** | **-13.4%** | **-7.4%** | **-44.6%**† | **+2.06 pp** |
| **Qwen3.5-0.8B** | Dense 3:1 GDN | `1e19` | `1.0349 -> 0.9779` (**-5.5%**) | **-14.2%** | **-11.1%** | **-5.1%** | **-8.3%** | **+2.27 pp** |
| **Intern-S1-Pro** | MoE 64E top-4 | `3e18` | `1.1444 -> 1.0424` (**-8.9%**) | **-19.4%** | **-15.1%** | **-12.1%** | **-13.6%** | **+2.18 pp** |
| **GLM-5.3-Flash** | MoE KDA+MLA+mHC | `3e18` | `1.1978 -> 1.0448` (**-12.8%**) | **-24.4%** | **-20.6%** | **-14.6%** | **-25.9%** | **+2.69 pp** |
| **Qwen3.8-Flash-Next**‡ | MoE 128E GDN+QSA | `3e18` | `1.1052 -> 1.0283` (**-7.0%**) | **-14.4%** | **-16.1%** | **-11.5%** | **-10.7%** | **+1.73 pp** |

- **Consistent Modular Progression**: Backbone-core modules alone (`lite` / `core` / `core_moe`, without lexical/copy heads) steadily improve every architecture (`InternLM3: 1.0763 -> 1.0387`, `Qwen3.5-0.8B: 1.0349 -> 1.0109`, `Intern-S1-Pro: 1.1444 -> 1.1061`, `GLM-5.3-Flash: 1.1978 -> 1.1222`, `Qwen3.8-Flash-Next: 1.1052 -> 1.0897`), and the full `+PACE` stack delivers the strongest quality across all 5 architectures. On `Qwen3.8-Flash-Next`, full `+PACE` (`1.0283`) also clearly outperforms the native `Engram` table baseline (`1.1156`).
- † `InternLM3` evaluates `8k` scientific/corpus benchmarks under `4×` length extrapolation from `2k` pretraining, where PACE eliminates GQA extrapolation drift (`Dolma3 Holdout: 1.5413 -> 1.0304`, `-33.2%`).
- ‡ `Qwen3.8-Flash-Next` applies standard pre-RMSNorm on 4-stream residual blocks across both baseline and PACE variants for unified `4.5e-4` pretraining.

### 2. Lossless H800 Inference Acceleration & Pareto Profiles

<p align="center">
  <img src="assets/fig_h800_decode_speedup.png" alt="PACE H800 Single-GPU Inference Acceleration" width="100%">
</p>

| Frontier Backbone | Baseline Eager `b=1` (ms) | PACE Eager `b=1` (ms) | PACE Static Graph `b=1` (ms) | **PACE Full Opt `b=1` (ms)** | Speedup (vs Eager / vs Baseline) | PACE Opt `b=64` (tok/s) | `32k` Peak Mem (GiB) | Max BPB Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **InternLM3** | 12.20 | 33.46 | 5.25 | **3.58** | **9.33×** / **3.40×** | **11,341** (`6.1×`) | 4.68 | `8.75e-6` |
| **Qwen3.5-0.8B** | 18.92 | 31.74 | 5.39 | **3.01** | **10.56×** / **6.30×** | **10,688** (`5.5×`) | 4.73 | `3.02e-6` |
| **Intern-S1-Pro** | 21.96 | 39.75 | 4.94 | **3.73** | **10.66×** / **5.89×** | **9,865** (`6.4×`) | 5.99 | `3.34e-6` |
| **GLM-5.3-Flash** | 34.28 | 44.11 | 8.13 | **4.62** | **9.54×** / **7.42×** | **7,505** (`5.3×`) | 8.23 | `1.41e-5` |
| **Qwen3.8-Flash-Next** | 31.93 | 41.59 | 7.65 | **4.71** | **8.83×** / **6.78×** | **7,110** (`4.9×`) | 7.71 | `4.48e-6` |

- **Latency-Priority Pareto Options**: For ultra-low-latency deployments, `Qwen3.5-0.8B (PACE-Lite)` achieves **2.28 ms/tok** (`12,109 tok/s` at `b=64`, `val_bpb 1.0109`) and `GLM-5.3-Flash (Core + DepthAttn Replace)` achieves **3.60 ms/tok** (`8,911 tok/s` at `b=64`, `val_bpb 1.1636`, `-3.4%` vs baseline).

### 3. Full-Scale PACE-MoE Scaling Law & Hardware Co-Design

| Compute Budget | Total Params (`N`) | Active Params (`N_a`) | Baseline MoE BPB ↓ | **PACE (Ours) BPB ↓** | Relative Gain |
|---|---:|---:|---:|---:|---:|
| `3e17` FLOPs | 320.2M | 37.1M | 1.104 | **0.998** (`0.9975`) | **-9.6%** |
| `1e18` FLOPs | 499.6M | 57.3M | 1.009 | **0.939** (`0.9392`) | **-6.9%** |
| `3e18` FLOPs | 977.8M | 110.8M | 0.950 | **0.900** (`0.9004`) | **-5.2%** |
| `1e19` FLOPs | 1,705.8M | 195.9M | 0.900 | **0.856** (`0.8558`) | **-4.9%** |

- **Composite 4-Budget Score**: **0.9222 BPB** on the 445.9 MB holdout evaluation corpus (`66,042` documents).
- **H200 INT8 Fused Expert Execution (`pace/kernels/int8_experts.py`)**: Shifted-unsigned SquaredReLU INT8/INT32 grouped GEMMs + cluster-contiguous vocab cache accelerate `1e19` evaluation **7.65×** (normalized eval latency `63.93 -> 8.36`) at fixed active parameters with `< 1.6e-5` BPB drift.
- **H800 Moment-Matched Densification (`pace/kernels/moment_densify.py`)**: Training-free 0th/2nd-moment preserving affine consolidation achieves **4.60×** parameter-normalized efficiency (normalized eval latency `32.89 -> 7.14`) via routing-free contiguous BF16 GEMMs with `< 0.0034` BPB consistency.

Full numeric tables across all 24 evaluated models and 11 benchmarks are archived in [results/SUMMARY.md](results/SUMMARY.md) and machine-readable JSON files in [`results/`](results/).

---

## Repository Structure

```text
PACE/
├── LICENSE                         # Apache-2.0
├── pyproject.toml                  # Installable `pace-arch` package
├── README.md / README_ZH.md        # English & Chinese documentation
├── assets/                         # Hero teasers (EN/ZH) & Eurostile vector figures
├── configs/
│   ├── backbones.json              # 5 open-source backbone specs & exact parameter/FLOPs ledger
│   └── scaling_moe/                # Full-scale 3e17, 1e18, 3e18, 1e19 PACE-MoE configs
├── pace/
│   ├── core/                       # Core modules, attention/FA3, linear attn, FLOPs accounting
│   ├── backbones/                  # Unified 5-backbone registry (Dense & MoE)
│   ├── infer/                      # Static CUDA Graph + SM90 FA3 lossless decoder engine
│   ├── scaling/                    # Full-scale PACE-MoE, CEC/AMB cortical memory, Muon optimizer
│   └── kernels/                    # Hopper INT8 experts, moment densification, segmented vocab
├── scripts/                        # Training, 11-task eval, H800 bench, equivalence, plotting
├── results/                        # Canonical JSON evidence & complete summary tables
├── docs/                           # Architecture specification & reproduction guide
└── tests/                          # Self-contained CPU & CUDA unit tests
```

---

## Quick Start

### Installation

```bash
git clone https://github.com/ArchSpace-PACE/PACE.git
cd PACE
pip install -e ".[dev]"
```

### Run Offline Verification Suite (CPU — Zero External Data Required)

```bash
# 1. Full unit test suite (core modules, 5 backbones, PACE-MoE, CEC/AMB, Muon, INT8/moment kernels)
pytest -v tests/

# 2. Verify exact parameter & FLOPs accounting across all 31 reference configurations
python3 scripts/verify_accounting.py

# 3. Regenerate all publication figures directly from results/*.json
python3 scripts/plot_figures.py
```

### Training, Evaluation & H800 Benchmarking

```bash
# Train a PACE-enhanced backbone from scratch (e.g. GLM-5.3-Flash full stack on 8 GPUs)
python3 -m torch.distributed.run --standalone --nproc-per-node 8 \
  scripts/train_backbone.py \
  --manifest configs/backbones.json \
  --backbone glm-5.3-flash --variant full --lr 4.5e-4 --target-flops 3000000000000000000 \
  --output-dir runs/glm-5.3-flash_full

# Evaluate a checkpoint across all 11 offline benchmarks (8192 context)
python3 -m torch.distributed.run --standalone --nproc-per-node 8 \
  scripts/evaluate_benchmarks.py \
  --config configs/backbones.json \
  --checkpoint checkpoints/qwen3.8-flash-next/full/weights.pt \
  --output runs/eval_qwen3.8-flash-next_full.json

# Benchmark Eager / Static Graph / Full Optimized inference on single H800 GPU
CUDA_VISIBLE_DEVICES=0 python3 scripts/bench_h800_decode.py \
  --checkpoint checkpoints/qwen3.8-flash-next/full/weights.pt \
  --mode optimized --output runs/bench_qwen3.8-flash-next_full_opt.json

# Verify lossless numerical equivalence between Eager and Optimized modes
CUDA_VISIBLE_DEVICES=0 python3 scripts/verify_equivalence.py \
  --checkpoint checkpoints/qwen3.8-flash-next/full/weights.pt \
  --mode optimized --output runs/equiv_qwen3.8-flash-next_full.json
```

### Model Checkpoints

All 24 BF16 weights-only checkpoints (bit-exact with `scripts/train_backbone.py:load_model_for_eval()`) are packaged as SHA256-verified per-backbone split bundles (`pace-<backbone>.tar.partNN`) for `ArchSpace-PACE/PACE` Releases (`v1.0-weights`):

```bash
gh release download v1.0-weights --repo ArchSpace-PACE/PACE \
  -p "MANIFEST.json" -p "SHA256SUMS" -p "pace-qwen3.5-0.8b.tar.part*" -D ./release_weights

python3 scripts/merge_weights.py \
  --backbone qwen3.5-0.8b --input-dir ./release_weights --output-dir ./checkpoints --verify --extract
```

---

## Roadmap

- [x] Full-scale brain-inspired `PACE-MoE` (`3e17`–`1e19`), `CEC`/`AMB` cortical memory, and `MasterMuonAdamW`
- [x] Cross-architecture validation across 5 frontier open-source Dense & MoE backbones (`InternLM3`, `Qwen3.5-0.8B`, `Intern-S1-Pro`, `GLM-5.3-Flash`, `Qwen3.8-Flash-Next`)
- [x] Single-GPU Hopper lossless inference engine (Static CUDA Graph + SM90 FA3 + L2 trajectory fusion) & INT8 / moment-densification kernels
- [ ] Elastic multi-scale shared-backbone derivation (enhanced / balanced / compact deployment profiles)
- [ ] Intrinsic uncertainty calibration and self-correcting inference modules
- [ ] Hardware-adaptive runtime scheduling for heterogeneous edge and NPU accelerators

---

## License & Citation

This repository is released under the [Apache License 2.0](LICENSE). If you find PACE useful in your research or engineering, please cite:

```bibtex
@misc{pace2026,
  title  = {PACE: Brain-Inspired Modular Architecture and Hardware-Aware Acceleration for Foundation Models},
  author = {ArchSpace-PACE Team},
  year   = {2026},
  url    = {https://github.com/ArchSpace-PACE/PACE}
}

@inproceedings{li2025pacellm,
  title     = {PaceLLM: Brain-Inspired Large Language Models for Long-Context Understanding},
  author    = {Li, Kangcong and Yuan, Jiakang and Chen, Yilong and others},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```
