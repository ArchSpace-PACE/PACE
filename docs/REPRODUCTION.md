# Reproduction Guide

This guide covers environment setup, offline CPU verification, exact FLOPs/parameter accounting, multi-GPU pretraining, 11-benchmark evaluation, single-GPU H800 inference benchmarking, and release checkpoint reassembly.

---

## 1. Environment Setup

- **Python**: `3.10+`
- **PyTorch**: `2.5+` (verified on `PyTorch 2.8.0+cu128`, `Triton 3.4.0`, `CUDA 12.8` on NVIDIA H800 / H200)

```bash
git clone https://github.com/ArchSpace-PACE/PACE.git
cd PACE
pip install -e ".[dev]"
```

Optional: for Hopper SM90 FlashAttention-3 acceleration (`head_dim=64/128/256`, Split-K enabled), compile `flash_attn_3` targeting SM90 BF16 inference. Without FA3, `pace/core/attention.py` automatically falls back to PyTorch SDPA with identical mathematical semantics.

---

## 2. Offline Verification (CPU, Zero External Data)

Run the full self-contained unit test suite covering core modules, all 5 open-source backbones, full-scale `PACE-MoE`, `CEC`/`AMB` cortical memory, `Muon+AdamW`, and all MoE acceleration kernels:

```bash
pytest -v tests/
```

Verify exact parameter and FLOPs accounting across all 31 reference configurations in `configs/backbones.json`:

```bash
python3 scripts/verify_accounting.py
```

Regenerate all publication figures (`assets/hero_teaser.{png,pdf}`, `assets/hero_teaser_zh.{png,pdf}`, `assets/fig_cross_arch_domains.{png,pdf}`, `assets/fig_h800_decode_speedup.{png,pdf}`) directly from `results/*.json`:

```bash
python3 scripts/plot_figures.py
```

---

## 3. Multi-GPU Scratch Pretraining (`scripts/train_backbone.py`)

All 5 open-source backbones (`internlm3`, `qwen3.5-0.8b`, `intern-s1-pro`, `glm-5.3-flash`, `qwen3.8-flash-next`) train with unified peak learning rate `4.5e-4`, sequence length `2048`, and matched FLOPs budget (`1e19` for Dense backbones, `3e18` for MoE backbones):

```bash
# Example: Dense Qwen3.5-0.8B full PACE stack (1e19 FLOPs, 8 GPUs)
python3 -m torch.distributed.run --standalone --nproc-per-node 8 \
  scripts/train_backbone.py \
  --manifest configs/backbones.json \
  --backbone qwen3.5-0.8b \
  --variant full \
  --lr 4.5e-4 \
  --target-flops 10000000000000000000 \
  --output-dir runs/qwen3.5-0.8b_full

# Example: MoE GLM-5.3-Flash fast DepthAttention-replace Pareto variant (3e18 FLOPs, 8 GPUs)
python3 -m torch.distributed.run --standalone --nproc-per-node 8 \
  scripts/train_backbone.py \
  --manifest configs/backbones.json \
  --backbone glm-5.3-flash \
  --variant core \
  --residual-mode depth_attn_replace \
  --lr 4.5e-4 \
  --target-flops 3000000000000000000 \
  --output-dir runs/glm-5.3-flash_core_replace
```

---

## 4. 11-Benchmark Offline Evaluation (`scripts/evaluate_benchmarks.py`)

Evaluates any checkpoint at `8192` context across:
- **Language & Scientific Corpora (BPB ↓)**: `dolma3_holdout`, `code_holdout`, `paloma_pes2o`, `paloma_arxiv`, `paloma_m2d2`
- **Math & Code Solution Compression (BPB ↓)**: `gsm8k_test`, `humaneval`, `mbpp_test`
- **Zero-Shot Commonsense Multiple Choice (`acc_per_char` ↑)**: `hellaswag_val`, `arc_easy`, `arc_challenge`

```bash
python3 -m torch.distributed.run --standalone --nproc-per-node 8 \
  scripts/evaluate_benchmarks.py \
  --config configs/backbones.json \
  --checkpoint checkpoints/glm-5.3-flash/full/weights.pt \
  --sequence-length 8192 \
  --output runs/eval_glm-5.3-flash_full.json
```

---

## 5. Single-GPU H800 Benchmarking & Equivalence Verification

Benchmark `eager`, `graph` (static CUDA Graph), and `optimized` (CUDA Graph + SM90 FA3 + fused kernels) modes on a single H800 GPU (measuring `PF 2k/8k/32k`, `32k` peak VRAM, `DC b=1` latency, and `DC b=64` throughput):

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/bench_h800_decode.py \
  --checkpoint checkpoints/qwen3.5-0.8b/full/weights.pt \
  --mode optimized \
  --output runs/bench_qwen3.5-0.8b_full_opt.json
```

Verify lossless numerical equivalence between Eager and Optimized modes:

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/verify_equivalence.py \
  --checkpoint checkpoints/qwen3.5-0.8b/full/weights.pt \
  --mode optimized \
  --output runs/equiv_qwen3.5-0.8b_full.json
```

---

## 6. Reassembling Release Checkpoints (`scripts/merge_weights.py`)

Weights are distributed as SHA256-verified per-backbone BF16 split bundles (`pace-<backbone>.tar.partNN`) under `ArchSpace-PACE/PACE` Release `v1.0-weights`:

```bash
gh release download v1.0-weights --repo ArchSpace-PACE/PACE \
  -p "MANIFEST.json" -p "SHA256SUMS" -p "pace-intern-s1-pro.tar.part*" \
  -D ./release_weights

python3 scripts/merge_weights.py \
  --backbone intern-s1-pro \
  --input-dir ./release_weights \
  --output-dir ./checkpoints \
  --verify --extract
```
