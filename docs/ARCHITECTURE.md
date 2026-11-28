# PACE Architecture Specification

This document details the mathematical formulations, modular plug-in interfaces, and hardware co-design operators implemented in `ArchSpace-PACE/PACE`.

---

## 1. Design Philosophy: Plug-and-Play Modularity Across Lineages

PACE separates representation & memory innovations into orthogonal modules that compose cleanly on top of any causal sequence backbone — pure GQA Dense transformers (**InternLM3**), linear-attention hybrids (**Qwen3.5-0.8B**), standard sparse MoEs (**Intern-S1-Pro**, **PACE-MoE**), and multi-stream KDA+MLA+mHC / GDN+QSA sparse hybrids (**GLM-5.3-Flash**, **Qwen3.8-Flash-Next**).

### Modular Plug-In Profiles (`baseline -> lite -> core -> core_moe -> full`)

| Variant (`--variant`) | Enabled Modules | Deployment Role |
|---|---|---|
| **`baseline`** | Unmodified open-source backbone (canonical pre-RMSNorm across all backbones) | Reference baseline |
| **`lite`** | Backbone core without chunk-16 fast-weight trajectory memory (`HeadwiseAttentionGate` + `CausalDepthwise3` + 64-d `DepthAttention` + `SquaredReLU`, isolating fast-weight overhead on 3:1 linear-attention hybrids) | Ultra-low-latency Pareto option (e.g. `Qwen3.5-0.8B lite: 2.28 ms/tok`) |
| **`core`** (`--residual-mode depth_attn_replace`) | Backbone core with 64-dim `DepthAttention` replacing multi-stream residual routing | Fast hybrid-MoE Pareto option (`GLM-5.3-Flash: 3.60 ms/tok`) |
| **`core`** | Full backbone core (`HeadwiseAttentionGate` + `CausalDepthwise3` + `DepthAttention` + `ChunkMLPMemory`) | Core representation upgrade (no vocabulary plugins) |
| **`core_moe`** | `core` + MoE compute-curriculum routing (early `top_k/2` -> full `top_k`) & gated shared expert | Sparse capacity optimization |
| **`full`** | Full PACE stack: `core`/`core_moe` + 2/3-gram `CausalNgramMemory` + cross-layer shared `TokenValueEmbedding` + `HierarchicalWordHead` + `ContextCopyHead` | Maximum accuracy & Pareto-optimal H800 serving |

---

## 2. Brain-Inspired Core Subsystems

### 2.1 Multi-Timescale Persistent Memory

1. **Chunk-16 Nonlinear Fast-Weight Trajectory Memory (`ChunkMLPMemory`)**
   - Implemented in `pace/core/modules.py` and `pace/scaling/modeling_pace_moe.py`.
   - Each memory head maintains a 2-layer nonlinear associative MLP $(W_1, W_2) = (P_1 + \Delta W_1, P_2 + \Delta W_2)$ with normalized SiLU features $\phi(z) = \mathrm{SiLU}(z) / \max(\|\mathrm{SiLU}(z)\|_2, 1)$.
   - Within chunk $c$ of length $C = 16$, queries read strictly from the state $(W_1^{(c)}, W_2^{(c)})$ accumulated over chunks $0, \dots, c-1$. After chunk $c$, local reconstruction error $E_c = \phi(K_c W_1^{(c)}) W_2^{(c)} - V_c$ drives momentum-filtered fast-weight updates:
     $$M_i^{(c+1)} = \beta M_i^{(c)} + (1-\beta) G_i^{(c)}, \quad \Delta W_i^{(c+1)} = \gamma \Delta W_i^{(c)} - \eta_i M_i^{(c+1)},$$
     with $\gamma = 0.99$, $\beta = 0.9$, $\eta_1 = 1/d$, $\eta_2 = 0.5$.
   - On Hopper GPUs, `pace/infer/engine.py` captures 64-chunk L2-resident Triton graphs to eliminate per-chunk launch overhead during prefill and decode.

2. **Addressable Persistent Activation Memory Bank (`CausalActivationMemory` / `AMB`)**
   - Implemented in `pace/scaling/cortical_memory.py` (following PaceLLM, NeurIPS 2025).
   - Maintains per-document memory slots updated across strictly causal chunks via four-state frequency-aware rules governed by cosine similarity thresholds $(\theta_{\text{low}}, \theta_{\text{high}})$: **Reuse**, **Fuse**, **Write**, and **Evict**.

3. **Multi-Order Hashed Lexical Memory & Causal Context Copy**
   - `CausalNgramMemory`: Computes order-2 and order-3 polynomial token hashes into two embedding tables (`262,144` slots) gated by normalized token embeddings.
   - `TokenValueEmbedding` (Shared-V): A single shared lexical value table injected into attention values via learned per-head sigmoid gates across layers.
   - `ContextCopyHead`: Mixes the exact `HierarchicalWordHead` generative distribution with both direct-token and context-successor causal prefix pointers over the visible sequence in log-probability space.

### 2.2 Cortical Expert Partitioning & Local Dendritic Gating

- **Balanced Cortical Expert Clustering (`CEC`, `pace/scaling/cortical_memory.py`)**: Groups semantically aligned FFN neurons into equal-sized contiguous blocks via capacity-constrained cosine clustering while guaranteeing exact FFN output invariance under simultaneous row/column permutation.
- **Dropless `SquaredReLU` MoE & Muon+AdamW (`pace/scaling/modeling_pace_moe.py`, `pace/scaling/muon.py`)**: Two-matrix `SquaredReLU(x) = max(x, 0)^2` experts with FP32 routing, auxiliary load balancing, and Newton-Schulz orthogonalized `MasterMuonAdamW` updates on 2D backbone matrices.
- **Local Temporal Filtering & Head-wise Gating**: 3-tap identity-reparameterized `CausalDepthwise` convolutions on Q/K/V paired with sigmoid head-wise output gates.

### 2.3 Cross-Layer Sliced-Key Residual Aggregation (`DepthAttention`)

- Every attention and FFN sublayer reads from a compact bank of completed block residuals and the current partial residual using a 64-dim sliced key (`values[..., -64:]`), RMS-normalized and scored by a zero-initialized static query vector, while combining full-width hidden representations:
  $$h_{\text{in}} = \sum_{j} \mathrm{softmax}\!\left(q^\top \mathrm{RMSNorm}(r_j[-64:])\right) r_j.$$

---

## 3. Hardware-Aware Acceleration & Lossless Equivalence

### 3.1 Lossless Hopper Single-GPU Inference (`pace/infer/engine.py`)

- **Static Graph Mode (`graph`, `5.4×–8.0×`)**: Pre-allocated `StaticInferenceCache`, GPU-resident sequence position cursors (zero CPU-GPU syncs), split-K attention, and full-model `GraphedDecoder` CUDA Graph capture for both `b=1` and `b=64`.
- **Full Optimized Mode (`optimized`, `8.83×–10.66×`)**: Offline-compiled Hopper SM90 BF16 FlashAttention-3 supporting `head_dim ∈ {64, 128, 256}` + Split-K, 64-chunk L2-hot `ChunkMLPMemory` graphs, and fused `HyperConnection4` / `DeltaAttention` / Direct-MoE paths.
- **Verified Equivalence**: Across 5 open-source backbones (6 checkpoints) on `Dolma3 Holdout`, absolute BPB drift between Eager and Optimized modes ranges from **`3.02e-6` to `1.92e-5`** (over `25×` tighter than the `5e-4` acceptance threshold), with zero fallback across all 24 evaluated models.

### 3.2 Hopper INT8 Shifted-Unsigned Expert GEMM (`pace/kernels/int8_experts.py`)

Because $\mathrm{SquaredReLU}(x) \ge 0$ is non-negative, down-projection activations use the full 8-bit unsigned dynamic range `[0..255]` shifted by `-128` into signed `int8`:
$$q_u = \mathrm{clip}\!\left(\mathrm{round}(x / s_a), 0, 255\right) - 128, \quad s_a = \frac{\max(x)}{255}.$$
Using exact INT32 tensor-core dot products with precomputed per-channel weight sums $w_{\text{sum}}[e, n] = \sum_k W_q[e, n, k]$ restores the exact unsigned inner product before FP32 rescaling:
$$\mathrm{acc}_{\text{int32}} = q_u W_q^\top + 128 \cdot w_{\text{sum}}, \qquad y = (\mathrm{acc}_{\text{int32}} \cdot s_a) \cdot s_w.$$
Paired with `ClusterContiguousVocabHead` (`pace/kernels/segmented_vocab.py`), this yields **7.65×** single-H200 speedup (normalized eval latency `63.93 -> 8.36`, BPB drift `< 1.6e-5`) at fixed active parameters.

### 3.3 Training-Free 0th/2nd-Moment Affine Densification (`pace/kernels/moment_densify.py`)

Given router softmax probabilities $p \in \Delta^{E-1}$ and renormalized top-$k$ weights $\tilde{p}$, the affine gate map
$$g = \frac{1}{E} + \alpha \left(p - \frac{1}{E}\right), \qquad \alpha = \sqrt{\frac{\sum_{i=1}^k \tilde{p}_i^2 - 1/E}{\sum_{j=1}^E (p_j - 1/E)^2}}$$
analytically preserves both the zeroth moment ($\sum_j g_j = 1$) and second moment ($\sum_j g_j^2 = \sum_i \tilde{p}_i^2$) of sparse top-$k$ routing, enabling routing-free contiguous BF16 GEMM execution over stacked expert banks with **4.60×** parameter-normalized efficiency gain on H800 (normalized eval latency `32.89 -> 7.14`) and `< 0.0034` BPB consistency across `3e17`–`1e19`.
