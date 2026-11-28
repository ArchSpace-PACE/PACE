"""Routed INT8 MoE expert GEMMs with exact INT32 accumulation and shifted-unsigned SquaredReLU coding.

Because SquaredReLU(x) = max(x, 0)^2 is strictly non-negative, down-projection inputs are encoded
across the full unsigned [0..255] dynamic range shifted by -128 into signed int8:

    q_u = clip(round(x / s_a), 0, 255) - 128,   s_a = max(x) / 255.

The exact integer dot product is recovered via:

    acc_int32 = (q_u @ W_q^T) + 128 * sum_k(W_q[:, k]),
    y_fp32    = acc_int32 * s_a[:, None] * s_w[None, :].

Provides both a pure-PyTorch exact reference implementation (CPU/CUDA) and fused Triton kernels
for Hopper GPUs (SM90) with guarded imports so CPU-only environments run seamlessly.
"""

from __future__ import annotations

import importlib.util

import torch

_HAS_TRITON = importlib.util.find_spec("triton") is not None

if _HAS_TRITON:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra.cuda import libdevice as _libdevice
    except Exception:  # pragma: no cover - non-CUDA Triton builds
        _libdevice = None

    @triton.jit
    def _quantize_per_row_kernel(
        X, Q, S,
        M: tl.constexpr, K: tl.constexpr,
        UNSIGNED: tl.constexpr, SQUARE: tl.constexpr,
        RB: tl.constexpr, KB: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * RB + tl.arange(0, RB)
        col = tl.arange(0, KB)
        mask = (row[:, None] < M) & (col[None, :] < K)
        val = tl.load(X + row[:, None] * K + col[None, :], mask, 0.0).to(tl.float32)
        if SQUARE:
            pos = tl.where(val > 0.0, val, 0.0)
            val = (pos * pos).to(tl.bfloat16).to(tl.float32)
        largest = tl.max(val if UNSIGNED else tl.abs(val), 1)
        bound = 255.0 if UNSIGNED else 127.0
        scale = tl.where(largest > 0.0, tl.div_rn(largest, bound), 1.0)
        inv_scale = tl.div_rn(1.0, scale)
        scaled = val * inv_scale[:, None]
        code = _libdevice.nearbyint(scaled) if _libdevice is not None else tl.math.rint(scaled)
        if UNSIGNED:
            code = tl.minimum(tl.maximum(code, 0.0), 255.0).to(tl.int32) - 128
        else:
            code = tl.minimum(tl.maximum(code, -127.0), 127.0).to(tl.int32)
        tl.store(Q + row[:, None] * K + col[None, :], code.to(tl.int8), mask)
        tl.store(S + row, scale, row < M)

    @triton.jit
    def _grouped_int8_gemm_kernel(
        A, W, AS, WS, WSUM, Y, COUNTS, STARTS, ENDS,
        N: tl.constexpr, K: tl.constexpr, NUM_EXPERTS: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        UNSIGNED: tl.constexpr,
    ):
        tile = tl.program_id(0)
        experts = tl.arange(0, NUM_EXPERTS)
        ends = tl.load(ENDS + experts)
        expert = tl.sum((tile >= ends).to(tl.int32), 0)
        if expert < NUM_EXPERTS:
            previous = tl.load(ENDS + expert - 1, expert > 0, 0)
            start = tl.load(STARTS + expert).to(tl.int64)
            count = tl.load(COUNTS + expert)
            m = (tile - previous) * BM + tl.arange(0, BM)
            row = start + m
            n = tl.program_id(1) * BN + tl.arange(0, BN)
            k = tl.arange(0, BK)
            acc = tl.full((BM, BN), 0, tl.int32)
            for offset in range(triton.cdiv(K, BK)):
                kk = offset * BK + k
                a = tl.load(A + row[:, None] * K + kk[None, :], (m[:, None] < count) & (kk[None, :] < K), 0)
                w = tl.load(
                    W + expert * N * K + n[None, :] * K + kk[:, None],
                    (n[None, :] < N) & (kk[:, None] < K),
                    0,
                )
                acc = tl.dot(a, w, acc)
            if UNSIGNED:
                correction = tl.load(WSUM + expert * N + n, n < N, 0)
                acc = acc + 128 * correction[None, :]
            a_scale = tl.load(AS + row, m < count, 1.0)
            w_scale = tl.load(WS + expert * N + n, n < N, 1.0)
            out = (acc.to(tl.float32) * a_scale[:, None]) * w_scale[None, :]
            tl.store(Y + row[:, None] * N + n[None, :], out, (m[:, None] < count) & (n[None, :] < N))


def quantize_weights_per_channel(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 weight quantization with precomputed row-sums.

    Args:
        weight: Tensor of shape `[..., out_features, in_features]`.

    Returns:
        (codes [int8], scales [fp32, ..., out_features], weight_sum [int32, ..., out_features])
    """
    w = weight.detach().float()
    largest = w.abs().amax(dim=-1)
    scales = torch.where(largest > 0.0, largest / 127.0, torch.ones_like(largest))
    codes = torch.round(w / scales.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    weight_sum = codes.to(torch.int32).sum(dim=-1)
    return codes.contiguous(), scales.contiguous(), weight_sum.contiguous()


def quantize_activations_per_row(
    x: torch.Tensor,
    *,
    unsigned: bool = False,
    square_relu: bool = False,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row dynamic INT8 quantization supporting shifted-unsigned SquaredReLU coding."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D activations [rows, width], got shape {tuple(x.shape)}")
    rows, width = x.shape
    if use_triton and _HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous():
        codes = torch.empty((rows, width), device=x.device, dtype=torch.int8)
        scales = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
        rb = 4
        kb = triton.next_power_of_2(width)
        _quantize_per_row_kernel[(triton.cdiv(rows, rb),)](
            x, codes, scales, rows, width, unsigned, square_relu, rb, kb,
            num_warps=8 if width >= 512 else 4, enable_fp_fusion=False,
        )
        return codes, scales

    val = x.float()
    if square_relu:
        pos = torch.clamp_min(val, 0.0)
        val = (pos * pos).to(torch.bfloat16).float()
    largest = val.amax(dim=-1, keepdim=True) if unsigned else val.abs().amax(dim=-1, keepdim=True)
    bound = 255.0 if unsigned else 127.0
    scales = torch.where(largest > 0.0, largest / bound, torch.ones_like(largest))
    inv_scales = 1.0 / scales
    if unsigned:
        codes = (torch.round(val * inv_scales).clamp(0.0, 255.0).to(torch.int32) - 128).to(torch.int8)
    else:
        codes = torch.round(val * inv_scales).clamp(-127.0, 127.0).to(torch.int8)
    return codes.contiguous(), scales.contiguous()


def grouped_int8_gemm_reference(
    a_codes: torch.Tensor,
    a_scales: torch.Tensor,
    w_codes: torch.Tensor,
    w_scales: torch.Tensor,
    w_sum: torch.Tensor,
    counts: torch.Tensor,
    starts: torch.Tensor,
    *,
    unsigned: bool = False,
) -> torch.Tensor:
    """Exact INT32-accumulated grouped expert GEMM reference matching the Hopper Triton kernel."""
    num_experts, out_features, _ = w_codes.shape
    total_rows = a_codes.shape[0]
    out = torch.empty((total_rows, out_features), device=a_codes.device, dtype=torch.float32)
    counts_cpu = counts.tolist()
    starts_cpu = starts.tolist()
    for e in range(num_experts):
        c = int(counts_cpu[e])
        if c == 0:
            continue
        s = int(starts_cpu[e])
        a_e = a_codes[s : s + c].to(torch.int32)
        w_e = w_codes[e].to(torch.int32)
        acc = a_e @ w_e.transpose(0, 1)
        if unsigned:
            acc = acc + 128 * w_sum[e].unsqueeze(0)
        out[s : s + c] = (acc.float() * a_scales[s : s + c]) * w_scales[e].unsqueeze(0)
    return out


def routed_int8_squared_relu_ffn(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_weights: torch.Tensor,
) -> torch.Tensor:
    """End-to-end routed INT8 SquaredReLU MoE FFN with shifted-unsigned down-projection.

    Args:
        x: `[tokens, hidden]` input activations.
        up_weight: `[num_experts, intermediate, hidden]` expert up-projection weights.
        down_weight: `[num_experts, hidden, intermediate]` expert down-projection weights.
        expert_indices: `[tokens, top_k]` selected expert IDs.
        expert_weights: `[tokens, top_k]` normalized routing weights.
    """
    tokens, hidden = x.shape
    num_experts = up_weight.shape[0]
    top_k = expert_indices.shape[1]

    flat_experts = expert_indices.reshape(-1)
    order = torch.argsort(flat_experts, stable=True)
    sorted_experts = flat_experts[order]
    sorted_token_ids = torch.div(order, top_k, rounding_mode="floor")
    sorted_weights = expert_weights.reshape(-1)[order].float()

    counts = torch.bincount(sorted_experts, minlength=num_experts)
    ends = torch.cumsum(counts, dim=0)
    starts = ends - counts

    packed_x = x[sorted_token_ids].contiguous()
    a_up_q, a_up_s = quantize_activations_per_row(packed_x, unsigned=False, square_relu=False)
    w_up_q, w_up_s, w_up_sum = quantize_weights_per_channel(up_weight)
    up_out = grouped_int8_gemm_reference(
        a_up_q, a_up_s, w_up_q, w_up_s, w_up_sum, counts, starts, unsigned=False
    )

    a_dn_q, a_dn_s = quantize_activations_per_row(
        up_out.to(torch.bfloat16), unsigned=True, square_relu=True
    )
    w_dn_q, w_dn_s, w_dn_sum = quantize_weights_per_channel(down_weight)
    dn_out = grouped_int8_gemm_reference(
        a_dn_q, a_dn_s, w_dn_q, w_dn_s, w_dn_sum, counts, starts, unsigned=True
    )

    weighted = (dn_out * sorted_weights.unsqueeze(-1)).to(x.dtype)
    combined = torch.zeros((tokens, hidden), device=x.device, dtype=x.dtype)
    combined.index_add_(0, sorted_token_ids, weighted)
    return combined
