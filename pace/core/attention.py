"""GQA and causally pooled QSA/NoPE-MLA, sharing their training/decode weights."""

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import importlib.util
from functools import partial
from inspect import signature
import warnings

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from pace.core.modules import CausalDepthwise3, HeadwiseAttentionGate, RMSNorm, RoPE, _numerically_close, conv_infer

if torch.version.cuda is not None:
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["T", "P", "ROWS", "FROM", "OFFSET", "KSTRIDE"])
    def _pool_scores(
        Q,
        K,
        W,
        S,
        T,
        P,
        H: tl.constexpr,
        D: tl.constexpr,
        ROWS,
        FROM,
        OFFSET,
        KSTRIDE,
        POOL: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
    ):
        b = tl.program_id(2)
        r = tl.program_id(0) * BQ + tl.arange(0, BQ)
        p = tl.program_id(1) * BK + tl.arange(0, BK)
        d = tl.arange(0, BD)
        dst = S + (b * ROWS + r[:, None]) * P + p[None, :]
        mask = (r[:, None] < ROWS) & (p[None, :] < P)
        if (tl.program_id(1) * BK + 1) * POOL <= OFFSET + FROM + (tl.program_id(0) + 1) * BQ:
            keys = tl.load(K + b * KSTRIDE + p[None, :] * D + d[:, None], (p[None, :] < P) & (d[:, None] < D), 0)
            scores = tl.full((BQ, BK), 0.0, tl.float32)
            for h in tl.static_range(H):
                q = tl.load(
                    Q + ((b * T + FROM + r[:, None]) * H + h) * D + d[None, :],
                    (r[:, None] < ROWS) & (d[None, :] < D),
                    0,
                )
                w = tl.load(W + (b * T + FROM + r) * H + h, r < ROWS, 0)
                scores += tl.maximum(tl.dot(q.to(tl.bfloat16), keys.to(tl.bfloat16)) * (D**-0.5), 0.0) * w[:, None]
            visible = (p[None, :] + 1) * POOL <= OFFSET + FROM + r[:, None] + 1
            tl.store(dst, tl.where(visible, scores, -float("inf")), mask)
        else:
            tl.store(dst, -float("inf"), mask)

    @triton.jit(do_not_specialize=["P", "OFFSET", "KS"])
    def _decode_pool_scores(
        Q,
        K,
        W,
        S,
        P,
        OFFSET,
        KS,
        H: tl.constexpr,
        D: tl.constexpr,
        POOL: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
    ):
        tile, b = tl.program_id(0), tl.program_id(1)
        h, d = tl.arange(0, BH), tl.arange(0, BD)
        p = tile * BK + tl.arange(0, BK)
        q = tl.load(Q + (b * H + h[:, None]) * D + d[None, :], (h[:, None] < H) & (d[None, :] < D), 0)
        k = tl.load(K + b * KS + p[None, :] * D + d[:, None], (d[:, None] < D) & (p[None, :] < P), 0)
        w = tl.load(W + b * H + h, h < H, 0)
        logits = tl.dot(q.to(tl.bfloat16), k.to(tl.bfloat16)) * (D**-0.5)
        scores = tl.sum(tl.maximum(logits, 0.0) * w[:, None], 0)
        tl.store(S + b * P + p, tl.where((p + 1) * POOL <= OFFSET + 1, scores, -float("inf")), p < P)

    @triton.jit(do_not_specialize=["P", "G", "FIRST", "ROWS", "T"])
    def _pick_pools(S, IDS, VAL, P, G, FIRST, ROWS, T, N: tl.constexpr, TOP: tl.constexpr, SAVE: tl.constexpr):
        row, b = tl.program_id(0), tl.program_id(1)
        p = tl.arange(0, N)
        s = tl.load(S + (b * ROWS + row) * P + p, p < P, -float("inf"))
        head = tl.arange(0, TOP)
        if N <= 1024:
            # A one-pool prefix needs only the row maximum.
            if TOP == 1:
                cutoff = tl.max(s, 0)
            else:
                top = tl.topk(s, TOP)
                cutoff = tl.max(tl.where(head == G - 1, top, -float("inf")), 0)
            greater = s > cutoff
            equal = (s == cutoff) & (s != -float("inf"))
        else:
            # At 32k context, four histogram passes select the exact cutoff
            # using 256 bins and no 8192-element permutation.
            bits = tl.where(s == 0.0, 0.0, s).to(tl.uint32, bitcast=True)
            key = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000)
            candidates = p < P
            needed = G
            threshold = tl.full((), 0, tl.uint32)
            digits = tl.arange(0, 256)
            for i in tl.range(4, loop_unroll_factor=1):
                shift = 24 - 8 * i
                digit = ((key >> shift) & 255).to(tl.int32)
                hist = tl.histogram(tl.where(candidates, digit, 0), 256, mask=candidates)
                above = tl.cumsum(hist, 0, reverse=True) - hist
                winner = tl.max(tl.where((above < needed) & (above + hist >= needed), digits, -1), 0)
                needed -= tl.sum(tl.where(digits == winner, above, 0), 0)
                candidates = candidates & (digit == winner)
                threshold = threshold | (winner.to(tl.uint32) << shift)
            greater = key > threshold
            equal = (key == threshold) & (s != -float("inf"))
        chosen = greater | (equal & (tl.cumsum(equal.to(tl.int32), 0) <= G - tl.sum(greater.to(tl.int32), 0)))
        rank = tl.cumsum(chosen.to(tl.int32), 0) - 1
        count = tl.sum(chosen.to(tl.int32), 0)
        base = (b * T + FIRST + row) * G
        tl.store(IDS + base + rank, p, chosen)
        tl.store(IDS + base + head, -1, (head >= count) & (head < G))
        if SAVE:
            tl.store(VAL + base + rank, s, chosen)
            tl.store(VAL + base + head, -float("inf"), (head >= count) & (head < G))

    @triton.jit
    def _score_dq(
        Q,
        K,
        W,
        IDS,
        DS,
        DQ,
        DW,
        COEFF,
        T: tl.constexpr,
        P: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        G: tl.constexpr,
        BH: tl.constexpr,
        BD: tl.constexpr,
        BP: tl.constexpr,
    ):
        row = tl.program_id(0)
        h, d = tl.arange(0, BH), tl.arange(0, BD)
        q = tl.load(Q + (row * H + h[:, None]) * D + d[None, :], (h[:, None] < H) & (d[None, :] < D), 0).to(
            tl.bfloat16
        )
        w = tl.load(W + row * H + h, h < H, 0).to(tl.float32)
        dq = tl.full((BH, BD), 0.0, tl.float32)
        dw = tl.full((BH,), 0.0, tl.float32)
        for tile in tl.range(tl.cdiv(G, BP)):
            j = tile * BP + tl.arange(0, BP)
            p = tl.load(IDS + row * G + j, j < G, -1)
            k = tl.load(
                K + ((row // T) * P + p[:, None]) * D + d[None, :], (p[:, None] >= 0) & (d[None, :] < D), 0
            ).to(tl.bfloat16)
            ds = tl.load(DS + row * G + j, (j < G) & (p >= 0), 0).to(tl.float32)
            dot = tl.dot(q, tl.trans(k)) * (D**-0.5)
            dw += tl.sum(tl.maximum(dot, 0.0) * ds[None, :], 1)
            coeff = tl.where(dot > 0.0, w[:, None] * ds[None, :] * (D**-0.5), 0.0).to(tl.bfloat16)
            dq = tl.dot(coeff, k, dq)
            # dK reads these compact coefficients instead of recomputing Q.K and ReLU.
            tl.store(
                COEFF + (row * G + j[:, None]) * H + h[None, :],
                tl.trans(coeff),
                (j[:, None] < G) & (h[None, :] < H),
            )
        tl.store(DQ + (row * H + h[:, None]) * D + d[None, :], dq, (h[:, None] < H) & (d[None, :] < D))
        tl.store(DW + row * H + h, dw, h < H)

    @triton.jit
    def _score_dk(
        Q,
        COEFF,
        ORDER,
        OFFS,
        DK,
        T: tl.constexpr,
        P: tl.constexpr,
        C: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        G: tl.constexpr,
        BD: tl.constexpr,
        BR: tl.constexpr,
    ):
        pool, b = tl.program_id(0), tl.program_id(2)
        d = tl.program_id(1) * BD + tl.arange(0, BD)
        csr = b * C + pool
        lo, hi = tl.load(OFFS + csr), tl.load(OFFS + csr + 1)
        dk = tl.full((BD,), 0.0, tl.float32)
        for tile in tl.range(tl.cdiv((hi - lo) * H, BR)):
            i = tile * BR + tl.arange(0, BR)
            active = i < (hi - lo) * H
            item = tl.load(ORDER + lo + i // H, active, 0)
            row = item // (G + 1)
            slot = item % (G + 1)
            h = i % H
            valid = active & (slot < G)
            coef = tl.load(COEFF + (row * G + slot) * H + h, valid, 0).to(tl.float32)
            q = tl.load(
                Q + (row[:, None] * H + h[:, None]) * D + d[None, :], valid[:, None] & (d[None, :] < D), 0
            ).to(tl.float32)
            dk += tl.sum(coef[:, None] * q, 0)
        tl.store(DK + (b * P + pool) * D + d, dk, d < D)

    @triton.jit
    def _positions(IDS, row, steps, absolute, G, P: tl.constexpr):
        group = tl.load(IDS + row * G + steps // P, steps < G * P, -1)
        tail = steps - G * P
        complete = (absolute + 1) // P
        return tl.where(
            steps < G * P,
            tl.where(group >= 0, group * P + steps % P, -1),
            tl.where(tail < (absolute + 1) % P, complete * P + tail, -1),
        )

    @triton.jit(do_not_specialize=["T", "S", "G", "OFFSET", "KS", "VS"])
    def _indexed_mha_fwd(
        Q,
        K,
        V,
        IDS,
        Y,
        LSE,
        MASS,
        T,
        S,
        H: tl.constexpr,
        D: tl.constexpr,
        G,
        P: tl.constexpr,
        OFFSET,
        KS,
        VS,
        SCALE: tl.constexpr,
        TEACH: tl.constexpr,
        BH: tl.constexpr,
        BS: tl.constexpr,
    ):
        # Each head owns distinct K/V. A CTA shares the sparse IDs across
        # adjacent real heads and loads their consecutive D-channel segments.
        row, group = tl.program_id(0), tl.program_id(1)
        b, absolute = row // T, OFFSET + row % T
        head = group * BH + tl.arange(0, BH)
        channel = tl.arange(0, BH * D)
        q = tl.load(Q + (row * H + group * BH) * D + channel).to(tl.float32)
        maximum = tl.full((BH,), -float("inf"), tl.float32)
        normalizer = tl.full((BH,), 0.0, tl.float32)
        out = tl.full((BH, D), 0.0, tl.float32)
        for tile in tl.range(tl.cdiv(G * P + (absolute + 1) % P, BS)):
            steps = tile * BS + tl.arange(0, BS)
            idx = _positions(IDS, row, steps, absolute, G, P)
            live = (idx >= 0) & (idx < S) & (idx <= absolute)
            addr = (idx[:, None] * H + group * BH) * D + channel[None, :]
            key = tl.load(K + b * KS + addr, live[:, None], 0).to(tl.float32)
            scores = tl.sum(tl.reshape(key * q[None, :], (BS, BH, D)), 2) * SCALE
            scores = tl.where(live[:, None], scores, -float("inf"))
            updated = tl.maximum(maximum, tl.max(scores, 0))
            # The first tiles can contain only -1 padding before a visible tail.
            pivot = tl.where(updated == -float("inf"), 0.0, updated)
            prob = tl.exp(scores - pivot[None, :])
            alpha = tl.exp(maximum - pivot)
            value = tl.load(V + b * VS + addr, live[:, None], 0).to(tl.float32)
            weighted = prob.to(tl.bfloat16).to(tl.float32)[:, :, None] * tl.reshape(value, (BS, BH, D))
            out = alpha[:, None] * out + tl.sum(weighted, 0)
            normalizer = alpha * normalizer + tl.sum(prob, 0)
            if TEACH:
                slots = tile * (BS // P) + tl.arange(0, BS // P)
                pooled = tl.sum(tl.reshape(prob, (BS // P, P, BH)), 1)
                log_mass = tl.where(
                    pooled > 0.0, tl.log(tl.where(pooled > 0.0, pooled, 1.0)) + pivot[None, :], -float("inf")
                )
                tl.store(MASS + (row * H + head[None, :]) * G + slots[:, None], log_mass, slots[:, None] < G)
            maximum = updated
        tl.store(Y + (row * H + group * BH) * D + channel, tl.reshape(out / normalizer[:, None], (BH * D,)))
        tl.store(LSE + row * H + head, maximum + tl.log(normalizer))

    @triton.jit(do_not_specialize=["T", "S", "G", "OFFSET", "KS", "VS"])
    def _indexed_mha_dq(
        Q,
        K,
        V,
        IDS,
        DY,
        DOT,
        LSE,
        DQ,
        T,
        S,
        H: tl.constexpr,
        D: tl.constexpr,
        G,
        P: tl.constexpr,
        OFFSET,
        KS,
        VS,
        SCALE: tl.constexpr,
        BH: tl.constexpr,
        BS: tl.constexpr,
    ):
        row, group = tl.program_id(0), tl.program_id(1)
        b, absolute = row // T, OFFSET + row % T
        head = group * BH + tl.arange(0, BH)
        channel = tl.arange(0, BH * D)
        base = (row * H + group * BH) * D + channel
        q = tl.load(Q + base).to(tl.float32)
        dy = tl.load(DY + base).to(tl.float32)
        lse = tl.load(LSE + row * H + head)
        delta = tl.load(DOT + row * H + head)
        dq = tl.full((BH, D), 0.0, tl.float32)
        for tile in tl.range(tl.cdiv(G * P + (absolute + 1) % P, BS)):
            steps = tile * BS + tl.arange(0, BS)
            idx = _positions(IDS, row, steps, absolute, G, P)
            live = (idx >= 0) & (idx < S) & (idx <= absolute)
            addr = (idx[:, None] * H + group * BH) * D + channel[None, :]
            key = tl.load(K + b * KS + addr, live[:, None], 0).to(tl.float32)
            scores = tl.sum(tl.reshape(key * q[None, :], (BS, BH, D)), 2) * SCALE
            prob = tl.where(live[:, None], tl.exp(scores - lse[None, :]), 0.0)
            value = tl.load(V + b * VS + addr, live[:, None], 0).to(tl.float32)
            dp = tl.sum(tl.reshape(value * dy[None, :], (BS, BH, D)), 2)
            ds = (prob * (dp - delta[None, :]) * SCALE).to(tl.bfloat16).to(tl.float32)
            dq += tl.sum(ds[:, :, None] * tl.reshape(key, (BS, BH, D)), 0)
        tl.store(DQ + base, tl.reshape(dq, (BH * D,)))

    @triton.jit(do_not_specialize=["T", "S", "G", "OFFSET", "KS", "VS"])
    def _indexed_fwd(
        Q,
        K,
        V,
        IDS,
        Y,
        LSE,
        MASS,
        T,
        S,
        H: tl.constexpr,
        HK: tl.constexpr,
        D: tl.constexpr,
        DV: tl.constexpr,
        G,
        P: tl.constexpr,
        OFFSET,
        KS,
        VS,
        SCALE: tl.constexpr,
        TEACH: tl.constexpr,
        BD: tl.constexpr,
        BV: tl.constexpr,
        BS: tl.constexpr,
        BH: tl.constexpr,
    ):
        row, hk = tl.program_id(0), tl.program_id(1)
        b = row // T
        if LSE is None:
            b = b.to(tl.int64)
        reps: tl.constexpr = H // HK
        lane = tl.arange(0, BH)
        h = hk * reps + lane
        d, v = tl.arange(0, BD), tl.arange(0, BV)
        q = tl.load(Q + (row * H + h[:, None]) * D + d[None, :], (lane[:, None] < reps) & (d[None, :] < D), 0).to(
            tl.bfloat16
        )
        m = tl.full((BH,), -1.0e30, tl.float32)
        z = tl.full((BH,), 0.0, tl.float32)
        acc = tl.full((BH, BV), 0.0, tl.float32)
        # Selected slots are ordered, with invalid slots last; the partial tail lives at G*P.
        for tile in tl.range(tl.cdiv(G * P + P - 1, BS)):
            steps = tile * BS + tl.arange(0, BS)
            idx = _positions(IDS, row, steps, OFFSET + row % T, G, P)
            valid = (idx >= 0) & (idx < S) & (idx <= OFFSET + row % T)
            k = tl.load(
                K + b * KS + (idx[:, None] * HK + hk) * D + d[None, :], valid[:, None] & (d[None, :] < D), 0
            ).to(tl.bfloat16)
            value = tl.load(
                V + b * VS + (idx[:, None] * HK + hk) * DV + v[None, :], valid[:, None] & (v[None, :] < DV), 0
            ).to(tl.bfloat16)
            scores = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
            m1 = tl.maximum(m, tl.max(scores, 1))
            prob = tl.exp(scores - m1[:, None])
            alpha = tl.exp(m - m1)
            acc = tl.dot(prob.to(tl.bfloat16), value, alpha[:, None] * acc)
            z = z * alpha + tl.sum(prob, 1)
            if TEACH:
                slots = tile * (BS // P) + tl.arange(0, BS // P)
                totals = tl.sum(tl.reshape(prob, (BH, BS // P, P)), 2)
                # Padding groups have no teacher mass.
                lm = tl.where(
                    totals > 0.0, tl.log(tl.where(totals > 0.0, totals, 1.0)) + m1[:, None], -float("inf")
                )
                tl.store(
                    MASS + (row * H + h[:, None]) * G + slots[None, :],
                    lm,
                    (lane[:, None] < reps) & (slots[None, :] < G),
                )
            m = m1
        tl.store(
            Y + (row * H + h[:, None]) * DV + v[None, :],
            acc / z[:, None],
            (lane[:, None] < reps) & (v[None, :] < DV),
        )
        if LSE is not None:
            tl.store(LSE + row * H + h, tl.log(z) + m, lane < reps)

    @triton.jit
    def _load_indexed_bf16(base, rows, valid, BS: tl.constexpr, D: tl.constexpr):
        # Four BF16 channels per 8-byte load allow masked cp.async on Hopper.
        # Unpack low to high in CUDA memory order.
        lanes = tl.arange(0, D // 4)
        vectors = tl.load(base.to(tl.pointer_type(tl.uint64)) + rows[:, None] * (D // 4) + lanes[None, :],
                          valid[:, None], 0)
        words = tl.reshape(tl.join(vectors.to(tl.uint32), (vectors >> 32).to(tl.uint32)), (BS, D // 2))
        lo = words.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        hi = (words >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        return tl.reshape(tl.join(lo, hi), (BS, D))

    @triton.jit(do_not_specialize=["T", "S", "G", "OFFSET", "KS", "VS"])
    def _indexed_mha_infer_fwd(Q, K, V, IDS, Y, T, S, G, OFFSET, KS, VS,
                               H: tl.constexpr, D: tl.constexpr, P: tl.constexpr,
                               SCALE: tl.constexpr, BS: tl.constexpr):
        row, head = tl.program_id(0), tl.program_id(1)
        batch = (row // T).to(tl.int64)
        # The static BTHD cache and contiguous uncached K/V both have a whole-head batch stride.
        k_base = K + batch * tl.multiple_of(KS, D)
        v_base = V + batch * tl.multiple_of(VS, D)
        absolute = OFFSET + row % T
        d = tl.arange(0, D)
        row_head = (row.to(tl.int64) * H + head) * D
        q = tl.load(Q + row_head + d).to(tl.float32)
        m = tl.full((), -1.0e30, tl.float32)
        z = tl.full((), 0.0, tl.float32)
        acc = tl.full((D,), 0.0, tl.float32)
        for tile in tl.range(tl.cdiv(G * P + P - 1, BS), num_stages=3):
            steps = tile * BS + tl.arange(0, BS)
            idx = _positions(IDS, row, steps, absolute, G, P)
            valid = (idx >= 0) & (idx < S) & (idx <= absolute)
            rows = idx * H + head
            k = _load_indexed_bf16(k_base, rows, valid, BS, D)
            scores = tl.sum(k.to(tl.float32) * q[None, :], 1) * SCALE
            scores = tl.where(valid, scores, -float("inf"))
            next_max = tl.maximum(m, tl.max(scores, 0))
            prob = tl.exp(scores - next_max)
            alpha = tl.exp(m - next_max)
            v = _load_indexed_bf16(v_base, rows, valid, BS, D)
            acc = acc * alpha + tl.sum(prob[:, None] * v.to(tl.float32), 0)
            z = z * alpha + tl.sum(prob, 0)
            m = next_max
        tl.store(Y + row_head + d, acc / z)

    @triton.jit
    def _decode_pool_scores_static(Q, K, W, S, POS, PCAP, KS, H: tl.constexpr,
                                   D: tl.constexpr, P: tl.constexpr, BH: tl.constexpr,
                                   BK: tl.constexpr, BD: tl.constexpr):
        absolute = tl.load(POS)
        first = tl.program_id(0) * BK
        if first < (absolute + 1) // P:
            _decode_pool_scores(Q, K, W, S, PCAP, absolute, KS, H, D, P, BH, BK, BD)
        else:
            idx = first + tl.arange(0, BK)
            tl.store(S + tl.program_id(1) * PCAP + idx, -float("inf"), idx < PCAP)

    @triton.jit
    def _pick_pools_static(S, IDS, PCAP, GCAP, N: tl.constexpr, TOP: tl.constexpr):
        # Non-visible pool scores are -inf, so _pick_pools fills unoccupied
        # slots with -1, including when no pool is complete.
        _pick_pools(S, IDS, None, PCAP, GCAP, 0, 1, 1, N, TOP, False)

    @triton.jit
    def _indexed_decode(Q, K, V, IDS, Y, POS, GCAP, KS, VS, H: tl.constexpr,
                        HK: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
                        P: tl.constexpr, SCALE: tl.constexpr, BD: tl.constexpr,
                        BV: tl.constexpr, BH: tl.constexpr):
        absolute = tl.load(POS)
        g = tl.minimum(GCAP, (absolute + 1) // P)
        # _positions puts the partial tail directly after g * P logical slots.
        # Adjust the row pointer to account for the physical GCAP row stride.
        ids = IDS + tl.program_id(0) * (GCAP - g)
        _indexed_fwd(Q, K, V, ids, Y, None, None, 1, absolute + 1, H, HK,
                     D, DV, g, P, absolute, KS.to(tl.int64), VS.to(tl.int64),
                     SCALE, False, BD, BV, 64, BH)

    @triton.jit
    def _flashdec_partial(Q, K, V, POS, Stats, Acc, CAP, H: tl.constexpr,
                          HK: tl.constexpr, D: tl.constexpr, BK: tl.constexpr,
                          BD: tl.constexpr, BH: tl.constexpr):
        split, hk, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        reps: tl.constexpr = H // HK
        h = hk * reps + tl.arange(0, BH)
        heads = tl.arange(0, BH) < reps
        d = tl.arange(0, BD)
        p = split * BK + tl.arange(0, BK)
        length = tl.load(POS) + 1
        splits = tl.cdiv(CAP, BK)
        dst = (b * H + h) * splits + split
        if split * BK < length:
            q = tl.load(Q + (b * H + h[:, None]) * D + d[None, :],
                        heads[:, None] & (d[None, :] < D), 0)
            address = ((b.to(tl.int64) * CAP + p[:, None]) * HK + hk) * D + d[None, :]
            valid = (p[:, None] < length) & (d[None, :] < D)
            k = tl.load(K + address, valid, 0)
            v = tl.load(V + address, valid, 0)
            logits = tl.dot(q, tl.trans(k)) * (D ** -0.5)
            logits = tl.where(p[None, :] < length, logits, -float("inf"))
            maximum = tl.max(logits, 1)
            probs = tl.exp(logits - maximum[:, None])
            den = tl.sum(probs, 1)
            out = tl.dot(probs.to(tl.bfloat16), v)
        else:
            maximum = tl.full((BH,), -float("inf"), tl.float32)
            den = tl.full((BH,), 0.0, tl.float32)
            out = tl.full((BH, BD), 0.0, tl.float32)
        tl.store(Stats + dst * 2, maximum, heads)
        tl.store(Stats + dst * 2 + 1, den, heads)
        tl.store(Acc + dst[:, None] * D + d[None, :], out, heads[:, None] & (d[None, :] < D))

    @triton.jit
    def _flashdec_merge(Stats, Acc, Y, SPLITS, D: tl.constexpr, BP: tl.constexpr, BD: tl.constexpr):
        bh = tl.program_id(0)
        part = tl.arange(0, BP)
        d = tl.program_id(1) * BD + tl.arange(0, BD)
        idx = bh * SPLITS + part
        maxima = tl.load(Stats + idx * 2, part < SPLITS, -float("inf"))
        scale = tl.exp(maxima - tl.max(maxima, 0))
        den = tl.sum(scale * tl.load(Stats + idx * 2 + 1, part < SPLITS, 0), 0)
        acc = tl.load(Acc + idx[:, None] * D + d[None, :], (part[:, None] < SPLITS) & (d[None, :] < D), 0)
        tl.store(Y + bh * D + d, tl.sum(scale[:, None] * acc, 0) / den, d < D)


    @triton.jit
    def _indexed_dq(
        Q,
        K,
        V,
        IDS,
        DY,
        DOT,
        LSE,
        DQ,
        T: tl.constexpr,
        S: tl.constexpr,
        H: tl.constexpr,
        HK: tl.constexpr,
        D: tl.constexpr,
        DV: tl.constexpr,
        G: tl.constexpr,
        P: tl.constexpr,
        OFFSET,
        KS,
        VS,
        SCALE: tl.constexpr,
        BD: tl.constexpr,
        BV: tl.constexpr,
        BS: tl.constexpr,
        BH: tl.constexpr,
    ):
        row, hk = tl.program_id(0), tl.program_id(1)
        b = row // T
        reps: tl.constexpr = H // HK
        lane = tl.arange(0, BH)
        h = hk * reps + lane
        d, v = tl.arange(0, BD), tl.arange(0, BV)
        q = tl.load(Q + (row * H + h[:, None]) * D + d[None, :], (lane[:, None] < reps) & (d[None, :] < D), 0).to(
            tl.bfloat16
        )
        dy = tl.load(
            DY + (row * H + h[:, None]) * DV + v[None, :], (lane[:, None] < reps) & (v[None, :] < DV), 0
        ).to(tl.bfloat16)
        lse = tl.load(LSE + row * H + h, lane < reps, 0.0)
        delta = tl.load(DOT + row * H + h, lane < reps, 0.0)
        dq = tl.full((BH, BD), 0.0, tl.float32)
        for tile in tl.range(tl.cdiv(G * P + P - 1, BS)):
            steps = tile * BS + tl.arange(0, BS)
            idx = _positions(IDS, row, steps, OFFSET + row % T, G, P)
            valid = (idx >= 0) & (idx < S) & (idx <= OFFSET + row % T)
            k = tl.load(
                K + b * KS + (idx[:, None] * HK + hk) * D + d[None, :], valid[:, None] & (d[None, :] < D), 0
            ).to(tl.bfloat16)
            value = tl.load(
                V + b * VS + (idx[:, None] * HK + hk) * DV + v[None, :], valid[:, None] & (v[None, :] < DV), 0
            ).to(tl.bfloat16)
            prob = tl.where(valid[None, :], tl.exp(tl.dot(q, tl.trans(k)) * SCALE - lse[:, None]), 0.0)
            ds = prob * (tl.dot(dy, tl.trans(value)) - delta[:, None]) * SCALE
            dq = tl.dot(ds.to(tl.bfloat16), k, dq)
        tl.store(DQ + (row * H + h[:, None]) * D + d[None, :], dq, (lane[:, None] < reps) & (d[None, :] < D))

    @triton.jit
    def _indexed_dkv(
        Q,
        K,
        V,
        DY,
        DOT,
        LSE,
        ORDER,
        OFFS,
        DK,
        DVAL,
        T: tl.constexpr,
        S: tl.constexpr,
        H: tl.constexpr,
        HK: tl.constexpr,
        D: tl.constexpr,
        DV: tl.constexpr,
        G: tl.constexpr,
        P: tl.constexpr,
        OFFSET,
        KS,
        VS,
        SCALE: tl.constexpr,
        BD: tl.constexpr,
        BV: tl.constexpr,
        BR: tl.constexpr,
        BP: tl.constexpr,
    ):
        group, hk, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        key = group * P + tl.arange(0, BP)
        valid_key = (tl.arange(0, BP) < P) & (key < S)
        csr = b * tl.cdiv(S, P) + group
        d, v = tl.arange(0, BD), tl.arange(0, BV)
        k = tl.load(
            K + b * KS + (key[:, None] * HK + hk) * D + d[None, :], valid_key[:, None] & (d[None, :] < D), 0
        ).to(tl.bfloat16)
        val = tl.load(
            V + b * VS + (key[:, None] * HK + hk) * DV + v[None, :], valid_key[:, None] & (v[None, :] < DV), 0
        ).to(tl.bfloat16)
        lo, hi = tl.load(OFFS + csr), tl.load(OFFS + csr + 1)
        dk = tl.full((BP, BD), 0.0, tl.float32)
        dv = tl.full((BP, BV), 0.0, tl.float32)
        reps: tl.constexpr = H // HK
        for tile in tl.range(tl.cdiv((hi - lo) * reps, BR)):
            i = tile * BR + tl.arange(0, BR)
            active = i < (hi - lo) * reps
            item = tl.load(ORDER + lo + i // reps, active, 0)
            row = item // (G + 1)
            h = hk * reps + i % reps
            q = tl.load(
                Q + (row[:, None] * H + h[:, None]) * D + d[None, :], active[:, None] & (d[None, :] < D), 0
            ).to(tl.bfloat16)
            dy = tl.load(
                DY + (row[:, None] * H + h[:, None]) * DV + v[None, :], active[:, None] & (v[None, :] < DV), 0
            ).to(tl.bfloat16)
            lse = tl.load(LSE + row * H + h, active, 0)
            delta = tl.load(DOT + row * H + h, active, 0)
            visible = valid_key[:, None] & active[None, :] & (key[:, None] <= OFFSET + row[None, :] % T)
            prob = tl.where(visible, tl.exp(tl.dot(k, tl.trans(q)) * SCALE - lse[None, :]), 0.0)
            ds = prob * (tl.dot(val, tl.trans(dy)) - delta[None, :]) * SCALE
            dk = tl.dot(ds.to(tl.bfloat16), q, dk)
            dv = tl.dot(prob.to(tl.bfloat16), dy, dv)
        tl.store(
            DK + ((b * S + key[:, None]) * HK + hk) * D + d[None, :], dk, valid_key[:, None] & (d[None, :] < D)
        )
        tl.store(
            DVAL + ((b * S + key[:, None]) * HK + hk) * DV + v[None, :], dv, valid_key[:, None] & (v[None, :] < DV)
        )

    @triton.jit
    def _edge_pool(IDS, edge, b, T: tl.constexpr, G: tl.constexpr, OFFSET, P: tl.constexpr):
        row, slot = edge // (G + 1), edge % (G + 1)
        selected = tl.load(IDS + (b * T + row) * G + slot, (row < T) & (slot < G), -1)
        end = OFFSET + row + 1
        return tl.where((row < T) & (slot == G) & (end % P != 0), end // P, selected)

    @triton.jit
    def _csr_hist(
        IDS,
        COUNTS,
        T: tl.constexpr,
        G: tl.constexpr,
        C: tl.constexpr,
        OFFSET,
        P: tl.constexpr,
        NT: tl.constexpr,
        BINS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile, b = tl.program_id(0), tl.program_id(1)
        edge = tile * BLOCK + tl.arange(0, BLOCK)
        pid = _edge_pool(IDS, edge, b, T, G, OFFSET, P)
        valid = (pid >= 0) & (pid < C)
        hist = tl.histogram(tl.where(valid, pid, 0), BINS, mask=valid)
        p = tl.arange(0, BINS)
        tl.store(COUNTS + (b * NT + tile) * C + p, hist, p < C)

    @triton.jit
    def _csr_pack(
        IDS,
        ENDS,
        OFFS,
        ORDER,
        T: tl.constexpr,
        G: tl.constexpr,
        C: tl.constexpr,
        OFFSET,
        P: tl.constexpr,
        NT: tl.constexpr,
        BINS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile, b = tl.program_id(0), tl.program_id(1)
        lane = tl.arange(0, BLOCK)
        edge = tile * BLOCK + lane
        pid = _edge_pool(IDS, edge, b, T, G, OFFSET, P)
        # The low bits give every edge its original rank; no 64-bit permutations.
        packed = tl.sort(tl.where((pid >= 0) & (pid < C), pid, C) * BLOCK + lane, descending=False)
        group, source = packed // BLOCK, packed % BLOCK
        bins = tl.arange(0, BINS)
        end = tl.load(ENDS + (b * NT + tile) * C + bins, bins < C, 0)
        before = tl.load(ENDS + (b * NT + tile - 1) * C + bins, (tile > 0) & (bins < C), 0)
        counts = end - before
        local = tl.cumsum(counts, 0) - counts
        global_start = tl.load(OFFS + b * C + bins, bins < C, 0) + before
        shift = tl.gather(global_start - local, tl.minimum(group, C - 1), 0)
        tl.store(ORDER + lane + shift, (b * T * (G + 1) + tile * BLOCK + source).to(tl.int32), group < C)

    @triton.jit
    def _teacher_pools(MASS, LSE, OUT, H: tl.constexpr, G: tl.constexpr, BH: tl.constexpr, BG: tl.constexpr):
        row = tl.program_id(0)
        h = tl.arange(0, BH)
        g = tl.program_id(1) * BG + tl.arange(0, BG)
        log_mass = tl.load(
            MASS + (row * H + h[:, None]) * G + g[None, :], (h[:, None] < H) & (g[None, :] < G), -float("inf")
        )
        lse = tl.load(LSE + row * H + h, h < H, 0)
        tl.store(OUT + row * G + g, tl.sum(tl.exp(log_mass - lse[:, None]), 0), g < G)

    @triton.jit
    def _row_dot(X, Y, OUT, D: tl.constexpr, BD: tl.constexpr):
        r = tl.program_id(0)
        d = tl.arange(0, BD)
        x = tl.load(X + r * D + d, d < D, 0).to(tl.float32)
        y = tl.load(Y + r * D + d, d < D, 0).to(tl.float32)
        tl.store(OUT + r, tl.sum(x * y, 0))


def _inverse_pools(ids, count, offset, pool):
    """Stable, shared int32 CSR for selected pools plus each query's visible tail."""
    b, t, g = ids.shape
    block = 1024
    tiles = triton.cdiv(t * (g + 1), block)
    bins = triton.next_power_of_2(count)
    counts = ids.new_empty((b, tiles, count))
    _csr_hist[(tiles, b)](ids, counts, t, g, count, offset, pool, tiles, bins, block)
    ends = counts.cumsum(1, dtype=torch.int32)
    offs = F.pad(ends[:, -1, :].reshape(-1).cumsum(0, dtype=torch.int32), (1, 0))
    order = ids.new_empty((b * t * (g + 1),))
    _csr_pack[(tiles, b)](ids, ends, offs, order, t, g, count, offset, pool, tiles, bins, block)
    return order, offs


class _WinnerScores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, weights, ids, scores, order, offs):
        ctx.save_for_backward(q, k, weights, ids, order, offs)
        return scores.view_as(scores)

    @staticmethod
    def backward(ctx, derivative):
        q, k, w, ids, order, offs = ctx.saved_tensors
        b, t, h, d = q.shape
        p, g = k.size(1), ids.size(-1)
        csr_count = (offs.numel() - 1) // b
        dq, dk, dw = torch.empty_like(q), torch.empty_like(k), torch.empty_like(w)
        ds = derivative.contiguous()
        bh = max(16, triton.next_power_of_2(h))
        bd = max(16, triton.next_power_of_2(d))
        coeff = torch.empty((b, t, g, h), device=q.device, dtype=torch.bfloat16)
        _score_dq[(b * t,)](q, k, w, ids, ds, dq, dw, coeff, t, p, h, d, g, bh, bd, 64)
        _score_dk[(p, triton.cdiv(d, 64), b)](q, coeff, order, offs, dk, t, p, csr_count, h, d, g, 64, 64)
        return dq, dk, dw, None, None, None, None


class _IndexedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ids, offset, pool, scale, teacher, inverse=None):
        b, t, h, d = q.shape
        _, s, hk, dv = v.shape
        g = ids.size(-1)
        y = q.new_empty(b, t, h, dv)
        lse = torch.empty((b, t, h), device=q.device, dtype=torch.float32)
        mass = lse.new_empty((b, t, h, g) if teacher else (0,))
        bh = max(16, triton.next_power_of_2(h // hk))
        bd, bv = max(16, triton.next_power_of_2(d)), max(16, triton.next_power_of_2(dv))
        ctx.native_mha = False
        if ctx.native_mha:
            _indexed_mha_fwd[(b * t, h // 2)](
                q,
                k,
                v,
                ids,
                y,
                lse,
                mass,
                t,
                s,
                h,
                d,
                g,
                pool,
                offset,
                k.stride(0),
                v.stride(0),
                scale,
                teacher,
                2,
                8,
                num_warps=8,
                num_stages=1,
            )
        else:
            _indexed_fwd[(b * t, hk)](
                q,
                k,
                v,
                ids,
                y,
                lse,
                mass,
                t,
                s,
                h,
                hk,
                d,
                dv,
                g,
                pool,
                offset,
                k.stride(0),
                v.stride(0),
                scale,
                teacher,
                bd,
                bv,
                64,
                bh,
            )
        if teacher:
            pooled = lse.new_empty(b, t, g)
            _teacher_pools[(b * t, triton.cdiv(g, 64))](mass, lse, pooled, h, g, triton.next_power_of_2(h), 64)
            mass = pooled
        ctx.mark_non_differentiable(mass)
        ctx.save_for_backward(q, k, v, ids, y, lse, *(inverse if inverse is not None else ()))
        ctx.params = (offset, pool, scale)
        return y, mass

    @staticmethod
    def backward(ctx, dy, unused_mass):
        q, k, v, ids, y, lse, *inverse = ctx.saved_tensors
        offset, pool, scale = ctx.params
        b, t, h, d = q.shape
        _, s, hk, dv = v.shape
        g = ids.size(-1)
        dy = dy.contiguous()
        delta = torch.empty_like(lse)
        _row_dot[(b * t * h,)](dy, y, delta, dv, triton.next_power_of_2(dv))
        order, offs = inverse if inverse else _inverse_pools(ids, triton.cdiv(s, pool), offset, pool)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k, memory_format=torch.contiguous_format)
        dval = torch.empty_like(v, memory_format=torch.contiguous_format)
        bh = max(16, triton.next_power_of_2(h // hk))
        bd, bv = max(16, triton.next_power_of_2(d)), max(16, triton.next_power_of_2(dv))
        if ctx.native_mha:
            _indexed_mha_dq[(b * t, h // 2)](
                q,
                k,
                v,
                ids,
                dy,
                delta,
                lse,
                dq,
                t,
                s,
                h,
                d,
                g,
                pool,
                offset,
                k.stride(0),
                v.stride(0),
                scale,
                2,
                8,
                num_warps=8,
                num_stages=1,
            )
        else:
            _indexed_dq[(b * t, hk)](
                q,
                k,
                v,
                ids,
                dy,
                delta,
                lse,
                dq,
                t,
                s,
                h,
                hk,
                d,
                dv,
                g,
                pool,
                offset,
                k.stride(0),
                v.stride(0),
                scale,
                bd,
                bv,
                64,
                bh,
            )
        _indexed_dkv[(triton.cdiv(s, pool), hk, b)](
            q,
            k,
            v,
            dy,
            delta,
            lse,
            order,
            offs,
            dk,
            dval,
            t,
            s,
            h,
            hk,
            d,
            dv,
            g,
            pool,
            offset,
            k.stride(0),
            v.stride(0),
            scale,
            bd,
            bv,
            32,
            max(16, triton.next_power_of_2(pool)),
        )
        return (dq, dk, dval) + (None,) * (len(ctx.needs_input_grad) - 3)


def _append(cache, name, offset, x):
    """Append new rows into reserved storage and return a visible-prefix view."""
    end = offset + x.size(1)
    if cache is None:
        return x.contiguous()
    old = cache.get(name)
    if old is None or end > old.size(1):
        capacity = max(16, 1 << (max(end, 1) - 1).bit_length())
        new = x.new_empty(x.size(0), capacity, *x.shape[2:])
        if offset:
            new[:, :offset].copy_(old[:, :offset])
        cache[name] = new
    cache[name][:, offset:end].copy_(x)
    return cache[name][:, :end]


def _select_pools(q, k, weights, offset, pool, budget, return_scores=True):
    b, t, h, d = q.shape
    p = k.size(1)
    g = min(budget // pool, p)
    ids = torch.empty((b, t, g), device=q.device, dtype=torch.int32)
    scores = torch.empty((b, t, g) if return_scores else (0,), device=q.device, dtype=torch.float32)
    if g == 0:
        return ids, scores
    if q.is_cuda:
        # Only a query tile's FP32 score matrix is live, capped at 32 MiB for production shapes.
        rows = min(t, max(32, 8_388_608 // (b * p)))
        bd = max(16, triton.next_power_of_2(d))
        for first in range(0, t, rows):
            n = min(rows, t - first)
            logits = torch.empty((b, n, p), device=q.device, dtype=torch.float32)
            if t == 1:
                _decode_pool_scores[(triton.cdiv(p, 64), b)](
                    q,
                    k,
                    weights,
                    logits,
                    p,
                    offset,
                    k.stride(0),
                    h,
                    d,
                    pool,
                    max(16, triton.next_power_of_2(h)),
                    64,
                    bd,
                )
            else:
                _pool_scores[(triton.cdiv(n, 32), triton.cdiv(p, 64), b)](
                    q, k, weights, logits, t, p, h, d, n, first, offset, k.stride(0), pool, 32, 64, bd
                )
            _pick_pools[(n, b)](
                logits,
                ids,
                scores,
                p,
                g,
                first,
                n,
                t,
                triton.next_power_of_2(p),
                triton.next_power_of_2(g),
                return_scores,
            )
    else:
        rows = min(t, max(1, 2_097_152 // (b * p * h)))
        ends = torch.arange(1, p + 1, device=q.device) * pool
        with torch.no_grad():
            for i in range(0, t, rows):
                n = min(rows, t - i)
                head_scores = torch.einsum("bqhd,bpd->bqhp", q[:, i : i + n].float(), k.float())
                logits = (F.relu(head_scores * d**-0.5) * weights[:, i : i + n, :, None]).sum(2)
                seen = torch.arange(i + offset + 1, i + offset + n + 1, device=q.device)
                logits.masked_fill_(ends[None, :] > seen[:, None], -torch.inf)
                ix = logits.argsort(dim=-1, descending=True, stable=True)[..., :g]
                valid = logits.gather(-1, ix).isfinite()
                ix = ix.masked_fill(~valid, p).sort(dim=-1).values
                valid = ix < p
                ids[:, i : i + n] = ix.masked_fill(~valid, -1).int()
                if return_scores:
                    scores[:, i : i + n] = logits.gather(-1, ix.clamp_max(p - 1)).masked_fill(~valid, -torch.inf)
    return ids, scores


def _indexed_reference(q, k, v, idx, offset, pool, scale, teacher):
    b, t, h, d = q.shape
    hk, dv = v.shape[-2:]
    g = idx.size(-1)
    width = g * pool + pool - 1
    tile = min(t, max(1, 2_097_152 // (b * width * hk * (d + dv))))
    result, masses = [], []
    batch = torch.arange(b, device=q.device)[:, None, None]
    lane = torch.arange(pool, device=q.device)
    for first in range(0, t, tile):
        n = min(tile, t - first)
        blocks = idx[:, first : first + n].long()
        ids = (blocks[..., None] * pool + lane).flatten(-2)
        seen = torch.arange(offset + first + 1, offset + first + n + 1, device=q.device)
        tail = (seen // pool * pool)[:, None] + lane[:-1]
        tail = torch.where(tail < seen[:, None], tail, -1)
        ids = torch.cat((ids, tail.expand(b, -1, -1)), -1)
        selected = ids.clamp_min(0)
        keys, vals = k[batch, selected].float(), v[batch, selected].float()
        qs = q[:, first : first + n].reshape(b, n, hk, h // hk, d)
        dots = torch.einsum("bqhrd,bqkhd->bqhrk", qs.float(), keys) * scale
        probs = dots.masked_fill((ids < 0)[:, :, None, None, :], -torch.inf).softmax(-1)
        out = torch.einsum("bqhrk,bqkhd->bqhrd", probs, vals)
        result.append(out.reshape(b, n, h, dv).to(q.dtype))
        if teacher:
            masses.append(probs.detach()[..., : g * pool].reshape(b, n, h, g, pool).sum((2, 4)))
    return torch.cat(result, 1), torch.cat(masses, 1) if teacher else q.new_empty(0)


class CausalAttention(nn.Module):
    def __init__(
        self,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        *,
        kind="gqa",
        qk_norm=False,
        output_gate=False,
        rotary_fraction=1.0,
        rope_theta=10000.0,
        fope=False,
        core=False,
        q_rank=384,
        kv_rank=192,
        index_heads=4,
        index_dim=128,
        index_budget=512,
        pool_size=4,
        eps=1e-6,
    ):
        super().__init__()
        self.heads, self.kv_heads, self.dim = q_heads, kv_heads, head_dim
        self.kind, self.core, self.gated = kind, core, output_gate
        self.qk_norm = qk_norm or core
        self.index_heads, self.index_dim = index_heads, index_dim
        self.pool, self.budget = pool_size, index_budget
        wq, wk = q_heads * head_dim, kv_heads * head_dim
        self.fa3 = None
        self.sdp_backend = None
        self.sdp_shape = None
        self._infer_fa3 = None
        self._infer_plans = {}
        self._infer_report = {}
        if kind == "mla":
            self.q_a = nn.Linear(hidden, q_rank, bias=False)
            self.q_a_norm = RMSNorm(q_rank, eps)
            self.q_b = nn.Linear(q_rank, wq, bias=False)
            self.kv_a = nn.Linear(hidden, kv_rank, bias=False)
            self.kv_a_norm = RMSNorm(kv_rank, eps)
            self.kv_b = nn.Linear(kv_rank, 2 * wk, bias=False)
        else:
            self.qkv = nn.Linear(hidden, (2 if output_gate else 1) * wq + 2 * wk, bias=False)
            self.rope = RoPE(head_dim, rotary_fraction, rope_theta, kv_heads if fope else 0)
        if self.qk_norm:
            self.qnorm, self.knorm = RMSNorm(head_dim, eps), RMSNorm(head_dim, eps)
        self.out = nn.Linear(wq, hidden, bias=False)
        if core:
            self.conv = CausalDepthwise3(wq + 2 * wk)
            self.value_gate = nn.Linear(hidden, kv_heads, bias=False)
            if not output_gate:
                self.head_gate = HeadwiseAttentionGate(hidden, q_heads)
        if kind == "qsa":
            self.index_qk = nn.Linear(hidden, (index_heads + 1) * index_dim, bias=False)
            self.iqnorm, self.iknorm = RMSNorm(index_dim, eps), RMSNorm(index_dim, eps)
            self.index_rope = RoPE(index_dim, rotary_fraction, rope_theta)
        if kind == "mla":
            self.index_q = nn.Linear(q_rank, index_heads * index_dim, bias=False)
            self.index_k = nn.Linear(hidden, index_dim, bias=False)
            self.iknorm = nn.LayerNorm(index_dim, eps=eps)
            self.index_gate = nn.Linear(hidden, index_dim, bias=False)
            self.index_pos = nn.Parameter(torch.zeros(pool_size, index_dim))
            self.index_weight = nn.Linear(hidden, index_heads, bias=False)

    def _index_inputs(self, x, q_low, pos):
        b, t, _ = x.shape
        h, d = self.index_heads, self.index_dim
        gates = None
        if self.kind == "mla":
            qi = self.index_q(q_low).reshape(b, t, h, d)
            raw = self.iknorm(self.index_k(x))
            gates = self.index_gate(x)
            weights = (self.index_weight(x).float() * h**-0.5).contiguous()
        else:
            qi, raw = self.index_qk(x).split((h * d, d), -1)
            qi = self.iqnorm(qi.reshape(b, t, h, d))
            # Only Q is rotated here. Pooled keys use the first raw token's position.
            qi, _ = self.index_rope(qi, qi[:, :, :0], pos)
            weights = x.new_ones((b, t, h), dtype=torch.float32)
        return qi, raw, gates, weights

    def _pooled_keys(self, qi, packed, gates, first_positions):
        if self.kind == "mla":
            gp = gates.reshape_as(packed).float() + self.index_pos.float()
            return (packed.float() * gp.softmax(2)).sum(2).to(packed.dtype)
        pooled = self.iknorm(packed.float().mean(2).to(packed.dtype))
        _, pooled = self.index_rope(qi[:, :packed.size(1), :0], pooled.unsqueeze(2), first_positions)
        return pooled.squeeze(2)

    def _indices(self, x, q_low, pos, offset, cache):
        b, t, _ = x.shape
        d, p = self.index_dim, self.pool
        qi, raw, gates, weights = self._index_inputs(x, q_low, pos)
        if cache is not None and offset % p:
            raw = torch.cat((cache["index_tail"], raw), 1)
            if self.kind == "mla":
                gates = torch.cat((cache["index_gate_tail"], gates), 1)
        complete = raw.size(1) // p
        full = complete * p
        packed = raw[:, :full].reshape(b, complete, p, d)
        first_positions = None
        if self.kind == "qsa":
            first_positions = torch.arange(complete, device=x.device) * p + offset // p * p
        pooled = self._pooled_keys(qi, packed, gates[:, :full] if gates is not None else None, first_positions)
        if cache is not None:
            cache["index_tail"] = raw[:, full:].clone()
            if self.kind == "mla":
                cache["index_gate_tail"] = gates[:, full:].clone()
        if x.is_cuda:
            # Save the BF16 operands used by the indexer's Tensor Core products
            # so the ReLU derivative sees the same quantized Q/K as selection.
            qi, pooled = qi.to(torch.bfloat16), pooled.to(torch.bfloat16)
        pooled = _append(cache, "index_k", offset // p, pooled)
        qi = qi.contiguous()
        ids, raw_scores = _select_pools(
            qi, pooled, weights, offset, p, self.budget, self.training and torch.is_grad_enabled()
        )
        return qi, pooled, weights, ids, raw_scores

    def _sparse(self, q, k, v, x, q_low, pos, offset, cache):
        qi, pooled, weights, ids, scores = self._indices(x, q_low, pos, offset, cache)
        teacher = self.training and torch.is_grad_enabled() and ids.size(-1) > 0
        scale = self.dim**-0.5
        if q.is_cuda:
            inverse = _inverse_pools(ids, triton.cdiv(k.size(1), self.pool), offset, self.pool) if teacher else None
            y, mass = _IndexedAttention.apply(q.contiguous(), k, v, ids, offset, self.pool, scale, teacher, inverse)
        else:
            y, mass = _indexed_reference(q, k, v, ids, offset, self.pool, scale, teacher)
        if not teacher:
            return y, x.new_zeros((), dtype=torch.float32)
        mask = ids >= 0
        if q.is_cuda:
            logits = _WinnerScores.apply(qi, pooled, weights, ids, scores, *inverse)
        else:
            batch = torch.arange(x.size(0), device=x.device)[:, None, None]
            # Limit CPU reference memory for provided 2k diagnostic runs.
            step = max(1, 2_097_152 // (x.size(0) * ids.size(-1) * self.index_dim))
            pieces = []
            for i in range(0, x.size(1), step):
                sl = slice(i, i + step)
                chosen = pooled[batch, ids[:, sl].long().clamp_min(0)]
                dots = torch.einsum("bqhd,bqpd->bqhp", qi[:, sl].float(), chosen.float())
                pieces.append((F.relu(dots * self.index_dim**-0.5) * weights[:, sl, :, None]).sum(2))
            logits = torch.cat(pieces, 1)
        logp = F.log_softmax(logits.float().masked_fill(~mask, torch.finfo(torch.float32).min), dim=-1)
        teacher_weights = mass / mass.sum(-1, keepdim=True).clamp_min(1.0e-20)
        aux = -(teacher_weights * logp).sum() / mask.any(-1).sum().clamp_min(1)
        return y, aux

    def _project(self, x, latent_mode):
        b, t, _ = x.shape
        h, kv, d = self.heads, self.kv_heads, self.dim
        gate = None
        if self.kind == "mla":
            q_low = self.q_a_norm(self.q_a(x))
            q = self.q_b(q_low).reshape(b, t, h, d)
            latent = self.kv_a_norm(self.kv_a(x))
            if latent_mode:
                wk = self.kv_b.weight.reshape(kv, 2, d, -1)[:, 0]
                q = torch.einsum("bthd,hdr->bthr", q, wk.to(q.dtype))
                k = latent.unsqueeze(2)
                v = k
            else:
                k, v = self.kv_b(latent).reshape(b, t, kv, 2 * d).chunk(2, -1)
        else:
            q_low = None
            raw, k, v = self.qkv(x).split(((2 if self.gated else 1) * h * d, kv * d, kv * d), -1)
            if self.gated:
                q, gate = raw.reshape(b, t, h, 2 * d).chunk(2, -1)
            else:
                q = raw.reshape(b, t, h, d)
            k, v = k.reshape(b, t, kv, d), v.reshape(b, t, kv, d)
        return q, k, v, gate, q_low

    def _output(self, x, y, gate, latent_mode):
        if latent_mode:
            wv = self.kv_b.weight.reshape(self.kv_heads, 2, self.dim, -1)[:, 1]
            y = torch.einsum("bthr,hdr->bthd", y, wv.to(y.dtype))
        if self.gated:
            y = y * gate.sigmoid()
        elif self.core:
            y = self.head_gate(x, y)
        return self.out(y.flatten(2))

    def _sparse_decode_infer(self, q, k, v, x, q_low, cache, boundary):
        pos = cache["pos_gpu"]
        qi, raw, gates, weights = self._index_inputs(x, q_low, pos)
        slot = pos.remainder(self.pool).long()
        tail = cache["index_tail"]
        tail.index_copy_(1, slot, raw.to(tail.dtype))
        gate_tail = cache.get("index_gate_tail")
        if gates is not None:
            gate_tail.index_copy_(1, slot, gates)
        keys = cache["index_k"]
        if boundary:
            first = pos - (self.pool - 1)
            pooled = self._pooled_keys(qi, tail.unsqueeze(1), gate_tail, first)
            keys.index_copy_(1, (pos // self.pool).long(), pooled.to(keys.dtype))
        batch, _, ih, di = qi.shape
        cap = keys.size(1)
        gc = min(self.budget // self.pool, cap)
        logits = torch.empty((batch, cap), device=q.device, dtype=torch.float32)
        ids = torch.empty((batch, 1, gc), device=q.device, dtype=torch.int32)
        if gc:
            _decode_pool_scores_static[(triton.cdiv(cap, 64), batch)](
                qi.to(torch.bfloat16).contiguous(), keys, weights, logits, pos, cap,
                keys.stride(0), ih, di, self.pool, max(16, triton.next_power_of_2(ih)),
                64, max(16, triton.next_power_of_2(di)))
            _pick_pools_static[(1, batch)](logits, ids, cap, gc, triton.next_power_of_2(cap), triton.next_power_of_2(gc),
                                          num_warps=8 if cap > 1024 else 4)
        h, hk, d, dv = q.size(2), k.size(2), q.size(-1), v.size(-1)
        y = q.new_empty(batch, 1, h, dv)
        _indexed_decode[(batch, hk)](q.contiguous(), k, v, ids, y, pos, gc, k.stride(0), v.stride(0),
                                     h, hk, d, dv, self.pool, self.dim**-0.5, max(16, triton.next_power_of_2(d)),
                                     max(16, triton.next_power_of_2(dv)), max(16, triton.next_power_of_2(h // hk)))
        return y

    def _sparse_prefill_infer(self, q, k, v, x, q_low, pos, start, cache, mode):
        # Eager pooling accepts reserved index_k storage. Give it only the valid
        # raw tail, then copy at most P-1 new rows back into the fixed buffer.
        view = None
        if cache is not None:
            view = {"index_k": cache["index_k"], "index_tail": cache["index_tail"][:, : start % self.pool]}
            if self.kind == "mla":
                view["index_gate_tail"] = cache["index_gate_tail"][:, : start % self.pool]
        _, _, _, ids, _ = self._indices(x, q_low, pos, start, view)
        if view is not None:
            for name in ("index_tail", "index_gate_tail") if self.kind == "mla" else ("index_tail",):
                tail = view[name]
                cache[name][:, :tail.size(1)].copy_(tail)
        scale = self.dim**-0.5
        if not q.is_cuda:
            return _indexed_reference(q, k, v, ids, start, self.pool, scale, False)[0]
        q = q.contiguous()

        b, t, h, d = q.shape
        hk, dv = v.shape[-2:]
        g = ids.size(-1)
        contiguous_rows = k.stride()[1:] == (hk*d, d, 1) and v.stride()[1:] == (hk*dv, dv, 1)
        if not contiguous_rows:
            k, v = k.contiguous(), v.contiguous()

        def original():
            # Identical online reduction and BF16 products to cached eager;
            # inference has no consumer of autograd context, LSE, or pool mass.
            y = q.new_empty(b, t, h, dv)
            _indexed_fwd[(b*t, hk)](q, k, v, ids, y, None, None, t, k.size(1), h, hk, d, dv, g,
                                     self.pool, start, k.stride(0), v.stride(0), scale, False,
                                     max(16, triton.next_power_of_2(d)), max(16, triton.next_power_of_2(dv)),
                                     64, max(16, triton.next_power_of_2(h//hk)))
            return y

        if (mode != "optimized" or not self.core or self.kind != "mla" or (h, hk, d, dv) != (16, 16, 128, 128)
                or not contiguous_rows or any(x.dtype != torch.bfloat16 or x.stride(0) % d or x.data_ptr() % 8
                                              for x in (k, v))):
            return original()

        def mha1():
            y = torch.empty_like(q)
            _indexed_mha_infer_fwd[(b * t, h)](
                q, k, v, ids, y, t, k.size(1), g, start, k.stride(0), v.stride(0),
                h, d, self.pool, scale, 64, num_warps=4, num_stages=3,
            )
            return y

        key = ("indexed_mha", str(q.device), tuple(q.shape), tuple(k.shape), k.stride(), v.stride(), g, start)
        if key not in self._infer_plans:
            ref = original()
            y = mha1()
            close = _numerically_close(y, ref)
            mha1_ms, indexed_ms = _elapsed(mha1), _elapsed(original)
            use_mha1 = close and mha1_ms < indexed_ms
            self._infer_plans[key] = use_mha1
            self._infer_report[str(key)] = {
                "selected": "mha1" if use_mha1 else "indexed",
                "mha1_close": close,
                "mha1_ms": mha1_ms,
                "indexed_ms": indexed_ms,
            }
            return y if use_mha1 else ref
        return mha1() if self._infer_plans[key] else original()

    def _dense_prefill_infer(self, q, k, v, start, cached, mode):
        candidate = self._infer_fa3
        eager_fa = self.fa3 if self.fa3 is not candidate or candidate is None else None
        backend = self.sdp_backend if not cached and q.shape[:2] == self.sdp_shape else None
        if not q.is_cuda or q.dtype != torch.bfloat16 or mode != "optimized":
            return _dense_call(q, k, v, start, eager_fa, backend)
        key = ("gqa", str(q.device), tuple(q.shape), tuple(k.shape), q.stride(), k.stride(), v.stride(),
               start, cached, backend, eager_fa is not None)
        if key not in self._infer_plans:
            reference = _dense_call(q, k, v, start, eager_fa, backend)
            fn, selected, report = qualify_cached_prefill(self, q, k, v, offset=start, reference=reference, fa3=candidate)
            if report["selected"] == "eager":
                fn, selected = eager_fa, backend
            self._infer_plans[key] = fn, selected
            self._infer_report[str(key)] = report
        fn, backend = self._infer_plans[key]
        return _dense_call(q, k, v, start, fn, backend)

    def _dense_decode_infer(self, q, k, v, cache):
        from pace.infer.engine import InferenceQualificationError

        pos = cache["pos_gpu"]
        key = ("decode_gqa", str(q.device), q.dtype, tuple(q.shape), tuple(k.shape), k.stride(), v.stride())
        plans = cache.setdefault("_decode_plans", {})
        state = plans.get(key)
        known = cache.get("_warm_pos")
        if state is None:
            if known is None:
                raise InferenceQualificationError("GQA decode requires qualification on an untimed, known position before capture")
            batch, cap = k.shape[:2]
            cuq = torch.arange(batch + 1, device=q.device, dtype=torch.int32)
            backend = {"selected": None, "ms": {}, "rejected": {}, "positions": [], "layer_position_checks": 0}
            state = ((cuq, cuq * cap, torch.arange(cap, device=q.device, dtype=torch.int32)), backend)
            plans[key] = state
            self._infer_report[str(key)] = backend
        aux, report = state
        if known is not None:
            if "_decode_ready" not in cache:
                # A masked backend may read masked-out NaNs before adding its
                # attention bias. Future slots are initialized once, never per step.
                k[:, known+1:].zero_()
                v[:, known+1:].zero_()
                cache["_decode_ready"] = True
            checked = cache.setdefault("_decode_checked", set())
            if known not in checked:
                reference_fa = self.fa3 if self.fa3 is not self._infer_fa3 else None
                samples = [(q, k, v, known)]
                if not report["positions"] and known < min(127, k.size(1) - 1):
                    # A short warmup (e.g. a one-graph baseline decoder) cannot
                    # qualify softmax using only its single-key first step.
                    gen = torch.Generator(device=q.device).manual_seed(17)
                    # The unpublished portion of fixed K/V is scratch until
                    # real tokens overwrite it. Avoid a second full KV cache.
                    k[:, known+1:].normal_(generator=gen)
                    v[:, known+1:].normal_(generator=gen)
                    rq = torch.randn(q.shape, device=q.device, dtype=q.dtype, generator=gen)
                    samples.extend((rq, k, v, p) for p in sorted({min(2047, k.size(1)-1), k.size(1)-1}))
                for sq, sk, sv, p in samples:
                    if p in checked:
                        continue
                    time_candidates = p not in report["positions"]
                    prefix = sk[:, :p+1], sv[:, :p+1]
                    expected = _dense_call(sq, *prefix, p, reference_fa, None)
                    trial_pos = torch.full_like(pos, p)
                    for name in ("split_k", "flash_varlen", "masked_sdpa"):
                        if name in report["rejected"]:
                            continue
                        def trial():
                            return _graph_gqa(name, sq, sk, sv, trial_pos, aux)
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", UserWarning)
                                out = trial()
                                if not _numerically_close(out, expected):
                                    report["rejected"][name] = f"output exceeds eager numerical tolerance at position {p}"
                                elif time_candidates:
                                    report["ms"].setdefault(name, []).append(_elapsed(trial))
                        except (RuntimeError, ValueError) as error:
                            if _unsupported_backend(error) or isinstance(error, torch.OutOfMemoryError):
                                report["rejected"][name] = str(error)
                            else:
                                raise
                    checked.add(p)
                    report["layer_position_checks"] += 1
                    if time_candidates:
                        report["positions"].append(p)
                    valid = [n for n in report["ms"] if n not in report["rejected"]]
                    report["selected"] = min(valid, key=lambda n: sum(report["ms"][n])/len(report["ms"][n])) if valid else None
                    if not valid:
                        break
        selected = report["selected"]
        if selected is None:
            raise InferenceQualificationError(f"No graph-safe GQA decode qualified for {key}: {report['rejected']}")
        return _graph_gqa(selected, q, k, v, pos, aux)

    def forward_infer(self, x, lexical, cache, *, start, pool_boundary, mode):
        """Run static prefill or device-position decode without mutating module weights."""
        b, t, _ = x.shape
        if start is None and not x.is_cuda:
            start = int(cache["pos_gpu"][0])
        pos = cache["pos_gpu"] if start is None else torch.arange(start, start + t, device=x.device)
        latent = self.kind == "mla" and not self.core and cache is not None
        q, k, v, gate, q_low = self._project(x, latent)
        if self.core:
            packed = torch.cat((q.flatten(2), k.flatten(2), v.flatten(2)), -1)
            if cache is None:
                packed = self.conv(packed)
            else:
                packed = conv_infer(packed, self.conv.weight, cache["qkv_conv"]["conv"], cache["pos_gpu"], start=start)
            qs, ks, vs = packed.split((self.heads*self.dim, self.kv_heads*self.dim, self.kv_heads*self.dim), -1)
            q, k, v = qs.reshape_as(q), ks.reshape_as(k), vs.reshape_as(v)
            v = v + self.value_gate(x).sigmoid().unsqueeze(-1) * lexical.reshape_as(v)
        if self.qk_norm:
            q, k = ((self.qnorm.forward_infer(q), self.knorm.forward_infer(k)) if mode == "optimized"
                    else (self.qnorm(q), self.knorm(k)))
        if self.kind != "mla":
            if cache is not None and self.rope.cos_table is not None and (start is None or mode == "optimized"):
                q, k = self.rope.forward_infer(q, k, cache["pos_gpu"], length=t)
            else:
                q, k = self.rope(q, k, pos)
        if cache is not None:
            def append(name, tensor):
                buf = cache[name]
                if start is None:
                    buf.index_copy_(1, pos.long(), tensor)
                    return buf
                buf[:, start:start+t].copy_(tensor)
                return buf[:, :start+t]
            k = append("latent" if latent else "k", k)
            v = k if latent else append("v", v)
        else:
            k, v = k.contiguous(), v.contiguous()
        if self.kind == "gqa":
            y = (self._dense_decode_infer(q, k, v, cache) if start is None else
                 self._dense_prefill_infer(q, k, v, start, cache is not None, mode))
        elif start is None:
            y = self._sparse_decode_infer(q, k, v, x, q_low, cache, pool_boundary)
        else:
            y = self._sparse_prefill_infer(q, k, v, x, q_low, pos, start, cache, mode)
        return self._output(x, y, gate, latent), x.new_zeros((), dtype=torch.float32)

    def forward(self, x, lexical=None, cache=None):
        b, t, _ = x.shape
        h, kv, d = self.heads, self.kv_heads, self.dim
        offset = cache.get("pos", 0) if cache is not None else 0
        pos = torch.arange(offset, offset + t, device=x.device)
        latent_mode = self.kind == "mla" and not self.core and cache is not None
        q, k, v, gate, q_low = self._project(x, latent_mode)
        if self.core:
            packed = torch.cat((q.flatten(2), k.flatten(2), v.flatten(2)), -1)
            packed = self.conv(packed, cache.setdefault("qkv_conv", {}) if cache is not None else None)
            qs, ks, vs = packed.split((h * d, kv * d, kv * d), -1)
            q, k, v = qs.reshape(b, t, h, d), ks.reshape(b, t, kv, d), vs.reshape(b, t, kv, d)
            v = v + self.value_gate(x).sigmoid().unsqueeze(-1) * lexical.reshape(b, t, kv, d)
        if self.qk_norm:
            q, k = self.qnorm(q), self.knorm(k)
        if self.kind != "mla":
            q, k = self.rope(q, k, pos)
        if latent_mode:
            k = _append(cache, "latent", offset, k)
            v = k
        else:
            k, v = _append(cache, "k", offset, k), _append(cache, "v", offset, v)
        if self.kind == "gqa":
            if self.fa3 is not None and q.is_cuda:
                y = _fa3_output(self.fa3, q, k, v)
            else:
                mask = None
                causal = offset == 0
                if offset and t > 1:
                    mask = pos[:, None] >= torch.arange(offset + t, device=x.device)[None, :]
                qualified = (
                    self.sdp_backend is not None
                    and cache is None
                    and q.is_cuda
                    and q.dtype == torch.bfloat16
                    and (b, t) == self.sdp_shape
                )
                with sdpa_kernel(self.sdp_backend) if qualified else nullcontext():
                    y = F.scaled_dot_product_attention(
                        q.transpose(1, 2),
                        k.transpose(1, 2),
                        v.transpose(1, 2),
                        attn_mask=mask,
                        is_causal=causal,
                        enable_gqa=h != kv,
                    ).transpose(1, 2)
            aux = x.new_zeros((), dtype=torch.float32)
        else:
            y, aux = self._sparse(q, k, v, x, q_low, pos, offset, cache)
        if cache is not None:
            cache["pos"] = offset + t
        return self._output(x, y, gate, latent_mode), aux


def _fa3_output(fa3, q, k, v):
    """The local hd128 build returns (out, softmax_lse); other builds return out."""
    result = fa3(q, k, v, causal=True)
    return result[0] if isinstance(result, tuple) else result


def _time_attention(q, k, v, backend, fa3, training):
    """Warm the selected SM90 plan, then time forward and its requested VJP together."""
    grad = torch.ones_like(q) if training else None

    def run():
        if fa3 is not None:
            out = _fa3_output(fa3, q, k, v)
        else:
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=True,
                enable_gqa=q.size(2) != k.size(2),
            ).transpose(1, 2)
        if training:
            torch.autograd.grad(out, (q, k, v), grad)

    with sdpa_kernel(backend) if backend is not None else nullcontext():
        run()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(3):
            run()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / 3


def _qualify_geometry(module, device, training, batch, length, fa3, reason):
    # Match the model's BTHD inputs and transposed SDPA views, including real strides.
    gen = torch.Generator(device=device).manual_seed(17)
    candidates = (
        ("default", None, None),
        ("cuDNN", SDPBackend.CUDNN_ATTENTION, None),
        ("flash", SDPBackend.FLASH_ATTENTION, None),
        ("FA3", None, fa3),
    )
    times, rejected = [], {}
    with torch.inference_mode(False), torch.set_grad_enabled(training):
        q, k, v = [
            torch.randn(
                (batch, length, heads, module.dim),
                device=device,
                dtype=torch.bfloat16,
                generator=gen,
                requires_grad=training,
            )
            for heads in (module.heads, module.kv_heads, module.kv_heads)
        ]
        for label, backend, function in candidates:
            if label == "FA3" and function is None:
                rejected[label] = reason
                times.append(float("inf"))
                continue
            try:
                milliseconds = _time_attention(q, k, v, backend, function, training)
                if function is not None and not training:
                    # Cached decode/prefill use bottom-right causal alignment.
                    _fa3_output(function, q[:, :1], k, v)
                    _fa3_output(function, q[:, :3], k, v)
            except (RuntimeError, ValueError) as error:
                detail = str(error).lower()
                unsupported = (
                    "not support",
                    "unsupported",
                    "only support",
                    "head dim",
                    "head_dim",
                    "not compiled",
                    "not implemented",
                    "no available kernel",
                    "no viable backend",
                    "no execution plans",
                    "no execution plan",
                    "no kernel image",
                    "status_not_supported",
                )
                if backend == SDPBackend.CUDNN_ATTENTION:
                    # PyTorch 2.8's cuDNN frontend spells the first constraint "shoud".
                    unsupported += (
                        "hidden_dim shoud be less than or equal to 128",
                        "hidden_dim should be less than or equal to 128",
                        "hidden_dim should be multiple of 8",
                    )
                if (
                    label == "default"
                    or isinstance(error, torch.OutOfMemoryError)
                    or "out of memory" in detail
                    or not any(x in detail for x in unsupported)
                ):
                    raise
                rejected[label] = str(error)
                milliseconds = float("inf")
            times.append(milliseconds)
        if training and torch.distributed.is_initialized():
            # Use one backend on every DDP rank; an unsupported rank vetoes a candidate.
            measured = torch.tensor(times, dtype=torch.float64, device=device)
            torch.distributed.all_reduce(measured, op=torch.distributed.ReduceOp.MAX)
            times = measured.tolist()
    index = min(range(len(times)), key=times.__getitem__)
    label, backend, function = candidates[index]
    report = {
        "selected": label,
        "shape": [batch, length],
        "ms": {name: ms for (name, _, _), ms in zip(candidates, times) if ms != float("inf")},
        "rejected": rejected,
    }
    return function, backend, report


def configure_attention_backends(model, device, training=True, *, batch=4, length=2048):
    """Qualify the pinned wheel outside compiled forward, once per real mode."""
    device = torch.device(device)
    modules = [m for m in model.modules() if isinstance(m, CausalAttention) and m.kind == "gqa"]
    if device.type != "cuda" or not modules:
        return {"dense": "SDPA (CPU)"} if modules else {}
    interface = None
    reason = "prebuilt FA3 Python interface is absent"
    for name in ("flash_attn_interface", "flash_attn_3.flash_attn_interface", "flash_attn_3"):
        if "." in name:
            parent = importlib.util.find_spec(name.split(".")[0])
            if parent is None or parent.submodule_search_locations is None:
                continue
        if importlib.util.find_spec(name) is None:
            continue
        try:
            package = importlib.import_module(name)
        except (ImportError, OSError) as error:
            reason = f"{name} native extension unavailable: {error}"
            continue
        interface = getattr(package, "flash_attn_func", None)
        if interface is not None:
            break
    if interface is not None and training:
        if "deterministic" in signature(interface).parameters:
            interface = partial(interface, deterministic=True)
        else:
            reason = "installed FA3 interface has no deterministic backward option"
            interface = None
    modes = {}
    available = {}
    for m in modules:
        key = (m.heads, m.kv_heads, m.dim)
        if key not in modes:
            function, backend, modes[key] = _qualify_geometry(m, device, training, batch, length, interface, reason)
            available[key] = function, backend
            if "FA3" in modes[key]["rejected"]:
                warnings.warn(f"GQA {key}: {modes[key]}", RuntimeWarning, stacklevel=2)
        m.fa3, m.sdp_backend = available[key]
        m.sdp_shape = (batch, length)
    return {
        str(k): f"{v['selected']} B,T={v['shape']}, ms={v['ms']}, rejected={v['rejected']}"
        for k, v in modes.items()
    }


def _flash_decode(q, k, v, pos):
    b, _, h, d = q.shape
    cap, hk = k.shape[1:3]
    bk = 32 if d > 128 else 64
    splits = triton.cdiv(cap, bk)
    stats = torch.empty((b, h, splits, 2), dtype=torch.float32, device=q.device)
    acc = stats.new_empty((b, h, splits, d))
    y = q.new_empty(q.shape)
    _flashdec_partial[(splits, hk, b)](q.contiguous(), k, v, pos, stats, acc, cap, h, hk, d,
                                       bk, max(16, triton.next_power_of_2(d)),
                                       max(16, triton.next_power_of_2(h // hk)), num_stages=1, num_warps=8)
    _flashdec_merge[(b*h, triton.cdiv(d, 32))](stats, acc, y, splits, d, triton.next_power_of_2(splits), 32)
    return y


def _graph_gqa(name, q, k, v, pos, aux):
    if name == "split_k":
        return _flash_decode(q, k, v, pos)
    cuq, cuk, positions = aux
    if name == "flash_varlen":
        # The cumulative offsets address fixed-capacity rows. seqused_k trims
        # each row independently on device, including during CUDA Graph replay.
        b, cap, hk, d = k.shape
        used = (pos + 1).expand(b).contiguous()
        out = torch.ops.aten._flash_attention_forward(
            q[:, 0].contiguous(), k.view(b*cap, hk, d), v.view(b*cap, hk, d),
            cuq, cuk, 1, cap, 0.0, False, False, seqused_k=used,
        )[0]
        return out.unsqueeze(1)
    mask = (positions <= pos).unsqueeze(0)
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                          attn_mask=mask, enable_gqa=q.size(2) != k.size(2)).transpose(1, 2)


def _unsupported_backend(error):
    detail = str(error).lower()
    return any(reason in detail for reason in (
        "support", "not compiled", "not implemented", "no available kernel",
        "no viable backend", "no execution plan", "no kernel image",
        "head_dim", "head dimension", "hidden_dim", "head dim", "not built", "not enabled for build",
    ))


def _dense_call(q, k, v, offset, fa3, backend):
    if fa3 is not None and q.is_cuda:
        return _fa3_output(fa3, q, k, v)
    mask = None
    if offset and q.size(1) != 1:
        qpos = torch.arange(offset, offset + q.size(1), device=q.device)
        mask = qpos[:, None] >= torch.arange(k.size(1), device=q.device)[None, :]
    with sdpa_kernel(backend) if backend is not None else nullcontext():
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
            is_causal=offset == 0, enable_gqa=q.size(2) != k.size(2),
        ).transpose(1, 2)


def _elapsed(fn):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(3):
        fn()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / 3


def qualify_cached_prefill(module, q, k, v, *, offset, reference, fa3):
    """Measure the actual layouts and select the fastest numerically qualified backend."""
    report = {"shape": [*q.shape, k.size(1)], "offset": offset, "ms": {}, "rejected": {}, "selected": "eager"}
    best = float("inf")
    choice = None, None
    candidates = [("SDPA:auto", None, None), ("cuDNN", SDPBackend.CUDNN_ATTENTION, None),
                  ("flash", SDPBackend.FLASH_ATTENTION, None)]
    if fa3 is not None:
        candidates.append(("FA3", None, fa3))
    for name, backend, fn in candidates:
        def run():
            return _dense_call(q, k, v, offset, fn, backend)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                out = run()
                ms = _elapsed(run)
        except torch.OutOfMemoryError as error:
            report["rejected"][name] = str(error)
            continue
        except (RuntimeError, ValueError) as error:
            # Only unsupported execution plans are an optional backend failure.
            # A failed CUDA assertion, illegal address, or launch error poisons
            # the process and must propagate.
            if not _unsupported_backend(error):
                raise
            report["rejected"][name] = str(error)
            continue
        report["ms"][name] = ms
        if not _numerically_close(out, reference):
            report["rejected"][name] = "output exceeds eager numerical tolerance"
        elif ms < best:
            best, choice, report["selected"] = ms, (fn, backend), name
    return choice[0], choice[1], report


def load_infer_fa3(device, directory=None):
    """Load the verified SM90 forward-only build before another FA3 extension registers ops."""
    device = torch.device(device)
    if device.type != "cuda" or str(torch.__version__) != "2.8.0+cu128":
        return None, "local FA3 build requires CUDA torch 2.8.0+cu128"
    if torch.cuda.get_device_capability(device)[0] != 9:
        return None, "local FA3 build requires SM90"
    root = Path(directory) if directory is not None else Path(__file__).resolve().parents[2] / "output/fa3_hd128"
    root = root.resolve()
    path = root / "BUILD_REPORT.json"
    if not path.is_file():
        return None, f"missing FA3 build report: {path}"
    try:
        report = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        return None, f"unreadable FA3 build report: {error}"
    flags = report.get("compile_flags", {})
    if (not report.get("all_passed") or report.get("torch_version") != str(torch.__version__)
            or any(flags.get("FLASH_ATTENTION_DISABLE_" + flag) != "FALSE" for flag in ("HDIM64", "HDIM128", "HDIM256", "SPLIT"))):
        return None, "FA3 build report has incompatible ABI or kernel set"
    package = root / "flash_attn_3"
    files = report.get("files", {})
    native = list(package.glob("_C*.so"))
    if len(native) != 1:
        return None, "expected one FA3 native extension"
    for file in (native[0], package / "__init__.py", package / "flash_attn_interface.py"):
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != files.get(file.name):
            return None, f"FA3 file does not match build report: {file.name}"
    existing = sys.modules.get("flash_attn_3")
    if existing is not None and Path(existing.__file__).resolve().parent != package:
        return None, "another FA3 extension is already loaded in this process"
    sys.path.insert(0, str(root))
    try:
        interface = importlib.import_module("flash_attn_3.flash_attn_interface")
    except (ImportError, OSError) as error:
        return None, str(error)
    finally:
        sys.path.remove(str(root))
    return interface.flash_attn_func, str(root)


def configure_infer_attention(model, fa3=None):
    """Share hardware/layout-specific choices across layers of one inference model."""
    plans, report = {}, {}
    for layer in model.modules():
        if isinstance(layer, CausalAttention):
            layer._infer_fa3, layer._infer_plans, layer._infer_report = fa3, plans, report
    return report
