"""Causal GDN/KDA with a chunk-parallel WY solve and FP32 boundary states."""

import torch
from torch import nn
from torch.nn import functional as F

from pace.core.modules import RMSNorm, _numerically_close, causal_depthwise

if torch.version.cuda is not None:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _delta_sum_rows(terms, D: tl.constexpr, BV: tl.constexpr):
        # ATen sums contiguous [D,Dv] over its *strided* dimension. Its CUDA
        # reducer uses four serial accumulators per lane, then block-y reduction.
        # A general tree sum changes the FP32 state on almost every decode step.
        if D == 128 or D == 16:
            LANES: tl.constexpr = 4 if D == 128 else 1
            WIDTH: tl.constexpr = 4 * LANES
            cols = tl.arange(0, BV)[None, :] * 0
            row = tl.arange(0, WIDTH)[:, None] + cols
            part = tl.full((WIDTH, BV), 0., tl.float32)
            for i in tl.static_range(D // WIDTH):
                part += tl.gather(terms, row + i * WIDTH, 0)
            idx = tl.arange(0, LANES)[:, None] + cols
            result = tl.gather(part, idx, 0)
            for i in tl.static_range(1, 4):
                result += tl.gather(part, idx + i * LANES, 0)
            if LANES == 4:
                even = tl.gather(result, cols, 0) + tl.gather(result, cols + 2, 0)
                odd = tl.gather(result, cols + 1, 0) + tl.gather(result, cols + 3, 0)
                result = even + odd
            return tl.reshape(result, (BV,))
        else:
            return tl.sum(terms, 0)

    @triton.jit
    def _delta_decode_step(
        Q, K, V, Beta, Decay, ALog, Bias, State, Y, SQ, SV,
        HK: tl.constexpr, HV: tl.constexpr, D: tl.constexpr, CHANNEL: tl.constexpr,
        EPS: tl.constexpr, BD: tl.constexpr, BV: tl.constexpr,
    ):
        bh, tile = tl.program_id(0), tl.program_id(1)
        batch, head = bh // HV, bh % HV
        qhead = head // (HV // HK)
        d = tl.arange(0, BD)
        col = tile * BV + tl.arange(0, BV)
        q = tl.load(Q + batch * SQ + qhead * D + d, d < D, 0).to(tl.float32)
        k = tl.load(K + batch * SQ + qhead * D + d, d < D, 0).to(tl.float32)
        q = (q * (tl.rsqrt(tl.sum(q * q, 0) + EPS) * D**-0.5)).to(tl.bfloat16).to(tl.float32)
        k = (k * tl.rsqrt(tl.sum(k * k, 0) + EPS)).to(tl.bfloat16).to(tl.float32)
        a = libdevice.exp(tl.load(ALog + head).to(tl.float32))
        beta = tl.div_rn(1., 1. + libdevice.exp(-tl.load(Beta + bh).to(tl.float32)))
        if CHANNEL:
            g = tl.load(Decay + bh * D + d, d < D, 0).to(tl.float32)
            g += tl.load(Bias + head * D + d, d < D, 0).to(tl.float32)
            log_decay = -5. * tl.div_rn(1., 1. + libdevice.exp(-a * g))
        else:
            g = tl.load(Decay + bh).to(tl.float32) + tl.load(Bias + head).to(tl.float32)
            log_decay = -a * tl.where(g > 20., g, libdevice.log1p(libdevice.exp(g)))
        ptr = State + (bh * D + d[:, None]) * D + col[None, :]
        mask = (d[:, None] < D) & (col[None, :] < D)
        old = tl.load(ptr, mask, 0)
        if CHANNEL:
            old *= libdevice.exp(log_decay)[:, None]
        else:
            old *= libdevice.exp(log_decay)
        v = tl.load(V + batch * SV + head * D + col, col < D, 0).to(tl.float32)
        innovation = beta * (v - _delta_sum_rows(k[:, None] * old, D, BV))
        new = old + k[:, None] * innovation[None, :]
        tl.store(ptr, new, mask)
        tl.store(Y + bh * D + col, _delta_sum_rows(q[:, None] * new, D, BV), col < D)

    @triton.jit
    def _delta_output_infer(Y, Gate, Gain, Out, D: tl.constexpr, CHANNEL: tl.constexpr,
                            EPS: tl.constexpr, BD: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, BD)
        value = tl.load(Y + row * D + col, col < D, 0).to(tl.float32)
        gain = tl.load(Gain + col, col < D, 0).to(tl.float32)
        gate = tl.load(Gate + row * D + col, col < D, 0).to(tl.float32)
        norm = (value * tl.rsqrt(tl.sum(value * value, 0) / D + EPS) * gain).to(tl.bfloat16)
        denominator = 1. + libdevice.exp(-gate)
        if CHANNEL:
            gate = tl.div_rn(1., denominator)
        else:
            gate = tl.div_rn(gate, denominator)
        tl.store(Out + row * D + col, norm * gate.to(tl.bfloat16), col < D)

    @triton.jit(
        do_not_specialize=["T", "NC", "VSB", "VST", "VSH", "VSD", "GSB", "GST", "GSH", "GSD", "BSB", "BST", "BSH"]
    )
    def _prepare(
        Q,
        K,
        V,
        G,
        B,
        PREFIX,
        QS,
        KE,
        RHS,
        END,
        BP,
        T,
        NC,
        VSB,
        VST,
        VSH,
        VSD,
        GSB,
        GST,
        GSH,
        GSD,
        BSB,
        BST,
        BSH,
        H: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        DV: tl.constexpr,
        CHANNEL: tl.constexpr,
        BD: tl.constexpr,
        BV: tl.constexpr,
    ):
        j = tl.program_id(0)
        t = tl.arange(0, C)
        d = tl.arange(0, BD)
        v = tl.arange(0, BV)
        rows = j * C + t
        ix = rows[:, None] * D + d[None, :]
        bh = j // NC
        batch, head = bh // H, bh % H
        pos = (j % NC) * C + t
        go = batch * GSB + pos * GST + head * GSH
        if CHANNEL:
            p = tl.cumsum(
                tl.load(G + go[:, None] + d[None, :] * GSD, (pos[:, None] < T) & (d[None, :] < D), 0).to(
                    tl.float32
                ),
                0,
            )
            tl.store(PREFIX + ix, p, d[None, :] < D)
            end = tl.sum(tl.where(t[:, None] == C - 1, p, 0.0), 0)
            carry = tl.exp(end)
        else:
            scalar = tl.cumsum(tl.load(G + go, pos < T, 0.0).to(tl.float32), 0)
            tl.store(PREFIX + rows, scalar)
            p = scalar[:, None]
            end = tl.sum(tl.where(t == C - 1, scalar, 0.0))
            carry = tl.exp(end)
        begin_scale = tl.exp(p)
        end_scale = tl.exp(end - p)
        q = tl.load(Q + ix, d[None, :] < D, 0).to(tl.float32)
        k = tl.load(K + ix, d[None, :] < D, 0).to(tl.float32)
        beta = tl.load(B + batch * BSB + pos * BST + head * BSH, pos < T, 0)
        tl.store(BP + rows, beta)
        val = tl.load(
            V + (batch * VSB + pos[:, None] * VST + head * VSH) + v[None, :] * VSD,
            (pos[:, None] < T) & (v[None, :] < DV),
            0,
        ).to(tl.float32)
        tl.store(QS + ix, q * begin_scale, d[None, :] < D)
        tl.store(KE + ix, k * end_scale, d[None, :] < D)
        tl.store(END + j * D + d, carry, d < D)
        base = RHS + rows[:, None] * (D + DV)
        tl.store(base + d[None, :], (beta[:, None] * k) * begin_scale, d[None, :] < D)
        tl.store(base + D + v[None, :], beta[:, None] * val, v[None, :] < DV)

    @triton.jit
    def _gram(
        Q, K, G, KK, QK, C: tl.constexpr, D: tl.constexpr, CHANNEL: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr
    ):
        j = tl.program_id(0)
        tile = tl.program_id(1)
        row = ((tl.sqrt((8 * tile + 1).to(tl.float32)) - 1) * 0.5).to(tl.int32)
        col = tile - row * (row + 1) // 2
        i = row * BT + tl.arange(0, BT)
        t = col * BT + tl.arange(0, BT)
        d = tl.arange(0, BD)
        loc = (j * C + i[:, None]) * C + t[None, :]
        qi = (j * C + i[:, None]) * D + d[None, :]
        kj = (j * C + t[:, None]) * D + d[None, :]
        q = tl.load(Q + qi, d[None, :] < D, 0).to(tl.float32)
        k = tl.load(K + qi, d[None, :] < D, 0).to(tl.float32)
        key = tl.load(K + kj, d[None, :] < D, 0).to(tl.float32)
        if CHANNEL:
            # The first diagonal row is already visible to every query in the tile.
            # The -5 gate bound limits the largest positive exponent to 75.
            anchor = tl.where(row == col, col * BT, col * BT + BT - 1)
            pivot = tl.load(G + (j * C + anchor) * D + d, d < D, 0)
            left = tl.exp(tl.load(G + qi, d[None, :] < D, 0) - pivot[None, :])
            right = tl.exp(pivot[None, :] - tl.load(G + kj, d[None, :] < D, 0))
            q = q * left
            k = k * left
            key = key * right
        kdot = tl.dot(k.to(tl.bfloat16), tl.trans(key.to(tl.bfloat16)))
        qdot = tl.dot(q.to(tl.bfloat16), tl.trans(key.to(tl.bfloat16)))
        if not CHANNEL:
            gi = tl.load(G + j * C + i)
            gj = tl.load(G + j * C + t)
            ratio = tl.exp(tl.where(i[:, None] >= t[None, :], gi[:, None] - gj[None, :], 0.0))
            kdot *= ratio
            qdot *= ratio
        upper = (j * C + t[None, :]) * C + i[:, None]
        tl.store(KK + upper, kdot, i[:, None] > t[None, :])
        tl.store(QK + loc, tl.where(i[:, None] >= t[None, :], qdot, 0.0))
        if row > col:
            tl.store(QK + upper, tl.full((BT, BT), 0.0, tl.float32))

    @triton.jit
    def _strict_tile(PACK, B, ROW: tl.constexpr, COL: tl.constexpr, N: tl.constexpr, C: tl.constexpr):
        i = ROW + tl.arange(0, N)
        k = COL + tl.arange(0, N)
        # The strict KK Gram is stored transposed in the upper half. Its lower
        # half can consequently be filled in-place with the inverse.
        kk = tl.load(PACK + k[None, :] * C + i[:, None], i[:, None] > k[None, :], 0.0)
        return tl.load(B + i)[:, None] * kk

    @triton.jit
    def _diagonal_inverse(lower, N: tl.constexpr, LEVELS: tl.constexpr):
        r = tl.arange(0, N)
        i, j = r[:, None], r[None, :]
        inv = (i == j).to(tl.float32) - tl.where((i // 2 == j // 2) & (i == j + 1), lower, 0.0)
        # Inverse of [[A,0],[B,D]] has lower off-diagonal -inv(D) B inv(A).
        # Combine independent groups with a logarithmic dependency chain.
        for level in tl.static_range(1, LEVELS):
            span = 1 << level
            cross = tl.where(
                (i // (2 * span) == j // (2 * span)) & (i % (2 * span) >= span) & (j % (2 * span) < span),
                lower,
                0.0,
            )
            bridge = tl.dot(inv, cross, input_precision="tf32")
            inv -= tl.dot(bridge, inv, input_precision="tf32")
        return inv

    @triton.jit
    def _join_blocks(left, right, lower, N: tl.constexpr):
        top = tl.permute(tl.join(left, tl.full((N, N), 0.0, tl.float32)), (0, 2, 1))
        bottom = tl.permute(tl.join(lower, right), (0, 2, 1))
        joined = tl.join(tl.reshape(top, (N, 2 * N)), tl.reshape(bottom, (N, 2 * N)))
        return tl.reshape(tl.permute(joined, (2, 0, 1)), (2 * N, 2 * N))

    @triton.jit
    def _invert32(PACK, B, START: tl.constexpr, C: tl.constexpr):
        left = _diagonal_inverse(_strict_tile(PACK, B, START, START, 16, C), 16, 4)
        right = _diagonal_inverse(_strict_tile(PACK, B, START + 16, START + 16, 16, C), 16, 4)
        bridge = tl.dot(right, _strict_tile(PACK, B, START + 16, START, 16, C), input_precision="tf32")
        return _join_blocks(left, right, -tl.dot(bridge, left, input_precision="tf32"), 16)

    @triton.jit
    def _unit_factor(PACK, B, C: tl.constexpr, LEVELS: tl.constexpr):
        j = tl.program_id(0)
        ptr = PACK + j * C * C
        beta = B + j * C
        if C == 64:
            left = _invert32(ptr, beta, 0, 64)
            right = _invert32(ptr, beta, 32, 64)
            bridge = tl.dot(right, _strict_tile(ptr, beta, 32, 0, 32, 64), input_precision="tf32")
            inverse = _join_blocks(left, right, -tl.dot(bridge, left, input_precision="tf32"), 32)
        else:
            inverse = _diagonal_inverse(_strict_tile(ptr, beta, 0, 0, C, C), C, LEVELS)
        i = tl.arange(0, C)
        tl.store(ptr + i[:, None] * C + i[None, :], inverse, i[:, None] >= i[None, :])

    @triton.jit
    def _unit_solve(
        PACK, RHS, OUT, NEG, C: tl.constexpr, N: tl.constexpr, TRANSPOSE: tl.constexpr, BN: tl.constexpr
    ):
        chunk = tl.program_id(0)
        t = tl.arange(0, C)
        col = tl.program_id(1) * BN + tl.arange(0, BN)
        inv = tl.load(PACK + (chunk * C + t[:, None]) * C + t[None, :], t[:, None] >= t[None, :], 0.0)
        x = tl.load(RHS + (chunk * C + t[:, None]) * N + col[None, :], col[None, :] < N, 0)
        if TRANSPOSE:
            r = tl.dot(tl.trans(inv.to(tl.bfloat16)), x.to(tl.bfloat16))
        else:
            r = tl.dot(inv.to(tl.bfloat16), x.to(tl.bfloat16))
        dest = (chunk * C + t[:, None]) * N + col[None, :]
        tl.store(OUT + dest, r, col[None, :] < N)
        if TRANSPOSE:
            tl.store(NEG + dest, -r, col[None, :] < N)

    @triton.jit(do_not_specialize=["NC", "T"])
    def _scan(
        WZ,
        KE,
        QS,
        A,
        END_SCALE,
        INIT,
        ST,
        U,
        OUT,
        END,
        T,
        NC,
        H: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        V: tl.constexpr,
        BD: tl.constexpr,
        BV: tl.constexpr,
        REPLAY: tl.constexpr,
    ):
        bh = tl.program_id(0)
        v = tl.program_id(1) * BV + tl.arange(0, BV)
        d = tl.arange(0, BD)
        t = tl.arange(0, C)
        addr = d[:, None] * V + v[None, :]
        mask = (d[:, None] < D) & (v[None, :] < V)
        s = tl.load(INIT + bh * D * V + addr, mask, 0).to(tl.float32)
        for chunk in tl.range(NC, loop_unroll_factor=1):
            j = bh * NC + chunk
            rows = j * C + t[:, None]
            w = tl.load(WZ + rows * (D + V) + d[None, :], d[None, :] < D, 0)
            z = tl.load(WZ + rows * (D + V) + D + v[None, :], v[None, :] < V, 0)
            u = z.to(tl.float32) - tl.dot(w, s.to(tl.bfloat16))
            if REPLAY:
                tl.store(ST + j * D * V + addr, s, mask)
                tl.store(U + rows * V + v[None, :], u, v[None, :] < V)
            else:
                qs = tl.load(QS + rows * D + d[None, :], d[None, :] < D, 0)
                p = tl.load(A + rows * C + t[None, :])
                o = tl.dot(qs, s.to(tl.bfloat16)) + tl.dot(p, u.to(tl.bfloat16))
                pos = chunk * C + t
                dst = ((bh // H * T + pos) * H + bh % H) * V
                tl.store(OUT + dst[:, None] + v[None, :], o, (pos[:, None] < T) & (v[None, :] < V))
            ke = tl.load(KE + rows * D + d[None, :], d[None, :] < D, 0)
            decay = tl.load(END_SCALE + j * D + d, d < D, 0)
            s = decay[:, None] * s + tl.dot(tl.trans(ke), u.to(tl.bfloat16))
        if not REPLAY:
            tl.store(END + bh * D * V + addr, s, mask)

    @triton.jit(do_not_specialize=["NC"])
    def _reverse(
        WZ,
        KE,
        QS,
        A,
        END_SCALE,
        DO,
        DEND,
        DNEXT,
        DU,
        DINIT,
        NC,
        C: tl.constexpr,
        D: tl.constexpr,
        V: tl.constexpr,
        BD: tl.constexpr,
        BV: tl.constexpr,
    ):
        bh = tl.program_id(0)
        v = tl.program_id(1) * BV + tl.arange(0, BV)
        d = tl.arange(0, BD)
        t = tl.arange(0, C)
        addr = d[:, None] * V + v[None, :]
        mask = (d[:, None] < D) & (v[None, :] < V)
        s = tl.load(DEND + bh * D * V + addr, mask, 0).to(tl.float32)
        for i in tl.range(NC, loop_unroll_factor=1):
            j = (bh + 1) * NC - 1 - i
            rows = j * C + t[:, None]
            tl.store(DNEXT + j * D * V + addr, s, mask)
            do = tl.load(DO + rows * V + v[None, :], v[None, :] < V, 0)
            qs = tl.load(QS + rows * D + d[None, :], d[None, :] < D, 0)
            p = tl.load(A + rows * C + t[None, :])
            w = tl.load(WZ + rows * (D + V) + d[None, :], d[None, :] < D, 0)
            ke = tl.load(KE + rows * D + d[None, :], d[None, :] < D, 0)
            du = tl.dot(tl.trans(p), do) + tl.dot(ke, s.to(tl.bfloat16))
            tl.store(DU + rows * V + v[None, :], du, v[None, :] < V)
            decay = tl.load(END_SCALE + j * D + d, d < D, 0)
            s = decay[:, None] * s + tl.dot(tl.trans(qs), do) - tl.dot(tl.trans(w), du.to(tl.bfloat16))
        tl.store(DINIT + bh * D * V + addr, s, mask)

    @triton.jit
    def _gram_vjp(
        Q,
        K,
        G,
        B,
        DL,
        DA,
        DQ,
        DK,
        DG,
        C: tl.constexpr,
        D: tl.constexpr,
        CHANNEL: tl.constexpr,
        BD: tl.constexpr,
        BT: tl.constexpr,
    ):
        j, tile = tl.program_id(0), tl.program_id(1)
        pos = tl.arange(0, BT)
        i = tile * BT + pos
        d = tl.arange(0, BD)
        ix = (j * C + i[:, None]) * D + d[None, :]
        qi = tl.load(Q + ix, d[None, :] < D, 0).to(tl.float32)
        ki = tl.load(K + ix, d[None, :] < D, 0).to(tl.float32)
        bi = tl.load(B + j * C + i)
        if CHANNEL:
            gi = tl.load(G + ix, d[None, :] < D, 0)
        else:
            gi = tl.load(G + j * C + i)
        dq = tl.full((BT, BD), 0.0, tl.float32)
        dk_left = tl.full((BT, BD), 0.0, tl.float32)
        dk_right = tl.full((BT, BD), 0.0, tl.float32)
        for other in tl.static_range(C // BT):
            t = other * BT + pos
            tx = (j * C + t[:, None]) * D + d[None, :]
            kt = tl.load(K + tx, d[None, :] < D, 0).to(tl.float32)
            if CHANNEL:
                gt = tl.load(G + tx, d[None, :] < D, 0)
            else:
                gt = tl.load(G + j * C + t)
            if tile >= other:
                loc = (j * C + i[:, None]) * C + t[None, :]
                l = tl.where(i[:, None] > t[None, :], tl.load(DL + loc) * bi[:, None], 0.0)
                a = tl.where(i[:, None] >= t[None, :], tl.load(DA + loc), 0.0)
                if CHANNEL:
                    anchor = tl.where(tile == other, other * BT, other * BT + BT - 1)
                    pivot = tl.load(G + (j * C + anchor) * D + d, d < D, 0)
                    right = (kt * tl.exp(pivot[None, :] - gt)).to(tl.bfloat16)
                    left = tl.exp(gi - pivot[None, :])
                    dq += tl.dot(a.to(tl.bfloat16), right) * left
                    dk_left += tl.dot(l.to(tl.bfloat16), right) * left
                else:
                    ratio = tl.exp(tl.where(i[:, None] >= t[None, :], gi[:, None] - gt[None, :], 0.0))
                    dq += tl.dot((a * ratio).to(tl.bfloat16), kt.to(tl.bfloat16))
                    dk_left += tl.dot((l * ratio).to(tl.bfloat16), kt.to(tl.bfloat16))
            if tile <= other:
                loc = (j * C + t[None, :]) * C + i[:, None]
                bt = tl.load(B + j * C + t)
                l = tl.where(i[:, None] < t[None, :], tl.load(DL + loc) * bt[None, :], 0.0)
                a = tl.where(i[:, None] <= t[None, :], tl.load(DA + loc), 0.0)
                qt = tl.load(Q + tx, d[None, :] < D, 0).to(tl.float32)
                if CHANNEL:
                    anchor = tl.where(tile == other, tile * BT, tile * BT + BT - 1)
                    pivot = tl.load(G + (j * C + anchor) * D + d, d < D, 0)
                    left = tl.exp(gt - pivot[None, :])
                    right = tl.exp(pivot[None, :] - gi)
                    dk_right += (
                        tl.dot(l.to(tl.bfloat16), (kt * left).to(tl.bfloat16))
                        + tl.dot(a.to(tl.bfloat16), (qt * left).to(tl.bfloat16))
                    ) * right
                else:
                    ratio = tl.exp(tl.where(i[:, None] <= t[None, :], gt[None, :] - gi[:, None], 0.0))
                    dk_right += tl.dot((l * ratio).to(tl.bfloat16), kt.to(tl.bfloat16))
                    dk_right += tl.dot((a * ratio).to(tl.bfloat16), qt.to(tl.bfloat16))
        tl.store(DQ + ix, dq, d[None, :] < D)
        tl.store(DK + ix, dk_left + dk_right, d[None, :] < D)
        dg = qi * dq + ki * (dk_left - dk_right)
        if CHANNEL:
            tl.store(DG + ix, dg, d[None, :] < D)
        else:
            tl.store(DG + j * C + i, tl.sum(dg, 1))

    @triton.jit
    def _finish(
        Q,
        K,
        PREFIX,
        B,
        DQS,
        DBKS,
        DKE,
        STATES,
        DNEXT,
        DQ,
        DK,
        DG,
        PART_G,
        PART_B,
        C: tl.constexpr,
        D: tl.constexpr,
        CHANNEL: tl.constexpr,
        ND: tl.constexpr,
        BD: tl.constexpr,
        VW: tl.constexpr,
        BV: tl.constexpr,
    ):
        j, tile = tl.program_id(0), tl.program_id(1)
        t = tl.arange(0, C)
        d = tile * BD + tl.arange(0, BD)
        row = j * C + t
        ix = row[:, None] * D + d[None, :]
        if CHANNEL:
            p = tl.load(PREFIX + ix, d[None, :] < D, 0)
            end = tl.load(PREFIX + (j * C + C - 1) * D + d, d < D, 0)
            dg = tl.load(DG + ix, d[None, :] < D, 0)
        else:
            p = tl.load(PREFIX + row)[:, None]
            end = tl.load(PREFIX + j * C + C - 1)
            dg = tl.load(DG + row)
        a = tl.exp(p)
        e = tl.exp(end - p)
        q = tl.load(Q + ix, d[None, :] < D, 0).to(tl.float32)
        k = tl.load(K + ix, d[None, :] < D, 0).to(tl.float32)
        b = tl.load(B + row)
        dqs = tl.load(DQS + ix, d[None, :] < D, 0)
        dbks = tl.load(DBKS + ix, d[None, :] < D, 0)
        dke = tl.load(DKE + ix, d[None, :] < D, 0)
        dq = tl.load(DQ + ix, d[None, :] < D, 0) + dqs * a
        dk = tl.load(DK + ix, d[None, :] < D, 0) + dbks * (b[:, None] * a) + dke * e
        tl.store(DQ + ix, dq, d[None, :] < D)
        tl.store(DK + ix, dk, d[None, :] < D)
        v = tl.arange(0, BV)
        state_addr = (j * D + d[:, None]) * VW + v[None, :]
        state_mask = (d[:, None] < D) & (v[None, :] < VW)
        carry_grad = tl.sum(
            tl.load(STATES + state_addr, state_mask, 0) * tl.load(DNEXT + state_addr, state_mask, 0), 1
        )
        tail = tl.sum(dke * (k * e), 0) + carry_grad * tl.exp(end)
        dx = dqs * (q * a) + dbks * ((b[:, None] * k) * a) - dke * (k * e)
        if CHANNEL:
            lg = tl.cumsum(dg + dx, 0, reverse=True) + tail[None, :]
            tl.store(DG + ix, lg, d[None, :] < D)
        else:
            lg = tl.cumsum(tl.where(tile == 0, dg, 0.0) + tl.sum(dx, 1), 0, reverse=True) + tl.sum(tail, 0)
            tl.store(PART_G + row * ND + tile, lg)
        tl.store(PART_B + row * ND + tile, tl.sum(dbks * (k * a), 1))

    @triton.jit(do_not_specialize=["T", "NC", "VSB", "VST", "VSH", "VSD"])
    def _finish_rates(
        V,
        B,
        KK,
        DR,
        DL,
        PART_G,
        PART_B,
        DG,
        DV,
        DB,
        T,
        NC,
        VSB,
        VST,
        VSH,
        VSD,
        H: tl.constexpr,
        C: tl.constexpr,
        VW: tl.constexpr,
        CHANNEL: tl.constexpr,
        ND: tl.constexpr,
        BP: tl.constexpr,
        BV: tl.constexpr,
        BT: tl.constexpr,
    ):
        tile = tl.program_id(0)
        row = tile * BT + tl.arange(0, BT)
        v = tl.arange(0, BV)
        parts = tl.arange(0, BP)
        b = tl.load(B + row)
        vi = row[:, None] * VW + v[None, :]
        dr = tl.load(DR + vi, v[None, :] < VW, 0)
        chunk = row // C
        bh = chunk // NC
        batch, head = bh // H, bh % H
        pos = (chunk % NC) * C + row % C
        raw = batch * VSB + pos * VST + head * VSH
        output_row = (batch * T + pos) * H + head
        vals = tl.load(V + raw[:, None] + v[None, :] * VSD, (pos[:, None] < T) & (v[None, :] < VW), 0).to(
            tl.float32
        )
        tl.store(
            DV + output_row[:, None] * VW + v[None, :], b[:, None] * dr, (pos[:, None] < T) & (v[None, :] < VW)
        )
        loc = row[:, None] * C + tl.arange(0, C)[None, :]
        col = tl.arange(0, C)
        upper = ((row[:, None] // C) * C + col[None, :]) * C + row[:, None] % C
        dl = tl.load(DL + loc) * tl.load(KK + upper, row[:, None] % C > col[None, :], 0.0)
        db = tl.sum(tl.load(PART_B + row[:, None] * ND + parts[None, :], parts[None, :] < ND, 0), 1)
        db += tl.sum(dr * vals, 1) + tl.sum(dl, 1)
        tl.store(DB + output_row, db, pos < T)
        if not CHANNEL:
            dg = tl.sum(tl.load(PART_G + row[:, None] * ND + parts[None, :], parts[None, :] < ND, 0), 1)
            tl.store(DG + output_row, dg, pos < T)

    @triton.jit(do_not_specialize=["T", "SB", "ST", "SH", "SD"])
    def _qk_norm(
        Q,
        K,
        QN,
        KN,
        T,
        HK: tl.constexpr,
        HV: tl.constexpr,
        D: tl.constexpr,
        EPS: tl.constexpr,
        SB,
        ST,
        SH,
        SD,
        BT: tl.constexpr,
        BD: tl.constexpr,
    ):
        block, head, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        t = block * BT + tl.arange(0, BT)
        d = tl.arange(0, BD)
        ij = b * SB + t[:, None] * ST + head * SH + d[None, :] * SD
        valid = (t[:, None] < T) & (d[None, :] < D)
        q = tl.load(Q + ij, valid, 0).to(tl.float32)
        k = tl.load(K + ij, valid, 0).to(tl.float32)
        q *= tl.rsqrt(tl.sum(q * q, 1) + EPS)[:, None] * (D**-0.5)
        k *= tl.rsqrt(tl.sum(k * k, 1) + EPS)[:, None]
        for rep in tl.static_range(HV // HK):
            dst = ((b * HV + head * (HV // HK) + rep) * T + t[:, None]) * D + d[None, :]
            tl.store(QN + dst, q, valid)
            tl.store(KN + dst, k, valid)

    @triton.jit(do_not_specialize=["T", "SB", "ST", "SH", "SD"])
    def _qk_norm_vjp(
        Q,
        K,
        DQN,
        DKN,
        DQ,
        DK,
        T,
        HK: tl.constexpr,
        HV: tl.constexpr,
        D: tl.constexpr,
        EPS: tl.constexpr,
        SB,
        ST,
        SH,
        SD,
        BT: tl.constexpr,
        BD: tl.constexpr,
    ):
        block, head, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        t = block * BT + tl.arange(0, BT)
        d = tl.arange(0, BD)
        ij = b * SB + t[:, None] * ST + head * SH + d[None, :] * SD
        valid = (t[:, None] < T) & (d[None, :] < D)
        q = tl.load(Q + ij, valid, 0).to(tl.float32)
        k = tl.load(K + ij, valid, 0).to(tl.float32)
        dq = tl.full((BT, BD), 0.0, tl.float32)
        dk = tl.full((BT, BD), 0.0, tl.float32)
        for rep in tl.static_range(HV // HK):
            src = ((b * HV + head * (HV // HK) + rep) * T + t[:, None]) * D + d[None, :]
            dq += tl.load(DQN + src, valid, 0).to(tl.float32)
            dk += tl.load(DKN + src, valid, 0).to(tl.float32)
        iq = tl.rsqrt(tl.sum(q * q, 1) + EPS)
        ik = tl.rsqrt(tl.sum(k * k, 1) + EPS)
        q *= iq[:, None]
        k *= ik[:, None]
        dst = ((b * T + t[:, None]) * HK + head) * D + d[None, :]
        tl.store(DQ + dst, (dq - q * tl.sum(dq * q, 1)[:, None]) * (iq[:, None] * (D**-0.5)), valid)
        tl.store(DK + dst, (dk - k * tl.sum(dk * k, 1)[:, None]) * ik[:, None], valid)


class _NormalizedQK(torch.autograd.Function):
    """Fuse FP32 norms with grouped-head expansion; keep BF16 Tensor Core inputs."""

    @staticmethod
    def forward(ctx, q, k, value_heads, eps):
        b, t, hk, d = q.shape
        # Produce a head-local backing store for 64-row panels while exposing [B,T,H,D].
        qn = q.new_empty((b, value_heads, t, d), dtype=torch.bfloat16).transpose(1, 2)
        kn = torch.empty_like(qn)
        _qk_norm[(triton.cdiv(t, 16), hk, b)](
            q, k, qn, kn, t, hk, value_heads, d, eps, *q.stride(), 16, triton.next_power_of_2(d)
        )
        # q and k are disjoint views of the same short-convolution output.
        # Recompute both inverse lengths from this BF16 storage in the VJP.
        ctx.save_for_backward(q, k)
        ctx.eps = eps
        return qn, kn

    @staticmethod
    def backward(ctx, dqn, dkn):
        q, k = ctx.saved_tensors
        b, t, hk, d = q.shape
        dq = torch.empty_like(q, memory_format=torch.contiguous_format)
        dk = torch.empty_like(dq)
        _qk_norm_vjp[(triton.cdiv(t, 16), hk, b)](
            q,
            k,
            dqn.transpose(1, 2).contiguous(),
            dkn.transpose(1, 2).contiguous(),
            dq,
            dk,
            t,
            hk,
            dqn.size(2),
            d,
            ctx.eps,
            *q.stride(),
            16,
            triton.next_power_of_2(d),
        )
        return dq, dk, None, None


def _pack(x, c):
    """Pad the final block, then pack consecutive head-local rows for Tensor Cores."""
    b, t, h, d = x.shape
    nc = triton.cdiv(t, c)
    x = x.transpose(1, 2)
    if nc * c != t:
        x = F.pad(x, (0, 0, 0, nc * c - t))
    return x.contiguous().view(b * h * nc, c, d)


def _unpack(x, batch, length, heads):
    return x.reshape(batch, heads, -1, x.shape[-1])[:, :, :length].transpose(1, 2)


def _factors(q, k, v, g, beta, packed=None, scores=None):
    m, c, d = q.shape
    _, t, h, dv = v.shape
    nc = triton.cdiv(t, c)
    bp = beta.new_empty(m, c, 1)
    channel = g.size(-1) != 1
    bd = max(16, triton.next_power_of_2(d))
    bv = max(16, triton.next_power_of_2(dv))
    p = g.new_empty(m, c, g.size(-1), dtype=torch.float32)
    qs = torch.empty_like(q, dtype=torch.bfloat16)
    ke = torch.empty_like(qs)
    rhs = q.new_empty(m, c, d + dv, dtype=torch.bfloat16)
    end = q.new_empty(m, d, dtype=torch.float32)
    _prepare[(m,)](
        q,
        k,
        v,
        g,
        beta,
        p,
        qs,
        ke,
        rhs,
        end,
        bp,
        t,
        nc,
        *v.stride(),
        *g.stride(),
        *beta.stride(),
        h,
        c,
        d,
        dv,
        channel,
        bd,
        bv,
        num_warps=8,
    )
    if packed is None:
        packed = q.new_empty(m, c, c, dtype=torch.float32)
        scores = torch.empty_like(packed, dtype=torch.bfloat16)
        bt = 16 if channel else c
        tiles = c // bt
        _gram[(m, tiles * (tiles + 1) // 2)](q, k, p, packed, scores, c, d, channel, bd, bt, num_warps=8)
        _unit_factor[(m,)](packed, bp, c, c.bit_length() - 1, num_warps=4)
    wz = torch.empty_like(rhs)
    _unit_solve[(m, triton.cdiv(d + dv, 64))](packed, rhs, wz, wz, c, d + dv, False, 64, num_warps=4)
    return p, qs, ke, end, packed, scores, wz, bp


@torch.library.custom_op("pace::chunk_wy", mutates_args=())
def _wy_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial: torch.Tensor,
    c: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, h, d = q.shape
    dv = v.size(-1)
    qp, kp = _pack(q, c), _pack(k, c)
    _, qs, ke, decay, packed, a, wz, _ = _factors(qp, kp, v, g, beta)
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    end = torch.empty_like(initial, memory_format=torch.contiguous_format)
    # In production forward the only FP32 state is live on the CTA. Chunk
    # boundaries and the innovations are recomputed locally during backward.
    # Small inference and MoE batches need a second wave of independent value tiles.
    tile_v = 16 if b * h < 32 else 32
    _scan[(b * h, triton.cdiv(dv, tile_v))](
        wz,
        ke,
        qs,
        a,
        decay,
        initial.contiguous(),
        end,
        out,
        out,
        end,
        t,
        triton.cdiv(t, c),
        h,
        c,
        d,
        dv,
        max(16, triton.next_power_of_2(d)),
        tile_v,
        False,
        num_warps=4 if tile_v == 16 else 8,
    )
    return out, end, packed, a


@_wy_forward.register_fake
def _chunk_wy_fake(q, k, v, g, beta, initial, c):
    b, t, h, _ = q.shape
    shape = (b * h * ((t + c - 1) // c), c, c)
    return (
        torch.empty_like(v, memory_format=torch.contiguous_format),
        torch.empty_like(initial, memory_format=torch.contiguous_format),
        q.new_empty(shape, dtype=torch.float32),
        q.new_empty(shape, dtype=torch.bfloat16),
    )


def _chunk_wy(q, k, v, g, beta, initial, c):
    out, end, _, _ = _wy_forward(q, k, v, g, beta, initial, c)
    return out, end


def _tc(x, y):
    return torch.bmm(x.to(torch.bfloat16), y.to(torch.bfloat16), out_dtype=torch.float32)


@torch.library.custom_op("pace::chunk_wy_vjp", mutates_args=())
def _chunk_wy_vjp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial: torch.Tensor,
    packed: torch.Tensor,
    scores: torch.Tensor,
    grad: torch.Tensor,
    dend: torch.Tensor,
    c: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, h, d = q.shape
    dv = v.size(-1)
    nc = triton.cdiv(t, c)
    m = b * h * nc
    qp, kp = _pack(q, c), _pack(k, c)
    p, qs, ke, decay, kk, a, wz, bp = _factors(qp, kp, v, g, beta, packed, scores)
    bd = max(16, triton.next_power_of_2(d))
    bv = max(16, triton.next_power_of_2(dv))
    tile_v = 16 if b * h < 32 else 32
    warps = 4 if tile_v == 16 else 8
    grid = (b * h, triton.cdiv(dv, tile_v))
    starts = initial.new_empty(m, d, dv)
    u = v.new_empty(m, c, dv, dtype=torch.bfloat16)
    do = _pack(grad.to(torch.bfloat16), c)
    dinit = torch.empty_like(initial, memory_format=torch.contiguous_format)
    _scan[grid](
        wz,
        ke,
        qs,
        a,
        decay,
        initial.contiguous(),
        starts,
        u,
        do,
        dinit,
        t,
        nc,
        h,
        c,
        d,
        dv,
        bd,
        tile_v,
        True,
        num_warps=warps,
    )
    dn = torch.empty_like(starts)
    du = torch.empty_like(u, dtype=torch.float32)
    _reverse[grid](
        wz, ke, qs, a, decay, do, dend.contiguous(), dn, du, dinit, nc, c, d, dv, bd, tile_v, num_warps=warps
    )
    del wz, qs, ke, a, decay
    dr = torch.empty_like(du)
    drneg = torch.empty_like(du, dtype=torch.bfloat16)
    # U solves (I + beta KK) U = beta (V - K_start S_in).
    # This transpose solve accounts for both triangular operands in one VJP.
    _unit_solve[(m, triton.cdiv(dv, 64))](kk, du, dr, drneg, c, dv, True, 64, num_warps=4)
    del du
    dl = _tc(drneg, u.mT)
    da = _tc(do, u.mT)
    starts_t = starts.to(torch.bfloat16).mT
    dqs = _tc(do, starts_t)
    dbks = _tc(drneg, starts_t)
    del starts_t, drneg
    dke = _tc(u, dn.mT)
    del u, do
    dq, dk = torch.empty_like(qp, dtype=torch.float32), torch.empty_like(kp, dtype=torch.float32)
    dg = torch.empty_like(p)
    db = torch.empty_like(beta, memory_format=torch.contiguous_format)
    dvout = torch.empty_like(v, memory_format=torch.contiguous_format)
    channel = p.size(-1) != 1
    bt = 16
    _gram_vjp[(m, c // bt)](qp, kp, p, bp, dl, da, dq, dk, dg, c, d, channel, bd, bt, num_warps=8 if channel else 4)
    # Smaller channel tiles permit three or four independent finish CTAs per SM90.
    finish_width = 16
    nd = triton.cdiv(d, finish_width)
    partial_b = bp.new_empty(m, c, nd)
    partial_g = dg if channel else torch.empty_like(partial_b)
    _finish[(m, nd)](
        qp,
        kp,
        p,
        bp,
        dqs,
        dbks,
        dke,
        starts,
        dn,
        dq,
        dk,
        dg,
        partial_g,
        partial_b,
        c,
        d,
        channel,
        nd,
        finish_width,
        dv,
        bv,
        num_warps=4,
    )
    dgout = dg if channel else torch.empty_like(g, memory_format=torch.contiguous_format)
    _finish_rates[(m * c // 8,)](
        v,
        bp,
        kk,
        dr,
        dl,
        partial_g,
        partial_b,
        dgout,
        dvout,
        db,
        t,
        nc,
        *v.stride(),
        h,
        c,
        dv,
        channel,
        nd,
        triton.next_power_of_2(nd),
        bv,
        8,
    )
    return (
        _unpack(dq.to(q.dtype), b, t, h),
        _unpack(dk.to(k.dtype), b, t, h),
        dvout,
        _unpack(dg, b, t, h).to(g.dtype).contiguous() if channel else dgout,
        db,
        dinit,
    )


@_chunk_wy_vjp.register_fake
def _chunk_wy_vjp_fake(q, k, v, g, beta, initial, packed, scores, grad, dend, c):
    b, t, h, d = q.shape
    padded_t = ((t + c - 1) // c) * c
    grad_shape = (b, h, padded_t, d)
    dq = q.new_empty(grad_shape)[:, :, :t].transpose(1, 2)
    dk = k.new_empty(grad_shape)[:, :, :t].transpose(1, 2)
    return (dq, dk, *(torch.empty_like(x, memory_format=torch.contiguous_format) for x in (v, g, beta, initial)))


def _save_wy(ctx, inputs, output):
    *tensors, ctx.chunk = inputs
    packed, scores = output[2:]
    # At T=2048 these two saved factors cost 6 bytes per chunk-matrix element.
    # K/V state and innovations still replay in backward.
    ctx.mark_non_differentiable(packed, scores)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*tensors, packed, scores)


def _backward_wy(ctx, grad, dend, dpacked, dscores):
    if grad is None:
        grad = torch.zeros_like(ctx.saved_tensors[2])
    if dend is None:
        dend = torch.zeros_like(ctx.saved_tensors[5])
    return (*_chunk_wy_vjp(*ctx.saved_tensors, grad, dend, ctx.chunk), None)


_wy_forward.register_autograd(_backward_wy, setup_context=_save_wy)


def _cpu_unit_solve(lower, rhs):
    """Combine independent unit-lower blocks by doubling their width without pivoting."""
    width = lower.size(-1)
    padded = 1 << (width - 1).bit_length()
    if padded != width:
        lower = F.pad(lower, (0, padded - width, 0, padded - width))
    inverse = lower.new_ones(*lower.shape[:-2], padded, 1, 1)
    indices = torch.arange(padded, device=lower.device)
    span = 1
    while span < padded:
        groups = indices.view(-1, 2, span)
        below = lower[..., groups[:, 1, :, None], groups[:, 0, None, :]]
        first, second = inverse[..., ::2, :, :], inverse[..., 1::2, :, :]
        upper = torch.cat((first, torch.zeros_like(first)), dim=-1)
        bottom = torch.cat((-(second @ below @ first), second), dim=-1)
        inverse = torch.cat((upper, bottom), dim=-2)
        span *= 2
    return inverse[..., 0, :width, :width] @ rhs


def _cpu_wy(q, k, v, log_decay, beta, initial, c):
    """Independent FP32/FP64 expression of the block-triangular system."""
    b, length, heads, d = q.shape
    nc = (length + c - 1) // c

    def blocks(x):
        return F.pad(x.transpose(1, 2).to(initial.dtype), (0, 0, 0, nc * c - length)).reshape(b, heads, nc, c, -1)

    q, k, v, rates = map(blocks, (q, k, v, beta.unsqueeze(-1)))
    prefix = blocks(log_decay).cumsum(-2)
    causal = torch.ones(c, c, device=q.device, dtype=torch.bool).tril()
    if prefix.size(-1) == 1:
        ratio = (prefix - prefix.mT).masked_fill(~causal, 0.0).exp() * causal
        kk = (k @ k.mT) * ratio
        qk = (q @ k.mT) * ratio
    else:
        # Vectorized within each chunk, with bounded work space for CPU verification.
        ratio = (prefix.unsqueeze(-2) - prefix.unsqueeze(-3)).masked_fill(~causal[..., None], 0.0).exp()
        decayed = ratio * k.unsqueeze(-3)
        kk = (k.unsqueeze(-2) * decayed).sum(-1)
        qk = (q.unsqueeze(-2) * decayed).sum(-1) * causal
    ks, qs = k * prefix.exp(), q * prefix.exp()
    rhs = rates * torch.cat((ks, v), -1)
    w, z = _cpu_unit_solve((rates * kk).tril(-1), rhs).split((d, v.size(-1)), -1)
    end = prefix[..., -1:, :]
    ke = k * (end - prefix).exp()
    s = initial
    outputs = []
    for j in range(nc):
        u = z[:, :, j] - w[:, :, j] @ s
        outputs.append(qs[:, :, j] @ s + qk[:, :, j] @ u)
        s = end[:, :, j].squeeze(-2).exp().unsqueeze(-1) * s + ke[:, :, j].mT @ u
    return torch.cat(outputs, 2)[:, :, :length].transpose(1, 2), s


def chunk_delta_rule(q, k, v, log_decay, beta, state=None, chunk_size=64):
    """[B,T,H,D]; output includes the current token's write; q includes scale."""
    b, length, heads, d = q.shape
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    initial = q.new_zeros(b, heads, d, v.size(-1), dtype=dtype) if state is None else state
    if length == 1:
        q1, k1, v1 = q[:, 0].to(dtype), k[:, 0].to(dtype), v[:, 0].to(dtype)
        decayed = log_decay[:, 0].to(dtype).exp().unsqueeze(-1) * initial
        innovation = beta[:, 0, :, None].to(dtype) * (v1 - (k1.unsqueeze(-1) * decayed).sum(-2))
        final = decayed + k1.unsqueeze(-1) * innovation.unsqueeze(-2)
        return (q1.unsqueeze(-1) * final).sum(-2).unsqueeze(1).to(v.dtype), final
    if q.is_cuda:
        panel = max(16, triton.next_power_of_2(chunk_size))
        if panel != chunk_size:
            # Padded slots have zero rate and zero log-decay, so they leave the
            # state unchanged while retaining the requested chunk boundaries.
            nc = triton.cdiv(length, chunk_size)

            def pad_rows(x):
                raw = F.pad(x, (0, 0, 0, 0, 0, nc * chunk_size - length)).reshape(b, nc, chunk_size, heads, -1)
                return F.pad(raw, (0, 0, 0, 0, 0, panel - chunk_size)).reshape(b, nc * panel, heads, -1)

            q, k, v, log_decay = map(pad_rows, (q, k, v, log_decay))
            beta = pad_rows(beta.unsqueeze(-1)).squeeze(-1)
            y, final = _chunk_wy(q, k, v, log_decay, beta, initial, panel)
            y = y.reshape(b, nc, panel, heads, -1)[:, :, :chunk_size]
            return y.reshape(b, nc * chunk_size, heads, -1)[:, :length], final
        return _chunk_wy(q, k, v, log_decay, beta, initial, chunk_size)
    out, final = _cpu_wy(q, k, v, log_decay, beta, initial, chunk_size)
    return out.to(v.dtype), final


class DeltaAttention(nn.Module):
    def __init__(self, hidden, key_heads, value_heads, head_dim, *, kind="gdn", core=False, eps=1e-6):
        super().__init__()
        self.key_heads, self.value_heads, self.head_dim = key_heads, value_heads, head_dim
        self.kind, self.core, self.eps = kind, core, eps
        k, v = key_heads * head_dim, value_heads * head_dim
        self.qkv = nn.Linear(hidden, 2 * k + v, bias=False)
        self.conv = nn.Conv1d(2 * k + v, 2 * k + v, 4, groups=2 * k + v, bias=False)
        self.beta_proj = nn.Linear(hidden, value_heads, bias=False)
        if kind == "kda":
            self.decay_proj = nn.Sequential(
                nn.Linear(hidden, head_dim, bias=False), nn.Linear(head_dim, v, bias=False)
            )
            self.output_gate = nn.Sequential(
                nn.Linear(hidden, head_dim, bias=False), nn.Linear(head_dim, v, bias=False)
            )
        else:
            self.decay_proj = nn.Linear(hidden, value_heads, bias=False)
            self.output_gate = nn.Linear(hidden, v, bias=False)
        self.A_log = nn.Parameter(torch.zeros(value_heads))
        self.dt_bias = nn.Parameter(torch.zeros(v if kind == "kda" else value_heads))
        self.output_norm = RMSNorm(head_dim, eps)
        self.out = nn.Linear(v, hidden, bias=False)
        if core:
            self.value_gate = nn.Linear(hidden, value_heads, bias=False)

    def forward(self, x, lexical=None, cache=None):
        b, t, _ = x.shape
        h, hk, d = self.value_heads, self.key_heads, self.head_dim
        qkv = causal_depthwise(self.qkv(x), self.conv.weight, cache)
        q, k, v = qkv.split((hk * d, hk * d, h * d), dim=-1)
        q, k, v = q.reshape(b, t, hk, d), k.reshape(b, t, hk, d), v.reshape(b, t, h, d)
        if self.core:
            v = v + self.value_gate(x).sigmoid().unsqueeze(-1) * lexical.reshape_as(v)
        if x.is_cuda:
            q, k = _NormalizedQK.apply(q, k, h, self.eps)
        else:
            q, k = q.float(), k.float()
            q = (q * (q.square().sum(-1, keepdim=True) + self.eps).rsqrt()) * d**-0.5
            k = k * (k.square().sum(-1, keepdim=True) + self.eps).rsqrt()
            if h != hk:
                q, k = q.repeat_interleave(h // hk, dim=2), k.repeat_interleave(h // hk, dim=2)
        log_decay, beta = self._rates(x)
        initial = cache.get("state") if cache is not None else None
        with torch.autocast(device_type=x.device.type, enabled=False):
            out, final = chunk_delta_rule(q, k, v, log_decay, beta, initial)
        if cache is not None:
            cache["state"] = final
        return self._output(out, x), x.new_zeros((), dtype=torch.float32)

    def _rates(self, x):
        b, t, _ = x.shape
        h, d = self.value_heads, self.head_dim
        beta = self.beta_proj(x).float().sigmoid()
        g = self.decay_proj(x).float() + self.dt_bias.float()
        a = self.A_log.float().exp()
        if self.kind == "kda":
            log_decay = -5 * torch.sigmoid(a[:, None] * g.reshape(b, t, h, d))
        else:
            log_decay = -(a * F.softplus(g)).unsqueeze(-1)
        return log_decay, beta

    def forward_infer(self, x, lexical, cache, *, start, mode):
        if cache is None:
            return self.forward(x, lexical)
        if start is None and x.is_cuda and mode == "optimized":
            key = f"{x.device}/{x.dtype}/B{x.size(0)}"
            if not hasattr(self, "_infer_delta_plans"):
                self._infer_delta_plans = {}
            if key not in self._infer_delta_plans:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("warm the Delta decode geometry before graph capture")
                self._infer_delta_plans[key] = self._qualify_decode(x, lexical, cache)
            if self._infer_delta_plans[key]["selected"] == "fused":
                return self._decode_fused(x, lexical, cache)
        # A local descriptor lets the reference implementation return its final
        # state while keeping the long-lived graph storage addresses invariant.
        local = {"state": cache["state"], "conv": cache["conv"]}
        result = self.forward(x, lexical, local)
        cache["state"].copy_(local["state"])
        cache["conv"].copy_(local["conv"])
        return result

    def _qualify_decode(self, x, lexical, cache):
        ref = {name: cache[name].clone() for name in ("state", "conv")}
        fast = {name: buf.clone() for name, buf in ref.items()}
        fast["pos_gpu"] = cache["pos_gpu"]
        for step, sample in enumerate((x, -x)):
            expected, _ = self.forward(sample, lexical, ref)
            actual, _ = self._decode_fused(sample, lexical, fast)
            # The second input consumes a nonzero recurrent state. Compare the
            # next state as well as the result after its output projection.
            for name, a, b in (("state", ref["state"], fast["state"]), ("conv", ref["conv"], fast["conv"]),
                               ("output", expected, actual)):
                if not _numerically_close(b, a):
                    return {"selected": "eager", "reason": f"{name} exceeds tolerance on qualification step {step + 1}"}
        return {"selected": "fused", "reason": "state, conv and output meet tolerance on both qualification steps"}

    def _decode_fused(self, x, lexical, cache):
        from pace.core.modules import conv_infer

        b, hk, h, d = x.size(0), self.key_heads, self.value_heads, self.head_dim
        qkv = conv_infer(self.qkv(x), self.conv.weight, cache["conv"], cache["pos_gpu"], start=None)
        q, k, v = qkv.split((hk * d, hk * d, h * d), -1)
        v = v.reshape(b, 1, h, d)
        if self.core:
            v = v + self.value_gate(x).sigmoid().unsqueeze(-1) * lexical.reshape_as(v)
        out = torch.empty((b, 1, h, d), dtype=v.dtype, device=x.device)
        channel = self.kind == "kda"
        bd, bv = triton.next_power_of_2(d), 16
        _delta_decode_step[(b * h, triton.cdiv(d, bv))](
            q, k, v, self.beta_proj(x), self.decay_proj(x), self.A_log, self.dt_bias, cache["state"], out,
            q.stride(0), v.stride(0), hk, h, d, channel, self.eps, bd, bv, enable_fp_fusion=False
        )
        gated = torch.empty_like(out)
        _delta_output_infer[(b * h,)](
            out, self.output_gate(x), self.output_norm.weight, gated, d, channel, self.eps, bd,
            enable_fp_fusion=False
        )
        return self.out(gated.flatten(-2)), x.new_zeros((), dtype=torch.float32)

    def _output(self, out, x):
        gate = self.output_gate(x).view_as(out)
        gate = gate.sigmoid() if self.kind == "kda" else F.silu(gate)
        return self.out((self.output_norm(out) * gate).flatten(-2))
