"""Shared trainable components. Tensor layouts and cache ownership are explicit at call sites."""

import importlib.util
import math
import threading
import time
from functools import wraps

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _exact_inference(reference):
    """Choose a pure tensor implementation once per layout, before capture."""
    def layout(x):
        if isinstance(x, torch.Tensor):
            return (x.device, x.dtype, x.shape, x.stride())
        return tuple(map(layout, x)) if isinstance(x, tuple) else x

    def close(a, b):
        if isinstance(a, tuple):
            return isinstance(b, tuple) and len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
        return _numerically_close(a, b) if isinstance(a, torch.Tensor) else a is b

    def decorate(kernel):
        @wraps(kernel)
        def dispatch(module, x, *args, **kwargs):
            if not x.is_cuda:
                return kernel(module, x, *args, **kwargs)
            plans = module.__dict__.setdefault("infer_math_plans", {})
            key = (kernel.__name__, layout(x), layout(args), tuple(kwargs.items()))
            if key not in plans:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(f"{kernel.__qualname__} needs warmup before graph capture")
                expected = reference(module, x, *args, **kwargs)
                actual = kernel(module, x, *args, **kwargs)
                plans[key] = close(actual, expected)
                return actual if plans[key] else expected
            fn = kernel if plans[key] else reference
            return fn(module, x, *args, **kwargs)
        return dispatch
    return decorate


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        v = x.float()
        return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)

    @_exact_inference(lambda mod, x: mod(x))
    def forward_infer(self, x):
        if not x.is_cuda:
            return self(x)
        x = x.contiguous()
        width = x.size(-1)
        y = torch.empty_like(x)
        _rms_infer[(x.numel() // width,)](x, self.weight, y, width, self.eps, triton.next_power_of_2(width),
                                         enable_fp_fusion=False)
        return y


class RoPE(nn.Module):
    def __init__(self, head_dim, fraction=1.0, theta=10000.0, fope_heads=0):
        super().__init__()
        self.width = 2 * int(head_dim * fraction / 2)
        inv = theta ** (-torch.arange(0, self.width, 2, dtype=torch.float32) / self.width)
        self.register_buffer("inv_freq", inv, persistent=False)
        self.fope_heads = fope_heads
        self.register_buffer("cos_table", None, persistent=False)
        self.register_buffer("sin_table", None, persistent=False)
        if fope_heads:
            n = self.width // 2
            for name in ("cos_coef", "sin_coef"):
                mixing = torch.empty(fope_heads, n, n)
                nn.init.xavier_normal_(mixing, gain=0.5)
                self.register_buffer(name, mixing + torch.eye(n))

    def _coefficients(self, positions):
        phase = positions.float()[:, None] * self.inv_freq.float()
        co, si = phase.cos(), phase.sin()
        if self.fope_heads:
            with torch.autocast(device_type=positions.device.type, enabled=False):
                co = torch.einsum("tf,hfg->thg", co, self.cos_coef.float())
                si = torch.einsum("tf,hfg->thg", si, self.sin_coef.float())
        else:
            co, si = co[:, None, :], si[:, None, :]
        return co, si

    @torch.no_grad()
    def prepare(self, capacity):
        positions = torch.arange(capacity, device=self.inv_freq.device)
        self.cos_table, self.sin_table = self._coefficients(positions)

    def forward(self, q, k, positions):
        if self.cos_table is None:
            co, si = self._coefficients(positions)
        else:
            co = self.cos_table.index_select(0, positions)
            si = self.sin_table.index_select(0, positions)

        return self._rotate_pair(q, k, co, si)

    def _rotate_pair(self, q, k, co, si):
        def rotate(x):
            groups = x.shape[2] // co.shape[1]
            a, b = x[..., : self.width].unflatten(2, (co.shape[1], groups)).chunk(2, dim=-1)
            c = co.unsqueeze(2).to(x.dtype)
            s = si.unsqueeze(2).to(x.dtype)
            encoded = torch.cat((a * c - b * s, b * c + a * s), -1).flatten(2, 3)
            return torch.cat((encoded, x[..., self.width :]), -1) if self.width < x.shape[-1] else encoded

        return rotate(q), rotate(k)

    @_exact_inference(lambda mod, q, k, pos_gpu, *, length:
                      mod(q, k, pos_gpu.long() + torch.arange(length, device=q.device)))
    def forward_infer(self, q, k, pos_gpu, *, length):
        if not q.is_cuda:
            return self(q, k, pos_gpu.long() + torch.arange(length, device=q.device))
        def rotate(x):
            batch, steps, heads, dim = x.shape
            out = x.new_empty(x.shape)
            if heads:
                _rope_infer[(steps, heads, batch)](
                    x, self.cos_table, self.sin_table, pos_gpu, out, *x.stride(), steps, heads,
                    dim, self.width, self.cos_table.shape[1], triton.next_power_of_2(dim), enable_fp_fusion=False
                )
            return out
        return rotate(q), rotate(k)


class _BTCConv(torch.autograd.Function):
    """Depthwise primer or native four-tap SiLU with deterministic FP32 filter gradients."""

    @staticmethod
    def forward(ctx, x, w, history, cache, dtype):
        b, t, c = x.shape
        k = w.size(-1)
        dt = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}[dtype]
        y = torch.empty_like(x, dtype=x.dtype if k == 3 else dtype)
        tail = x.new_empty((b, c, k - 1) if cache else (0,))
        bt = 1 if t == 1 else 32
        _btc_conv[(triton.cdiv(t, bt), triton.cdiv(c, 64), b)](
            x, w, history if history is not None else x, y, tail, t, c, k, history is not None, cache, dt, bt, 64
        )
        ctx.save_for_backward(x, w, history)
        ctx.cache, ctx.dtype = cache, dtype
        return y, tail

    @staticmethod
    def backward(ctx, dy, dtail):
        x, w, history = ctx.saved_tensors
        b, t, c = x.shape
        k = w.size(-1)
        dt = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}[ctx.dtype]
        dy = dy.contiguous()
        g = torch.empty_like(dy, dtype=ctx.dtype) if k == 4 else dy
        tiles = triton.cdiv(t, 64)
        partial = w.new_empty((b * tiles, c, k), dtype=torch.float32)
        _btc_dw[(tiles, triton.cdiv(c, 32), b)](
            x, w, history if history is not None else x, dy, g, partial, t, c, k, history is not None, dt, 64, 32
        )
        dx = torch.empty_like(x)
        dh = torch.empty_like(history) if history is not None else None
        _btc_dx[(triton.cdiv(t, 32), triton.cdiv(c, 64), b)](
            w,
            g,
            dy,
            dtail.contiguous(),
            dx,
            dh if dh is not None else dx,
            t,
            c,
            k,
            history is not None,
            ctx.cache,
            dt,
            32,
            64,
        )
        return dx, partial.sum(0).view_as(w).to(w.dtype), dh, None, None


def causal_depthwise(x, weight, cache=None):
    """Run a BTC primer (3 taps) or SiLU depthwise mixer (4 taps), retaining the input tail."""
    history = cache.get("conv") if cache is not None else None
    k = weight.size(-1)
    if x.is_cuda:
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        y, tail = _BTCConv.apply(x.contiguous(), weight, history, cache is not None, dtype)
    else:
        u = x.transpose(1, 2)
        padded = F.pad(u, (k - 1, 0)) if history is None else torch.cat((history, u), -1)
        y = F.conv1d(padded, weight, groups=x.size(-1)).transpose(1, 2)
        y = x + y if k == 3 else F.silu(y)
        if cache is not None:
            tail = padded[..., 1 - k :].contiguous()
    if cache is not None:
        cache["conv"] = tail
    return y


def conv_infer(x, weight, tail, pos_gpu, *, start):
    """The history always contains the oldest to newest K-1 input samples."""
    if x.is_cuda and start is None:
        x = x.contiguous()
        batch, _, width = x.shape
        out = torch.empty_like(x)
        _conv_decode[(triton.cdiv(width, 128), batch)](x, weight, tail, out, width, weight.size(-1), 128)
        return out
    state = {"conv": tail}
    out = causal_depthwise(x, weight, state)
    tail.copy_(state["conv"])
    return out


class CausalDepthwise3(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, 1, 3))

    def forward(self, x, cache=None):
        return causal_depthwise(x, self.weight, cache)


class TokenValueEmbedding(nn.ModuleDict):
    """Share each lexical lookup among all layers with the same V width."""

    def __init__(self, vocab, widths):
        super().__init__({str(w): nn.Embedding(vocab, w) for w in sorted(set(widths)) if w})

    def forward(self, ids, dtype):
        return {width: table(ids).to(dtype) for width, table in self.items()}


class HeadwiseAttentionGate(nn.Linear):
    def __init__(self, hidden, heads):
        super().__init__(hidden, heads, bias=False)

    def forward(self, x, y):
        return y * super().forward(x).sigmoid().unsqueeze(-1)


class DepthAttention(nn.Module):
    def __init__(self, rank, eps):
        super().__init__()
        self.query = nn.Linear(rank, 1, bias=False)
        nn.init.zeros_(self.query.weight)
        self.norm = RMSNorm(rank, eps)

    def forward(self, sources):
        if sources[0].is_cuda:
            return _DepthRead.apply(self.query.weight, self.norm.weight, self.norm.eps, *sources)
        keys = torch.stack([v[..., -self.norm.weight.numel() :] for v in sources], dim=-2)
        with torch.autocast(device_type=keys.device.type, enabled=False):
            weights = F.linear(self.norm(keys.float()), self.query.weight.float()).squeeze(-1).softmax(-1)
        out = weights[..., :1] * sources[0]
        for i in range(1, len(sources)):
            out = out + weights[..., i : i + 1] * sources[i]
        return out.to(sources[0].dtype)

    @_exact_inference(lambda mod, stack, count: mod(stack[:count].unbind(0)))
    def decode_infer(self, stack, count):
        if not stack.is_cuda:
            return self(stack[:count].unbind(0))
        _, batch, _, width = stack.shape
        rank = self.norm.weight.numel()
        out = stack.new_empty(batch, 1, width)
        _depth_read_decode[(triton.cdiv(width, 128), batch)](
            stack, self.query.weight, self.norm.weight, out, batch, width, rank, count,
            self.norm.eps, triton.next_power_of_2(rank), max(16, triton.next_power_of_2(count)), 128
        )
        return out


class SquaredReLUFFN(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.up = nn.Linear(hidden, width, bias=False)
        self.down = nn.Linear(width, hidden, bias=False)

    def forward(self, x):
        return self.down(F.relu(self.up(x)).square())

    @_exact_inference(lambda mod, x: mod(x))
    def forward_infer(self, x):
        return self.down(_activate_infer(self.up(x), True, None)) if x.is_cuda else self(x)


class SwiGLU(nn.Module):
    def __init__(self, hidden, width, limit=None):
        super().__init__()
        self.up = nn.Linear(hidden, 2 * width, bias=False)
        self.down = nn.Linear(width, hidden, bias=False)
        self.limit = limit

    def forward(self, x):
        g, u = self.up(x).chunk(2, dim=-1)
        if self.limit is not None:
            g, u = g.clamp(max=self.limit), u.clamp(-self.limit, self.limit)
        return self.down(F.silu(g) * u)

    @_exact_inference(lambda mod, x: mod(x))
    def forward_infer(self, x):
        return self.down(_activate_infer(self.up(x), False, self.limit)) if x.is_cuda else self(x)


def _activate_infer(up, squared, limit):
    width = up.shape[-1] if squared else up.shape[-1] // 2
    y = up.new_empty(*up.shape[:-1], width)
    _ffn_activate[(triton.cdiv(y.numel(), 256),)](up, y, y.numel(), width, squared, limit, 256)
    return y


def _inference_ms(operation):
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    operation()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end)


def _numerically_close(actual, expected, *, rtol=None, atol=None, mean_atol=None):
    """Qualify a candidate against the reference using both local and mean errors."""
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        return False
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    dtype = actual.dtype
    if dtype in (torch.bool, torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        return bool(torch.equal(actual, expected))
    if dtype == torch.bfloat16:
        defaults = (0.02, 0.02, 0.003)
    elif dtype == torch.float16:
        defaults = (0.005, 0.005, 0.001)
    elif dtype in (torch.float32, torch.float64):
        defaults = (0.001, 0.001, 0.0001)
    else:
        return False
    atol = defaults[0] if atol is None else atol
    rtol = defaults[1] if rtol is None else rtol
    mean_atol = defaults[2] if mean_atol is None else mean_atol
    a, b = actual.detach().float(), expected.detach().float()
    if (torch.isnan(a) | torch.isnan(b)).any():
        return False
    if not torch.equal(torch.isneginf(a), torch.isneginf(b)) or not torch.equal(torch.isposinf(a), torch.isposinf(b)):
        return False
    finite = torch.isfinite(b)
    if not finite.all():
        a, b = a[finite], b[finite]
    if not b.numel():
        return True
    diff = (a - b).abs()
    return bool((diff <= atol + rtol * b.abs()).all().item()) and diff.mean().item() <= mean_atol


# CPU installations need no CUDA compiler. CUDA is qualified at trainer startup.
_has_triton = importlib.util.find_spec("triton") is not None
if _has_triton:
    import triton
    import triton.language as tl

    @triton.jit
    def _conv_input(X, H, t, c, b, T, C, K: tl.constexpr, HISTORY: tl.constexpr):
        valid = (t[:, None] >= 0) & (t[:, None] < T) & (c[None, :] < C)
        x = tl.load(X + ((b * T + t[:, None]) * C + c[None, :]), valid, 0)
        if HISTORY:
            ix = (b * C + c[None, :]) * (K - 1) + (K - 1 + t[:, None])
            x += tl.load(H + ix, (t[:, None] < 0) & (t[:, None] >= 1 - K) & (c[None, :] < C), 0)
        return x

    @triton.jit(do_not_specialize=["T"])
    def _btc_conv(
        X,
        W,
        H,
        Y,
        TAIL,
        T,
        C,
        K: tl.constexpr,
        HISTORY: tl.constexpr,
        CACHE: tl.constexpr,
        DT: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
    ):
        it, ic, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        t = it * BT + tl.arange(0, BT)
        c = ic * BC + tl.arange(0, BC)
        acc = tl.full((BT, BC), 0.0, tl.float32)
        for j in tl.static_range(K):
            x = _conv_input(X, H, t + j + 1 - K, c, b, T, C, K, HISTORY)
            w = tl.load(W + c * K + j, c < C, 0).to(DT).to(tl.float32)
            acc = tl.fma(x.to(DT).to(tl.float32), w[None, :], acc)
        pre = acc.to(DT).to(tl.float32)
        if K == 3:
            y = x.to(tl.float32) + pre
        else:
            y = pre * tl.sigmoid(pre)
        tl.store(Y + (b * T + t[:, None]) * C + c[None, :], y, (t[:, None] < T) & (c[None, :] < C))
        if CACHE and it == 0:
            for j in tl.static_range(K - 1):
                pos = T + 1 - K + j
                val = tl.load(X + (b * T + pos) * C + c, (pos >= 0) & (c < C), 0)
                if HISTORY:
                    val += tl.load(H + (b * C + c) * (K - 1) + T + j, (pos < 0) & (c < C), 0)
                tl.store(TAIL + (b * C + c) * (K - 1) + j, val, c < C)

    @triton.jit(do_not_specialize=["T"])
    def _btc_dw(
        X,
        W,
        H,
        DY,
        G,
        PART,
        T,
        C,
        K: tl.constexpr,
        HISTORY: tl.constexpr,
        DT: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
    ):
        it, ic, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        t = it * BT + tl.arange(0, BT)
        c = ic * BC + tl.arange(0, BC)
        valid = (t[:, None] < T) & (c[None, :] < C)
        addr = (b * T + t[:, None]) * C + c[None, :]
        g = tl.load(DY + addr, valid, 0).to(DT).to(tl.float32)
        values = ()
        acc = tl.full((BT, BC), 0.0, tl.float32)
        for j in tl.static_range(K):
            x = _conv_input(X, H, t + j + 1 - K, c, b, T, C, K, HISTORY).to(DT).to(tl.float32)
            values += (x,)
            if K == 4:
                w = tl.load(W + c * K + j, c < C, 0).to(DT).to(tl.float32)
                acc = tl.fma(x, w[None, :], acc)
        if K == 4:
            pre = acc.to(DT).to(tl.float32)
            sig = tl.sigmoid(pre)
            g = (g * (sig + pre * sig * (1.0 - sig))).to(DT).to(tl.float32)
            tl.store(G + addr, g, valid)
        for j in tl.static_range(K):
            ix = ((b * tl.cdiv(T, BT) + it) * C + c) * K + j
            tl.store(PART + ix, tl.sum(g * values[j], 0), c < C)

    @triton.jit(do_not_specialize=["T"])
    def _btc_dx(
        W,
        G,
        DY,
        DTAIL,
        DX,
        DH,
        T,
        C,
        K: tl.constexpr,
        HISTORY: tl.constexpr,
        CACHE: tl.constexpr,
        DT: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
    ):
        it, ic, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        t = it * BT + tl.arange(0, BT)
        c = ic * BC + tl.arange(0, BC)
        acc = tl.full((BT, BC), 0.0, tl.float32)
        for j in tl.static_range(K):
            pos = t + K - 1 - j
            coeff = tl.load(W + c * K + j, c < C, 0).to(DT).to(tl.float32)
            g = (
                tl.load(G + (b * T + pos[:, None]) * C + c[None, :], (pos[:, None] < T) & (c[None, :] < C), 0)
                .to(DT)
                .to(tl.float32)
            )
            acc = tl.fma(g, coeff[None, :], acc)
        addr = (b * T + t[:, None]) * C + c[None, :]
        valid = (t[:, None] < T) & (c[None, :] < C)
        acc = acc.to(DT).to(tl.float32)
        if CACHE:
            pos = t - T + K - 1
            acc = (
                (
                    acc
                    + tl.load(DTAIL + (b * C + c[None, :]) * (K - 1) + pos[:, None], valid & (pos[:, None] >= 0), 0)
                )
                .to(DX.dtype.element_ty)
                .to(tl.float32)
            )
        if K == 3:
            acc += tl.load(DY + addr, valid, 0).to(tl.float32)
        tl.store(DX + addr, acc, valid)
        if HISTORY and it == 0:
            for i in tl.static_range(K - 1):
                v = tl.full((BC,), 0.0, tl.float32)
                for j in tl.static_range(i + 1):
                    z = tl.load(G + (b * T + i - j) * C + c, (c < C) & (i - j < T), 0).to(DT).to(tl.float32)
                    coeff = tl.load(W + c * K + j, c < C, 0).to(DT).to(tl.float32)
                    v = tl.fma(z, coeff, v)
                v = v.to(DT).to(tl.float32)
                if CACHE:
                    v += tl.load(DTAIL + (b * C + c) * (K - 1) + i - T, (c < C) & (i >= T), 0)
                tl.store(DH + (b * C + c) * (K - 1) + i, v, c < C)

    @triton.jit
    def _depth_pointers(ptrs, S: tl.constexpr):
        # Capture residual addresses once, then loop over real sources without unrolling hidden-width math.
        lanes = tl.arange(0, S)
        addr = tl.full((S,), 0, tl.uint64)
        for i in tl.static_range(S):
            addr = tl.where(lanes == i, ptrs[i].to(tl.uint64), addr)
        return addr

    @triton.jit(do_not_specialize=["rows", "count"])
    def _depth_read_fwd(
        Sources,
        Q,
        G,
        Y,
        W,
        rows,
        count,
        H: tl.constexpr,
        R: tl.constexpr,
        EPS: tl.constexpr,
        S: tl.constexpr,
        BR: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
    ):
        row = tl.program_id(0) * BR + tl.arange(0, BR)
        k = tl.arange(0, BK)
        d = tl.arange(0, BH)
        j = tl.arange(0, S)
        bases = _depth_pointers(Sources, S)
        q = tl.load(Q + k, k < R, 0).to(tl.float32)
        gain = tl.load(G + k, k < R, 0).to(tl.float32)
        key_off = row[:, None] * H + H - R + k[None, :]
        key_mask = (row[:, None] < rows) & (k[None, :] < R)
        logits = tl.full((BR, S), -float("inf"), tl.float32)
        for i in tl.range(0, count, loop_unroll_factor=1):
            src = tl.sum(tl.where(j == i, bases, 0), 0).to(Sources[0].dtype)
            key = tl.load(src + key_off, key_mask, 0).to(tl.float32)
            inv = tl.rsqrt(tl.sum(key * key, 1) / R + EPS)
            score = tl.sum((key * inv[:, None] * gain[None, :]) * q[None, :], 1)
            logits = tl.where(j[None, :] == i, score[:, None], logits)
        weights = tl.exp(logits - tl.max(logits, 1)[:, None])
        weights = weights / tl.sum(weights, 1)[:, None]
        tl.store(W + row[:, None] * count + j[None, :], weights, (row[:, None] < rows) & (j[None, :] < count))
        for tile in tl.range(0, triton.cdiv(H, BH), loop_unroll_factor=1):
            cols = tile * BH + d
            off = row[:, None] * H + cols[None, :]
            mask = (row[:, None] < rows) & (cols[None, :] < H)
            value = tl.full((BR, BH), 0, tl.float32)
            for i in tl.range(0, count, loop_unroll_factor=1):
                w = tl.sum(tl.where(j[None, :] == i, weights, 0.0), 1)
                src = tl.sum(tl.where(j == i, bases, 0), 0).to(Sources[0].dtype)
                value += w[:, None] * tl.load(src + off, mask, 0).to(tl.float32)
            tl.store(Y + off, value, mask)

    @triton.jit(do_not_specialize=["rows", "count"])
    def _depth_read_bwd(
        Sources,
        Grads,
        Q,
        G,
        W,
        DY,
        Products,
        rows,
        count,
        H: tl.constexpr,
        R: tl.constexpr,
        EPS: tl.constexpr,
        S: tl.constexpr,
        BR: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
    ):
        row = tl.program_id(0) * BR + tl.arange(0, BR)
        d = tl.arange(0, BH)
        k = tl.arange(0, BK)
        j = tl.arange(0, S)
        bases = _depth_pointers(Sources, S)
        grads = _depth_pointers(Grads, S)
        w = tl.load(W + row[:, None] * count + j[None, :], (row[:, None] < rows) & (j[None, :] < count), 0)
        dw = tl.full((BR, S), 0.0, tl.float32)
        for tile in tl.range(0, triton.cdiv(H, BH), loop_unroll_factor=1):
            cols = tile * BH + d
            off = row[:, None] * H + cols[None, :]
            mask = (row[:, None] < rows) & (cols[None, :] < H)
            dy = tl.load(DY + off, mask, 0).to(tl.float32)
            for i in tl.range(0, count, loop_unroll_factor=1):
                src = tl.sum(tl.where(j == i, bases, 0), 0).to(Sources[0].dtype)
                v = tl.load(src + off, mask, 0).to(tl.float32)
                dw += tl.where(j[None, :] == i, tl.sum(dy * v, 1)[:, None], 0.0)
        ds = w * (dw - tl.sum(dw * w, 1)[:, None])
        key_off = row[:, None] * H + H - R + k[None, :]
        key_mask = (row[:, None] < rows) & (k[None, :] < R)
        tail_dy = tl.load(DY + key_off, key_mask, 0).to(tl.float32)
        qg = tl.load(Q + k, k < R, 0).to(tl.float32) * tl.load(G + k, k < R, 0).to(tl.float32)
        product_grad = tl.full((BR, BK), 0.0, tl.float32)
        for i in tl.range(0, count, loop_unroll_factor=1):
            weight = tl.sum(tl.where(j[None, :] == i, w, 0.0), 1)
            adj = tl.sum(tl.where(j[None, :] == i, ds, 0.0), 1)
            # The sliced key is the tail of the full residual value.
            src = tl.sum(tl.where(j == i, bases, 0), 0).to(Sources[0].dtype)
            key = tl.load(src + key_off, key_mask, 0).to(tl.float32)
            inv = tl.rsqrt(tl.sum(key * key, 1) / R + EPS)
            unit = key * inv[:, None]
            product_grad += adj[:, None] * unit
            correction = (adj * inv)[:, None] * (qg[None, :] - unit * (tl.sum(unit * qg[None, :], 1) / R)[:, None])
            dst = tl.sum(tl.where(j == i, grads, 0), 0).to(Grads[0].dtype)
            for tile in tl.range(0, triton.cdiv(H, BH), loop_unroll_factor=1):
                cols = tile * BH + d
                off = row[:, None] * H + cols[None, :]
                mask = (row[:, None] < rows) & (cols[None, :] < H - R)
                dy = tl.load(DY + off, mask, 0).to(tl.float32)
                tl.store(dst + off, weight[:, None] * dy, mask)
            tl.store(dst + key_off, weight[:, None] * tail_dy + correction, key_mask)
        tl.store(Products + tl.program_id(0) * R + k, tl.sum(product_grad, 0), k < R)

    @triton.jit
    def _ragged_dw(
        X, DY, Offs, DW, K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr
    ):
        e = tl.program_id(2)
        start = tl.load(Offs + e - 1, mask=e > 0, other=0)
        stop = tl.load(Offs + e)
        k = tl.program_id(0) * BK + tl.arange(0, BK)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        acc = tl.full((BK, BN), 0.0, tl.float32)
        for first in tl.range(start, stop, BM, num_stages=3):
            m = first + tl.arange(0, BM)
            a = tl.load(X + m[None, :] * K + k[:, None], (k[:, None] < K) & (m[None, :] < stop), other=0.0)
            b = tl.load(DY + m[:, None] * N + n[None, :], (m[:, None] < stop) & (n[None, :] < N), other=0.0)
            acc += tl.dot(a, b)
        tl.store(DW + (e * K + k[:, None]) * N + n[None, :], acc, (k[:, None] < K) & (n[None, :] < N))

    @triton.jit(do_not_specialize=["k"])
    def _mix_experts(Y, W, Inverse, Out, k, H: tl.constexpr, KMAX: tl.constexpr, BH: tl.constexpr):
        row = tl.program_id(0)
        d = tl.program_id(1) * BH + tl.arange(0, BH)
        a = tl.arange(0, KMAX)
        slots = row * k + a
        packed = tl.load(Inverse + slots, a < k, 0)
        w = tl.load(W + slots, a < k, 0)
        y = tl.load(Y + packed[:, None] * H + d[None, :], (a[:, None] < k) & (d[None, :] < H), 0).to(tl.float32)
        tl.store(Out + row * H + d, tl.sum(w[:, None] * y, 0), d < H)

    @triton.jit(do_not_specialize=["k"])
    def _mix_experts_bwd(Y, W, Inverse, Grad, DY, DW, k, H: tl.constexpr, BH: tl.constexpr):
        slot = tl.program_id(0)
        d = tl.arange(0, BH)
        packed = tl.load(Inverse + slot)
        dout = tl.load(Grad + (slot // k) * H + d, d < H, 0).to(tl.float32)
        y = tl.load(Y + packed * H + d, d < H, 0).to(tl.float32)
        tl.store(DY + packed * H + d, dout * tl.load(W + slot), d < H)
        tl.store(DW + slot, tl.sum(dout * y, 0))


class _MixExperts(torch.autograd.Function):
    """Combine packed expert outputs directly in source-token order."""

    @staticmethod
    def forward(ctx, y, weights, order, dtype):
        rows, k = weights.shape
        h = y.size(1)
        inverse = torch.empty_like(order, dtype=torch.int32)
        inverse.scatter_(0, order, torch.arange(order.numel(), device=y.device, dtype=torch.int32))
        out = y.new_empty(rows, h, dtype=dtype)
        capacity = max(8, triton.next_power_of_2(k))
        _mix_experts[(rows, triton.cdiv(h, 256))](y, weights, inverse, out, k, h, capacity, 256)
        ctx.save_for_backward(y, weights, inverse)
        return out

    @staticmethod
    def backward(ctx, grad):
        y, weights, inverse = ctx.saved_tensors
        dy, dw = torch.empty_like(y), torch.empty_like(weights)
        _mix_experts_bwd[(y.size(0),)](
            y,
            weights,
            inverse,
            grad.contiguous(),
            dy,
            dw,
            weights.size(1),
            y.size(1),
            triton.next_power_of_2(y.size(1)),
        )
        return dy, dw, None, None


class _DepthRead(torch.autograd.Function):
    """Fuse sliced-key scoring and full-width reading; retain only sources and softmax weights."""

    @staticmethod
    def forward(ctx, query, gain, eps, *sources):
        sources = tuple(x.contiguous() for x in sources)
        first = sources[0]
        h, r, count = first.shape[-1], gain.numel(), len(sources)
        rows = first.numel() // h
        weights = first.new_empty((rows, count), dtype=torch.float32)
        y = torch.empty_like(first)
        # A stable pointer signature covers every block count across the five backbones.
        slots = max(16, triton.next_power_of_2(count))
        pointers = sources + (first,) * (slots - count)
        _depth_read_fwd[(triton.cdiv(rows, 16),)](
            pointers,
            query,
            gain,
            y,
            weights,
            rows,
            count,
            h,
            r,
            eps,
            slots,
            16,
            min(256, triton.next_power_of_2(h)),
            triton.next_power_of_2(r),
            num_warps=4,
        )
        ctx.save_for_backward(query, gain, weights, *sources)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, dy):
        query, gain, weights, *sources = ctx.saved_tensors
        h, r = dy.shape[-1], gain.numel()
        rows, count = weights.shape
        slots = max(16, triton.next_power_of_2(count))
        grads = tuple(torch.empty_like(x) for x in sources)
        pointers = tuple(sources) + (sources[0],) * (slots - count)
        grad_ptrs = grads + (grads[0],) * (slots - count)
        products = weights.new_empty(triton.cdiv(rows, 16), r)
        _depth_read_bwd[(triton.cdiv(rows, 16),)](
            pointers,
            grad_ptrs,
            query,
            gain,
            weights,
            dy.contiguous(),
            products,
            rows,
            count,
            h,
            r,
            ctx.eps,
            slots,
            16,
            min(256, triton.next_power_of_2(h)),
            triton.next_power_of_2(r),
            num_warps=4,
        )
        common = products.sum(0)
        return (common * gain.float()).reshape_as(query), common * query.flatten().float(), None, *grads


@torch.library.custom_op("pace::segmented_dxw", mutates_args=())
def _segmented_dxw(
    x: torch.Tensor, dy: torch.Tensor, shadow: torch.Tensor, offsets: torch.Tensor, master: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dy = dy.contiguous()
    dx = torch._grouped_mm(dy, shadow.transpose(1, 2), offs=offsets)
    e, k, n = master.shape
    dw = torch.empty_like(master)
    # PyTorch 2.8 grouped_mm accepts BF16 output only. Keep the master gradient
    # FP32 throughout its contraction, including for zero-length expert segments.
    _ragged_dw[(triton.cdiv(k, 64), triton.cdiv(n, 128), e)](
        x, dy, offsets, dw, k, n, 64, 128, 64, num_warps=8, num_stages=3
    )
    return dx, dw


@_segmented_dxw.register_fake
def _fake_dxw(x, dy, shadow, offsets, master):
    return torch.empty_like(x), torch.empty_like(master)


@torch.library.custom_op("pace::segmented_mm", mutates_args=())
def _segmented_mm(
    x: torch.Tensor, master: torch.Tensor, shadow: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    return torch._grouped_mm(x, shadow, offs=offsets)


@_segmented_mm.register_fake
def _fake_mm(x, master, shadow, offsets):
    return x.new_empty((x.shape[0], master.shape[-1]))


def _mm_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _mm_backward(ctx, dy):
    x, master, shadow, offsets = ctx.saved_tensors
    dx, dw = _segmented_dxw(x, dy, shadow, offsets, master)
    return dx, dw, None, None


_segmented_mm.register_autograd(_mm_backward, setup_context=_mm_context)


@torch.compiler.disable
def _cpu_segmented_mm(x, weights, offsets):
    """Native 2.8 has no CPU grouped_mm. Consume the same packed rows and offsets."""
    parts = []
    start = 0
    for expert, stop in enumerate(offsets.tolist()):
        parts.append(x[start:stop] @ weights[expert])
        start = stop
    return torch.cat(parts)


class FastGroupedMoE(nn.Module):
    """SwiGLU stores each expert's two input projections in one contiguous matrix."""

    def __init__(
        self,
        hidden,
        experts,
        width,
        k,
        *,
        router="softmax",
        squared=False,
        shared=False,
        shared_gate=False,
        limit=None,
    ):
        super().__init__()
        self.experts, self.k, self.kind = experts, k, router
        self.register_buffer("expert_limits", torch.arange(1, experts + 1, dtype=torch.int32), persistent=False)
        self.squared, self.limit = squared, limit
        self.direct_plans = {}
        d = 3 * width // 2 if squared else width
        self.up = nn.Parameter(torch.empty(experts, hidden, d if squared else 2 * d))
        self.down = nn.Parameter(torch.empty(experts, d, hidden))
        nn.init.normal_(self.up, std=0.02)
        nn.init.normal_(self.down, std=0.02)
        self.router = nn.Linear(hidden, experts, bias=False)
        self.register_buffer("used", torch.zeros(experts, dtype=torch.int64), persistent=False)
        if router == "noaux_tc":
            self.register_buffer("correction", torch.zeros(experts))
        self.shared = (SquaredReLUFFN(hidden, d) if squared else SwiGLU(hidden, d, limit)) if shared else None
        self.shared_gate = nn.Linear(hidden, 1, bias=False) if shared_gate else None
        for name in ("up_bf16", "down_bf16"):
            self.register_buffer(name, None, persistent=False)

    @torch.no_grad()
    def refresh_expert_weights(self):
        for name in ("up", "down"):
            p = getattr(self, name)
            buf = getattr(self, name + "_bf16")
            if buf is None:
                setattr(self, name + "_bf16", p.detach().to(torch.bfloat16))
            elif buf.data_ptr() != p.data_ptr():
                buf.copy_(p)

    def route(self, flat):
        with torch.autocast(device_type=flat.device.type, enabled=False):
            logits = F.linear(flat.float(), self.router.weight.float())
            p = logits.sigmoid() if self.kind == "noaux_tc" else logits.softmax(-1)
            if self.kind == "ste":
                size = self.experts // 2
                ids = p.reshape(-1, 2, size).topk(self.k // 2, dim=-1).indices
                ids = (ids + torch.arange(2, device=p.device)[None, :, None] * size).flatten(1)
            else:
                choices = p + self.correction if self.kind == "noaux_tc" else p
                ids = choices.topk(self.k, sorted=False).indices
            scores = p.gather(1, ids)
            weights = scores / scores.sum(-1, keepdim=True).clamp_min(1e-20)
            if self.kind == "ste":
                weights = weights.detach() + (scores - scores.detach())
            if self.kind == "noaux_tc":
                weights = weights * 2.5
        return p, weights, ids

    def _activate(self, up):
        if self.squared:
            return F.relu(up).square()
        gate, value = up.chunk(2, dim=-1)
        if self.limit is not None:
            gate, value = gate.clamp(max=self.limit), value.clamp(-self.limit, self.limit)
        return F.silu(gate) * value

    def forward_infer(self, x, *, dispatch=1):
        if not x.is_cuda:
            return self(x)
        rows = x.numel() // x.size(-1)
        direct = False
        if dispatch < 0 or rows <= dispatch:
            key = str((x.device, x.dtype, rows, self.k))
            if key not in self.direct_plans:
                # Capture warmup runs this once, outside any active graph.
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("MoE geometry must be warmed before capture")
                reference = self(x)[0]
                candidate = self._infer(x, True)[0]
                close = _numerically_close(candidate, reference)
                plan = {"numerically_close": close, "selected": "grouped"}
                if close:
                    direct_ms = _inference_ms(lambda: self._infer(x, True))
                    grouped_ms = _inference_ms(lambda: self._infer(x, False))
                    plan.update(direct_ms=direct_ms, grouped_ms=grouped_ms)
                    if direct_ms < grouped_ms:
                        plan["selected"] = "direct"
                self.direct_plans[key] = plan
            plan = self.direct_plans[key]
            if dispatch < 0 and not plan["numerically_close"]:
                from pace.infer.engine import InferenceQualificationError

                raise InferenceQualificationError("direct MoE failed numerical qualification for the requested graph fallback")
            direct = dispatch < 0 or plan["selected"] == "direct"
        return self._infer(x, direct)

    def _infer(self, x, direct):
        flat = x.reshape(-1, x.size(-1))
        rows, h = flat.shape
        _, weights, ids = self.route(flat)
        inner = self.down.size(1)
        if direct:
            activations = flat.new_empty(rows, self.k, inner, dtype=torch.bfloat16)
            result = torch.empty_like(flat)
            _moe_direct_up[(triton.cdiv(inner, 32), rows * self.k)](
                flat.contiguous(), ids, self.up_bf16, activations, self.k, h, inner, self.squared,
                self.limit, 32, 32, num_warps=4
            )
            _moe_direct_down_mix[(triton.cdiv(h, 32), rows)](
                activations, ids, self.down_bf16, weights, result, self.k, h, inner,
                max(8, triton.next_power_of_2(self.k)), 32, 32, num_warps=4
            )
        else:
            sorted_ids, order = ids.flatten().to(torch.int32).sort(stable=True)
            offsets = torch.searchsorted(sorted_ids, self.expert_limits, out_int32=True)
            packed = flat[order // self.k].to(torch.bfloat16)
            up = torch._grouped_mm(packed, self.up_bf16, offs=offsets)
            down = torch._grouped_mm(self._activate(up).to(torch.bfloat16), self.down_bf16, offs=offsets)
            result = _MixExperts.apply(down, weights, order, flat.dtype)
        if self.shared is not None:
            shared = self.shared(flat)
            if self.shared_gate is not None:
                shared = shared * self.shared_gate(flat).sigmoid()
            result = result + shared
        return result.reshape_as(x), flat.new_zeros(())

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        probs, weights, ids = self.route(flat)
        flat_ids = ids.flatten()
        sorted_ids, order = flat_ids.to(torch.int32).sort(stable=True)
        offsets = torch.searchsorted(sorted_ids, self.expert_limits, out_int32=True)
        counts = torch.diff(offsets, prepend=offsets.new_zeros(1))
        if self.training:
            self.used.add_(counts)
        packed = flat[order // self.k]
        if x.is_cuda:
            up = _segmented_mm(packed.to(torch.bfloat16), self.up, self.up_bf16, offsets)
            activated = self._activate(up).to(torch.bfloat16)
            y = _segmented_mm(activated, self.down, self.down_bf16, offsets)
            result = _MixExperts.apply(y, weights, order, flat.dtype)
        else:
            up = _cpu_segmented_mm(packed, self.up, offsets)
            y = _cpu_segmented_mm(self._activate(up), self.down, offsets)
            ordered = torch.empty_like(y).index_copy_(0, order, y)
            result = (ordered.view(*ids.shape, -1) * weights[..., None]).sum(1).to(x.dtype)
        if self.shared is not None:
            shared = self.shared(flat)
            if self.shared_gate is not None:
                shared = shared * self.shared_gate(flat).sigmoid()
            result = result + shared
        aux = (
            self.experts * (counts.float() / flat_ids.numel() * probs.mean(0)).sum()
            if self.kind == "softmax" and self.training
            else flat.new_zeros(())
        )
        return result.reshape_as(x), aux


if _has_triton:

    @triton.jit(do_not_specialize=["slots"])
    def _trajectory_seed(
        P1,
        P2,
        D1,
        D2,
        M1,
        M2,
        W1,
        W2,
        OD1,
        OD2,
        OM1,
        OM2,
        slots,
        H: tl.constexpr,
        N: tl.constexpr,
        BL: tl.constexpr,
        FRESH: tl.constexpr,
        UPDATE: tl.constexpr,
    ):
        bh = tl.program_id(0)
        ix = tl.program_id(1) * BL + tl.arange(0, BL)
        # Storage-order tiles are independent for both matrices, including W2[I,D].
        if FRESH:
            dx = tl.full((BL,), 0, tl.float32)
            dy = tl.full((BL,), 0, tl.float32)
            mx = tl.full((BL,), 0, tl.float32)
            my = tl.full((BL,), 0, tl.float32)
        else:
            dx = tl.load(D1 + bh * N + ix, ix < N, 0)
            dy = tl.load(D2 + bh * N + ix, ix < N, 0)
            if UPDATE:
                mx = tl.load(M1 + bh * N + ix, ix < N, 0)
                my = tl.load(M2 + bh * N + ix, ix < N, 0)
        if UPDATE:
            tl.store(OD1 + bh * N + ix, dx, ix < N)
            tl.store(OD2 + bh * N + ix, dy, ix < N)
            tl.store(OM1 + bh * N + ix, mx, ix < N)
            tl.store(OM2 + bh * N + ix, my, ix < N)
        tl.store(W1 + bh * slots * N + ix, tl.load(P1 + (bh % H) * N + ix, ix < N, 0) + dx, ix < N)
        tl.store(W2 + bh * slots * N + ix, tl.load(P2 + (bh % H) * N + ix, ix < N, 0) + dy, ix < N)

    @triton.jit(do_not_specialize=["chunk", "slot", "slots", "chunks", "KS0", "KS1", "KS2", "VS0", "VS1", "VS2"])
    def _trajectory_factors(
        K,
        V,
        W1,
        W2,
        F,
        chunk,
        slot,
        slots,
        chunks,
        KS0,
        KS1,
        KS2,
        KS3: tl.constexpr,
        VS0,
        VS1,
        VS2,
        VS3: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        I: tl.constexpr,
        SAVE: tl.constexpr,
    ):
        # Only this reconstruction depends on a complete incoming state.
        bh = tl.program_id(0)
        b, h = bh // H, bh % H
        t = tl.arange(0, 16)
        d = tl.arange(0, D)
        i = tl.arange(0, I)
        pos = chunk * 16 + t
        k = tl.load(K + b * KS0 + h * KS1 + pos[:, None] * KS2 + d[None, :] * KS3).to(tl.bfloat16)
        v = tl.load(V + b * VS0 + h * VS1 + pos[:, None] * VS2 + d[None, :] * VS3).to(tl.float32)
        base = (bh * slots + slot) * D * I
        w1 = tl.load(W1 + base + d[:, None] * I + i[None, :])
        w2 = tl.load(W2 + base + i[:, None] * D + d[None, :])
        z = tl.dot(k, w1).to(tl.bfloat16).to(tl.float32)
        sig = tl.sigmoid(z)
        a = z * sig
        sq = tl.sum(a * a, 1)
        r = tl.rsqrt(tl.maximum(sq, 1.0))
        feat = (a * r[:, None]).to(tl.bfloat16)
        err = (tl.dot(feat, w2).to(tl.bfloat16).to(tl.float32) - v).to(tl.bfloat16)
        dh = tl.dot(err, tl.trans(w2)).to(tl.bfloat16).to(tl.float32)
        radial = tl.where(sq > 1.0, tl.sum(dh * a, 1) * r * r * r, 0.0)
        dz = (dh * r[:, None] - a * radial[:, None]) * (sig + z * sig * (1.0 - sig))
        if SAVE:
            row = ((bh * (chunks - 1) + chunk) * 16 + t[:, None]) * (4 * I + D)
            tl.store(F + row + 2 * I + D + i[None, :], z)
            tl.store(F + row + 3 * I + D + i[None, :], dh)
        else:
            row = (bh * 16 + t[:, None]) * (2 * I + D)
        tl.store(F + row + i[None, :], dz)
        tl.store(F + row + I + i[None, :], feat)
        tl.store(F + row + 2 * I + d[None, :], err)

    @triton.jit(do_not_specialize=["chunk", "slot", "slots", "chunks", "KS0", "KS1", "KS2"])
    def _trajectory_state_step(
        K,
        P1,
        P2,
        W1,
        W2,
        D1,
        D2,
        M1,
        M2,
        F,
        chunk,
        slot,
        slots,
        chunks,
        KS0,
        KS1,
        KS2,
        KS3: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        I: tl.constexpr,
        BD: tl.constexpr,
        BI: tl.constexpr,
        SAVE: tl.constexpr,
    ):
        bh = tl.program_id(0)
        b, h = bh // H, bh % H
        d = tl.program_id(1) * BD + tl.arange(0, BD)
        i = tl.program_id(2) * BI + tl.arange(0, BI)
        t = tl.arange(0, 16)
        row = (
            ((bh * (chunks - 1) + chunk) * 16 + t[:, None]) * (4 * I + D)
            if SAVE
            else (bh * 16 + t[:, None]) * (2 * I + D)
        )
        dz = tl.load(F + row + i[None, :])
        feat = tl.load(F + row + I + i[None, :])
        err = tl.load(F + row + 2 * I + d[None, :])
        k = tl.load(K + b * KS0 + h * KS1 + (chunk * 16 + t[:, None]) * KS2 + d[None, :] * KS3).to(tl.bfloat16)
        g1 = tl.dot(tl.trans(k), dz).to(tl.bfloat16).to(tl.float32) / 16.0
        g2 = tl.dot(tl.trans(feat), err).to(tl.bfloat16).to(tl.float32) / 16.0
        ix = d[:, None] * I + i[None, :]
        iy = i[:, None] * D + d[None, :]
        base = bh * D * I
        mx = 0.9 * tl.load(M1 + base + ix) + 0.1 * g1
        my = 0.9 * tl.load(M2 + base + iy) + 0.1 * g2
        dx = 0.99 * tl.load(D1 + base + ix) - mx / D
        dy = 0.99 * tl.load(D2 + base + iy) - 0.5 * my
        tl.store(M1 + base + ix, mx)
        tl.store(M2 + base + iy, my)
        tl.store(D1 + base + ix, dx)
        tl.store(D2 + base + iy, dy)
        if chunk + 1 < chunks:
            next_slot = tl.where(slot + 1 == slots, 0, slot + 1)
            next_w = (bh * slots + next_slot) * D * I
            tl.store(W1 + next_w + ix, tl.load(P1 + h * D * I + ix) + dx)
            tl.store(W2 + next_w + iy, tl.load(P2 + h * D * I + iy) + dy)

    @triton.jit(do_not_specialize=["first", "slots", "length", "old", "QS0", "QS1", "QS2"])
    def _trajectory_query(
        Q,
        W1,
        W2,
        DX,
        DY,
        Y,
        first,
        slots,
        length,
        old,
        QS0,
        QS1,
        QS2,
        QS3: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        I: tl.constexpr,
        LIVE: tl.constexpr,
        FRESH: tl.constexpr,
        DEVICE_POS: tl.constexpr = False,
    ):
        c, bh = tl.program_id(0), tl.program_id(1)
        b, h = bh // H, bh % H
        if DEVICE_POS:
            old = tl.load(old) % 16
        t = (first + c) * 16 + tl.arange(0, 16) - old
        d = tl.arange(0, D)
        i = tl.arange(0, I)
        q = tl.load(
            Q + b * QS0 + h * QS1 + t[:, None] * QS2 + d[None, :] * QS3,
            (t[:, None] >= 0) & (t[:, None] < length),
            other=0.0,
        ).to(tl.bfloat16)
        base = h * D * I if LIVE else (bh * slots + c) * D * I
        # Two striped projections avoid holding two FP32 fast matrices when a
        # single cached query reads the slow priors plus the previous fast delta.
        if LIVE:
            BI: tl.constexpr = 32
            acts = ()
            sq = tl.full((16,), 0.0, tl.float32)
            for j in tl.static_range(I // BI):
                ix = d[:, None] * I + j * BI + tl.arange(0, BI)[None, :]
                w = tl.load(W1 + base + ix)
                if not FRESH:
                    w += tl.load(DX + bh * D * I + ix)
                z = tl.dot(q, w.to(tl.bfloat16)).to(tl.bfloat16).to(tl.float32)
                a = z * tl.sigmoid(z)
                sq += tl.sum(a * a, 1)
                acts += (a,)
            r = tl.rsqrt(tl.maximum(sq, 1.0))
            y = tl.full((16, D), 0.0, tl.float32)
            for j in tl.static_range(I // BI):
                iy = (j * BI + tl.arange(0, BI)[:, None]) * D + d[None, :]
                w = tl.load(W2 + base + iy)
                if not FRESH:
                    w += tl.load(DY + bh * D * I + iy)
                y = tl.dot((acts[j] * r[:, None]).to(tl.bfloat16), w.to(tl.bfloat16), y)
        else:
            w1 = tl.load(W1 + base + d[:, None] * I + i[None, :])
            z = tl.dot(q, w1).to(tl.bfloat16).to(tl.float32)
            a = z * tl.sigmoid(z)
            r = tl.rsqrt(tl.maximum(tl.sum(a * a, 1), 1.0))
            w2 = tl.load(W2 + base + i[:, None] * D + d[None, :])
            y = tl.dot((a * r[:, None]).to(tl.bfloat16), w2)
        tl.store(
            Y + (bh * length + t[:, None]) * D + d[None, :],
            y.to(tl.bfloat16),
            (t[:, None] >= 0) & (t[:, None] < length),
        )

    @triton.jit
    def _trajectory_read_vjp(
        Q,
        DY,
        S1,
        S2,
        DQ,
        DW1,
        DW2,
        QS0: tl.constexpr,
        QS1: tl.constexpr,
        QS2: tl.constexpr,
        QS3: tl.constexpr,
        DS0: tl.constexpr,
        DS1: tl.constexpr,
        DS2: tl.constexpr,
        DS3: tl.constexpr,
        H: tl.constexpr,
        T: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        I: tl.constexpr,
    ):
        c, bh = tl.program_id(0), tl.program_id(1)
        b, h = bh // H, bh % H
        t = c * 16 + tl.arange(0, 16)
        d = tl.arange(0, D)
        s = tl.arange(0, I)
        base = (bh * C + c) * D * I
        ix = d[:, None] * I + s[None, :]
        iy = s[:, None] * D + d[None, :]
        q = tl.load(Q + b * QS0 + h * QS1 + t[:, None] * QS2 + d[None, :] * QS3, t[:, None] < T, other=0).to(
            tl.bfloat16
        )
        dy = tl.load(DY + b * DS0 + h * DS1 + t[:, None] * DS2 + d[None, :] * DS3, t[:, None] < T, other=0).to(
            tl.bfloat16
        )
        w1 = tl.load(S1 + base + ix)
        w2 = tl.load(S2 + base + iy)
        z = tl.dot(q, w1).to(tl.bfloat16).to(tl.float32)
        sig = tl.sigmoid(z)
        a = z * sig
        sq = tl.sum(a * a, 1)
        r = tl.rsqrt(tl.maximum(sq, 1.0))
        feat = (a * r[:, None]).to(tl.bfloat16)
        df = tl.dot(dy, tl.trans(w2)).to(tl.bfloat16).to(tl.float32)
        radial = tl.where(sq > 1.0, tl.sum(df * a, 1) * r * r * r, 0.0)
        dz = ((df * r[:, None] - a * radial[:, None]) * (sig + z * sig * (1.0 - sig))).to(tl.bfloat16)
        tl.store(
            DQ + (bh * T + t[:, None]) * D + d[None, :], tl.dot(dz, tl.trans(w1)).to(tl.bfloat16), t[:, None] < T
        )
        # Stripe the two outer products. A whole D128×I256 accumulator together
        # with its transpose exhausts the register budget of this read CTA.
        BI: tl.constexpr = 32
        for j in tl.range(I // BI, loop_unroll_factor=1):
            cols = j * BI + tl.arange(0, BI)
            lane = tl.broadcast_to(cols[None, :], (16, BI))
            dz_tile = tl.gather(dz, lane, 1)
            feat_tile = tl.gather(feat, lane, 1)
            tl.store(DW1 + base + d[:, None] * I + cols[None, :], tl.dot(tl.trans(q), dz_tile))
            tl.store(DW2 + base + cols[:, None] * D + d[None, :], tl.dot(tl.trans(feat_tile), dy))

    @triton.jit
    def _trajectory_adjoint(
        DW, PARTIALS, C: tl.constexpr, N: tl.constexpr, RATE: tl.constexpr, BL: tl.constexpr, SEG: tl.constexpr
    ):
        # Each matrix stripe independently reverse-scans the momentum/forget filters.
        bh = tl.program_id(0)
        i = tl.program_id(1) * BL + tl.arange(0, BL)
        dd = tl.full((BL,), 0, tl.float32)
        dm = tl.full((BL,), 0, tl.float32)
        direct = tl.full((BL,), 0, tl.float32)
        for j in tl.range(0, C - 1, loop_unroll_factor=1):
            c = C - 1 - j
            read = tl.load(DW + (bh * C + c) * N + i, i < N, other=0).to(tl.float32)
            direct += read
            dd += read
            dm -= RATE * dd
            # g1/g2 are divided by the chunk length before entering the EMA.
            # Reuse this consumed read cotangent for the preceding key chunk.
            tl.store(DW + (bh * C + c) * N + i, (0.1 / 16.0) * dm, i < N)
            dd *= 0.99
            dm *= 0.9
        direct += tl.load(DW + bh * C * N + i, i < N, other=0).to(tl.float32)
        segments = tl.cdiv(C - 1, SEG)
        tl.store(PARTIALS + (bh * (segments + 1) + segments) * N + i, direct, i < N)

    @triton.jit
    def _trajectory_factor_vjp(
        K,
        RECORDS,
        G1,
        G2,
        DK,
        ROW_ADJ,
        KS0: tl.constexpr,
        KS1: tl.constexpr,
        KS2: tl.constexpr,
        KS3: tl.constexpr,
        H: tl.constexpr,
        C: tl.constexpr,
        T: tl.constexpr,
        D: tl.constexpr,
        I: tl.constexpr,
    ):
        # Reverse the two rank-16 updates. Every complete key chunk is independent.
        c, bh = tl.program_id(0), tl.program_id(1)
        b, h = bh // H, bh % H
        t = tl.arange(0, 16)
        d = tl.arange(0, D)
        s = tl.arange(0, I)
        chunk = bh * (C - 1) + c
        record = (chunk * 16 + t[:, None]) * (4 * I + D)
        dz = tl.load(RECORDS + record + s[None, :])
        feat = tl.load(RECORDS + record + I + s[None, :])
        err = tl.load(RECORDS + record + 2 * I + d[None, :])
        key = tl.load(K + b * KS0 + h * KS1 + (16 * c + t[:, None]) * KS2 + d[None, :] * KS3).to(tl.bfloat16)
        adjoint = (bh * C + c + 1) * D * I
        v1 = tl.load(G1 + adjoint + d[:, None] * I + s[None, :])
        v2 = tl.load(G2 + adjoint + s[:, None] * D + d[None, :])
        row = (chunk * 16 + t[:, None]) * (2 * I + D)
        tl.store(ROW_ADJ + row + s[None, :], tl.dot(key, v1))
        tl.store(ROW_ADJ + row + I + s[None, :], tl.dot(err, tl.trans(v2)))
        tl.store(ROW_ADJ + row + 2 * I + d[None, :], tl.dot(feat, v2))
        tl.store(DK + (bh * T + c * 16 + t[:, None]) * D + d[None, :], tl.dot(dz, tl.trans(v1)).to(tl.bfloat16))

    @triton.jit
    def _trajectory_row_derivatives(z, dh, dz_adj):
        sig = tl.sigmoid(z)
        a = z * sig
        sq = tl.sum(a * a, 1)
        r = tl.rsqrt(tl.maximum(sq, 1.0))
        slope = sig + z * sig * (1.0 - sig)
        du = dz_adj * slope
        radial_adj = tl.where(sq > 1.0, -tl.sum(du * a, 1), 0.0)
        return sig, a, sq, r, slope, du, radial_adj

    @triton.jit
    def _trajectory_error_vjp(
        RECORDS, W2, DV, ROW_ADJ, ROW_PRIOR, C: tl.constexpr, T: tl.constexpr, D: tl.constexpr, I: tl.constexpr
    ):
        # Project through W2 in one orientation per launch. Retain only the two
        # BF16 factors that the subsequent local/prior VJPs already consume.
        c, bh = tl.program_id(0), tl.program_id(1)
        t = tl.arange(0, 16)
        i = tl.arange(0, I)
        d = tl.arange(0, D)
        token = (bh * (C - 1) + c) * 16 + t[:, None]
        row = token * (2 * I + D)
        record = token * (4 * I + D)
        z = tl.load(RECORDS + record + 2 * I + D + i[None, :]).to(tl.float32)
        dh = tl.load(RECORDS + record + 3 * I + D + i[None, :]).to(tl.float32)
        dz_adj = tl.load(ROW_ADJ + row + i[None, :]).to(tl.float32)
        sig, a, sq, r, slope, du, radial_adj = _trajectory_row_derivatives(z, dh, dz_adj)
        ddh = (du * r[:, None] + a * (radial_adj * (r * r * r))[:, None]).to(tl.bfloat16)
        tl.store(ROW_PRIOR + row + I + i[None, :], ddh)
        w2 = tl.load(W2 + (bh * C + c) * D * I + i[:, None] * D + d[None, :])
        de = tl.load(ROW_ADJ + row + 2 * I + d[None, :]).to(tl.float32) + tl.dot(ddh, w2).to(tl.bfloat16).to(
            tl.float32
        )
        tl.store(DV + (bh * T + c * 16 + t[:, None]) * D + d[None, :], -de)
        tl.store(ROW_PRIOR + row + 2 * I + d[None, :], de)

    @triton.jit
    def _trajectory_local_vjp(RECORDS, W2, ROW_ADJ, ROW_PRIOR, C: tl.constexpr, D: tl.constexpr, I: tl.constexpr):
        c, bh = tl.program_id(0), tl.program_id(1)
        t = tl.arange(0, 16)
        i = tl.arange(0, I)
        d = tl.arange(0, D)
        token = (bh * (C - 1) + c) * 16 + t[:, None]
        row = token * (2 * I + D)
        record = token * (4 * I + D)
        de = tl.load(ROW_PRIOR + row + 2 * I + d[None, :])
        w2 = tl.load(W2 + (bh * C + c) * D * I + i[:, None] * D + d[None, :])
        df = tl.load(ROW_ADJ + row + I + i[None, :]).to(tl.float32) + tl.dot(de, tl.trans(w2)).to(tl.bfloat16).to(
            tl.float32
        )
        z = tl.load(RECORDS + record + 2 * I + D + i[None, :]).to(tl.float32)
        dh = tl.load(RECORDS + record + 3 * I + D + i[None, :]).to(tl.float32)
        dz_adj = tl.load(ROW_ADJ + row + i[None, :]).to(tl.float32)
        sig, a, sq, r, slope, du, radial_adj = _trajectory_row_derivatives(z, dh, dz_adj)
        r3 = r * r * r
        inner = tl.sum(dh * a, 1)
        radial = tl.where(sq > 1.0, inner * r3, 0.0)
        u = dh * r[:, None] - a * radial[:, None]
        dr = tl.sum(du * dh, 1) + 3.0 * radial_adj * inner * r * r
        da = -du * radial[:, None] + dh * (radial_adj * r3)[:, None]
        dr += tl.sum(df * a, 1)
        da += df * r[:, None] - a * tl.where(sq > 1.0, dr * r3, 0.0)[:, None]
        curvature = sig * (1.0 - sig) * (2.0 + z * (1.0 - 2.0 * sig))
        tl.store(ROW_PRIOR + row + i[None, :], da * slope + dz_adj * u * curvature)

    @triton.jit
    def _trajectory_prior_vjp(
        K,
        W1,
        DK,
        RECORDS,
        ROW_VJP,
        DP1,
        DP2,
        KS0: tl.constexpr,
        KS1: tl.constexpr,
        KS2: tl.constexpr,
        KS3: tl.constexpr,
        H: tl.constexpr,
        C: tl.constexpr,
        T: tl.constexpr,
        D: tl.constexpr,
        I: tl.constexpr,
        SEG: tl.constexpr,
        BD: tl.constexpr,
        BI: tl.constexpr,
    ):
        bh = tl.program_id(0)
        b, h = bh // H, bh % H
        seg = tl.program_id(1)
        tile = tl.program_id(2)
        d = tile // (I // BI) * BD + tl.arange(0, BD)
        s = tile % (I // BI) * BI + tl.arange(0, BI)
        t = tl.arange(0, 16)
        dp1 = tl.full((BD, BI), 0.0, tl.float32)
        dp2 = tl.full((BI, BD), 0.0, tl.float32)
        for c in tl.range(seg * SEG, tl.minimum((seg + 1) * SEG, C - 1)):
            token = (bh * (C - 1) + c) * 16 + t[:, None]
            row = token * (2 * I + D)
            record = token * (4 * I + D)
            key = tl.load(K + b * KS0 + h * KS1 + (c * 16 + t[:, None]) * KS2 + d[None, :] * KS3).to(tl.bfloat16)
            dz = tl.load(ROW_VJP + row + s[None, :])
            dh = tl.load(ROW_VJP + row + I + s[None, :])
            feat = tl.load(RECORDS + record + I + s[None, :])
            err = tl.load(RECORDS + record + 2 * I + d[None, :])
            de = tl.load(ROW_VJP + row + 2 * I + d[None, :])
            # The first inner tile also finishes this output-channel stripe of
            # dK. Each token/coordinate has one writer; no atomics or extra pass.
            if tile % (I // BI) == 0:
                inner = tl.arange(0, I)
                all_dz = tl.load(ROW_VJP + row + inner[None, :])
                w = tl.load(W1 + (bh * C + c) * D * I + d[:, None] * I + inner[None, :])
                address = (bh * T + c * 16 + t[:, None]) * D + d[None, :]
                dk = tl.load(DK + address).to(tl.float32)
                dk += tl.dot(all_dz, tl.trans(w)).to(tl.bfloat16).to(tl.float32)
                tl.store(DK + address, dk)
            dp1 += tl.dot(tl.trans(key), dz).to(tl.bfloat16).to(tl.float32)
            dp2 += tl.dot(tl.trans(dh), err).to(tl.bfloat16).to(tl.float32) + tl.dot(tl.trans(feat), de).to(
                tl.bfloat16
            ).to(tl.float32)
        dest = (bh * (tl.cdiv(C - 1, SEG) + 1) + seg) * D * I
        tl.store(DP1 + dest + d[:, None] * I + s[None, :], dp1)
        tl.store(DP2 + dest + s[:, None] * D + d[None, :], dp2)


@torch.library.custom_op("pace::trajectory_states", mutates_args=())
def _trajectory_states(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    cache: bool,
    save: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    b, h, length, d = q.shape
    inner = p1.size(-1)
    visible = k.size(2)
    old = visible - length
    chunks = triton.cdiv(visible, 16)
    steps = visible // 16 if cache else chunks - 1
    fresh = d1.numel() == 0
    y, s1, s2, records, od1, od2, om1, om2 = _trajectory_fake(q, k, v, p1, p2, d1, d2, m1, m2, cache, save)
    outputs = y, s1, s2, records, od1, od2, om1, om2
    if not steps and not save:
        # A short prefix or one-token decode below the next update boundary.
        _trajectory_query[(1, b * h)](
            q,
            p1,
            p2,
            d1,
            d2,
            y,
            0,
            1,
            length,
            old,
            *q.stride(),
            h,
            d,
            inner,
            True,
            fresh,
            num_warps=8,
            num_stages=1,
            enable_fp_fusion=False,
        )
        return outputs
    slots = chunks if save else min(chunks, 64)
    if save:
        w1, w2, fac = s1, s2, records
    else:
        # At most 1024 tokens of BF16 query operands, independent of prefix length.
        w1 = p1.new_empty((b, h, slots, d, inner), dtype=torch.bfloat16)
        w2 = p2.new_empty((b, h, slots, inner, d), dtype=torch.bfloat16)
        fac = w1.new_empty((b, h, 16, 2 * inner + d))
    _trajectory_seed[(b * h, triton.cdiv(d * inner, 256))](
        p1, p2, d1, d2, m1, m2, w1, w2, od1, od2, om1, om2, slots, h, d * inner, 256, fresh, steps > 0
    )
    if steps:
        fg = (b * h, 1, 1)
        bd, bi = min(32, d), min(32, inner)
        ug = (b * h, d // bd, inner // bi)
        fargs = (k, v, w1, w2, fac)
        uargs = (k, p1, p2, w1, w2, od1, od2, om1, om2, fac)
        fmeta = (slots, chunks, *k.stride(), *v.stride(), h, d, inner, save)
        umeta = (slots, chunks, *k.stride(), h, d, inner, bd, bi, save)
        # Bind once; every recurrence step reuses these launchers and the same
        # stream. Chunk/slot are non-specialized scalar arguments in both binaries.
        factor = _trajectory_factors.warmup(
            *fargs, 0, 0, *fmeta, grid=fg, num_warps=8, num_stages=1, enable_fp_fusion=False
        )[fg]
        update = _trajectory_state_step.warmup(
            *uargs, 0, 0, *umeta, grid=ug, num_warps=4, num_stages=1, enable_fp_fusion=False
        )[ug]
        stream = torch.cuda.current_stream(q.device).cuda_stream
    for first in range(0, chunks, slots):
        count = min(slots, chunks - first)
        last = first + count - 1
        for c in range(first, last):
            factor(*fargs, c, c - first, *fmeta, stream=stream)
            update(*uargs, c, c - first, *umeta, stream=stream)
        _trajectory_query[(count, b * h)](
            q,
            w1,
            w2,
            d1,
            d2,
            y,
            first,
            slots,
            length,
            old,
            *q.stride(),
            h,
            d,
            inner,
            False,
            fresh,
            num_warps=8,
            num_stages=1,
            enable_fp_fusion=False,
        )
        if last < steps:
            # Consume the query window before its final update recycles slot 0.
            factor(*fargs, last, count - 1, *fmeta, stream=stream)
            update(*uargs, last, count - 1, *umeta, stream=stream)
    return outputs


@_trajectory_states.register_fake
def _trajectory_fake(q, k, v, p1, p2, d1, d2, m1, m2, cache, save):
    b, h, t, d = k.shape
    c, i = (t + 15) // 16, p1.shape[-1]
    rolling = t >= 16 if cache else c > 1
    return (
        q.new_empty(q.shape),
        p1.new_empty((b, h, c, d, i) if save else (0,), dtype=torch.bfloat16),
        p2.new_empty((b, h, c, i, d) if save else (0,), dtype=torch.bfloat16),
        p1.new_empty((b, h, c - 1, 16, 4 * i + d) if save else (0,), dtype=torch.bfloat16),
        p1.new_empty((b, h, d, i) if rolling else (0,), dtype=torch.float32),
        p2.new_empty((b, h, i, d) if rolling else (0,), dtype=torch.float32),
        p1.new_empty((b, h, d, i) if rolling else (0,), dtype=torch.float32),
        p2.new_empty((b, h, i, d) if rolling else (0,), dtype=torch.float32),
    )


@torch.library.custom_op("pace::trajectory_vjp", mutates_args=())
def _trajectory_vjp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    records: torch.Tensor,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, h, t, d = k.shape
    c, i = s1.shape[2], s1.shape[-1]
    full = (c - 1) * 16
    dq = q.new_empty(q.shape)
    dw1, dw2 = torch.empty_like(s1), torch.empty_like(s2)
    _trajectory_read_vjp[(c, b * h)](
        q,
        dy,
        s1,
        s2,
        dq,
        dw1,
        dw2,
        *q.stride(),
        *dy.stride(),
        h,
        t,
        c,
        d,
        i,
        num_warps=8,
        num_stages=1,
        enable_fp_fusion=False,
    )
    if c == 1:
        return (
            dq,
            torch.zeros_like(k),
            torch.zeros_like(v),
            dw1.sum((0, 2), dtype=torch.float32),
            dw2.sum((0, 2), dtype=torch.float32),
        )
    segments = triton.cdiv(c - 1, 16)
    dp1 = s1.new_empty((b, h, segments + 1, d, i), dtype=torch.float32)
    dp2 = s2.new_empty((b, h, segments + 1, i, d), dtype=torch.float32)
    grid = (b * h, triton.cdiv(d * i, 128))
    _trajectory_adjoint[grid](dw1, dp1, c, d * i, 1.0 / d, 128, 16, enable_fp_fusion=False)
    _trajectory_adjoint[grid](dw2, dp2, c, d * i, 0.5, 128, 16, enable_fp_fusion=False)
    dk, dv = k.new_empty(k.shape), v.new_empty(v.shape)
    # The final key chunk has no later query. Initialize just its unused tail.
    dk[:, :, full:].zero_()
    dv[:, :, full:].zero_()
    rows = s1.new_empty((b, h, full, 2 * i + d))
    _trajectory_factor_vjp[(c - 1, b * h)](
        k,
        records,
        dw1,
        dw2,
        dk,
        rows,
        *k.stride(),
        h,
        c,
        t,
        d,
        i,
        num_warps=8,
        num_stages=1,
        enable_fp_fusion=False,
    )
    del dw1, dw2
    prior_rows = torch.empty_like(rows)
    _trajectory_error_vjp[(c - 1, b * h)](
        records, s2, dv, rows, prior_rows, c, t, d, i, num_warps=8, num_stages=1, enable_fp_fusion=False
    )
    _trajectory_local_vjp[(c - 1, b * h)](
        records, s2, rows, prior_rows, c, d, i, num_warps=8, num_stages=1, enable_fp_fusion=False
    )
    bd, bi = min(32, d), min(32, i)
    _trajectory_prior_vjp[(b * h, segments, (d // bd) * (i // bi))](
        k, s1, dk, records, prior_rows, dp1, dp2, *k.stride(), h, c, t, d, i, 16, bd, bi, enable_fp_fusion=False
    )
    return (
        dq,
        dk,
        dv,
        dp1.sum((0, 2)),
        dp2.sum((0, 2)),
    )


@_trajectory_vjp.register_fake
def _trajectory_vjp_fake(q, k, v, s1, s2, records, dy):
    return (
        q.new_empty(q.shape),
        torch.empty_like(k),
        torch.empty_like(v),
        s1.new_empty(s1.shape[1:2] + s1.shape[3:], dtype=torch.float32),
        s2.new_empty(s2.shape[1:2] + s2.shape[3:], dtype=torch.float32),
    )


def _trajectory_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:3], *output[1:4])
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)


def _trajectory_backward(ctx, dy, *unused):
    return (*_trajectory_vjp(*ctx.saved_tensors, dy), None, None, None, None, None, None)


_trajectory_states.register_autograd(_trajectory_backward, setup_context=_trajectory_setup)


class _TrajectoryWindow:
    """One reusable graph over 64 consecutive updates to a single weight slot."""

    chunks = 64
    tokens = chunks * 16
    state_names = ("d1", "d2", "m1", "m2", "w1_cur", "w2_cur")

    def __init__(self, q, p1, p2):
        started = time.perf_counter()
        b, h, _, d = q.shape
        self.geometry = b, h, d, p1.size(-1)
        self.priors = (p1.detach(), p2.detach())
        self.lock = threading.Lock()
        self.graph = torch.cuda.CUDAGraph()
        self.replays = 0
        stream = torch.cuda.Stream(device=q.device)
        stream.wait_stream(torch.cuda.current_stream(q.device))
        self.last_stream = stream
        self.recorded_streams = {stream.cuda_stream}
        with torch.cuda.stream(stream):
            self.q, self.k, self.v, self.y = (q.new_zeros(b, h, self.tokens, d) for _ in range(4))
            self.carry = tuple(p.new_zeros(b, *p.shape, dtype=torch.float32) for p in (p1, p2, p1, p2))
            self.weights = tuple(p.new_empty(b, *p.shape, dtype=torch.bfloat16).copy_(p) for p in self.priors)
            self.factors = q.new_empty(b, h, 16, 2 * p1.size(-1) + d, dtype=torch.bfloat16)
            for p in self.priors:
                p.record_stream(stream)
            for i in range(self.chunks):
                self._chunk(i, True)
            # Arguments, output buffers and all kernel specializations exist before capture.
            with torch.cuda.graph(self.graph, stream=stream):
                for i in range(self.chunks):
                    self._chunk(i, True)
        self.capture_ms = (time.perf_counter() - started) * 1000

    def _chunk(self, index, update):
        b, h, d, inner = self.geometry
        slots = 1
        _trajectory_query[(1, b * h)](
            self.q, *self.weights, *self.carry[:2], self.y, index, slots, self.tokens, 0, *self.q.stride(),
            h, d, inner, False, False, num_warps=8, num_stages=1, enable_fp_fusion=False,
        )
        if update:
            # Including the final update must refresh slot zero for the next replay.
            chunks = self.chunks + 1
            _trajectory_factors[(b * h, 1, 1)](
                self.k, self.v, *self.weights, self.factors, index, 0, slots, chunks,
                *self.k.stride(), *self.v.stride(), h, d, inner, False,
                num_warps=8, num_stages=1, enable_fp_fusion=False,
            )
            bd, bi = min(32, d), min(32, inner)
            _trajectory_state_step[(b * h, d // bd, inner // bi)](
                self.k, *self.priors, *self.weights, *self.carry, self.factors, index, 0, slots, chunks,
                *self.k.stride(), h, d, inner, bd, bi, False,
                num_warps=4, num_stages=1, enable_fp_fusion=False,
            )

    def tensors(self):
        return (self.q, self.k, self.v, self.y), (*self.carry, *self.weights, self.factors)

    def prefill(self, q, k, v, cache, old):
        length = q.size(2)
        visible = old + length
        chunks = (visible + 15) // 16
        updates = visible // 16 if cache is not None else chunks - 1
        out = q.new_empty(q.shape)
        with self.lock:
            current = torch.cuda.current_stream(q.device)
            if current != self.last_stream:
                current.wait_stream(self.last_stream)
                self.last_stream = current
            if current.cuda_stream not in self.recorded_streams:
                staging, workspace = self.tensors()
                for tensor in (*staging, *workspace, *self.priors):
                    tensor.record_stream(current)
                self.recorded_streams.add(current.cuda_stream)
            if cache is None:
                for carry in self.carry:
                    carry.zero_()
                for w, p in zip(self.weights, self.priors):
                    w.copy_(p)
            else:
                for name, buf in zip(self.state_names, (*self.carry, *self.weights)):
                    buf.copy_(cache[name])

            for first in range(0, chunks, self.chunks):
                begin = first * 16
                count = min(self.tokens, visible - begin)
                stale = old if first == 0 else 0
                if stale:
                    self.q[:, :, :stale].zero_()
                    self.k[:, :, :stale].copy_(cache["tail_k"][:, :, :stale])
                    self.v[:, :, :stale].copy_(cache["tail_v"][:, :, :stale])
                src = slice(begin + stale - old, begin + count - old)
                for dst, new in ((self.q, q), (self.k, k), (self.v, v)):
                    dst[:, :, stale:count].copy_(new[:, :, src])
                if count == self.tokens:
                    # An uncached aligned terminal query also uses this graph.
                    # Its last update touches only private scratch after the read.
                    self.graph.replay()
                    self.replays += 1
                else:
                    if count % 16:
                        self.q[:, :, count:(count + 15) // 16 * 16].zero_()
                    for i in range((count + 15) // 16):
                        self._chunk(i, first + i < updates)
                out[:, :, src].copy_(self.y[:, :, stale:count])

            if cache is not None:
                for name, buf in zip(self.state_names, (*self.carry, *self.weights)):
                    cache[name].copy_(buf)
                rem = visible % 16
                if rem:
                    cache["tail_k"][:, :, :rem].copy_(k[:, :, -rem:])
                    cache["tail_v"][:, :, :rem].copy_(v[:, :, -rem:])
        return out


class ChunkMLPMemory(nn.Module):
    _window_init_lock = threading.Lock()

    def __init__(self, heads, dimension, inner, chunk=16):
        super().__init__()
        self.dimension, self.chunk = dimension, chunk
        self.w1 = nn.Parameter(torch.randn(heads, dimension, inner) / math.sqrt(dimension))
        self.w2 = nn.Parameter(torch.randn(heads, inner, dimension) / math.sqrt(inner))
        self.trajectory_plans = {}
        self._trajectory_workspaces = {}

    def __getstate__(self):
        state = super().__getstate__()
        state["_trajectory_workspaces"] = {}
        state["trajectory_plans"] = {}
        return state

    def trajectory_workspace_bytes(self):
        windows = tuple(self._trajectory_workspaces.values())
        staging = workspace = reserved = 0
        for win in windows:
            staging_tensors, work_tensors = win.tensors()
            staging += sum(t.numel() * t.element_size() for t in staging_tensors)
            workspace += sum(t.numel() * t.element_size() for t in work_tensors)
            pool = win.graph.pool()
            reserved += sum(seg["total_size"] for seg in torch.cuda.memory_snapshot(pool)
                            if seg["device"] == win.q.device.index and tuple(seg["segment_pool_id"]) == pool)
        return dict(staging_bytes=staging, workspace_bytes=workspace, graph_pool_reserved_bytes=reserved)

    def _graph_prefill(self, q, k, v, cache, *, start):
        old = start % 16
        if old + q.size(2) < _TrajectoryWindow.tokens:
            return self._infer(q, k, v, cache, start, False, "graph")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("trajectory prefill requires a stream outside active CUDA graph capture")
        key = (q.device, q.dtype, q.size(0))
        with torch.cuda.device(q.device):
            with self._window_init_lock:
                win = self._trajectory_workspaces.get(key)
                if win is None or any(a.data_ptr() != b.data_ptr() for a, b in zip(win.priors, (self.w1, self.w2))):
                    win = _TrajectoryWindow(q, self.w1, self.w2)
                    self._trajectory_workspaces[key] = win
            return win.prefill(q, k, v, cache, old)

    @staticmethod
    def _mm(x, y):
        if x.is_cuda:
            return (x.to(torch.bfloat16) @ y.to(torch.bfloat16)).float()
        return x @ y

    @staticmethod
    def features(z):
        s = z.sigmoid()
        a = z * s
        sq = a.square().sum(-1, keepdim=True)
        inv = sq.clamp_min(1.0).rsqrt()
        return a * inv, (s, a, inv, sq > 1.0)

    def gradients(self, k, v, w1, w2):
        z = self._mm(k, w1)
        features, (s, a, inv, outside) = self.features(z)
        err = self._mm(features, w2) - v
        g2 = self._mm(features.mT, err) / self.chunk
        dh = self._mm(err, w2.mT)
        radial = a * (dh * a).sum(-1, keepdim=True) * inv.pow(3)
        dz = (dh * inv - torch.where(outside, radial, 0.0)) * (s + z * s * (1.0 - s))
        return self._mm(k.mT, dz) / self.chunk, g2

    def _states(self, k, v, carry):
        d1, d2, m1, m2 = carry
        states1, states2 = [], []
        with torch.no_grad():
            for start in range(0, k.shape[2], self.chunk):
                end = start + self.chunk
                w1, w2 = self.w1 + d1, self.w2 + d2
                states1.append(w1)
                states2.append(w2)
                if end < k.shape[2]:
                    g1, g2 = self.gradients(k[:, :, start:end], v[:, :, start:end], w1, w2)
                    m1, m2 = 0.9 * m1 + 0.1 * g1, 0.9 * m2 + 0.1 * g2
                    d1, d2 = 0.99 * d1 - m1 / self.dimension, 0.99 * d2 - 0.5 * m2
        return torch.stack(states1, 2), torch.stack(states2, 2)

    @staticmethod
    def _prefix(g, decay):
        carry = torch.zeros_like(g[:, :, 0])
        out = []
        for z in g.split(32, dim=2):
            t = torch.arange(z.shape[2], device=g.device, dtype=g.dtype)
            powers = (decay**t).view(1, 1, -1, 1, 1)
            y = (z / powers).cumsum(2) * powers + powers * decay * carry.unsqueeze(2)
            out.append(y)
            carry = y[:, :, -1]
        return torch.cat(out, 2)

    def _surrogate(self, g, rate):
        a, b = 0.99, 0.9
        delta = -rate * (1.0 - b) * (a * self._prefix(g, a) - b * self._prefix(g, b)) / (a - b)
        return F.pad(delta, (0, 0, 0, 0, 1, 0))

    def forward_infer(self, q, k, v, cache, *, start, traj_boundary, mode="optimized"):
        if start is not None and start % 16 + q.size(2) < _TrajectoryWindow.tokens:
            mode = "graph"
        if mode == "optimized" and q.is_cuda:
            phase = ("decode", traj_boundary) if start is None else ("prefill", start % self.chunk)
            prior_addresses = () if start is None else (self.w1.data_ptr(), self.w2.data_ptr())
            key = str((q.device, q.dtype, tuple(q.shape), q.stride(), k.stride(), v.stride(), phase,
                       cache is not None, prior_addresses))
            if key not in self.trajectory_plans:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("trajectory geometry must be warmed before capture")
                self.trajectory_plans[key] = self._qualify_infer(q, k, v, cache, start, traj_boundary)
            mode = self.trajectory_plans[key]["selected"]
        return self._infer(q, k, v, cache, start, traj_boundary, mode)

    def _qualify_infer(self, q, k, v, cache, start, closing):
        def run(mode, timed):
            state = {name: tensor.clone() for name, tensor in cache.items()} if cache is not None else None
            if timed:
                return _inference_ms(lambda: self._infer(q, k, v, state, start, closing, mode))
            y = self._infer(q, k, v, state, start, closing, mode)
            checked = {"output": y}
            if state is not None:
                checked.update((key, state[key]) for key in ("d1", "d2", "m1", "m2", "w1_cur", "w2_cur"))
                rem = self.chunk if start is None else (start + q.size(2)) % self.chunk
                checked.update((key, state[key][:, :, :rem]) for key in ("tail_k", "tail_v"))
            return checked

        eager = run("graph", False)
        fused = run("optimized", False)
        carry_tol = dict(atol=0.005, rtol=0.002, mean_atol=0.0005)
        output_tol = dict(atol=0.03, rtol=0.02, mean_atol=0.004)
        close = all(
            _numerically_close(fused[key], ref, **(carry_tol if key in ("d1", "d2", "m1", "m2") else output_tol))
            for key, ref in eager.items()
        )
        del eager, fused
        candidate = "window_graph" if start is not None else "fused"
        report = {"selected": "graph", "candidate": candidate, "numerically_close": close}
        if close:
            ref_ms = run("graph", True)
            fused_ms = run("optimized", True)
            report.update(tiled_ms=ref_ms)
            report[candidate + "_ms"] = fused_ms
            if fused_ms < ref_ms:
                report["selected"] = "optimized"
        return report

    def _infer(self, q, k, v, cache, start, traj_boundary, mode):
        if q.is_cuda and start is not None and mode == "optimized":
            return self._graph_prefill(q, k, v, cache, start=start)
        if cache is None:
            return self(q, k, v)
        b, h, length, d = q.shape
        inner = self.w1.shape[-1]
        carry = tuple(cache[key] for key in ("d1", "d2", "m1", "m2"))
        tk, tv = cache["tail_k"], cache["tail_v"]
        w1, w2 = cache["w1_cur"], cache["w2_cur"]
        if not q.is_cuda or start is not None:
            pos = int(cache["pos_gpu"][0]) if start is None else start
            old = pos % self.chunk
            state = {"carry": carry, "tail_k": tk[:, :, :old], "tail_v": tv[:, :, :old]}
            y = self(q, k, v, state)
            for dst, src in zip(carry, state["carry"]):
                dst.copy_(src)
            rem = state["tail_k"].size(2)
            tk[:, :, :rem].copy_(state["tail_k"])
            tv[:, :, :rem].copy_(state["tail_v"])
            cache["w1_cur"].copy_(self.w1 + carry[0])
            cache["w2_cur"].copy_(self.w2 + carry[1])
            return y
        out = q.new_empty(q.shape)
        # 32x64 on D=128 causes local-memory spills on SM90 (the full 16x256
        # factor rows survive both projections). Smaller state tiles avoid them.
        bd, bi = (16, 32) if d == 128 else (min(32, d), min(64, inner))
        slot = cache["pos_gpu"].remainder(16).long()
        tk.index_copy_(2, slot, k)
        tv.index_copy_(2, slot, v)
        if mode == "graph":
            # The original token query reads BI=32 stripes when a chunk is
            # open, then the original full-matrix slot on its sixteenth row.
            rw1, rw2 = (w1, w2) if traj_boundary else (self.w1, self.w2)
            _trajectory_query[(1, b * h)](
                q, rw1, rw2, carry[0], carry[1], out, 0, 1, 1, cache["pos_gpu"],
                *q.stride(), h, d, inner, not traj_boundary, False, True,
                num_warps=8, num_stages=1, enable_fp_fusion=False,
            )
            if traj_boundary:
                fac = tk.new_empty(b, h, 16, 2 * inner + d)
                _trajectory_factors[(b * h, 1, 1)](
                    tk, tv, w1, w2, fac, 0, 0, 1, 2, *tk.stride(), *tv.stride(), h, d, inner,
                    False, num_warps=8, num_stages=1, enable_fp_fusion=False,
                )
                bd, bi = min(32, d), min(32, inner)
                _trajectory_state_step[(b * h, d // bd, inner // bi)](
                    tk, self.w1, self.w2, w1, w2, *carry, fac, 0, 0, 1, 2, *tk.stride(),
                    h, d, inner, bd, bi, False, num_warps=4, num_stages=1, enable_fp_fusion=False,
                )
            return out
        _trajectory_decode_read[(b * h,)](
            q, w1, w2, out, *q.stride(), h, d, inner, traj_boundary,
            num_warps=8, num_stages=1, enable_fp_fusion=False
        )
        if traj_boundary:
            _trajectory_decode_boundary[(b * h,)](
                tk, tv, self.w1, self.w2, *carry, w1, w2, h, d, inner,
                bd, bi, num_warps=8, num_stages=1, enable_fp_fusion=False
            )
        return out

    def forward(self, q, k, v, cache=None):
        dtype = q.dtype
        if not q.is_cuda:
            q, k, v = q.float(), k.float(), v.float()
        b, h, length, d = q.shape
        s = self.w1.shape[-1]
        if cache is not None and "carry" in cache:
            carry = cache["carry"]
            old = cache["tail_k"].shape[2]
            if old:
                k = torch.cat((cache["tail_k"], k), 2)
                v = torch.cat((cache["tail_v"], v), 2)
        else:
            old = 0
            if q.is_cuda:
                # An empty initial carry represents exact zeros inside the kernel.
                carry = (self.w1.new_empty(0),) * 4
            else:
                d1 = self.w1.new_zeros(b, h, d, s)
                d2 = self.w2.new_zeros(b, h, s, d)
                carry = (d1, d2, torch.zeros_like(d1), torch.zeros_like(d2))
        count = (k.shape[2] + self.chunk - 1) // self.chunk
        if q.is_cuda:
            with torch.set_grad_enabled(torch.is_grad_enabled() and cache is None):
                output, _, _, _, *updated = _trajectory_states(
                    q, k, v, self.w1, self.w2, *carry, cache is not None, torch.is_grad_enabled()
                )
            if cache is not None:
                full = (k.shape[2] // self.chunk) * self.chunk
                cache["carry"] = updated if full else carry
                cache["tail_k"], cache["tail_v"] = k[:, :, full:].clone(), v[:, :, full:].clone()
            return output
        if cache is not None or not torch.is_grad_enabled():
            # CPU reference also reads each chunk before updating its single carry.
            d1, d2, m1, m2 = carry
            reads = []
            for first in range(0, k.shape[2], self.chunk):
                stop = first + self.chunk
                w1, w2 = self.w1 + d1, self.w2 + d2
                queries = q[:, :, max(0, first - old) : stop - old]
                feat, _ = self.features(queries @ w1)
                reads.append(feat @ w2)
                if stop < k.shape[2] or (cache is not None and stop == k.shape[2]):
                    with torch.no_grad():
                        g1, g2 = self.gradients(k[:, :, first:stop], v[:, :, first:stop], w1, w2)
                        m1, m2 = 0.9 * m1 + 0.1 * g1, 0.9 * m2 + 0.1 * g2
                        d1, d2 = 0.99 * d1 - m1 / self.dimension, 0.99 * d2 - 0.5 * m2
            if cache is not None:
                full = k.shape[2] // self.chunk * self.chunk
                cache["carry"] = (d1, d2, m1, m2)
                cache["tail_k"], cache["tail_v"] = k[:, :, full:].clone(), v[:, :, full:].clone()
            return torch.cat(reads, 2).to(dtype)
        w1, w2 = self._states(k, v, carry)
        pri1, pri2 = self.w1.unsqueeze(0).unsqueeze(2), self.w2.unsqueeze(0).unsqueeze(2)
        s1, s2 = pri1, pri2
        if count > 1:
            full = (count - 1) * self.chunk
            ks = k[:, :, :full].reshape(b, h, count - 1, self.chunk, d)
            vs = v[:, :, :full].reshape_as(ks)
            g1, g2 = self.gradients(
                ks, vs, w1[:, :, :-1] + (pri1 - pri1.detach()), w2[:, :, :-1] + (pri2 - pri2.detach())
            )
            s1, s2 = pri1 + self._surrogate(g1, 1.0 / d), pri2 + self._surrogate(g2, 0.5)
        w1, w2 = w1 + (s1 - s1.detach()), w2 + (s2 - s2.detach())
        trailing = count * self.chunk - old - length
        if old or trailing:
            q = F.pad(q, (0, 0, old, trailing))
        qp = q.reshape(b, h, count, self.chunk, d)
        f, _ = self.features(self._mm(qp, w1))
        return self._mm(f, w2).reshape(b, h, -1, d)[:, :, old : old + length].to(dtype)


if _has_triton:

    @triton.jit
    def _sinkhorn_tile(logits, Den, row, rows, EPS: tl.constexpr, SAVE: tl.constexpr):
        stats = row[:, None] * 156 + tl.arange(0, 4)[None, :]
        z = tl.exp(logits - tl.max(logits, 2)[:, :, None])
        x = z / tl.sum(z, 2)[:, :, None] + EPS
        col = tl.sum(x, 1) + EPS
        if SAVE:
            tl.store(Den + stats, col, row[:, None] < rows)
        x = x / col[:, None, :]
        for i in tl.range(19, loop_unroll_factor=1):
            r = tl.sum(x, 2) + EPS
            x = x / r[:, :, None]
            c = tl.sum(x, 1) + EPS
            x = x / c[:, None, :]
            if SAVE:
                tl.store(Den + stats + (2 * i + 1) * 4, r, row[:, None] < rows)
                tl.store(Den + stats + (2 * i + 2) * 4, c, row[:, None] < rows)
        return x

    @triton.jit
    def _sinkhorn_fwd(X, Y, Den, rows, EPS: tl.constexpr, SAVE: tl.constexpr, BR: tl.constexpr):
        row = tl.program_id(0) * BR + tl.arange(0, BR)
        j = tl.arange(0, 4)
        off = row[:, None, None] * 16 + j[None, :, None] * 4 + j[None, None, :]
        logits = tl.load(X + off, row[:, None, None] < rows, 0)
        norm = _sinkhorn_tile(logits, Den, row, rows, EPS, SAVE)
        tl.store(Y + off, norm, row[:, None, None] < rows)

    @triton.jit
    def _sinkhorn_bwd(X, Y, DY, Den, DX, rows, BR: tl.constexpr):
        row = tl.program_id(0) * BR + tl.arange(0, BR)
        j = tl.arange(0, 4)
        off = row[:, None, None] * 16 + j[None, :, None] * 4 + j[None, None, :]
        stats = row[:, None] * 156 + j[None, :]
        x = tl.load(Y + off, row[:, None, None] < rows, 0)
        g = tl.load(DY + off, row[:, None, None] < rows, 0)
        for i in tl.range(19, loop_unroll_factor=1):
            col = tl.load(Den + stats + (38 - 2 * i) * 4, row[:, None] < rows, 1)
            g = (g - tl.sum(g * x, 1)[:, None, :]) / col[:, None, :]
            x = x * col[:, None, :]
            r = tl.load(Den + stats + (37 - 2 * i) * 4, row[:, None] < rows, 1)
            g = (g - tl.sum(g * x, 2)[:, :, None]) / r[:, :, None]
            x = x * r[:, :, None]
        col = tl.load(Den + stats, row[:, None] < rows, 1)
        g = (g - tl.sum(g * x, 1)[:, None, :]) / col[:, None, :]
        logits = tl.load(X + off, row[:, None, None] < rows, 0)
        z = tl.exp(logits - tl.max(logits, 2)[:, :, None])
        p = z / tl.sum(z, 2)[:, :, None]
        tl.store(DX + off, p * (g - tl.sum(g * p, 2)[:, :, None]), row[:, None, None] < rows)


class _Sinkhorn(torch.autograd.Function):
    """Keep a 4×4 mix on chip; its row/column divisors reconstruct the reverse path."""

    @staticmethod
    def forward(ctx, mix, eps):
        rows = mix.numel() // 16
        save = mix.requires_grad
        den = mix.new_empty((rows, 39, 4) if save else (0,))
        out = torch.empty_like(mix)
        _sinkhorn_fwd[(triton.cdiv(rows, 8),)](mix, out, den, rows, eps, save, 8)
        ctx.save_for_backward(mix, out, den)
        return out

    @staticmethod
    def backward(ctx, grad):
        mix, y, den = ctx.saved_tensors
        rows = y.numel() // 16
        dx = torch.empty_like(y)
        _sinkhorn_bwd[(triton.cdiv(rows, 8),)](mix, y, grad.contiguous(), den, dx, rows, 8)
        return dx, None


class HyperConnection4(nn.Module):
    def __init__(self, h, kind, rank, eps, final=False):
        super().__init__()
        self.kind, self.eps, self.final = kind, eps, final
        if kind == "mhc" and not final:
            self.fn = nn.Linear(4 * h, 24, bias=False)
            self.scale = nn.Parameter(torch.full((3,), 0.01))
            self.base = nn.Parameter(torch.zeros(24))
            with torch.no_grad():
                self.base[8:].copy_((torch.eye(4) * 4).flatten())
        elif kind == "hc":
            self.norm = nn.Parameter(torch.ones(4, h))
            self.down = nn.Linear(4 * h, rank, bias=False)
            self.up = nn.Linear(rank, 4 * h, bias=False)
            if not final:
                self.inject = nn.Linear(4 * h, 4, bias=False)

    def forward(self, streams):
        s = streams.float()
        if self.kind == "mhc":
            if self.final:
                return s.mean(-2).to(streams.dtype)
            flat = s.flatten(-2)
            flat = flat * (flat.square().mean(-1, keepdim=True) + self.eps).rsqrt()
            pre, post, mix = self.fn(flat).float().split((4, 4, 16), -1)
            a, b, c = self.base.split((4, 4, 16))
            pre = (pre * self.scale[0] + a).sigmoid() + self.eps
            post = 2 * (post * self.scale[1] + b).sigmoid()
            mix = (mix * self.scale[2] + c).unflatten(-1, (4, 4))
            if mix.is_cuda:
                mix = _Sinkhorn.apply(mix, self.eps)
            else:
                mix = mix.softmax(-1) + self.eps
                mix = mix / (mix.sum(-2, keepdim=True) + self.eps)
                for _ in range(19):
                    mix = mix / (mix.sum(-1, keepdim=True) + self.eps)
                    mix = mix / (mix.sum(-2, keepdim=True) + self.eps)
            return (pre.unsqueeze(-1) * s).sum(-2).to(streams.dtype), (post, mix)
        z = s * (s.square().mean(-1, keepdim=True) + self.eps).rsqrt() * self.norm
        flat = z.flatten(-2)
        weights = self.up(F.silu(self.down(flat) / 4)).float().sigmoid().view_as(s)
        read = (weights * z).mean(-2).to(streams.dtype)
        if self.final:
            return read
        return read, (2 * (self.inject(flat).float() / 4).sigmoid(), None)

    @_exact_inference(lambda mod, streams: mod(streams))
    def read_infer(self, streams):
        if not streams.is_cuda:
            return self(streams)
        b, t, _, h = streams.shape
        rows = b * t
        read = streams.new_empty(b, t, h)
        mhc = self.kind == "mhc"
        if mhc and self.final:
            _hc_read[(rows, triton.cdiv(h, 128))](
                streams, streams, streams, streams, read, *streams.stride(), t, h, True, True, 128,
                enable_fp_fusion=False
            )
            return read
        packed = streams.new_empty(b, t, 4 * h)
        inv = packed if mhc else streams.new_empty(rows, 4, dtype=torch.float32)
        _hc_pack[(rows, 1 if mhc else 4)](
            streams, streams if mhc else self.norm, packed, inv, *streams.stride(), t, h, self.eps, mhc,
            triton.next_power_of_2(4 * h if mhc else h), enable_fp_fusion=False
        )
        if mhc:
            coef = self.fn(packed)
            pre = streams.new_empty(b, t, 4, dtype=torch.float32)
            post = torch.empty_like(pre)
            mix = streams.new_empty(b, t, 4, 4, dtype=torch.float32)
            _mhc_coeff[(triton.cdiv(rows, 8),)](coef, self.base, self.scale, pre, post, mix, rows, self.eps, 8,
                                              enable_fp_fusion=False)
            gain = pre
        else:
            gain = self.up(F.silu(self.down(packed) / 4))
            post = None if self.final else 2 * (self.inject(packed).float() / 4).sigmoid()
            mix = None
        _hc_read[(rows, triton.cdiv(h, 128))](
            streams, gain, inv, gain if mhc else self.norm, read, *streams.stride(), t, h, mhc, False, 128,
            enable_fp_fusion=False
        )
        return read if self.final else (read, (post, mix))

    @_exact_inference(lambda mod, streams, delta, state: mod.write(streams, delta, state))
    def write_infer(self, streams, delta, state):
        if not streams.is_cuda:
            return self.write(streams, delta, state)
        b, t, _, h = streams.shape
        post, mix = state
        y = delta.new_empty(b, t, 4, h)
        _hc_write[(triton.cdiv(h, 128), b*t)](
            streams, delta.contiguous(), post, post if mix is None else mix, y, *streams.stride(), t, h,
            mix is not None, 128, enable_fp_fusion=False
        )
        return y

    def write(self, streams, delta, state):
        post, mix = state
        if self.kind == "mhc":
            # mix[..., i, j] routes input stream i into output stream j.
            # Four broadcast products let Inductor fuse the mix and injection.
            weights = mix.float().unbind(-2)
            values = streams.unbind(-2)
            streams = weights[0].unsqueeze(-1) * values[0].unsqueeze(-2)
            for i in range(1, 4):
                streams = streams + weights[i].unsqueeze(-1) * values[i].unsqueeze(-2)
        return (streams + post.unsqueeze(-1) * delta.unsqueeze(-2)).to(delta.dtype)


class CausalNgramMemory(nn.Module):
    def __init__(self, h, vocab, slots, dim, eps):
        super().__init__()
        self.boundary = vocab
        self.tables = nn.ModuleList([nn.Embedding(slots, dim) for _ in range(2)])
        self.project = nn.Linear(2 * dim, h, bias=False)
        self.norm = RMSNorm(h, eps)
        self.gate = nn.Linear(h, h, bias=False)

    def forward_infer(self, ids, x, cache):
        if ids.is_cuda and ids.size(1) == 1:
            ix = ids.new_empty(ids.size(0), 1, 2)
            _hash_decode[(ids.size(0),)](
                ids, cache["ids"], ix, ix, ix, ix, ids.stride(0), self.tables[0].num_embeddings,
                0, 2, 2, False, num_warps=1,
            )
            lexical = torch.cat((self.tables[0](ix[..., 0]), self.tables[1](ix[..., 1])), -1)
            return self.project(lexical) * self.gate(self.norm(x)).sigmoid()
        state = {"ids": cache["ids"]}
        y = self(ids, x, state)
        cache["ids"].copy_(state["ids"])
        return y

    def forward(self, ids, x, cache=None):
        prev = cache["ids"] if cache is not None and "ids" in cache else ids.new_full((len(ids), 2), self.boundary)
        extended = torch.cat((prev, ids), 1).long()
        if cache is not None:
            cache["ids"] = extended[:, -2:].contiguous()
        a, b, c = extended[:, :-2], extended[:, 1:-1], extended[:, 2:]
        pair = b * 1000003 + c
        triple = (a * 1000003 + b) * 1000003 + c
        n = self.tables[0].num_embeddings
        lexical = torch.cat((self.tables[0](pair % n), self.tables[1](triple % n)), -1)
        return self.project(lexical) * self.gate(self.norm(x)).sigmoid()


def _prime_sizes(base, count):
    sizes = []
    candidate = base
    while len(sizes) < count:
        if candidate >= 2 and all(candidate % i for i in range(2, math.isqrt(candidate) + 1)):
            sizes.append(candidate)
        candidate += 1
    return sizes


class EngramTable(nn.Module):
    def __init__(self, h, vocab, dim, heads, rows, base, eps, eos, seed=17):
        super().__init__()
        self.eos, self.eps, self.h = eos, eps, h
        sizes = _prime_sizes(base, heads)
        self.register_buffer("sizes", torch.tensor(sizes), persistent=False)
        self.register_buffer("offsets", torch.tensor([sum(sizes[:i]) for i in range(heads)]), persistent=False)
        mask = (1 << 64) - 1
        multipliers = []
        for i in range(3):
            z = (seed + 0x9E3779B97F4A7C15 * (i + 2)) & mask
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            z ^= z >> 31
            multipliers.append(2 * (z % (((1 << 63) - 1) // vocab // 2)) + 1)
        self.register_buffer("mult", torch.tensor(multipliers, dtype=torch.int64), persistent=False)
        self.table = nn.Embedding(rows, dim // heads)
        self.key = nn.Linear(dim, 4 * h, bias=False)
        self.value = nn.Linear(dim, h, bias=False)
        self.scales = nn.Parameter(torch.ones(3, 4, h))
        self.conv = nn.Conv1d(4 * h, 4 * h, 4, groups=4 * h, dilation=3, bias=False)
        nn.init.zeros_(self.conv.weight)

    def _norm(self, x, i):
        z = x.float()
        return z * (z.square().mean(-1, keepdim=True) + self.eps).rsqrt() * self.scales[i]

    def forward_infer(self, ids, streams, cache):
        if ids.is_cuda and ids.size(1) == 1:
            heads = self.sizes.numel()
            ix = ids.new_empty(ids.size(0), 1, heads)
            _hash_decode[(ids.size(0),)](
                ids, cache["ids"], ix, self.mult, self.sizes, self.offsets, ids.stride(0),
                0, self.eos, heads, triton.next_power_of_2(heads), True, num_warps=1,
            )
            gated, z = self._features(ix, streams)
            padded = torch.cat((cache["conv"], z), -1)
            cache["conv"].copy_(padded[..., -9:])
            return (gated + F.silu(self.conv(padded)).transpose(1, 2).unflatten(-1, (4, self.h))).to(streams.dtype)
        state = {"ids": cache["ids"], "conv": cache["conv"]}
        y = self(ids, streams, state)
        cache["ids"].copy_(state["ids"])
        cache["conv"].copy_(state["conv"])
        return y

    def forward(self, ids, streams, cache=None):
        prev = cache["ids"] if cache is not None and "ids" in cache else ids.new_full((len(ids), 2), self.eos)
        sequence = torch.cat((prev, ids), 1).long()
        a, b, c = sequence[:, :-2], sequence[:, 1:-1], sequence[:, 2:]
        # Hashes stop at inserted EOS document boundaries.
        a = torch.where((b == self.eos) | (c == self.eos), self.eos, a)
        b = torch.where(c == self.eos, self.eos, b)
        pair = (c * self.mult[0]) ^ (b * self.mult[1])
        triple = pair ^ (a * self.mult[2])
        half = self.sizes.numel() // 2
        indices = (
            torch.cat((pair[..., None] % self.sizes[:half], triple[..., None] % self.sizes[half:]), -1)
            + self.offsets
        )
        gated, z = self._features(indices, streams)
        padded = torch.cat((cache["conv"], z), -1) if cache is not None and "conv" in cache else F.pad(z, (9, 0))
        if cache is not None:
            cache["ids"], cache["conv"] = sequence[:, -2:].contiguous(), padded[:, :, -9:].contiguous()
        return (gated + F.silu(self.conv(padded)).transpose(1, 2).unflatten(-1, (4, self.h))).to(streams.dtype)

    def _features(self, indices, streams):
        e = self.table(indices).flatten(-2)
        key = self._norm(self.key(e).unflatten(-1, (4, self.h)), 0)
        gate = (key * self._norm(streams, 1)).sum(-1) / math.sqrt(self.h)
        gated = (gate.sign() * gate.abs().clamp_min(1e-6).sqrt()).sigmoid()[..., None] * self.value(e).unsqueeze(-2)
        z = self._norm(gated, 2).to(e.dtype).flatten(-2).transpose(1, 2)
        return gated, z


if _has_triton:

    @triton.jit
    def _word_reduce(Scores, Target, LSE, Picked, width, first, initial: tl.constexpr, V: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, V)
        scores = tl.load(Scores + row * width + col, col < width, -float("inf"))
        m = tl.max(scores, 0)
        z = m + tl.log(tl.sum(tl.exp(scores - m), 0))
        if not initial:
            old = tl.load(LSE + row)
            maximum = tl.maximum(old, z)
            z = maximum + tl.log(tl.exp(old - maximum) + tl.exp(z - maximum))
        tl.store(LSE + row, z)
        target = tl.load(Target + row) - first
        hit = (target >= 0) & (target < width)
        picked = tl.load(Scores + row * width + target, hit, 0.0)
        tl.store(Picked + row, picked, hit)

    @triton.jit
    def _word_score_vjp(Scores, Target, LSE, Grad, DS, width, first, V: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, V)
        off = row * width + col
        scores = tl.load(Scores + off, col < width, -float("inf"))
        p = tl.exp(scores - tl.load(LSE + row))
        target = tl.load(Target + row) - first
        ds = ((col == target).to(tl.float32) - p) * tl.load(Grad + row)
        tl.store(DS + off, ds, col < width)


def _word_mm(x, w):
    # CUDA 2.8 accepts BF16 TensorCore inputs with an FP32 destination tile.
    if x.is_cuda:
        return torch.ops.aten.mm.dtype(x, w, torch.float32)
    return (x @ w).float()


class _SelectedWord(torch.autograd.Function):
    """Recompute vocabulary tiles in backward; retain only inputs and row log partitions."""

    @staticmethod
    def forward(ctx, h, w, labels):
        dtype = torch.bfloat16 if h.is_cuda else h.dtype
        x, labels = h.to(dtype), labels.contiguous()
        lse = h.new_empty(len(h), dtype=torch.float32)
        picked = torch.empty_like(lse)
        for first in range(0, len(w) if len(h) else 0, 8192):
            wt = w[first : first + 8192].to(dtype)
            for start in range(0, len(h), 4096):
                rows = slice(start, start + 4096)
                scores = _word_mm(x[rows], wt.T)
                target = labels[rows]
                if h.is_cuda:
                    _word_reduce[(len(target),)](
                        scores,
                        target,
                        lse[rows],
                        picked[rows],
                        len(wt),
                        first,
                        first == 0,
                        triton.next_power_of_2(len(wt)),
                        num_warps=8,
                    )
                else:
                    z = torch.logsumexp(scores, dim=1)
                    lse[rows] = z if first == 0 else torch.logaddexp(lse[rows], z)
                    col = target - first
                    value = scores.gather(1, col.clamp(0, len(wt) - 1)[:, None])[:, 0]
                    picked[rows] = torch.where((col >= 0) & (col < len(wt)), value, picked[rows] if first else 0.0)
                del scores
        # Empty conditional tails still participate in autograd and DDP.
        ctx.save_for_backward(h, w, labels, lse)
        return picked - lse

    @staticmethod
    def backward(ctx, grad):
        h, w, labels, lse = ctx.saved_tensors
        if not len(h):
            return torch.zeros_like(h), torch.zeros_like(w), None
        dtype = torch.bfloat16 if h.is_cuda else h.dtype
        x, grad = h.to(dtype), grad.contiguous()
        allocate = torch.empty_like if h.is_cuda else torch.zeros_like
        dx = allocate(h, dtype=torch.float32)
        dw = allocate(w, dtype=torch.float32)
        for first in range(0, len(w), 8192):
            wt = w[first : first + 8192].to(dtype)
            for start in range(0, len(h), 4096):
                rows = slice(start, start + 4096)
                scores = _word_mm(x[rows], wt.T)
                target = labels[rows]
                if h.is_cuda:
                    ds = torch.empty_like(scores, dtype=dtype)
                    _word_score_vjp[(len(target),)](
                        scores,
                        target,
                        lse[rows],
                        grad[rows],
                        ds,
                        len(wt),
                        first,
                        triton.next_power_of_2(len(wt)),
                        num_warps=8,
                    )
                else:
                    ds = -(scores - lse[rows, None]).exp()
                    col = target - first
                    ds.scatter_add_(
                        1, col.clamp(0, len(wt) - 1)[:, None], ((col >= 0) & (col < len(wt)))[:, None].to(ds.dtype)
                    )
                    ds = (ds * grad[rows, None]).to(dtype)
                del scores
                dx_rows, dw_rows = dx[rows], dw[first : first + len(wt)]
                if h.is_cuda:
                    # cuBLAS accumulates into FP32 destinations. beta=0 initializes each block on its first product.
                    torch.ops.aten.addmm.dtype_out(
                        dx_rows, ds, wt, torch.float32, beta=int(first != 0), out=dx_rows
                    )
                    torch.ops.aten.addmm.dtype_out(
                        dw_rows, ds.T, x[rows], torch.float32, beta=int(start != 0), out=dw_rows
                    )
                else:
                    dx_rows.add_(_word_mm(ds, wt))
                    dw_rows.add_(_word_mm(ds.T, x[rows]))
                del ds
        return dx.to(h.dtype), dw.to(w.dtype), None


def selected_word(h, w, labels):
    return _SelectedWord.apply(h, w, labels)


class HierarchicalWordHead(nn.Module):
    def __init__(self, hidden, order, cutoffs):
        super().__init__()
        self.bounds = list(cutoffs) + [len(order)]
        self.root = nn.Linear(hidden, cutoffs[0] + len(cutoffs), bias=False)
        self.tails = nn.ModuleList(
            [nn.Linear(hidden, b - a, bias=False) for a, b in zip(self.bounds, self.bounds[1:])]
        )
        self.register_buffer("rank", torch.tensor(order, dtype=torch.long).argsort())
        self.register_buffer("cuts", torch.tensor(cutoffs, dtype=torch.long), persistent=False)

    def forward(self, h):
        root = self.root(h).float().log_softmax(-1)
        stop = self.bounds[0]
        probs = [root[..., :stop]]
        for i, tail in enumerate(self.tails):
            probs.append(tail(h).float().log_softmax(-1) + root[..., stop + i, None])
        return torch.cat(probs, -1).index_select(-1, self.rank)

    def _target_routes(self, target):
        # Route fixed-size training labels before compacting the scored rows.
        rank = self.rank[target.clamp_min(0)]
        stop = self.bounds[0]
        bins = torch.bucketize(rank, self.cuts, right=True)
        root_id = torch.where(bins == 0, rank, stop + bins - 1)
        return torch.stack((rank, bins, root_id), -1)

    def selected(self, h, target, counts=None):
        return self._selected_routes(h, self._target_routes(target), counts)

    def _selected_routes(self, h, routes, counts):
        rank, bins, root_id = routes.unbind(-1)
        out = selected_word(h, self.root.weight, root_id)
        order = bins.argsort(stable=True)
        if counts is None:
            # Standalone scoring needs one compact transfer. The trainer already has these counts on the host.
            sizes = bins.new_zeros(len(self.bounds)).scatter_add_(0, bins, torch.ones_like(bins)).tolist()
        else:
            sizes = list(map(int, counts))
        rows = order[sizes[0] :]
        features = h.index_select(0, rows).split(sizes[1:])
        ranks = rank.index_select(0, rows).split(sizes[1:])
        tails = [
            selected_word(x, tail.weight, r - low)
            for x, r, low, tail in zip(features, ranks, self.bounds, self.tails)
        ]
        return out.index_add(0, rows, torch.cat(tails))

    def selected_nll(self, h, labels):
        valid = labels != -100
        return -self.selected(h[valid], labels[valid]).sum()


class ContextCopyHead(nn.Module):
    def __init__(self, hidden, width, eps):
        super().__init__()
        self.width = width
        self.q = nn.Linear(hidden, 2 * width, bias=False)
        self.k = nn.Linear(hidden, 2 * width, bias=False)
        self.norms = nn.ModuleList([RMSNorm(width, eps) for _ in range(4)])
        self.gate = nn.Linear(hidden, 3)

    @staticmethod
    def _append(cache, keys, ids):
        start = cache.get("length", 0)
        stop = start + ids.shape[1]
        if start == 0 or stop > cache["ids"].shape[1]:
            cap = max(stop, 2 * start, 16)
            new_ids = ids.new_empty(ids.shape[0], cap)
            new_keys = keys.new_empty(keys.shape[0], cap, *keys.shape[2:])
            if start:
                new_ids[:, :start].copy_(cache["ids"][:, :start])
                new_keys[:, :start].copy_(cache["keys"][:, :start])
            cache["ids"], cache["keys"] = new_ids, new_keys
        cache["ids"][:, start:stop] = ids
        cache["keys"][:, start:stop] = keys
        cache["length"] = stop
        return cache["keys"][:, :stop], cache["ids"][:, :stop], start

    def _keys(self, h):
        kd, ks = self.k(h).chunk(2, -1)
        return torch.cat((self.norms[2](kd), self.norms[3](ks)), -1)

    def _queries(self, h):
        qd, qs = self.q(h).chunk(2, -1)
        return self.norms[0](qd), self.norms[1](qs), self.gate(h).float()

    def _mix(self, direct, successor, local_gate, word_log, raw_ids, labels):
        mass = direct * local_gate[..., 1, None].exp() + successor * local_gate[..., 2, None].exp()
        if labels is not None:
            mass = (mass * (raw_ids[:, None, :] == labels[..., None])).sum(-1)
            generated = word_log + local_gate[..., 0]
        else:
            mass = torch.zeros_like(word_log).scatter_add(-1, raw_ids[:, None, :].long().expand_as(mass), mass)
            generated = word_log + local_gate[..., 0, None]
        positive = mass > 0
        copied = torch.where(positive, mass, 1.0).log().masked_fill(~positive, -torch.inf)
        return torch.logaddexp(generated, copied)

    def forward(self, h, ids, word, target=None, cache=None, last_only=False):
        """Combine normalized vocabulary and both causal pointers, tile by query."""
        keys = self._keys(h)
        start = 0
        if cache is not None:
            keys, ids, start = self._append(cache, keys, ids)
        return self._score_prefix(h, ids, word, target, last_only, keys, start)

    def forward_infer(self, h, ids, word, cache, *, start, last_only):
        if start is None:
            return self.decode_infer(h, ids, word, cache, cache["pos_gpu"])
        end = start + ids.size(1)
        cache["keys"][:, start:end].copy_(self._keys(h))
        cache["ids"][:, start:end].copy_(ids)
        return self._score_prefix(h, cache["ids"][:, :end], word, None, last_only,
                                  cache["keys"][:, :end], start)

    def decode_infer(self, h, ids, word, cache, pos_gpu):
        if not h.is_cuda:
            return self.forward_infer(h, ids, word, cache, start=int(pos_gpu[0]), last_only=True)
        pos = pos_gpu.long()
        keys, tokens = cache["keys"], cache["ids"]
        keys.index_copy_(1, pos, self._keys(h))
        tokens.index_copy_(1, pos, ids)
        qd, qs, gate = self._queries(h)
        b, cap = tokens.shape
        gate = gate.masked_fill((pos_gpu == 0) & (torch.arange(3, device=h.device) == 2), -torch.inf)
        gate = gate.log_softmax(-1)

        def score(kind):
            if kind == "triton":
                scores = gate.new_empty(2, b, 1, cap)
                _copy_logits[(triton.cdiv(cap, 32), b)](
                    qd, qs, keys, pos_gpu, scores, b, cap, self.width, triton.next_power_of_2(self.width), 32
                )
                direct, pred = scores.softmax(-1).unbind(0)
            else:
                kd, ks = keys.chunk(2, -1)
                j = torch.arange(cap, device=h.device)
                ds = (qd @ kd.transpose(1, 2)).float() / math.sqrt(self.width)
                ss = (qs @ ks.transpose(1, 2)).float() / math.sqrt(self.width)
                direct = ds.masked_fill(j > pos_gpu, -torch.inf).softmax(-1)
                valid = (j < pos_gpu) | ((pos_gpu == 0) & (j == 0))
                pred = ss.masked_fill(~valid, -torch.inf).softmax(-1)
            successor = F.pad(pred[..., :-1], (1, 0))
            return self._mix(direct, successor, gate, word, tokens, None)

        key = str((h.device, h.dtype, b, cap))
        plans = self.__dict__.setdefault("copy_plans", {})
        plan = plans.setdefault(key, {"selected": None, "rejected": {}, "ms": {}, "positions": []})
        known = cache.get("_warm_pos")
        if known is not None and known not in plan["positions"]:
            reference = self._score_prefix(h, tokens[:, :known+1], word, None, True, keys[:, :known+1], known)
            plan["positions"].append(known)
            for kind in ("triton", "aten"):
                if kind in plan["rejected"]:
                    continue
                if not _numerically_close(score(kind), reference, atol=0.05, rtol=0.02, mean_atol=0.001):
                    plan["rejected"][kind] = known
                elif kind not in plan["ms"]:
                    plan["ms"][kind] = _inference_ms(lambda: score(kind))
            eligible = [kind for kind in plan["ms"] if kind not in plan["rejected"]]
            plan["selected"] = min(eligible, key=plan["ms"].__getitem__) if eligible else None
        if plan["selected"] is None:
            from pace.infer.engine import InferenceQualificationError

            raise InferenceQualificationError(f"copy decode has no numerically qualified kernel for {key}: {plan}")
        return score(plan["selected"])

    def _score_prefix(self, h, ids, word, target, last_only, keys, start):
        if last_only:
            start += h.shape[1] - 1
            h = h[:, -1:]
        d, s, gate = self._queries(h)
        kd, ks = keys.chunk(2, -1)
        positions = torch.arange(ids.shape[1], device=h.device)
        query_pos = start + torch.arange(h.shape[1], device=h.device)
        missing = (query_pos == 0)[:, None] & (torch.arange(3, device=h.device) == 2)
        gate = gate.masked_fill(missing, -torch.inf).log_softmax(-1)

        def mixture(qd, qs, dk, sk, local_gate, word_log, query, raw_ids, labels):
            direct = (qd @ dk.transpose(1, 2)).float() / math.sqrt(self.width)
            direct = direct.masked_fill(positions[None, :] > query[:, None], -torch.inf).softmax(-1)
            scores = (qs @ sk.transpose(1, 2)).float() / math.sqrt(self.width)
            # Dummy at j=t=0 has zero mixture weight; successor j indexes raw token j+1.
            visible = (positions[None, :] < query[:, None]) | ((query[:, None] == 0) & (positions[None, :] == 0))
            successor = scores.masked_fill(~visible, -torch.inf).softmax(-1)
            successor = F.pad(successor[..., :-1], (1, 0))
            return self._mix(direct, successor, local_gate, word_log, raw_ids, labels)

        pieces = []
        # Keep pointer scratch bounded for long evaluation prefixes and large decode batches.
        query_tile = max(1, min(512, (8 << 20) // (ids.shape[0] * ids.shape[1])))
        for first in range(0, h.shape[1], query_tile):
            sl = slice(first, first + query_tile)
            args = (
                d[:, sl],
                s[:, sl],
                kd,
                ks,
                gate[:, sl],
                word[:, sl],
                query_pos[sl],
                ids,
                target[:, sl] if target is not None else None,
            )
            if self.training and torch.is_grad_enabled():
                pieces.append(checkpoint(mixture, *args, use_reentrant=False, preserve_rng_state=False))
            else:
                pieces.append(mixture(*args))
        return torch.cat(pieces, 1)


if _has_triton:
    @triton.jit
    def _rms_infer(X, W, Y, H: tl.constexpr, EPS: tl.constexpr, BH: tl.constexpr):
        row = tl.program_id(0)
        j = tl.arange(0, BH)
        x = tl.load(X + row * H + j, j < H, 0).to(tl.float32)
        w = tl.load(W + j, j < H, 0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 0) / H + EPS)
        tl.store(Y + row * H + j, (x * r) * w, j < H)

    @triton.jit
    def _rope_infer(X, Cos, Sin, Pos, Y, SB, ST, SH, SD, T, H: tl.constexpr, D: tl.constexpr,
                    R: tl.constexpr, FREQ: tl.constexpr, BD: tl.constexpr):
        t, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        d = tl.arange(0, BD)
        half: tl.constexpr = R // 2
        off = b * SB + t * ST + h * SH
        x = tl.load(X + off + d * SD, d < D, 0)
        paired = tl.where(d < half, d + half, d - half)
        z = tl.load(X + off + paired * SD, d < R, 0)
        ix = ((tl.load(Pos) + t) * FREQ + h // (H // FREQ)) * half + d % half
        c = tl.load(Cos + ix).to(x.dtype)
        s = tl.load(Sin + ix).to(x.dtype)
        xc = (x.to(tl.float32) * c.to(tl.float32)).to(x.dtype).to(tl.float32)
        zs = (z.to(tl.float32) * s.to(tl.float32)).to(x.dtype).to(tl.float32)
        y = tl.where(d < half, xc - zs, xc + zs)
        tl.store(Y + ((b * T + t) * H + h) * D + d, tl.where(d < R, y, x.to(tl.float32)), d < D)

    @triton.jit
    def _ffn_gate(g, u, LIMIT: tl.constexpr):
        if LIMIT is not None:
            g = tl.minimum(g, LIMIT)
            u = tl.minimum(tl.maximum(u, -LIMIT), LIMIT)
        silu = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16)
        return silu.to(tl.float32) * u

    @triton.jit
    def _ffn_activate(Up, Y, N, W: tl.constexpr, SQUARED: tl.constexpr, LIMIT: tl.constexpr, BL: tl.constexpr):
        i = tl.program_id(0) * BL + tl.arange(0, BL)
        if SQUARED:
            g = tl.maximum(tl.load(Up + i, i < N, 0).to(tl.float32), 0.0)
            y = g * g
        else:
            off = (i // W) * 2 * W + i % W
            g = tl.load(Up + off, i < N, 0).to(tl.float32)
            u = tl.load(Up + off + W, i < N, 0).to(tl.float32)
            y = _ffn_gate(g, u, LIMIT)
        tl.store(Y + i, y, i < N)

    @triton.jit
    def _conv_decode(X, W, Tail, Y, C: tl.constexpr, K: tl.constexpr, BC: tl.constexpr):
        c = tl.program_id(0) * BC + tl.arange(0, BC)
        b = tl.program_id(1)
        addr = (b * C + c) * (K - 1)
        x = tl.load(X + b * C + c, c < C, 0)
        acc = tl.full((BC,), 0.0, tl.float32)
        for j in tl.static_range(K):
            if j < K - 1:
                input_value = tl.load(Tail + addr + j, c < C, 0)
            else:
                input_value = x
            w = tl.load(W + c * K + j, c < C, 0).to(x.dtype)
            acc = tl.fma(input_value.to(x.dtype).to(tl.float32), w.to(tl.float32), acc)
            if j > 0:
                tl.store(Tail + addr + j - 1, input_value, c < C)
        pre = acc.to(x.dtype).to(tl.float32)
        if K == 3:
            y = x.to(tl.float32) + pre
        else:
            y = pre * tl.sigmoid(pre)
        tl.store(Y + b * C + c, y, c < C)

    @triton.jit
    def _depth_read_decode(Stack, Q, Gain, Y, B, H: tl.constexpr, R: tl.constexpr, COUNT: tl.constexpr,
                           EPS: tl.constexpr, BR: tl.constexpr, BS: tl.constexpr, BH: tl.constexpr):
        tile, b = tl.program_id(0), tl.program_id(1)
        s = tl.arange(0, BS)
        j = tl.arange(0, BR)
        q = tl.load(Q + j, j < R, 0).to(tl.float32)
        gain = tl.load(Gain + j, j < R, 0).to(tl.float32)
        base = (s * B + b) * H
        key = tl.load(Stack + base[:, None] + H - R + j[None, :], (s[:, None] < COUNT) & (j[None, :] < R), 0)
        key = key.to(tl.float32)
        inv = tl.rsqrt(tl.sum(key * key, 1) / R + EPS)
        scores = tl.sum((key * inv[:, None] * gain[None, :]) * q[None, :], 1)
        scores = tl.where(s < COUNT, scores, -float("inf"))
        weights = tl.exp(scores - tl.max(scores, 0))
        weights = weights / tl.sum(weights, 0)
        cols = tile * BH + tl.arange(0, BH)
        y = tl.full((BH,), 0.0, tl.float32)
        for i in tl.static_range(COUNT):
            w = tl.sum(tl.where(s == i, weights, 0.0), 0)
            y += w * tl.load(Stack + (i * B + b) * H + cols, cols < H, 0).to(tl.float32)
        tl.store(Y + b * H + cols, y, cols < H)

    @triton.jit
    def _copy_logits(Qd, Qs, Keys, Pos, Out, B, C, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
        tile, b = tl.program_id(0), tl.program_id(1)
        t = tile * BT + tl.arange(0, BT)
        p = tl.load(Pos)
        out = Out + b * C + t
        if tile * BT <= p:
            d = tl.arange(0, BD)
            kd = Keys + (b.to(tl.int64) * C + t[:, None]) * 2 * D + d[None, :]
            mask = (t[:, None] <= p) & (d[None, :] < D)
            qd = tl.load(Qd + b * D + d, d < D, 0).to(tl.float32)
            qs = tl.load(Qs + b * D + d, d < D, 0).to(tl.float32)
            ld = tl.sum(tl.load(kd, mask, 0).to(tl.float32) * qd[None, :], 1)
            ls = tl.sum(tl.load(kd + D, mask, 0).to(tl.float32) * qs[None, :], 1)
            ld = ld * (D ** -0.5)
            ls = ls * (D ** -0.5)
            tl.store(out, tl.where(t <= p, ld, -float("inf")), t < C)
            tl.store(out + B * C, tl.where((t < p) | ((p == 0) & (t == 0)), ls, -float("inf")), t < C)
        else:
            tl.store(out, -float("inf"), t < C)
            tl.store(out + B * C, -float("inf"), t < C)

    @triton.jit
    def _hash_decode(IDs, Prev, Out, Mult, Sizes, Offsets, SB, N: tl.constexpr, EOS: tl.constexpr,
                     H: tl.constexpr, BH: tl.constexpr, PLE_HASH: tl.constexpr):
        row = tl.program_id(0)
        head = tl.arange(0, BH)
        a = tl.load(Prev + row * 2)
        b = tl.load(Prev + row * 2 + 1)
        c = tl.load(IDs + row * SB)
        tl.store(Prev + row * 2, b)
        tl.store(Prev + row * 2 + 1, c)
        if PLE_HASH:
            a = tl.where((b == EOS) | (c == EOS), EOS, a)
            b = tl.where(c == EOS, EOS, b)
            pair = c * tl.load(Mult) ^ b * tl.load(Mult + 1)
            triple = pair ^ a * tl.load(Mult + 2)
            size = tl.load(Sizes + head, head < H, 1)
            ix = tl.where(head < H // 2, pair, triple) % size + tl.load(Offsets + head, head < H, 0)
        else:
            pair = b * 1000003 + c
            triple = (a * 1000003 + b) * 1000003 + c
            ix = tl.where(head == 0, pair, triple) % N
        tl.store(Out + row * H + head, ix, head < H)

    @triton.jit
    def _hc_pack(S, Gain, Flat, Inv, SB, ST, SS, SH, T, H: tl.constexpr, EPS: tl.constexpr,
                 MHC: tl.constexpr, BW: tl.constexpr):
        row, stream = tl.program_id(0), tl.program_id(1)
        j = tl.arange(0, BW)
        base = row // T * SB + row % T * ST
        if MHC:
            s = tl.load(S + base + (j // H) * SS + (j % H) * SH, j < 4 * H, 0).to(tl.float32)
            r = tl.rsqrt(tl.sum(s * s, 0) / (4 * H) + EPS)
            tl.store(Flat + row * 4 * H + j, s * r, j < 4 * H)
        else:
            s = tl.load(S + base + stream * SS + j * SH, j < H, 0).to(tl.float32)
            r = tl.rsqrt(tl.sum(s * s, 0) / H + EPS)
            g = tl.load(Gain + stream * H + j, j < H, 0).to(tl.float32)
            tl.store(Flat + (row * 4 + stream) * H + j, s * r * g, j < H)
            tl.store(Inv + row * 4 + stream, r)

    @triton.jit
    def _mhc_coeff(C, Base, Scale, Pre, Post, Mix, N, EPS: tl.constexpr, BR: tl.constexpr):
        row = tl.program_id(0) * BR + tl.arange(0, BR)
        j = tl.arange(0, 4)
        off = row[:, None] * 24 + j[None, :]
        a = tl.load(C + off, row[:, None] < N, 0).to(tl.float32)
        b = tl.load(C + off + 4, row[:, None] < N, 0).to(tl.float32)
        a = tl.sigmoid(a * tl.load(Scale) + tl.load(Base + j)[None, :]) + EPS
        b = 2 * tl.sigmoid(b * tl.load(Scale + 1) + tl.load(Base + 4 + j)[None, :])
        tl.store(Pre + row[:, None] * 4 + j[None, :], a, row[:, None] < N)
        tl.store(Post + row[:, None] * 4 + j[None, :], b, row[:, None] < N)
        ij = j[None, :, None] * 4 + j[None, None, :]
        m = tl.load(C + row[:, None, None] * 24 + 8 + ij, row[:, None, None] < N, 0).to(tl.float32)
        logits = m * tl.load(Scale + 2) + tl.load(Base + 8 + ij)
        x = _sinkhorn_tile(logits, Mix, row, N, EPS, False)
        tl.store(Mix + row[:, None, None] * 16 + ij, x, row[:, None, None] < N)

    @triton.jit
    def _hc_read(S, G, Inv, Norm, Y, SB, ST, SS, SH, T, H: tl.constexpr,
                 MHC: tl.constexpr, MEAN: tl.constexpr, BD: tl.constexpr):
        row = tl.program_id(0)
        d = tl.program_id(1) * BD + tl.arange(0, BD)
        i = tl.arange(0, 4)
        cols = i[:, None] * H + d[None, :]
        s = tl.load(S + row // T * SB + row % T * ST + i[:, None] * SS + d[None, :] * SH,
                    d[None, :] < H, 0).to(tl.float32)
        if MEAN:
            y = tl.sum(s, 0) * 0.25
        elif MHC:
            w = tl.load(G + row * 4 + i)
            y = tl.sum(s * w[:, None], 0)
        else:
            z = s * tl.load(Inv + row * 4 + i)[:, None] * tl.load(Norm + cols, d[None, :] < H, 0).to(tl.float32)
            w = tl.sigmoid(tl.load(G + row * 4 * H + cols, d[None, :] < H, 0).to(tl.float32))
            y = tl.sum(w * z, 0) * 0.25
        tl.store(Y + row * H + d, y, d < H)

    @triton.jit
    def _hc_write(S, Delta, Post, Mix, Out, SB, ST, SS, SH, T, H: tl.constexpr, MHC: tl.constexpr, BD: tl.constexpr):
        row = tl.program_id(1)
        d = tl.program_id(0) * BD + tl.arange(0, BD)
        j = tl.arange(0, 4)
        base = S + row // T * SB + row % T * ST
        if MHC:
            v = tl.load(base + d * SH, d < H, 0).to(tl.float32)
            y = tl.load(Mix + row * 16 + j)[:, None] * v[None, :]
            for i in tl.static_range(1, 4):
                w = tl.load(Mix + row * 16 + 4 * i + j)
                v = tl.load(base + i * SS + d * SH, d < H, 0).to(tl.float32)
                y += w[:, None] * v[None, :]
        else:
            y = tl.load(base + j[:, None] * SS + d[None, :] * SH, d[None, :] < H, 0).to(tl.float32)
        post = tl.load(Post + row * 4 + j)
        delta = tl.load(Delta + row * H + d, d < H, 0).to(tl.float32)
        tl.store(Out + (row * 4 + j[:, None]) * H + d[None, :], y + post[:, None] * delta[None, :], d[None, :] < H)

    @triton.jit
    def _expert_matvec(X, W, cols, K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # Put the single real token on the MMA M axis. K and N remain contiguous tiles.
        k = tl.arange(0, BK)
        m = tl.arange(0, 16)
        acc = tl.full((16, BN), 0, tl.float32)
        for block in tl.range(tl.cdiv(K, BK)):
            kk = block * BK + k
            x = tl.load(X + kk, kk < K, 0).to(tl.bfloat16)
            panel = tl.load(W + kk[:, None] * N + cols[None, :], (kk[:, None] < K) & (cols[None, :] < N), 0)
            acc = tl.dot(tl.broadcast_to(x[None, :], (16, BK)), panel, acc)
        return tl.sum(tl.where(m[:, None] == 0, acc, 0), 0).to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _moe_direct_up(X, IDs, Up, A, K: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
                       SQUARED: tl.constexpr, LIMIT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        route = tl.program_id(1)
        expert = tl.load(IDs + route)
        cols = tl.program_id(0) * BN + tl.arange(0, BN)
        x = X + route // K * H
        if SQUARED:
            g = _expert_matvec(x, Up + expert * H * I, cols, H, I, BN, BK)
            a = tl.maximum(g, 0.0) * tl.maximum(g, 0.0)
        else:
            w = Up + expert * H * (2 * I)
            g = _expert_matvec(x, w, cols, H, 2 * I, BN, BK)
            u = _expert_matvec(x, w, cols + I, H, 2 * I, BN, BK)
            a = _ffn_gate(g, u, LIMIT)
        tl.store(A + route * I + cols, a, cols < I)

    @triton.jit
    def _moe_direct_down_mix(A, IDs, Down, Weights, Y, K: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
                             CAP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        row = tl.program_id(1)
        slots = tl.arange(0, CAP)
        cols = tl.program_id(0) * BN + tl.arange(0, BN)
        terms = tl.full((CAP, BN), 0.0, tl.float32)
        for i in tl.range(K, loop_unroll_factor=1):
            route = row * K + i
            expert = tl.load(IDs + route)
            y = _expert_matvec(A + route * I, Down + expert * I * H, cols, I, H, BN, BK)
            weighted = tl.load(Weights + route) * y
            terms = tl.where(slots[:, None] == i, weighted[None, :], terms)
        tl.store(Y + row * H + cols, tl.sum(terms, 0), cols < H)

    @triton.jit
    def _traj_project_hidden(x, W, D: tl.constexpr, I: tl.constexpr, BI: tl.constexpr, TRANSPOSE: tl.constexpr):
        # Accumulate a full vector of hidden activations. Each fetched matrix stripe
        # is at most D*BI BF16 values, and only the 16*I row results survive it.
        d = tl.arange(0, D)
        i = tl.arange(0, BI)
        all_i = tl.arange(0, I)
        result = tl.full((16, I), 0.0, tl.float32)
        for block in tl.range(I // BI, loop_unroll_factor=1):
            col = block * BI + i
            if TRANSPOSE:
                weights = tl.trans(tl.load(W + col[:, None] * D + d[None, :]))
            else:
                weights = tl.load(W + d[:, None] * I + col[None, :])
            panel = tl.dot(x, weights).to(tl.bfloat16).to(tl.float32)
            expanded = tl.gather(panel, tl.broadcast_to((all_i % BI)[None, :], (16, I)), 1)
            result = tl.where(all_i[None, :] // BI == block, expanded, result)
        return result

    @triton.jit
    def _traj_project_out(feat, W, D: tl.constexpr, I: tl.constexpr, BI: tl.constexpr):
        d = tl.arange(0, D)
        i = tl.arange(0, BI)
        y = tl.full((16, D), 0.0, tl.float32)
        for block in tl.range(I // BI, loop_unroll_factor=1):
            j = block * BI + i
            a = tl.gather(feat, tl.broadcast_to(j[None, :], (16, BI)), 1)
            w = tl.load(W + j[:, None] * D + d[None, :])
            y = tl.dot(a, w, y)
        return y

    @triton.jit
    def _traj_read(q, W1, W2, D: tl.constexpr, I: tl.constexpr, BI: tl.constexpr, LIVE: tl.constexpr):
        z = _traj_project_hidden(q, W1, D, I, BI, False)
        a = z * tl.sigmoid(z)
        if LIVE:
            # Same 32-column partial sums as the eager no-complete-chunk query.
            sq = tl.full((16,), 0.0, tl.float32)
            for block in tl.static_range(I // BI):
                j = block * BI + tl.arange(0, BI)
                v = tl.gather(a, tl.broadcast_to(j[None, :], (16, BI)), 1)
                sq += tl.sum(v * v, 1)
        else:
            sq = tl.sum(a * a, 1)
        feat = (a * tl.rsqrt(tl.maximum(sq, 1.0))[:, None]).to(tl.bfloat16)
        return _traj_project_out(feat, W2, D, I, BI)

    @triton.jit
    def _traj_update(k, v, P1, P2, D1, D2, M1, M2, W1, W2,
                     D: tl.constexpr, I: tl.constexpr, BD: tl.constexpr, BI: tl.constexpr):
        z = _traj_project_hidden(k, W1, D, I, BI, False)
        sig = tl.sigmoid(z)
        a = z * sig
        sq = tl.sum(a * a, 1)
        r = tl.rsqrt(tl.maximum(sq, 1.0))
        feat = (a * r[:, None]).to(tl.bfloat16)
        err = (_traj_project_out(feat, W2, D, I, BI).to(tl.bfloat16).to(tl.float32) - v).to(tl.bfloat16)
        dh = _traj_project_hidden(err, W2, D, I, BI, True)
        radial = tl.where(sq > 1.0, tl.sum(dh * a, 1) * r * r * r, 0.0)
        dz = ((dh * r[:, None] - a * radial[:, None]) * (sig + z * sig * (1.0 - sig))).to(tl.bfloat16)
        # All warps finish reading the old W2 before any warp writes it.
        tl.debug_barrier()
        for ib in tl.range(I // BI, loop_unroll_factor=1):
            i = ib * BI + tl.arange(0, BI)
            sel_i = tl.broadcast_to(i[None, :], (16, BI))
            dzi = tl.gather(dz, sel_i, 1)
            fi = tl.gather(feat, sel_i, 1)
            for db in tl.range(D // BD, loop_unroll_factor=1):
                d = db * BD + tl.arange(0, BD)
                sel_d = tl.broadcast_to(d[None, :], (16, BD))
                kd = tl.gather(k, sel_d, 1)
                ed = tl.gather(err, sel_d, 1)
                g1 = tl.dot(tl.trans(kd), dzi).to(tl.bfloat16).to(tl.float32) / 16.0
                g2 = tl.dot(tl.trans(fi), ed).to(tl.bfloat16).to(tl.float32) / 16.0
                ix = d[:, None] * I + i[None, :]
                iy = i[:, None] * D + d[None, :]
                mx = 0.9 * tl.load(M1 + ix) + 0.1 * g1
                my = 0.9 * tl.load(M2 + iy) + 0.1 * g2
                dx = 0.99 * tl.load(D1 + ix) - mx / D
                dy = 0.99 * tl.load(D2 + iy) - 0.5 * my
                tl.store(M1 + ix, mx)
                tl.store(M2 + iy, my)
                tl.store(D1 + ix, dx)
                tl.store(D2 + iy, dy)
                tl.store(W1 + ix, tl.load(P1 + ix) + dx)
                tl.store(W2 + iy, tl.load(P2 + iy) + dy)
        tl.debug_barrier()

    @triton.jit
    def _trajectory_decode_read(Q, W1, W2, Y, QB, QH, QT, QD: tl.constexpr,
                                H: tl.constexpr, D: tl.constexpr, I: tl.constexpr, CLOSE: tl.constexpr):
        bh = tl.program_id(0)
        d = tl.arange(0, D)
        q = tl.load(Q + bh // H * QB + bh % H * QH + d * QD).to(tl.bfloat16)
        base = bh * D * I
        BI_FULL: tl.constexpr = 64 if I >= 64 else I
        BI_LIVE: tl.constexpr = 32 if I >= 32 else I
        if CLOSE:
            y = _traj_read(tl.broadcast_to(q[None, :], (16, D)), W1 + base, W2 + base,
                           D, I, BI_FULL, False)
        else:
            y = _traj_read(tl.broadcast_to(q[None, :], (16, D)), W1 + base, W2 + base,
                           D, I, BI_LIVE, True)
        result = tl.sum(tl.where(tl.arange(0, 16)[:, None] == 0, y, 0.0), 0)
        tl.store(Y + bh * D + d, result.to(tl.bfloat16))

    @triton.jit
    def _trajectory_decode_boundary(K, V, P1, P2, D1, D2, M1, M2, W1, W2,
                                    H: tl.constexpr, D: tl.constexpr, I: tl.constexpr,
                                    BD: tl.constexpr, BI: tl.constexpr):
        bh = tl.program_id(0)
        d = tl.arange(0, D)
        row = tl.arange(0, 16)
        kv = (bh * 16 + row[:, None]) * D + d[None, :]
        base = bh * D * I
        prior = (bh % H) * D * I
        _traj_update(tl.load(K + kv).to(tl.bfloat16), tl.load(V + kv).to(tl.float32),
                     P1 + prior, P2 + prior, D1 + base, D2 + base, M1 + base, M2 + base,
                     W1 + base, W2 + base, D, I, BD, BI)
