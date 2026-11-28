"""Full-scale brain-inspired PACE-MoE architecture (3e17 - 1e19 FLOPs scaling lineage).

Combines:
  - Multi-order hashed lexical memory (CausalNgramMemory, 2/3-gram)
  - Cross-layer shared token value memory bank (Shared-V)
  - 3-tap causal depthwise Q/K/V filtering & head-wise attention gating
  - Chunk-16 nonlinear fast-weight trajectory memory (ChunkMLPMemory, every 3rd layer)
  - 64-dim sliced-key cross-layer residual aggregation (DepthAttention)
  - 64-expert top-4 SquaredReLU dropless MoE with gated shared expert
  - Exact hierarchical vocabulary head + direct & context-successor causal copy head

Supports both pure-PyTorch CPU/CUDA execution and optional guarded Triton trajectory kernels.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import importlib.util
import math

import torch
from torch import nn
from torch.nn import functional as F

from pace.scaling.configuration_pace_moe import PaceMoEConfig

_HAS_TRITON = importlib.util.find_spec("triton") is not None

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _trajectory_kernel(
        Q, K, V, P1, P2, State1, State2, Output,
        Heads: tl.constexpr, Length: tl.constexpr, Chunks: tl.constexpr,
        SaveStates: tl.constexpr, EmitQueries: tl.constexpr,
    ):
        bh = tl.program_id(0)
        head = bh % Heads
        d = tl.arange(0, 64)
        s = tl.arange(0, 128)
        t = tl.arange(0, 16)
        prior1 = tl.load(P1 + head * 8192 + d[:, None] * 128 + s[None, :]).to(tl.float32)
        prior2 = tl.load(P2 + head * 8192 + s[:, None] * 64 + d[None, :]).to(tl.float32)
        delta1 = tl.full((64, 128), 0.0, tl.float32)
        delta2 = tl.full((128, 64), 0.0, tl.float32)
        mom1 = tl.full((64, 128), 0.0, tl.float32)
        mom2 = tl.full((128, 64), 0.0, tl.float32)
        for chunk in tl.range(0, Chunks, loop_unroll_factor=1):
            w1 = prior1 + delta1
            w2 = prior2 + delta2
            if SaveStates:
                tl.store(State1 + (bh * Chunks + chunk) * 8192 + d[:, None] * 128 + s[None, :], w1)
                tl.store(State2 + (bh * Chunks + chunk) * 8192 + s[:, None] * 64 + d[None, :], w2)
            wb1 = w1.to(tl.bfloat16)
            wb2 = w2.to(tl.bfloat16)
            pos = chunk * 16 + t
            if EmitQueries:
                q = tl.load(Q + (bh * Length + pos[:, None]) * 64 + d[None, :], pos[:, None] < Length, other=0).to(tl.bfloat16)
                zq = tl.dot(q, wb1).to(tl.bfloat16).to(tl.float32)
                aq = zq * tl.sigmoid(zq)
                iq = tl.rsqrt(tl.maximum(tl.sum(aq * aq, 1), 1.0))
                fq = aq * iq[:, None]
                res = tl.dot(fq.to(tl.bfloat16), wb2).to(tl.bfloat16).to(tl.float32)
                tl.store(Output + (bh * Length + pos[:, None]) * 64 + d[None, :], res, pos[:, None] < Length)
            if chunk + 1 < Chunks:
                keys = tl.load(K + (bh * Length + pos[:, None]) * 64 + d[None, :]).to(tl.bfloat16)
                vals = tl.load(V + (bh * Length + pos[:, None]) * 64 + d[None, :]).to(tl.float32)
                z = tl.dot(keys, wb1).to(tl.bfloat16).to(tl.float32)
                sig = tl.sigmoid(z)
                hid = z * sig
                sq = tl.sum(hid * hid, 1)
                inv = tl.rsqrt(tl.maximum(sq, 1.0))
                feat = hid * inv[:, None]
                pred = tl.dot(feat.to(tl.bfloat16), wb2).to(tl.bfloat16).to(tl.float32)
                err = pred - vals
                dh = tl.dot(err.to(tl.bfloat16), tl.trans(wb2)).to(tl.bfloat16).to(tl.float32)
                g2 = tl.dot(tl.trans(feat.to(tl.bfloat16)), err.to(tl.bfloat16)).to(tl.bfloat16).to(tl.float32) / 16.0
                mom2 = 0.9 * mom2 + 0.1 * g2
                delta2 = 0.99 * delta2 - 0.5 * mom2
                radial = hid * tl.sum(dh * hid, 1)[:, None] * (inv * inv * inv)[:, None]
                dh_act = dh * inv[:, None] - tl.where(sq[:, None] > 1.0, radial, 0.0)
                deriv = sig + z * sig * (1.0 - sig)
                dz = dh_act * deriv
                g1 = tl.dot(tl.trans(keys), dz.to(tl.bfloat16)).to(tl.bfloat16).to(tl.float32) / 16.0
                mom1 = 0.9 * mom1 + 0.1 * g1
                delta1 = 0.99 * delta1 - (1.0 / 64.0) * mom1


def _triton_prefill_states(k: torch.Tensor, v: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor):
    k, v, p1, p2 = (x.contiguous() for x in (k, v, p1, p2))
    b, h, length, _ = k.shape
    chunks = (length + 15) // 16
    s1 = torch.empty((b, h, chunks, 64, 128), device=k.device, dtype=torch.float32)
    s2 = torch.empty((b, h, chunks, 128, 64), device=k.device, dtype=torch.float32)
    dummy = torch.empty((), device=k.device, dtype=torch.float32)
    _trajectory_kernel[(b * h,)](
        k, k, v, p1, p2, s1, s2, dummy, h, length, chunks, True, False,
        num_warps=8, num_stages=1, enable_fp_fusion=False,
    )
    return s1, s2


def _triton_query_values(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor):
    q, k, v, p1, p2 = (x.contiguous() for x in (q, k, v, p1, p2))
    b, h, length, _ = q.shape
    chunks = (length + 15) // 16
    out = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    dummy = torch.empty((), device=q.device, dtype=torch.float32)
    _trajectory_kernel[(b * h,)](
        q, k, v, p1, p2, dummy, dummy, out, h, length, chunks, False, True,
        num_warps=8, num_stages=1, enable_fp_fusion=False,
    )
    return out


class RMSNorm(nn.Module):
    def __init__(self, width: int, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.epsilon = epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        val = x.float()
        val = val * torch.rsqrt((val * val).mean(dim=-1, keepdim=True) + self.epsilon)
        return val.to(x.dtype) * self.weight


class SquaredReLU(nn.Module):
    def __init__(self, width: int, intermediate: int) -> None:
        super().__init__()
        self.up = nn.Linear(width, intermediate, bias=False)
        self.down = nn.Linear(intermediate, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        val = self.up(x)
        pos = torch.where(val > 0, val, torch.zeros_like(val))
        return self.down(pos * pos)


class CausalDepthwise(nn.Module):
    """Three-tap causal temporal filter reparameterized around identity."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(3, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prev1 = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), dim=1)
        prev2 = torch.cat((torch.zeros_like(prev1[:, :1]), prev1[:, :-1]), dim=1)
        return x + x * self.weight[0] + prev1 * self.weight[1] + prev2 * self.weight[2]


class CausalNgramMemory(nn.Module):
    """Order-2 and order-3 hashed lexical input memory with input-gated residual injection."""

    def __init__(self, config: PaceMoEConfig) -> None:
        super().__init__()
        self.slots = config.ngram_memory_slots
        self.width = config.ngram_memory_dim
        self.boundary_id = config.vocab_size
        self.tables = nn.ModuleList(nn.Embedding(self.slots, self.width) for _ in range(2))
        self.project = nn.Linear(2 * self.width, config.hidden_size, bias=False)
        self.input_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.gate = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def indices(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        padded = F.pad(input_ids, (2, 0), value=self.boundary_id)
        prev2, prev1 = padded[:, :-2], padded[:, 1:-1]
        pair = (prev1 * 1000003 + input_ids).remainder(self.slots)
        triple = ((prev2 * 1000003 + prev1) * 1000003 + input_ids).remainder(self.slots)
        return pair, triple

    def forward(self, input_ids: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        pair, triple = self.indices(input_ids)
        local = torch.cat((self.tables[0](pair), self.tables[1](triple)), dim=-1)
        return self.project(local) * torch.sigmoid(self.gate(self.input_norm(embedding)))


class ChunkMLPMemory(nn.Module):
    """Chunk-16 nonlinear fast-weight cortical trajectory memory with exact causal updates."""

    def __init__(self, heads: int, dimension: int, inner: int, chunk: int = 16) -> None:
        super().__init__()
        self.heads = heads
        self.dimension = dimension
        self.inner = inner
        self.chunk = chunk
        self.w1 = nn.ParameterList(
            nn.Parameter(torch.randn(dimension, inner) / math.sqrt(dimension)) for _ in range(heads)
        )
        self.w2 = nn.ParameterList(
            nn.Parameter(torch.randn(inner, dimension) / math.sqrt(inner)) for _ in range(heads)
        )
        self.forget = 0.99
        self.momentum = 0.9
        self.hidden_rate = 1.0 / dimension
        self.readout_rate = 0.5

    def _apply(self, fn, recurse: bool = True):
        before = {name: p.detach() for name, p in self.named_parameters()}
        super()._apply(fn, recurse=recurse)
        for name, p in self.named_parameters():
            if p.dtype in (torch.bfloat16, torch.float16):
                p.data = before[name].to(device=p.device, dtype=torch.float32)
        return self

    @staticmethod
    def features(z: torch.Tensor):
        s = torch.sigmoid(z)
        h = z * s
        squared = h.square().sum(dim=-1, keepdim=True)
        inv = torch.rsqrt(squared.clamp_min(1.0))
        return h * inv, (s, h, inv, squared > 1.0)

    def gradients(self, keys: torch.Tensor, values: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor):
        z = (keys @ w1).to(w1.dtype)
        feat, (sig, hid, inv, outside) = self.features(z)
        err = (feat @ w2).to(w1.dtype) - values
        g2 = (feat.transpose(-1, -2) @ err).to(w1.dtype) / self.chunk
        dh = (err @ w2.transpose(-1, -2)).to(w1.dtype)
        radial = hid * (dh * hid).sum(dim=-1, keepdim=True) * inv.pow(3)
        dh = dh * inv - torch.where(outside, radial, 0.0)
        deriv = sig + z * sig * (1.0 - sig)
        g1 = (keys.transpose(-1, -2) @ (dh * deriv)).to(w1.dtype) / self.chunk
        return g1, g2

    def numerical_trajectory(self, k: torch.Tensor, v: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor):
        with torch.no_grad():
            d1, d2 = torch.zeros_like(p1), torch.zeros_like(p2)
            m1, m2 = torch.zeros_like(p1), torch.zeros_like(p2)
            s1, s2 = [], []
            for first in range(0, k.shape[2], self.chunk):
                w1, w2 = p1 + d1, p2 + d2
                s1.append(w1)
                s2.append(w2)
                last = min(first + self.chunk, k.shape[2])
                if last < k.shape[2]:
                    g1, g2 = self.gradients(k[:, :, first:last], v[:, :, first:last], w1, w2)
                    m1 = self.momentum * m1 + (1.0 - self.momentum) * g1
                    m2 = self.momentum * m2 + (1.0 - self.momentum) * g2
                    d1 = self.forget * d1 - self.hidden_rate * m1
                    d2 = self.forget * d2 - self.readout_rate * m2
            return torch.stack(s1, dim=2), torch.stack(s2, dim=2)

    @staticmethod
    def pole_prefix(g: torch.Tensor, decay: float) -> torch.Tensor:
        count = g.shape[2]
        carry = torch.zeros_like(g[:, :, 0])
        parts = []
        for start in range(0, count, 32):
            block = g[:, :, start : start + 32]
            pos = torch.arange(block.shape[2], device=block.device, dtype=block.dtype)
            powers = (decay**pos).view(1, 1, -1, 1, 1)
            val = (block / powers).cumsum(2) * powers + powers * decay * carry.unsqueeze(2)
            parts.append(val)
            carry = val[:, :, -1]
        return torch.cat(parts, dim=2)

    def deltas(self, g: torch.Tensor, rate: float) -> torch.Tensor:
        a, b = self.forget, self.momentum
        after = -rate * (1.0 - b) * (a * self.pole_prefix(g, a) - b * self.pole_prefix(g, b)) / (a - b)
        return torch.cat((torch.zeros_like(after[:, :, :1]), after), dim=2)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        dtype = q.dtype
        b, h, length, d = q.shape
        p1 = torch.stack([self.w1[j] for j in range(self.heads)]).unsqueeze(0).expand(b, -1, -1, -1)
        p2 = torch.stack([self.w2[j] for j in range(self.heads)]).unsqueeze(0).expand(b, -1, -1, -1)
        q, k, v = (x.to(p1.dtype) for x in (q, k, v))
        chunks = (length + self.chunk - 1) // self.chunk
        if chunks == 1:
            return (self.features((q @ p1).to(p1.dtype))[0] @ p2).to(dtype)

        use_triton_fast = (
            _HAS_TRITON
            and q.is_cuda
            and d == 64
            and self.inner == 128
            and self.chunk == 16
        )
        if use_triton_fast:
            if not torch.is_grad_enabled():
                return _triton_query_values(q.detach(), k.detach(), v.detach(), p1[0].detach(), p2[0].detach()).to(dtype)
            states1, states2 = _triton_prefill_states(k.detach(), v.detach(), p1[0].detach(), p2[0].detach())
        else:
            states1, states2 = self.numerical_trajectory(k.detach(), v.detach(), p1.detach(), p2.detach())

        if torch.is_grad_enabled():
            full = (chunks - 1) * self.chunk
            keys = k[:, :, :full].reshape(b, h, chunks - 1, self.chunk, d)
            vals = v[:, :, :full].reshape_as(keys)
            w1 = states1[:, :, :-1] + (p1 - p1.detach()).unsqueeze(2)
            w2 = states2[:, :, :-1] + (p2 - p2.detach()).unsqueeze(2)
            g1, g2 = self.gradients(keys, vals, w1, w2)
            s1 = p1.unsqueeze(2) + self.deltas(g1, self.hidden_rate)
            s2 = p2.unsqueeze(2) + self.deltas(g2, self.readout_rate)
            w1 = states1 + (s1 - s1.detach())
            w2 = states2 + (s2 - s2.detach())
        else:
            w1, w2 = states1, states2

        queries = F.pad(q, (0, 0, 0, chunks * self.chunk - length)).reshape(b, h, chunks, self.chunk, d)
        feat = self.features((queries @ w1).to(p1.dtype))[0]
        res = (feat @ w2).to(p1.dtype)
        return res.reshape(b, h, chunks * self.chunk, d)[:, :, :length].to(dtype)


class HierarchicalWordHead(nn.Module):
    """Exact root + multi-tail hierarchical vocabulary distribution."""

    def __init__(self, config: PaceMoEConfig) -> None:
        super().__init__()
        self.vocab_size = config.vocab_size
        self.cutoffs = [*config.word_cutoffs, config.vocab_size]
        self.shortlist = self.cutoffs[0]
        self.root = nn.Linear(config.hidden_size, self.shortlist + len(config.word_cutoffs), bias=False)
        self.tails = nn.ModuleList(
            nn.Linear(config.hidden_size, stop - start, bias=False)
            for start, stop in zip(self.cutoffs[:-1], self.cutoffs[1:])
        )
        order = torch.tensor(config.word_frequency_order, dtype=torch.long)
        self.register_buffer("frequency_order", order)
        self.register_buffer("frequency_rank", torch.argsort(order))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        root = F.log_softmax(self.root(hidden).float(), dim=-1)
        parts = [root[..., : self.shortlist]]
        for idx, tail in enumerate(self.tails):
            cond = F.log_softmax(tail(hidden).float(), dim=-1)
            parts.append(cond + root[..., self.shortlist + idx, None])
        ordered = torch.cat(parts, dim=-1)
        return ordered.index_select(-1, self.frequency_rank)

    def selected_log_probability(self, hidden: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        hidden = hidden.reshape(-1, hidden.shape[-1])
        labels = labels.reshape(-1)
        valid = labels != -100
        values = hidden[valid]
        ranks = self.frequency_rank[labels[valid]]
        root_targets = ranks.clone()
        subsets = []
        for idx, (start, stop) in enumerate(zip(self.cutoffs[:-1], self.cutoffs[1:])):
            rows = torch.where((ranks >= start) & (ranks < stop))[0]
            subsets.append((rows, start))
            root_targets[rows] = self.shortlist + idx
        root = F.log_softmax(self.root(values).float(), dim=-1)
        result = root.gather(-1, root_targets[:, None]).squeeze(-1)
        for tail, (rows, start) in zip(self.tails, subsets):
            if rows.numel():
                cond = F.log_softmax(tail(values[rows]).float(), dim=-1)
                sel = cond.gather(-1, (ranks[rows] - start)[:, None]).squeeze(-1)
                result = result.index_add(0, rows, sel)
        return result


class ContextCopyHead(nn.Module):
    """Joint direct-token and context-successor causal prefix copy head."""

    def __init__(self, config: PaceMoEConfig) -> None:
        super().__init__()
        self.width = config.pointer_key_dim
        self.query = nn.Linear(config.hidden_size, self.width, bias=False)
        self.key = nn.Linear(config.hidden_size, self.width, bias=False)
        self.query_norm = RMSNorm(self.width, config.rms_norm_eps)
        self.key_norm = RMSNorm(self.width, config.rms_norm_eps)
        self.context_query = nn.Linear(config.hidden_size, self.width, bias=False)
        self.context_key = nn.Linear(config.hidden_size, self.width, bias=False)
        self.context_query_norm = RMSNorm(self.width, config.rms_norm_eps)
        self.context_key_norm = RMSNorm(self.width, config.rms_norm_eps)
        self.generator = nn.Linear(config.hidden_size, 3, bias=False)
        self.generator_bias = nn.Parameter(torch.zeros(3))

    def retrieve(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, _ = hidden.shape
        pos = torch.arange(length, device=hidden.device)
        future = pos[None, :] > pos[:, None]

        q = self.query_norm(self.query(hidden)).float()
        k = self.key_norm(self.key(hidden)).float()
        direct = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.width)
        direct = F.softmax(direct.masked_fill(future, float("-inf")), dim=-1)

        prev = torch.cat((hidden.new_zeros((batch, 1, hidden.shape[-1])), hidden[:, :-1]), dim=1)
        cq = self.context_query_norm(self.context_query(hidden)).float()
        ck = self.context_key_norm(self.context_key(prev)).float()
        ctx = torch.bmm(cq, ck.transpose(1, 2)) / math.sqrt(self.width)
        invalid = future | (pos[None, :] == 0)
        invalid = invalid & ~((pos[:, None] == 0) & (pos[None, :] == 0))
        ctx = F.softmax(ctx.masked_fill(invalid, float("-inf")), dim=-1)

        gate = self.generator(hidden).float() + self.generator_bias.float()
        unavail = (pos[None, :, None] == 0) & (torch.arange(3, device=hidden.device)[None, None, :] == 2)
        mix = F.log_softmax(gate.masked_fill(unavail, float("-inf")), dim=-1)
        prob = mix.exp()
        mass = direct * prob[..., 1, None] + ctx * prob[..., 2, None]
        return mass, mix[..., 0]

    @staticmethod
    def mix(vocab_lp: torch.Tensor, copy_mass: torch.Tensor, log_gen: torch.Tensor) -> torch.Tensor:
        pos = copy_mass > 0
        safe = torch.where(pos, copy_mass, torch.ones_like(copy_mass))
        copied = torch.where(pos, safe.log(), torch.full_like(copy_mass, float("-inf")))
        gen = vocab_lp + log_gen
        peak = torch.maximum(gen, copied)
        return peak + ((gen - peak).exp() + (copied - peak).exp()).log()

    def forward(self, hidden: torch.Tensor, input_ids: torch.Tensor, vocab_lp: torch.Tensor) -> torch.Tensor:
        mass, log_gen = self.retrieve(hidden)
        copied = torch.zeros_like(vocab_lp).scatter_add(-1, input_ids[:, None, :].expand_as(mass), mass)
        return self.mix(vocab_lp, copied, log_gen.unsqueeze(-1))

    def selected_nll(
        self, hidden: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor, word_head: HierarchicalWordHead
    ) -> torch.Tensor:
        mass, log_gen = self.retrieve(hidden)
        copied = (mass * (input_ids[:, None, :] == labels[:, :, None])).sum(dim=-1)
        valid = labels != -100
        vocab_lp = word_head.selected_log_probability(hidden, labels)
        return -self.mix(vocab_lp, copied[valid], log_gen[valid]).sum()


class CausalAttention(nn.Module):
    def __init__(self, config: PaceMoEConfig) -> None:
        super().__init__()
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        self.local_window = 0
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.value_gate = nn.Linear(config.hidden_size, self.kv_heads, bias=False)
        self.q_conv = CausalDepthwise(config.hidden_size)
        self.k_conv = CausalDepthwise(self.kv_heads * self.head_dim)
        self.v_conv = CausalDepthwise(self.kv_heads * self.head_dim)
        width = config.hidden_size
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        gate_w = {"none": 0, "headwise": self.heads, "elementwise": width}[config.attention_output_gate]
        self.output_gate = nn.Linear(width, gate_w, bias=False) if gate_w else None
        freq = 1.0 / (config.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", freq, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        freq = self.inv_freq
        super()._apply(fn, recurse=recurse)
        self.inv_freq = freq.to(device=self.inv_freq.device, dtype=torch.float32)
        return self

    def rotate(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        angle = positions.float()[:, None] * self.inv_freq.float()[None, :]
        angle = torch.cat((angle, angle), dim=-1)
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        left, right = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-right, left), dim=-1) * sin

    def forward(self, x: torch.Tensor, lexical_value: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        win = self.local_window
        if not win or length <= win:
            return self.full_attention(x, lexical_value)
        blocks, tail = divmod(length, win)
        prefix = blocks * win
        packed = x[:, :prefix].reshape(batch * blocks, win, width)
        packed_lex = lexical_value[:, :prefix].reshape(batch * blocks, win, -1)
        val = self.full_attention(packed, packed_lex).reshape(batch, prefix, width)
        if tail:
            val = torch.cat((val, self.full_attention(x[:, prefix:], lexical_value[:, prefix:])), dim=1)
        return val

    def full_attention(self, x: torch.Tensor, lexical_value: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        pos = torch.arange(length, device=x.device)
        q = self.q_conv(self.q(x)).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_conv(self.k(x)).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_conv(self.v(x)).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = self.rotate(q, pos), self.rotate(k, pos)
        lex = lexical_value.view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v + torch.sigmoid(self.value_gate(x)).transpose(1, 2).unsqueeze(-1) * lex
        val = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0, enable_gqa=True)
        if self.output_gate is not None:
            gate = self.output_gate(x).view(batch, length, self.heads, -1).transpose(1, 2)
            val = val * torch.sigmoid(gate)
        return self.o(val.transpose(1, 2).reshape(batch, length, -1))


class NonlinearMemoryAttention(CausalAttention):
    """Block-local causal attention fused with chunk-16 fast-weight cortical trajectory memory."""

    def __init__(self, config: PaceMoEConfig) -> None:
        super().__init__(config)
        width = config.hidden_size
        self.heads = self.kv_heads
        proj = self.heads * self.head_dim
        self.q = nn.Linear(width, proj, bias=False)
        self.q_conv = CausalDepthwise(proj)
        self.o = nn.Linear(proj, width, bias=False)
        self.output_gate = nn.Linear(width, self.heads, bias=False)
        self.memory_gate = nn.Linear(width, self.heads, bias=False)
        self.fast_state = ChunkMLPMemory(
            self.heads, self.head_dim, 2 * self.head_dim, chunk=config.trajectory_chunk_size
        )

    def local_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        batch, heads, length, dim = q.shape
        chunk = self.fast_state.chunk
        blocks, tail = divmod(length, chunk)
        outs = []
        if blocks:
            prefix = blocks * chunk
            vals = [
                t[:, :, :prefix].reshape(batch, heads, blocks, chunk, dim).permute(0, 2, 1, 3, 4).reshape(batch * blocks, heads, chunk, dim)
                for t in (q, k, v)
            ]
            out = F.scaled_dot_product_attention(*vals, is_causal=True, dropout_p=0.0)
            outs.append(out.reshape(batch, blocks, heads, chunk, dim).permute(0, 2, 1, 3, 4).reshape(batch, heads, prefix, dim))
        if tail:
            outs.append(
                F.scaled_dot_product_attention(
                    q[:, :, blocks * chunk :], k[:, :, blocks * chunk :], v[:, :, blocks * chunk :],
                    is_causal=True, dropout_p=0.0,
                )
            )
        return torch.cat(outs, dim=-2) if len(outs) > 1 else outs[0]

    def forward(self, x: torch.Tensor, lexical_value: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        def project(lin, conv):
            return conv(lin(x)).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(project(self.q, self.q_conv)), self.k_norm(project(self.k, self.k_conv))
        v = project(self.v, self.v_conv)
        lex = lexical_value.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        v = v + torch.sigmoid(self.value_gate(x)).transpose(1, 2).unsqueeze(-1) * lex
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if x.is_cuda and x.dtype == torch.bfloat16 else nullcontext()
        with ctx:
            mem = self.fast_state(q, k, v)
        pos = torch.arange(length, device=x.device)
        loc = self.local_attention(self.rotate(q, pos), self.rotate(k, pos), v)
        val = loc + torch.sigmoid(self.memory_gate(x)).transpose(1, 2).unsqueeze(-1) * mem
        val = val * torch.sigmoid(self.output_gate(x)).transpose(1, 2).unsqueeze(-1)
        return self.o(val.transpose(1, 2).reshape(batch, length, -1))


class DroplessMoE(nn.Module):
    def __init__(self, config: PaceMoEConfig) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.router = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            SquaredReLU(config.hidden_size, config.intermediate_size) for _ in range(config.num_experts)
        )
        self.shared = (
            SquaredReLU(config.hidden_size, config.shared_intermediate_size)
            if config.shared_intermediate_size
            else None
        )
        self.shared_gate = nn.Linear(config.hidden_size, 1, bias=False) if self.shared is not None else None

    def routing(self, x: torch.Tensor):
        scores = F.linear(x.float(), self.router.weight.float())
        probs = scores.softmax(dim=-1)
        weights, indices = probs.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return probs, weights, indices

    def forward(self, x: torch.Tensor, diagnostics: bool = False):
        flat = x.reshape(-1, x.shape[-1])
        probs, weights, indices = self.routing(flat)
        out = torch.zeros_like(flat)
        for idx, expert in enumerate(self.experts):
            rows, slots = torch.where(indices == idx)
            if rows.numel():
                out.index_add_(0, rows, expert(flat[rows]) * weights[rows, slots, None].to(flat.dtype))
        if self.shared is not None:
            out = out + self.shared(flat) * torch.sigmoid(self.shared_gate(flat))
        counts, aux = None, None
        if self.training or diagnostics:
            counts = torch.bincount(indices.reshape(-1), minlength=len(self.experts))
            if self.training:
                freq = counts.float() / (flat.shape[0] * self.top_k)
                aux = len(self.experts) * (freq * probs.mean(0)).sum()
        return out.reshape_as(x), aux, counts


class DecoderLayer(nn.Module):
    def __init__(self, config: PaceMoEConfig, use_trajectory_memory: bool = False) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = NonlinearMemoryAttention(config) if use_trajectory_memory else CausalAttention(config)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn = (
            DroplessMoE(config)
            if config.num_experts
            else SquaredReLU(config.hidden_size, config.intermediate_size)
        )


class DepthAttention(nn.Module):
    """64-dim sliced-key cross-layer residual aggregation with full-width value preservation."""

    def __init__(self, config: PaceMoEConfig) -> None:
        super().__init__()
        self.key_width = config.depth_key_dim
        self.query = nn.Linear(self.key_width, 1, bias=False)
        self.norm = RMSNorm(self.key_width, config.rms_norm_eps)
        nn.init.zeros_(self.query.weight)

    def forward(self, completed: list[torch.Tensor], partial: torch.Tensor | None = None) -> torch.Tensor:
        sources = [*completed, partial] if partial is not None else completed
        values = torch.stack(sources).float()
        keys = self.norm(values[..., -self.key_width :]).float()
        scores = F.linear(keys, self.query.weight.float()).squeeze(-1)
        weights = scores.softmax(dim=0)
        return (weights.unsqueeze(-1) * values).sum(dim=0).to(sources[0].dtype)


@dataclass
class PaceMoEOutput:
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    router_counts: torch.Tensor | None = None
    hidden_states: torch.Tensor | None = None


class PaceMoEForCausalLM(nn.Module):
    """Full-scale PACE-MoE Causal Language Model."""

    def __init__(self, config: PaceMoEConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.ngram_memory = CausalNgramMemory(config)
        self.value_memory = nn.Embedding(config.vocab_size, config.num_key_value_heads * config.head_dim)
        self.layers = nn.ModuleList(
            DecoderLayer(
                config,
                use_trajectory_memory=(config.trajectory_interval > 0 and idx % config.trajectory_interval == 0),
            )
            for idx in range(1, config.num_hidden_layers + 1)
        )
        for idx, layer in enumerate(self.layers, 1):
            is_global = (idx % config.global_attention_interval == 0) or (idx == config.num_hidden_layers)
            layer.attention.local_window = 0 if is_global else config.local_attention_window
        self.attention_residuals = nn.ModuleList(DepthAttention(config) for _ in self.layers)
        self.ffn_residuals = nn.ModuleList(DepthAttention(config) for _ in self.layers)
        self.output_residual = DepthAttention(config)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = HierarchicalWordHead(config)
        self.copy_head = ContextCopyHead(config)
        self._init_weights()

    def _init_weights(self) -> None:
        std = self.config.initializer_range
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)
            elif isinstance(module, DepthAttention):
                nn.init.zeros_(module.query.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        collect_router_stats: bool = False,
        return_hidden: bool = False,
    ) -> PaceMoEOutput:
        if input_ids.ndim != 2 or input_ids.shape[1] > self.config.max_position_embeddings:
            raise ValueError("input_ids must have shape [batch, seq_len] within max_position_embeddings.")
        emb = self.embed_tokens(input_ids)
        emb = emb + self.ngram_memory(input_ids, emb)
        lex_val = self.value_memory(input_ids)

        completed, partial = [emb], None
        aux_list, counts_list = [], []
        sublayer = 0
        for layer, attn_reader, ffn_reader in zip(self.layers, self.attention_residuals, self.ffn_residuals):
            if sublayer and sublayer % self.config.attnres_block_size == 0:
                completed.append(partial)
                partial = None
            hidden = attn_reader(completed, partial)
            val = layer.attention(layer.attention_norm(hidden), lex_val)
            partial = val if partial is None else partial + val
            sublayer += 1
            if sublayer % self.config.attnres_block_size == 0:
                completed.append(partial)
                partial = None
            hidden = ffn_reader(completed, partial)
            normed = layer.ffn_norm(hidden)
            if isinstance(layer.ffn, DroplessMoE):
                val, aux, cnt = layer.ffn(normed, collect_router_stats)
            else:
                val, aux, cnt = layer.ffn(normed), None, None
            partial = val if partial is None else partial + val
            sublayer += 1
            if aux is not None:
                aux_list.append(aux)
            if cnt is not None:
                counts_list.append(cnt)

        hidden = self.norm(self.output_residual(completed, partial))
        logits = None if return_hidden else self.copy_head(hidden, input_ids, self.lm_head(hidden))
        aux_loss = torch.stack(aux_list).mean() if aux_list else None
        loss = None
        if labels is not None:
            if return_hidden:
                raise ValueError("Pass return_hidden=False or call selected_nll() directly when labels are given.")
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, self.config.vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            if aux_loss is not None:
                loss = loss + self.config.router_aux_loss_coef * aux_loss
        return PaceMoEOutput(
            loss=loss,
            logits=logits,
            aux_loss=aux_loss,
            router_counts=torch.stack(counts_list) if counts_list else None,
            hidden_states=hidden if return_hidden else None,
        )

    def selected_nll(self, hidden: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.copy_head.selected_nll(hidden, input_ids, labels, self.lm_head)

    def parameter_accounting(self) -> dict[str, int | float]:
        mem_ids = {id(table.weight) for table in self.ngram_memory.tables}
        vocab_ids = {
            id(p) for mod in (self.embed_tokens, self.value_memory, self.lm_head) for p in mod.parameters()
        } | mem_ids
        routed_ids = {
            id(p)
            for layer in self.layers
            if isinstance(layer.ffn, DroplessMoE)
            for expert in layer.ffn.experts
            for p in expert.parameters()
        }
        total = sum(p.numel() for p in self.parameters())
        non_vocab = sum(p.numel() for p in self.parameters() if id(p) not in vocab_ids)
        common = sum(p.numel() for p in self.parameters() if id(p) not in (vocab_ids | routed_ids))
        selected = sum(
            layer.ffn.top_k * sum(p.numel() for p in layer.ffn.experts[0].parameters())
            for layer in self.layers
            if isinstance(layer.ffn, DroplessMoE)
        )
        active = common + selected
        return {
            "total_parameters": total,
            "vocabulary_parameters": total - non_vocab,
            "non_vocabulary_total": non_vocab,
            "non_vocabulary_active": active,
            "active_ratio": active / non_vocab,
        }
