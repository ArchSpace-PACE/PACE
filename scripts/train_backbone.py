"""Single-node DDP text pretraining. Stream cursors and budgets are global integers."""

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from pace.backbones.registry import PaceBackboneModel
from pace.core.accounting import BatchCost, MANIFEST, resolve_config
from pace.core.attention import configure_attention_backends
from pace.core.modules import ChunkMLPMemory, FastGroupedMoE


class TokenStream:
    """Stateless, reproducible permutation of contiguous 64-window blocks per epoch."""

    def __init__(self, path, split, length, cfg, receipt):
        self.length = length
        self.pad = cfg["pad_id"]
        self.tokens = np.memmap(path / f"{split}.tokens.bin", dtype="<i4", mode="r")
        self.mask = np.memmap(path / f"{split}.is_text.bin", dtype="uint8", mode="r")
        meta = receipt["splits"][split]
        if len(self.tokens) != meta["text_tokens"] + meta["inserted_eos"] or len(self.mask) != len(self.tokens):
            raise ValueError(f"{split} token or mask size differs from receipt")
        self.windows = (len(self.tokens) - 2 + length) // length
        rank = np.argsort(np.asarray(cfg["word_order"]))
        self.bins = np.searchsorted(cfg["word_cutoffs"], rank, side="right")
        self.permutations = {}
        self.permutation_lock = Lock()
        self.nbins = len(cfg["word_cutoffs"]) + 1

    def _blocks(self, seed, epoch):
        key = (seed, epoch)
        with self.permutation_lock:
            if key not in self.permutations:
                blocks = np.random.default_rng(np.random.SeedSequence(key)).permutation(self.windows // 64)
                if len(self.permutations) == 4:
                    del self.permutations[next(iter(self.permutations))]
                self.permutations[key] = blocks
            return self.permutations[key]

    def read(self, first, inputs, labels, seed=None):
        # Coalesce adjacent windows within a shuffled block. The last window
        # still obtains its shifted final label from the next physical token.
        row = 0
        while row < len(inputs):
            epoch, logical = divmod(first + row, self.windows)
            window = logical
            count = min(len(inputs) - row, self.windows - logical)
            if seed is not None:
                block, offset = divmod(logical, 64)
                count = min(count, 64 - offset)
                if block < self.windows // 64:
                    window = int(self._blocks(seed, epoch)[block]) * 64 + offset
            begin = window * self.length
            capacity = count * self.length
            n = min(capacity, len(self.tokens) - 1 - begin)
            x = inputs[row : row + count].reshape(-1)
            y = labels[row : row + count].reshape(-1)
            x[:n] = self.tokens[begin : begin + n]
            y[:n] = self.tokens[begin + 1 : begin + n + 1]
            y[:n][self.mask[begin + 1 : begin + n + 1] == 0] = -100
            x[n:] = self.pad
            y[n:] = -100
            row += count
        valid = labels[labels != -100]
        return np.bincount(self.bins[valid], minlength=self.nbins)


class Prefetch:
    """Ordered four-slot read-ahead ring, independent of optimizer update boundaries."""

    def __init__(self, stream, batch, device, seed, worker):
        self.stream, self.device, self.seed, self.worker = stream, device, seed, worker
        self.depth = 4
        self.slot = 0
        self.wait_seconds = 0.0
        self.cuda = device.type == "cuda"
        self.dma = torch.cuda.Stream(device=device) if self.cuda else None
        shape = (batch, stream.length)
        self.slots = [
            (
                torch.empty(shape, dtype=torch.int32, pin_memory=self.cuda),
                torch.empty(shape, dtype=torch.long, pin_memory=self.cuda),
            )
            for _ in range(self.depth)
        ]
        self.buffers = (
            [(torch.empty_like(x, device=device), torch.empty_like(y, device=device)) for x, y in self.slots]
            if self.cuda
            else self.slots
        )
        self.ready = [None] * self.depth
        self.copied = [None] * self.depth
        self.consumed = [None] * self.depth

    def start(self, first, stride):
        self.stride = stride
        self.next_cursor = first
        for slot in range(self.depth):
            self._request(slot)

    def _request(self, slot):
        cursor = self.next_cursor
        self.next_cursor += self.stride
        copied = self.copied[slot]

        def read():
            # A CPU writer must wait for the preceding DMA from the same pinned slot.
            if copied is not None:
                copied.synchronize()
            x, y = self.slots[slot]
            return self.stream.read(cursor, x.numpy(), y.numpy(), self.seed)

        self.ready[slot] = self.worker.submit(read)

    def peek(self, ahead):
        return self.ready[(self.slot + ahead) % self.depth].result()

    def receive(self):
        slot = self.slot
        wait = time.perf_counter()
        hist = self.ready[slot].result()
        self.wait_seconds += time.perf_counter() - wait
        x, y = self.buffers[slot]
        if self.cuda:
            with torch.cuda.stream(self.dma):
                if self.consumed[slot] is not None:
                    self.dma.wait_event(self.consumed[slot])
                a, b = self.slots[slot]
                x.copy_(a, non_blocking=True)
                y.copy_(b, non_blocking=True)
                self.copied[slot] = self.dma.record_event()
            torch.cuda.current_stream().wait_event(self.copied[slot])
        return x, y, hist

    def release(self, refill):
        if self.cuda:
            self.consumed[self.slot] = torch.cuda.current_stream().record_event()
        if refill:
            self._request(self.slot)
        self.slot = (self.slot + 1) % self.depth


def muon_direction(matrix):
    x = matrix.mT if matrix.size(-2) > matrix.size(-1) else matrix
    x = x.to(torch.bfloat16)
    x = x * (torch.linalg.vector_norm(x.float(), dim=(-2, -1), keepdim=True) + 1e-7).reciprocal().to(x.dtype)
    for _ in range(5):
        gram = x @ x.mT
        x = 3.4445 * x + (-4.775 * gram + 2.0315 * (gram @ gram)) @ x
    return x.mT if matrix.size(-2) > matrix.size(-1) else x


if torch.version.cuda is not None:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _adam_clock(Counts, Steps, Factors, Hyper, E: tl.constexpr, BLOCK: tl.constexpr):
        layer, matrix = tl.program_id(0), tl.program_id(1)
        e = tl.arange(0, BLOCK)
        idx = (layer * 2 + matrix) * E + e
        active = tl.load(Counts + layer * E + e, e < E, 0) > 0
        t = tl.load(Steps + idx, e < E, 0) + active.to(tl.float32)
        tl.store(Steps + idx, t, e < E)
        # PyTorch fused Adam computes the bias corrections in double and passes
        # them to adam_math as float. Inactive rows are never read by the update.
        t = tl.maximum(t, 1.0).to(tl.float64)
        b1 = (1.0 - libdevice.pow(tl.full((BLOCK,), 0.9, tl.float64), t)).to(tl.float32)
        b2 = libdevice.sqrt(1.0 - libdevice.pow(tl.full((BLOCK,), 0.95, tl.float64), t)).to(tl.float32)
        rate = tl.load(Hyper) / b1.to(tl.float64)
        tl.store(Factors + 2 * idx, rate.to(tl.float32), e < E)
        tl.store(Factors + 2 * idx + 1, b2, e < E)

    @triton.jit
    def _expert_adamw(P, G, M, V, Shadow, Counts, Factors, Hyper, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
        expert = tl.program_id(1)
        if tl.load(Counts + expert) > 0:
            col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            ix = expert * WIDTH + col
            w = tl.load(P + ix, col < WIDTH, 0)
            g = tl.load(G + ix, col < WIDTH, 0).to(tl.float64)
            m = tl.load(M + ix, col < WIDTH, 0).to(tl.float64)
            v = tl.load(V + ix, col < WIDTH, 0).to(tl.float64)
            # Follow ATen fused_adam_utils.cuh (double hyperparameters, FP32 slots).
            decay = tl.load(Hyper) * tl.load(Hyper + 1)
            w = (w.to(tl.float64) - decay * w.to(tl.float64)).to(tl.float32)
            m = tl.fma(tl.full((BLOCK,), 0.9, tl.float64), m, (1.0 - 0.9) * g).to(tl.float32)
            v = tl.fma(tl.full((BLOCK,), 0.95, tl.float64), v, ((1.0 - 0.95) * g) * g).to(tl.float32)
            rate = tl.load(Factors + 2 * expert)
            inv_bias = tl.load(Factors + 2 * expert + 1)
            denom = (tl.div_rn(tl.sqrt_rn(v), inv_bias).to(tl.float64) + 1.0e-8).to(tl.float32)
            w = w - tl.div_rn(rate * m, denom)
            tl.store(P + ix, w, col < WIDTH)
            tl.store(M + ix, m, col < WIDTH)
            tl.store(V + ix, v, col < WIDTH)
            tl.store(Shadow + ix, w.to(tl.bfloat16, fp_downcast_rounding="rtne"), col < WIDTH)


class TrainingOptimizer:
    """FP32 masters. Routed expert slices have independent Adam clocks and decay."""

    def __init__(self, model, lr, optimizer="adamw", wd=0.1):
        self.moes = [m for m in model.modules() if isinstance(m, FastGroupedMoE)]
        self.routed = []
        self.muon = []
        self.momentum = {}
        self.wd = wd
        self.kind = optimizer
        self.packed = {}
        self.packed_adam = optimizer == "adamw" and bool(self.moes)
        if self.packed_adam:
            first = self.moes[0]
            self.clocks = first.up.new_zeros(len(self.moes), 2, first.experts)
            if first.up.is_cuda:
                self.factors = self.clocks.new_empty((*self.clocks.shape, 2))
                self.hyper = torch.tensor([lr, wd], dtype=torch.float64, device=first.up.device)
        routed_ids = set()
        adam = [[], []]
        for moe in self.moes:
            routed_ids.update((id(moe.up), id(moe.down)))
            if self.packed_adam:
                continue
            entries = []
            for master in (moe.up, moe.down):
                for e in range(moe.experts):
                    view = master[e].detach()
                    # Muon respects gate/up matrix boundaries in a packed expert.
                    pieces = view.chunk(2, -1) if master is moe.up and not moe.squared else (view,)
                    for j, p in enumerate(pieces):
                        leaf = p.requires_grad_(True)
                        entries.append((master, e, j, len(pieces), leaf))
                        self.muon.append(leaf)
            self.routed.append(entries)
        for name, p in model.named_parameters():
            if id(p) in routed_ids:
                continue
            eligible = (
                p.ndim == 2
                and any(tag in name for tag in (".mixer.", ".ffn.", ".attention."))
                and not any(
                    tag in name for tag in ("router", "_gate", "gate_proj_bias", "norm", "depth", "embedding")
                )
            )
            if optimizer == "muon2" and eligible:
                self.muon.append(p)
            else:
                adam[int(p.ndim < 2)].append(p)
        self.muon_by_shape = {}
        for i, p in enumerate(self.muon):
            self.muon_by_shape.setdefault(p.shape, []).append((i, p))
        self.adam = torch.optim.AdamW(
            [dict(params=adam[0], weight_decay=wd), dict(params=adam[1], weight_decay=0.0)],
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=True,
        )

    @torch.no_grad()
    def step(self, lr, world):
        maxvio = 0.0
        if self.moes:
            counts = torch.stack([m.used for m in self.moes])
            if world > 1:
                dist.all_reduce(counts)
            maxvio = (counts.amax(1) / counts.float().mean(1).clamp_min(1) - 1).amax()
            if self.packed_adam:
                self._step_experts(counts, lr)
            else:
                # Muon batches independent logical matrices of equal shape.
                for histogram, entries in zip(counts.cpu().tolist(), self.routed):
                    for master, e, j, pieces, p in entries:
                        if histogram[e]:
                            grad = master.grad[e]
                            p.grad = grad if pieces == 1 else grad.chunk(pieces, -1)[j]
                        else:
                            p.grad = None
            for m, histogram in zip(self.moes, counts):
                if m.kind == "noaux_tc":
                    m.correction.add_((histogram.float().mean() - histogram).sign(), alpha=0.001)
                m.used.zero_()
        for group in self.adam.param_groups:
            group["lr"] = lr
        self.adam.step()
        for shape, group in self.muon_by_shape.items():
            active = [(i, p) for i, p in group if p.grad is not None]
            for first in range(0, len(active), 16):
                matrices = active[first : first + 16]
                params = [p for _, p in matrices]
                grads = [p.grad for p in params]
                for i, p in matrices:
                    if i not in self.momentum:
                        self.momentum[i] = torch.zeros_like(p)
                moments = [self.momentum[i] for i, _ in matrices]
                torch._foreach_mul_(moments, 0.95)
                torch._foreach_add_(moments, grads)
                directions = torch.stack(torch._foreach_add(grads, moments, alpha=0.95))
                updates = muon_direction(directions).float().unbind(0)
                torch._foreach_mul_(params, 1 - 2 * lr * self.wd)
                torch._foreach_add_(params, updates, alpha=-2 * lr * 0.2 * math.sqrt(max(shape)))
        # Slice grads alias DDP buckets. Release references before the next gradient accumulation.
        for entries in self.routed:
            for _, _, _, _, p in entries:
                p.grad = None
        return float(maxvio)

    def _step_experts(self, counts, lr):
        if counts.is_cuda:
            self.hyper[0].fill_(lr)
            e = counts.size(1)
            _adam_clock[(len(self.moes), 2)](
                counts, self.clocks, self.factors, self.hyper, e, triton.next_power_of_2(e)
            )
        else:
            self.clocks.add_((counts > 0).unsqueeze(1))
        for layer, (module, histogram) in enumerate(zip(self.moes, counts)):
            for matrix, (p, shadow) in enumerate(((module.up, module.up_bf16), (module.down, module.down_bf16))):
                if p not in self.packed:
                    self.packed[p] = (torch.zeros_like(p), torch.zeros_like(p))
                m, v = self.packed[p]
                if counts.is_cuda:
                    width = p[0].numel()
                    _expert_adamw[(triton.cdiv(width, 512), module.experts)](
                        p,
                        p.grad,
                        m,
                        v,
                        shadow,
                        histogram,
                        self.factors[layer, matrix],
                        self.hyper,
                        width,
                        512,
                        enable_fp_fusion=False,
                    )
                    torch.autograd.graph.increment_version((p, shadow))
                else:
                    # CPU correctness path uses the native fused operation per distinct active clock.
                    clock = self.clocks[layer, matrix]
                    for step in clock[histogram > 0].unique():
                        ids = ((histogram > 0) & (clock == step)).nonzero().flatten()
                        w, first, second = p[ids], m[ids], v[ids]
                        torch._fused_adamw_(
                            [w],
                            [p.grad[ids]],
                            [first],
                            [second],
                            [],
                            [step],
                            lr=lr,
                            beta1=0.9,
                            beta2=0.95,
                            weight_decay=self.wd,
                            eps=1e-8,
                            amsgrad=False,
                            maximize=False,
                        )
                        p.index_copy_(0, ids, w)
                        m.index_copy_(0, ids, first)
                        v.index_copy_(0, ids, second)

    def state_dict(self):
        adam = self.adam.state_dict()
        if self.packed_adam:
            # Preserve the pre-Round-1 checkpoint layout in both directions. Expert
            # slices exist only at serialization, never as parameter leaves during AdamW.
            clocks = self.clocks.cpu()
            offset = clocks.numel()
            state = {i + offset: slot for i, slot in adam["state"].items()}
            for layer, module in enumerate(self.moes):
                for matrix, p in enumerate((module.up, module.down)):
                    for e in clocks[layer, matrix].nonzero().flatten().tolist():
                        m, v = self.packed[p]
                        i = (2 * layer + matrix) * module.experts + e
                        state[i] = dict(step=clocks[layer, matrix, e].clone(), exp_avg=m[e], exp_avg_sq=v[e])
            groups = [dict(g, params=[i + offset for i in g["params"]]) for g in adam["param_groups"]]
            groups[0]["params"] = list(range(offset)) + groups[0]["params"]
            adam = dict(state=state, param_groups=groups)
        return dict(kind=self.kind, adam=adam, muon=self.momentum)

    def load_state_dict(self, state):
        if state["kind"] != self.kind:
            raise ValueError("checkpoint optimizer differs")
        adam = state["adam"]
        if self.packed_adam:
            offset = self.clocks.numel()
            groups = [
                dict(g, params=[i - offset for i in g["params"] if i >= offset]) for g in adam["param_groups"]
            ]
            slots = adam["state"]
            clocks = torch.zeros_like(self.clocks, device="cpu")
            for layer, module in enumerate(self.moes):
                for matrix, p in enumerate((module.up, module.down)):
                    m, v = (torch.zeros_like(p, device="cpu") for _ in range(2))
                    base = (2 * layer + matrix) * module.experts
                    for e in range(module.experts):
                        if base + e in slots:
                            saved = slots[base + e]
                            clocks[layer, matrix, e] = saved["step"].item()
                            m[e].copy_(saved["exp_avg"])
                            v[e].copy_(saved["exp_avg_sq"])
                    self.packed[p] = (m.to(p.device), v.to(p.device))
            self.clocks.copy_(clocks)
            adam = dict(state={i - offset: slot for i, slot in slots.items() if i >= offset}, param_groups=groups)
        self.adam.load_state_dict(adam)
        if self.packed_adam:
            self.wd = self.adam.param_groups[0]["weight_decay"]
            if self.clocks.is_cuda:
                self.hyper[1].fill_(self.wd)
        self.momentum = {i: v.to(self.muon[i].device) for i, v in state["muon"].items()}


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False) + "\n")
    os.chmod(temp, 0o644)
    os.replace(temp, path)


def save_checkpoint(path, model, optimizer, state, cfg, contract, rank, world):
    own = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())
    if next(model.parameters()).is_cuda:
        own["cuda"] = torch.cuda.get_rng_state()
    all_rng = [None] * world if rank == 0 else None
    if world > 1:
        dist.gather_object(own, all_rng, dst=0)
    else:
        all_rng = [own]
    if rank == 0:
        temp = path.with_suffix(".tmp")
        torch.save(
            dict(
                cfg=cfg,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                state=state,
                contract=contract,
                rng=all_rng,
                complete=state["complete"],
            ),
            temp,
        )
        os.chmod(temp, 0o644)
        os.replace(temp, path)
    if world > 1:
        dist.barrier()


def restore_checkpoint(path, model, optimizer, contract, rank):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if contract != saved["contract"]:
        raise ValueError("resume requires the original model, data, optimizer, budget and batch contract")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    model.set_top_k(saved["state"]["k"])
    model.refresh_expert_weights()
    rng = saved["rng"][rank]
    torch.set_rng_state(rng["torch"])
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    if "cuda" in rng:
        torch.cuda.set_rng_state(rng["cuda"])
    return saved["state"]


def load_model_for_eval(path, device, *, qualify_dense=True):
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    device = torch.device(device)
    with torch.device(device):
        model = PaceBackboneModel(saved["cfg"])
    if device.type == "cuda":
        # Keep router, fast priors, decay parameters, norm/scalar state in FP32.
        keep = {
            id(p) for module in model.modules() if isinstance(module, ChunkMLPMemory) for p in module.parameters()
        }
        keep.update(id(m.router.weight) for m in model.modules() if isinstance(m, FastGroupedMoE))
        for p in model.parameters():
            if p.ndim >= 2 and id(p) not in keep:
                p.data = p.data.to(torch.bfloat16)
    model.load_state_dict(saved["model"])
    model.set_top_k(saved["state"]["k"])
    model.refresh_expert_weights()
    model.eval()
    if device.type == "cuda" and qualify_dense:
        configure_attention_backends(model, device, training=False)
    return model


@torch.inference_mode()
def validate(model, stream, receipt, batch, device, rank, world):
    model.eval()
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    for first in range(rank * batch, stream.windows, world * batch):
        size = min(batch, stream.windows - first)
        x = torch.empty((size, stream.length), dtype=torch.int32)
        labels = torch.empty_like(x, dtype=torch.long)
        histogram = stream.read(first, x.numpy(), labels.numpy())
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            loss, _ = model(x.to(device), labels.to(device))
        totals[0] += loss.double()
        totals[1] += int(histogram.sum())
    if world > 1:
        dist.all_reduce(totals)
    nll, count = totals.tolist()
    expected = receipt["splits"]["validation"]
    if int(count) != expected["text_tokens"]:
        raise ValueError(f"validation scored {count}, expected {expected['text_tokens']} tokens")
    model.train()
    return nll / (math.log(2) * expected["text_utf8_bytes"])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--residual-mode", choices=["native", "native+depth_attn", "depth_attn_replace"])
    p.add_argument("--engram", action="store_true")
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--target-flops", required=True, type=int)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--optimizer", choices=["adamw", "muon2"], default="adamw")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume", choices=["auto", "never"], default="auto")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--global-batch-tokens", type=int, default=524288)
    p.add_argument("--micro-batch-size", default="auto")
    p.add_argument("--grad-accum", type=int)
    p.add_argument("--checkpoint-every", type=int, default=250)
    p.add_argument("--validate-every", type=int, default=500)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--peak-bf16-tflops",
        type=float,
        help="per-device dense BF16 peak; defaults by GPU (H100/H800/H200=989, B300/B300A=2250, H20=148)",
    )
    return p


def batch_shape(args, world, device):
    sequences, remainder = divmod(args.global_batch_tokens, world * args.seq_len)
    if remainder or sequences < 1:
        raise ValueError("global tokens must be a positive multiple of world_size × sequence length")
    if args.micro_batch_size == "auto":
        if args.grad_accum:
            micro = sequences // args.grad_accum
        else:
            # Conservative 80 GiB SXM defaults. State-heavy mixtures retain all FP32 optimizer state per rank.
            dense = args.host.startswith("D")
            cap = 4 if dense else 2
            if device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 70 * 2**30:
                cap = 1
            micro = max(m for m in range(1, min(cap, sequences) + 1) if sequences % m == 0)
    else:
        micro = int(args.micro_batch_size)
    if micro < 1 or sequences % micro or (args.grad_accum and sequences // micro != args.grad_accum):
        raise ValueError("micro-batch size × grad accumulation cannot realize the requested global batch")
    return micro, sequences // micro


def fit_budget(remaining, meter, stream, cursor, micro, accum, seed, rank, world, device, reader=None):
    """Only inspect candidate labels at the terminal update. Return whole global microbatches."""
    upper = meter.fixed + micro * stream.length * max(meter.per_label)
    if remaining >= world * accum * upper:
        return accum, False
    x = np.empty((micro, stream.length), dtype=np.int32)
    y = np.empty_like(x, dtype=np.int64)
    charges = [
        meter(
            reader.peek(i)
            if reader is not None and i < reader.depth
            else stream.read(cursor + (i * world + rank) * micro, x, y, seed)
        )
        for i in range(accum)
    ]
    if world > 1:
        costs = torch.tensor(charges, device=device, dtype=torch.int64)
        dist.all_reduce(costs)
        charges = costs.tolist()
    for count, cost in enumerate(charges):
        if cost > remaining:
            return count, True
        remaining -= cost
    return accum, remaining == 0


def default_peak_bf16_tflops(device_name: str) -> float:
    if "B300" in device_name:
        return 2250.0
    if "H200" in device_name:
        return 989.0
    if "H100" in device_name or "H800" in device_name:
        return 989.0
    if "H20" in device_name:
        return 148.0
    raise ValueError(f"Unsupported GPU for default BF16 peak TFLOPS: {device_name!r}")


def validate_cuda_runtime(major: int, device_name: str, torch_version: str, triton_version: str) -> None:
    versions = (str(torch_version), triton_version)
    if major == 9 and any(tag in device_name for tag in ("H100", "H800", "H200", "H20")):
        if versions == ("2.8.0+cu128", "3.4.0"):
            return
    if major == 10 and "B300" in device_name and versions == ("2.10.0+cu130", "3.6.0"):
        return
    raise RuntimeError(
        f"Unsupported CUDA runtime: major={major}, device_name={device_name!r}, "
        f"torch_version={torch_version!r}, triton_version={triton_version!r}. "
        "Supported: SM90 H100/H800/H200/H20 with torch 2.8.0+cu128 & triton 3.4.0, "
        "SM100 B300/B300A with torch 2.10.0+cu130 & triton 3.6.0"
    )


def train(args):
    rank, world, local = (
        int(os.getenv(key, default)) for key, default in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0"))
    )
    device = torch.device("cuda", local) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        import triton

        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        props = torch.cuda.get_device_properties(device)
        validate_cuda_runtime(props.major, props.name, torch.__version__, triton.__version__)
        if world != 8:
            raise ValueError("launch 8-GPU training with torchrun --nproc-per-node=8")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        _train(args, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


def _train(args, rank, world, device):
    manifest = json.loads(args.manifest.read_bytes())
    cfg = resolve_config(
        args.backbone, args.variant, args.residual_mode, args.engram, manifest=manifest
    )
    micro, accum = batch_shape(args, world, device)
    data = Path(manifest["data_dir"])
    receipt_bytes = (data / "data-receipt.json").read_bytes()
    receipt = json.loads(receipt_bytes)
    fingerprint = hashlib.sha256(receipt_bytes).hexdigest()
    tokenizer = hashlib.sha256((Path(manifest["tokenizer_dir"]) / "tokenizer.json").read_bytes()).hexdigest()
    if fingerprint != manifest["receipt_sha256"] or tokenizer != manifest["tokenizer_sha256"]:
        raise ValueError("data receipt or tokenizer differs from the manifest")
    for name, stamp in manifest["stream_identity"].items():
        binary = data / name
        stat = binary.stat()
        if [stat.st_size, stat.st_mtime_ns] != stamp:
            # A copied stream may have a new mtime. Verify its bytes against the original receipt.
            split, kind, _ = name.split(".")
            digest = hashlib.sha256()
            with binary.open("rb") as handle:
                for block in iter(lambda: handle.read(8 << 20), b""):
                    digest.update(block)
            field = "tokens_sha256" if kind == "tokens" else "mask_sha256"
            if digest.hexdigest() != receipt["splits"][split][field]:
                raise ValueError(f"{binary} differs from the verified token stream")
    train_set = TokenStream(data, "train", args.seq_len, cfg, receipt)
    val_set = TokenStream(data, "validation", args.seq_len, cfg, receipt)
    path = args.output_dir
    path.mkdir(parents=True, exist_ok=True)
    checkpoint, metrics = path / "checkpoint.pt", path / "metrics.jsonl"
    torch.manual_seed(args.seed)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    with torch.device(device):
        model = PaceBackboneModel(cfg)
    cuda = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(device) if cuda else "cpu"
    peak = (args.peak_bf16_tflops or (default_peak_bf16_tflops(gpu_name) if cuda else 989.0)) * 1e12
    backends = (
        configure_attention_backends(model, device, training=True, batch=micro, length=args.seq_len)
        if cuda
        else {"device": "CPU SDPA"}
    )
    if args.compile:
        model.compile_blocks()
    # All trainable parameters, grad buckets and optimizer slots are FP32.
    ddp = (
        DistributedDataParallel(
            model,
            device_ids=[device.index] if cuda else None,
            bucket_cap_mb=128,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )
        if world > 1
        else model
    )
    model.refresh_expert_weights()
    optimizer = TrainingOptimizer(model, args.lr, args.optimizer)
    contract = dict(
        config_sha256=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        receipt=fingerprint,
        seed=args.seed,
        world=world,
        micro=micro,
        accum=accum,
        length=args.seq_len,
        budget=args.target_flops,
        lr=args.lr,
        optimizer=args.optimizer,
        compile=args.compile,
        device=device.type,
    )
    state = dict(
        step=0, cursor=0, flops=0, k=cfg["top_k"], complete=False, metrics_offset=0, train_seconds=0.0, val_bpb=None
    )
    if checkpoint.exists():
        if args.resume == "never":
            raise FileExistsError(checkpoint)
        state = restore_checkpoint(checkpoint, model, optimizer, contract, rank)
    elif args.resume == "never" and metrics.exists():
        raise FileExistsError(metrics)
    if rank == 0:
        if metrics.exists():
            with metrics.open("r+b") as out:
                if out.seek(0, 2) < state["metrics_offset"]:
                    raise ValueError("metrics.jsonl shorter than committed checkpoint offset")
                out.truncate(state["metrics_offset"])
        elif state["metrics_offset"]:
            raise FileNotFoundError(metrics)
        print(
            json.dumps(
                dict(
                    backbone=args.backbone,
                    variant=args.variant,
                    world=world,
                    micro=micro,
                    grad_accum=accum,
                    global_tokens=args.global_batch_tokens,
                    attention=backends,
                    gpu=gpu_name,
                ),
                default=str,
            ),
            flush=True,
        )
    curriculum = bool(cfg["experts"]) and args.variant in ("core_moe", "full")
    meters = {
        k: BatchCost(cfg, micro, args.seq_len, k)
        for k in ({cfg["top_k"], cfg["top_k"] // 2} if curriculum else {cfg["top_k"]})
    }
    rebuild_after_update = world > 1
    with ThreadPoolExecutor(3) as worker:
        reader = Prefetch(train_set, micro, device, args.seed, worker)
        if not state["complete"]:
            reader.start(state["cursor"] + rank * micro, world * micro)
        while not state["complete"]:
            k = cfg["top_k"] // 2 if curriculum and 2 * state["flops"] < args.target_flops else cfg["top_k"]
            meter = meters[k]
            batches, last = fit_budget(
                args.target_flops - state["flops"],
                meter,
                train_set,
                state["cursor"],
                micro,
                accum,
                args.seed,
                rank,
                world,
                device,
                reader,
            )
            if not batches and state["step"] == 0:
                raise ValueError("budget cannot pay for one global microbatch")
            if batches:
                if cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
                reader.wait_seconds = 0.0
                model.set_top_k(k)
                state["k"] = k
                total_nll = torch.zeros((), device=device)
                hist = np.zeros(train_set.nbins, dtype=np.int64)
                for i in range(batches):
                    x, labels, counts = reader.receive()
                    hist += counts
                    sync = ddp.no_sync() if world > 1 and i + 1 < batches else nullcontext()
                    with sync:
                        with torch.autocast(device.type, torch.bfloat16, enabled=cuda):
                            nll, auxiliary = ddp(x, labels, word_counts=counts)
                        (nll + auxiliary * int(counts.sum())).backward()
                    total_nll += nll.detach()
                    del nll, auxiliary
                    reader.release(not last or i + reader.depth < batches)
                # The intercept is per local microbatch; label terms are additive across ranks.
                stats = torch.tensor(hist, device=device, dtype=torch.int64)
                if world > 1:
                    dist.all_reduce(stats)
                    dist.all_reduce(total_nll)
                histogram = stats.tolist()
                scored = sum(histogram)
                if not scored:
                    raise ValueError("optimizer update contains no scored text")
                segment = meter(histogram) + (world * batches - 1) * meter.fixed
                replay = meter.replay(histogram) + (world * batches - 1) * meter.replay_fixed
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                torch._foreach_mul_(gradients, world / scored)
                del gradients  # bucket views must not keep the old reducer allocation alive
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                progress = (state["flops"] + segment) / args.target_flops
                factor = (
                    progress / 0.02
                    if progress < 0.02
                    else 0.1 + 0.45 * (1 + math.cos(math.pi * (progress - 0.02) / 0.98))
                )
                lr = args.lr * factor
                maxvio = optimizer.step(lr, world)
                model.zero_grad(set_to_none=True)
                if rebuild_after_update and not last and state["flops"] + segment < args.target_flops:
                    # PyTorch 2.8 normally does this on the next forward. Rebuild
                    # here, after the first synchronized backward and without live grads.
                    if ddp.reducer._rebuild_buckets():
                        ddp._has_rebuilt_buckets = True
                    rebuild_after_update = False
                if optimizer.kind == "muon2":
                    model.refresh_expert_weights()
                if cuda:
                    torch.cuda.synchronize(device)
                elapsed = torch.tensor(
                    [time.perf_counter() - start, reader.wait_seconds], device=device, dtype=torch.float64
                )
                if world > 1:
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                seconds, read_wait = elapsed.tolist()
                state["step"] += 1
                state["flops"] += segment
                state["cursor"] += micro * world * batches
                state["train_seconds"] += seconds
                tokens = micro * world * batches * args.seq_len
                peak_mem = torch.tensor(torch.cuda.max_memory_allocated(device) if cuda else 0, device=device)
                if world > 1:
                    dist.all_reduce(peak_mem, op=dist.ReduceOp.MAX)
                row = dict(
                    step=state["step"],
                    flops=state["flops"],
                    step_flops=segment,
                    max_rank_read_wait_s=read_wait,
                    replay_contraction_flops=replay,
                    loss=total_nll.item() / scored,
                    lr=lr,
                    top_k=k,
                    scored_tokens=scored,
                    grad_norm=norm.item(),
                    tokens_per_second_per_gpu=tokens / (world * seconds),
                    max_mem_gb=peak_mem.item() / 1e9,
                    moe_maxvio=maxvio,
                    gpu_hours=state["train_seconds"] * world / 3600 if cuda else 0,
                    **{
                        "tok/s": tokens / seconds,
                        "MFU": (segment - replay) / (world * seconds * peak) if cuda else None,
                    },
                )
            else:
                row = dict(step=state["step"], flops=state["flops"], event="budget_boundary")
            state["complete"] = last or state["flops"] == args.target_flops
            if state["complete"] or state["step"] % args.validate_every == 0:
                state["val_bpb"] = validate(model, val_set, receipt, micro, device, rank, world)
                row["val_bpb"] = state["val_bpb"]
            else:
                row["val_bpb"] = None
            if rank == 0:
                with metrics.open("ab") as log:
                    log.write((json.dumps(row, allow_nan=False) + "\n").encode())
                    state["metrics_offset"] = log.tell()
            if state["complete"] or state["step"] % args.checkpoint_every == 0:
                save_checkpoint(checkpoint, model, optimizer, state, cfg, contract, rank, world)
    if rank == 0:
        atomic_json(
            path / "TRAIN_DONE.json",
            dict(
                step=state["step"],
                flops=state["flops"],
                target_flops=args.target_flops,
                slack=args.target_flops - state["flops"],
                val_bpb=state["val_bpb"],
                gpu=gpu_name,
            ),
        )


if __name__ == "__main__":
    args = parser().parse_args()
    if min(
        args.target_flops,
        args.seq_len,
        args.global_batch_tokens,
        args.validate_every,
        args.checkpoint_every,
        args.lr,
    ) <= 0 or (args.grad_accum is not None and args.grad_accum < 1):
        raise SystemExit("budget, learning rate and batch/checkpoint intervals must be positive")
    train(args)
