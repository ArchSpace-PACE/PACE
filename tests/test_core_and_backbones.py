"""Core PACE modules, 5-backbone registry, accounting, training, and inference equivalence tests."""

import argparse
import copy
import hashlib
import io
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'scripts'
sys.path.insert(0, str(ROOT))
from pace.backbones.registry import PaceBackboneModel
from pace.core.accounting import MANIFEST, BatchCost, account, resolve_config
from pace.core.attention import CausalAttention, configure_attention_backends, _IndexedAttention, _indexed_reference
from pace.core.linear_attn import chunk_delta_rule
from pace.core.modules import ChunkMLPMemory, FastGroupedMoE, HierarchicalWordHead
from scripts.train_backbone import (
    TokenStream,
    TrainingOptimizer,
    batch_shape,
    default_peak_bf16_tflops,
    load_model_for_eval,
    parser,
    restore_checkpoint,
    save_checkpoint,
    train,
    validate_cuda_runtime,
)

DATA = json.loads(MANIFEST.read_bytes())
BACKBONES = list(DATA["backbones"])


def small(backbone, variant, **opts):
    cfg = resolve_config(backbone, variant, manifest=DATA, **opts)
    cfg.update(
        L=4,
        h=32,
        ff=48,
        vocab_size=96,
        word_order=list(reversed(range(96))),
        q_heads=4,
        kv_heads=4 if backbone == "glm-5.3-flash" else 2,
        head_dim=16,
        linear_k_heads=1,
        linear_v_heads=2,
        linear_dim=16,
        index_heads=2,
        index_dim=16,
        index_budget=8,
        q_rank=16,
        kv_rank=16,
        depth_rank=8,
        pointer_dim=8,
        trajectory_dim=16,
        trajectory_heads=2,
        hc_rank=8,
        word_cutoffs=[12, 37, 65],
        hash_dim=8,
        hash_slots=47,
        engram_rows=256,
        engram_dim=16,
        engram_base=31,
        engram_heads=4,
    )
    if cfg["experts"]:
        cfg.update(experts=8, expert_width=16, top_k=4)
    if backbone == "glm-5.3-flash":
        cfg["linear_k_heads"] = cfg["linear_v_heads"]
    return cfg


def sequential_delta(q, k, v, log_decay, beta, state):
    outputs = []
    for qt, kt, vt, gt, bt in zip(q.unbind(1), k.unbind(1), v.unbind(1), log_decay.unbind(1), beta.unbind(1)):
        old = gt.exp().unsqueeze(-1) * state
        error = (vt - torch.einsum("bhd,bhdv->bhv", kt, old)) * bt.unsqueeze(-1)
        state = old + kt.unsqueeze(-1) * error.unsqueeze(-2)
        outputs.append(torch.einsum("bhd,bhdv->bhv", qt, state))
    return torch.stack(outputs, 1), state


def trajectory_reference(q, k, v, p1, p2):
    """Differentiate local reconstruction with autograd, using stopped state Jacobians."""

    def read(x, w1, w2):
        y = F.silu(x @ w1)
        y = y * y.square().sum(-1, keepdim=True).clamp_min(1.0).rsqrt()
        return y @ w2

    b = q.size(0)
    prior1 = p1.expand(b, *p1.shape)
    prior2 = p2.expand(b, *p2.shape)
    d1, d2 = torch.zeros_like(prior1), torch.zeros_like(prior2)
    m1, m2 = torch.zeros_like(d1), torch.zeros_like(d2)
    out = []
    for start in range(0, q.size(2), 16):
        stop = start + 16
        w1, w2 = prior1 + d1, prior2 + d2
        out.append(read(q[:, :, start:stop], w1, w2))
        if stop < q.size(2):
            local1 = w1.detach() + (prior1 - prior1.detach())
            local2 = w2.detach() + (prior2 - prior2.detach())
            error = read(k[:, :, start:stop], local1, local2) - v[:, :, start:stop]
            g1, g2 = torch.autograd.grad(error.square().sum() / 32, (local1, local2), create_graph=True)
            m1, m2 = 0.9 * m1 + 0.1 * g1, 0.9 * m2 + 0.1 * g2
            d1, d2 = 0.99 * d1 - m1 / q.size(-1), 0.99 * d2 - 0.5 * m2
    return torch.cat(out, 2)


def grouped_reference(module, x):
    logits = F.linear(x, module.router.weight)
    probs = logits.sigmoid() if module.kind == "noaux_tc" else logits.softmax(-1)
    if module.kind == "ste":
        groups = probs.reshape(len(x), 2, -1)
        local = groups.topk(module.k // 2, dim=-1).indices
        ids = (local + torch.arange(2)[None, :, None] * groups.size(-1)).flatten(1)
    else:
        choices = probs + module.correction if module.kind == "noaux_tc" else probs
        ids = choices.topk(module.k, sorted=False).indices
    selected = probs.gather(1, ids)
    weights = selected / selected.sum(-1, keepdim=True)
    if module.kind == "ste":
        weights = weights.detach() + selected - selected.detach()
    elif module.kind == "noaux_tc":
        weights = weights * 2.5
    outputs = []
    for row, expert_ids, weight in zip(x, ids, weights):
        up = row @ module.up[expert_ids]
        if module.squared:
            act = up.relu().square()
        else:
            gate, value = up.chunk(2, -1)
            act = F.silu(gate) * value
        projected = torch.bmm(act.unsqueeze(1), module.down[expert_ids]).squeeze(1)
        outputs.append((weight[:, None] * projected).sum(0))
    result = torch.stack(outputs)
    if module.shared is not None:
        result = result + module.shared(x) * module.shared_gate(x).sigmoid()
    return result


def check_packed_adam_checkpoint(case, device):
    module = FastGroupedMoE(8, 8, 8, 2).to(device)
    if device == "cuda":
        module.refresh_expert_weights()
    optimizer = TrainingOptimizer(module, 0.002)
    masters = (module.up, module.down)
    leaves = [row.detach().clone().requires_grad_() for p in masters for row in p]
    router = module.router.weight.detach().clone().requires_grad_()
    old = torch.optim.AdamW(
        [dict(params=[*leaves, router], weight_decay=0.1), dict(params=[], weight_decay=0.0)],
        lr=0.002,
        betas=(0.9, 0.95),
        eps=1.0e-8,
        fused=True,
    )
    for t in range(5):
        seen = (torch.arange(module.experts) + t) % 3 != 0
        module.used.copy_(seen)
        for matrix, p in enumerate(masters):
            p.grad = torch.randn_like(p)
            for e in range(module.experts):
                leaf = leaves[matrix * module.experts + e]
                leaf.grad = p.grad[e].clone() if seen[e] else None
        old.step()
        optimizer.step(0.002, 1)
        for actual, want in zip((r for p in masters for r in p), leaves):
            case.assertTrue(torch.equal(actual, want))
        if device == "cuda":
            for master, mirror in ((module.up, module.up_bf16), (module.down, module.down_bf16)):
                case.assertTrue(torch.equal(master.bfloat16(), mirror))
        packed = optimizer.state_dict()["adam"]
        legacy = old.state_dict()
        case.assertEqual(packed["param_groups"], legacy["param_groups"])
        case.assertEqual(packed["state"].keys(), legacy["state"].keys())
        for idx, slot in legacy["state"].items():
            for field, tensor in slot.items():
                case.assertTrue(torch.equal(packed["state"][idx][field].to(tensor.device), tensor), field)
        if t == 1:
            optimizer = TrainingOptimizer(module, 0.002, wd=0.02)
            optimizer.load_state_dict(dict(kind="adamw", adam=legacy, muon={}))
        if t == 2:
            old.load_state_dict(copy.deepcopy(packed))


class TestCoreAndBackbones(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        random.seed(17)
        np.random.seed(17)

    def test_default_peak_bf16_tflops(self):
        for name, expected in (
            ("NVIDIA H100 80GB HBM3", 989.0),
            ("NVIDIA H800", 989.0),
            ("NVIDIA H200", 989.0),
            ("NVIDIA H20", 148.0),
            ("NVIDIA B300 SXM6 AC", 2250.0),
            ("NVIDIA B300", 2250.0),
            ("NVIDIA B300A", 2250.0),
        ):
            with self.subTest(name=name):
                self.assertEqual(default_peak_bf16_tflops(name), expected)
        for name in ("NVIDIA A800-SXM4-80GB", "NVIDIA T4"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                default_peak_bf16_tflops(name)

    def test_validate_cuda_runtime(self):
        hopper = ("2.8.0+cu128", "3.4.0")
        blackwell = ("2.10.0+cu130", "3.6.0")
        for major, names, versions in (
            (9, ("NVIDIA H100 80GB HBM3", "NVIDIA H800", "NVIDIA H200", "NVIDIA H20"), hopper),
            (10, ("NVIDIA B300 SXM6 AC", "NVIDIA B300", "NVIDIA B300A"), blackwell),
        ):
            for name in names:
                with self.subTest(major=major, name=name):
                    validate_cuda_runtime(major, name, *versions)

        for args in (
            (9, "NVIDIA H100", blackwell[0], hopper[1]),
            (9, "NVIDIA H200", hopper[0], blackwell[1]),
            (10, "NVIDIA B300", hopper[0], blackwell[1]),
            (10, "NVIDIA B300A", blackwell[0], hopper[1]),
            (8, "NVIDIA H100", *hopper),
            (9, "NVIDIA B300", *hopper),
            (10, "NVIDIA H100", *blackwell),
            (9, "NVIDIA A800-SXM4-80GB", *hopper),
            (10, "GenericSM75", *blackwell),
        ):
            with self.subTest(args=args), self.assertRaises(RuntimeError):
                validate_cuda_runtime(*args)


    def test_reference_ledger_and_operator_subitems(self):
        cfg = resolve_config("internlm3", "baseline")
        bins = list(DATA["reference"]["histogram"])
        self.assertEqual(bins, [2689, 658, 532, 213])
        ledger = account(cfg, 2, 2048, bins)
        self.assertEqual(
            ledger["components"],
            dict(embed=6291456, residual=5840478208, mix=5427695910912, ffn=10443565301760, head=3220174864370),
        )
        self.assertEqual(sum(ledger["operators"].values()), ledger["flops"])
        effective = BatchCost(cfg, 2, 2048, 0)
        self.assertEqual(ledger["flops"], effective(bins))
        self.assertEqual(ledger["operators"]["contract_replay"], effective.replay(bins))
        self.assertEqual(
            effective.replay(bins), 2 * 4092 * 64000 * 1536 + 24 * 2 * 12 * (2 * 2048 * 2049 // 2) * 128
        )
        cfg = resolve_config("glm-5.3-flash", "core")
        counts = account(cfg, 2, 2048, bins)
        self.assertEqual(counts["operators"]["sinkhorn_normalize"], 32 * 39 * 4096 * 132)
        self.assertEqual(
            counts["operators"]["trajectory_filter_and_adjoint"],
            5 * (3 * 2 * 256 * 2 * 128 * 256 + 15 * 2 * 254 * 2 * 128 * 256),
        )
        self.assertEqual(counts["operators"]["wy_prefix"], 12 * 2 * 64 * 16 * 63 * 128)

    def test_all_reference_parameter_and_flop_rows(self):
        memory = {}
        for key, expected in DATA["reference"]["rows"].items():
            backbone, variant, *suffix = key.split("/")
            config = resolve_config(
                backbone, variant, "depth_attn_replace" if "replace" in suffix else None, "engram" in suffix, manifest=DATA
            )
            params_key = (backbone, variant, config["residual_mode"], config["engram_enabled"])
            if params_key not in memory:
                with torch.device("meta"):
                    memory[params_key] = PaceBackboneModel(config)
            model = memory[params_key]
            k = config["top_k"] // 2 if "early" in suffix else config["top_k"]
            with self.subTest(variant=key):
                counts = model.parameter_counts(k)
                book = account(config, 2, 2048, DATA["reference"]["histogram"], k=k)
                self.assertEqual([*counts.values(), book["flops"]], expected)
                self.assertEqual(counts, {field: book[field] for field in counts})
        print(f"checked {len(DATA['reference']['rows'])} reference rows against independent model tensors", flush=True)

    def test_qwen38_canonical_pre_rmsnorm_contract(self):
        backbone = "qwen3.8-flash-next"
        model = PaceBackboneModel(small(backbone, "baseline")).eval()
        self.assertIsNotNone(model.norm)
        self.assertFalse(isinstance(model.norm, torch.nn.Identity))
        ids = torch.arange(8).view(1, 8)
        with torch.inference_mode():
            logits, _ = model(ids)
            self.assertTrue(torch.isfinite(logits).all())

    @torch.inference_mode()
    def test_static_cache_chunking_handoff_and_decode(self):
        from pace.infer.engine import StaticInferenceCache
        from scripts.verify_equivalence import _eager_snapshot, _snapshot

        cases = [(bb, var, {}) for bb in BACKBONES for var in ("baseline", "full")]
        cases.extend(("qwen3.8-flash-next", var, {"engram_enabled": True}) for var in ("baseline", "full"))
        cases.append(("glm-5.3-flash", "core", {"residual_mode": "depth_attn_replace"}))
        for bb, var, options in cases:
            model = PaceBackboneModel(small(bb, var, **options)).eval()
            reference = copy.deepcopy(model)
            for b, mode in product((1, 2), ("graph", "optimized")):
                with self.subTest(backbone=bb, variant=var, options=options, batch=b, mode=mode):
                    ids = torch.randint(2, 17, (b, 19))
                    ids[0, [2, 3, 15]] = model.cfg["eos_id"]
                    state = {}
                    cache = StaticInferenceCache(model, b, ids.size(1), ids.device)
                    before = {k: v.untyped_storage().data_ptr() for k, v in cache.active_tensors().items()}
                    for start, end in ((0, 3), (3, 4), (4, 15), (15, 16), (16, 17), (17, 19)):
                        chunk = ids[:, start:end]
                        ref, aux = reference(chunk, cache=state, last_only=True)
                        if chunk.size(1) == 1:
                            actual, other_aux = model.forward_infer(
                                chunk, cache=cache, start=None, boundary=cache.boundary(start),
                                mode=mode, last_only=True
                            )
                        else:
                            actual, other_aux = cache.prefill_(chunk, mode=mode)
                        self.assertEqual(cache.position, end)
                        self.assertEqual(cache.pos_gpu.item(), end)
                        self.assertTrue(torch.equal(aux, other_aux))
                        expected = _eager_snapshot(reference, state, ref)
                        observed = _snapshot(cache, actual)
                        self.assertEqual(expected.keys(), observed.keys())
                        for key in expected:
                            torch.testing.assert_close(observed[key], expected[key], atol=0, rtol=0,
                                                       msg=f"{key} after {end} tokens")
                        if end == 15:
                            cache.reset_().load_eager_cache_(state, length=end)
                            torch.testing.assert_close(_snapshot(cache, actual), expected, atol=0, rtol=0)
                    self.assertEqual(before, {k: v.untyped_storage().data_ptr()
                                              for k, v in cache.reset_().active_tensors().items()})

    def test_wy_vs_token_recurrence_forward_and_backward(self):
        for lanes in (1, 8):
            with self.subTest(decay_channels=lanes):
                q, k, v = [(0.15 * torch.randn(2, 137, 2, 8)).requires_grad_() for _ in range(3)]
                g = (-torch.rand(2, 137, 2, lanes) * (0.5 if lanes == 1 else 4.9)).requires_grad_()
                beta = torch.rand(2, 137, 2, requires_grad=True)
                state = torch.randn(2, 2, 8, 8, requires_grad=True)
                inputs = (q, k, v, g, beta, state)
                ref = sequential_delta(*inputs)
                out = chunk_delta_rule(*inputs)
                derivatives = tuple(torch.randn_like(o) for o in ref)
                for result, target in zip(out, ref):
                    torch.testing.assert_close(result, target, atol=2e-6, rtol=2e-5)
                ga = torch.autograd.grad(out, inputs, derivatives)
                gb = torch.autograd.grad(ref, inputs, derivatives)
                for a, b in zip(ga, gb):
                    torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)

    def test_trajectory_forward_and_stopped_surrogate_backward(self):
        for dim in (64, 128):
            m = ChunkMLPMemory(2, dim, 2 * dim)
            q, k, v = [torch.randn(1, 2, 49, dim, requires_grad=True) for _ in range(3)]
            ref = trajectory_reference(q, k, v, m.w1, m.w2)
            out = m(q, k, v)
            torch.testing.assert_close(out, ref, atol=3e-6, rtol=2e-5)
            upstream = torch.randn_like(out)
            inputs = (q, k, v, m.w1, m.w2)
            for a, b in zip(torch.autograd.grad(out, inputs, upstream), torch.autograd.grad(ref, inputs, upstream)):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_grouped_routes_gradients_and_empty_expert_clock(self):
        for route in ("ste", "noaux_tc", "softmax"):
            m = FastGroupedMoE(8, 8, 8, 2, router=route, squared=route == "ste", shared=True, shared_gate=True)
            x = torch.ones(3, 8, requires_grad=True)
            y, _ = m(x)
            expected = grouped_reference(m, x)
            torch.testing.assert_close(y, expected)
            upstream = torch.randn_like(y)
            params = (x, *m.parameters())
            for a, b in zip(
                torch.autograd.grad(y, params, upstream, retain_graph=True),
                torch.autograd.grad(expected, params, upstream),
            ):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
            y.sum().backward()
            before = m.up.detach().clone()
            unused = m.used == 0
            self.assertEqual(int(unused.sum()), 6)
            optimizer = TrainingOptimizer(m, 0.01)
            optimizer.step(0.01, 1)
            self.assertTrue(torch.equal(before[unused], m.up[unused]))
            self.assertFalse(torch.equal(before[~unused], m.up[~unused]))
            stored = optimizer.state_dict()["adam"]["state"]
            for e in range(m.experts):
                self.assertEqual(e in stored, not unused[e].item())
                self.assertEqual(m.experts + e in stored, not unused[e].item())
            slots_before = copy.deepcopy(stored)
            m.zero_grad(set_to_none=True)
            y, _ = m(-x.detach())
            y.sum().backward()
            now_unused = m.used == 0
            previous = m.up.detach().clone()
            optimizer.step(0.01, 1)
            frozen = now_unused & ~unused
            self.assertTrue(frozen.any())
            self.assertTrue(torch.equal(m.up[frozen], previous[frozen]))
            stored = optimizer.state_dict()["adam"]["state"]
            for e in frozen.nonzero().flatten().tolist():
                for idx in (e, m.experts + e):
                    for field, tensor in slots_before[idx].items():
                        self.assertTrue(torch.equal(stored[idx][field], tensor))

    def test_packed_adam_matches_legacy_fused_and_checkpoint(self):
        check_packed_adam_checkpoint(self, "cpu")

    def test_muon2_batched_independent_expert_matrices(self):
        module = FastGroupedMoE(8, 8, 8, 2, router="ste")
        optimizer = TrainingOptimizer(module, 0.001, "muon2")
        x = torch.ones(5, 8)
        y, _ = module(x)
        y.square().sum().backward()
        used = module.used.nonzero().flatten().tolist()
        expected = module.up.detach().clone()
        for expert in used:
            for matrix, grad in zip(expected[expert].chunk(2, -1), module.up.grad[expert].chunk(2, -1)):
                v = (1.95 * grad).bfloat16()
                v = v * (v.float().norm() + 1e-7).reciprocal().to(v.dtype)
                for _ in range(5):
                    gram = v @ v.T
                    v = 3.4445 * v + (-4.775 * gram + 2.0315 * (gram @ gram)) @ v
                matrix.mul_(1 - 0.002 * 0.1).add_(v.float(), alpha=-0.002 * 0.2 * math.sqrt(8))
        optimizer.step(0.001, 1)
        torch.testing.assert_close(module.up, expected, atol=1e-6, rtol=2e-4)

    def test_hierarchical_selected_nll_and_tiled_gradients(self):
        order = torch.randperm(16401).tolist()
        m = HierarchicalWordHead(8, order, [128, 2048])
        h = torch.randn(2, 13, 8, requires_grad=True)
        y = torch.randint(16401, (2, 13))
        y[0, 1] = -100
        full = F.nll_loss(m(h).flatten(0, 1), y.flatten(), reduction="sum")
        selected = m.selected_nll(h, y)
        torch.testing.assert_close(full, selected)
        inputs = (h, *m.parameters())
        for a, b in zip(torch.autograd.grad(full, inputs), torch.autograd.grad(selected, inputs)):
            torch.testing.assert_close(a, b, atol=3e-6, rtol=2e-5)

    def test_all_backbones_causality_cached_decode_and_selected_loss(self):
        for bb in BACKBONES:
            for var in ("baseline", "full"):
                with self.subTest(backbone=bb, variant=var):
                    cfg = small(bb, var, engram_enabled=(bb == "qwen3.8-flash-next" and var == "baseline"))
                    m = PaceBackboneModel(cfg).eval()
                    ids = torch.randint(1, 90, (1, 70))
                    with torch.no_grad():
                        scores, _ = m(ids)
                        for cut in (3, 15, 16, 63, 64):
                            changed = ids.clone()
                            changed[:, cut + 1 :] = (changed[:, cut + 1 :] + 11) % 96
                            amended, _ = m(changed)
                            self.assertTrue(torch.equal(amended[:, : cut + 1], scores[:, : cut + 1]))
                        cache = {}
                        for left, right in ((0, 15), (15, 16), (16, 63), (63, 64), (64, 65), (65, 70)):
                            step, _ = m(ids[:, left:right], cache=cache, last_only=True)
                            torch.testing.assert_close(step[:, 0], scores[:, right - 1], atol=2e-5, rtol=2e-4)
                    m.train()
                    labels = ids.roll(-1, 1)
                    labels[:, ::9] = -100
                    nll, aux = m(ids, labels)
                    expected = F.cross_entropy(scores.flatten(0, 1), labels.flatten(), reduction="sum")
                    torch.testing.assert_close(nll, expected, rtol=2e-5, atol=2e-4)
                    (nll + aux).backward()
                    self.assertTrue(
                        all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
                    )

    def test_ten_updates_resume_exactly(self):
        cfg = small("intern-s1-pro", "core_moe")
        m = PaceBackboneModel(cfg)
        opt = TrainingOptimizer(m, 0.001)
        contract = {"test": "10-step resume"}

        def step(i):
            k = 2 if i < 7 else 4
            m.set_top_k(k)
            ids = torch.randint(96, (2, 19))
            m.zero_grad(set_to_none=True)
            loss, aux = m(ids, ids.roll(-1, 1))
            (loss / ids.numel() + aux).backward()
            opt.step(0.001, 1)
            return loss.item()

        with tempfile.TemporaryDirectory(dir=TMP if 'TMP' in globals() else None) as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            for i in range(4):
                step(i)
            save_checkpoint(checkpoint, m, opt, dict(step=4, cursor=8, k=2, complete=False), cfg, contract, 0, 1)
            trajectory = [step(i) for i in range(4, 14)]
            weights = copy.deepcopy(m.state_dict())
            slots = copy.deepcopy(opt.state_dict()["adam"])
            m = PaceBackboneModel(cfg)
            opt = TrainingOptimizer(m, 0.001)
            saved = restore_checkpoint(checkpoint, m, opt, contract, 0)
            self.assertEqual(saved["cursor"], 8)
            self.assertEqual(trajectory, [step(i) for i in range(saved["step"], 14)])
            for key, value in weights.items():
                self.assertTrue(torch.equal(value, m.state_dict()[key]), key)
            for key, slot in opt.state_dict()["adam"]["state"].items():
                for name, tensor in slot.items():
                    self.assertTrue(torch.equal(tensor, slots["state"][key][name]))

    def test_actual_train_cli_budget_and_idempotent_resume(self):
        with tempfile.TemporaryDirectory(dir=TMP if 'TMP' in globals() else None) as directory:
            root = Path(directory)
            cfg = small("internlm3", "baseline")
            cfg["L"] = 1
            receipt = {"splits": {}}
            for split, length in (("train", 513), ("validation", 97)):
                ids = (np.arange(length) % 90).astype("<i4")
                mask = (np.arange(length) % 37 != 0).astype("uint8")
                ids.tofile(root / f"{split}.tokens.bin")
                mask.tofile(root / f"{split}.is_text.bin")
                receipt["splits"][split] = dict(
                    text_tokens=int(mask.sum()),
                    inserted_eos=int(length - mask.sum()),
                    text_utf8_bytes=int(mask.sum()),
                )
            tok_bytes = b'{"version":"1.0","model":{"type":"BPE"}}'
            (root / "tokenizer.json").write_bytes(tok_bytes)
            receipt_bytes = json.dumps(receipt).encode()
            (root / "data-receipt.json").write_bytes(receipt_bytes)
            manifest = dict(
                DATA,
                stream_identity={f.name: [f.stat().st_size, f.stat().st_mtime_ns] for f in root.glob("*.bin")},
                common=dict(cfg),
                backbones={"internlm3": {}},
                word_order=cfg["word_order"],
                data_dir=str(root),
                tokenizer_dir=str(root),
                tokenizer_sha256=hashlib.sha256(tok_bytes).hexdigest(),
                receipt_sha256=hashlib.sha256(receipt_bytes).hexdigest(),
            )
            config_path = root / "manifest.json"
            config_path.write_text(json.dumps(manifest))
            meter = BatchCost(cfg, 1, 64, 0)
            budget = 3 * meter([64, 0, 0, 0])
            args = parser().parse_args(
                [
                    "--manifest",
                    str(config_path),
                    "--device",
                    "cpu",
                    "--backbone",
                    "internlm3",
                    "--variant",
                    "baseline",
                    "--lr",
                    ".001",
                    "--no-compile",
                    "--micro-batch-size",
                    "1",
                    "--global-batch-tokens",
                    "128",
                    "--seq-len",
                    "64",
                    "--target-flops",
                    str(budget),
                    "--output-dir",
                    str(root / "run"),
                    "--checkpoint-every",
                    "1",
                ]
            )
            self.assertEqual(batch_shape(args, 1, torch.device("cpu")), (1, 2))
            train(args)
            run = args.output_dir
            for artifact in ("TRAIN_DONE.json", "checkpoint.pt"):
                self.assertEqual((run / artifact).stat().st_mode & 0o777, 0o644)
            done = json.loads((run / "TRAIN_DONE.json").read_bytes())
            self.assertGreater(done["flops"], 0)
            self.assertLessEqual(done["flops"], budget)
            self.assertLess(done["slack"], meter([64, 0, 0, 0]))
            self.assertEqual(done["step"], 2)
            metrics = (run / "metrics.jsonl").read_bytes()
            train(args)
            self.assertEqual((run / "metrics.jsonl").read_bytes(), metrics)
            model = load_model_for_eval(run / "checkpoint.pt", "cpu")
            self.assertTrue(torch.isfinite(model(torch.zeros(1, 8, dtype=torch.long))[0]).all())

    def test_two_rank_ddp_matches_global_batch(self):
        cfg = small("intern-s1-pro", "baseline")
        cfg["L"] = 1
        with tempfile.TemporaryDirectory(dir=TMP if 'TMP' in globals() else None) as directory:
            root = Path(directory)
            receipt = {"splits": {}}
            for split, size in (("train", 1025), ("validation", 129)):
                ids = (np.arange(size) * 7 % 93).astype("<i4")
                mask = np.ones(size, dtype="uint8")
                mask[0] = 0
                ids.tofile(root / f"{split}.tokens.bin")
                mask.tofile(root / f"{split}.is_text.bin")
                receipt["splits"][split] = dict(text_tokens=size - 1, inserted_eos=1, text_utf8_bytes=size - 1)
            tok_bytes = b'{"version":"1.0","model":{"type":"BPE"}}'
            (root / "tokenizer.json").write_bytes(tok_bytes)
            payload = json.dumps(receipt).encode()
            (root / "data-receipt.json").write_bytes(payload)
            manifest = dict(
                DATA,
                stream_identity={f.name: [f.stat().st_size, f.stat().st_mtime_ns] for f in root.glob("*.bin")},
                common=cfg,
                backbones={cfg["backbone"]: {}},
                word_order=cfg["word_order"],
                data_dir=str(root),
                tokenizer_dir=str(root),
                tokenizer_sha256=hashlib.sha256(tok_bytes).hexdigest(),
                receipt_sha256=hashlib.sha256(payload).hexdigest(),
            )
            path = root / "config.json"
            path.write_text(json.dumps(manifest))
            budget = 8 * BatchCost(cfg, 1, 64, cfg["top_k"])([64, 0, 0, 0])
            args = [
                "--manifest",
                str(path),
                "--backbone",
                cfg["backbone"],
                "--variant",
                "baseline",
                "--device",
                "cpu",
                "--micro-batch-size",
                "1",
                "--seq-len",
                "64",
                "--global-batch-tokens",
                "256",
                "--target-flops",
                str(budget),
                "--lr",
                ".0003",
                "--no-compile",
            ]
            train(parser().parse_args([*args, "--output-dir", str(root / "single")]))
            env = dict(
                os.environ,
                OMP_NUM_THREADS="1",
                GLOO_SOCKET_IFNAME="lo",
                TMPDIR=str(root),
                PYTHONDONTWRITEBYTECODE="1",
                TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"),
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=2",
                    str(ROOT / "scripts" / "train_backbone.py"),
                    *args,
                    "--output-dir",
                    str(root / "parallel"),
                ],
                env=env,
                check=True,
                timeout=180,
            )
            reference = torch.load(root / "single/checkpoint.pt", weights_only=False)
            parallel = torch.load(root / "parallel/checkpoint.pt", weights_only=False)
            self.assertEqual(parallel["state"]["flops"], budget)
            self.assertEqual(parallel["state"]["cursor"], 8)
            self.assertEqual(parallel["state"]["step"], 2)
            self.assertEqual(len(parallel["rng"]), 2)
            for key, param in parallel["model"].items():
                torch.testing.assert_close(param, reference["model"][key], rtol=2e-4, atol=4e-7)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA Hopper GPU required")
class TestHopperCUDA(unittest.TestCase):
    @torch.inference_mode()
    def test_trajectory_graph_prefill(self):
        from pace.infer.engine import StaticInferenceCache
        from pace.core.modules import _numerically_close

        torch.manual_seed(73)
        for d in (64, 128):
            with self.subTest(dim=d):
                cfg = small("internlm3", "full")
                cfg.update(L=3, trajectory_dim=d)
                model = PaceBackboneModel(cfg).cuda().eval()
                mem = model.layers[2].memory
                length = 2065  # two complete graph windows, one chunk and a one-token tail
                cache = StaticInferenceCache(model, 1, length, model.embed.weight.device)
                state = cache.layers[2]["trajectory"]
                qkv = [torch.randn(1, 2, length, d, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
                eager_state = {}
                for start, end in ((0, 7), (7, length)):
                    args = [x[:, :, start:end] for x in qkv]
                    expected = mem(*args, cache=eager_state)
                    actual = mem.forward_infer(*args, state, start=start, traj_boundary=False, mode="optimized")
                    cache.pos_gpu.fill_(end)
                    self.assertTrue(_numerically_close(actual, expected, atol=.03, rtol=.02, mean_atol=.004))
                for key, ref in zip(("d1", "d2", "m1", "m2"), eager_state["carry"]):
                    self.assertTrue(_numerically_close(state[key], ref, atol=.005, rtol=.002, mean_atol=.0005), key)
                for key, prior, delta in zip(("w1_cur", "w2_cur"), (mem.w1, mem.w2), eager_state["carry"][:2]):
                    self.assertTrue(_numerically_close(state[key], (prior + delta).bfloat16()), key)
                for key in ("tail_k", "tail_v"):
                    torch.testing.assert_close(state[key][:, :, :1], eager_state[key], atol=0, rtol=0)

                # Check the candidate directly even on devices where graph mode wins the timing trial.
                def fresh_run(n):
                    args = [x[:, :, :n] for x in qkv]
                    expected = mem(*args)
                    actual = mem._graph_prefill(*args, None, start=0)
                    self.assertTrue(_numerically_close(actual, expected, atol=.03, rtol=.02, mean_atol=.004))

                key = (qkv[0].device, qkv[0].dtype, 1)
                window = mem._trajectory_workspaces[key]
                before = window.replays
                fresh_run(1024)
                fresh_run(2048)
                self.assertIs(mem._trajectory_workspaces[key], window)
                self.assertEqual(window.replays - before, 3)
                self.assertEqual(set(mem.state_dict()), {"w1", "w2"})

    @torch.inference_mode()
    def test_static_graph_decode_equivalence(self):
        from scripts.verify_equivalence import verify_workload

        torch.manual_seed(83)
        for bb in BACKBONES:
            geometries = [("baseline", 1), ("full", 2)]
            if bb == "glm-5.3-flash":
                geometries.append(("full", 64))
            for var, b in geometries:
                cfg = small(bb, var, engram_enabled=(bb == "qwen3.8-flash-next"))
                native = resolve_config(bb, var)
                for key in ("q_heads", "kv_heads", "head_dim", "q_rank", "kv_rank", "index_heads",
                            "index_dim", "index_budget", "linear_k_heads", "linear_v_heads", "linear_dim",
                            "trajectory_dim", "experts", "top_k"):
                    cfg[key] = native[key]
                model = PaceBackboneModel(cfg).cuda().eval()
                model.refresh_expert_weights()
                ids = torch.randint(model.cfg["vocab_size"], (b, 13), device="cuda")
                ids[0, 3:5] = model.cfg["eos_id"]
                for mode in ("graph", "optimized"):
                    with self.subTest(backbone=bb, variant=var, batch=b, mode=mode):
                        report = verify_workload(model, ids, mode=mode, prime_chunk=7, steps=18)
                        fields = ("max_abs_diff", "mean_abs_diff", "top1_match_rate", "state_max_abs_diff", "reason")
                        self.assertTrue(report["passed"], {key: report.get(key) for key in fields})

    def test_btc_depthwise_conv_and_carry(self):
        """Exercise both CUDA tap geometries, including a prefix shorter than the cached history."""
        from pace.core.modules import CausalDepthwise3, causal_depthwise

        torch.manual_seed(71)
        for taps in (3, 4):
            width, length = 97, 69
            if taps == 3:
                layer = CausalDepthwise3(width).cuda()
                weight = layer.weight
                run = layer
            else:
                weight = torch.nn.Parameter(torch.empty(width, 1, taps, device="cuda"))

                def run(x, cache=None):
                    return causal_depthwise(x, weight, cache)

            torch.nn.init.normal_(weight, std=0.2)
            x = (torch.randn(2, length, width, device="cuda", dtype=torch.bfloat16) * 0.25).requires_grad_()
            with torch.autocast("cuda", torch.bfloat16):
                actual = run(x)
                cache = {}
                cuts = (0, 1, 2, 17, 64, 65, 68, length)
                pieces = [run(x[:, lo:hi], cache) for lo, hi in zip(cuts, cuts[1:])]
                chunked = torch.cat(pieces, 1)
            self.assertTrue(torch.equal(actual, chunked))
            self.assertTrue(torch.equal(cache["conv"], x.transpose(1, 2)[..., 1 - taps :]))
            # Reference reads BF16 coefficients, while the filter's leaf gradient is FP32.
            xr = x.detach().cpu().requires_grad_()
            wr = weight.detach().cpu().bfloat16().float().requires_grad_()
            padded = F.pad(xr.transpose(1, 2), (taps - 1, 0))
            raw = F.conv1d(padded.float(), wr, groups=width).transpose(1, 2).bfloat16()
            expected = raw + xr if taps == 3 else F.silu(raw)
            torch.testing.assert_close(actual.cpu(), expected, atol=0.002, rtol=0.018)
            upstream = torch.randn_like(actual)
            reference = torch.autograd.grad(expected, (xr, wr), upstream.cpu())
            for result in (actual, chunked):
                gradients = torch.autograd.grad(result, (x, weight), upstream)
                self.assertEqual(gradients[1].dtype, torch.float32)
                for grad, ref in zip(gradients, reference):
                    torch.testing.assert_close(grad.float().cpu(), ref.float(), atol=0.012, rtol=0.035)

    def test_packed_adam_fused_parity(self):
        check_packed_adam_checkpoint(self, "cuda")

    def test_hopper_heads(self):
        """Check fused depth, Sinkhorn and multi-tile word loss against FP32 references."""
        from pace.core.modules import DepthAttention, HyperConnection4, selected_word

        torch.manual_seed(17)
        depth = DepthAttention(64, 1e-6)
        torch.nn.init.normal_(depth.query.weight, std=0.08)
        fast_depth = copy.deepcopy(depth).cuda()
        gpu_sources = [
            torch.randn(2, 17, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(9)
        ]
        sources = [x.detach().float().cpu().requires_grad_() for x in gpu_sources]
        read = fast_depth(gpu_sources)
        reference = depth(sources)
        torch.testing.assert_close(read.float().cpu(), reference, atol=0.009, rtol=0.009)
        upstream = torch.randn_like(read)
        actual = torch.autograd.grad(read, (*gpu_sources, *fast_depth.parameters()), upstream)
        expected = torch.autograd.grad(reference, (*sources, *depth.parameters()), upstream.float().cpu())
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a.float().cpu(), b, atol=0.012, rtol=0.012)

        hc = HyperConnection4(32, "mhc", 16, 1e-6)
        fast_hc = copy.deepcopy(hc).cuda()
        streams = torch.randn(2, 9, 4, 32, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        cpu_streams = streams.detach().float().cpu().requires_grad_()
        with torch.autocast("cuda", torch.bfloat16):
            h, state = fast_hc(streams)
            combined = fast_hc.write(streams, h, state)
        cpu_h, cpu_state = hc(cpu_streams)
        expected = hc.write(cpu_streams, cpu_h, cpu_state)
        torch.testing.assert_close(combined.float().cpu(), expected, atol=0.018, rtol=0.012)
        upstream = torch.randn_like(combined)
        actual = torch.autograd.grad(combined, (streams, *fast_hc.parameters()), upstream)
        expected = torch.autograd.grad(expected, (cpu_streams, *hc.parameters()), upstream.float().cpu())
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a.float().cpu(), b, atol=0.09, rtol=0.02)

        # Both tiled axes cross a boundary, exercising first-product initialization and GEMM accumulation.
        h = (0.1 * torch.randn(4103, 16, device="cuda")).requires_grad_()
        w = (0.1 * torch.randn(8241, 16, device="cuda")).requires_grad_()
        target = torch.randint(w.size(0), (h.size(0),), device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            selected = selected_word(h, w, target)
        x = h.detach().bfloat16().float().cpu().requires_grad_()
        weight = w.detach().bfloat16().float().cpu().requires_grad_()
        dense = (x @ weight.T).log_softmax(-1).gather(1, target.cpu()[:, None])[:, 0]
        torch.testing.assert_close(selected.cpu(), dense, atol=1e-5, rtol=1e-5)
        upstream = 0.1 * torch.randn_like(selected)
        for a, b in zip(
            torch.autograd.grad(selected, (h, w), upstream), torch.autograd.grad(dense, (x, weight), upstream.cpu())
        ):
            torch.testing.assert_close(a.cpu(), b, atol=0.0008, rtol=0.008)

    def test_sparse_csr_padding_and_indexed_backward(self):
        from pace.core.attention import _inverse_pools

        torch.manual_seed(17)
        pool = 4
        for batch, t, g in ((4, 2048, 128), (1, 512, 64)):
            c = t // pool
            end = torch.arange(1, t + 1)
            complete = end // pool
            group = (complete - g).clamp_min(0)[:, None] + torch.arange(g)
            ids = group.masked_fill(group >= complete[:, None], -1).expand(batch, -1, -1).clone()
            # Vary the selected padding across batches, including after the prefix fills.
            for b in range(batch):
                ids[b, :, 1 + b :: 11] = -1
            tail = complete.masked_fill(end % pool == 0, -1).expand(batch, -1)
            edges = torch.cat((ids, tail[..., None]), -1)
            keys = edges + torch.arange(batch)[:, None, None] * c
            live = (edges >= 0).flatten().nonzero().flatten()
            keys = keys.flatten()[live]
            expected_order = live[keys.argsort(stable=True)]
            expected_offs = F.pad(keys.bincount(minlength=batch * c).cumsum(0), (1, 0))
            device_ids = ids.to(device="cuda", dtype=torch.int32)
            inverse = _inverse_pools(device_ids, c, 0, pool)
            order, offs = inverse
            self.assertTrue(torch.equal(offs.cpu(), expected_offs.int()))
            self.assertTrue(torch.equal(order[: len(live)].cpu(), expected_order.int()))

            if t == 512:
                # Use the validated CSR in the same backward entry point as MLA training.
                q, k, v = (
                    torch.randn(1, t, h, 64, device="cuda", dtype=torch.bfloat16).requires_grad_()
                    for h in (2, 1, 1)
                )
                actual, mass = _IndexedAttention.apply(q, k, v, device_ids, 0, pool, 0.125, True, inverse)
                cpu = [x.detach().float().cpu().requires_grad_() for x in (q, k, v)]
                expected, teacher = _indexed_reference(*cpu, ids, 0, pool, 0.125, True)
                torch.testing.assert_close(actual.float().cpu(), expected, rtol=0.04, atol=0.015)
                torch.testing.assert_close(mass.cpu(), teacher, rtol=0.03, atol=0.01)
                upstream = torch.randn_like(actual)
                for a, b in zip(
                    torch.autograd.grad(actual, (q, k, v), upstream),
                    torch.autograd.grad(expected, cpu, upstream.float().cpu()),
                ):
                    torch.testing.assert_close(a.float().cpu(), b, rtol=0.09, atol=0.075)

    def test_long_radix_pool_selection(self):
        from pace.core.attention import _pick_pools, _select_pools

        p, g = 2048, 128
        i = torch.arange(p)
        scores = torch.stack(
            (
                torch.full((p,), -torch.inf),
                torch.zeros(p),
                ((i % 17) - 8).float(),
                (i % 3).float().masked_fill(i >= 19, -torch.inf),
            )
        )

        def check(logits, ids, values):
            best = logits.argsort(dim=-1, descending=True, stable=True)[..., :g]
            ordered = best.masked_fill(~logits.gather(-1, best).isfinite(), p).sort(dim=-1).values
            expected = logits.gather(-1, ordered.clamp_max(p - 1)).masked_fill(ordered == p, -torch.inf)
            self.assertTrue(torch.equal(ids.cpu(), ordered.masked_fill(ordered == p, -1).int()))
            self.assertTrue(torch.equal(values.cpu(), expected))

        ids = torch.empty(len(scores), g, dtype=torch.int32, device="cuda")
        values = torch.empty_like(ids, dtype=torch.float32)
        _pick_pools[(len(scores), 1)](scores.cuda(), ids, values, p, g, 0, len(scores), len(scores), p, g, True)
        check(scores, ids, values)

        # Exact binary fractions keep index selection independent of MMA rounding.
        q = torch.zeros(1, 3, 1, 16, dtype=torch.bfloat16)
        k = torch.zeros(1, p, 16, dtype=torch.bfloat16)
        q[..., 0] = 1
        k[0, :, 0] = i % 17
        weights = torch.tensor([[[1.0], [0.0], [-1.0]]])
        offset = 4 * p - 3
        ids, values = _select_pools(q.cuda(), k.cuda(), weights.cuda(), offset, 4, 4 * g)
        logits = weights * (k[:, None, :, 0].float() * 0.25)
        ends = 4 * (i + 1)
        logits.masked_fill_(ends > (offset + torch.arange(1, 4)[:, None]), -torch.inf)
        check(logits, ids, values)

    def test_sparse_mla_independent_heads(self):
        # All 2k training rows execute. A sparse upstream makes every dK/dV
        # checkable with a dense CPU oracle over just the contributing queries.
        torch.manual_seed(113)
        pool, heads, d = 4, 16, 128
        for batch, t, offset, samples in ((4, 2048, 0, [0, 3, 510, 511, 1023, 2047]), (2, 1, 69, [0])):
            length = offset + t
            end = torch.arange(offset + 1, length + 1)
            g = min(128, length // pool)
            ids = ((end[:, None] // pool) - 1 - 2 * torch.arange(g)).clamp_min(-1)
            ids = ids[None].expand(batch, -1, -1).clone().int()
            for b in range(batch):
                ids[b, :, 1 + b :: 11] = -1
            q = torch.randn(batch, t, heads, d, device="cuda", dtype=torch.bfloat16).requires_grad_()
            # t=1 decodes into reserved capacity. Exercise the actual batch stride.
            capacity = length if t > 1 else length + 7
            k, v = (
                torch.randn(batch, capacity, heads, d, device="cuda", dtype=torch.bfloat16)[
                    :, :length
                ].requires_grad_()
                for _ in range(2)
            )
            actual, mass = _IndexedAttention.apply(q, k, v, ids.cuda(), offset, pool, d**-0.5, True)
            lse = actual.grad_fn.saved_tensors[5][:, samples].cpu()
            qc, kc, vc = (x.detach().cpu().float().requires_grad_() for x in (q[:, samples], k, v))
            keys = torch.arange(length)
            selected = ids[:, samples]
            complete = (selected[..., None] == (keys // pool)).any(2)
            tail = keys[None, :] >= (end[samples] // pool * pool)[:, None]
            visible = (complete | tail) & (keys[None, :] < end[samples, None])
            scores = torch.einsum("bthd,bshd->bths", qc, kc) * d**-0.5
            scores = scores.masked_fill(~visible[:, :, None, :], -torch.inf)
            probs = scores.softmax(-1)
            expected = torch.einsum("bths,bshd->bthd", probs, vc)
            pool_mass = F.pad(probs.detach().sum(2), (0, -length % pool)).unflatten(-1, (-1, pool)).sum(-1)
            expected_mass = pool_mass.gather(-1, selected.clamp_min(0).long()).masked_fill(selected < 0, 0)
            torch.testing.assert_close(actual[:, samples].float().cpu(), expected, rtol=0.04, atol=0.015)
            torch.testing.assert_close(mass[:, samples].cpu(), expected_mass, rtol=0.03, atol=0.01)
            torch.testing.assert_close(lse, scores.detach().logsumexp(-1), rtol=1e-5, atol=5e-6)

            upstream = torch.zeros_like(actual)
            upstream[:, samples] = torch.randn_like(actual[:, samples])
            dq, dk, dv = torch.autograd.grad(actual, (q, k, v), upstream)
            rq, rk, rv = torch.autograd.grad(expected, (qc, kc, vc), upstream[:, samples].cpu().float())
            expected_dq = torch.zeros(dq.shape, dtype=torch.float32)
            expected_dq[:, samples] = rq
            for grad, reference in ((dq, expected_dq), (dk, rk), (dv, rv)):
                torch.testing.assert_close(grad.cpu().float(), reference, rtol=0.09, atol=0.075)

    def test_fa3_sdpa_and_sparse_attention(self):
        for dim in (128, 256):
            layer = CausalAttention(256, 4, 2, dim).cuda()
            reference = copy.deepcopy(layer)
            backend = configure_attention_backends(layer, torch.device("cuda"), training=True, batch=1, length=67)
            x = torch.randn(1, 67, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            with torch.autocast("cuda", torch.bfloat16):
                actual = layer(x)[0]
                expected = reference(x)[0]
            torch.testing.assert_close(actual, expected, rtol=0.04, atol=0.008)
            delta = torch.randn_like(actual)
            grad = torch.autograd.grad(actual, x, delta)[0]
            oracle = torch.autograd.grad(expected, x, delta)[0]
            torch.testing.assert_close(grad, oracle, rtol=0.06, atol=0.02)
            print("qualified dense geometry", dim, backend)
        # Use the same selected complete pools in both implementations so router ties cannot mask errors.
        for dim in (128, 192):
            t = 69
            q = torch.randn(1, t, 4, dim, dtype=torch.bfloat16, device="cuda").requires_grad_()
            k = torch.randn(1, t, 2, dim, dtype=torch.bfloat16, device="cuda").requires_grad_()
            v = torch.randn_like(k).requires_grad_()
            ids = ((torch.arange(1, t + 1)[:, None] // 4) - 1 - torch.arange(8)).clamp_min(-1)[None].int()
            scale = 128**-0.5
            actual, mass = _IndexedAttention.apply(q, k, v, ids.cuda(), 0, 4, scale, True)
            cpu = [a.detach().cpu().float().requires_grad_() for a in (q, k, v)]
            expected, teacher = _indexed_reference(*cpu, ids, 0, 4, scale, True)
            torch.testing.assert_close(actual.float().cpu(), expected, rtol=0.04, atol=0.015)
            torch.testing.assert_close(mass.cpu(), teacher, rtol=0.03, atol=0.01)
            upstream = torch.randn_like(actual)
            for left, right in zip(
                torch.autograd.grad(actual, (q, k, v), upstream),
                torch.autograd.grad(expected, cpu, upstream.float().cpu()),
            ):
                torch.testing.assert_close(left.float().cpu(), right, rtol=0.09, atol=0.075)

    def test_hopper_kernels(self):
        """Numerical device qualification against the tested CPU reference."""
        for dim in (64, 128):
            torch.manual_seed(17)
            m = ChunkMLPMemory(2, dim, 2 * dim)
            gpu = copy.deepcopy(m).cuda()
            inputs = [torch.randn(1, 2, 49, dim, requires_grad=True) for _ in range(3)]
            copies = [x.detach().to("cuda", torch.bfloat16).requires_grad_() for x in inputs]
            ref = m(*inputs)
            out = gpu(*copies)
            torch.testing.assert_close(out.cpu().float(), ref, rtol=0.08, atol=0.01)
            grad = torch.randn_like(out)
            for a, b in zip(
                torch.autograd.grad(out, (*copies, *gpu.parameters()), grad),
                torch.autograd.grad(ref, (*inputs, *m.parameters()), grad.cpu().float()),
            ):
                torch.testing.assert_close(a.cpu().float(), b, rtol=0.12, atol=0.10)
        for channels in (1, 128):
            q, k, v = [(0.1 * torch.randn(1, 133, 2, 128)).requires_grad_() for _ in range(3)]
            g = (-torch.rand(1, 133, 2, channels)).requires_grad_()
            beta = torch.rand(1, 133, 2, requires_grad=True)
            initial = torch.randn(1, 2, 128, 128, requires_grad=True)
            inputs = (q, k, v, g, beta, initial)
            gpu = [x.detach().cuda().requires_grad_() for x in inputs]
            actual = chunk_delta_rule(*gpu)
            expected = sequential_delta(*inputs)
            weights = tuple(torch.randn_like(o) for o in expected)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a.cpu(), b, rtol=0.04, atol=0.01)
            for a, b in zip(
                torch.autograd.grad(actual, gpu, tuple(x.cuda() for x in weights)),
                torch.autograd.grad(expected, inputs, weights),
            ):
                torch.testing.assert_close(a.cpu(), b, rtol=0.08, atol=0.04)
        for squared in (False, True):
            with self.subTest(squared=squared, autocast="bf16"):
                reference = FastGroupedMoE(128, 8, 64, 2, router="ste", squared=squared)
                model = copy.deepcopy(reference).cuda()
                model.refresh_expert_weights()
                x = torch.ones(96, 128, requires_grad=True)
                gpu_input = x.detach().cuda().requires_grad_()
                with torch.autocast("cuda", torch.bfloat16):
                    y, _ = model(gpu_input)
                want, _ = reference(x)
                self.assertTrue(torch.isfinite(y).all())
                torch.testing.assert_close(y.cpu().float(), want, atol=0.001, rtol=0.04)
                y.float().sum().backward()
                want.sum().backward()
                self.assertGreater(int((model.used == 0).sum()), 0)
                for p, r in zip((gpu_input, *model.parameters()), (x, *reference.parameters())):
                    self.assertTrue(torch.isfinite(p.grad).all())
                    torch.testing.assert_close(p.grad.cpu(), r.grad, atol=0.10, rtol=0.07)


TMP = None  # Each test owns and removes its TemporaryDirectory in system temp.
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--cpu", action="store_true")
    group.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(min(4, int(os.getenv("OMP_NUM_THREADS", "2"))))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCoreAndBackbones if args.cpu else TestHopperCUDA)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
