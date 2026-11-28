"""CPU mathematical and numerical equivalence tests for PACE MoE acceleration kernels."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pace.kernels import (
    ClusterContiguousVocabHead,
    deterministic_copy_mix,
    grouped_int8_gemm_reference,
    moment_matched_dense_ffn,
    moment_matched_gates,
    quantize_activations_per_row,
    quantize_weights_per_channel,
    routed_int8_squared_relu_ffn,
)
from pace.scaling.configuration_pace_moe import PaceMoEConfig
from pace.scaling.modeling_pace_moe import HierarchicalWordHead


class TestMoEKernels(unittest.TestCase):
    def test_shifted_unsigned_int8_exact_compensation(self) -> None:
        torch.manual_seed(5)
        # Non-negative activations (post-SquaredReLU)
        raw = torch.randn(12, 64)
        x = torch.clamp_min(raw, 0.0).square()
        w = torch.randn(4, 32, 64) * 0.05

        a_q, a_s = quantize_activations_per_row(x, unsigned=True, square_relu=False, use_triton=False)
        w_q, w_s, w_sum = quantize_weights_per_channel(w)

        counts = torch.tensor([3, 3, 3, 3], dtype=torch.int64)
        starts = torch.tensor([0, 3, 6, 9], dtype=torch.int64)
        got = grouped_int8_gemm_reference(a_q, a_s, w_q, w_s, w_sum, counts, starts, unsigned=True)

        # Direct dequantized float reference: x_hat = (a_q + 128) * a_s, w_hat = w_q * w_s
        x_hat = (a_q.float() + 128.0) * a_s
        w_hat = w_q.float() * w_s.unsqueeze(-1)
        expected = torch.cat([x_hat[3 * e : 3 * (e + 1)] @ w_hat[e].T for e in range(4)], dim=0)
        self.assertLess((got - expected).abs().max().item(), 1e-5)

    def test_routed_int8_squared_relu_matches_fp32_moe(self) -> None:
        torch.manual_seed(13)
        tokens, hidden, inter, experts, top_k = 16, 48, 32, 8, 2
        x = torch.randn(tokens, hidden) * 0.5
        up = torch.randn(experts, inter, hidden) * 0.1
        down = torch.randn(experts, hidden, inter) * 0.1
        logits = torch.randn(tokens, experts)
        probs = logits.softmax(dim=-1)
        weights, indices = probs.topk(top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)

        got = routed_int8_squared_relu_ffn(x, up, down, indices, weights)

        # FP32 reference MoE
        ref = torch.zeros_like(x)
        for t in range(tokens):
            for s in range(top_k):
                e = int(indices[t, s].item())
                h = torch.clamp_min(F.linear(x[t], up[e]), 0.0).square()
                ref[t] += weights[t, s] * F.linear(h, down[e])

        rel_err = (got - ref).norm() / ref.norm().clamp_min(1e-6)
        self.assertLess(rel_err.item(), 0.03)

    def test_moment_matched_gates_conserve_0th_and_2nd_moments(self) -> None:
        torch.manual_seed(23)
        for experts, top_k in ((16, 2), (64, 4), (128, 8)):
            probs = torch.randn(5, 11, experts).softmax(dim=-1)
            gates = moment_matched_gates(probs, top_k)

            # Zeroth moment: sum(g) == 1
            m0_err = (gates.sum(dim=-1) - 1.0).abs().max().item()
            self.assertLess(m0_err, 1e-5)

            # Second moment: sum(g^2) == sum(p_topk_norm^2)
            sel = probs.topk(top_k, dim=-1).values
            norm_sel = sel / sel.sum(dim=-1, keepdim=True)
            m2_target = norm_sel.square().sum(dim=-1)
            m2_got = gates.square().sum(dim=-1)
            self.assertLess((m2_got - m2_target).abs().max().item(), 1e-5)

        # End-to-end dense consolidation forward shape & finiteness
        x = torch.randn(2, 6, 32)
        router_w = torch.randn(8, 32) * 0.1
        up_bank = torch.randn(8 * 16, 32) * 0.05
        dn_bank = torch.randn(32, 8 * 16) * 0.05
        out = moment_matched_dense_ffn(x, router_w, up_bank, dn_bank, num_experts=8, top_k=2)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all())

    def test_cluster_contiguous_vocab_and_deterministic_copy(self) -> None:
        torch.manual_seed(31)
        order = torch.randperm(128).tolist()
        cfg = PaceMoEConfig(
            vocab_size=128,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            intermediate_size=16,
            shared_intermediate_size=32,
            depth_key_dim=16,
            ngram_memory_slots=64,
            ngram_memory_dim=8,
            word_cutoffs=[24, 64],
            word_frequency_order=order,
            pointer_key_dim=16,
        )
        ref_head = HierarchicalWordHead(cfg).eval()
        fast_head = ClusterContiguousVocabHead(
            ref_head.root.weight,
            [t.weight for t in ref_head.tails],
            cfg.word_cutoffs,
            ref_head.frequency_order,
        ).eval()

        hidden = torch.randn(2, 10, 32)
        lp_ref = ref_head(hidden)
        lp_fast = fast_head(hidden)
        self.assertLess((lp_ref - lp_fast).abs().max().item(), 1e-5)

        # Deterministic causal prefix copy mixture must normalize to 1.0
        ids = torch.randint(0, 128, (2, 10))
        pos = torch.arange(10)
        raw_attn = torch.randn(2, 10, 10).masked_fill(pos[None, :] > pos[:, None], float("-inf"))
        copy_attn = raw_attn.softmax(dim=-1)
        gen_gate = torch.sigmoid(torch.randn(2, 10))
        mixed = deterministic_copy_mix(lp_fast, ids, copy_attn * (1.0 - gen_gate).unsqueeze(-1), gen_gate.log())
        prob_sum = mixed.exp().sum(dim=-1)
        self.assertLess((prob_sum - 1.0).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
