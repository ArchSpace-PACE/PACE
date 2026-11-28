"""CPU unit tests for full-scale PACE-MoE, cortical memory (CEC/AMB), and Muon optimizer."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pace.scaling import (
    CausalActivationMemory,
    CorticalClusteringConfig,
    MasterMuonAdamW,
    PaceMoEConfig,
    PaceMoEForCausalLM,
    balanced_cluster_neurons,
    orthogonalized_update,
    permute_gated_ffn_weights,
)


def _mini_moe_config() -> PaceMoEConfig:
    return PaceMoEConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        intermediate_size=32,
        shared_intermediate_size=64,
        max_position_embeddings=128,
        depth_key_dim=16,
        ngram_memory_slots=256,
        ngram_memory_dim=16,
        trajectory_interval=3,
        trajectory_chunk_size=8,
        word_cutoffs=[32, 64],
        pointer_key_dim=16,
    )


class TestScalingMoE(unittest.TestCase):
    def test_scaling_configs_valid(self) -> None:
        cfg_dir = ROOT / "configs" / "scaling_moe"
        files = sorted(cfg_dir.glob("flops_*.json"))
        self.assertEqual(len(files), 4)
        for path in files:
            data = json.loads(path.read_text())
            m = data["model"]
            cfg = PaceMoEConfig(**m)
            self.assertEqual(cfg.num_experts, 64)
            self.assertEqual(cfg.num_experts_per_tok, 4)
            self.assertEqual(cfg.depth_key_dim, 64)

    def test_pace_moe_forward_backward_and_causality(self) -> None:
        torch.manual_seed(7)
        cfg = _mini_moe_config()
        model = PaceMoEForCausalLM(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 24))
        out1 = model(ids).logits

        # Perturb future suffix [16:] -> prefix logits [:16] must remain invariant (strict causality)
        ids_mod = ids.clone()
        ids_mod[:, 16:] = (ids_mod[:, 16:] + 1) % cfg.vocab_size
        out2 = model(ids_mod).logits
        self.assertLess((out1[:, :16] - out2[:, :16]).abs().max().item(), 1e-5)

        # Selected NLL must match full cross-entropy on valid labels
        model.train()
        out_h = model(ids, return_hidden=True)
        nll_sel = model.selected_nll(out_h.hidden_states[:, :-1], ids[:, :-1], ids[:, 1:])
        out_full = model(ids)
        nll_full = F.cross_entropy(
            out_full.logits[:, :-1].reshape(-1, cfg.vocab_size),
            ids[:, 1:].reshape(-1),
            reduction="sum",
        )
        self.assertLess((nll_sel - nll_full).abs().item(), 1e-3)

        # Accounting & Muon optimizer step
        acc = model.parameter_accounting()
        self.assertGreater(acc["total_parameters"], acc["non_vocabulary_total"])
        self.assertLess(acc["non_vocabulary_active"], acc["non_vocabulary_total"])

        opt = MasterMuonAdamW(model, lr=1e-3)
        loss = model(ids, labels=ids).loss
        loss.backward()
        before = model.layers[0].attention.q.weight.detach().clone()
        opt.step()
        opt.zero_grad()
        after = model.layers[0].attention.q.weight.detach()
        self.assertGreater((after - before).abs().max().item(), 0.0)

    def test_orthogonalized_update_conditioning(self) -> None:
        torch.manual_seed(3)
        mat = torch.randn(4, 16, 32)
        orth = orthogonalized_update(mat, steps=5).float()
        self.assertEqual(orth.shape, mat.shape)
        self.assertTrue(torch.isfinite(orth).all())

    def test_cortical_expert_clustering_invariance(self) -> None:
        torch.manual_seed(11)
        hidden, inter = 32, 64
        gate = torch.randn(inter, hidden)
        up = torch.randn(inter, hidden)
        down = torch.randn(hidden, inter)
        x = torch.randn(3, 10, hidden)

        ref = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
        perm = balanced_cluster_neurons(gate, CorticalClusteringConfig(n_experts=8, max_iter=20, seed=0))
        self.assertEqual(sorted(perm.tolist()), list(range(inter)))

        g_p, u_p, d_p = permute_gated_ffn_weights(gate, up, down, perm)
        out = F.linear(F.silu(F.linear(x, g_p)) * F.linear(x, u_p), d_p)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=5e-4)

    def test_causal_activation_memory_four_state_and_causality(self) -> None:
        torch.manual_seed(19)
        amb = CausalActivationMemory(bank_size=4, chunk_size=4, retrieve_topk=2, theta_high=0.95, theta_low=0.5)
        acts = torch.randn(2, 20, 16)
        docs = torch.zeros((2, 20), dtype=torch.long)
        y1 = amb(acts, docs)
        self.assertEqual(y1.shape, acts.shape)
        self.assertGreater(amb.last_stats["writes"], 0)
        self.assertGreater(amb.last_stats["reads"], 0)

        # Future chunk modification cannot alter earlier outputs
        acts_mod = acts.clone()
        acts_mod[:, 12:] = torch.randn_like(acts_mod[:, 12:]) * 5.0
        y2 = amb(acts_mod, docs)
        self.assertLess((y1[:, :12] - y2[:, :12]).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
