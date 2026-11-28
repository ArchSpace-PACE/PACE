"""Brain-inspired Cortical Expert Clustering (CEC) and Persistent Activation Memory Bank (AMB).

Implements the two foundational brain-inspired mechanisms introduced in PaceLLM (NeurIPS 2025):
  1. Cortical Expert Clustering (`balanced_cluster_neurons`, `permute_gated_ffn_weights`):
     Partitions FFN neurons into balanced, semantically coherent cortical expert clusters via
     size-constrained cosine clustering while preserving exact FFN function invariance.
  2. Causal Activation Memory Bank (`CausalActivationMemory`):
     Maintains an addressable per-document persistent activation slot bank with four-state
     frequency-aware dynamic updates (reuse, fuse, write, evict) under strict causality.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class CorticalClusteringConfig:
    """Hyperparameters for balanced FFN cortical expert clustering (CEC)."""

    n_experts: int = 64
    max_iter: int = 50
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_experts <= 0:
            raise ValueError("n_experts must be positive.")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive.")


def balanced_cluster_neurons(
    gate_weight: torch.Tensor,
    config: CorticalClusteringConfig | None = None,
) -> torch.Tensor:
    """Group FFN neurons into equal-sized cortical clusters and return the neuron permutation.

    Args:
        gate_weight: `[intermediate_size, hidden_size]` FFN gate/up weight matrix.
        config: Clustering configuration (`n_experts` must divide `intermediate_size`).

    Returns:
        1D `torch.long` permutation tensor reordering neurons into contiguous expert blocks.
    """
    cfg = config or CorticalClusteringConfig()
    if gate_weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [intermediate, hidden], got {tuple(gate_weight.shape)}")
    n_neurons = gate_weight.shape[0]
    if n_neurons % cfg.n_experts != 0:
        raise ValueError(f"intermediate_size={n_neurons} must be divisible by n_experts={cfg.n_experts}")
    cluster_size = n_neurons // cfg.n_experts

    feats = F.normalize(gate_weight.detach().float(), dim=-1)
    gen = torch.Generator(device=feats.device)
    gen.manual_seed(cfg.seed)
    init_idx = torch.randperm(n_neurons, generator=gen, device=feats.device)[: cfg.n_experts]
    centroids = feats[init_idx].clone()

    assignments = torch.zeros(n_neurons, dtype=torch.long, device=feats.device)
    for _ in range(cfg.max_iter):
        sim = feats @ centroids.transpose(0, 1)  # [N, E]
        # Greedy balanced capacity assignment sorted by peak affinity margin
        top2 = sim.topk(min(2, cfg.n_experts), dim=-1).values
        margin = top2[:, 0] - top2[:, 1] if cfg.n_experts > 1 else top2[:, 0]
        order = torch.argsort(margin, descending=True)

        remaining = [cluster_size] * cfg.n_experts
        new_assign = torch.empty_like(assignments)
        sim_cpu = sim.cpu()
        order_list = order.tolist()
        for neuron in order_list:
            prefs = torch.argsort(sim_cpu[neuron], descending=True).tolist()
            for cid in prefs:
                if remaining[cid] > 0:
                    new_assign[neuron] = cid
                    remaining[cid] -= 1
                    break
        if torch.equal(new_assign, assignments):
            break
        assignments = new_assign
        for cid in range(cfg.n_experts):
            members = feats[assignments == cid]
            centroids[cid] = F.normalize(members.mean(dim=0, keepdim=True), dim=-1).squeeze(0)

    # Order neurons contiguously by cluster ID (stable within each cluster)
    return torch.argsort(assignments, stable=True)


def permute_gated_ffn_weights(
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    permutation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply a cortical neuron permutation to a gated FFN while preserving exact output invariance."""
    perm = permutation.to(device=gate_weight.device, dtype=torch.long)
    return (
        gate_weight.index_select(0, perm).contiguous(),
        up_weight.index_select(0, perm).contiguous(),
        down_weight.index_select(1, perm).contiguous(),
    )


class CausalActivationMemory(nn.Module):
    """Addressable Persistent Activation Memory Bank (AMB) with four-state causal dynamics.

    For each chunk of intermediate activations within a document:
      - Retrieves top-k positive-similarity slots from strictly earlier chunks (`sim(q, k_i)`).
      - Updates slots with four-state dynamics controlled by `(theta_high, theta_low)`:
        1. Reuse (`sim >= theta_high`): reinforce frequency counter `f_i`.
        2. Fuse (`theta_low <= sim < theta_high`): exponential moving merge into matched slot.
        3. Write (`sim < theta_low` and free slot exists): allocate new slot.
        4. Evict (`sim < theta_low` and bank full): replace least-used slot.
    """

    def __init__(
        self,
        bank_size: int = 32,
        chunk_size: int = 16,
        retrieve_topk: int = 2,
        theta_high: float = 0.85,
        theta_low: float = 0.45,
        fusion_alpha: float = 0.25,
        blend_weight: float = 0.15,
        freq_decay: float = 0.95,
    ) -> None:
        super().__init__()
        if bank_size < 1 or chunk_size < 1 or retrieve_topk < 1:
            raise ValueError("bank_size, chunk_size, and retrieve_topk must be positive.")
        if not (0.0 <= theta_low <= theta_high <= 1.0):
            raise ValueError("Require 0 <= theta_low <= theta_high <= 1.")
        self.bank_size = int(bank_size)
        self.chunk_size = int(chunk_size)
        self.retrieve_topk = int(min(retrieve_topk, bank_size))
        self.theta_high = float(theta_high)
        self.theta_low = float(theta_low)
        self.fusion_alpha = float(fusion_alpha)
        self.blend_weight = float(blend_weight)
        self.freq_decay = float(freq_decay)
        self.last_stats: dict[str, int] = {}

    def forward(
        self,
        activations: torch.Tensor,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if activations.ndim != 3:
            raise ValueError(f"Expected [batch, seq_len, width], got {tuple(activations.shape)}")
        batch, length, width = activations.shape
        device = activations.device
        if document_ids is None:
            document_ids = torch.zeros((batch, length), dtype=torch.long, device=device)

        keys = torch.zeros((batch, self.bank_size, width), device=device, dtype=torch.float32)
        values = torch.zeros_like(keys)
        usage = torch.zeros((batch, self.bank_size), device=device, dtype=torch.float32)
        valid = torch.zeros((batch, self.bank_size), device=device, dtype=torch.bool)
        segments = torch.full((batch, self.bank_size), -1, device=device, dtype=torch.long)

        reads, reuses, fuses, writes, evicts = 0, 0, 0, 0, 0
        outputs = []
        rows_idx = torch.arange(batch, device=device)[:, None]

        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            cur = activations[:, start:end]
            docs = document_ids[:, start:end]

            # 1. Strictly causal retrieval from prior chunks
            with torch.no_grad():
                cur_norm = F.normalize(cur.detach().float(), dim=-1)
                key_norm = F.normalize(keys, dim=-1)
                sim = cur_norm @ key_norm.transpose(1, 2)  # [B, C, S]
                allowed = valid[:, None, :] & (docs[:, :, None] == segments[:, None, :])
                scores, ids = sim.masked_fill(~allowed, float("-inf")).topk(self.retrieve_topk, dim=-1)
                has_hit = torch.isfinite(scores)
                reads += int(has_hit.any(dim=-1).sum().item())

                safe_scores = torch.where(has_hit, scores, torch.full_like(scores, -1e9))
                weights = F.softmax(safe_scores, dim=-1) * has_hit.float()
                gathered = values[rows_idx[:, :, None], ids]  # [B, C, K, W]
                retrieved = (gathered * weights.unsqueeze(-1)).sum(dim=-2)  # [B, C, W]
                hit_mask = has_hit.any(dim=-1, keepdim=True).to(cur.dtype)

            blended = cur + self.blend_weight * hit_mask * (retrieved.to(cur.dtype) - cur)
            outputs.append(blended)

            # 2. Four-state bank update using chunk summary (available only to subsequent chunks)
            with torch.no_grad():
                usage.mul_(self.freq_decay)
                summary = cur.detach().float().mean(dim=1)  # [B, W]
                summary_norm = F.normalize(summary, dim=-1)
                chunk_doc = docs[:, -1]
                for b in range(batch):
                    doc_b = int(chunk_doc[b].item())
                    same_doc = valid[b] & (segments[b] == doc_b)
                    if same_doc.any():
                        s_vec = F.normalize(keys[b], dim=-1) @ summary_norm[b]
                        s_vec = s_vec.masked_fill(~same_doc, -2.0)
                        best_sim, best_idx = s_vec.max(dim=0)
                        best_val = float(best_sim.item())
                        slot = int(best_idx.item())
                    else:
                        best_val, slot = -2.0, -1

                    if best_val >= self.theta_high and slot >= 0:
                        usage[b, slot] += 1.0
                        reuses += 1
                    elif best_val >= self.theta_low and slot >= 0:
                        a = self.fusion_alpha
                        keys[b, slot] = (1.0 - a) * keys[b, slot] + a * summary[b]
                        values[b, slot] = (1.0 - a) * values[b, slot] + a * summary[b]
                        usage[b, slot] += 1.0
                        fuses += 1
                    else:
                        free = torch.where(~valid[b])[0]
                        if free.numel() > 0:
                            target = int(free[0].item())
                            writes += 1
                        else:
                            target = int(torch.argmin(usage[b]).item())
                            evicts += 1
                        keys[b, target] = summary[b]
                        values[b, target] = summary[b]
                        usage[b, target] = 1.0
                        valid[b, target] = True
                        segments[b, target] = doc_b

        self.last_stats = {
            "reads": reads,
            "reuses": reuses,
            "fuses": fuses,
            "writes": writes,
            "evicts": evicts,
        }
        return torch.cat(outputs, dim=1)
