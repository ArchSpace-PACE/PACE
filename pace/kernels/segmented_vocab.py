"""Cluster-contiguous hierarchical vocabulary projection and deterministic causal prefix copy mixture.

Merges tail-cluster vocabulary projections into a single contiguous GEMM in token-ID order while
preserving exact per-cluster log-softmax normalization, then mixes the generative vocabulary
distribution with deterministic causal prefix copy probabilities in log-probability space.
"""

from __future__ import annotations

import importlib.util
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

_HAS_TRITON = importlib.util.find_spec("triton") is not None

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _normalize_cluster_kernel(
        X, POSITIONS, MAXIMUM, LOGSUM,
        TOTAL: tl.constexpr, WIDTH: tl.constexpr, START: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        pos = tl.load(POSITIONS + START + col, col < WIDTH, 0)
        val = tl.load(X + row * TOTAL + pos, col < WIDTH, float("-inf")).to(tl.float32)
        largest = tl.max(val, 0)
        total = tl.sum(tl.exp(val - largest), 0)
        tl.store(MAXIMUM + row, largest)
        tl.store(LOGSUM + row, tl.log(total))


def deterministic_copy_mix(
    vocab_log_probs: torch.Tensor,
    input_ids: torch.Tensor,
    copy_weights: torch.Tensor,
    log_gen_prob: torch.Tensor,
) -> torch.Tensor:
    """Deterministically scatter-add causal prefix copy probabilities and log-sum-exp mix.

    Args:
        vocab_log_probs: `[batch, seq_len, vocab_size]` log P_gen(w | h_t).
        input_ids: `[batch, seq_len]` token IDs in the visible prefix.
        copy_weights: `[batch, seq_len, seq_len]` strictly lower-triangular copy mass p_copy(t, j).
        log_gen_prob: `[batch, seq_len]` log P(generate | h_t).

    Returns:
        Full vocabulary log-probabilities `[batch, seq_len, vocab_size]` summing to 1 in prob space.
    """
    copied = torch.zeros_like(vocab_log_probs, dtype=torch.float32)
    copied.scatter_add_(-1, input_ids[:, None, :].expand_as(copy_weights), copy_weights.float())
    positive = copied > 0.0
    safe_copy = torch.where(positive, copied, torch.ones_like(copied))
    log_copy = torch.where(positive, safe_copy.log(), torch.full_like(copied, float("-inf")))
    log_gen = vocab_log_probs.float() + log_gen_prob.float().unsqueeze(-1)
    peak = torch.maximum(log_gen, log_copy)
    return peak + torch.log(torch.exp(log_gen - peak) + torch.exp(log_copy - peak))


class ClusterContiguousVocabHead(nn.Module):
    """Single-GEMM cluster-contiguous inference wrapper for HierarchicalWordHead.

    Stacks all tail-cluster weights into one contiguous matrix sorted by token ID so full-vocabulary
    inference executes a single dense GEMM followed by exact per-cluster normalization.
    """

    def __init__(
        self,
        root_weight: torch.Tensor,
        tail_weights: Sequence[torch.Tensor],
        cutoffs: Sequence[int],
        frequency_order: torch.Tensor,
    ) -> None:
        super().__init__()
        self.vocab_size = int(frequency_order.numel())
        self.shortlist = int(cutoffs[0])
        self.cutoffs = [int(c) for c in cutoffs]
        if self.cutoffs[-1] != self.vocab_size:
            self.cutoffs.append(self.vocab_size)

        self.register_buffer("root_weight", root_weight.detach().contiguous())
        tail_tokens = frequency_order[self.shortlist :]
        sort_idx = torch.argsort(tail_tokens, stable=True)
        sorted_tokens = tail_tokens.index_select(0, sort_idx)
        merged_bank = torch.cat([w.detach() for w in tail_weights], dim=0).index_select(0, sort_idx).contiguous()
        self.register_buffer("merged_tail_bank", merged_bank)

        token_to_pos = torch.zeros(self.vocab_size, dtype=torch.long, device=frequency_order.device)
        token_to_pos[sorted_tokens] = torch.arange(sorted_tokens.numel(), dtype=torch.long, device=frequency_order.device)
        self.register_buffer("shortlist_tokens", frequency_order[: self.shortlist].long().contiguous())

        cluster_pos: list[torch.Tensor] = []
        cluster_tok: list[torch.Tensor] = []
        for start, stop in zip(self.cutoffs[:-1], self.cutoffs[1:]):
            ids = frequency_order[start:stop].long()
            cluster_tok.append(ids)
            cluster_pos.append(token_to_pos[ids])
        self._cluster_tokens = cluster_tok
        self._cluster_positions = cluster_pos

    @torch.no_grad()
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden.shape[:-1]
        flat = hidden.reshape(-1, hidden.shape[-1])
        root_lp = F.log_softmax(F.linear(flat.float(), self.root_weight.float()), dim=-1)
        tail_raw = F.linear(flat, self.merged_tail_bank.to(flat.dtype)).float()

        out = torch.empty((flat.shape[0], self.vocab_size), device=flat.device, dtype=torch.float32)
        out[:, self.shortlist_tokens] = root_lp[:, : self.shortlist]
        for idx, (toks, pos) in enumerate(zip(self._cluster_tokens, self._cluster_positions)):
            cluster_logits = tail_raw.index_select(-1, pos.to(flat.device))
            cond_lp = F.log_softmax(cluster_logits, dim=-1)
            out[:, toks.to(flat.device)] = cond_lp + root_lp[:, self.shortlist + idx : self.shortlist + idx + 1]
        return out.reshape(*orig_shape, self.vocab_size)
