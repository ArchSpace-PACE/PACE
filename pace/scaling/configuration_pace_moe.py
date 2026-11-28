"""Configuration for the full-scale brain-inspired PACE-MoE architecture."""

from __future__ import annotations

from math import isfinite
from typing import Any, Sequence


class PaceMoEConfig:
    """Configuration for PACE-MoE (3e17 - 1e19 FLOPs full-scale architecture).

    Combines 64-expert top-4 SquaredReLU MoE, 2/3-gram hashed lexical memory,
    cross-layer shared value memory, 3-tap causal depthwise filtering, head-wise
    attention gating, 64-dim sliced-key DepthAttention, chunk-16 fast-weight
    trajectory memory, and hierarchical + causal context copy output heads.
    """

    model_type = "pace_moe"

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 512,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        num_experts: int = 64,
        num_experts_per_tok: int = 4,
        intermediate_size: int = 256,
        shared_intermediate_size: int = 512,
        max_position_embeddings: int = 8192,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        initializer_range: float = 0.02,
        router_aux_loss_coef: float = 0.01,
        tie_word_embeddings: bool = False,
        attention_output_gate: str = "headwise",
        attnres_block_size: int = 4,
        depth_key_dim: int = 64,
        ngram_memory_slots: int = 262144,
        ngram_memory_dim: int = 64,
        trajectory_interval: int = 3,
        trajectory_chunk_size: int = 16,
        local_attention_window: int = 0,
        global_attention_interval: int = 6,
        word_cutoffs: Sequence[int] = (2048, 8192),
        word_frequency_order: Sequence[int] | None = None,
        pointer_key_dim: int = 64,
        bos_token_id: int | None = None,
        eos_token_id: int = 1,
        pad_token_id: int = 0,
        **kwargs: Any,
    ) -> None:
        if min(
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            intermediate_size,
            max_position_embeddings,
        ) < 1:
            raise ValueError("Model dimensions must be positive integers.")
        if hidden_size % num_attention_heads or num_attention_heads % num_key_value_heads:
            raise ValueError("Head dimension and GQA ratio must divide cleanly.")
        if (hidden_size // num_attention_heads) % 2:
            raise ValueError("RoPE requires an even head_dim.")
        if num_experts > 0 and not (1 <= num_experts_per_tok <= num_experts):
            raise ValueError("num_experts_per_tok must lie in [1, num_experts].")
        if shared_intermediate_size < 0 or router_aux_loss_coef < 0 or not isfinite(router_aux_loss_coef):
            raise ValueError("Shared width and auxiliary loss coefficient must be non-negative.")
        if attention_output_gate not in ("none", "headwise", "elementwise"):
            raise ValueError("attention_output_gate must be none, headwise, or elementwise.")
        if tie_word_embeddings:
            raise ValueError("Hierarchical output head uses independent input/output weights.")
        cutoffs = [int(c) for c in word_cutoffs]
        if not cutoffs or not all(0 < a < b < vocab_size for a, b in zip(cutoffs[:-1], cutoffs[1:])):
            if not (len(cutoffs) == 1 and 0 < cutoffs[0] < vocab_size):
                raise ValueError("word_cutoffs must be strictly increasing within (0, vocab_size).")
        order = list(range(vocab_size)) if word_frequency_order is None else [int(x) for x in word_frequency_order]
        if len(order) != vocab_size or sorted(order) != list(range(vocab_size)):
            raise ValueError("word_frequency_order must be a permutation of [0, vocab_size).")

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.num_experts = int(num_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.intermediate_size = int(intermediate_size)
        self.shared_intermediate_size = int(shared_intermediate_size)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)
        self.initializer_range = float(initializer_range)
        self.router_aux_loss_coef = float(router_aux_loss_coef)
        self.tie_word_embeddings = False
        self.attention_output_gate = attention_output_gate
        self.attnres_block_size = int(attnres_block_size)
        self.depth_key_dim = int(depth_key_dim)
        self.ngram_memory_slots = int(ngram_memory_slots)
        self.ngram_memory_dim = int(ngram_memory_dim)
        self.trajectory_interval = int(trajectory_interval)
        self.trajectory_chunk_size = int(trajectory_chunk_size)
        self.local_attention_window = int(local_attention_window)
        self.global_attention_interval = int(global_attention_interval)
        self.word_cutoffs = cutoffs
        self.word_frequency_order = order
        self.pointer_key_dim = int(pointer_key_dim)
        self.bos_token_id = bos_token_id
        self.eos_token_id = int(eos_token_id)
        self.pad_token_id = int(pad_token_id)
        for k, v in kwargs.items():
            setattr(self, k, v)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "intermediate_size": self.intermediate_size,
            "shared_intermediate_size": self.shared_intermediate_size,
            "max_position_embeddings": self.max_position_embeddings,
            "rope_theta": self.rope_theta,
            "rms_norm_eps": self.rms_norm_eps,
            "initializer_range": self.initializer_range,
            "router_aux_loss_coef": self.router_aux_loss_coef,
            "attention_output_gate": self.attention_output_gate,
            "attnres_block_size": self.attnres_block_size,
            "depth_key_dim": self.depth_key_dim,
            "ngram_memory_slots": self.ngram_memory_slots,
            "ngram_memory_dim": self.ngram_memory_dim,
            "trajectory_interval": self.trajectory_interval,
            "trajectory_chunk_size": self.trajectory_chunk_size,
            "word_cutoffs": self.word_cutoffs,
            "pointer_key_dim": self.pointer_key_dim,
        }
