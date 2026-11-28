"""Hardware-aware MoE acceleration kernels (Hopper INT8 experts, moment densification, segmented vocab)."""

from pace.kernels.int8_experts import (
    grouped_int8_gemm_reference,
    quantize_activations_per_row,
    quantize_weights_per_channel,
    routed_int8_squared_relu_ffn,
)
from pace.kernels.moment_densify import (
    moment_matched_dense_ffn,
    moment_matched_gates,
)
from pace.kernels.segmented_vocab import (
    ClusterContiguousVocabHead,
    deterministic_copy_mix,
)

__all__ = [
    "ClusterContiguousVocabHead",
    "deterministic_copy_mix",
    "grouped_int8_gemm_reference",
    "moment_matched_dense_ffn",
    "moment_matched_gates",
    "quantize_activations_per_row",
    "quantize_weights_per_channel",
    "routed_int8_squared_relu_ffn",
]
