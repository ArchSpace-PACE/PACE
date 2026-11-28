"""Full-scale PACE-MoE architecture, cortical memory (CEC/AMB), and Muon composite optimizer."""

from pace.scaling.configuration_pace_moe import PaceMoEConfig
from pace.scaling.cortical_memory import (
    CausalActivationMemory,
    CorticalClusteringConfig,
    balanced_cluster_neurons,
    permute_gated_ffn_weights,
)
from pace.scaling.modeling_pace_moe import PaceMoEForCausalLM, PaceMoEOutput
from pace.scaling.muon import MasterMuonAdamW, orthogonalized_update, uses_muon

__all__ = [
    "CausalActivationMemory",
    "CorticalClusteringConfig",
    "MasterMuonAdamW",
    "PaceMoEConfig",
    "PaceMoEForCausalLM",
    "PaceMoEOutput",
    "balanced_cluster_neurons",
    "orthogonalized_update",
    "permute_gated_ffn_weights",
    "uses_muon",
]
