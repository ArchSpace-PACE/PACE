"""Unified backbone registry supporting Dense (InternLM3, Qwen3.5-0.8B) and MoE (Intern-S1-Pro, GLM-5.3-Flash, Qwen3.8-Flash-Next) architectures."""
from pace.backbones.registry import PaceBackboneModel

__all__ = ["PaceBackboneModel"]
