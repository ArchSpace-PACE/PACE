"""FP32-master, matrix-preserving Muon optimizer paired with auxiliary AdamW.

Matrix parameters in attention, routed experts, and shared FFN blocks receive
independent BF16 quintic Newton-Schulz orthogonalized Nesterov updates with
FP32 Frobenius normalization and 0.2 * sqrt(max(rows, cols)) scaling.
Routers, gates, embeddings, vocabulary heads, and 1D parameters use AdamW.
"""

from __future__ import annotations

from collections import defaultdict
import math

import torch


def orthogonalized_update(matrices: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Independent BF16 quintic Newton-Schulz iterations with FP32 Frobenius normalization."""
    if matrices.ndim not in (2, 3) or steps < 1:
        raise ValueError("Muon requires 2D or 3D matrix tensors and steps >= 1.")
    transposed = matrices.shape[-2] > matrices.shape[-1]
    value = matrices.mT if transposed else matrices
    value = value.to(torch.bfloat16)
    inv_norm = (torch.linalg.vector_norm(value.float(), dim=(-2, -1), keepdim=True) + 1e-7).reciprocal()
    value = value * inv_norm.to(value.dtype)
    for _ in range(steps):
        gram = value @ value.mT
        correction = -4.7750 * gram + 2.0315 * (gram @ gram)
        value = 3.4445 * value + correction @ value
    return value.mT if transposed else value


def uses_muon(name: str, parameter: torch.Tensor) -> bool:
    """Return True for 2D backbone attention/expert matrix weights routed to Muon."""
    return (
        parameter.ndim == 2
        and not name.endswith(("_conv.weight",))
        and (".attention." in name or ".ffn.experts." in name or ".ffn.shared." in name)
    )


class MasterMuonAdamW:
    """Composite FP32-master Muon + AdamW optimizer for PACE-MoE pretraining."""

    def __init__(
        self,
        model: torch.nn.Module,
        lr: float,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        *,
        momentum: float = 0.95,
        ns_steps: int = 5,
        muon_lr_scale: float = 1.0,
        matrix_batch: int = 16,
    ) -> None:
        if not (0.0 <= momentum < 1.0) or ns_steps < 1 or muon_lr_scale <= 0.0 or matrix_batch < 1:
            raise ValueError("Invalid Muon hyperparameters.")
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        self.names = [name for name, _ in named]
        self.parameters = [p for _, p in named]
        self.masters = [torch.nn.Parameter(p.detach().float().clone()) for p in self.parameters]
        self.muon_indices = [i for i, (name, p) in enumerate(named) if uses_muon(name, p)]
        muon_set = set(self.muon_indices)

        groups = [
            {"params": [], "weight_decay": weight_decay},
            {"params": [], "weight_decay": 0.0},
        ]
        for i, p in enumerate(self.parameters):
            if i not in muon_set:
                groups[int(p.ndim < 2)]["params"].append(self.masters[i])
        self.optimizer = torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.momentum_beta = float(momentum)
        self.ns_steps = int(ns_steps)
        self.muon_lr_scale = float(muon_lr_scale)
        self.matrix_batch = int(matrix_batch)
        self.momentum: dict[int, torch.Tensor] = {}

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)
        for group in self.optimizer.param_groups:
            group["lr"] = self.lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.parameters:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        self.optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        muon_set = set(self.muon_indices)
        # 1. AdamW step for non-Muon parameters
        for i, (p, m) in enumerate(zip(self.parameters, self.masters)):
            if i not in muon_set:
                m.grad = p.grad.detach().float() if p.grad is not None else None
        self.optimizer.step()
        for i, (p, m) in enumerate(zip(self.parameters, self.masters)):
            if i not in muon_set and p.grad is not None:
                p.copy_(m.to(dtype=p.dtype))

        # 2. Batched Newton-Schulz Muon step for 2D backbone matrices
        by_shape: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i in self.muon_indices:
            if self.parameters[i].grad is not None:
                by_shape[tuple(self.parameters[i].shape)].append(i)

        beta = self.momentum_beta
        step_lr = self.lr * self.muon_lr_scale
        for (rows, cols), idxs in by_shape.items():
            scale = 0.2 * math.sqrt(max(rows, cols))
            for start in range(0, len(idxs), self.matrix_batch):
                chunk = idxs[start : start + self.matrix_batch]
                nesterov_list = []
                for idx in chunk:
                    g = self.parameters[idx].grad.detach().float()
                    buf = self.momentum.get(idx)
                    if buf is None:
                        buf = g.clone()
                    else:
                        buf.mul_(beta).add_(g)
                    self.momentum[idx] = buf
                    nesterov_list.append(g + beta * buf)
                stacked = torch.stack(nesterov_list, dim=0)
                orth = orthogonalized_update(stacked, steps=self.ns_steps).float()
                for pos, idx in enumerate(chunk):
                    master = self.masters[idx]
                    if self.weight_decay > 0.0:
                        master.mul_(1.0 - step_lr * self.weight_decay)
                    master.add_(orth[pos], alpha=-step_lr * scale)
                    self.parameters[idx].copy_(master.to(dtype=self.parameters[idx].dtype))
