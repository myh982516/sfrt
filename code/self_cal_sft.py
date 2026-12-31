"""Reference-Free, Cross-Stage Self-Calibrated Per-Layer AdamW for SFT.

Zero external reference checkpoints required. Uses a single 1-batch fp32 gradient-norm
probe (G_0) to set the global base LR across convergence stages (T_norm / T_ext), and
each matrix's dimensionless RMS weight scale (rms(W_l) / rms_geo(W))^alpha to
equalize relative update steps across anisotropically contracted layers.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn


@torch.no_grad()
def _matrix_rms(p: torch.Tensor) -> float:
    return float(p.detach().float().pow(2).mean().sqrt().item())


def probe_grad_norm(
    model: nn.Module,
    tx: torch.Tensor,
    ty: torch.Tensor,
    loss_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, float]:
    """Run a single no-step forward+backward probe in fp32 to measure G_0 and RMS(W)."""
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)
    if loss_fn is not None:
        loss = loss_fn(model, tx, ty)
    else:
        _, loss = model(tx, ty)
    loss.backward()

    gn_sq = 0.0
    rms_vals = []
    for p in model.parameters():
        if p.grad is not None:
            gn_sq += float(p.grad.detach().float().pow(2).sum().item())
        if p.ndim >= 2:
            rms_vals.append(_matrix_rms(p))
    model.zero_grad(set_to_none=True)
    model.train(was_training)

    gn_all = math.sqrt(max(gn_sq, 1e-12))
    rms_geo = math.exp(sum(math.log(max(r, 1e-12)) for r in rms_vals) / max(1, len(rms_vals)))
    return {"grad_norm": gn_all, "rms_geo": rms_geo, "probe_loss": float(loss.detach().item())}


def build_self_calibrated_adamw(
    model: nn.Module,
    tx: torch.Tensor,
    ty: torch.Tensor,
    c_0: float = 10.0 ** (-3.1207),
    beta: float = 0.9431,
    alpha: float = 0.70,
    wd: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    min_lr: float = 1e-5,
    max_lr: float = 1e-3,
    loss_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.optim.AdamW, float, dict[str, float]]:
    """Build AdamW with reference-free G_0 base LR and per-layer RMS scaling."""
    stats = probe_grad_norm(model, tx, ty, loss_fn=loss_fn)
    base_lr = c_0 * (stats["grad_norm"] ** (-beta))
    base_lr = max(min_lr, min(max_lr, base_lr))
    rms_geo = stats["rms_geo"]

    groups = []
    scales = []
    for p in model.parameters():
        if p.ndim >= 2:
            scale = (_matrix_rms(p) / max(rms_geo, 1e-12)) ** alpha
            scales.append(scale)
            groups.append({"params": [p], "weight_decay": wd, "lr_scale": scale})
        else:
            groups.append({"params": [p], "weight_decay": 0.0, "lr_scale": 1.0})

    opt = torch.optim.AdamW(groups, lr=base_lr, betas=betas, eps=eps)
    stats["base_lr"] = base_lr
    stats["min_layer_scale"] = min(scales) if scales else 1.0
    stats["max_layer_scale"] = max(scales) if scales else 1.0
    return opt, base_lr, stats
