"""Test-time adaptation on the unlabelled field stream.

* ``none``     the source model as trained.
* ``bn``       BatchNorm re-estimation: normalise with the statistics of each test batch
               (Schneider et al. 2020). Only for models with BatchNorm (ResNet-50, EfficientNet).
* ``tent``     TENT (Wang et al. 2021): one online pass that updates only the affine
               parameters of the normalisation layers (BatchNorm or LayerNorm) to minimise
               prediction entropy. Predictions are taken from the forward pass that is
               adapted on, so every image is predicted exactly once, before it is used.

The test stream is presented in a fixed shuffled order (not sorted by class).
No labels are used anywhere in this module.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn


def norm_layers(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm))]


def has_bn(model: nn.Module) -> bool:
    return any(isinstance(m, nn.BatchNorm2d) for m in model.modules())


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out, ys = [], []
    for x, y in loader:   # fp32: fp16 kernels return NaN for ResNet-50 on GTX 16xx GPUs
        out.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def _use_batch_stats(model: nn.Module):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.train()
            m.track_running_stats = False
            m.running_mean, m.running_var = None, None


@torch.no_grad()
def bn_adapt(model: nn.Module, loader, device):
    m = copy.deepcopy(model).eval()
    _use_batch_stats(m)
    out, ys = [], []
    for x, y in loader:
        out.append(m(x.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def tent(model: nn.Module, loader, device, lr: float = 1e-4, steps: int = 1):
    m = copy.deepcopy(model).eval()
    _use_batch_stats(m)
    m.requires_grad_(False)
    params = []
    for layer in norm_layers(m):
        for p in (layer.weight, layer.bias):
            if p is not None:
                p.requires_grad_(True); params.append(p)
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    out, ys = [], []
    for x, y in loader:
        x = x.to(device)
        for step in range(steps):
            logits = m(x).float()           # fp32: entropy gradients are small
            if step == 0:
                out.append(logits.detach().cpu())
            p = logits.softmax(1)
            loss = -(p * logits.log_softmax(1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def run(method: str, model: nn.Module, loader, device, **kw):
    if method == "none":
        return predict(model, loader, device)
    if method == "bn":
        return bn_adapt(model, loader, device)
    if method == "tent":
        return tent(model, loader, device, **kw)
    raise ValueError(method)
