"""Accuracy, macro-F1, calibration (ECE, NLL) and bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error with equal-width confidence bins (Guo et al. 2017)."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(err)


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling: the T minimising NLL (grid + refinement; no torch needed)."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 200))
    best = min(grid, key=lambda T: nll(softmax(logits, T), y))
    fine = np.linspace(best * 0.9, best * 1.1, 41)
    return float(min(fine, key=lambda T: nll(softmax(logits, T), y)))


def summarize(logits: np.ndarray, y: np.ndarray, T: float = 1.0) -> dict:
    p = softmax(logits, T)
    pred = p.argmax(1)
    return {"acc": float((pred == y).mean() * 100),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=np.unique(y)) * 100),
            "ece": float(ece(p, y) * 100),
            "nll": nll(p, y),
            "mean_conf": float(p.max(1).mean() * 100),
            "n": int(len(y))}


def bootstrap_ci(correct: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of accuracy (%) by resampling images."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(1) * 100
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))
