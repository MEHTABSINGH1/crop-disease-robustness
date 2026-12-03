"""Unit tests that run without any dataset download."""
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cropshift import metrics, tta  # noqa: E402
from cropshift.classes import CLASSES, NUM_CLASSES, PD_TO_IDX, PV_TO_IDX  # noqa: E402
from cropshift.data import composite, leaf_mask  # noqa: E402


def test_class_mapping_is_one_to_one():
    assert NUM_CLASSES == 27
    assert len(PV_TO_IDX) == len(PD_TO_IDX) == 27
    assert len({c[0] for c in CLASSES}) == 27


def test_ece_zero_for_perfectly_calibrated_and_large_for_overconfident():
    rng = np.random.default_rng(0)
    n = 20000
    conf = rng.uniform(0.5, 1.0, n)
    y = np.zeros(n, dtype=int)
    correct = rng.uniform(size=n) < conf
    probs = np.stack([np.where(correct, conf, 1 - conf), np.where(correct, 1 - conf, conf)], 1)
    assert metrics.ece(probs, y) < 0.02
    over = np.tile([[0.99, 0.01]], (n, 1))
    y2 = (rng.uniform(size=n) < 0.4).astype(int)  # only 60% correct
    assert metrics.ece(over, y2) > 0.35


def test_temperature_scaling_recovers_temperature():
    rng = np.random.default_rng(1)
    true = rng.normal(size=(5000, 5)) * 3
    y = np.array([rng.choice(5, p=metrics.softmax(t[None])[0]) for t in true])
    T = metrics.fit_temperature(true * 2.5, y)   # logits inflated by 2.5x
    assert abs(T - 2.5) < 0.25


def test_bootstrap_ci_contains_mean():
    c = (np.arange(1000) % 4 != 0).astype(float)   # 75% accuracy
    lo, hi = metrics.bootstrap_ci(c)
    assert lo < 75 < hi and hi - lo < 7


def test_leaf_mask_and_composite():
    seg = Image.new("RGB", (256, 256))
    seg.paste((40, 160, 40), (64, 64, 192, 192))      # green square on black
    m = leaf_mask(seg)
    a = np.asarray(m) > 127
    assert 0.2 < a.mean() < 0.3
    bg = Image.new("RGB", (300, 400), (200, 0, 0))
    out = composite(Image.new("RGB", (256, 256), (0, 200, 0)), m, bg, random.Random(0))
    arr = np.asarray(out)
    assert out.size == (256, 256)
    assert (arr[..., 0] > 150).mean() > 0.5            # mostly red background
    assert (arr[..., 1] > 150).mean() > 0.02           # some leaf pixels pasted


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        return self.fc(self.bn(self.conv(x)).mean((2, 3)))


def _loader(n=64, bs=16):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 3, 8, 8, generator=g) * 3 + 2      # shifted inputs
    y = torch.randint(0, 4, (n,), generator=g)
    return [(x[i:i + bs], y[i:i + bs]) for i in range(0, n, bs)]


def test_tent_only_changes_norm_affine_and_keeps_source_model():
    torch.manual_seed(0)
    m = Tiny().eval()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    dev = torch.device("cpu")
    lg, y = tta.tent(m, _loader(), dev, lr=1e-2)
    assert lg.shape == (64, 4) and y.shape == (64,)
    for k, v in m.state_dict().items():                  # source model untouched (deep copy)
        assert torch.equal(v, before[k]), k


def test_bn_adapt_differs_from_source_under_shift():
    torch.manual_seed(0)
    m = Tiny()
    with torch.no_grad():
        m.bn.running_mean.zero_(); m.bn.running_var.fill_(1.0)
    dev = torch.device("cpu")
    a, _ = tta.predict(m, _loader(), dev)
    b, _ = tta.bn_adapt(m, _loader(), dev)
    assert not np.allclose(a, b)
    assert tta.has_bn(m)
