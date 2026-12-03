"""Test-time adaptation for every trained checkpoint, on field_dev and field_test.

  python scripts/tta_eval.py                 # all checkpoints in results/checkpoints
  python scripts/tta_eval.py --out results/quick

For each run it stores logits for: none, bn (BatchNorm models only), and TENT at every
learning rate in LRS. The learning rate is chosen later in aggregate.py on field_dev only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cropshift import data, models, tta  # noqa: E402
from cropshift.classes import NUM_CLASSES  # noqa: E402

LRS = (1e-5, 1e-4, 1e-3)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = p.parse_args()
    out = ROOT / a.out
    (out / "tta").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ld = {s: data.eval_loader(s, a.batch) for s in ("field_dev", "field_test")}
    seeds = {f"s{s}" for s in a.seeds}
    for ck in sorted((out / "checkpoints").glob("*.pt")):
        if ck.stem.split("__")[-1] not in seeds:
            continue
        dst = out / "tta" / f"{ck.stem}.npz"
        if dst.exists():
            print(f"[skip] {ck.stem}"); continue
        bb = ck.stem.split("__")[0]
        m = models.build(bb, NUM_CLASSES, pretrained=False)
        m.load_state_dict(torch.load(ck, map_location="cpu"))
        m = m.to(dev)
        arrays = {}

        def go(split, name, method, **kw):
            torch.manual_seed(0)
            lg, y = tta.run(method, m, ld[split], dev, **kw)
            arrays[f"{split}__{name}"] = lg.astype(np.float16)
            arrays[f"{split}__y"] = y.astype(np.int16)
            acc = (lg.argmax(1) == y).mean() * 100
            print(f"{ck.stem:40s} {split:10s} {name:14s} acc={acc:.2f}", flush=True)
            return acc

        base = ["none"] + (["bn"] if tta.has_bn(m) else [])
        for name in base:
            go("field_dev", name, name)
        # TENT learning rate: chosen on field_dev only, then applied once to field_test
        dev_acc = {lr: go("field_dev", f"tent_lr{lr:g}", "tent", lr=lr) for lr in LRS}
        best = max(dev_acc, key=dev_acc.get)
        arrays["tent_lr"] = np.array(best)
        for name in base:
            go("field_test", name, name)
        go("field_test", "tent", "tent", lr=best)
        np.savez_compressed(dst, **arrays)


if __name__ == "__main__":
    main()
