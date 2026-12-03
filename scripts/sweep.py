"""Train every (backbone, augmentation, seed) in a config; finished runs are skipped.

  python scripts/sweep.py configs/main.yaml
  python scripts/sweep.py configs/smoke.yaml
"""
from __future__ import annotations

import itertools
import sys
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cropshift.train import RunConfig, run  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    common = {k: v for k, v in cfg.items() if k not in ("backbones", "augs", "seeds")}
    grid = list(itertools.product(cfg["seeds"], cfg["augs"], cfg["backbones"]))
    for i, (seed, aug, bb) in enumerate(grid, 1):
        rc = RunConfig(backbone=bb, aug=aug, seed=seed, **common)
        if (ROOT / rc.out / "runs" / f"{rc.name}.json").exists():
            print(f"[skip {i}/{len(grid)}] {rc.name}", flush=True); continue
        print(f"[run {i}/{len(grid)}] {rc.name}", flush=True)
        try:
            run(rc)
        except Exception:  # keep the sweep going; the failure is logged
            traceback.print_exc()


if __name__ == "__main__":
    main()
