"""Fine-tune one backbone on PlantVillage (lab images only) and save its logits.

Model selection uses only the in-domain PlantVillage validation split: no field image
is ever seen during training or checkpoint selection. After training, logits are saved
for every evaluation split so that all metrics can be recomputed without the GPU.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import data, metrics, models, tta
from .classes import NUM_CLASSES

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RunConfig:
    backbone: str = "resnet50"
    aug: str = "base"                 # base | strong | bgswap
    seed: int = 0
    epochs: int = 6
    batch_size: int = 64
    lr: float | None = None           # None -> per-family default below
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    warmup_steps: int = 300
    max_per_class: int | None = None  # subsample PlantVillage train
    lab_eval_max: int | None = None   # subsample lab val/test for speed (field sets always complete)
    amp: bool = False                 # fp16 autocast: NaNs on GTX 16xx for ResNet-50, and not faster there
    workers: int = 6
    out: str = "results"
    extra: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.backbone}__{self.aug}__s{self.seed}"

    def resolved_lr(self) -> float:
        if self.lr is not None:
            return self.lr
        return 1e-3 if models.family(self.backbone) == "cnn" else 2e-4


def _lr_lambda(total: int, warmup: int):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return f


def run(cfg: RunConfig, device: str | None = None) -> dict:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    # cudnn.benchmark picks fp16 conv kernels that return NaN on GTX 16xx GPUs (ResNet-50
    # trained to NaN with it on, cleanly with it off), so keep the default algorithms.
    torch.backends.cudnn.benchmark = False
    out = ROOT / cfg.out
    (out / "logits").mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    loaders = data.loaders(cfg.aug, cfg.batch_size, cfg.workers, cfg.seed, cfg.max_per_class, cfg.lab_eval_max)
    amp = cfg.amp and dev.type == "cuda"
    model = models.build(cfg.backbone, NUM_CLASSES).to(dev).to(memory_format=torch.channels_last)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or n.endswith(".bias") or "pos_embed" in n or "cls_token" in n else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.resolved_lr())
    total = cfg.epochs * len(loaders["train"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(total, min(cfg.warmup_steps, total // 5)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    best = {"acc": -1.0}
    hist = []
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        tl, nb = 0.0, 0
        for x, y in loaders["train"]:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item(); nb += 1
        lv, yv = tta.predict(model, loaders["pv_val"], dev)
        acc = float((lv.argmax(1) == yv).mean() * 100)
        hist.append({"epoch": ep + 1, "train_loss": tl / nb, "pv_val_acc": acc, "elapsed_s": time.time() - t0})
        print(f"[{cfg.name}] epoch {ep + 1}/{cfg.epochs} loss={tl / nb:.4f} pv_val_acc={acc:.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if acc > best["acc"]:
            best = {"acc": acc, "epoch": ep + 1,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    train_s = time.time() - t0
    model.load_state_dict(best["state"])
    torch.save(model.state_dict(), out / "checkpoints" / f"{cfg.name}.pt")

    # evaluate (no adaptation) on every split and keep the logits
    arrays, res = {}, {}
    for split in ("pv_val", "pv_test", "field_dev", "field_test"):
        lg, y = tta.predict(model, loaders[split], dev)
        arrays[f"{split}_logits"] = lg.astype(np.float16)
        arrays[f"{split}_y"] = y.astype(np.int16)
        res[split] = metrics.summarize(lg, y)
    np.savez_compressed(out / "logits" / f"{cfg.name}.npz", **arrays)
    info = {"config": asdict(cfg), "lr": cfg.resolved_lr(), "params": models.n_params(model),
            "best_epoch": best["epoch"], "train_seconds": round(train_s, 1),
            "n_train": len(loaders["train"].dataset), "history": hist, "metrics": res}
    (out / "runs" / f"{cfg.name}.json").write_text(json.dumps(info, indent=1))
    print(f"[{cfg.name}] lab test acc={res['pv_test']['acc']:.2f}  field test acc={res['field_test']['acc']:.2f} "
          f"ECE {res['field_test']['ece']:.1f}", flush=True)
    return info
