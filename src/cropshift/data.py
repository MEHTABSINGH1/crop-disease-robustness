"""Datasets, splits and augmentations.

Splits (built once by ``scripts/prepare_data.py`` into data/index/*.csv):
  pv_train / pv_val  PlantVillage official train split, 27 shared classes; 10% of LEAVES held
                     out for validation (all photos of one leaf stay on one side).
  pv_test            PlantVillage official test split (leaf-disjoint from train).
  field_dev          20% of PlantDoc-train, stratified: used ONLY to pick test-time-adaptation
                     hyper-parameters. Never used for training or checkpoint selection.
  field_test         the rest of PlantDoc (official test + remaining 80% of train), exact
                     duplicates removed. Main field metric.
Field rows are stored in one fixed random order so that batch-level methods (BN re-estimation,
TENT) see a realistic mixed stream rather than class-sorted batches.

Augmentations for training on lab images:
  base     random-resized crop (scale 0.5-1) + horizontal flip
  strong   wider crops, flips, RandAugment, colour jitter, blur, random erasing
  bgswap   strong + with p=0.8 the leaf (cut out with PlantVillage's segmentation) is pasted
           at a random scale/position on a random texture (DTD), so the uniform lab
           background stops being a usable cue.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "index"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SPLITS = ("pv_train", "pv_val", "pv_test", "field_dev", "field_test")


def train_tf(aug: str):
    if aug == "base":
        return T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([
        T.RandomResizedCrop(224, scale=(0.2, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandAugment(num_ops=2, magnitude=9),
        T.ColorJitter(0.4, 0.4, 0.4, 0.05),
        T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 2.0))], p=0.3),
        T.ToTensor(), T.Normalize(MEAN, STD), T.RandomErasing(p=0.25)])


def eval_tf():
    return T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


def leaf_mask(seg: Image.Image, thr: int = 18) -> Image.Image:
    """Binary leaf mask from a PlantVillage 'segmented' image (background is black)."""
    a = np.asarray(seg.convert("RGB")).max(axis=2) > thr
    m = Image.fromarray((a * 255).astype(np.uint8))
    return m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1))


def composite(img: Image.Image, mask: Image.Image, bg: Image.Image, rng: random.Random) -> Image.Image:
    """Paste the masked leaf at a random scale and position onto a random crop of bg."""
    W = H = 256
    bw, bh = bg.size
    s = min(bw, bh)
    x0, y0 = rng.randint(0, bw - s), rng.randint(0, bh - s)
    canvas = bg.crop((x0, y0, x0 + s, y0 + s)).resize((W, H)).convert("RGB")
    k = rng.uniform(0.45, 1.0)
    w, h = int(img.width * k * W / img.width), int(img.height * k * H / img.height)
    leaf, m = img.resize((w, h)), mask.resize((w, h))
    canvas.paste(leaf, (rng.randint(0, W - w), rng.randint(0, H - h)), m)
    return canvas


class ImageCsv(Dataset):
    def __init__(self, df: pd.DataFrame, tf, bgswap: bool = False, p_swap: float = 0.8):
        self.paths = [str(ROOT / p) for p in df.path]
        self.y = df.label.to_numpy()
        self.seg = [str(ROOT / p) if isinstance(p, str) else None for p in df.get("seg_path", [None] * len(df))]
        self.tf, self.bgswap, self.p_swap = tf, bgswap, p_swap
        self.bgs = sorted((ROOT / "data" / "processed" / "dtd").glob("*.jpg")) if bgswap else []
        if bgswap and not self.bgs:
            raise FileNotFoundError("no DTD textures; run scripts/prepare_data.py")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.bgswap and self.seg[i] and random.random() < self.p_swap:
            rng = random.Random(random.getrandbits(32))
            mask = leaf_mask(Image.open(self.seg[i]))
            if mask.size != img.size:
                mask = mask.resize(img.size)
            img = composite(img, mask, Image.open(rng.choice(self.bgs)), rng)
        return self.tf(img), int(self.y[i])


def read(split: str) -> pd.DataFrame:
    f = INDEX / f"{split}.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing; run scripts/prepare_data.py")
    return pd.read_csv(f)


def _seed_worker(wid):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)


def subsample(df: pd.DataFrame, n: int | None, seed: int = 0) -> pd.DataFrame:
    """Fixed class-stratified subsample of about n rows (the same rows for every run)."""
    if not n or n >= len(df):
        return df
    k = max(1, n // df.label.nunique())
    return df.sample(frac=1, random_state=seed).groupby("label").head(k).reset_index(drop=True)


def loaders(aug: str, batch_size: int, workers: int, seed: int, max_per_class: int | None = None,
            lab_eval_max: int | None = None) -> dict:
    tr = read("pv_train")
    if max_per_class:
        tr = tr.sample(frac=1, random_state=seed).groupby("label").head(max_per_class).reset_index(drop=True)
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=workers, pin_memory=True, persistent_workers=workers > 0, worker_init_fn=_seed_worker)
    out = {"train": DataLoader(ImageCsv(tr, train_tf(aug), bgswap=aug == "bgswap"), batch_size=batch_size,
                               shuffle=True, drop_last=True, generator=g, **kw)}
    ew = min(workers, 2)   # Windows spawns each worker as a new process: keep eval loaders small
    ekw = dict(num_workers=ew, pin_memory=True, persistent_workers=ew > 0)
    for s in SPLITS[1:]:
        df = subsample(read(s), lab_eval_max) if s.startswith("pv_") else read(s)
        out[s] = DataLoader(ImageCsv(df, eval_tf()), batch_size=128, shuffle=False, **ekw)
    return out


def eval_loader(split: str, batch_size: int = 64, workers: int = 4) -> DataLoader:
    """Fixed-order loader for test-time adaptation (batch size matters for BN/TENT)."""
    return DataLoader(ImageCsv(read(split), eval_tf()), batch_size=batch_size, shuffle=False,
                      num_workers=workers, pin_memory=True)
