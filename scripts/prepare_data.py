"""Build the split index files (data/index/*.csv) and the resized image caches.

  python scripts/prepare_data.py

Checks performed (counts are written to data/index/report.json and printed):
* PlantVillage: only the 27 classes shared with PlantDoc; official leaf-disjoint train/test
  split; validation = 10% of the LEAVES of each class in the train split (leaf-map.json),
  so no physical leaf appears in both train and validation. Each colour image is paired
  with its segmented version by image ID (for the background-swap augmentation).
* PlantDoc: unreadable / tiny files dropped; near-duplicates (same 16x16 grey thumbnail)
  removed inside PlantDoc AND against every PlantVillage image, so no field test image
  is a copy of a lab training image (PlantDoc was collected from the web).
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cropshift.classes import PD_TO_IDX, PV_TO_IDX  # noqa: E402

RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
INDEX = ROOT / "data" / "index"
rel = lambda p: Path(p).resolve().relative_to(ROOT).as_posix()  # noqa: E731


def image_id(fname: str) -> str:
    stem = fname.rsplit(".", 1)[0]
    stem = stem.split("___", 1)[1] if "___" in stem else stem
    return stem.replace("_final_masked", "").lower()


def thumb_hash(path) -> str | None:
    try:
        with Image.open(path) as im:
            im = im.convert("L").resize((16, 16), Image.BILINEAR)
            a = np.asarray(im, dtype=np.float32)
    except Exception:
        return None
    a = (a - a.mean()) / (a.std() + 1e-6)
    q = np.clip(np.round(a * 2), -4, 4).astype(np.int8)
    return hashlib.md5(q.tobytes()).hexdigest()


def plantvillage(rep: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pv = RAW / "plantvillage"
    leafmap = json.loads((pv / "leaf_grouping" / "leaf-map.json").read_text())
    seg = {}
    for f in (pv / "segmented").rglob("*.jpg"):
        seg[(f.parent.name, image_id(f.name))] = f
    rows = {}
    for split in ("train", "test"):
        r = []
        for line in (pv / "splits" / f"color_{split}.txt").read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("/")
            cls, fname = parts[-2], parts[-1]
            if cls not in PV_TO_IDX:
                continue
            path = pv / "color" / cls / fname
            if not path.exists():
                continue
            iid = image_id(fname)
            leaf = leafmap.get(iid, [None])[0] or f"{cls}:::img:{iid}"
            s = seg.get((cls, iid))
            r.append({"path": rel(path), "label": PV_TO_IDX[cls], "leaf": leaf,
                      "seg_path": rel(s) if s else None})
        rows[split] = pd.DataFrame(r)
    tr, te = rows["train"], rows["test"]
    # The official split is not perfectly leaf-disjoint: drop test images whose leaf also
    # occurs in the training split, so the lab test measures generalisation to new leaves.
    shared = te.leaf.isin(set(tr.leaf))
    rep_shared = {"official_test": len(te), "test_dropped_shared_leaf": int(shared.sum())}
    te = te[~shared].reset_index(drop=True)
    # leaf-disjoint validation split from the training split
    rng = np.random.default_rng(0)
    val_leaves = set()
    for _, d in tr.groupby("label"):
        leaves = d.leaf.unique().copy()
        rng.shuffle(leaves)
        val_leaves.update(leaves[: max(1, int(round(0.1 * len(leaves))))])
    va = tr[tr.leaf.isin(val_leaves)].reset_index(drop=True)
    tr = tr[~tr.leaf.isin(val_leaves)].reset_index(drop=True)
    assert not set(tr.leaf) & set(va.leaf)
    rep["pv"] = {**rep_shared, "train": len(tr), "val": len(va), "test": len(te),
                 "train_with_segmentation": int(tr.seg_path.notna().sum()),
                 "leaves_train": int(tr.leaf.nunique()), "leaves_val": int(va.leaf.nunique()),
                 "leaf_overlap_train_test": int(len(set(tr.leaf) & set(te.leaf)))}
    return tr, va, te


def plantdoc(rep: dict, pv_hashes: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    pd_root = RAW / "plantdoc"
    out = PROC / "plantdoc"
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for split in ("test", "train"):          # test first: on duplicates, the official test copy is kept
        for f in sorted((pd_root / split).rglob("*")):
            if f.is_file() and f.parent.name in PD_TO_IDX:
                items.append((split, f))
    stats = Counter({"unreadable": 0, "duplicate_of_plantvillage": 0, "duplicate_within_plantdoc": 0})

    def load(it):
        split, f = it
        try:
            with Image.open(f) as im:
                im = im.convert("RGB")
                if min(im.size) < 32:
                    return None
                if min(im.size) > 256:
                    k = 256 / min(im.size)
                    im = im.resize((round(im.width * k), round(im.height * k)), Image.BICUBIC)
                buf = io.BytesIO(); im.save(buf, "JPEG", quality=95)
                return split, f, buf.getvalue()
        except Exception:
            return None

    with ThreadPoolExecutor(8) as ex:
        loaded = list(ex.map(load, items))
    seen, rows = set(), []
    for it, res in zip(items, loaded):
        if res is None:
            stats["unreadable"] += 1; continue
        split, f, jpg = res
        dst = out / f"{split}_{len(rows):05d}.jpg"
        dst.write_bytes(jpg)
        h = thumb_hash(dst)
        if h in pv_hashes:
            stats["duplicate_of_plantvillage"] += 1; dst.unlink(); continue
        if h in seen:
            stats["duplicate_within_plantdoc"] += 1; dst.unlink(); continue
        seen.add(h)
        rows.append({"path": rel(dst), "label": PD_TO_IDX[f.parent.name], "source": split, "orig": f.name})
    df = pd.DataFrame(rows)
    # field_dev: 20% of PlantDoc-train per class; field_test: everything else
    rng = np.random.default_rng(0)
    dev_idx = []
    for _, d in df[df.source == "train"].groupby("label"):
        idx = d.index.to_numpy().copy(); rng.shuffle(idx)
        dev_idx += list(idx[: int(round(0.2 * len(idx)))])
    dev = df.loc[dev_idx]
    test = df.drop(index=dev_idx)
    # one fixed mixed order for streaming test-time adaptation
    dev = dev.sample(frac=1, random_state=0).reset_index(drop=True)
    test = test.sample(frac=1, random_state=0).reset_index(drop=True)
    rep["plantdoc"] = {"files": len(items), **stats, "kept": len(df), "field_dev": len(dev),
                       "field_test": len(test), "field_test_from_official_test": int((test.source == "test").sum())}
    return dev, test


def dtd(rep: dict):
    out = PROC / "dtd"
    if out.exists() and len(list(out.glob("*.jpg"))) > 1000:
        rep["dtd_textures"] = len(list(out.glob("*.jpg"))); return
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for pq in sorted((RAW / "dtd").rglob("*.parquet")):
        df = pd.read_parquet(pq)
        col = next(c for c in df.columns if "image" in c.lower())
        for v in df[col]:
            b = v["bytes"] if isinstance(v, dict) else v
            im = Image.open(io.BytesIO(b)).convert("RGB")
            k = 256 / min(im.size)
            im = im.resize((max(256, round(im.width * k)), max(256, round(im.height * k))), Image.BICUBIC)
            im.save(out / f"{n:05d}.jpg", quality=92); n += 1
    rep["dtd_textures"] = n


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    INDEX.mkdir(parents=True, exist_ok=True)
    rep = {}
    tr, va, te = plantvillage(rep)
    print("PlantVillage:", rep["pv"], flush=True)
    allpv = pd.concat([tr, va, te]).path.tolist()
    with ThreadPoolExecutor(8) as ex:
        pv_hashes = {h for h in ex.map(lambda p: thumb_hash(ROOT / p), allpv) if h}
    dev, test = plantdoc(rep, pv_hashes)
    print("PlantDoc:", rep["plantdoc"], flush=True)
    dtd(rep)
    print("DTD textures:", rep["dtd_textures"], flush=True)
    for name, df in [("pv_train", tr), ("pv_val", va), ("pv_test", te), ("field_dev", dev), ("field_test", test)]:
        df.to_csv(INDEX / f"{name}.csv", index=False)
    rep["class_counts"] = {n: {int(k): int(v) for k, v in df.label.value_counts().sort_index().items()}
                           for n, df in [("pv_train", tr), ("field_test", test), ("field_dev", dev)]}
    (INDEX / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
