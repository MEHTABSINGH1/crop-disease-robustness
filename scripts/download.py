"""Download the raw datasets into data/raw/ (about 3.5 GB in total).

  python scripts/download.py            # PlantVillage + PlantDoc + DTD textures
  python scripts/download.py plantdoc   # just one of them

* PlantVillage (Mohanty et al. 2016, CC BY-SA 3.0): Hugging Face mohanty/PlantVillage,
  data.zip with color/ and segmented/ images plus the official leaf-grouped 80/20 splits.
* PlantDoc (Singh et al. 2020, CC BY 4.0): github.com/pratikkayal/PlantDoc-Dataset,
  field images collected from the web, train/ and test/ folders, 27 classes.
* DTD (Cimpoi et al. 2014): describable textures, used only as random backgrounds
  for the background-swap augmentation (never as labelled data).
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def plantvillage():
    out = RAW / "plantvillage"
    if (out / "color").exists() and (out / "segmented").exists():
        print("plantvillage: already extracted"); return
    out.mkdir(parents=True, exist_ok=True)
    for f in ["splits/color_train.txt", "splits/color_test.txt",
              "splits/segmented_train.txt", "splits/segmented_test.txt", "leaf_grouping/leaf-map.json"]:
        hf_hub_download("mohanty/PlantVillage", f, repo_type="dataset", local_dir=out)
    z = hf_hub_download("mohanty/PlantVillage", "data.zip", repo_type="dataset", local_dir=out)
    print("plantvillage: extracting", z, flush=True)
    with zipfile.ZipFile(z) as zf:
        members = [m for m in zf.namelist() if "/grayscale/" not in m and not m.startswith("__MACOSX")]
        zf.extractall(out / "_unzipped", members)
    # normalise layout to data/raw/plantvillage/{color,segmented}/<class>/<file>
    for kind in ("color", "segmented"):
        src = next((out / "_unzipped").rglob(kind), None)
        if src is None or not src.is_dir():
            sys.exit(f"could not find {kind}/ in data.zip; inspect {out / '_unzipped'}")
        shutil.move(str(src), str(out / kind))
    shutil.rmtree(out / "_unzipped", ignore_errors=True)
    Path(z).unlink()
    print("plantvillage: done")


def plantdoc():
    out = RAW / "plantdoc"
    if (out / "test").exists():
        print("plantdoc: already cloned"); return
    # Some file names contain '?' (invalid on Windows), so a normal checkout fails. Clone
    # without checkout, export the tree as a zip and extract it with sanitised names.
    tmp = RAW / "_plantdoc_git"
    if not (tmp / "HEAD").exists():
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "--bare", "--depth", "1",
                        "https://github.com/pratikkayal/PlantDoc-Dataset", str(tmp)], check=True)
    zpath = RAW / "_plantdoc.zip"
    if not zpath.exists():  # read-only export; names are sanitised below before writing files
        subprocess.run(["git", "-c", "core.protectNTFS=false", "--git-dir", str(tmp), "archive",
                        "--format=zip", "-o", str(zpath), "HEAD"], check=True)
    bad = '<>:"|?*'
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = "".join("_" if ch in bad else ch for ch in info.filename)
            folder, _, fname = name.rpartition("/")
            stem, dot, ext = fname.rpartition(".")
            if not dot:
                stem, ext = fname, "jpg"
            if len(stem) > 60:   # Windows 260-char path limit: shorten, keep unique with a hash
                stem = stem[:50].rstrip(" .") + "_" + hashlib.md5(info.filename.encode()).hexdigest()[:8]
            dst = out / folder / f"{stem.rstrip(' .')}.{ext}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(info))
    zpath.unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    print("plantdoc: done")


def dtd():
    out = RAW / "dtd"
    if out.exists() and any(out.rglob("*.parquet")):
        print("dtd: already downloaded"); return
    snapshot_download("tanganke/dtd", repo_type="dataset", local_dir=out, allow_patterns=["data/train-*.parquet", "*.md"])
    print("dtd: done")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["plantdoc", "dtd", "plantvillage"]
    for name in todo:
        {"plantvillage": plantvillage, "plantdoc": plantdoc, "dtd": dtd}[name]()
