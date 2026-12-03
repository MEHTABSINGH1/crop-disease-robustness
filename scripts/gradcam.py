"""Grad-CAM: where do the models look?

  python scripts/gradcam.py [--out results] [--n 400]

1. Quantitative (lab test images, where PlantVillage's segmentation gives the true leaf mask):
   leaf-attention ratio = share of Grad-CAM mass that falls on the leaf, for every backbone
   and training augmentation (seed 0). Images are sampled once with a fixed seed.
2. Qualitative (field images): CAMs of ResNet-50 and DeiT-S, standard vs. background-swap
   training, on field images picked by a fixed rule (the first 6 of the fixed field order
   that the standard ResNet-50 gets wrong), so the panel is not cherry-picked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from pytorch_grad_cam import GradCAM  # noqa: E402
from torchvision import transforms as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cropshift import data, models  # noqa: E402
from cropshift.classes import NAMES, NUM_CLASSES  # noqa: E402

GEOM = T.Compose([T.Resize(256), T.CenterCrop(224)])
NORM = T.Compose([T.ToTensor(), T.Normalize(data.MEAN, data.STD)])


def target_layer(m, bb):
    if bb == "resnet50":
        return m.layer4[-1]
    if bb == "efficientnet_b0":
        return m.conv_head
    if bb == "convnext_tiny":
        return m.stages[-1]
    return m.blocks[-1].norm1


def vit_reshape(t):
    t = t[:, 1:, :]
    s = int(round(t.shape[1] ** 0.5))
    return t.reshape(t.shape[0], s, s, t.shape[2]).permute(0, 3, 1, 2)


def cam_for(bb, ck, dev):
    m = models.build(bb, NUM_CLASSES, pretrained=False)
    m.load_state_dict(torch.load(ck, map_location="cpu"))
    m = m.to(dev).eval()
    return m, GradCAM(model=m, target_layers=[target_layer(m, bb)],
                      reshape_transform=vit_reshape if models.family(bb) == "vit" else None)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    out = ROOT / a.out
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pv = data.read("pv_test")
    pv = pv[pv.seg_path.notna()].sample(min(a.n, len(pv)), random_state=0).reset_index(drop=True)
    imgs = [GEOM(Image.open(ROOT / p).convert("RGB")) for p in pv.path]
    masks = [np.asarray(GEOM(data.leaf_mask(Image.open(ROOT / s)).resize(Image.open(ROOT / p).size))) > 127
             for p, s in zip(pv.path, pv.seg_path)]
    X = torch.stack([NORM(i) for i in imgs])
    leaf_frac = float(np.mean([m.mean() for m in masks]))

    res = {"n_images": len(pv), "leaf_area_share": round(leaf_frac * 100, 1), "leaf_attention": {}}
    for ck in sorted((out / "checkpoints").glob("*__s0.pt")):
        bb, aug, _ = ck.stem.split("__")
        m, cam = cam_for(bb, ck, dev)
        ratios = []
        for i in range(0, len(X), 32):
            g = cam(input_tensor=X[i:i + 32].to(dev), targets=None)   # predicted class
            for j, h in enumerate(g):
                ratios.append((h * masks[i + j]).sum() / (h.sum() + 1e-8))
        res["leaf_attention"][f"{bb}__{aug}"] = round(float(np.mean(ratios)) * 100, 1)
        print(f"{bb:16s} {aug:7s} leaf attention {np.mean(ratios) * 100:.1f}% (leaf covers {leaf_frac * 100:.1f}% of pixels)",
              flush=True)
        del m, cam; torch.cuda.empty_cache()
    (out / "gradcam.json").write_text(json.dumps(res, indent=1))

    # qualitative field panel
    fd = data.read("field_test")
    base_ck = out / "checkpoints" / "resnet50__base__s0.pt"
    panel = [(b, g) for b in ("resnet50", "deit_small") for g in ("base", "bgswap")
             if (out / "checkpoints" / f"{b}__{g}__s0.pt").exists()]
    if not base_ck.exists() or not panel:
        return
    m, _ = cam_for("resnet50", base_ck, dev)
    pick = []
    with torch.no_grad():
        for i, r in fd.iterrows():
            x = NORM(GEOM(Image.open(ROOT / r.path).convert("RGB")))[None].to(dev)
            if m(x).argmax(1).item() != r.label:
                pick.append(i)
            if len(pick) == 6:
                break
    del m
    fimgs = [GEOM(Image.open(ROOT / fd.path[i]).convert("RGB")) for i in pick]
    FX = torch.stack([NORM(i) for i in fimgs]).to(dev)
    fig, axes = plt.subplots(len(panel) + 1, len(pick), figsize=(2.1 * len(pick), 2.25 * (len(panel) + 1)))
    for j, i in enumerate(pick):
        axes[0, j].imshow(fimgs[j]); axes[0, j].set_title(NAMES[fd.label[i]].replace("_", " "), fontsize=7)
    for r, (bb, aug) in enumerate(panel, 1):
        m, cam = cam_for(bb, out / "checkpoints" / f"{bb}__{aug}__s0.pt", dev)
        with torch.no_grad():
            pred = m(FX).argmax(1).cpu().numpy()
        g = cam(input_tensor=FX, targets=None)
        for j in range(len(pick)):
            axes[r, j].imshow(fimgs[j]); axes[r, j].imshow(g[j], cmap="jet", alpha=0.45)
            ok = pred[j] == fd.label[pick[j]]
            axes[r, j].set_title(("✓ " if ok else "✗ ") + NAMES[pred[j]].replace("_", " "), fontsize=6.5,
                                 color="green" if ok else "red")
        axes[r, 0].set_ylabel(f"{models.LABEL[bb]}\n{'bg-swap' if aug == 'bgswap' else 'standard'}", fontsize=8)
        del m, cam; torch.cuda.empty_cache()
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Grad-CAM on field images (first 6 that the standard ResNet-50 misclassifies)", fontsize=10)
    fig.tight_layout()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures" / "gradcam_field.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
