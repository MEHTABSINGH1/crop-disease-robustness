"""Tables, significance tests, calibration analysis and figures from saved logits (no GPU).

  python scripts/aggregate.py                  # results/ -> results/RESULTS.md, summary.json, figures/
  python scripts/aggregate.py --out results/quick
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
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cropshift import metrics  # noqa: E402
from cropshift.classes import NAMES  # noqa: E402
from cropshift.models import BACKBONES, LABEL  # noqa: E402

AUGS = ["base", "strong", "bgswap"]
AUG_LABEL = {"base": "standard aug.", "strong": "strong aug.", "bgswap": "strong + background swap"}
ORDER = [b for b in BACKBONES]


def load_runs(out: Path) -> tuple[pd.DataFrame, dict]:
    rows, logits = [], {}
    for f in sorted((out / "runs").glob("*.json")):
        info = json.loads(f.read_text())
        c = info["config"]
        z = np.load(out / "logits" / f"{f.stem}.npz")
        L = {k: z[k].astype(np.float32) if k.endswith("logits") else z[k].astype(int) for k in z.files}
        logits[f.stem] = L
        T = metrics.fit_temperature(L["pv_val_logits"], L["pv_val_y"])
        Tf = metrics.fit_temperature(L["field_dev_logits"], L["field_dev_y"])
        lab = metrics.summarize(L["pv_test_logits"], L["pv_test_y"])
        fld = metrics.summarize(L["field_test_logits"], L["field_test_y"])
        rows.append({"run": f.stem, "backbone": c["backbone"], "aug": c["aug"], "seed": c["seed"],
                     "params_m": info["params"] / 1e6, "train_min": info["train_seconds"] / 60,
                     "best_epoch": info["best_epoch"],
                     "lab_acc": lab["acc"], "field_acc": fld["acc"], "gap": lab["acc"] - fld["acc"],
                     "field_f1": fld["macro_f1"], "lab_ece": lab["ece"], "field_ece": fld["ece"],
                     "field_conf": fld["mean_conf"],
                     "field_ece_T_lab": metrics.summarize(L["field_test_logits"], L["field_test_y"], T)["ece"],
                     "field_ece_T_field": metrics.summarize(L["field_test_logits"], L["field_test_y"], Tf)["ece"],
                     "T_lab": T, "T_field": Tf})
    return pd.DataFrame(rows), logits


def load_tta(out: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((out / "tta").glob("*.npz")):
        bb, aug, s = f.stem.split("__")
        z = np.load(f)
        for split in ("field_dev", "field_test"):
            y = z[f"{split}__y"].astype(int)
            for k in z.files:
                if k.startswith(split + "__") and not k.endswith("__y"):
                    lg = z[k].astype(np.float32)
                    rows.append({"backbone": bb, "aug": aug, "seed": int(s[1:]), "split": split,
                                 "tent_lr": float(z["tent_lr"]) if "tent_lr" in z.files else np.nan,
                                 "method": k.split("__", 1)[1], "acc": float((lg.argmax(1) == y).mean() * 100),
                                 "ece": metrics.ece(metrics.softmax(lg), y) * 100})
    return pd.DataFrame(rows)


def pm(s: pd.Series, d: int = 1) -> str:
    return f"{s.mean():.{d}f} ± {s.std(ddof=0):.{d}f}" if len(s) > 1 else f"{s.mean():.{d}f}"


def seed_correct(logits: dict, bb: str, aug: str, split: str = "field_test") -> np.ndarray | None:
    """Per-image correctness averaged over seeds (images are in the same order in every run)."""
    cs = [(L[f"{split}_logits"].argmax(1) == L[f"{split}_y"]) for k, L in logits.items()
          if k.startswith(f"{bb}__{aug}__")]
    return np.mean(cs, axis=0) if cs else None


def paired_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float, float]:
    """Mean difference (a - b, points) with 95% CI and two-sided p from a paired image bootstrap."""
    rng = np.random.default_rng(seed)
    d = (a - b) * 100
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(max(p, 1 / n_boot))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = ROOT / a.out
    figs = out / "figures"; figs.mkdir(parents=True, exist_ok=True)
    df, logits = load_runs(out)
    if df.empty:
        sys.exit("no runs found")
    bbs = [b for b in ORDER if b in set(df.backbone)]
    augs = [g for g in AUGS if g in set(df.aug)]
    md = ["# Results: lab-to-field robustness (PlantVillage → PlantDoc)\n",
          f"_{len(df)} training runs. Lab = PlantVillage test (leaf-disjoint, {int(len(next(iter(logits.values()))['pv_test_y'])):,} images); "
          f"field = PlantDoc field test ({int(len(next(iter(logits.values()))['field_test_y'])):,} images, never used for training "
          "or model selection). Accuracy in %" + (", mean ± std over seeds" if df.seed.nunique() > 1 else
          ", one training seed (seed 0)") + ". ECE = expected calibration error (%, 15 bins)._\n"]

    # ---- Table 1: backbone x augmentation
    md += ["## 1. Lab vs. field accuracy\n",
           "| Backbone | Params | Training aug. | Lab acc | Field acc | Drop | Field macro-F1 | Field ECE |",
           "|---|---|---|---|---|---|---|---|"]
    for bb in bbs:
        for g in augs:
            d = df[(df.backbone == bb) & (df.aug == g)]
            if d.empty:
                continue
            md.append(f"| {LABEL[bb]} | {d.params_m.iloc[0]:.1f}M | {AUG_LABEL[g]} | {pm(d.lab_acc, 2)} | "
                      f"{pm(d.field_acc)} | {pm(d.gap)} | {pm(d.field_f1)} | {pm(d.field_ece)} |")

    # ---- significance tests on the field set (paired over images, seeds averaged)
    comps = []
    def add(name, a_, b_):
        if a_ is not None and b_ is not None:
            m, lo, hi, p = paired_diff(a_, b_)
            comps.append({"comparison": name, "diff": m, "lo": lo, "hi": hi, "p": p})
    for bb in bbs:
        for g in ("strong", "bgswap"):
            add(f"{LABEL[bb]}: {AUG_LABEL[g]} − standard", seed_correct(logits, bb, g), seed_correct(logits, bb, "base"))
    for g in augs:
        add(f"[{g}] DeiT-S − ResNet-50", seed_correct(logits, "deit_small", g), seed_correct(logits, "resnet50", g))
        add(f"[{g}] DeiT-S − ConvNeXt-T", seed_correct(logits, "deit_small", g), seed_correct(logits, "convnext_tiny", g))
        add(f"[{g}] ViT-S DINO − DeiT-S (same architecture)", seed_correct(logits, "vit_small_dino", g),
            seed_correct(logits, "deit_small", g))
    if comps:
        md += ["\n## 2. Paired comparisons on the field test set\n",
               "_Difference in field accuracy (points), per-image correctness" +
               (" averaged over seeds" if df.seed.nunique() > 1 else "") +
               ", 95% CI and two-sided p from 5,000 paired bootstrap resamples of the 2,087 field images "
               "(p = 0.0002 is the resolution limit, i.e. no resample crossed zero). This captures image sampling "
               "noise, not training-seed variance._\n",
               "| Comparison | Δ field acc | 95% CI | p |", "|---|---|---|---|"]
        md += [f"| {c['comparison']} | {c['diff']:+.1f} | [{c['lo']:+.1f}, {c['hi']:+.1f}] | {c['p']:.4f} |" for c in comps]

    # ---- calibration
    md += ["\n## 3. Calibration in the field\n",
           "_Temperature T fitted on lab validation data (what a practitioner can do) vs. on the 462 field-dev images._\n",
           "| Backbone | Training aug. | Lab ECE | Field ECE | Field ECE, T from lab | Field ECE, T from field-dev | Mean field confidence | Field acc |",
           "|---|---|---|---|---|---|---|---|"]
    for bb in bbs:
        for g in augs:
            d = df[(df.backbone == bb) & (df.aug == g)]
            if not d.empty:
                md.append(f"| {LABEL[bb]} | {AUG_LABEL[g]} | {pm(d.lab_ece)} | {pm(d.field_ece)} | {pm(d.field_ece_T_lab)} | "
                          f"{pm(d.field_ece_T_field)} | {pm(d.field_conf)} | {pm(d.field_acc)} |")

    # ---- test-time adaptation
    tta = load_tta(out)
    tta_best = {}
    if not tta.empty:
        md += ["\n## 4. Test-time adaptation on the field stream (seed 0)\n",
               "_No test labels used. BN = re-estimate BatchNorm statistics per test batch (64 images). TENT = entropy "
               "minimisation on normalisation-layer parameters, one online pass; its learning rate (1e-5, 1e-4, 1e-3) "
               "was chosen on field-dev only and then applied once to field-test._\n",
               "| Backbone | Training aug. | Source | BN re-estimation | TENT | TENT lr |", "|---|---|---|---|---|---|"]
        te = tta[tta.split == "field_test"]
        for bb in bbs:
            for g in augs:
                d = te[(te.backbone == bb) & (te.aug == g)]
                if d.empty:
                    continue
                src, bn, tn = (d[d.method == k].acc for k in ("none", "bn", "tent"))
                lr = d.tent_lr.iloc[0]
                tta_best[f"{bb}__{g}"] = float(lr)
                md.append(f"| {LABEL[bb]} | {AUG_LABEL[g]} | {pm(src)} | {pm(bn) if len(bn) else '–'} | "
                          f"{pm(tn) if len(tn) else '–'} | {lr:g} |")

    # ---- per-class field accuracy (seed-averaged), best vs. base
    pcs = {}
    for bb in bbs:
        for g in augs:
            Ls = [L for k, L in logits.items() if k.startswith(f"{bb}__{g}__")]
            if Ls:
                y = Ls[0]["field_test_y"]
                acc = np.mean([(L["field_test_logits"].argmax(1) == y) for L in Ls], axis=0)
                pcs[(bb, g)] = [acc[y == c].mean() * 100 if (y == c).any() else np.nan for c in range(len(NAMES))]

    # ---- headline numbers
    base = df[df.aug == "base"]
    by = df.groupby(["backbone", "aug"]).field_acc.mean()
    best_cfg = by.idxmax()
    summary = {
        "n_runs": len(df),
        "lab_acc_base_mean": round(base.lab_acc.mean(), 2),
        "field_acc_base_mean": round(base.field_acc.mean(), 2),
        "drop_base_mean": round(base.gap.mean(), 2),
        "drop_base_range": [round(base.groupby("backbone").gap.mean().min(), 1),
                            round(base.groupby("backbone").gap.mean().max(), 1)],
        "per_config": {f"{b}__{g}": {k: round(float(v), 2) for k, v in
                                     df[(df.backbone == b) & (df.aug == g)][["lab_acc", "field_acc", "gap", "field_f1", "field_ece",
                                                                           "field_ece_T_lab"]].mean().items()}
                       for b, g in by.index},
        "best_config": {"backbone": best_cfg[0], "aug": best_cfg[1], "field_acc": round(float(by.max()), 2)},
        "best_base_field_acc": round(float(base.groupby("backbone").field_acc.mean().max()), 2),
        "tent_lr": tta_best,
        "comparisons": comps,
    }
    if not tta.empty:
        te = tta[tta.split == "field_test"]
        g = te.groupby(["backbone", "aug", "method"]).acc.mean()
        summary["tta"] = {f"{b}__{a_}__{m}": round(float(v), 2) for (b, a_, m), v in g.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- figures
    fig, axes = plt.subplots(1, len(augs), figsize=(4.6 * len(augs), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, g in zip(axes, augs):
        x = np.arange(len(bbs))
        lab = [df[(df.backbone == b) & (df.aug == g)].lab_acc for b in bbs]
        fld = [df[(df.backbone == b) & (df.aug == g)].field_acc for b in bbs]
        ax.bar(x - 0.2, [s.mean() for s in lab], 0.4, yerr=[s.std(ddof=0) for s in lab], color="#7aa6c2", label="lab (PlantVillage)")
        ax.bar(x + 0.2, [s.mean() for s in fld], 0.4, yerr=[s.std(ddof=0) for s in fld], color="#d9822b", label="field (PlantDoc)")
        for i, s in enumerate(fld):
            ax.text(i + 0.2, s.mean() + 2, f"{s.mean():.0f}", ha="center", fontsize=8)
        ax.set_xticks(x, [LABEL[b].replace(" (", "\n(") for b in bbs], fontsize=7.5)
        ax.set_title(AUG_LABEL[g], fontsize=10); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("accuracy (%)"); axes[0].legend(fontsize=8, loc="center left")
    fig.suptitle("Same 27 classes, lab vs. field images", fontsize=11)
    fig.tight_layout(); fig.savefig(figs / "lab_vs_field.png", dpi=160); plt.close(fig)

    # reliability diagrams on the field (seed 0), standard vs best aug, for two backbones
    show = [b for b in ("resnet50", "deit_small") if b in bbs][:2] or bbs[:1]
    fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 3.9))
    axes = np.atleast_1d(axes)
    for ax, bb in zip(axes, show):
        for g, col in (("base", "#d62728"), ("bgswap", "#2ca02c")):
            k = f"{bb}__{g}__s0"
            if k not in logits:
                continue
            p = metrics.softmax(logits[k]["field_test_logits"]); y = logits[k]["field_test_y"]
            conf, cor = p.max(1), p.argmax(1) == y
            edges = np.linspace(0, 1, 11); mids, accs = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (conf > lo) & (conf <= hi)
                if m.sum() >= 10:
                    mids.append(conf[m].mean()); accs.append(cor[m].mean())
            ax.plot(mids, accs, "o-", color=col, label=f"{AUG_LABEL[g]} (ECE {metrics.ece(p, y) * 100:.0f})")
        ax.plot([0, 1], [0, 1], "k--", lw=.8)
        ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title(f"{LABEL[bb]}, field images", fontsize=10)
        ax.legend(fontsize=7.5); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(figs / "reliability_field.png", dpi=160); plt.close(fig)

    # per-class heatmap (field accuracy), standard vs background swap per backbone
    keys = [(b, g) for b in bbs for g in ("base", "bgswap") if (b, g) in pcs]
    if keys:
        M = np.array([pcs[k] for k in keys])
        fig, ax = plt.subplots(figsize=(13, 0.42 * len(keys) + 2.2))
        im = ax.imshow(M, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
        ax.set_yticks(range(len(keys)), [f"{LABEL[b]} · {'bg-swap' if g == 'bgswap' else 'standard'}" for b, g in keys], fontsize=8)
        ax.set_xticks(range(len(NAMES)), [n.replace("_", " ") for n in NAMES], rotation=60, ha="right", fontsize=7.5)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6)
        fig.colorbar(im, ax=ax, fraction=0.02, label="field accuracy (%)")
        ax.set_title("Per-class accuracy on field images (mean over seeds)", fontsize=10)
        fig.tight_layout(); fig.savefig(figs / "per_class_field.png", dpi=160); plt.close(fig)

    print("\n".join(md))
    print(json.dumps({k: summary[k] for k in ("drop_base_mean", "drop_base_range", "best_config", "best_base_field_acc")}))


if __name__ == "__main__":
    main()

