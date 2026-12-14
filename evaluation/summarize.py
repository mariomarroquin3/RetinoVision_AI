"""Compute external-validation metrics from the score files in results/.

    python evaluation/summarize.py

Prints a Markdown report and writes results/summary.json.
Uses the thresholds stored in the checkpoint, untouched (no re-tuning on the external data).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MAIN = "tf_efficientnet_b3.ns_jft_in1k"
ALT = "efficientnet_b3"
NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
# APTOS 2019 training-set class counts (3662 images), used to re-weight the balanced sample.
APTOS_NATURAL = np.array([1805, 370, 999, 193, 295], float)

TH = np.sort(np.array(
    torch.load(ROOT / "model" / "retinovision_ordinal_fold0.pth", map_location="cpu", weights_only=False)["thresholds"],
    dtype=float,
))


def qwk(y, p, k=5):
    O = np.zeros((k, k))
    for a, b in zip(y, p):
        O[a, b] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], float) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def evaluate(y, s, boot=1000):
    y = np.asarray(y)
    s = np.clip(np.asarray(s, float), 0, 4)
    p = np.digitize(s, TH)
    ry, rp = (y >= 2).astype(int), (p >= 2).astype(int)
    rng = np.random.default_rng(0)
    bs = [qwk(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(boot))]
    cm = np.zeros((5, 5), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    return {
        "n": int(len(y)),
        "qwk": float(qwk(y, p)),
        "qwk_ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
        "accuracy": float((p == y).mean()),
        "within_one_grade": float((np.abs(p - y) <= 1).mean()),
        "referable_sensitivity": float(((rp == 1) & (ry == 1)).sum() / ry.sum()),
        "referable_specificity": float(((rp == 0) & (ry == 0)).sum() / (ry == 0).sum()),
        "referable_auc": auc(ry, s),
        "recall_per_class": [float((p[y == c] == c).mean()) if (y == c).any() else None for c in range(5)],
        "confusion_matrix": cm.tolist(),
    }


def reweighted_referable(cm, natural):
    """Sensitivity/specificity if the classes occurred at their natural frequency."""
    cm = np.asarray(cm, float)
    rate_ref = cm[:, 2:].sum(1) / cm.sum(1)  # per true class: fraction predicted >= 2
    w = natural / natural.sum()
    sens = float((w[2:] * rate_ref[2:]).sum() / w[2:].sum())
    spec = float((w[:2] * (1 - rate_ref[:2])).sum() / w[:2].sum())
    return sens, spec


def main() -> None:
    summary = {"thresholds": TH.tolist(), "datasets": {}}
    for key, fname, label in [("idrid", "idrid_scores.json", "IDRiD (n=455)"),
                              ("aptos", "aptos_scores.json", "APTOS 2019, balanced sample (100 per grade)")]:
        R = json.load(open(HERE / "results" / fname))
        y = np.array([r["label"] for r in R])
        d = {"label": label, "class_counts": np.bincount(y, minlength=5).tolist()}
        for v in (MAIN, ALT):
            d[v] = {
                "single": evaluate(y, [r[v][0] for r in R]),
                "tta4": evaluate(y, [float(np.mean(r[v])) for r in R]),
            }
        if key == "aptos":
            sens, spec = reweighted_referable(d[MAIN]["single"]["confusion_matrix"], APTOS_NATURAL)
            d["natural_prevalence_referable"] = {"sensitivity": sens, "specificity": spec}
        summary["datasets"][key] = d
    (HERE / "results" / "summary.json").write_text(json.dumps(summary, indent=2))

    print("| Dataset | Variant | QWK (95% CI) | Referable sens. | Referable spec. | Referable AUC | Within ±1 grade |")
    print("|---|---|---|---|---|---|---|")
    for d in summary["datasets"].values():
        for v, tag in ((MAIN, "app model, single pass"), (ALT, "plain efficientnet_b3, single pass")):
            m = d[v]["single"]
            lo, hi = m["qwk_ci95"]
            print(f"| {d['label']} | {tag} | {m['qwk']:.3f} ({lo:.3f}–{hi:.3f}) | {m['referable_sensitivity']:.3f} | "
                  f"{m['referable_specificity']:.3f} | {m['referable_auc']:.3f} | {m['within_one_grade']:.3f} |")
    nat = summary["datasets"]["aptos"]["natural_prevalence_referable"]
    print(f"\nAPTOS re-weighted to natural prevalence: sensitivity {nat['sensitivity']:.3f}, specificity {nat['specificity']:.3f}")
    for k, d in summary["datasets"].items():
        m = d[MAIN]["single"]
        print(f"\n{k} recall per class: " + ", ".join(f"{n} {r:.2f}" for n, r in zip(NAMES, m["recall_per_class"])))
        print(f"{k} confusion matrix (rows = true, cols = predicted):")
        for row in m["confusion_matrix"]:
            print("  ", row)
        t = d[MAIN]["tta4"]
        print(f"{k} 4-view TTA: QWK {t['qwk']:.3f}, sens {t['referable_sensitivity']:.3f}, spec {t['referable_specificity']:.3f}, AUC {t['referable_auc']:.3f}")


if __name__ == "__main__":
    main()
