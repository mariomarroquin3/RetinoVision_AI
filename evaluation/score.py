"""Score an external labeled image set with the project's checkpoint.

Writes one JSON entry per image with the raw ordinal score of 4 views
(original, h-flip, v-flip, both). The first view is the plain single pass
used by the app; the mean of the four is the TTA variant.

    python evaluation/score.py --labels labels.csv --images DIR --ext .png --out scores.json

`labels.csv` needs the columns `id_code` and `diagnosis` (0-4).
The images themselves are not part of this repository.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import timm
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import inference as inf  # noqa: E402

VARIANTS = ["tf_efficientnet_b3.ns_jft_in1k", "efficientnet_b3"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--ext", default=".png")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ck = torch.load(inf.MODEL_PATH, map_location="cpu", weights_only=False)
    models = {}
    for name in VARIANTS:
        m = timm.create_model(name, pretrained=False, num_classes=1)
        m.load_state_dict(ck["model_state_dict"])
        m.eval()
        models[name] = m

    rows = [r for r in csv.DictReader(open(args.labels, encoding="utf-8")) if r["id_code"]]
    results = []
    for i, r in enumerate(rows):
        path = Path(args.images) / f"{r['id_code']}{args.ext}"
        if not path.exists():
            continue
        x = inf.eval_transform(inf.preprocess_image(Image.open(path).convert("RGB")))
        views = torch.stack([x, x.flip(-1), x.flip(-2), x.flip(-1).flip(-2)])
        entry = {"id": r["id_code"], "label": int(r["diagnosis"])}
        with torch.no_grad():
            for name, m in models.items():
                entry[name] = m(views).squeeze(1).tolist()
        results.append(entry)
        if i % 25 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    Path(args.out).write_text(json.dumps(results))
    print("done", len(results))


if __name__ == "__main__":
    main()
