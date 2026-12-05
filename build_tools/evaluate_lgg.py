"""Evaluate the pretrained model on LGG (kaggle_3m) slices with their expert masks.

Usage:
    python build_tools/evaluate_lgg.py path/to/kaggle_3m  [--conf 0.25] [--csv results.csv]

The folder may hold patient sub-folders (TCGA_xx_xxxx_yyyymmdd/) or slices directly.
Uses the application's own ModelManager and metrics, so the numbers match what the GUI shows.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from core.image_loader import load_image  # noqa: E402
from core.metrics import evaluate, load_reference_mask  # noqa: E402
from core.segmentation import ModelManager  # noqa: E402
from utils.file_manager import read_image_unicode  # noqa: E402


def slice_no(p: Path) -> int:
    m = re.search(r"_(\d+)\.tif$", p.name)
    return int(m.group(1)) if m else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    images = sorted((p for p in Path(args.folder).rglob("*.tif") if not p.name.endswith("_mask.tif")),
                    key=lambda p: (p.parent.name, slice_no(p)))
    if not images:
        print("No .tif slices found.")
        return 1
    mm = ModelManager()
    info = mm.load(device_pref="auto")
    print(f"Model loaded on {info.device_name}; classes {info.class_names}; {len(images)} slices")
    rows = []
    for i, p in enumerate(images, 1):
        mpath = p.with_name(p.stem + "_mask.tif")
        if not mpath.exists():
            continue
        img = load_image(p).array
        gt, _ = load_reference_mask(read_image_unicode(mpath), img.shape[:2])
        r = mm.predict(img, conf=args.conf)
        ev = evaluate(r.union_mask(), gt)
        rows.append({"patient": p.parent.name, "slice": slice_no(p), "gt_tumour": int(gt.any()),
                     "gt_px": int(gt.sum()), "detected": int(r.count > 0), "regions": r.count,
                     "max_conf": round(r.max_confidence() or 0, 4), "dice": round(ev.dice, 4),
                     "iou": round(ev.iou, 4), "ms": round(r.inference_ms, 1)})
        if i % 50 == 0:
            print(f"  {i}/{len(images)}")
    pos = [r for r in rows if r["gt_tumour"]]
    neg = [r for r in rows if not r["gt_tumour"]]
    print(f"\nSlices evaluated: {len(rows)}  (tumour {len(pos)}, no tumour {len(neg)})")
    if pos:
        print(f"Tumour slices detected: {sum(r['detected'] for r in pos)}/{len(pos)}")
        print(f"Mean Dice on tumour slices: {np.mean([r['dice'] for r in pos]):.3f}  "
              f"(median {np.median([r['dice'] for r in pos]):.3f}), mean IoU {np.mean([r['iou'] for r in pos]):.3f}")
    if neg:
        print(f"False alarms on tumour-free slices: {sum(r['detected'] for r in neg)}/{len(neg)}")
    print(f"Mean inference time: {np.mean([r['ms'] for r in rows]):.0f} ms on {info.device_name}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("Per-slice results written to", args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
