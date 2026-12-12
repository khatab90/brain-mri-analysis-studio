"""One-off preparation of the ConvNeXt V2 classifier for the application (runs in CI).

1. Loads the training run's best.pt and checks it is the ConvNeXt V2 Tiny 4-class checkpoint that
   was trained on the split manifest stored in build_tools/classifier_ref.
2. Writes a compact copy (weights stored as float16, loaded back as float32) for the application.
3. Re-runs the TEST split images that are available from the public Kaggle dataset through the
   application's own preprocessing (core.classification) with the original fp32 weights and with
   the fp16 copy, and compares with the per-image predictions saved by the training run.
4. Copies a few test-split images per class into sample_data/classification_examples.
5. Writes docs/CLASSIFIER_CHECK.md + .json with every number measured here.

No training or fine-tuning happens anywhere in this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from core.classification import CLASSES, DISPLAY, ModelManager, build_model, model_input  # noqa: E402
from core.image_loader import load_image  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def probs_for(model, images, bs=32):
    out = []
    for i in range(0, len(images), bs):
        x = torch.cat([model_input(im)[0] for im in images[i:i + bs]])
        with torch.no_grad():
            out.append(torch.softmax(model(x), 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 4))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=str(ROOT / "models" / "convnextv2_brain_tumor_fp16.pt"))
    ap.add_argument("--kaggle-dir", default="")
    ap.add_argument("--samples", default=str(ROOT / "sample_data" / "classification_examples"))
    ap.add_argument("--report", default=str(ROOT / "docs" / "CLASSIFIER_CHECK"))
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    ref_dir = ROOT / "build_tools" / "classifier_ref"
    manifest_path = ref_dir / "split_manifest.csv"
    rep: dict = {"ckpt": args.ckpt}

    # ---- 1. checkpoint
    ck_path = Path(args.ckpt)
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    rep["ckpt_sha256"] = sha256(ck_path)
    rep["ckpt_size"] = ck_path.stat().st_size
    rep["ckpt_keys"] = sorted(ck.keys())
    for k in ("timm_name", "epoch", "classes", "img_size", "mean", "std", "manifest_sha256"):
        rep[f"ckpt_{k}"] = ck.get(k) if not isinstance(ck.get(k), tuple) else list(ck.get(k))
    print(json.dumps({k: v for k, v in rep.items() if k != "ckpt_keys"}, indent=1, default=str))
    assert str(ck.get("timm_name", "")).startswith("convnextv2_tiny"), "not the ConvNeXt V2 Tiny checkpoint"
    assert list(ck["classes"]) == CLASSES, ck["classes"]
    assert int(ck["img_size"]) == 224
    man_sha = sha256(manifest_path)
    rep["manifest_sha256_local"] = man_sha
    rep["manifest_matches_checkpoint"] = man_sha == ck.get("manifest_sha256")

    model32 = build_model(4)
    model32.load_state_dict(ck["model"], strict=True)
    model32.eval()

    # ---- 2. fp16 copy for the application
    sd16 = {k: (v.half() if v.is_floating_point() else v) for k, v in ck["model"].items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": sd16, "classes": list(ck["classes"]), "timm_name": ck["timm_name"],
                "img_size": int(ck["img_size"]), "mean": list(ck["mean"]), "std": list(ck["std"]),
                "epoch": int(ck["epoch"]), "manifest_sha256": ck.get("manifest_sha256"),
                "source_checkpoint_sha256": rep["ckpt_sha256"],
                "note": "Weights of best.pt stored as float16; load as float32. Not re-trained."}, str(out))
    rep["fp16_file"] = out.name
    rep["fp16_size"] = out.stat().st_size
    rep["fp16_sha256"] = sha256(out)
    mm = ModelManager()
    mm.load(weights_path=out, device_pref="cpu")
    model16 = mm._model
    rep["app_load_ms"] = round(mm.info.load_ms, 1)

    # ---- 3. test images from the public dataset
    man = pd.read_csv(manifest_path)
    refp = pd.read_csv(ref_dir / "convnextv2_test_predictions.csv").set_index("uid")
    test = man[(man["split"] == "test")].copy()
    rep["test_total"] = int(len(test))
    kdir = Path(args.kaggle_dir) if args.kaggle_dir else None
    rows = []
    if kdir and kdir.exists():
        sub = test[test["dataset"] == "masoudnickparvar/brain-tumor-mri-dataset"]
        files = {}
        for p in kdir.rglob("*.jpg"):
            files[p.relative_to(p.parents[2]).as_posix()] = p   # e.g. Training/glioma/Tr-gl_1.jpg
        imgs, keep = [], []
        sha_ok = 0
        for _, r in sub.iterrows():
            p = files.get(r["relpath"])
            if p is None:
                continue
            if sha256(p) == r["file_sha256"]:
                sha_ok += 1
            imgs.append(load_image(p).array)
            keep.append((r, p))
        rep["test_found"] = len(keep)
        rep["test_file_sha_match"] = sha_ok
        t0 = time.perf_counter()
        p32 = probs_for(model32, imgs)
        rep["cpu_ms_per_image_fp32_batch"] = round((time.perf_counter() - t0) * 1000 / max(1, len(imgs)), 1)
        p16 = probs_for(model16, imgs)
        for (r, p), a, b in zip(keep, p32, p16):
            ref = refp.loc[r["uid"]] if r["uid"] in refp.index else None
            rows.append({"uid": r["uid"], "relpath": r["relpath"], "true": r["label"],
                         "pred_fp32": CLASSES[int(a.argmax())], "pred_fp16": CLASSES[int(b.argmax())],
                         "conf_fp16": float(b.max()), "ref_pred": None if ref is None else ref["pred"],
                         "max_abs_prob_diff_vs_ref": None if ref is None else float(np.abs(
                             a - ref[[f"p_{c}" for c in CLASSES]].to_numpy(float)).max()),
                         "max_abs_prob_diff_fp16": float(np.abs(a - b).max()), "path": str(p)})
        df = pd.DataFrame(rows)
        n = len(df)
        if n:
            rep["acc_fp32_app_pipeline"] = float((df["pred_fp32"] == df["true"]).mean())
            rep["acc_fp16_app_pipeline"] = float((df["pred_fp16"] == df["true"]).mean())
            rep["acc_training_run_same_images"] = float((df["ref_pred"] == df["true"]).mean())
            rep["agree_fp32_vs_training_run"] = float((df["pred_fp32"] == df["ref_pred"]).mean())
            rep["agree_fp16_vs_fp32"] = float((df["pred_fp16"] == df["pred_fp32"]).mean())
            rep["median_prob_diff_vs_training_run"] = float(df["max_abs_prob_diff_vs_ref"].median())
            rep["max_prob_diff_vs_training_run"] = float(df["max_abs_prob_diff_vs_ref"].max())
            rep["max_prob_diff_fp16_vs_fp32"] = float(df["max_abs_prob_diff_fp16"].max())
            cm = pd.crosstab(pd.Categorical(df["true"], CLASSES), pd.Categorical(df["pred_fp16"], CLASSES),
                             dropna=False)
            rep["confusion_fp16"] = cm.values.tolist()
            df.drop(columns=["path"]).to_csv(Path(args.report).with_suffix(".csv"), index=False)

            # ---- 4. sample images (test split only)
            sdir = Path(args.samples)
            sdir.mkdir(parents=True, exist_ok=True)
            picked = []
            for c in CLASSES:
                ok = df[(df["true"] == c) & (df["pred_fp16"] == c)].sort_values("uid")
                for _, r in ok.head(3).iterrows():
                    picked.append(r)
            wrong = df[df["pred_fp16"] != df["true"]].sort_values("uid").head(2)
            for _, r in wrong.iterrows():
                picked.append(r)
            samples = []
            for r in picked:
                tag = "misclassified_" if r["pred_fp16"] != r["true"] else ""
                name = f"{tag}{r['true']}_{Path(r['relpath']).name}"
                shutil.copy2(r["path"], sdir / name)
                samples.append({"file": name, "true": r["true"], "pred": r["pred_fp16"],
                                "confidence": round(r["conf_fp16"], 4)})
            rep["samples"] = samples
            (sdir / "README.txt").write_text(
                "Test-split images (never used for training or model selection) from the public Kaggle dataset\n"
                "masoudnickparvar/brain-tumor-mri-dataset (CC0). The label is the dataset folder name.\n"
                "Files starting with 'misclassified_' are images the model gets wrong — kept on purpose.\n\n"
                + "\n".join(f"{s['file']}: true={s['true']}, model={s['pred']} ({s['confidence'] * 100:.1f}%)"
                            for s in samples) + "\n", encoding="utf-8")
    else:
        rep["test_found"] = 0
        rep["note"] = "Kaggle dataset not available — test-image checks skipped."

    # ---- LGG FLAIR slices (outside the training distribution) — information only
    lgg = sorted((ROOT / "sample_data" / "lgg_examples").glob("*.tif"))
    lgg = [p for p in lgg if not p.stem.endswith("_mask")]
    if lgg:
        pl = probs_for(model16, [load_image(p).array for p in lgg])
        rep["lgg_flair_predictions"] = [{"file": p.name, "pred": CLASSES[int(q.argmax())],
                                         "confidence": round(float(q.max()), 4)} for p, q in zip(lgg, pl)]

    Path(args.report).with_suffix(".json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    write_md(rep, Path(args.report).with_suffix(".md"))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("ckpt_keys",)}, indent=1, default=str))
    if rep.get("test_found"):
        assert rep["agree_fp16_vs_fp32"] >= 0.995, "fp16 copy disagrees with fp32"
        assert rep["agree_fp32_vs_training_run"] >= 0.98, "app preprocessing does not reproduce the training run"
    return 0


def write_md(r: dict, path: Path) -> None:
    pct = lambda v: f"{v * 100:.2f} %"  # noqa: E731
    L = ["# ConvNeXt V2 classifier — preparation check", "",
         "Measured automatically in CI by `build_tools/prepare_classifier.py`. No training took place.", "",
         "## Checkpoint", "",
         f"- Source: training run `best.pt` ({r['ckpt_size'] / 1e6:.1f} MB), SHA-256 `{r['ckpt_sha256']}`",
         f"- Architecture: `{r.get('ckpt_timm_name')}`, best epoch {r.get('ckpt_epoch')}, input {r.get('ckpt_img_size')} px",
         f"- Classes: {', '.join(DISPLAY[c] for c in CLASSES)}",
         f"- Split manifest matches the checkpoint: {'yes' if r['manifest_matches_checkpoint'] else 'NO'}",
         f"- Application copy: `{r['fp16_file']}` ({r['fp16_size'] / 1e6:.1f} MB, float16 storage), "
         f"SHA-256 `{r['fp16_sha256']}`", ""]
    if r.get("test_found"):
        L += ["## Test-split images re-run through the application's preprocessing", "",
              f"- Test split: {r['test_total']} images; available from the public Kaggle dataset and matched by "
              f"path: {r['test_found']} (file SHA-256 identical: {r['test_file_sha_match']})",
              f"- Accuracy, application pipeline, original fp32 weights: {pct(r['acc_fp32_app_pipeline'])}",
              f"- Accuracy, application pipeline, fp16 copy: {pct(r['acc_fp16_app_pipeline'])}",
              f"- Accuracy of the training run's own predictions on the same images: "
              f"{pct(r['acc_training_run_same_images'])}",
              f"- Same predicted class as the training run: {pct(r['agree_fp32_vs_training_run'])} "
              f"(median max probability difference {r['median_prob_diff_vs_training_run']:.4f})",
              f"- fp16 copy vs fp32: same class {pct(r['agree_fp16_vs_fp32'])}, "
              f"max probability difference {r['max_prob_diff_fp16_vs_fp32']:.4f}",
              f"- CPU time (batched, CI runner): {r['cpu_ms_per_image_fp32_batch']} ms / image", "",
              "Confusion matrix (fp16 copy; rows = true, columns = predicted: Glioma, Meningioma, No Tumor, Pituitary):",
              "", "| | Glioma | Meningioma | No Tumor | Pituitary |", "|---|---|---|---|---|"]
        for c, row in zip(CLASSES, r["confusion_fp16"]):
            L.append(f"| {DISPLAY[c]} | " + " | ".join(str(v) for v in row) + " |")
        L += ["", "Sample images copied to `sample_data/classification_examples`:", ""]
        L += [f"- `{s['file']}` — true {s['true']}, model {s['pred']} ({s['confidence'] * 100:.1f} %)"
              for s in r.get("samples", [])]
    else:
        L += ["Test-image check skipped: " + r.get("note", "")]
    if r.get("lgg_flair_predictions"):
        L += ["", "## LGG FLAIR slices (different MRI sequence and dataset — outside the training data)", "",
              "Shown for information only; these slices are not part of the classifier's data.", ""]
        L += [f"- `{x['file']}` → {x['pred']} ({x['confidence'] * 100:.1f} %)" for x in r["lgg_flair_predictions"]]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
