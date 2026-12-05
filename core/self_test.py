"""Headless self-test for packaged builds:  BrainMRIAnalysisStudio.exe --self-test [image]

Runs every DIP operation, histogram rendering, comparison composition, PDF generation and the
model check, then writes the outcome to <user data dir>/self_test.log. Exit code 0 = all passed.
"""
from __future__ import annotations

import datetime as _dt
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np


def _phantom(size: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = size / 2
    img = np.zeros((size, size), np.float32)
    img[((xx - c) / (0.42 * size)) ** 2 + ((yy - c) / (0.47 * size)) ** 2 <= 1] = 110
    img[((xx - c * 1.35) ** 2 + (yy - c * 0.75) ** 2) <= (0.08 * size) ** 2] = 180
    img += np.random.default_rng(0).normal(0, 8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def run(image_path: str | None = None, log_path: Path | None = None) -> int:
    from utils.paths import APP_DISPLAY_NAME, APP_VERSION, user_data_dir

    log_path = log_path or (user_data_dir() / "self_test.log")
    lines = [f"{APP_DISPLAY_NAME} {APP_VERSION} self-test — {_dt.datetime.now():%Y-%m-%d %H:%M:%S}", ""]
    failures = 0

    def check(name, fn):
        nonlocal failures
        t0 = time.perf_counter()
        try:
            detail = fn()
            lines.append(f"PASS  {name}  ({(time.perf_counter() - t0) * 1000:.0f} ms){'  — ' + detail if detail else ''}")
        except Exception as exc:
            failures += 1
            lines.append(f"FAIL  {name}: {exc}")
            lines.append(traceback.format_exc())

    ctx: dict = {}

    def load():
        from core.image_loader import load_image
        from utils.file_manager import save_image
        if image_path:
            li = load_image(image_path)
        else:
            tmp = Path(tempfile.mkdtemp()) / "phantom.png"
            save_image(tmp, _phantom())
            li = load_image(tmp)
        ctx["img"] = li.array
        return f"{li.name} {li.width}×{li.height}, {li.channel_description}"

    check("Image loading", load)

    def ops():
        from core.operations import OPERATIONS, coerce_params
        names = []
        cur = ctx["img"]
        for op in OPERATIONS.values():
            res = op.run(cur, coerce_params(op, op.defaults()))
            assert res.image is not None and res.image.size > 0, op.id
            names.append(op.id)
        return f"{len(names)} operations executed"

    check("All DIP operations", ops)

    def hist():
        from core.report_generator import histogram_png
        data = histogram_png(ctx["img"], 255 - ctx["img"])
        assert data[:4] == b"\x89PNG"
        ctx["hist"] = data
        return f"{len(data)} bytes"

    check("Histogram rendering (Matplotlib)", hist)

    def compose():
        from core.compose import compose_grid
        out = compose_grid([("Original", "original", ctx["img"]), ("Inverted", "dip", 255 - ctx["img"])])
        return f"{out.shape[1]}×{out.shape[0]}"

    check("Comparison composition", compose)

    def pdf():
        from core.report_generator import ReportData, ReportImage, generate_report
        p = Path(tempfile.mkdtemp()) / "self_test_report.pdf"
        generate_report(p, ReportData({"Test": "self-test σ ≥ → ×"}, [], [ReportImage("Original", ctx["img"])],
                                      histogram_png=ctx.get("hist")))
        assert p.read_bytes()[:4] == b"%PDF"
        return str(p)

    check("PDF report generation (ReportLab + bundled font)", pdf)

    def qt():
        from PySide6.QtGui import QImage  # noqa: F401
        from utils.image_conversion import numpy_to_qimage
        q = numpy_to_qimage(ctx["img"])
        assert q.width() == ctx["img"].shape[1]
        return "PySide6 image conversion OK"

    check("Qt image conversion", qt)

    def model():
        from core.segmentation import ModelManager, ModelState
        mm = ModelManager()
        st = mm.quick_check()
        if st == ModelState.MISSING_WEIGHTS:
            return "weights not installed (models/yolov11-seg-brain.pt) — AI module will show setup instructions"
        if st == ModelState.MISSING_LIBRARIES:
            return "AI libraries not bundled in this build — AI module disabled with a clear message"
        import torch
        import torchvision
        has_nms = hasattr(torch.ops.torchvision, "nms")
        if not has_nms:
            raise RuntimeError(f"torchvision {torchvision.__version__} compiled operators (nms) are not available "
                               "— torchvision/_C was not bundled or could not be loaded")
        info = mm.load(device_pref="auto")
        res = mm.predict(ctx["img"], conf=0.25)
        return (f"loaded on {info.device_name}, classes {info.class_names}; inference {res.inference_ms:.0f} ms, "
                f"{res.count} region(s) on the test image")

    check("YOLO model check", model)

    lines += ["", "RESULT: " + ("ALL PASSED" if failures == 0 else f"{failures} FAILURE(S)")]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines), encoding="utf-8")
    try:
        print("\n".join(lines))
    except Exception:
        pass
    return 0 if failures == 0 else 1
