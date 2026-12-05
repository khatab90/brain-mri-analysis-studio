# Brain MRI Analysis Studio — Technical Implementation Plan (Phase 1)

## 1. Workspace inspection (build machine)

| Item | Finding |
|---|---|
| Build OS | Linux (cloud workspace). **Not Windows** — see §7. |
| Python | 3.13 available; code targets 3.10–3.13, Windows build recommended on **3.11** |
| GUI | PySide6 6.x installed and working (offscreen platform used for automated GUI tests) |
| DIP libs | OpenCV, NumPy, Pillow, scikit-image, Matplotlib present |
| PDF | ReportLab (pure Python, PyInstaller-friendly) |
| AI | Ultralytics + PyTorch (CPU) installed from PyPI |
| Model weights | **Hugging Face is not reachable from the build machine.** The weights file must be downloaded manually once (see README) and placed in `models/`. |

## 2. Pretrained model (verified from the model card)

- Repository: `shahriarhd/brain-scan-ai-yolov11-seg`
- File: `yolov11-seg-brain.pt` (Ultralytics checkpoint, YOLO11m-seg)
- Classes: one class, `0: tumor`
- Training input size: 256 × 256 RGB → the app uses `imgsz=256` by default
- Dataset: Kaggle LGG (TCGA) brain MRI segmentation
- License: AGPL-3.0 (inherited from Ultralytics) — the app's README notes this
- Stated as research/educational, not a medical device

### Integration approach

1. `core/segmentation.py` → `ModelManager`
   - Looks for the weights in: user-configured path → `<exe dir>/models/` → `<bundle>/models/`
   - Imports `torch`/`ultralytics` lazily in a worker thread (they are slow to import)
   - Picks `cuda:0` when `torch.cuda.is_available()`, otherwise `cpu`
   - Validates the checkpoint is a **segmentation** model and reads class names from the model itself (never hard-coded)
   - Never downloads anything; `YOLO_OFFLINE=1` is set
2. Inference: grayscale MRI → replicated to 3 channels (visual meaning unchanged); `retina_masks=True` so masks come back at the original resolution; the original image is kept untouched for display.
3. No detections → the UI states “No region was detected by the model at confidence ≥ X”. No mask is drawn.

## 3. Architecture

```
main.py                 entry point (high-DPI, offline env vars, theme, splash-free start)
app/                    main window, navigation, theme engine, settings store, session state
ui/                     one module per page + ui/widgets (viewer, slider compare, histogram, params)
core/                   pure algorithm code — no Qt imports (unit-testable)
  operations.py         registry: every operation = id, stage, params spec, function, explanation
  education.py          educational content for every operation
  history.py            processing history (immutable entries, never overwritten)
workers/                QRunnable workers for processing, model loading and inference
utils/                  conversions, paths, file management, validators
assets/                 SVG icons, QSS template, logo
tests/                  pytest suite (core, metrics, report, GUI smoke test, YOLO pipeline)
build_tools/            PyInstaller spec + Windows build script
```

Key rules enforced in code:
- The original image array is flagged read-only (`arr.flags.writeable = False`); every operation returns a new array.
- Each *Apply* appends a new history entry; previous outputs are never replaced. Any entry can be re-selected as the working image; *Reset to Original* is always available.
- Live preview is debounced and runs on a worker; stale preview results are discarded by request id.
- Connected components and thresholding never claim tumours — labels say “connected regions”.
- Dice/IoU are only computed when a ground-truth mask is loaded.
- “Predicted Mask Area Percentage” is the only area figure, computed from a real mask.

## 4. Pages

Dashboard · Image Workspace · Processing Workspace (10-stage pipeline) · YOLO Segmentation · Comparison · Results & Evaluation · Settings

## 5. Testing strategy

- Unit tests for every algorithm (compared against direct OpenCV calls / mathematical properties).
- Metrics tests with hand-computed Dice/IoU.
- Report generation test (PDF produced and parsed).
- YOLO: missing-weights handling tested; full inference **pipeline** tested with Ultralytics' generic `yolo11n-seg.pt` *only as a code-path test* because the brain weights cannot be downloaded on the build machine. The application itself never substitutes another model.
- GUI smoke test with Qt offscreen platform: start, load, process, navigate every page, screenshots.

## 6. Delivery phases

1–Plan · 2–GUI foundation · 3–DIP algorithms · 4–Visualization · 5–YOLO · 6–Results/PDF · 7–Tests & packaging

## 7. Known limitations of the build environment

- A Windows EXE cannot be produced or tested on Linux (PyInstaller does not cross-compile). The spec file and `build_windows.bat` are provided; **a genuine Windows build and test is still required.**
- Inference with the real brain weights could not be executed here because the weights could not be downloaded. First run on Windows must confirm it (README checklist).
