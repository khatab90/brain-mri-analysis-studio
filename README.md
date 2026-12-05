# Brain MRI Analysis Studio

A Windows desktop application for an academic **Digital Image Processing** project on brain MRI.
Students can load MRI slices, run classical DIP operations interactively in a 10-stage pipeline,
look at histograms and comparisons, run a **pretrained YOLO11m-seg** tumour-segmentation model,
and export images and a PDF report.

Built with Python · PySide6 · OpenCV · NumPy · Matplotlib · ReportLab · Ultralytics/PyTorch · PyInstaller.

> Educational/research software. Model predictions are not ground truth and not a medical diagnosis.

![YOLO segmentation with the real model](docs/screenshots/06_yolo_real_model.png)

---

## 1. Features

| Area | What it does |
|---|---|
| **Dashboard** | Real session counters (images, operations, segmentation runs), model status and setup instructions when the weights are missing, last opened image, recent exports, quick actions |
| **Image Workspace** | Drag-and-drop or browse (PNG, JPG, JPEG, BMP, TIF, TIFF), zoom / fit / 100 % / pan, file and channel info, 16-bit TIFF support, histogram. The original is stored **read-only** |
| **Processing Workspace** | 10-stage pipeline · parameter sliders · debounced **live preview** on a worker thread · Original / Processed / Side-by-side / Slider views · before/after histogram · result information · processing history with *Reset to Original* · **Educational mode** for every operation |
| **YOLO Segmentation** | Loads `yolov11-seg-brain.pt` locally, CPU or CUDA, confidence / NMS IoU / inference size, mask opacity, Original / Mask / Coloured mask / Overlay, detection table, inference time, device. States clearly when no region is detected and draws no mask |
| **Comparison** | Side by side (linked zoom), slider, multi-stage grid; every result is labelled *Original*, *Traditional DIP* or *AI prediction* |
| **Results & Report** | Mask area in pixels and **Predicted Mask Area Percentage** (only when a mask exists) · **Dice / IoU / precision / recall only when you load a ground-truth mask** · history table · image exports · structured **PDF report** |
| **Settings** | Theme (Dark Medical Studio default, Light Clinical), display mode, YOLO defaults, model folder, device, export folder, application info. Saved locally in `%APPDATA%\BrainMRIAnalysisStudio\settings.json` |

### Implemented DIP operations (all real algorithms)

| Stage | Operations and parameters |
|---|---|
| 1 Acquisition | Copies the original and reports its statistics |
| 2 Preprocessing | Grayscale (BT.601 / average; already-gray input is kept as is) · Min-max normalization [a, b] · Resizing (W, H, keep aspect, 5 interpolations) |
| 3 Enhancement | Histogram equalization · CLAHE (clip limit, tile grid) |
| 4 Noise reduction | Gaussian (kernel, σ) · Median (kernel) · Bilateral (d, σ colour, σ space) · *Compare all three* view |
| 5 Edge detection | Sobel (Gx, Gy, magnitude; kernel 1–7) · Canny (low/high thresholds, aperture, L2) |
| 6 Thresholding | Binary (T, invert) · Otsu (reports T*, class weights, means, σ²_B) |
| 7 Morphology | Erosion · Dilation · Opening · Closing (kernel shape, size, iterations) |
| 8 Connected components | 4/8-connectivity, minimum area, boxes, labels, a table of areas, boxes and centroids. These are labelled as *connected regions*, never tumours |
| 9 YOLO segmentation | Pretrained YOLO11m-seg (single class `tumor`) |
| 10 Results & evaluation | Measurements, ground-truth metrics, report |

Every operation works on the **current working image**: the output of the selected history entry, or the original. Each *Apply* adds a new history entry. Old entries are never overwritten, and any of them can be selected again.

---

## 2. Pretrained model setup (one-time)

The model is **not** included in this source package and is **never downloaded automatically**.

1. Open <https://huggingface.co/shahriarhd/brain-scan-ai-yolov11-seg> → *Files and versions*.
2. Download **`yolov11-seg-brain.pt`**.
3. Put it in the `models/` folder (next to `main.py` when running from source, or next to `BrainMRIAnalysisStudio.exe` in the built app).
   You can also pick any folder in **Settings → Model directory**.

Model card facts: YOLO11m-seg, one class (`0: tumor`), trained at **256 × 256** on the Kaggle LGG brain-MRI segmentation dataset, AGPL-3.0. The app uses `imgsz=256` by default. It reads class names from the checkpoint and never assumes extra classes. It does not train, fine-tune or modify the model.

**Test images:** `sample_data/lgg_examples/` contains real slices from the *Kaggle LGG MRI Segmentation* dataset (the dataset the model was trained on), together with their expert `_mask.tif` files. Use them to try the inference and the Dice/IoU evaluation. `sample_data/synthetic_phantom_*.png` are synthetic images for demonstrating the DIP stages only.

**Model check:** on 168 real slices from 5 patients the model found tumour in 66 of 68 tumour slices, raised 1 false alarm in 100 tumour-free slices, and reached a mean Dice of 0.877 (≈160 ms per slice on CPU). Because the model was trained on a random split of the same dataset, this confirms that it works; it is not an independent accuracy result. See [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md) and run `build_tools/evaluate_lgg.py` on more data.

---

## 3. Run from source (Windows)

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt
python main.py
```

For an NVIDIA GPU, install the CUDA build of PyTorch from <https://pytorch.org> instead. The app picks `cuda:0` automatically when it is available, and you can force CPU in Settings.

## 4. Tests

```bat
python -m pytest -q tests
```

* `test_processing.py`: every algorithm, checked against direct OpenCV calls and mathematical properties (monotonic normalization, odd kernels, connectivity, opening/closing behaviour, input never modified, …)
* `test_io_metrics_report.py`: loading (all formats, Unicode paths, 16-bit TIFF, corrupt files, unsupported formats), history, hand-computed Dice/IoU, overlays, empty predictions, missing model, PDF content
* `test_gui_smoke.py`: drives the real GUI headlessly: navigation, invalid images, a 6-step pipeline with chaining, live preview not being recorded, comparison, ground-truth evaluation, PDF and *Export all*
* `test_yolo_pipeline.py`: brain-model tests run automatically when `models/yolov11-seg-brain.pt` exists. Set `BRAIN_MRI_TEST_IMAGE=path\to\slice.tif` to also test inference. Setting `YOLO_PIPELINE_TEST_WEIGHTS=yolo11n-seg.pt` runs the same load → predict → mask → overlay code path with any Ultralytics segmentation checkpoint. This is a **code-path test only**; the app itself never swaps in another model.

## 5. Build the Windows EXE

```bat
build_tools\build_windows.bat
```

The script creates a virtual environment, installs **CPU PyTorch** (much smaller EXE; set `BMAS_GPU=1` for the CUDA build), runs the tests, builds with PyInstaller using `build_tools/BrainMRIAnalysisStudio.spec`, and copies `models/`, `sample_data/` and this README into:

```
dist\BrainMRIAnalysisStudio\BrainMRIAnalysisStudio.exe
dist\BrainMRIAnalysisStudio\models\yolov11-seg-brain.pt   (copied if present)
```

* One-folder build, no console window (`console=False`), app icon and version info.
* Zip the whole `dist\BrainMRIAnalysisStudio` folder to share it. The target PC does not need Python.
* `BMAS_EXCLUDE_AI=1` builds a lightweight DIP-only version. Its YOLO page reports that the AI libraries are missing.

### Verify a packaged build

```bat
BrainMRIAnalysisStudio.exe --self-test            REM or: --self-test path\to\mri_slice.png
```

This runs every DIP operation, histogram rendering, comparison composition, PDF generation and the model check (load + one inference if the weights are present). It writes the result to `%APPDATA%\BrainMRIAnalysisStudio\self_test.log`. Unexpected GUI errors are shown in a dialog and appended to `error.log` in the same folder.

### Windows acceptance checklist (do this once on a real Windows PC)

1. `build_windows.bat` finishes and the tests pass.
2. `BrainMRIAnalysisStudio.exe --self-test <real MRI slice>` → `ALL PASSED`, and the log shows the model loaded with classes `{0: 'tumor'}`.
3. Double-click the EXE: no terminal window appears and the dashboard shows *Model status: Ready*.
4. Load a Kaggle LGG slice, run the pipeline, run YOLO, load its `_mask.tif` as ground truth, compute Dice/IoU and export the PDF.
5. Rename `models\yolov11-seg-brain.pt` temporarily and check that the app explains the missing weights instead of crashing.

---

## 6. Project structure

```
main.py                 entry point (offline env, theme, excepthook, --self-test)
app/                    main window, navigation, theme engine, settings, session state, report builder
ui/                     dashboard, image workspace, processing workspace, YOLO, comparison, results, settings
ui/widgets/             image viewer (zoom/pan/link), slider compare, histogram, parameter panel, cards, icons
core/                   Qt-free algorithms: loader, preprocessing, enhancement, filtering, edges, thresholding,
                        morphology, connected components, segmentation (YOLO), metrics, report, education
workers/                QThreadPool workers (processing pool, single-thread YOLO pool)
utils/                  paths (frozen-aware), Unicode-safe file I/O, conversions, validators
assets/                 SVG icons, logo, .ico, QSS theme template, DejaVu fonts for the PDF
build_tools/            PyInstaller spec, version info, Windows build script, icon/sample generators
models/                 put yolov11-seg-brain.pt here
sample_data/            synthetic phantoms (not real MRI)
tests/                  pytest suite
docs/                   implementation plan and screenshots
```

## 7. Academic correctness rules built into the code

* The original image is a read-only NumPy array; operations always return new arrays.
* Thresholding and connected components are never presented as tumour detection, and the comparison labels separate *Traditional DIP* from *AI prediction*.
* No mock or fabricated results. If the model finds nothing, the UI and the report say so, and no mask file is written.
* "Predicted Mask Area Percentage" is computed only from a real mask and is never called a tumour volume.
* Dice and IoU are computed **only** against a user-supplied reference mask, with a size check.
* Progress bars are indeterminate busy indicators during real work. No fake percentages are shown.

## 8. Current status

| Item | Status |
|---|---|
| All DIP stages, live preview, history, histograms, comparison, results, PDF, settings | Implemented and tested |
| Automated tests | 54 passed, 0 skipped on the Linux build machine (including the real brain-model tests) |
| Real model `yolov11-seg-brain.pt` | Loaded (YOLO11m-seg, class `tumor`). Tested on 168 real LGG slices and through the full GUI: inference, overlay, ground-truth Dice/IoU and PDF export ([example report](docs/example_report.pdf)) |
| No-detection handling | Tested on a real tumour-free slice: 0 regions, no mask drawn |
| Windows EXE | **Built and tested on Windows (GitHub Actions, windows-latest)**: all tests passed, then `BrainMRIAnalysisStudio.exe --self-test` on a real MRI slice passed (model loaded, tumour found, 116 ms CPU inference). Workflow: `.github/workflows/build-windows.yml` |
| CUDA inference | Code path present but untested (no GPU on the build machine) |

## 9. Licences

* Ultralytics YOLO and the pretrained weights are **AGPL-3.0**. If you distribute the app with them, AGPL terms apply to the distribution.
* DejaVu fonts (`assets/fonts`): Bitstream Vera / DejaVu licence (see `DejaVu-LICENSE.txt`).
* Icons and logo were drawn for this project (`build_tools/make_icons.py`).
