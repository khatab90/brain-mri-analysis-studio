# Brain MRI Analysis Studio

A Windows desktop application for an academic **Digital Image Processing** project on brain MRI.
Students can load MRI slices, run classical DIP operations interactively in a 10-stage pipeline,
look at histograms and comparisons, classify the slice with a **ConvNeXt V2 Tiny** tumour classifier
(glioma · meningioma · pituitary tumour · no tumour) with a **Grad-CAM** explanation, and export
images and a PDF report.

Built with Python · PySide6 · OpenCV · NumPy · Matplotlib · ReportLab · PyTorch/timm · PyInstaller.

> Educational/research software. Model predictions are not ground truth and not a medical diagnosis.

![Image processing workspace](docs/screenshots/processing.png)

---

## 1. Features

| Section | What it does |
|---|---|
| **Dashboard** | Open MRI Image, Start Analysis, real session counters (images, operations, model status), a workflow guide that highlights the next step, recent activity |
| **Image Workspace** | Drag-and-drop or browse (PNG, JPG, JPEG, BMP, TIF, TIFF), image information, histogram. The original is stored **read-only** |
| **Image Processing** | 33 operations in A Brain MRI Tools · B Basic Processing · C Enhancement · D Noise Reduction · E Edge Detection · F Segmentation. Only the selected operation's controls, a short explanation, Apply / Reset, **live preview**, Before/After · Slider · Original · Result views, brain-region histogram, quality measurements, AI check, working-image (history) selector, *Learn* dialog |
| **AI Classification** | Steps: 1 Input (original or working image) · 2 Explanation (Grad-CAM, optional outline of the high-attention area) · 3 Run. Original / Heatmap / Overlay views, prediction, confidence, inference time, and the four class probabilities as bars. Warns when the confidence is low |
| **Results & Evaluation** | Tabs: *Images* (original, processed, Grad-CAM heatmap, overlay) · *Evaluation* (classification summary + optional **known label → Correct / Incorrect**; ground-truth **Dice / IoU** for the DIP masks only with a reference mask) · *Compare* · *History*. PDF report and image export |
| **Settings** | Weights file (the bundled one or the training run's `best.pt`), inference device, theme, output folder, Grad-CAM default and heatmap opacity |

Every screen is fixed: no scrolling and no image zoom at 800×480 up to 1920×1080 and 100–150 % Windows scaling.

### Implemented operations (all real algorithms) — 33 operations in 6 categories

The Image Processing list is an accordion: all categories are shown, only the open one lists its operations.

| Category | Operations and parameters |
|---|---|
| A Brain MRI Tools | **MRI Enhancement Preset** (skull stripping → bias correction → non-local means → brain CLAHE, one click) · **Skull Stripping** (erosion %, threshold scale; brain only / outline / mask) · **Bias Field Correction** (homomorphic filter: γL, γH, cut-off) · **Window / Level** (auto from the brain 1–99 %, or level & width) · **Top-hat Contrast** (I + white − black top-hat) · **Asymmetry Map** (left–right mirror difference, axial slices) |
| B Basic Processing | Grayscale (listed only for colour images) · Normalization (robust percentile 1–99 % or min–max, measured in the brain) · Resizing |
| C Enhancement | Histogram equalization and CLAHE (both optionally brain-only) · Gamma · Log · Unsharp mask / high-boost · Laplacian sharpening · Frequency-domain filter (ideal / Butterworth / Gaussian, low / high pass, filtered spectrum view) |
| D Noise Reduction | Gaussian · Median · Bilateral · **Non-local means** · **Anisotropic diffusion** (Perona–Malik) · *Compare noise filters* (all five side by side) |
| E Edge Detection | Sobel · Canny · Laplacian of Gaussian (zero crossings) |
| F Segmentation | Binary and Otsu thresholding · Morphology · Connected components · **Region growing** (click the seed on the image) · **K-means** tissue clustering — the masks can be scored with Dice / IoU |

**Measurements for every enhancement / denoising step** (Result tab): PSNR and SSIM against the step's input,
entropy and contrast (σ) of the brain region, the estimated noise σ for the denoisers and — when an expert mask is
loaded — the CNR of the tumour against the surrounding brain before → after. **AI check** classifies the image
before and after the step with ConvNeXt and shows how the probabilities changed. The histogram is computed on the
brain region only, so the black background no longer hides the tissue. *Clear history* removes all steps.

Every operation works on the **current working image**: the output of the selected history entry, or the original. Each *Apply* adds a new history entry. Old entries are never overwritten, and any of them can be selected again.

---

## 2. The AI model

`models/convnextv2_brain_tumor_fp16.pt` is the project's own **ConvNeXt V2 Tiny** (timm `convnextv2_tiny`,
ImageNet-22k/1k pretrained), fine-tuned in Google Colab on three public Kaggle brain-MRI datasets
(`masoudnickparvar/brain-tumor-mri-dataset`, `iashiqul/mri-image-based-brain-tumor-classification`,
`iashiqul/brain-tumor-mri-image-classification`) after exact and near-duplicate removal; best epoch 9, chosen on
validation macro-F1. The file holds the weights of the training run's `best.pt` stored as float16 (55.8 MB instead
of 111.6 MB); the app loads them as float32. The application never trains the model and never downloads anything.

**Preprocessing (identical to training):** 8-bit grayscale → zero-pad to a centred square → 256×256 Lanczos →
224×224 antialiased resize → 3 identical channels → ImageNet mean/std.

**Check in CI** ([docs/CLASSIFIER_CHECK.md](docs/CLASSIFIER_CHECK.md)): 961 of the 1,042 test-split images were
re-run through the application's own code. Accuracy 98.02 %, the same predicted class as the training run for
100 % of them, and the float16 copy agrees with float32 on every image. Reported by the training run on all
1,042 test images: accuracy 98.08 %, macro-F1 0.981.

**Grad-CAM** (last ConvNeXt stage) shows which regions raised the score of the predicted class. It is an
explanation aid, **not** a tumour outline, so no tumour area and no Dice/IoU are computed for the AI result.

**Sample images:** `sample_data/classification_examples/` holds 14 test-split images (never used for training),
including two the model gets wrong. `sample_data/lgg_examples/` holds LGG FLAIR slices with expert masks for the
DIP Dice/IoU evaluation. FLAIR slices are **outside** the classifier's training data and it can be confidently
wrong on them (see the check report).

**Limits:** one class per slice; no tumour location or size; only the four classes; trained on public Kaggle
images without patient IDs, so test results may be optimistic; label smoothing (0.1) makes confident predictions
about 90–94 %, and the app warns below 80 %.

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
* `test_io_metrics_report.py`: loading (all formats, Unicode paths, 16-bit TIFF, corrupt files, unsupported formats), history, hand-computed Dice/IoU, classifier preprocessing (PIL-identical grayscale, square padding, Grad-CAM mapping back to the image), both checkpoint layouts, wrong checkpoints, missing model, PDF content
* `test_gui_smoke.py`: drives the real GUI headlessly: navigation, invalid images, a 6-step pipeline with chaining, live preview not being recorded, comparison, ground-truth evaluation, PDF and *Export all*, responsive behaviour and a zero-issue layout audit
* `layout_audit.py`: run `python tests/layout_audit.py out_dir` for screenshots and a clipping/overflow report at every supported resolution and scaling
* `test_classifier_real.py`: with the real weights, re-runs the 14 sample images and checks that the predictions and confidences match the CI check

## Install on Windows

Download `BrainMRIAnalysisStudio-Setup.exe` from the latest release, double-click it → **Next** → **Install**.
It installs for the current user (no administrator rights), adds a **desktop shortcut** and a Start-menu entry,
and can be removed from *Windows Settings → Apps*. A portable zip is published as well.

## 5. Build the Windows EXE

```bat
build_tools\build_windows.bat
```

The script creates a virtual environment, installs **CPU PyTorch** (much smaller EXE; set `BMAS_GPU=1` for the CUDA build), runs the tests, builds with PyInstaller using `build_tools/BrainMRIAnalysisStudio.spec`, and copies `models/`, `sample_data/` and this README into:

```
dist\BrainMRIAnalysisStudio\BrainMRIAnalysisStudio.exe
dist\BrainMRIAnalysisStudio\models\convnextv2_brain_tumor_fp16.pt
```

* One-folder build, no console window (`console=False`), app icon and version info.
* Zip the whole `dist\BrainMRIAnalysisStudio` folder to share it. The target PC does not need Python.
* `BMAS_EXCLUDE_AI=1` builds a lightweight DIP-only version. Its AI Classification page reports that the AI libraries are missing.

### Verify a packaged build

```bat
BrainMRIAnalysisStudio.exe --self-test            REM or: --self-test path\to\mri_slice.png
```

This runs every DIP operation, histogram rendering, comparison composition, PDF generation and the model check (load + one inference if the weights are present). It writes the result to `%APPDATA%\BrainMRIAnalysisStudio\self_test.log`. Unexpected GUI errors are shown in a dialog and appended to `error.log` in the same folder.

### Windows acceptance checklist (do this once on a real Windows PC)

1. `build_windows.bat` finishes and the tests pass.
2. `BrainMRIAnalysisStudio.exe --self-test <real MRI slice>` → `ALL PASSED`, and the log shows ConvNeXt V2 loaded and a prediction.
3. Double-click the EXE: no terminal window appears and the dashboard shows *Model status: Ready*.
4. Load a sample from `classification_examples`, classify it, set the known label, run the DIP pipeline on an LGG slice, load its `_mask.tif`, compute Dice/IoU and export the PDF.
5. Rename `models\convnextv2_brain_tumor_fp16.pt` temporarily and check that the app explains the missing weights instead of crashing.

---

## 6. Project structure

```
main.py                 entry point (offline env, theme, excepthook, --self-test)
app/                    main window, navigation, theme engine, settings, session state, report builder
ui/                     dashboard, image workspace, processing workspace, AI classification, results (+ comparison tab), settings
ui/widgets/             image viewer, slider compare, histogram, parameter panel, cards, icons, responsive layouts
core/                   Qt-free algorithms: loader, preprocessing, enhancement, filtering, edges, thresholding,
                        morphology, connected components, classification (ConvNeXt V2 + Grad-CAM), metrics, report, education
workers/                QThreadPool workers (processing pool, single-thread model pool)
utils/                  paths (frozen-aware), Unicode-safe file I/O, conversions, validators
assets/                 SVG icons, logo, .ico, QSS theme template, DejaVu fonts for the PDF
build_tools/            PyInstaller spec, version info, Windows build script, icon/sample generators,
                        prepare_classifier.py + classifier_ref/ (split manifest, training-run predictions)
models/                 convnextv2_brain_tumor_fp16.pt
sample_data/            classification test-split samples, LGG slices + masks, synthetic phantoms
tests/                  pytest suite
docs/                   implementation plan and screenshots
```

## 7. Academic correctness rules built into the code

* The original image is a read-only NumPy array; operations always return new arrays.
* Thresholding and connected components are never presented as tumour detection, and the comparison labels separate *Traditional DIP* from *AI prediction*.
* No mock or fabricated results. The classifier's output is shown as probabilities of a model, with a low-confidence warning, never as a diagnosis.
* Grad-CAM is labelled as model attention, never as a tumour outline; no tumour area is derived from it.
* Dice and IoU are computed **only** against a user-supplied reference mask, with a size check.
* Progress bars are indeterminate busy indicators during real work. No fake percentages are shown.

## 8. Current status

| Item | Status |
|---|---|
| All DIP stages, live preview, history, histograms, comparison, results, PDF, settings | Implemented and tested |
| ConvNeXt V2 classifier | Weights verified in CI against the training run (961 test images, 100 % same class, 98.02 % accuracy) |
| Automated tests | 62 passed on the Linux build machine with the real weights, including the end-to-end GUI test of the AI page and the layout audit (0 issues at 60 page/size combinations) |
| Windows EXE | Built and tested by `.github/workflows/build-windows.yml` (tests + packaged self-test with the real model) |
| CUDA inference | Code path present but untested (no GPU on the build machine) |

## 9. Licences

* The classifier weights were trained by the project owner; the base network comes from timm (Apache-2.0) and the
  ConvNeXt V2 ImageNet weights are released by Meta under CC-BY-NC 4.0 (non-commercial).
* Sample images: Kaggle `masoudnickparvar/brain-tumor-mri-dataset` (CC0) and the Kaggle LGG MRI segmentation dataset.
* DejaVu fonts (`assets/fonts`): Bitstream Vera / DejaVu licence (see `DejaVu-LICENSE.txt`).
* Icons and logo were drawn for this project (`build_tools/make_icons.py`).
