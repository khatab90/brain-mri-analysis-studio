# UI/UX Refactor — Change Report

Scope: usability and responsive-layout refactor of the existing application. The processing
algorithms, YOLO integration, metrics and report generator (`core/`) were **not modified**.

## 1. Audit — problems found

An automated layout audit (`tests/layout_audit.py`) opened the real application with a real MRI
slice at 10 Windows resolution/scaling combinations (1280×720, 1366×768, 1600×900, 1920×1080 at
the 100 / 125 / 150 % scalings Windows offers for each) and inspected every visible widget.

**Before: 417 issues.** The layout was clean only at 1920×1080 at 100 %.

| Root cause | Effect |
|---|---|
| Fixed widths: navigation 228 px, side panels fixed at 370–390 px, splitter minimums | Processing page needed **1493 px** of width; it overflowed every laptop screen |
| Rigid single rows (4 result images, 4 dashboard stat cards) | Horizontal scrolling and cut-off cards on Results and Dashboard |
| Scroll areas allowed horizontal overflow | Text and buttons cut off at the right edge, e.g. "Clear" was 3 of 59 px visible |
| Viewer headers and segmented buttons squeezed | Clipped titles ("Inp", "Proces", "Side by si") |
| Processing page crowded: 10-stage list + history list + 4 stacked cards | Hard to find controls; the Apply button was often below the fold |
| YOLO page: 5 large cards | Scrolling needed just to reach **Run** |
| Separate Comparison page duplicating Results content | Extra navigation with no functional need |
| Settings: 7 cards incl. library-version and search-path tables | Noise for students |

## 2. What was changed

### Responsive foundation (`ui/widgets/responsive.py`)
- **ResponsivePane**: side-panel width follows the window (≈30 %, clamped). When narrow, the panel moves **below** the main view.
- **FlowGrid**: image and metric grids reduce their column count automatically (4 → 2 → 1).
- **ElidedLabel**: single-line titles show "…" with the full text in a tooltip instead of being clipped.
- **Collapsible** sections and a scroll-only-vertically **SidePanel** that sizes to its content.
- The navigation collapses to an **icon rail** below 1180 logical px. The window opens maximised on small or high-scaling screens. Minimum size is 800 × 480.
- Segmented view buttons switch to **icon-only** when space is short.
- Key/value tables wrap keys and values. Long file names get invisible break points so they wrap instead of overflowing.

### Pages
| Page | Change |
|---|---|
| **Navigation** | 6 sections: Dashboard, Image Workspace, Image Processing, YOLO Segmentation, Results & Evaluation, Settings |
| **Dashboard** | Header, one prominent **Open MRI Image**, **Start Analysis** (disabled with a reason until an image is open), 3 real counters (images, operations, model status), a 5-step **workflow guide** that marks completed steps and highlights the next one, and recent activity |
| **Image Workspace** | Large viewer (zoom in/out, fit, reset to 100 %, wheel zoom, drag pan); one compact info card (file, format, dimensions, channels, size, bit depth, intensity, working image); histogram; *Process* / *Segment* next-step buttons. Panel moves below the image on narrow windows |
| **Image Processing** | Operations grouped as **A Basic Processing · B Enhancement · C Noise Reduction · D Edge Detection · E Segmentation** (Morphology is one entry with an operator selector). Only the selected operation's controls, a short explanation, then **Apply / Reset** (kept visible). Before/After view by default, plus Slider/Original/Result. Result details and "Learn more" (full educational content) are collapsible. History became a **Working image** selector with *Reset to Original*. On narrow windows the operation list becomes a dropdown |
| **YOLO Segmentation** | Numbered steps: **1 Model** (status, device, reload) · **2 Input** (original recommended) · **3 Settings** (confidence; NMS IoU and inference size under *Advanced*) · **4 Run** (pinned, prominent, with progress and errors). Largest area for the image; Original / Mask / Coloured mask / Overlay; 4 key metrics; compact detection table; display and save options in one *Options* menu |
| **Results & Evaluation** | Tabs **Summary & Evaluation · Compare · History**. Responsive 4-image grid (click to enlarge). Compact analysis summary. Ground-truth section shows **Predicted mask** and **Ground truth mask** side by side with large **Dice** and **IoU** scores. The YOLO mask is the default prediction. Export bar: *Generate PDF report*, *Export images* menu, *Report contents* menu |
| **Settings** | YOLO model (folder, device, reload) and Preferences (theme, output folder, default confidence, default mask opacity). Version and licence details collapsed under *About* |

### Removed or simplified UI elements
Separate Comparison page (now a Results tab) · dashboard "About" card, session table and segmentation-count card · 10-stage list (acquisition / YOLO / results entries were navigation, not processing) · processing-history list panel (now the Working-image selector; the full table is in *Results → History*) · YOLO model info table and separate Display/Export cards · default-display-mode setting, library-version table and search-path table · confirmation dialogs after PDF export, "Export all" and device change.

## 3. Functionality preserved
Image loading (all formats, drag & drop) · read-only original · zoom/pan · all 18 DIP operations with identical parameters · live preview · processing history and reset · filter comparison · YOLO loading/inference/masks/overlay · confidence filtering and re-run · no-detection handling · comparison (side by side, slider, grid) · ground-truth loading · Dice/IoU (only with a valid mask) · image exports · PDF report. Thresholds and algorithm defaults are unchanged.

## 4. Tests executed (Linux build machine, Qt offscreen platform)
| Test | Result |
|---|---|
| Automated suite (`pytest tests`) incl. real brain model on a real LGG slice | **57 passed** |
| New: six sections and categories, operation-specific controls | passed |
| New: responsive behaviour (icon navigation, grid columns, dropdown on narrow, panel stacking at 800 × 480) | passed |
| New: zero layout issues on all pages at 1024×497, 1366×689, 1280×641, 1920×1001 and 800×480 logical | passed |
| Full layout audit, 10 configurations × 6 pages | **0 issues** (was 417) |
| Real 150 % device-pixel-ratio rendering (QT_SCALE_FACTOR=1.5) | 0 issues |
| End-to-end GUI workflow: open → process → YOLO → ground truth → Dice/IoU → PDF → export all | passed |
| **Windows (GitHub Actions, windows-latest):** test suite incl. responsive and zero-issue layout tests with Segoe UI | **55 passed**, 2 skipped (they need the generic test weights only available on the build machine) |
| **Windows packaged EXE** `--self-test` on a real MRI slice | **ALL PASSED** (model loaded, 1 tumour region, 250 ms CPU inference) |

## 5. Remaining limitations
- The screenshots come from the Linux renderer (DejaVu Sans, slightly wider than Segoe UI). The same layout tests also passed on Windows with Segoe UI, but no human has yet checked the Windows window by eye.
- Headless Qt on Windows has no font database of its own. The CI points it at `C:\Windows\Fonts` (`QT_QPA_FONTDIR`); without that, text measures about twice as wide as on a real desktop.
- Windows does not offer 150 % scaling for 1280×720 or 1366×768. These were not part of the matrix. The app's minimum (800 × 480 logical) still works through scrolling and stacking.
- Very long result names are elided (full text in tooltips) rather than wrapped in a few compact places (viewer titles, metric captions, comparison list).
