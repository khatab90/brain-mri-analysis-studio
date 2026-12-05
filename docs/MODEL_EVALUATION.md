# Pretrained model check — Brain Scan AI YOLO11m-seg

Run on 2026-12-05 with the application's own code (`core.segmentation.ModelManager`, `core.metrics.evaluate`),
CPU only, confidence 0.25, NMS IoU 0.70, inference size 256.

## Checkpoint
| Property | Value |
|---|---|
| File | `yolov11-seg-brain.pt`, 45.1 MB, SHA-256 `939076ddf87de86d537b7609a2f5c7f3d1c5256445dc0be73c3f838b0c386fa4` |
| Architecture | `yolo11m-seg.yaml` (scale m), 22,359,987 parameters |
| Task / classes | segment / `{0: 'tumor'}` |
| Training arguments stored in the checkpoint | imgsz 256, 100 epochs |

## Data
168 slices from 5 patients of the LGG MRI Segmentation dataset (kaggle_3m), one patient from each of five
institutions: TCGA_CS_4941, TCGA_DU_5849, TCGA_EZ_7264, TCGA_FG_5962, TCGA_HT_7473.
68 slices contain tumour according to the expert mask, 100 do not.

## Results
| Metric | Value |
|---|---|
| Tumour slices detected | 66 / 68 |
| False alarms on tumour-free slices | 1 / 100 |
| Mean Dice (tumour slices) | 0.877 (median 0.925) |
| Mean IoU (tumour slices) | 0.806 |
| Mean inference time | ≈ 150–170 ms per slice (CPU) |

| Patient | Tumour slices | Mean Dice |
|---|---|---|
| TCGA_CS_4941 | 8 | 0.758 |
| TCGA_DU_5849 | 13 | 0.923 |
| TCGA_EZ_7264 | 6 | 0.911 |
| TCGA_FG_5962 | 26 | 0.915 |
| TCGA_HT_7473 | 15 | 0.821 |

Misses: TCGA_CS_4941 slice 18 (74-pixel tumour) and TCGA_HT_7473 slice 24 (376 px), both at the tumour's edge.
False alarm: TCGA_EZ_7264 slice 7 (confidence 0.28, just above the 0.25 threshold).
Per-slice values: `lgg_eval_5_patients.csv`.

## Important limitation
The model card says the model was trained on a random 80/20 split of this same dataset. The split is not
published, so some or all of these slices may have been in the training set. **These numbers are a functional
check that the model and the app work correctly, not an independent accuracy measurement.** For a fair test,
use MRI slices from a different source.

Re-run on any folder of slices + masks:
`python build_tools/evaluate_lgg.py path/to/kaggle_3m --csv results.csv`
