# ConvNeXt V2 classifier — preparation check

Measured automatically in CI by `build_tools/prepare_classifier.py`. No training took place.

## Checkpoint

- Source: training run `best.pt` (111.6 MB), SHA-256 `a25054d408db804a63609846e2f3d6516fa433b84a328d089cbab4ac83f142d1`
- Architecture: `convnextv2_tiny.fcmae_ft_in22k_in1k`, best epoch 9, input 224 px
- Classes: Glioma, Meningioma, No Tumor, Pituitary Tumor
- Split manifest matches the checkpoint: yes
- Application copy: `convnextv2_brain_tumor_fp16.pt` (55.8 MB, float16 storage), SHA-256 `8fdcf3cec7a92ad54cb9e412b1e1ff5a7adf3e88671e3e5526a484af0ed99546`

## Test-split images re-run through the application's preprocessing

- Test split: 1042 images; available from the public Kaggle dataset and matched by path: 961 (file SHA-256 identical: 961)
- Accuracy, application pipeline, original fp32 weights: 98.02 %
- Accuracy, application pipeline, fp16 copy: 98.02 %
- Accuracy of the training run's own predictions on the same images: 98.02 %
- Same predicted class as the training run: 100.00 % (median max probability difference 0.0000)
- fp16 copy vs fp32: same class 100.00 %, max probability difference 0.0066
- CPU time (batched, CI runner): 242.6 ms / image

Confusion matrix (fp16 copy; rows = true, columns = predicted: Glioma, Meningioma, No Tumor, Pituitary):

| | Glioma | Meningioma | No Tumor | Pituitary |
|---|---|---|---|---|
| Glioma | 252 | 4 | 0 | 0 |
| Meningioma | 2 | 247 | 0 | 2 |
| No Tumor | 3 | 0 | 197 | 0 |
| Pituitary Tumor | 1 | 4 | 3 | 246 |

Sample images copied to `sample_data/classification_examples`:

- `glioma_Tr-gl_522.jpg` — true glioma, model glioma (92.0 %)
- `glioma_Tr-gl_1391.jpg` — true glioma, model glioma (92.4 %)
- `glioma_Te-gl_349.jpg` — true glioma, model glioma (93.2 %)
- `meningioma_Tr-me_1171.jpg` — true meningioma, model meningioma (90.5 %)
- `meningioma_Tr-me_531.jpg` — true meningioma, model meningioma (92.7 %)
- `meningioma_Tr-me_654.jpg` — true meningioma, model meningioma (90.6 %)
- `notumor_Te-no_252.jpg` — true notumor, model notumor (92.7 %)
- `notumor_Tr-no_560.jpg` — true notumor, model notumor (91.8 %)
- `notumor_Tr-no_1145.jpg` — true notumor, model notumor (92.4 %)
- `pituitary_Tr-pi_396.jpg` — true pituitary, model pituitary (35.9 %)
- `pituitary_Te-pi_48.jpg` — true pituitary, model pituitary (93.3 %)
- `pituitary_Tr-pi_1283.jpg` — true pituitary, model pituitary (94.0 %)
- `misclassified_glioma_Te-gl_275.jpg` — true glioma, model meningioma (75.9 %)
- `misclassified_pituitary_Tr-pi_1399.jpg` — true pituitary, model meningioma (37.1 %)

## LGG FLAIR slices (different MRI sequence and dataset — outside the training data)

Shown for information only; these slices are not part of the classifier's data.

- `TCGA_FG_5962_20000626_24.tif` → meningioma (92.8 %)
- `TCGA_FG_5962_20000626_25.tif` → meningioma (91.5 %)
- `TCGA_HT_7473_19970826_12.tif` → meningioma (89.8 %)
- `TCGA_HT_7473_19970826_16.tif` → glioma (93.9 %)
- `TCGA_HT_7473_19970826_20.tif` → glioma (94.8 %)
- `TCGA_HT_7473_19970826_3.tif` → meningioma (94.3 %)
