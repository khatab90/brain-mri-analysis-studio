Real brain MRI examples (with expert masks) from the LGG MRI Segmentation dataset
==============================================================================

Files: TCGA_<patient>_<slice>.tif       = MRI slice (256 x 256, 3 channels: pre-contrast,
                                           FLAIR and post-contrast sequences stored as R, G, B)
       TCGA_<patient>_<slice>_mask.tif  = expert tumour annotation (ground truth)

Slices 16, 12 and 20 of TCGA_HT_7473 contain tumour. Slice 3 has none (its mask is empty).
Load a slice in the app, run YOLO, then in "Results & Report" load the matching _mask.tif as
ground truth to compute Dice and IoU.

Source and attribution
  Kaggle "Brain MRI segmentation" (lgg-mri-segmentation, kaggle_3m) by M. Buda.
  Images: The Cancer Imaging Archive (TCIA), TCGA-LGG collection. Masks: Buda et al.
  M. Buda, A. Saha, M. A. Mazurowski, "Association of genomic subtypes of lower-grade gliomas
  with shape features automatically extracted by a deep learning algorithm",
  Computers in Biology and Medicine, 2019.
  For academic, non-commercial use with attribution.

Note: the pretrained YOLO model was trained on a random 80/20 split of this same dataset,
so these slices may have been seen during training.
