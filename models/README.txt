Classifier weights used by the application:

    convnextv2_brain_tumor_fp16.pt

Model: ConvNeXt V2 Tiny (timm "convnextv2_tiny", ImageNet-22k/1k pretrained), fine-tuned by the project
owner in Google Colab on three public Kaggle brain-MRI datasets. 4 classes: glioma, meningioma,
no tumour, pituitary tumour. Input 224 x 224 (grayscale slice padded to a square, repeated to 3 channels).
Best epoch chosen on validation macro-F1. Reported test accuracy of the training run: 98.08 %
(1,042 de-duplicated test images).

This file holds exactly the weights of the training run's best.pt, stored as float16 to halve the size;
the application loads them as float32. docs/CLASSIFIER_CHECK.md shows the check that the copy and the
application's preprocessing reproduce the training run's predictions.

You may also select the original best.pt from the training run in Settings -> Weights file.
The application never trains the model and never downloads anything; it works offline.
Research/educational prototype - not a medical device.
