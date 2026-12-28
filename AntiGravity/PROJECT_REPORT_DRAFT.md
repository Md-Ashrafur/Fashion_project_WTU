# Transfer Learning with Convolutional Neural Networks for 10-Class Clothing Image Classification, with a Classical SVM Baseline

**Author:** [Student name]
**Programme:** MSc Artificial Intelligence, Wuhan Textile University
**Status:** Draft. Items marked `[RESULT: ...]` are not yet available and must be filled in from the experiments.

---

## Abstract

This report studies the classification of clothing images into ten categories (Dress, Hoodie, Jacket, Leggings, Robe, Romper, Shorts, Skirt, Sweater and Sweatpants) using a small custom dataset of 472 images. We fine-tune three ImageNet-pretrained convolutional neural networks (ResNet18, ResNet50 and EfficientNet-B0) and compare them with a classical baseline. The baseline uses a frozen ResNet18 as a feature extractor followed by a Support Vector Machine (SVM) with an RBF kernel. The data are divided with a stratified 70/15/15 split (seed 42). Models are evaluated with accuracy, macro-averaged F1, per-class metrics and confusion matrices. The best model reached a test accuracy of [RESULT: best model name and test accuracy] and a macro F1 of [RESULT: macro F1]. The SVM baseline reached [RESULT: SVM test accuracy]. [RESULT: one-sentence summary of the main finding and the most confused classes]. Because the dataset and test set are small, the results should be interpreted with caution.

**Keywords:** image classification, transfer learning, ResNet, EfficientNet, support vector machine, clothing recognition

---

## 1 Introduction

Automatic recognition of clothing categories is a common image classification task. Visually similar garments make it difficult, for example hooded and non-hooded tops, or trousers and shorts. Training deep networks from scratch typically requires large amounts of data. With a small dataset, transfer learning from models pretrained on ImageNet is a common alternative.

This project asks two questions on a custom 10-class clothing dataset:

1. How do fine-tuned pretrained CNNs (ResNet18, ResNet50, EfficientNet-B0) perform on this dataset?
2. How do they compare with a classical baseline, an SVM trained on frozen CNN features?

The main model is ResNet18 (He et al., 2016). ResNet50 and EfficientNet-B0 (Tan and Le, 2019) serve as comparison models. [RESULT: statement of main contribution or finding, to be written after experiments]

---

## 2 Dataset

### 2.1 Description
The dataset is a custom collection of clothing images stored in one folder per class (ImageFolder structure), where the folder name is the class label. It contains 10 classes and 472 `.jpg` images in total.

**Table: Number of images per class**

| Class | Images |
|---|---|
| Dress | 43 |
| Hoodie | 62 |
| Jacket | 56 |
| Leggings | 45 |
| Robe | 33 |
| Romper | 51 |
| Shorts | 46 |
| Skirt | 39 |
| Sweater | 38 |
| Sweatpants | 59 |
| **Total** | **472** |

The largest class (Hoodie, 62) is about 1.9 times the size of the smallest (Robe, 33), so the class imbalance is mild.

### 2.2 Data characteristics
- **Resolution:** Image resolutions vary widely, from about 137x300 to 2000x2667 pixels. Only a sample of images was inspected, and full resolution statistics were not computed for all images.
- **File size:** The average file size differs strongly between classes, about 6-8 KB for some classes and 145-190 KB for others. This may indicate differences in image source or quality, which could introduce bias (see Section 8).
- **Visual similarity:** Some classes are visually similar: Hoodie/Sweater/Jacket, Leggings/Sweatpants/Shorts and Dress/Skirt/Romper/Robe.

### 2.3 Data quality checks
- Corrupt-file check: performed with PIL image verification. [RESULT: number of corrupt files found, if any]
- Duplicate check: [RESULT: number of duplicate groups]

---

## 3 Preprocessing and Data Split

### 3.1 Split
All images were converted to RGB. The data were divided with a stratified split of 70% training, 15% validation and 15% test, using random seed 42. Stratification keeps the class proportions the same in every subset. The split was saved to a manifest file so that all experiments use the same split.

**Table 1: Dataset split counts per class.** [RESULT: per-class counts for train, validation and test]

### 3.2 Transforms
| Subset | Transforms |
|---|---|
| Training | RandomResizedCrop to 224x224 (scale 0.7-1.0), random horizontal flip, ColorJitter (brightness 0.2, contrast 0.2, saturation 0.2) |
| Validation and test | Resize to 256, CenterCrop to 224 |

All subsets were normalized with the ImageNet mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225].

---

## 4 Models

### 4.1 Fine-tuned CNNs
- **ResNet18** (He et al., 2016), the main model. It was pretrained on ImageNet, and its final fully connected layer was replaced with a layer of 10 outputs. All layers were fine-tuned.
- **ResNet50** (He et al., 2016), a comparison model, trained with the same procedure.
- **EfficientNet-B0** (Tan and Le, 2019), a comparison model, trained with the same procedure.

### 4.2 Classical baseline
A frozen, ImageNet-pretrained ResNet18 was used as a feature extractor, giving 512 features per image. The features were standardized with a StandardScaler and classified with an RBF-kernel Support Vector Machine (SVC). The regularization parameter C was chosen from {0.1, 1, 10} using the validation set only.

---

## 5 Training Setup

| Item | Setting |
|---|---|
| Loss | Cross-entropy with label smoothing 0.1 |
| Optimizer | AdamW (Loshchilov and Hutter, 2019), learning rate 3e-4, weight decay 1e-2 |
| LR schedule | Cosine annealing over 15 epochs |
| Batch size | 32 (16 if memory was insufficient) |
| Precision | Mixed precision (float16 autocast with GradScaler) |
| Model selection | Checkpoint with the best validation accuracy |
| Test evaluation | Once, after training, using the selected checkpoint |
| Hardware | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), Windows |
| Software | PyTorch 2.16.0 with CUDA, JupyterLab |

Mixed precision was used to fit training within the 8 GB of GPU memory.

---

## 6 Evaluation Metrics

Models are evaluated with:
- accuracy,
- macro-averaged F1 score,
- per-class precision, recall and F1,
- the confusion matrix,
- training and validation learning curves.

Macro-averaging gives each class equal weight, which is appropriate given the mild class imbalance.

---

## 7 Experiments and Results

### 7.1 Model comparison

**Table 2: Model comparison**

| Model | Best validation accuracy | Test accuracy | Macro F1 | Training time |
|---|---|---|---|---|
| ResNet18 (fine-tuned) | [RESULT] | [RESULT] | [RESULT] | [RESULT] |
| ResNet50 (fine-tuned) | [RESULT] | [RESULT] | [RESULT] | [RESULT] |
| EfficientNet-B0 (fine-tuned) | [RESULT] | [RESULT] | [RESULT] | [RESULT] |
| SVM on ResNet18 features | [RESULT] | [RESULT] | [RESULT] | [RESULT] |

### 7.2 Learning curves
**Figure 1: Training and validation curves for each model.** [RESULT: figure reference and observations]

### 7.3 Confusion matrix
**Figure 2: Confusion matrix of the best model on the test set.** [RESULT: observations on confused class pairs]

### 7.4 Per-class performance

**Table 3: Per-class precision, recall and F1 of the best model**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Dress | [RESULT] | [RESULT] | [RESULT] |
| Hoodie | [RESULT] | [RESULT] | [RESULT] |
| Jacket | [RESULT] | [RESULT] | [RESULT] |
| Leggings | [RESULT] | [RESULT] | [RESULT] |
| Robe | [RESULT] | [RESULT] | [RESULT] |
| Romper | [RESULT] | [RESULT] | [RESULT] |
| Shorts | [RESULT] | [RESULT] | [RESULT] |
| Skirt | [RESULT] | [RESULT] | [RESULT] |
| Sweater | [RESULT] | [RESULT] | [RESULT] |
| Sweatpants | [RESULT] | [RESULT] | [RESULT] |

---

## 8 Analysis and Discussion

### 8.1 Class confusion
Section 2.2 listed groups of visually similar classes: Hoodie/Sweater/Jacket, Leggings/Sweatpants/Shorts and Dress/Skirt/Romper/Robe. The confusion matrix will show whether the errors follow these groups. The most frequently confused pairs were [RESULT: class pairs and counts]. [RESULT: whether these agree with the expected similar groups]

### 8.2 Fine-tuned CNNs versus the SVM baseline
The comparison between the fine-tuned CNNs and the SVM baseline is based on Table 2. The best fine-tuned CNN differed from the SVM baseline by [RESULT: difference in test accuracy and macro F1]. [RESULT: interpretation, including whether the difference is large relative to the noise expected from a test set of about 70 images]

### 8.3 Overfitting
Overfitting is assessed by comparing the training and validation curves in Figure 1. [RESULT: observed gap between training and validation accuracy and loss for each model, and the epoch at which the best checkpoint was selected]

### 8.4 Planned analysis: Grad-CAM
Grad-CAM visualization is planned to check which image regions the models use for their decisions. It has not yet been performed (future work).

---

## 9 Limitations

- **Small dataset.** With 472 images, results may vary with a different split or dataset.
- **Small test set.** The test set contains about 70 images (about 5 per class), so individual metrics are noisy.
- **Single split.** Only one stratified split was used, with no k-fold cross-validation.
- **Possible source and quality bias.** The large differences in average file size between classes suggest that image source or quality may differ by class. A model could partly use such cues instead of the clothing itself.
- **Cropping.** RandomResizedCrop and CenterCrop may remove parts of the edges of very tall or wide images. Padding was not used.
- **Limited experiments.** Hardware and time limits restricted the number of experiments.

---

## 10 Conclusion and Future Work

### 10.1 Conclusion
This project compared fine-tuned ResNet18, ResNet50 and EfficientNet-B0 with an SVM baseline on a 10-class clothing dataset of 472 images. The best model was [RESULT: model name], with a test accuracy of [RESULT] and a macro F1 of [RESULT]. [RESULT: summary of how fine-tuned CNNs compared with the SVM baseline] [RESULT: summary of the main confusions]. Given the limitations in Section 9, these findings are preliminary.

### 10.2 Future work
- Grad-CAM visualization.
- k-fold cross-validation for more reliable estimates.
- Duplicate removal and dataset cleaning.
- Larger and more balanced datasets.
- Stronger pretrained feature extractors such as DINOv2 or CLIP.

---

## References

- He, K., Zhang, X., Ren, S. and Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
- Tan, M. and Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *Proceedings of the 36th International Conference on Machine Learning (ICML)*.
- Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay Regularization. *International Conference on Learning Representations (ICLR)*.
