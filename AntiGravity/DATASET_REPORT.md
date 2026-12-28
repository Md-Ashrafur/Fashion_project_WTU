# Dataset Report: Fashion Clothing Image Classification

(Copy-paste this whole file into a new ML thread as context.)

## 1. Overview
- **Dataset type:** Image dataset, multi-class image classification (supervised)
- **Domain:** Fashion / clothing product photos (e-commerce style)
- **Location:** `C:\Users\mdony\Downloads\Fashion_Project\AntiGravity`
- **Structure:** ImageFolder style. Folder name = class label. No CSV or annotation file.
- **Format:** `.jpg` only. File names are `img_00000001.jpg` and so on, numbered per class.
- **Total images:** 472
- **Number of classes:** 10

```
AntiGravity/
├── Dress/       (43)
├── Hoodie/      (62)
├── Jacket/      (56)
├── Leggings/    (45)
├── Robe/        (33)
├── Romper/      (51)
├── Shorts/      (46)
├── Skirt/       (39)
├── Sweater/     (38)
└── Sweatpants/  (59)
```

## 2. Class distribution
| Class | Images | Avg file size (KB) | Sample resolutions (WxH) |
|---|---|---|---|
| Dress | 43 | 80 | 330x484, 200x250, 391x600 |
| Hoodie | 62 | 11 | 300x300 |
| Jacket | 56 | 8 | 235x300, 257x300, 200x250 |
| Leggings | 45 | 47 | 750x1101, 978x1436, 320x473 |
| Robe | 33 | 8 | 200x250, 248x300, 150x300 |
| Romper | 51 | 145 | 330x484, 300x300 |
| Shorts | 46 | 190 | 750x1101, 738x700, 214x170 |
| Skirt | 39 | 46 | 750x1101, 261x600, 236x346 |
| Sweater | 38 | 164 | 750x1101, 340x270, 2000x2667 |
| Sweatpants | 59 | 6 | 300x300, 209x300, 137x300 |

- Smallest class: Robe (33). Largest class: Hoodie (62). Ratio is about 1.9x, so imbalance is mild.
- Only the first 3 images per class were checked for resolution. Full resolution stats are not computed yet.

## 3. Observed issues and risks
1. **Very small dataset.** About 47 images per class on average. Training from scratch will overfit.
2. **Inconsistent image sizes.** Range is about 137x300 to 2000x2667. Resize to a fixed size is required (e.g. 224x224).
3. **Source and quality bias.** Average file size differs a lot between classes (6-8 KB for Jacket, Robe and Sweatpants; 145-190 KB for Romper, Shorts and Sweater). A model may learn image quality or source instead of the clothing. Normalize this with resize, JPEG re-compression and augmentation.
4. **Visually similar classes** that are likely to be confused:
   - Hoodie, Sweater, Jacket
   - Leggings, Sweatpants, Shorts
   - Dress, Skirt, Romper, Robe
5. **Not yet checked:** duplicates, corrupt files, grayscale or CMYK images, background type (model-worn vs flat-lay), watermarks and label noise.

## 4. Suggested preprocessing
- Convert to RGB, resize to 224x224 (keep aspect ratio with padding, or resize then center crop).
- Normalize with ImageNet mean and std (if using pretrained models).
- Stratified split: 70/15/15 or 80/20, with a fixed seed. Use stratified k-fold (k=5) for a more reliable estimate given the small size.
- Augmentation: random flip, rotation (about 15°), random resized crop, color jitter, light blur or JPEG compression to reduce the quality bias.
- Remove duplicates before splitting to avoid data leakage.
- Use class weights, or a weighted sampler, for the mild imbalance.

## 5. Candidate approaches (to be refined in the ML thread)
1. **Transfer learning with a fine-tuned CNN:** ResNet50, EfficientNet-B0 or MobileNetV3. This is the main recommendation for small data.
2. **Pretrained embeddings + classical classifier:** extract features with a pretrained model (ResNet, DINOv2 or CLIP), then train Logistic Regression, SVM or Random Forest. Fast and strong baseline.
3. **Vision Transformer fine-tuning:** ViT or Swin with strong augmentation. Possible, but riskier on 472 images.
4. **Zero-shot or few-shot with CLIP:** useful as a baseline or for comparison.
5. **Not recommended:** a CNN trained from scratch, or classical models on raw pixels or HOG. They will perform poorly here.

## 6. Evaluation plan
- Metrics: accuracy, macro F1, per-class precision and recall, confusion matrix.
- Use cross-validation, since the test set will be tiny (about 70 images).
- Check the confusion matrix for the similar-class pairs listed in section 3.

## 7. Quick loading snippet (PyTorch)
```python
from torchvision import datasets, transforms
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
ds = datasets.ImageFolder(r"C:\Users\mdony\Downloads\Fashion_Project\AntiGravity", transform=tf)
print(ds.classes, len(ds))
```
