# Corrected Text for the Project Report

Each block below replaces the matching part of the report. Text not listed here stays unchanged.

---

## Section 1 Introduction, last paragraph (replace)

> The dataset was checked for unreadable files before modelling. After the models were trained, it was also checked for near-duplicate images, because duplicated photographs shared between training and test sets can inflate accuracy. Because the test set is small, the results are reported together with their uncertainty.

---

## Section 2.3 Quality checks (replace whole subsection)

> Every image was opened with the Python Imaging Library (Pillow) and verified before use. The subset totals add up to 472, the same as the number of image files on disk, so no file was dropped as unreadable. An MD5 hash comparison found no exact duplicate files.
>
> Image size and file size vary widely. Widths range from 106 to 2848 pixels and heights from 136 to 4272 pixels. The smallest image is 136 × 136 pixels (Skirt) and the largest is 2848 × 4272 pixels (Shorts). Individual file sizes range from 2.4 KB to 3.26 MB. The average file size also differs strongly between classes. It is below 11 KB for Sweatpants (6.3 KB), Robe (7.8 KB), Jacket (8.0 KB) and Hoodie (10.6 KB), but 145–190 KB for Romper (145.3 KB), Sweater (164.0 KB) and Shorts (190.2 KB). This suggests that some classes come from different sources or were compressed differently, which is a possible source of bias (Section 5.5). The near-duplicate analysis is reported in Section 4.5.

**Add this cell to the notebook** so the numbers above are reproducible (put it right after the split cell):

```python
# Dataset statistics: image size, file size, exact duplicates
import hashlib, os
stats = []
for p, c in zip(df.path, df.label):
    with Image.open(p) as im:
        w, h = im.size
    stats.append((c, w, h, os.path.getsize(p) / 1024,
                  hashlib.md5(open(p, "rb").read()).hexdigest()))
st = pd.DataFrame(stats, columns=["label", "w", "h", "kb", "md5"])
print("width:", st.w.min(), "-", st.w.max(), " height:", st.h.min(), "-", st.h.max())
print("file size KB:", round(st.kb.min(), 1), "-", round(st.kb.max(), 1))
print(st.groupby("label").kb.mean().round(1).sort_values())
print("exact duplicate groups:", int((st.md5.value_counts() > 1).sum()))
```

---

## Section 3.2 Fine-tuned CNNs, first paragraph (replace)

> Three architectures were trained: ResNet18, ResNet50 and EfficientNet-B0. With the original 1000-class ImageNet heads they have about 11.7, 25.6 and 5.3 million parameters. After the head is replaced by a 10-output layer, the trainable totals are about 11.2, 23.5 and 4.0 million. Each network was initialised with the default torchvision ImageNet weights (IMAGENET1K_V1 for ResNet18 and EfficientNet-B0, IMAGENET1K_V2 for ResNet50). Its final classification layer was replaced by a 10-output layer, and all of its layers were updated during training. ResNet networks use residual shortcut connections that make deeper models easier to train (He et al., 2016). EfficientNet-B0 is a compact network whose depth, width and input resolution were scaled in a balanced way (Tan and Le, 2019).

---

## Table 2, Software row (replace)

| Setting | Fine-tuned CNNs | Frozen features + classical classifiers |
|---|---|---|
| Software | PyTorch 2.16.0 (CUDA 13.2 build), torchvision 0.29.2 | scikit-learn |

---

## Section 3.7 Code availability (replace)

> The code for all experiments, covering the split, training, classical classifiers, clustering and the duplicate check, is available at [ADD GITHUB LINK]. Running the notebook from top to bottom reproduces the results in this report, apart from small differences caused by GPU non-determinism. Before running it, set the dataset path (variable `ROOT` in Cell 4) to the local copy of the dataset.

**Notebook fix:** the in-code comments say "Cell 9", "Cell 10", "Cell 11" and "Cell 12", but those cells are actually at positions 12, 13, 14 and 17. Update or remove these comments. Also delete the empty cells and the cells that contain only `#SVM` and `## Unsupervised ML`, or turn the headings into Markdown cells.

---

## Section 4.1, paragraph after Table 3 (replace)

> The fine-tuned networks reached about 100% training accuracy (Figure 1): ResNet18 at epoch 9, ResNet50 at epoch 7 and EfficientNet-B0 at epoch 11. Validation accuracy peaked at 0.860 for EfficientNet-B0 (epoch 8), 0.842 for ResNet50 (epochs 7 and 11) and 0.772 for ResNet18 (epochs 4 and 7), and then fluctuated. For ResNet18 and EfficientNet-B0 the peak came before training accuracy reached 100%. For ResNet50 it came at the same epoch. The saved checkpoint is the first epoch that reached the peak: epoch 4 for ResNet18, epoch 7 for ResNet50 and epoch 8 for EfficientNet-B0. Because these are the best values across all epochs, they overstate what the models achieve on new data. The test accuracy is the unbiased figure.

---

## Section 4.2, paragraph after Table 4 (replace first sentence only)

> Hoodie and Sweatpants were recognised reliably by all four models, with F1-scores between 0.815 and 0.960.

---

## Section 4.3 Confusion patterns (replace text and Table 5)

> Figure 2 shows the confusion matrices for four of the models. Rows are true classes and columns are predicted classes. Table 5 lists every confusion that occurs at least four times in total across the four models.

**Table 5. Most frequent confusions (number of test images; confusions with a total of at least 4 across the four models)**

| True class → predicted | Fine-tuned EfficientNet-B0 | Fine-tuned ResNet50 | Fine-tuned ResNet18 | Frozen EfficientNet-B0 + LR | Total |
|---|---|---|---|---|---|
| Romper → Dress | 3 | 2 | 3 | 3 | 11 |
| Skirt → Shorts | 1 | 3 | 2 | 2 | 8 |
| Skirt → Romper | 1 | 2 | 2 | 2 | 7 |
| Romper → Shorts | 1 | 4 | 1 | 0 | 6 |
| Dress → Shorts | 1 | 2 | 2 | 1 | 6 |
| Jacket → Robe | 1 | 1 | 3 | 0 | 5 |
| Jacket → Sweatpants | 2 | 2 | 1 | 0 | 5 |
| Shorts → Skirt | 2 | 1 | 2 | 0 | 5 |
| Dress → Robe | 1 | 1 | 1 | 1 | 4 |
| Dress → Romper | 1 | 0 | 2 | 1 | 4 |
| Sweatpants → Hoodie | 2 | 0 | 1 | 1 | 4 |

> The largest single confusion in any model is Romper → Shorts in fine-tuned ResNet50 (4 of 10 Romper images). Two further confusions are large in one model only: Sweater → Jacket in fine-tuned ResNet18 (3 images) and Skirt → Leggings in fine-tuned EfficientNet-B0 (2 images).

> [!IMPORTANT]
> The values in Table 5 were read from the confusion-matrix figures. Before submitting, confirm them with the verification cell at the end of this file.

---

## Section 5.1, second paragraph, first sentence (replace)

> Fine-tuning updates all parameters of a network, about 4.0 million for EfficientNet-B0 and about 23.5 million for ResNet50, using only 320 training images.

---

## Section 5.3 Hard categories and recurring confusions (replace whole subsection)

> Skirt and Romper are the hardest categories. Across the four models, the most frequent error is Romper predicted as Dress (11 images in total, two or three in every model; Table 5). Fine-tuned ResNet50 more often predicted Romper as Shorts (4 images) than as Dress (2 images). A romper combines a top with a short lower part, so depending on the image it resembles a dress or a pair of shorts. This suggests that the models rely strongly on silhouette. Skirt is mainly confused with Shorts (8 images in total) and Romper (7), and Shorts is in turn predicted as Skirt (5). These garments have a similar length and outline in many photographs, and the same group overlaps in the t-SNE plot and in the clustering. Dress is also predicted as Shorts (6 images in total), Robe (4) and Romper (4). Among the tops, Jacket is confused with Robe, mostly by ResNet18 (3 images), and with Sweatpants (5 images in total), and fine-tuned ResNet18 predicted three Sweater images as Jacket. These explanations are hypotheses drawn from the confusion matrices. They were not tested by inspecting each misclassified image, which would be the natural next step.

---

## Section 5.4 Unsupervised structure, first paragraph (replace)

> The clustering recovers part of the category structure without any labels, and its clusters group the classes into four broad families. The first is legwear: Sweatpants and Leggings fall mainly into two separate clusters (cluster 0 and cluster 1). The second is tops: Jacket and Sweater share cluster 2, which also holds 20 of the 62 Hoodie images. Most Hoodie images are spread over other clusters (27 in cluster 7, 6 in cluster 8 and 6 in cluster 9), so Hoodie is only partly grouped with the other tops. The third is Robe, which makes up 24 of the 37 images in cluster 4. The fourth is a mixed group of Dress, Romper, Shorts and Skirt, which spreads across clusters 3, 5 and 6.

---

## Section 6 Limitations (replace items 5 and 6, and add item 9)

> 5. **Limits of the duplicate check.** Exact duplicates were checked with file hashes and near-duplicates with ImageNet features followed by visual inspection of two pairs. This cannot detect every duplicate, for example strongly mirrored or edited copies. The near-duplicate check was made after the split and after training, so one test image has a near-duplicate in the training set (Section 4.5).
>
> 6. **Uncontrolled image properties.** Image size (106–2848 pixels wide, 136–4272 pixels high) and file size (2.4 KB to 3.26 MB) vary widely, and the average file size differs strongly between classes. These properties were not controlled, so the models may partly use them as shortcuts.
>
> 9. **Hyperparameter grid boundary.** For all three logistic regression models the selected value was C = 0.1, the smallest value in the grid {0.1, 1, 10}. Stronger regularisation (C < 0.1) might have given better validation and test results, but it was not explored.

---

## Section 7 Conclusion, first paragraph, fourth sentence (replace)

> The hardest categories are Skirt, Romper and Shorts, which are confused mainly with one another and with Dress.

---

## Figure 3 (layout fix)

Re-crop the Figure 3 image. A strip of notebook output ("Sweatpants 49 8 0 0 0 0 0 1 1 0") is visible above the two t-SNE panels. Use the saved file `tsne_clusters.png` directly instead of a screenshot.

---

## Verification cell for Table 5 (run before submitting)

This cell recomputes the confusion matrices from the saved checkpoints and the frozen logistic regression, and prints the confusions that occur at least four times in total.

```python
from collections import Counter

@torch.no_grad()
def test_preds_finetuned(arch):
    m = build(arch, len(classes))
    m.load_state_dict(torch.load(f"best_{arch}.pt", map_location="cuda"))
    m = m.to("cuda").eval()
    p, g = [], []
    for x, y in test_dl:
        p += m(x.to("cuda")).argmax(1).cpu().tolist(); g += y.tolist()
    return np.array(g), np.array(p)

preds = {a: test_preds_finetuned(a) for a in ["efficientnet_b0", "resnet50", "resnet18"]}
preds["frozen_effb0_LR"] = (yte, pred)      # from the Cell 17 frozen EfficientNet-B0 + LR

tables = {}
for name, (g, p) in preds.items():
    tables[name] = Counter((classes[t], classes[q]) for t, q in zip(g, p) if t != q)

pairs = set().union(*tables.values())
rows = [{"pair": f"{t} -> {q}", **{n: tables[n][(t, q)] for n in tables}} for t, q in pairs]
conf = pd.DataFrame(rows)
conf["total"] = conf[list(tables)].sum(axis=1)
print(conf[conf.total >= 4].sort_values("total", ascending=False).to_string(index=False))
```
