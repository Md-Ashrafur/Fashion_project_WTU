# PROJECT HANDOFF: 10-Class Clothing Image Classification (MSc AI course project)

> **For the new AI assistant:** This file is the complete context of a project that was built in an earlier chat (on another account). Read all of it before answering. Treat the numbers here as the ground truth from the notebook outputs. When something is marked **TODO** or **UNVERIFIED**, it is still open. Ask before changing the experimental protocol.

---

## 0. Starter prompt (paste this first in the new chat, then attach the files in Section 2.3)

```
Hi. I am continuing my MSc Artificial Intelligence course project (Wuhan Textile
University) from an earlier chat on another account. That chat is no longer
available, so the attached files are the full context. Please work as my ML
project assistant and report editor.

ATTACHED FILES
1. PROJECT_HANDOFF.md: full project context (dataset, environment, notebook
   cell-by-cell, every result, report status, open TODO list). This is the main
   reference. Treat its numbers as ground truth from the notebook outputs.
2. REPORT_CORRECTIONS.md: corrected text blocks for the report. They were
   written after the PDF was made and are NOT yet applied to it.
3. Clothing_Classification_Report_2615066014.pdf: the current 12-page report.
4. ProjectFinalAI.ipynb: the latest notebook (Python 3.11, PyTorch 2.16.0,
   torchvision 0.29.2, RTX 4060 8 GB, Windows, Jupyter kernel "fashion").

PROJECT IN SHORT
- Task: 10-class clothing image classification (Dress, Hoodie, Jacket,
  Leggings, Robe, Romper, Shorts, Skirt, Sweater, Sweatpants), 472 JPEG images.
- Split: stratified, seed 42, saved in manifest.csv. 20% test (95 images).
  The other 80% is split into train (320) and validation (57). Validation is
  only used to pick the best epoch and the C value. Test is used once.
- Models: fine-tuned ResNet18, ResNet50 and EfficientNet-B0 (all layers,
  AdamW 3e-4, cosine schedule, 15 epochs, label smoothing 0.1, AMP), plus
  logistic regression and RBF SVM on frozen features of the same three
  backbones (C from {0.1, 1, 10}), plus KMeans + t-SNE on frozen
  EfficientNet-B0 features, plus a near-duplicate check.
- Best result: frozen EfficientNet-B0 + logistic regression, 77.9% test
  accuracy (74/95), macro F1 0.765. Best fine-tuned model: EfficientNet-B0,
  70.5% (67/95), macro F1 0.694. Fine-tuning overfits. Clustering ARI 0.341,
  NMI 0.512.

RULES
- Do not change the split, the seed or the experiment setup unless I ask.
- Do not invent numbers. Every number in the report must come from the
  notebook outputs or the handoff file. If something cannot be verified,
  mark it as UNVERIFIED and tell me.
- Keep the report style: plain academic English, short sentences, exact
  counts (for example "74 of 95"), modest claims, no hype.
- When you change the report, give me "replace this block with this text"
  items, so I can paste them into Word.
- When you change the notebook, give me the full code of the cell and say
  exactly where it goes (after which cell).
- I write in Banglish (Bengali in English letters). Reply in simple English;
  short Banglish explanations are fine.

WHAT IS LEFT (details in Section 9 of PROJECT_HANDOFF.md)
1. Add the dataset statistics cell to the notebook and confirm its numbers.
2. Apply every block of REPORT_CORRECTIONS.md to the report.
3. Run the Table 5 verification cell and fix Table 5 if needed.
4. Clean the notebook (wrong "Cell 9-12" comments, empty cells, the "#SVM"
   cell, turn "## Unsupervised ML" into a Markdown cell).
5. Replace Figure 3 with tsne_clusters.png (remove the stray output strip).
6. Create the GitHub repo and add the link in Section 3.7.
7. Make the final PDF and check that the Abstract, tables and text agree.

FIRST REPLY
Read all attached files fully first. Then reply with only:
(1) a 5-line summary of where the project stands,
(2) the open TODO list in priority order,
(3) any mismatch you find between the PDF, REPORT_CORRECTIONS.md and the
    notebook outputs.
Then wait for me before starting the first task.
```

---

## 1. Project identity

| Item | Value |
|---|---|
| Title | Clothing Image Classification: Transfer Learning, Classical Classifiers and Unsupervised Analysis |
| Author | Rahman Md Ashrafur |
| Student ID | 2615066014 |
| Programme | MSc Artificial Intelligence, Wuhan Textile University |
| Report date | 27 December 2026 |
| Deliverables | Jupyter notebook (`ProjectFinalAI.ipynb`) + written report (PDF/Word) + GitHub link (not added yet) |
| Evaluation protocol | 80% of data for development, 20% held out as the final test set |

---

## 2. Files and folders

### 2.1 Main working folder: `C:\Users\mdony\Downloads\Fashion_Project\`
This is the notebook's working directory. All outputs were written here.

| File | What it is |
|---|---|
| `DataSet\` (10 class folders) | The dataset the notebook reads (`ROOT`). |
| `ProjectFinalAI.ipynb` | **Latest notebook** (last modified 28 Dec 2026, 09:11). Newer than the copy in `AntiGravity\`. |
| `manifest.csv` | The saved split (path, label, y, split). Re-used on every run so the split never changes. |
| `best_resnet18.pt`, `best_resnet50.pt`, `best_efficientnet_b0.pt` | Best-validation checkpoints of the fine-tuned CNNs. |
| `history_*.csv`, `curves_*.png` | Per-epoch loss/accuracy and learning curves (3 fine-tuned models). |
| `cm_resnet18.png`, `cm_resnet50.png`, `cm_efficientnet_b0.png`, `cm_efficientnet_b0_frozen_LR.png` | Confusion matrices. |
| `report_*.txt` | sklearn classification reports (3 fine-tuned, SVM-ResNet18, frozen EffNet-B0 + LR). |
| `model_comparison.csv` | 3 fine-tuned + SVM on ResNet18 features. |
| `classical_on_frozen_cnn_features.csv` | LogReg/SVM on frozen features of all 3 backbones. |
| `tsne_clusters.png` | t-SNE + KMeans figure (Figure 3 of the report). |
| `The last prompt.txt` | Empty file (28 Dec 00:42). Probably meant to hold the last prompt of the old chat. |

### 2.2 Copy / documents folder: `C:\Users\mdony\Downloads\Fashion_Project\AntiGravity\`
| File | What it is |
|---|---|
| 10 class folders (same 472 images) | Copy of the dataset. |
| `ProjectFinalAI.ipynb` | Older copy of the notebook (27 Dec, 20:02). Content summarized in Section 6. |
| `Clothing_Classification_Report_2615066014.pdf` | **Current report (12 pages), generated 27 Dec 20:05.** |
| `REPORT_CORRECTIONS.md` | **Corrections written AFTER the PDF (27 Dec 20:18). Not yet applied to the PDF.** |
| `PROJECT_REPORT_DRAFT.md` | Old draft (26 Dec). **Outdated:** it describes a 70/15/15 split and only ResNet18+SVM. Superseded. |
| `DATASET_REPORT.md` | First dataset analysis (25 Dec). Still valid for background. |
| `PROJECT_HANDOFF.md` | This file. |

### 2.3 What to upload to the new chat (in this order)
1. `PROJECT_HANDOFF.md` (this file), required
2. `REPORT_CORRECTIONS.md`, required
3. `Clothing_Classification_Report_2615066014.pdf` (or the Word source if you have it), required
4. `ProjectFinalAI.ipynb` from `Fashion_Project\` (the latest one), recommended
5. Optional: `cm_*.png`, `curves_*.png`, `tsne_clusters.png`, `classical_on_frozen_cnn_features.csv`

Do **not** upload the images, the `.pt` checkpoints or `DATASET_REPORT.md` / `PROJECT_REPORT_DRAFT.md` (the content is summarized here).

---

## 3. Environment

| Item | Value |
|---|---|
| OS | Windows |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM |
| Python | 3.11.18, Jupyter kernel name `fashion` ("Python (fashion)") |
| PyTorch | 2.16.0+cu132 (CUDA 13.2 build) |
| torchvision | 0.29.2+cu132 (**the PDF wrongly says 0.31**) |
| Other | scikit-learn, pandas, numpy, Pillow, matplotlib |
| DataLoader | `num_workers=0` (Windows), `pin_memory=True` |

---

## 4. Dataset

- 472 JPEG images, 10 classes, ImageFolder layout (folder name = label). No CSV/annotations.
- Mild imbalance: largest Hoodie (62), smallest Robe (33), ratio about 1.9.
- No corrupt files (Pillow `verify()`); no exact duplicates (MD5, per corrections file).
- Full stats (from `REPORT_CORRECTIONS.md`, **UNVERIFIED in notebook, see TODO 1**): width 106–2848 px, height 136–4272 px; smallest 136×136 (Skirt), largest 2848×4272 (Shorts); file size 2.4 KB–3.26 MB. Mean file size per class: Sweatpants 6.3 KB, Robe 7.8, Jacket 8.0, Hoodie 10.6 … Romper 145.3, Sweater 164.0, Shorts 190.2 KB. This class-dependent quality difference is a possible shortcut/bias.

### Split (stratified, seed 42, saved to `manifest.csv`)
Step 1: 20% test (95). Step 2: the remaining 80% (377) split 85/15 into train (320) and val (57). Val is used only for epoch selection and choosing C.

| Class | Total | Train | Val | Test |
|---|---|---|---|---|
| Dress | 43 | 29 | 5 | 9 |
| Hoodie | 62 | 42 | 8 | 12 |
| Jacket | 56 | 38 | 7 | 11 |
| Leggings | 45 | 31 | 5 | 9 |
| Robe | 33 | 22 | 4 | 7 |
| Romper | 51 | 35 | 6 | 10 |
| Shorts | 46 | 31 | 6 | 9 |
| Skirt | 39 | 26 | 5 | 8 |
| Sweater | 38 | 26 | 4 | 8 |
| Sweatpants | 59 | 40 | 7 | 12 |
| **Total** | **472** | **320** | **57** | **95** |

---

## 5. Methods (what was actually run)

**Preprocessing.** Train: RandomResizedCrop 224 (scale 0.7–1.0), RandomHorizontalFlip, ColorJitter(0.2, 0.2, 0.2), ImageNet normalization. Val/Test: Resize 256, CenterCrop 224, ImageNet normalization.

**A. Fine-tuned CNNs** (all layers trained): ResNet18, ResNet50, EfficientNet-B0, torchvision `DEFAULT` weights (IMAGENET1K_V1 for ResNet18 and EffNet-B0, IMAGENET1K_V2 for ResNet50). Head replaced by a 10-output Linear layer. Params: 11.7M / 25.6M / 5.3M with 1000-class head; about 11.2M / 23.5M / 4.0M with the 10-class head.
Training: CrossEntropy with label smoothing 0.1, AdamW lr 3e-4, weight decay 1e-2, CosineAnnealingLR T_max=15, 15 epochs, batch 32, AMP fp16 + GradScaler. Save checkpoint when val acc strictly improves (so the first epoch reaching the peak is kept). Test evaluated once with the best checkpoint.

**B. Frozen features + classical classifiers.** Backbone head removed (`nn.Identity`), pooled features: 512 (ResNet18), 2048 (ResNet50), 1280 (EffNet-B0). Pipeline: StandardScaler → LogisticRegression (max_iter 3000) or RBF SVC (gamma "scale"). C chosen from {0.1, 1, 10} on val only.

**C. Unsupervised.** Frozen EffNet-B0 features of all 472 images → StandardScaler → PCA(50) → KMeans(k=10, n_init=20, seed 42). ARI/NMI against true labels; t-SNE (perplexity 30, init "pca") for visualization.

**D. Near-duplicate check.** L2-normalized EffNet-B0 features, cosine similarity on all 111,156 pairs; pairs > 0.92 inspected.

---

## 6. Notebook structure (`ProjectFinalAI.ipynb`, 18 cells, AntiGravity copy of 27 Dec)

Code comments are partly in Bengali.

| Index (0-based) | Content |
|---|---|
| 0 | Torch/CUDA check |
| 1 | Commented-out environment test |
| 2 | Torch/torchvision versions |
| 3 | Imports, `ROOT = C:\Users\mdony\Downloads\Fashion_Project\DataSet`, `SEED=42`, build/load `manifest.csv`, 80/20 then 85/15 split |
| 4 | Transforms, `FashionDS`, `make_loader`, `build(arch, n_classes)` |
| 5 | `run_experiment(arch, epochs)`: training loop, curves, test report, confusion matrix |
| 6 | Runs the 3 fine-tuned models for 15 epochs |
| 7 | SVM on frozen ResNet18 features (first baseline) |
| 8 | Cell containing only `#SVM` (to delete or turn into Markdown) |
| 9 | `get_backbone`, `extract_feats`, `classical_on_cnn`: LogReg + SVM on frozen features of all 3 backbones |
| 10 | Cell containing only `## Unsupervised ML` (to turn into Markdown) |
| 11 | "Cell 9" comment: KMeans + t-SNE |
| 12 | "Cell 10" comment: near-duplicate check |
| 13 | "Cell 11" comment: the pair between 0.95 and 0.98 |
| 14 | Pairs between 0.92 and 0.95 |
| 15 | Which split each duplicate image is in |
| 16 | "Cell 12" comment: frozen EffNet-B0 + LR (C=0.1) report and confusion matrix |
| 17 | Empty |

> The newer notebook in `Fashion_Project\` (28 Dec 09:11) may already contain some changes, e.g. the stats cell or the verification cell. Check it first.

---

## 7. Results (from notebook outputs)

### 7.1 All 9 models on the 95-image test set
| Features / model | Classifier | Val acc | Test acc | Test macro F1 |
|---|---|---|---|---|
| Frozen EfficientNet-B0 | LogReg, C=0.1 | 0.842 | **0.779 (74/95)** | **0.765** |
| Frozen ResNet18 | LogReg, C=0.1 | 0.702 | 0.726 (69/95) | 0.710 |
| Fine-tuned EfficientNet-B0 | softmax head | 0.860 | 0.705 (67/95) | 0.694 |
| Frozen EfficientNet-B0 | RBF SVM, C=10 | 0.754 | 0.705 (67/95) | 0.687 |
| Frozen ResNet50 | LogReg, C=0.1 | 0.789 | 0.684 (65/95) | 0.667 |
| Fine-tuned ResNet50 | softmax head | 0.842 | 0.684 (65/95) | 0.655 |
| Fine-tuned ResNet18 | softmax head | 0.772 | 0.653 (62/95) | 0.628 |
| Frozen ResNet18 | RBF SVM, C=1 | 0.772 | 0.642 (61/95) | 0.625 |
| Frozen ResNet50 | RBF SVM, C=10 | 0.649 | 0.568 (54/95) | 0.565 |

Notes: ResNet18 SVM with C=0.1 gave val 0.140 (near chance), so C=1 was chosen. All 3 LogReg models chose C=0.1, the grid's lower edge (limitation).

### 7.2 Fine-tuning curves
- Train acc about 100%: ResNet18 at ep 9, ResNet50 at ep 7, EffNet-B0 at ep 11.
- Val peak: EffNet-B0 0.860 (ep 8); ResNet50 0.842 (ep 7 and 11); ResNet18 0.772 (ep 4 and 7). Saved checkpoint = first peak epoch (4, 7, 8).
- Clear overfitting. Val stays about 0.67–0.86 after epoch 4.

### 7.3 Per-class test F1
| Class | n | FT EffNet-B0 | FT ResNet50 | FT ResNet18 | Frozen EffNet-B0 + LR |
|---|---|---|---|---|---|
| Dress | 9 | 0.667 | 0.600 | 0.500 | 0.667 |
| Hoodie | 12 | 0.815 | 0.960 | 0.857 | 0.923 |
| Jacket | 11 | 0.700 | 0.737 | 0.476 | 0.818 |
| Leggings | 9 | 0.667 | 0.800 | 0.800 | 0.778 |
| Robe | 7 | 0.875 | 0.706 | 0.667 | 0.800 |
| Romper | 10 | 0.556 | 0.444 | 0.571 | 0.526 |
| Shorts | 9 | 0.600 | 0.462 | 0.571 | 0.762 |
| Skirt | 8 | 0.429 | 0.200 | 0.462 | 0.615 |
| Sweater | 8 | 0.800 | 0.714 | 0.500 | 0.800 |
| Sweatpants | 12 | 0.833 | 0.923 | 0.880 | 0.957 |
| Macro | 95 | 0.694 | 0.655 | 0.628 | 0.765 |

SVM on ResNet18 features per-class F1: Dress 0.556, Hoodie 0.686, Jacket 0.667, Leggings 0.632, Robe 0.857, Romper 0.435, Shorts 0.588, Skirt 0.222, Sweater 0.750, Sweatpants 0.857.

### 7.4 Most frequent confusions (corrected Table 5; read from figures, **UNVERIFIED, see TODO 3**)
| True → predicted | FT EffNet-B0 | FT ResNet50 | FT ResNet18 | Frozen EffNet-B0+LR | Total |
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

### 7.5 Clustering (all 472 images)
ARI 0.341, NMI 0.512, purity about 54% (253/472, derived from the table).

| True \ cluster | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Dress | 0 | 0 | 0 | 2 | 2 | 10 | 28 | 0 | 1 | 0 |
| Hoodie | 2 | 1 | 20 | 0 | 0 | 0 | 0 | 27 | 6 | 6 |
| Jacket | 0 | 0 | 45 | 0 | 2 | 0 | 0 | 1 | 8 | 0 |
| Leggings | 0 | 33 | 1 | 1 | 1 | 2 | 2 | 0 | 5 | 0 |
| Robe | 1 | 0 | 0 | 0 | 24 | 1 | 4 | 0 | 3 | 0 |
| Romper | 0 | 5 | 0 | 11 | 1 | 10 | 24 | 0 | 0 | 0 |
| Shorts | 0 | 1 | 0 | 15 | 0 | 1 | 24 | 0 | 5 | 0 |
| Skirt | 0 | 0 | 2 | 1 | 4 | 18 | 14 | 0 | 0 | 0 |
| Sweater | 0 | 0 | 28 | 0 | 3 | 1 | 4 | 0 | 2 | 0 |
| Sweatpants | 49 | 8 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 |

### 7.6 Near-duplicates
- No pair > 0.98. One pair > 0.95, one pair between 0.92 and 0.95.
- 0.9606: Shorts `img_00000030` / `img_00000044`, the same photo with one copy cropped. **Both in val** (no test effect).
- 0.9243: Sweatpants `img_00000025` / `img_00000044`, the same trousers from front and back. **One in train, one in test**, so at most a 1-image (about 1.05 pp) effect on test accuracy.

### 7.7 Main conclusions (as in the report)
1. Logistic regression on frozen features matched or beat fine-tuning for every backbone (74 vs 67, 69 vs 62, 65 vs 65; macro F1 higher in all 3).
2. Fine-tuning overfits with 320 training images.
3. The 95% CI is about ±8–9 pp, so the ordering of the top models is not statistically conclusive. The robust finding is point 1.
4. Validation was a weak guide. Picking by val alone would choose FT EffNet-B0 (70.5%) instead of 77.9%.
5. Hardest classes: Skirt, Romper, Shorts (confused with each other and with Dress). Unsupervised clusters show the same families: legwear, tops, Robe, and a mixed Dress/Romper/Shorts/Skirt group.

---

## 8. Report status

The PDF has: Abstract, 1 Introduction, 2 Dataset (2.1–2.3), 3 Methodology (3.1–3.7, Table 2), 4 Results (4.1–4.5, Tables 3–6, Figures 1–3), 5 Analysis (5.1–5.5), 6 Limitations (8 items), 7 Conclusion and Future Work, References (Arthur 2007, Deng 2009, He 2016, Hubert 1985, Loshchilov 2017 & 2019, Micikevicius 2018, Paszke 2019, Pedregosa 2011, Strehl 2002, Szegedy 2016, Tan 2019, van der Maaten 2008, Yosinski 2014).

Writing style used so far: plain academic English, short sentences, exact numbers with counts (e.g. "74 of 95"), claims kept modest. Corrections are delivered as "replace this block" items.

---

## 9. OPEN TODO LIST (priority order)

1. **Add the dataset-statistics cell** to the notebook (code in `REPORT_CORRECTIONS.md`, after the split cell). Run it and confirm the numbers: 106–2848 × 136–4272 px, 2.4 KB–3.26 MB, class mean KB, 0 exact duplicate groups.
2. **Apply every block of `REPORT_CORRECTIONS.md` to the report:** Section 1 last paragraph; Section 2.3; Section 3.2 params and weights; Table 2 software row (torchvision 0.29.2, CUDA 13.2); Section 3.7 (dataset path is `ROOT` in Cell 4, not "Cell 2"); 4.1 paragraph; 4.2 first sentence (0.815–0.960); 4.3 + new Table 5; 5.1 (4.0M / 23.5M params); 5.3; 5.4; Limitations items 5, 6, new 9; Conclusion sentence 4.
3. **Run the Table 5 verification cell** (end of `REPORT_CORRECTIONS.md`). Fix Table 5 if the numbers differ from Section 7.4.
4. **Clean the notebook:** fix the "Cell 9/10/11/12" comments (they are really at 1-based positions 12, 13, 14, 17); delete the empty cells and the `#SVM` cell; make `## Unsupervised ML` a Markdown cell. Ideally add Markdown section headings.
5. **Figure 3:** use `tsne_clusters.png` directly. The current screenshot shows a stray "Sweatpants 49 8 0 …" strip.
6. **GitHub:** create a repo (notebook, CSVs, figures, `manifest.csv`, README; no dataset images or `.pt` files unless allowed) and replace `[ADD GITHUB LINK]` in Section 3.7.
7. Regenerate the final PDF and do a final consistency check (numbers in Abstract vs tables vs text).
8. Optional extensions (only if time allows; they are listed as future work): 5-fold CV on the 80% portion, C < 0.1 grid, partial freezing / lower backbone LR / early stopping, Grad-CAM, CLIP/ViT features, removing near-duplicates before splitting.

---

## 10. Timeline (from file timestamps)
- 25 Dec: dataset collected and analysed (`DATASET_REPORT.md`).
- 26 Dec: first report draft (70/15/15, ResNet18 main + SVM baseline): `PROJECT_REPORT_DRAFT.md`.
- Then: the split was changed to 80/20, with validation taken inside the 80%.
- 27 Dec 16:04–16:16: all experiments run (manifest, 3 fine-tunes, classical models, clustering, duplicates, frozen LR report).
- 27 Dec 20:05: PDF report generated. 20:18: `REPORT_CORRECTIONS.md` written (review of the PDF).
- 28 Dec 09:11: notebook in `Fashion_Project\` modified again. Content not captured here; check it.

## 11. Previous AI setup (fill in yourself)
- Assistant used before: Claude (shared account), model: `[FILL IN, e.g. Claude Opus / Sonnet version]`
- Anything else agreed in the old chat that is not in the files above: `[FILL IN]`
