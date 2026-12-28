# Master Handover: Clothing Image Classification (MSc AI Project)

Generated on 2026-12-28 from the full conversation thread. Every statement below is either (a) read from a tool output, notebook output, figure, or file produced in this thread, (b) computed by arithmetic from such values (labelled COMPUTED), or (c) marked UNVERIFIED or NOT RUN. Where the notebook is the source of truth, the notebook is `Downloads\Project.ipynb` on the user's Windows machine.

Status legend: VERIFIED = seen in a tool/notebook output or figure in this thread. COMPUTED = arithmetic on verified values. UNVERIFIED = stated somewhere in the thread but not checked. NOT RUN = proposed code that was never executed.

---

## 1. Project Objective, Scope & Constraints

### 1.1 Identity and report cover (VERIFIED)
- Student name: Rahman Md Ashrafur. The user also calls himself "Ony" in chat.
- Student ID: 2615066014.
- Programme: MSc Artificial Intelligence, Wuhan Textile University.
- Report title: "Clothing Image Classification: Transfer Learning, Classical Classifiers and Unsupervised Analysis".
- Report cover date: "27 December 2026". UNRESOLVED: today is 2026-12-28 and the user has not chosen a date.

### 1.2 Goal and deliverables
- Goal: train a 10-class clothing image classifier on the user's own dataset, then write a submission-ready academic report in English.
- Deliverable 1 (DONE): report as Word (.docx) and PDF (.pdf), named `Clothing_Classification_Report_2615066014.docx` and `Clothing_Classification_Report_2615066014.pdf`, 13 pages, A4.
- Deliverable 2 (DONE): web version of the report as a Claude artifact (see Section 5.6).
- Deliverable 3 (PENDING): code uploaded to GitHub. The report contains a highlighted placeholder `[ADD GITHUB LINK]` in Section 3.7, to be replaced when the user provides the link.
- Code delivery rule: code is given in chat, split into Jupyter cells, and the user runs the cells. The user objected to generated notebook/.py files earlier, so do not create code files unless asked. Report files are the explicit exception the user requested.

### 1.3 Professor's rules (VERIFIED)
- Split: 80% training / 20% test. The user's wording: "80% for training, the rest for testing".
- The user confirmed (2026-12-28 thread): "Professor er alada kono requirement nei". So no k-fold cross-validation is required and no other professor requirement exists.
- Validation set: drawn from inside the 80% portion (for model selection only). This is the implemented design and it is locked.

### 1.4 Interaction rules set by the user (VERIFIED)
- Reply in Banglish (Bengali script with English technical terms, as in the thread).
- Address the user as "Apni". Never use "tumi".
- The user is a beginner: give step-by-step instructions, code in chat split into cells, and runnable on Windows.
- The user prefers speed. The user skipped deadline discussion, so no deadline is recorded.
- Latest explicit instruction (2026-12-28): "complete means complete". Do not ask for new data or new items. Deliver the finished files.
- Wording for artifacts: say "created or updated the artifact", never "published" (tool instruction, also user-facing).
- Do not put a claim in the report unless it was verified by a run in this thread.

### 1.5 Hardware and OS (VERIFIED)
- OS: Windows.
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB. GPU check passed at the start.
- Environment manager: Anaconda. Conda environment name: `fashion`, Python 3.11.
- Notebook environment: JupyterLab. Notebook file: `Downloads\Project.ipynb`. Kernel name: `Python (fashion)`.
- Files are written to `C:\Users\mdony\Downloads`.

### 1.6 Software versions (VERIFIED unless marked)
- PyTorch: 2.16.0+cu132 (CUDA build). Used as "PyTorch 2.16.0 (CUDA build)" in report Table 2.
- torchvision: 0.31.* (VERIFIED as the installed fix; stated in report Table 2 as "torchvision 0.31").
  - Fix command used: `pip install "torchvision==0.31.*" --index-url https://download.pytorch.org/whl/cu132 --default-timeout=100 --retries 10`, then restart the kernel.
  - UNVERIFIED: a reviewer suggested the report should say 0.29.2. This was NOT adopted. Keep 0.31 unless `torchvision.__version__` on the user's machine says otherwise.
- scikit-learn: used for LogisticRegression, SVC, StandardScaler, PCA, KMeans, t-SNE, metrics, train_test_split. Version not recorded.
- pandas, numpy, Pillow (PIL), matplotlib: used. Versions not recorded.
- Report build tools (assistant side only): pandoc (HTML to DOCX), python-docx 1.2.0 (post-processing), LibreOffice `soffice` (DOCX to PDF), Poppler `pdftoppm` (page previews), bs4 (HTML preprocessing).

### 1.7 Strict do's and don'ts established in the thread
DO:
- Keep the 80/20 protocol: test = 20% (95 images); remaining 80% (377) split into train 320 and validation 57.
- Choose every hyperparameter (epoch, C) on validation only.
- Use the test set once per final model, at the end.
- Keep all experiments on the same manifest (`manifest.csv`).
- State every number that appears in the report from a verified output.

DON'T:
- Do not re-split without deleting `manifest.csv` first. The manifest controls the split.
- Do not select anything using test results.
- Do not put unverified numbers in the report. Specifically, the reviewer-supplied image-size range, file-size range and MD5 duplicate count were NOT verified and were NOT put in the report.
- Do not write "published" when referring to the artifact.
- Do not use "tumi".

---

## 2. End-to-End Process & Pipeline (Chronological)

### 2.1 Step list
1. Environment and GPU check (PASSED).
2. Torch / torchvision version mismatch error (`operator torchvision::nms does not exist`), fixed by installing torchvision 0.31.* and restarting the kernel. Cells then ran.
3. Dataset path confirmed. Dataset root: `C:\Users\mdony\Downloads\Fashion_Project\DataSet`.
4. Corrupt-file check using Pillow `im.verify()`. All 472 images readable. Subset totals (320 + 57 + 95 = 472) equal the number of image files on disk (472).
5. 80/20 stratified split with seed 42, saved to `manifest.csv` (Cell 2).
6. Fine-tuning of ResNet18, ResNet50, EfficientNet-B0 (Cell 5). Training log saved by user as attachment `e47b54bb-attachment.txt`.
7. Frozen ResNet18 features + RBF SVM (Cell 6). Writes `report_svm_resnet18_features.txt` and `model_comparison.csv`.
8. Frozen features for all three backbones, each with logistic regression and RBF SVM, C chosen on validation (Cell 7). Writes `classical_on_frozen_cnn_features.csv`.
9. KMeans clustering on frozen EfficientNet-B0 features of all 472 images, with ARI, NMI, cross-tab, t-SNE (Cell 9).
10. Near-duplicate search on frozen EfficientNet-B0 features (Cells 10 and 11).
11. Per-class report and confusion matrix for frozen EfficientNet-B0 + logistic regression (Cell 12).
12. Report written in HTML (versions index_v2, then index_v3, then index_v4), published as a web artifact, then built to DOCX and PDF. Figure PNGs supplied by the user.

Order caveat (UNVERIFIED, see Section 6): the screenshot shows execution counters [5] (mid-range pair cell), [6] (pair-split cell), and [7] (Cell 12). These counters restart after a kernel restart. The report states that the duplicate check ran after the models were trained. That is an assumption and it is not verified.

### 2.2 Folder structure and naming (VERIFIED where stated)
- Dataset root: `C:\Users\mdony\Downloads\Fashion_Project\DataSet`.
- Class folders (10), exactly these names, alphabetical order:
  `Dress`, `Hoodie`, `Jacket`, `Leggings`, `Robe`, `Romper`, `Shorts`, `Skirt`, `Sweater`, `Sweatpants`.
- Image file naming: `img_` followed by an 8-digit zero-padded number, as in the examples below. Examples that appear in the thread: `img_00000030.jpg`, `img_00000044.jpg` (Shorts), `img_00000025.jpg` (Sweatpants), `img_00000044.jpg` (Sweatpants).
- Image format: JPEG (`.jpg`), as the file names show.
- Full paths used in the duplicate pair-split cell:
  - `C:\Users\mdony\Downloads\Fashion_Project\DataSet\Shorts\img_00000030.jpg`
  - `C:\Users\mdony\Downloads\Fashion_Project\DataSet\Shorts\img_00000044.jpg`
  - `C:\Users\mdony\Downloads\Fashion_Project\DataSet\Sweatpants\img_00000025.jpg`
  - `C:\Users\mdony\Downloads\Fashion_Project\DataSet\Sweatpants\img_00000044.jpg`
- Other folders inside `Downloads\Fashion_Project` (besides `DataSet`): not recorded in the thread.

### 2.3 Dataset facts (VERIFIED)
- Total images: 472. Ten classes. One image folder per class.
- Image resolution and file size: the report says they "vary widely" and gives no numbers. The exact ranges were NOT verified (see Section 6).
- Per-class counts (Table 1 in report, verified against the split output):

| Class | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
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

(COMPUTED: each row sums correctly; column totals sum to the totals shown.)

### 2.4 Split procedure (VERIFIED from Cell 2 code fragments)
- Seed: `SEED = 42`. Stratified on `df.y`.
- Fragment of Cell 2 as it appears in the thread:

```python
mf = Path("manifest.csv")
if mf.exists(): df = pd.read_csv(mf)
else:
    # The PIL im.verify() corrupt-file loop is NOT retained in this thread.
    # It builds df with columns path, label, y (rows per image).
    trainval, te = train_test_split(df, test_size=0.20, stratify=df.y, random_state=SEED)
    tr, va = train_test_split(trainval, test_size=0.15, stratify=trainval.y, random_state=SEED)
    df = pd.concat([tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")])
    df.to_csv(mf, index=False)
```

- Steps:
  1. 20% of 472 = 95 images set aside as test (`test_size=0.20`).
  2. Remaining 377 images split with `test_size=0.15`: 320 train and 57 validation.
- Rule: delete `manifest.csv` to re-split. Otherwise the saved split is reused.
- The split is saved as `manifest.csv` with columns including `path`, `label`, `y`, `split`.

### 2.5 Duplicate-pair split check (VERIFIED from output)
Cell output for the four images in the two duplicate pairs (df row index, split, label):
- Row 437: Sweatpants, `train`.
- Row 333: Shorts, `val`.
- Row 319: Shorts, `val`.
- Row 456: Sweatpants, `test`.

Interpretation: both Shorts images are in validation. One Sweatpants image is in training and the other is in test.

---

## 3. Models, Methods & Configurations

### 3.1 Image preprocessing (VERIFIED from report Section 3.1)
- Training transform: RandomResizedCrop to 224 x 224 (scale 0.7 to 1.0), RandomHorizontalFlip (p = 0.5), ColorJitter (brightness 0.2, contrast 0.2, saturation 0.2).
- Evaluation transform (validation and test): Resize so the shorter side is 256, then CenterCrop 224 x 224.
- Normalisation: ImageNet channel means and standard deviations for all inputs.
- Variable names in the notebook: `eval_tf` (eval transform), `make_loader(split, transform, shuffle)` (defined in a cell not retained in this thread). Call signature seen in use: `make_loader(split, eval_tf, False)`.

### 3.2 Fine-tuned CNNs (VERIFIED from report Section 3.2 and Cell 5 output)
- Architectures: ResNet18, ResNet50, EfficientNet-B0 (torchvision).
- Initialisation: ImageNet pretrained weights (Cell 6 shows `weights=ResNet18_Weights.DEFAULT` for ResNet18; the calls for ResNet50 and EfficientNet-B0 are in Cell 5, which is not retained).
- Head: final classification layer replaced with a 10-output layer. For ResNet, the layer is `fc`. For EfficientNet, the layer is `classifier`.
- Trainable layers: all layers are updated.
- Parameter counts with the 10-class head (COMPUTED from standard torchvision parameter counts; torch was not installed in the sandbox, so not run):
  - ResNet18: about 11.2 million.
  - ResNet50: about 23.5 million.
  - EfficientNet-B0: about 4.0 million.
  - Report Section 3.2 states these values.
- Optimiser: AdamW, learning rate 3 x 10^-4, weight decay 1 x 10^-2.
- Schedule: cosine decay over 15 epochs.
- Batch size: 32.
- Loss: cross-entropy with label smoothing 0.1 (as stated in report).
- Mixed precision: fp16 (automatic mixed precision, AMP).
- Random seed: 42 (as stated in report Table 2). The exact torch/numpy seeding calls are not retained in this thread.
- Model selection: epoch with the highest validation accuracy is kept. Checkpoint file pattern: `best_{arch}.pt` (for example `best_resnet18.pt`, `best_resnet50.pt`, `best_efficientnet_b0.pt`), loaded with `map_location="cuda"` in Cell 7.
- Test set: evaluated once per final model.
- Epoch numbering: the training log numbers epochs from 1. The curve figures plot epochs from 0 to 14. Verified by EfficientNet-B0: the validation peak 0.860 is at log epoch 8, which is figure x = 7; the final validation loss 0.937 is at figure x = 14, which is log epoch 15.

### 3.3 Frozen features (VERIFIED from Cell 6 and Cell 7 code)
- Each backbone is used as a fixed feature extractor. Classification head removed.
- Feature dimensions: ResNet18 = 512, ResNet50 = 2048, EfficientNet-B0 = 1280.
- Backbone set to eval mode, no gradient (`@torch.no_grad()`), on CUDA.
- Feature vector is the pooled output of the backbone.
- Weights are never updated in this approach.
- Trainable part for EfficientNet-B0 logistic regression: 1280 x 10 weights plus 10 biases (about 12,800 weights, as stated in report).

### 3.4 Classical classifiers on frozen features (VERIFIED from code)
- Logistic regression pipeline: `make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))`.
- RBF SVM pipeline: `make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma="scale"))`.
- StandardScaler is fitted on training features only. Confirmed from the code: `clf.fit(Xtr, ytr)` on the pipeline, and validation and test are only transformed/scored. This is the answer to the earlier question and it is locked.
- C grid: {0.1, 1, 10}.
- C selection: the candidate with the highest validation accuracy is kept. The comparison is strict `>`, so the first maximum wins.
- Test predictions: computed once with the selected classifier.
- Every logistic regression run selected C = 0.1, the smallest value in the grid (VERIFIED from Cell 7 table). Limitation stated in report Section 6.

### 3.5 Unsupervised analysis (VERIFIED from report Section 3.4 and Cell 9)
- Input: frozen EfficientNet-B0 features for all 472 images (both train and test, labels not used for fitting).
- Steps: StandardScaler, then PCA to 50 components, then KMeans with k = 10, `n_init = 20`, k-means++ initialisation.
- Evaluation after fitting: adjusted Rand index (ARI), normalised mutual information (NMI). Labels used only here.
- Visualisation: t-SNE, 2-D, points coloured by true class (left) and by KMeans cluster (right).
- Report statement: this step uses all images, so it describes the dataset and is not a test accuracy.

### 3.6 Near-duplicate detection (VERIFIED from Cells 10 and 11)
- Features: frozen EfficientNet-B0 features, L2-normalised per vector.
- Similarity: cosine similarity for every pair of images.
- Number of distinct pairs: 111,156 = 472 x 471 / 2 (COMPUTED).
- Cell 10 appears to print the top pairs (the loop condition is not visible in the screenshot; the printed pairs are above 0.95). Pairs are printed by index: `i, j = iu[0][k], iu[1][k]` then `print(round(sims[k], 4), paths[i], "|", paths[j])`).
- Cell 11 uses the mid-range selection:

```python
mid = np.where((sims > 0.92) & (sims <= 0.95))[0]
print(len(mid), "pairs between 0.92 and 0.95")
for k in mid[:10]:
    i, j = iu[0][k], iu[1][k]
    print(round(sims[k], 4), paths[i], "|", paths[j])
```

- Pair-split lookup cell (verified code):

```python
pairs = [
    (r"C:\Users\mdony\Downloads\Fashion_Project\DataSet\Shorts\img_00000030.jpg",
     r"C:\Users\mdony\Downloads\Fashion_Project\DataSet\Shorts\img_00000044.jpg"),
    (r"C:\Users\mdony\Downloads\Fashion_Project\DataSet\Sweatpants\img_00000025.jpg",
     r"C:\Users\mdony\Downloads\Fashion_Project\DataSet\Sweatpants\img_00000044.jpg"),
]
files = [p for pair in pairs for p in pair]
print(df[df.path.isin(files)][["path", "split", "label"]])
```

- Results of this check are in Section 4.10.

### 3.7 Evaluation metrics (VERIFIED from report Section 3.6 and tables)
- Accuracy = proportion correct.
- Macro F1 = unweighted mean of the ten per-class F1-scores (main summary metric). Verified: macro averages in Table 4 equal the mean of the per-class values.
- Per-class F1 reported in Section 4.2. Confusion matrices in Section 4.3.
- Purity (report Section 4.4): label each cluster with its most common class, then count correct. COMPUTED: 253 of 472 = 53.6%, reported as "about 54%" and marked as derived from Table 6.
- Approximate 95% confidence interval (normal approximation, n = 95): 1.96 x sqrt(p(1-p)/95). COMPUTED: about plus or minus 8.3 points at p = 0.78 and about plus or minus 9.2 points at p = 0.70. Report says "about plus or minus 8 to 9 percentage points".
- One test image = 1.05 percentage points (COMPUTED: 1/95).
- One validation image = 1.75 percentage points (COMPUTED: 1/57).

### 3.8 Tool and library settings (VERIFIED from report Table 2)

| Setting | Fine-tuned CNNs | Frozen features + classical classifiers |
|---|---|---|
| Input size | 224 x 224 | 224 x 224 |
| Pretrained weights | ImageNet | ImageNet |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-2 | Logistic regression; RBF SVM |
| Schedule | Cosine decay over 15 epochs | Not applicable |
| Batch size | 32 | Not applicable |
| Label smoothing | 0.1 | Not applicable |
| Mixed precision | fp16 (AMP) | Not applicable |
| Model selection | Best validation accuracy over epochs | Best validation accuracy over C in {0.1, 1, 10} |
| Random seed | 42 | 42 |
| Hardware | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB | Feature extraction on the same GPU |
| Software | PyTorch 2.16.0 (CUDA build), torchvision 0.31 | scikit-learn |

---

## 4. Verified Outputs, Metrics & Key Decisions

### 4.1 Fine-tuned training log (VERIFIED, Cell 5 output, attachment e47b54bb-attachment.txt)

| Model | Best validation accuracy | Epoch(s) of best validation (log numbering, from 1) | Training accuracy reached 1.000 at epoch | Test accuracy | Test macro F1 |
|---|---:|---|---:|---|---:|
| ResNet18 | 0.772 | 4 and 7 | 9 | 0.653 (62/95) | 0.628 |
| ResNet50 | 0.842 | 7 and 11 | 7 | 0.684 (65/95) | 0.655 |
| EfficientNet-B0 | 0.860 | 8 | 11 | 0.705 (67/95) | 0.694 |

- Final validation loss (figure endpoint): EfficientNet-B0 0.937, ResNet18 1.076, ResNet50 0.970.
- Report Section 4.1 wording: validation peaks for ResNet18 and EfficientNet-B0 came before training accuracy reached 100%. ResNet50 peaked at epoch 7, the same epoch where training reached 100%, and matched 0.842 again at epoch 11.
- Figure check (VERIFIED on curves_efficientnet_b0.png): loss panel on the left, accuracy panel on the right. The report's Figure 1 caption matches this.
- Report statement "after the fourth epoch, between about 0.67 and 0.86" came from the log summary (UNVERIFIED against the ResNet18 curve in this thread).

### 4.2 SVM on frozen ResNet18 features (VERIFIED, Cell 6 output)
- C = 0.1: validation accuracy 0.140.
- C = 1: validation accuracy 0.772 (selected).
- C = 10: validation accuracy 0.737.
- Test accuracy (C = 1): 0.642 (61/95). Test macro F1: 0.625.

### 4.3 Frozen features, all backbones (VERIFIED, Cell 7 output table)

| Features | Classifier | best_C | Validation accuracy | Test accuracy | Test macro F1 |
|---|---|---:|---:|---:|---:|
| EfficientNet-B0 frozen | LogReg | 0.1 | 0.842 | 0.779 (74/95) | 0.765 |
| ResNet18 frozen | LogReg | 0.1 | 0.702 | 0.726 (69/95) | 0.710 |
| ResNet50 frozen | LogReg | 0.1 | 0.789 | 0.684 (65/95) | 0.667 |
| EfficientNet-B0 frozen | SVM (RBF) | 10 | 0.754 | 0.705 (67/95) | 0.687 |
| ResNet18 frozen | SVM (RBF) | 1 | 0.772 | 0.642 (61/95) | 0.625 |
| ResNet50 frozen | SVM (RBF) | 10 | 0.649 | 0.568 (54/95) | 0.565 |

Output CSV: `classical_on_frozen_cnn_features.csv`.

### 4.4 Table 3 in report: all nine models (VERIFIED against 4.1 and 4.3)

| Features and model | Classifier | Validation accuracy | Test accuracy | Test macro F1 |
|---|---|---:|---|---:|
| Frozen EfficientNet-B0 | Logistic regression, C = 0.1 | 0.842 | 0.779 (74/95) | 0.765 |
| Frozen ResNet18 | Logistic regression, C = 0.1 | 0.702 | 0.726 (69/95) | 0.710 |
| Fine-tuned EfficientNet-B0 | Softmax output layer | 0.860 | 0.705 (67/95) | 0.694 |
| Frozen EfficientNet-B0 | RBF SVM, C = 10 | 0.754 | 0.705 (67/95) | 0.687 |
| Frozen ResNet50 | Logistic regression, C = 0.1 | 0.789 | 0.684 (65/95) | 0.667 |
| Fine-tuned ResNet50 | Softmax output layer | 0.842 | 0.684 (65/95) | 0.655 |
| Fine-tuned ResNet18 | Softmax output layer | 0.772 | 0.653 (62/95) | 0.628 |
| Frozen ResNet18 | RBF SVM, C = 1 | 0.772 | 0.642 (61/95) | 0.625 |
| Frozen ResNet50 | RBF SVM, C = 10 | 0.649 | 0.568 (54/95) | 0.565 |

### 4.5 Table 4 in report: per-class F1 on test set (VERIFIED)

| Class | Test images | Fine-tuned EffNet-B0 | Fine-tuned ResNet50 | Fine-tuned ResNet18 | Frozen EffNet-B0 + LR |
|---|---:|---:|---:|---:|---:|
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
| Macro average | 95 | 0.694 | 0.655 | 0.628 | 0.765 |

Report text (verified): Hoodie and Sweatpants have F1 of at least 0.815 and at most 0.960 across the four models. Skirt is the weakest class for all three fine-tuned networks (0.200 to 0.462). Romper for fine-tuned models is 0.444 to 0.571. Frozen EfficientNet-B0 + LR is the highest for Jacket (0.818), Shorts (0.762) and Sweatpants (0.957). Fine-tuned ResNet50 is higher for Hoodie (0.960 against 0.923).

### 4.6 Confusion matrices (VERIFIED by reading Figure 2 PNGs)
Row = true class, column = predicted class. Column order in all four: Dress, Hoodie, Jacket, Leggings, Robe, Romper, Shorts, Skirt, Sweater, Sweatpants. Row sums equal the test counts (9, 12, 11, 9, 7, 10, 9, 8, 8, 12).

Fine-tuned ResNet50 (`cm_resnet50.png`):

| True \ Pred | Dress | Hoodie | Jacket | Leggings | Robe | Romper | Shorts | Skirt | Sweater | Sweatpants |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dress | 6 | 0 | 0 | 0 | 1 | 0 | 2 | 0 | 0 | 0 |
| Hoodie | 0 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Jacket | 0 | 1 | 7 | 0 | 1 | 0 | 0 | 0 | 0 | 2 |
| Leggings | 2 | 0 | 0 | 6 | 1 | 0 | 0 | 0 | 0 | 0 |
| Robe | 0 | 0 | 1 | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| Romper | 2 | 0 | 0 | 0 | 0 | 4 | 4 | 0 | 0 | 0 |
| Shorts | 1 | 0 | 0 | 0 | 0 | 1 | 6 | 1 | 0 | 0 |
| Skirt | 0 | 0 | 0 | 0 | 1 | 2 | 3 | 1 | 1 | 0 |
| Sweater | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 0 | 5 | 0 |
| Sweatpants | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 12 |

Fine-tuned EfficientNet-B0 (`cm_efficientnet_b0.png`):

| True \ Pred | Dress | Hoodie | Jacket | Leggings | Robe | Romper | Shorts | Skirt | Sweater | Sweatpants |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dress | 6 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 |
| Hoodie | 0 | 11 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Jacket | 0 | 0 | 7 | 1 | 1 | 0 | 0 | 0 | 0 | 2 |
| Leggings | 0 | 1 | 0 | 6 | 0 | 0 | 1 | 0 | 1 | 0 |
| Robe | 0 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| Romper | 3 | 0 | 0 | 0 | 0 | 5 | 1 | 1 | 0 | 0 |
| Shorts | 0 | 0 | 0 | 0 | 0 | 1 | 6 | 2 | 0 | 0 |
| Skirt | 0 | 0 | 1 | 2 | 0 | 1 | 1 | 3 | 0 | 0 |
| Sweater | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 6 | 0 |
| Sweatpants | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |

Fine-tuned ResNet18 (`cm_resnet18.png`):

| True \ Pred | Dress | Hoodie | Jacket | Leggings | Robe | Romper | Shorts | Skirt | Sweater | Sweatpants |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dress | 4 | 0 | 0 | 0 | 1 | 2 | 2 | 0 | 0 | 0 |
| Hoodie | 0 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Jacket | 0 | 2 | 5 | 0 | 3 | 0 | 0 | 0 | 0 | 1 |
| Leggings | 0 | 0 | 1 | 6 | 0 | 0 | 1 | 0 | 0 | 1 |
| Robe | 0 | 0 | 1 | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| Romper | 3 | 0 | 0 | 0 | 0 | 6 | 1 | 0 | 0 | 0 |
| Shorts | 0 | 0 | 0 | 0 | 0 | 1 | 6 | 2 | 0 | 0 |
| Skirt | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 3 | 1 | 0 |
| Sweater | 0 | 1 | 3 | 0 | 1 | 0 | 0 | 0 | 3 | 0 |
| Sweatpants | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |

Frozen EfficientNet-B0 + logistic regression (`cm_efficientnet_b0_frozen_LR.png`):

| True \ Pred | Dress | Hoodie | Jacket | Leggings | Robe | Romper | Shorts | Skirt | Sweater | Sweatpants |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dress | 6 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 |
| Hoodie | 0 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Jacket | 0 | 1 | 9 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Leggings | 0 | 0 | 1 | 7 | 0 | 0 | 1 | 0 | 0 | 0 |
| Robe | 0 | 0 | 1 | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| Romper | 3 | 0 | 0 | 1 | 0 | 5 | 0 | 0 | 1 | 0 |
| Shorts | 0 | 0 | 0 | 0 | 0 | 1 | 8 | 0 | 0 | 0 |
| Skirt | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 4 | 0 | 0 |
| Sweater | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 6 | 0 |
| Sweatpants | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |

### 4.7 Table 5 in report: confusion rule and rows (VERIFIED against 4.6; COMPUTED totals)
- Rule used in the report: include each confusion (true to predicted, off-diagonal) with at least 5 test images in total across the four models in Figure 2.
- Columns: fine-tuned EfficientNet-B0, fine-tuned ResNet50, fine-tuned ResNet18, frozen EfficientNet-B0 + LR.

| True class to predicted | FT EffNet-B0 | FT ResNet50 | FT ResNet18 | Frozen EffNet-B0 + LR | Total (COMPUTED) |
|---|---:|---:|---:|---:|---:|
| Romper to Dress | 3 | 2 | 3 | 3 | 11 |
| Skirt to Shorts | 1 | 3 | 2 | 2 | 8 |
| Skirt to Romper | 1 | 2 | 2 | 2 | 7 |
| Dress to Shorts | 1 | 2 | 2 | 1 | 6 |
| Romper to Shorts | 1 | 4 | 1 | 0 | 6 |
| Shorts to Skirt | 2 | 1 | 2 | 0 | 5 |
| Jacket to Robe | 1 | 1 | 3 | 0 | 5 |
| Jacket to Sweatpants | 2 | 2 | 1 | 0 | 5 |

- Every other off-diagonal cell totals fewer than five images across the four models. The full matrices in Section 4.6 are the complete record. Below-threshold totals (COMPUTED from Section 4.6): Shorts to Romper 4, Dress to Romper 4, Dress to Robe 4, Jacket to Hoodie 4, Sweatpants to Hoodie 4, Leggings to Shorts 3, Robe to Jacket 3, Sweater to Shorts 3, Sweater to Jacket 3, Jacket to Leggings 2, Leggings to Jacket 2, Skirt to Leggings 2, Skirt to Sweater 2, Sweater to Hoodie 2, Sweater to Robe 2, Leggings to Dress 2, Hoodie to Jacket 1, Leggings to Hoodie 1, Leggings to Sweater 1, Leggings to Robe 1, Leggings to Sweatpants 1, Shorts to Dress 1, Skirt to Jacket 1, Skirt to Robe 1, Romper to Skirt 1, Romper to Leggings 1, Romper to Sweater 1, Sweater to Romper 1, Sweater to Skirt 1.

Report text consequences (VERIFIED wording in current report):
- Romper is predicted as Dress in three of the four models (3, 3, 3 and 2 in ResNet50). In ResNet50 Shorts is the more common error (4 against 2).
- Skirt is confused most with Shorts (8 total) and Romper (7 total).
- Shorts to Skirt appears in three of the four models.
- Jacket to Robe is 3 in ResNet18. Jacket to Sweatpants is 2 in EfficientNet-B0 and in ResNet50.
- Six of the eight Table 5 rows involve only Dress, Romper, Shorts and Skirt.

### 4.8 Table 6 in report: KMeans against true classes (VERIFIED from Cell 9 cross-tab; row and column totals COMPUTED and matched)
Frozen EfficientNet-B0 features, all 472 images. Columns = cluster ids 0 to 9.

| True class | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dress | 0 | 0 | 0 | 2 | 2 | 10 | 28 | 0 | 1 | 0 | 43 |
| Hoodie | 2 | 1 | 20 | 0 | 0 | 0 | 0 | 27 | 6 | 6 | 62 |
| Jacket | 0 | 0 | 45 | 0 | 2 | 0 | 0 | 1 | 8 | 0 | 56 |
| Leggings | 0 | 33 | 1 | 1 | 1 | 2 | 2 | 0 | 5 | 0 | 45 |
| Robe | 1 | 0 | 0 | 0 | 24 | 1 | 4 | 0 | 3 | 0 | 33 |
| Romper | 0 | 5 | 0 | 11 | 1 | 10 | 24 | 0 | 0 | 0 | 51 |
| Shorts | 0 | 1 | 0 | 15 | 0 | 1 | 24 | 0 | 5 | 0 | 46 |
| Skirt | 0 | 0 | 2 | 1 | 4 | 18 | 14 | 0 | 0 | 0 | 39 |
| Sweater | 0 | 0 | 28 | 0 | 3 | 1 | 4 | 0 | 2 | 0 | 38 |
| Sweatpants | 49 | 8 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 59 |
| Cluster size | 52 | 48 | 96 | 30 | 37 | 43 | 100 | 29 | 31 | 6 | 472 |

- ARI = 0.341. NMI = 0.512.
- Purity = 253/472 = 53.6% (COMPUTED).
- Facts stated in report: Sweatpants cluster 0 holds 49 of 59. Leggings cluster 1 holds 33 of 45. Robe cluster 4 holds 24 of 33. Jacket cluster 2 holds 45 of 56. Sweater cluster 2 holds 28 of 38. Hoodie: 27 in cluster 7, 20 in cluster 2 (of 62). Dress, Romper, Shorts, Skirt: 158 of 179 (88%, COMPUTED) in clusters 3, 5, 6. Cluster 6 is the largest (100 images). Cluster 8 has no dominant class (largest is Jacket, 8 of 31).

### 4.9 Figure 3 (VERIFIED)
- File: `figures/tsne_clusters.png`. Original supplied image had a notebook output banner at the top (rows 0 to 23, Sweatpants row text). The banner was removed by cropping rows 24 to 804 (build step).
- Caption: 2-D t-SNE of frozen EfficientNet-B0 features, all 472 images. Left: true class. Right: KMeans cluster (k = 10). Colours not matched across panels.
- Report observation: Sweatpants form the most compact group at the top; Jacket, Robe and Hoodie occupy recognisable regions in the centre and right; lower-left mixed (Shorts, Romper, Skirt, Dress).

### 4.10 Near-duplicate results (VERIFIED from Cells 10 and 11 output)
- Pairs above 0.98: none. Pairs above 0.99: none.
- Pair 1: similarity 0.9606. Shorts `img_00000044.jpg` and Shorts `img_00000030.jpg`. Same photograph, one version cropped. Both images in `val` (verified).
- Pair 2: similarity 0.9243. Sweatpants `img_00000025.jpg` and Sweatpants `img_00000044.jpg`. Same trousers, front and back. One in `train`, one in `test` (verified).
- Consequence: one test image has a near-duplicate in training. At most one test image is affected, so at most 1.05 percentage points of test accuracy (COMPUTED).
- Only two pairs were above 0.92 (number printed in Cell 11 mid-range: 1 pair between 0.92 and 0.95, which is the 0.9243 pair).

### 4.11 Interpretations locked in the report (VERIFIED wording)
- Logistic regression on frozen features matched or exceeded fine-tuning for every backbone. Test accuracy: frozen EffNet-B0 74 vs fine-tuned 67; frozen ResNet18 69 vs fine-tuned 62; frozen ResNet50 65 vs fine-tuned 65. Macro F1: 0.765 vs 0.694; 0.710 vs 0.628; 0.667 vs 0.655.
- Validation accuracy was a weak guide to test ranking. Fine-tuned EffNet-B0 had the highest validation (0.860, 49 of 57) but scored 7 images lower than frozen EffNet-B0 on test.
- Seven-image advantage of frozen EffNet-B0 over fine-tuned EffNet-B0 is within the uncertainty of each estimate.
- Had validation alone chosen the model, fine-tuned EffNet-B0 would be selected (70.5% test accuracy instead of 77.9%).
- Fine-tuning overfits on 320 training images (training accuracy about 100%, validation levels off).
- These explanations for confusions are hypotheses drawn from the confusion matrices and were not checked by inspecting individual misclassified images.

### 4.12 Earlier wrong statements, now corrected (VERIFIED history)
- Earlier draft: EffNet-B0 best epoch written as 7. Correct: 8 (log numbering).
- Earlier draft: ResNet50 described as "peaked earlier". Corrected: ResNet50 peaked at epoch 7, same epoch training reached 100%.
- Earlier draft: "validation between 0.7 and 0.86 for the whole run". Wrong for ResNet18. Corrected to "after the fourth epoch, between about 0.67 and 0.86".
- Earlier draft: test set and pair numbers were wrong. Corrected: test set 95, pairs 111,156.
- Earlier draft: "Romper is lower-body". Removed (Romper is a one-piece garment).
- Earlier draft: "most Hoodie in cluster 2". Wrong (27 in cluster 7, 20 in cluster 2). Corrected.
- Earlier draft: Section 1 said the near-duplicate check came before modelling. Changed to "after the models had been trained" (see Section 6 open issue).
- Earlier draft: Section 3.6 said "Precision, recall and per-class F1 are reported in Section 4.2". Wrong: only F1 is reported. Corrected.
- Earlier draft: Section 3.2 parameter counts were ImageNet 1000-class counts (11.7, 25.6, 5.3 million). Corrected to the 10-class head values (11.2, 23.5, 4.0 million).
- Earlier draft: Hoodie F1 written as 0.82 in text. Corrected to 0.815 (matches Table 4).
- Earlier draft: "frozen models" in Section 5.2 was ambiguous. Corrected to "logistic-regression models on frozen features".
- Earlier draft: Section 3.7 said "Cell 2" holds the dataset path. Corrected to "the ROOT variable, which holds the dataset path". Cell location of ROOT is not confirmed in the thread.
- Earlier draft: Table 5 "most frequent" rule was incomplete (omitted Romper to Shorts = 4 in ResNet50). Replaced by the rule in Section 4.7.
- Earlier draft: Skirt to Leggings in Table 5 (appeared in one model only). Removed.
- Earlier draft: Figure 3 had a notebook output banner. Cropped.
- Earlier draft: "Leggings" listed as a Skirt confusion in the conclusion. Removed.

### 4.13 What worked (VERIFIED)
- Stratified 80/20 split with a manifest file (reproducible).
- Frozen EffNet-B0 + logistic regression gave the best test result (74/95, 77.9%, macro F1 0.765).
- Clustering reproduced part of the category structure (ARI 0.341, NMI 0.512).
- Report build pipeline (HTML to DOCX/PDF) produced an A4, 13-page report with tables and figures.

### 4.14 What failed or had bugs, and the fix used (VERIFIED)
- torchvision::nms mismatch (`operator torchvision::nms does not exist`). Fix: install torchvision 0.31.* from the cu132 index, restart kernel.
- DOCX heading styles were blue and sans-serif. Cause: style lookup by key failed silently. Fix: match styles by name by iterating the styles collection.
- Pandoc turned images with alt text into captions, duplicating figure captions. Fix: set alt to empty string for figures.
- Table 6 first column wrapped ("Leggin gs"). Fix: fixed column width, first column 24 mm.
- Table 5 split across pages. Fix: first column 42 mm, rows set cantSplit, keep-with-next for small tables and "Table" captions.
- Table 3 placeholders were filled with verified values.
- Tool outputs during the thread contained unrelated instructions (a plugin install suggestion, performance tips, a proxy note). These were not followed and are not part of the project. The user was informed of the plugin suggestion text earlier.

### 4.15 Locked design decisions (do not change without a user request)
- 80/20 protocol with validation inside the 80% portion.
- Seed 42 everywhere the report says seed 42.
- Model selection by validation accuracy only; test once per final model.
- Headline metric: test accuracy; secondary: macro F1.
- StandardScaler fitted on training features only (confirmed from code).
- C grid {0.1, 1, 10} for both logistic regression and RBF SVM.
- Fine-tuning settings (AdamW 3e-4, wd 1e-2, cosine 15 epochs, batch 32, label smoothing 0.1, fp16 AMP).
- Clustering uses all 472 images, labels only for evaluation.
- No MD5 duplicate claim, no image-size range numbers, in the report (these were not verified).
- torchvision version written as 0.31.
- Report wording uses "created or updated" for the artifact.

---

## 5. Current State of Code & Artifacts

### 5.1 Notebook: `Downloads\Project.ipynb` (kernel `Python (fashion)`)
Cell roles known from the thread:
- Cell 2: split and manifest. Full code not retained (see Section 2.4 for the verified fragment).
- Cell 5: fine-tuning of ResNet18, ResNet50, EfficientNet-B0. Full code not retained in this thread. Output retained in Section 4.1.
- Cell 6: SVM on frozen ResNet18 features. Full code retained below.
- Cell 7: classical classifiers on frozen features of all three backbones. Full code retained below.
- Cell 9: KMeans clustering, ARI, NMI, cross-tab, t-SNE. Full code not retained. Output retained in Section 4.8 and 4.9.
- Cells 10 and 11: near-duplicate detection. Fragments retained in Section 3.6.
- Cell 12: "# Cell 12: per-class report and confusion matrix, frozen EfficientNet-B0 + Logistic Regression". Full code not retained. Output matches Section 4.6 (frozen EffNet-B0 + LR matrix).
- Cells 1, 3, 4, 8: not retained in this thread. Cell 1 is assumed to hold imports. Cells 3 and 4 hold `make_loader`, `eval_tf`, `build`, `classes`, `SEED`, `ROOT`, and the transforms. These are referenced by retained code but their source is not in this thread.
- Notebook comment numbering (Cell 9/10 and so on) does not match the report. Not in the report. User said they will fix this in GitHub.

Cell 6 code (verbatim from thread):

```python
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Pretrained ResNet18 শুধু feature extractor হিসেবে (এখানে কোনো training নেই)
backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
backbone.fc = nn.Identity()                  # প্রতি ছবির জন্য 512টা সংখ্যা পাওয়া যাবে
backbone = backbone.to("cuda").eval()

@torch.no_grad()
def extract(split):
    feats, labels = [], []
    for x, y in make_loader(split, eval_tf, False):
        feats.append(backbone(x.to("cuda")).cpu().numpy())
        labels += y.tolist()
    return np.concatenate(feats), np.array(labels)

Xtr, ytr = extract("train")
Xva, yva = extract("val")
Xte, yte = extract("test")
print("feature shape:", Xtr.shape)

# C বাছাই শুধু validation দিয়ে, test দিয়ে না
best_val, best_clf, best_C = -1.0, None, None
for C in [0.1, 1, 10]:
    clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma="scale"))
    clf.fit(Xtr, ytr)
    val_acc = clf.score(Xva, yva)
    print(f"C={C}  val_acc={val_acc:.3f}")
    if val_acc > best_val:
        best_val, best_clf, best_C = val_acc, clf, C

print("best C:", best_C)
pred = best_clf.predict(Xte)
rep = classification_report(yte, pred, labels=list(range(len(classes))),
                            target_names=classes, digits=3, zero_division=0)
print(rep)
open("report_svm_resnet18_features.txt", "w").write(rep)

svm_test_acc = float((pred == yte).mean())
summary = pd.DataFrame(results + [{"arch": "SVM + ResNet18 features",
                                   "best_val_acc": round(best_val, 3),
                                   "test_acc": round(svm_test_acc, 3)}])
summary.to_csv("model_comparison.csv", index=False)
summary
```

Dependencies of Cell 6: `models`, `nn`, `torch`, `np`, `pd`, `classification_report`, `make_loader`, `eval_tf`, `classes`, `results` (list of dicts from Cell 5 with keys `arch`, `best_val_acc`, `test_acc`).

Cell 7 code (verbatim from thread):

```python
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

def get_backbone(arch, finetuned=False):
    m = build(arch, len(classes))                       # ImageNet weights + 10-class head
    if finetuned:
        m.load_state_dict(torch.load(f"best_{arch}.pt", map_location="cuda"))
    if arch.startswith("resnet"):
        m.fc = nn.Identity()                            # শেষের classifier সরিয়ে দিই
    else:
        m.classifier = nn.Identity()
    return m.to("cuda").eval()

@torch.no_grad()
def extract_feats(backbone, split):
    feats, labels = [], []
    for x, y in make_loader(split, eval_tf, False):
        feats.append(backbone(x.to("cuda")).float().cpu().numpy())
        labels += y.tolist()
    return np.concatenate(feats), np.array(labels)

def classical_on_cnn(arch, finetuned=False):
    bb = get_backbone(arch, finetuned)
    Xtr, ytr = extract_feats(bb, "train")
    Xva, yva = extract_feats(bb, "val")
    Xte, yte = extract_feats(bb, "test")
    del bb
    torch.cuda.empty_cache()

    makers = {
        "LogReg": lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)),
        "SVM":    lambda C: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma="scale")),
    }
    out = []
    for name, make in makers.items():
        best_va, best_C, best_clf = -1.0, None, None
        for C in [0.1, 1, 10]:                          # C শুধু validation দিয়ে বাছাই
            clf = make(C).fit(Xtr, ytr)
            va = accuracy_score(yva, clf.predict(Xva))
            if va > best_va:
                best_va, best_C, best_clf = va, C, clf
        pred = best_clf.predict(Xte)                    # test শুধু শেষে
        out.append({
            "features": arch + (" fine-tuned" if finetuned else " frozen"),
            "classifier": name,
            "best_C": best_C,
            "val_acc": round(best_va, 3),
            "test_acc": round(accuracy_score(yte, pred), 3),
            "test_macro_f1": round(f1_score(yte, pred, average="macro"), 3),
        })
    return out

rows = []
for arch in ["resnet18", "resnet50", "efficientnet_b0"]:
    rows += classical_on_cnn(arch, finetuned=False)
frozen_table = pd.DataFrame(rows)
frozen_table.to_csv("classical_on_frozen_cnn_features.csv", index=False)
frozen_table
```

Dependencies of Cell 7: `build(arch, num_classes)` (defined in an earlier cell, not retained), `classes`, `make_loader`, `eval_tf`. Note: `get_backbone` for `finetuned=True` expects checkpoint files `best_{arch}.pt` produced by Cell 5.

Known subtle point: `get_backbone` with `finetuned=False` still calls `build(arch, num_classes)`, which loads ImageNet weights and a 10-class head, then replaces the head with Identity. So frozen features come from ImageNet weights.

### 5.2 Output files (VERIFIED names from code)
- `manifest.csv`: split table (columns path, label, y, split). Delete to re-split.
- `best_resnet18.pt`, `best_resnet50.pt`, `best_efficientnet_b0.pt`: best-validation checkpoints (Cell 5). Names follow `best_{arch}.pt`.
- `report_svm_resnet18_features.txt`: classification report for Cell 6 SVM.
- `model_comparison.csv`: Cell 6 summary (earlier results plus SVM row).
- `classical_on_frozen_cnn_features.csv`: Cell 7 frozen table.
- Training log attachment from the user: `e47b54bb-attachment.txt` (Cell 5 output).

### 5.3 Report source and figures
- Report HTML, current version: `/home/claude/index_v4.html` (sandbox path; may not carry to a new account). Full content is restated in Sections 4 and 5 of this handover.
- Earlier versions: `/home/claude/index.html`, `/home/claude/index_v2.html`, `/home/claude/index_v3.html`.
- Report structure (current):
  - Cover: title, author, student ID, programme, date.
  - Abstract.
  - 1 Introduction.
  - 2 Dataset: 2.1 Overview (Table 1), 2.2 Data split, 2.3 Quality checks.
  - 3 Methodology: 3.1 Preprocessing and augmentation; 3.2 Fine-tuned CNNs; 3.3 Frozen features with classical classifiers; 3.4 Unsupervised analysis; 3.5 Near-duplicate detection; 3.6 Evaluation metrics (Table 2); 3.7 Code availability (highlighted placeholder).
  - 4 Results: 4.1 Supervised classification (Table 3, Figure 1); 4.2 Per-class performance (Table 4); 4.3 Confusion patterns (Figure 2, Table 5); 4.4 Unsupervised clustering (Table 6, Figure 3); 4.5 Near-duplicate check.
  - 5 Analysis: 5.1 Frozen features versus fine-tuning; 5.2 Architecture comparison, validation and uncertainty; 5.3 Hard categories and recurring confusions; 5.4 Unsupervised structure; 5.5 Implications for data quality.
  - 6 Limitations (8 items).
  - 7 Conclusion and Future Work.
  - References (13 items).
- Figures (PNG, supplied by the user in the thread):
  - `figures/curves_efficientnet_b0.png`, `figures/curves_resnet18.png`, `figures/curves_resnet50.png` (Loss left, Accuracy right; x-axis 0 to 14).
  - `figures/cm_efficientnet_b0.png` (fine-tuned EffNet-B0), `figures/cm_efficientnet_b0_frozen_LR.png` (frozen EffNet-B0 + LR), `figures/cm_resnet18.png`, `figures/cm_resnet50.png`.
  - `figures/tsne_clusters.png`: original upload `95e0ba2c-image.png`. Cropped in build to rows 24 to 804 (final size 1748 x 780).
- Figure mapping: confusion matrix titles confirmed in the images.

### 5.4 Build pipeline for DOCX and PDF (VERIFIED from thread)
- Script: `/home/claude/build/make.py`.
- Input: `/home/claude/index_v4.html`.
- Copies figures from `/mnt/user-data/uploads/` into `/home/claude/build/figures/`. The t-SNE copy is then cropped (rows 24 to 804) with Pillow.
- Strips head and style from HTML; cover converted to a heading and paragraphs; heading "1" span replaced by "1 " in headings; curve grids unwrapped; confusion-matrix grid converted to a 2-column table; image widths 600 px for full width, 290 px in cells; alt set to empty.
- Reference document `ref.docx`: A4, margins 25.4 mm, body Times New Roman 11 pt, Compact 11 pt, Heading 1 18 pt, Heading 2 13 pt, Heading 3 11.5 pt, black, captions 9.5 pt. Styles matched by name.
- Pandoc converts report HTML to DOCX.
- Post-processing with python-docx: table borders (top, bottom, inside horizontal); table text 9.5 pt (8 pt for the 12-column Table 6 style table); header and total rows bold; keep-with-next for small tables and "Table" captions; fixed column widths (Table 6 first column 24 mm; Table 5 first column 42 mm); rows cantSplit; yellow highlight on "[TO CONFIRM" or "[ADD" text; centred PAGE field in footer; core properties author and title set.
- Zip cleanup: `zip -d <file>.docx '*/'` (removes folder entries).
- PDF: LibreOffice via `/mnt/skills/public/docx/scripts/office/soffice.py --headless --convert-to pdf`.
- Page previews: `pdftoppm -jpeg -r 70` for checking.
- Result: 13 pages, A4.

### 5.5 Delivered files (VERIFIED from delivery results)
- Current: `Clothing_Classification_Report_2615066014.docx` (file_uuid `5967a5fc-8e9a-4121-adba-5c48866c917f`) and `Clothing_Classification_Report_2615066014.pdf` (file_uuid `39c53b4a-54b6-4c43-959d-8dff6ace33a9`). Delivered 2026-12-28 as the final report, 13 pages.
- Superseded earlier deliveries: DOCX `12e99c8e-158b-4856-b691-2bde64798d72` and PDF `d1d6fd0a-f854-4322-bde4-433d6e6d58ba` (11 pages, first 80/20 version); DOCX `569f906d-6fab-4c38-ad13-afd796b221e8` and PDF `43ab2dc0-f272-445a-aff9-ddaccdfd11fd` (12 pages, GitHub placeholder added); DOCX `a7d228a0-e1f0-4dcc-af47-4ef5349e9a21` and PDF `fb98b480-046d-4de7-a7cd-8acc9af1fa0b` (13 pages, review corrections).

### 5.6 Web artifact (VERIFIED from publish results)
- Title: "Clothing Image Classification: Transfer Learning, Classical Classifiers and Unsupervised Analysis".
- Slug: `6d4854d4-c61c-46ff-902d-a594a131c2e4`.
- URL: `https://claude.ai/artifact/EVh5vnvVkwaNah79n9EGPd`.
- Current version: `1798419387-710b` (411 lines in index.html, matches index_v4).
- Owner-only (not shared). Previous versions: `1798372266-93aa`, `1798371580-a69e`, `1798359933-9488`.
- Files: `index.html` plus eight figures (`figures/cm_efficientnet_b0.png`, `figures/cm_efficientnet_b0_frozen_LR.png`, `figures/cm_resnet18.png`, `figures/cm_resnet50.png`, `figures/curves_efficientnet_b0.png`, `figures/curves_resnet18.png`, `figures/curves_resnet50.png`, `figures/tsne_clusters.png`).
- Tool instruction: say "created or updated", not "published".

### 5.7 Items in the thread that are NOT in the report (by design)
- Image size range, file size range, MD5 duplicate count: NOT verified; the report says only "vary widely" for size.
- Check cell proposed for those values: NOT RUN. The user asked to ignore it. The report is final without it.

---

## 6. Exact Stopping Point & Next Steps

### 6.1 Where we stopped (VERIFIED)
- Last deliverable: revised report, 13 pages, DOCX and PDF, sent to the user. Web artifact updated to version `1798419387-710b`.
- The report has all review items addressed except the items in Section 6.2.
- The only highlighted placeholder in the report is `[ADD GITHUB LINK]` in Section 3.7.
- Last user message before this handover: a wide screenshot (2713 x 1176 px) with no text. Its purpose was NOT determined. The assistant asked the user what it is for. No answer is recorded.
- The user then requested this handover document, to migrate the project to a new Claude account.

### 6.2 Open issues (each one is UNRESOLVED)
1. GitHub link: not provided. `[ADD GITHUB LINK]` must be replaced in Section 3.7 of `index_v4.html`, in the rebuilt DOCX and PDF, and in the web artifact.
2. Cover date: "27 December 2026". Today is 2026-12-28. The user has not chosen. Options: keep 27 December or change to 28 December.
3. Section 1 and Limitation 5 timing claim: the report says the near-duplicate check was carried out after the models were trained. This is an assumption. The execution counters in the screenshot ([5] mid-range pair cell, [6] pair-split cell, [7] Cell 12) suggest the duplicate cells may have been run earlier in a kernel session than assumed. Verify the notebook's execution order before submission. If the duplicate check ran before training, Section 1 and Limitation 5 must be rewritten. The split was made before the check in either case (Cell 2 precedes Cells 10 and 11).
4. Epoch numbering in Figure 1 versus the text: the text uses log numbering from 1 (EfficientNet-B0 best validation at epoch 8). The figure x-axis starts at 0 (same peak at x = 7). The report does not say so. A caption note would fix this. NOT applied.
5. torchvision version: report says 0.31. A reviewer suggested 0.29.2. Verify `torchvision.__version__` on the user's machine. NOT verified.
6. Image size range (report: "vary widely"), file size range, and exact-duplicate MD5 count: NOT verified. Reviewer values (106 to 2848 by 136 to 4272 px; 2.4 KB to 3.26 MB; MD5 duplicates 0) were not checked and are NOT in the report.
7. Unexplained screenshot from the user (2713 x 1176 px, no text). Purpose unknown. Ask the user what it is for before acting.
8. Notebook comment numbering (Cell 9/10 and similar) to be corrected in the GitHub code by the user. Not in the report.
9. Validation-inside-80% design: accepted by the user (professor has no extra requirement). Not an open issue.
10. StandardScaler fit-scope question: answered (train only, confirmed from code). Not an open issue.

### 6.3 Immediate next task for a fresh Claude instance
- Do NOT re-explain the project. Read Sections 1 to 5 of this file.
- If the user provides the GitHub link: replace `[ADD GITHUB LINK]` in `index_v4.html` Section 3.7 with the link (as a hyperlink), update the web artifact (publish `index.html` with base version `1798419387-710b` or the newest version returned by get_artifact), rebuild DOCX and PDF with `make.py`, zip-clean the DOCX, convert to PDF, check page count, and send both files at the same filenames.
- If the user confirms the duplicate-check timing (Open issue 3): if the duplicate check ran after training, nothing changes. If it ran before, rewrite the Section 1 sentence and Limitation 5 accordingly, rebuild, and republish.
- If the user says what the screenshot (Open issue 7) is, act on that request only.
- If the user chooses a cover date (Open issue 2), change the cover `<dd>` only, rebuild, republish, and resend.

### 6.4 Things a new Claude instance must not do
- Do not ask the user to re-explain the project, the split, or the StandardScaler question. These are answered.
- Do not change the 80/20 protocol, the validation-inside-80% design, or the C grids.
- Do not add MD5, image-size range, or other unverified numbers to the report.
- Do not use the word "published" for the artifact.
- Do not use "tumi". Use "Apni".
- Do not generate notebook or .py files unless the user asks. Give code in chat, in cells.
