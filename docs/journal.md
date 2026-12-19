# Work log

Decisions, problems met and results, in chronological order.

## 2026-12-16: Dataset, pipeline and exploratory analysis

**Dataset download**
- Downloaded only the 224 x 224 version (108 MB) and the annotation files (104 KB) instead of the 42 GB high-resolution images. The models use 224 x 224 inputs anyway.
- The "Categorized" 224 x 224 version (649 MB) was not used: it is sorted by *variety*, not by maturity. Maturity labels come from the annotation files.

**Label decisions**
- Kept the **7 maturity stages** defined by the authors instead of grouping them into 4. No arbitrary regrouping to justify, and results stay comparable with the original article.
- Images without a maturity label (1,432 out of 8,079) are not used.

**Problems found and fixed**
- Annotation files use Windows line endings (`\r\n`) and the last line has no line ending. Every line is stripped when reading, otherwise "Tamar" and "Tamar\r" would be two different classes.
- Not every variety reaches every stage (no Tamar for Meneifi, no Khalal for Naboot Saif). The macro F1 is therefore averaged only over the stages present in the test set, and P3 uses Khalas and Sullaj, the two varieties covering all 7 stages.

**Key finding: leakage in the official split**
- The palm identifier is in the file name (`K5.S3.B.67.JPG` → palm K5).
- All 29 palms appear in both the official train set and the official test set.
- Three protocols implemented in `src/data_preprocessing.py`: P1 random, P2 by palm, P3 by variety. An automatic check stops the program if a palm ends up in two splits under P2 or P3.

**Training choices**
- Weighted cross-entropy because classes are imbalanced (659 to 1,660 images, ratio 2.5).
- No hue/saturation augmentation: colour is the label.
- Early stopping on validation macro F1 (patience 4), AdamW, cosine schedule, seed 42.

**Pipeline check**
- End-to-end test on CPU with 200-400 images (1-2 epochs): training, test evaluation, confusion matrix, Grad-CAM and summary all run without error. These test runs are not results.

**Next steps**
- Run the 6 experiments on Google Colab (GPU) with `notebooks/02_train_colab.ipynb`.
- Fill the results table, analyse confusion matrices and Grad-CAM.

## 2026-12-17: Training on Google Colab

- Data uploaded to Google Drive (`date-maturity-data`), code cloned from GitHub in Colab, T4 GPU.
- Six experiments run with `notebooks/02_train_colab.ipynb` (about 30 s per epoch for EfficientNet-B0).
- Results and models saved to Google Drive (`results.zip`, `models.zip`); models stay out of GitHub.

## 2026-12-18: Results analysis

- EfficientNet-B0: macro F1 0.948 (P1) → 0.822 (P2) → 0.548 (P3 Sullaj) / 0.221 (P3 Khalas).
- Simple CNN: 0.729 (P1) → 0.625 (P2). Transfer learning gives about +0.20 macro F1.
- The P1 → P2 drop (about 10 accuracy points) confirms the optimism of random splits on this dataset.
- P3 Khalas: almost every image is predicted as an immature stage. Hypothesis: stage colours differ between varieties. Conclusion: no deployment on Deglet Nour without Deglet Nour training data.
- Confusions are between neighbouring stages; Grad-CAM focuses on the bunches.
- Added two summary figures: `results/figures/f1_by_protocol.png`, `results/figures/training_curves.png`.

## 2026-12-17: Training on Google Colab

- Data uploaded to Google Drive; code cloned from GitHub in Colab (T4 GPU, about 30 s per epoch for EfficientNet-B0).
- Six experiments run with seed 42: EfficientNet-B0 under P1, P2, P3 (Khalas, Sullaj) and the simple CNN under P1 and P2.
- Results and models saved to Google Drive (`results.zip`, `models.zip`).

## 2026-12-18: Results analysis

| Model | Protocol | Accuracy | Macro F1 |
|---|---|---|---|
| EfficientNet-B0 | P1 random | 95.7 % | 0.948 |
| EfficientNet-B0 | P2 palm | 85.9 % | 0.822 |
| EfficientNet-B0 | P3 Sullaj | 55.5 % | 0.548 |
| EfficientNet-B0 | P3 Khalas | 28.3 % | 0.221 |
| Simple CNN | P1 random | 74.4 % | 0.729 |
| Simple CNN | P2 palm | 64.1 % | 0.625 |

- Transfer learning: about +0.20 macro F1 over the CNN trained from scratch.
- Leakage: about 10 accuracy points lost when test palms are unseen (P1 -> P2).
- Unseen variety: strong drop; Khalas images are mostly predicted as immature. Hypothesis: stage colours depend on the variety.
- Validation F1 under P3 (0.75-0.79) did not announce the test drop, because validation palms belong to the training varieties.
- P2 confusion matrix: errors between neighbouring stages only. Grad-CAM: attention on the bunches.
- Added `python src/evaluate.py --plots` to draw the comparison figures.
