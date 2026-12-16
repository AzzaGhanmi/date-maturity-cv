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
