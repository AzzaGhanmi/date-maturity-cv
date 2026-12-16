# Date Fruit Maturity Estimation in Orchards with Deep Learning: Realistic Evaluation and Generalization to Unseen Varieties

Computer Vision project. École Polytechnique Internationale (Tunis), engineering cycle, 2nd year (2026-2027).

**Author:** Azza Ghanmi (individual project)

---

## 1. Context and problem

Date palms are a key crop in Tunisia and the Middle East. Deciding *when* to harvest a bunch depends on its **maturity stage**, which is still judged by eye. A camera-based system could support harvesting robots or yield monitoring.

Published deep learning models report **95-99 % accuracy** on public date datasets. However, these datasets contain **many photos of the same bunch on the same palm**, taken from different angles and on different days. When images are split *at random* between training and testing, the model can recognise a palm it has already seen instead of the maturity stage. This is called **data leakage**, and it makes scores look better than they would be in a real orchard.

**Research question:** *Does a maturity classifier remain reliable on palms, and on date varieties, that it has never seen during training?*

This matters in practice: Tunisia's main variety, **Deglet Nour**, is absent from the public dataset used here, so a deployed model would have to work on an unseen variety.

## 2. Objectives

1. Train a CNN to classify the **7 maturity stages** of date bunches from orchard images.
2. Compare three evaluation protocols to measure how optimistic a random split is.
3. Compare a CNN trained from scratch with a pre-trained network (transfer learning).
4. Explain the predictions with **Grad-CAM** (does the model look at the dates, or at the background?).

## 3. Proposed solution

| Protocol | How the data is split | What it measures |
|---|---|---|
| **P1 - random** | images shuffled at random (70 / 15 / 15 %) | score comparable to the literature (leaky) |
| **P2 - palm** | each palm entirely in train, validation **or** test | generalization to **new palms** |
| **P3 - variety** | one whole variety kept for testing (leave-one-variety-out) | generalization to a **new variety** |

The difference between P1 and P2/P3 quantifies the leakage.

## 4. Approaches and architectures

| Model | Why |
|---|---|
| **Simple CNN** (4 conv blocks, trained from scratch) | baseline: what can be learned without pre-training |
| **EfficientNet-B0** (pre-trained on ImageNet, fine-tuned) | strong accuracy for a small size (about 4 M parameters with the 7-class head) |
| MobileNetV3-Small (optional) | very light, realistic for an embedded system on a robot |

Training choices (justified in `docs/journal.md`):
- **Weighted cross-entropy loss**: the classes are imbalanced (ratio 2.5).
- **Data augmentation without hue/saturation changes**: colour is the main sign of maturity, so changing it would corrupt the label.
- **Early stopping on validation macro F1**, cosine learning-rate schedule, AdamW, fixed seed (42).

**Metrics:** accuracy, **macro F1-score** (main metric, robust to imbalance), per-class F1, confusion matrix. **Explainability:** Grad-CAM.

## 5. Dataset

**Date Fruit Dataset for Automated Harvesting and Visual Yield Estimation** (King Saud University), IEEE DataPort, Open Access, license **Creative Commons Attribution**.
DOI: [10.21227/x46j-sk98](https://doi.org/10.21227/x46j-sk98)

| Item | Value |
|---|---|
| Images | 8,079 (224 x 224, JPG); **6,647 labelled** for maturity |
| Varieties | 5: Barhi, Khalas, Meneifi, Naboot Saif, Sullaj |
| Palms | 29 (5 per variety, 9 for Sullaj) |
| Maturity stages | 7: Immature-1, Immature-2, Pre-Khalal, Khalal, KhalalwithRutab, Pre-Tamar, Tamar |
| Imaging sessions | 6 (June to September 2016) |

File names encode the metadata: `K5.S3.B.67.JPG` = variety **K**halas, palm **K5**, session **S3**, photo 67.
Download and preparation instructions: [`data/README.md`](data/README.md). The images are **not** stored in this repository.

## 6. Preliminary findings (exploratory analysis)

See [`notebooks/01_exploratory_analysis.ipynb`](notebooks/01_exploratory_analysis.ipynb).

- **The official train/test split leaks:** all **29 palms appear in both** the official training set and the official test set.
- The classes are **imbalanced**: from 659 (Khalal) to 1,660 (KhalalwithRutab) images.
- Not every variety covers all stages: Meneifi has no Pre-Tamar/Tamar, Naboot Saif has no Khalal. Only **Khalas and Sullaj** cover all 7 stages, so they are the test varieties for P3.
- Mean image colour overlaps strongly between stages (sky, leaves and trunk dominate the image): a CNN must learn to locate the bunch.

| Protocol | Train | Val | Test | Palms shared train/test |
|---|---|---|---|---|
| P1 random | 4,652 | 997 | 998 | 29 |
| P2 palm | 3,990 | 1,188 | 1,469 | **0** |
| P3 variety (test = Khalas) | 4,304 | 983 | 1,360 | **0** |

## 7. Results

Experiments are run on Google Colab (T4 GPU) with `notebooks/02_train_colab.ipynb`. The full table is written to `results/summary.csv`.

*Results table: to be completed after the training runs.*

## 8. Main steps

1. Topic definition, dataset selection and download ✅
2. Repository structure and data pipeline (labels parsing, 3 protocols) ✅
3. Exploratory analysis and leakage check ✅
4. Training: Simple CNN and EfficientNet-B0 under P1, P2, P3
5. Evaluation: metrics, confusion matrices, Grad-CAM
6. Critical analysis and presentation

## 9. Repository structure

```
date-maturity-cv/
├── README.md
├── requirements.txt
├── .gitignore
├── data/README.md            how to download and prepare the dataset
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   └── 02_train_colab.ipynb
├── src/
│   ├── config.py             paths, classes, hyper-parameters
│   ├── prepare_data.py       extracts the downloaded zip files
│   ├── data_preprocessing.py labels, protocols P1/P2/P3, transforms, dataset
│   ├── model.py              Simple CNN, EfficientNet-B0, MobileNetV3
│   ├── train.py              training + test evaluation of one experiment
│   ├── evaluate.py           metrics, confusion matrix, results summary
│   └── gradcam.py            Grad-CAM visualisations
├── models/README.md          trained weights (kept out of GitHub)
├── results/                  metrics, figures, summary table
└── docs/
    ├── references.md
    └── journal.md            work log and decisions
```

## 10. Technologies

Python 3.10+, PyTorch, torchvision, scikit-learn, pandas, NumPy, OpenCV, Matplotlib, Jupyter, Google Colab (GPU).

## 11. Installation and usage

```bash
git clone https://github.com/AzzaGhanmi/date-maturity-cv.git
cd date-maturity-cv
pip install -r requirements.txt

# 1. Prepare the data (after downloading the two zip files, see data/README.md)
python src/prepare_data.py --images-zip "DATASET-1 (224 X 224).zip" \
                           --annotations-zip "DATASET-1 (annotation files).zip"

# 2. Train and evaluate one experiment
python src/train.py --model efficientnet_b0 --protocol palm
python src/train.py --model efficientnet_b0 --protocol variety --test-variety Khalas

# 3. Summary table and Grad-CAM
python src/evaluate.py --summary
python src/gradcam.py --experiment efficientnet_b0_palm
```

A GPU is strongly recommended: use `notebooks/02_train_colab.ipynb` on Google Colab.

## 12. References and academic integrity

The dataset, the original articles and all methods used are cited in [`docs/references.md`](docs/references.md).
