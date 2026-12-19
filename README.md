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

Six experiments were run on Google Colab (T4 GPU) with `notebooks/02_train_colab.ipynb` (seed 42). Full table: [`results/summary.csv`](results/summary.csv).

| Model | Protocol | Test images | Accuracy | Macro F1 |
|---|---|---|---|---|
| EfficientNet-B0 (pre-trained) | P1 random | 998 | **95.7 %** | **0.948** |
| EfficientNet-B0 (pre-trained) | P2 palm | 1,469 | 85.9 % | 0.822 |
| EfficientNet-B0 (pre-trained) | P3 variety: Sullaj | 1,861 | 55.5 % | 0.548 |
| EfficientNet-B0 (pre-trained) | P3 variety: Khalas | 1,360 | 28.3 % | 0.221 |
| Simple CNN (from scratch) | P1 random | 998 | 74.4 % | 0.729 |
| Simple CNN (from scratch) | P2 palm | 1,469 | 64.1 % | 0.625 |

![Test macro F1 by protocol](results/figures/f1_by_protocol.png)

### Analysis

1. **Transfer learning is essential with a small dataset.** EfficientNet-B0 pre-trained on ImageNet beats the CNN trained from scratch by about **+0.20 macro F1** under both P1 and P2.
2. **The random split overestimates performance.** Moving from P1 (random) to P2 (unseen palms) drops accuracy from 95.7 % to 85.9 % and macro F1 from 0.948 to 0.822. About 10 accuracy points come from the model having already seen the test palms.
3. **Generalization to an unseen variety fails.** With a whole variety kept out, macro F1 falls to 0.55 (Sullaj) and 0.22 (Khalas). For Khalas, the model predicts an *immature* stage for most images, whatever the real stage. A likely explanation is that the colour of each stage depends on the variety, so the colour cues learned on four varieties do not transfer to the fifth. Consequence: the model could not be used as-is on Deglet Nour; images of the target variety are needed for training.
4. **Validation does not detect this failure.** In P3, validation palms come from the training varieties, so validation macro F1 stayed around 0.75-0.79 while the test score on the unseen variety was much lower.
5. **Errors are mostly between neighbouring stages** (e.g. Pre-Khalal / Khalal, Khalal / KhalalwithRutab under P2), which is expected since maturation is continuous. Immature-1 and Tamar are almost never confused.
6. **Grad-CAM** maps (`results/efficientnet_b0_palm/gradcam.png`) show that the model focuses on the date bunches rather than on the sky, leaves or trunk.

### Limitations and future work
- One run per setting (seed 42): repeating P2 with several palm splits (group cross-validation) would give confidence intervals.
- Detecting the bunch first (e.g. YOLO) and classifying only the cropped region could reduce background influence.
- Ordinal classification would better reflect that the stages are ordered.
- Testing on Deglet Nour images would be the real target for Tunisia.

## 8. Demo application

A small web application shows the model working on any photo: it returns the 3 most likely stages with their probabilities and the Grad-CAM map.

- On Google Colab: open [`notebooks/03_demo_colab.ipynb`](notebooks/03_demo_colab.ipynb) and run all cells, then click the public `gradio.live` link.
- Locally (trained weights in `models/`): `python app.py`
- One image in the terminal: `python src/predict.py --image data/images/K5.S3.B.67.JPG`

The default model is `efficientnet_b0_palm`, the one evaluated on palms never seen during training (the realistic setting).

## 9. Main steps

1. Topic definition, dataset selection and download ✅
2. Repository structure and data pipeline (labels parsing, 3 protocols) ✅
3. Exploratory analysis and leakage check ✅
4. Training: Simple CNN and EfficientNet-B0 under P1, P2, P3 ✅
5. Evaluation: metrics, confusion matrices, Grad-CAM ✅
6. Critical analysis ✅
7. Demo application ✅ (prediction + Grad-CAM on a single image)

## 10. Repository structure

```
date-maturity-cv/
├── README.md
├── app.py                    demo web application (Gradio)
├── requirements.txt
├── .gitignore
├── data/README.md            how to download and prepare the dataset
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_train_colab.ipynb
│   └── 03_demo_colab.ipynb
├── src/
│   ├── config.py             paths, classes, hyper-parameters
│   ├── prepare_data.py       extracts the downloaded zip files
│   ├── data_preprocessing.py labels, protocols P1/P2/P3, transforms, dataset
│   ├── model.py              Simple CNN, EfficientNet-B0, MobileNetV3
│   ├── train.py              training + test evaluation of one experiment
│   ├── evaluate.py           metrics, confusion matrix, results summary
│   ├── gradcam.py            Grad-CAM visualisations
│   └── predict.py            prediction for one image (used by the demo)
├── models/README.md          trained weights (kept out of GitHub)
├── results/                  metrics, figures, summary table
└── docs/
    ├── references.md
    └── journal.md            work log and decisions
```

## 11. Technologies

Python 3.10+, PyTorch, torchvision, scikit-learn, pandas, NumPy, OpenCV, Matplotlib, Gradio (demo), Jupyter, Google Colab (GPU).

## 12. Installation and usage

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

# 3. Summary table, comparison figures and Grad-CAM
python src/evaluate.py --summary
python src/evaluate.py --plots
python src/gradcam.py --experiment efficientnet_b0_palm
```

A GPU is strongly recommended: use `notebooks/02_train_colab.ipynb` on Google Colab.

## 13. References and academic integrity

The dataset, the original articles and all methods used are cited in [`docs/references.md`](docs/references.md).
