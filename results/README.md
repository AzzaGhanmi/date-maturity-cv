# Results

## Content

```
results/
├── figures/                     exploratory analysis (notebook 01)
│   ├── class_distribution.png   images per maturity stage
│   ├── examples_per_stage.png   two example images per stage
│   ├── hue_per_stage.png        mean image hue per stage
│   └── protocols.csv            size of train/val/test for P1, P2, P3
├── <experiment>/                one folder per training run (src/train.py)
│   ├── metrics.json             accuracy, macro F1, per-class F1, settings
│   ├── history.csv              loss and validation scores per epoch
│   ├── confusion_matrix.png     normalised by row (% of the true class)
│   ├── predictions.csv          prediction for every test image
│   ├── split.csv                train/val/test assignment of every image
│   └── gradcam.png              Grad-CAM examples (src/gradcam.py)
└── summary.csv                  one line per experiment (src/evaluate.py --summary)
```

Experiment names: `<model>_<protocol>[_<test variety>]`, for example `efficientnet_b0_palm`.

## Summary table

*To be completed after the training runs on Google Colab.*

| Model | Protocol | Test images | Accuracy | Macro F1 |
|---|---|---|---|---|
| EfficientNet-B0 | P1 random | | | |
| EfficientNet-B0 | P2 palm | | | |
| EfficientNet-B0 | P3 variety (Khalas) | | | |
| EfficientNet-B0 | P3 variety (Sullaj) | | | |
| Simple CNN | P1 random | | | |
| Simple CNN | P2 palm | | | |

## How to read the results

- **Macro F1** is the main metric: it gives the same weight to every maturity stage, so a model that only recognises the frequent stages is penalised.
- The **gap between P1 and P2** measures the data leakage caused by a random split.
- The **gap between P2 and P3** measures the extra difficulty of an unseen variety.
- The confusion matrices show whether errors happen mostly between **neighbouring stages** (e.g. Khalal / KhalalwithRutab), which is expected because maturity is continuous.
