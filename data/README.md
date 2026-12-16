# Data

The dataset is **not stored in this repository** (too large for GitHub). Follow these steps to get it.

## Source

**Date Fruit Dataset for Automated Harvesting and Visual Yield Estimation**
H. Altaheri, M. Alsulaiman, M. Faisal, G. Muhammad (King Saud University). IEEE DataPort.
DOI: [10.21227/x46j-sk98](https://doi.org/10.21227/x46j-sk98) · License: **Creative Commons Attribution** (the authors must be cited).

## 1. Download

1. Create a free IEEE account and log in on [IEEE DataPort](https://ieee-dataport.org/open-access/date-fruit-dataset-automated-harvesting-and-visual-yield-estimation).
2. In **Dataset Files**, download only these two files:

| File | Size | Content |
|---|---|---|
| `DATASET-1 (224 X 224).zip` | 108 MB | the 8,079 images resized to 224 x 224 |
| `DATASET-1 (annotation files).zip` | 104 KB | the label files |

The other files (42 GB high-resolution images, DATASET-2 videos and weights) are not needed.

## 2. Prepare

From the root of the repository:

```bash
python src/prepare_data.py --images-zip "path/to/DATASET-1 (224 X 224).zip" \
                           --annotations-zip "path/to/DATASET-1 (annotation files).zip"
```

Expected result:

```
data/
├── README.md
├── images/          8,079 .JPG files
└── annotations/     10 .txt files
```

## 3. Content of the annotation files

| File | Used | Content |
|---|---|---|
| `DateMaturity_7-classes_train.txt` / `_test.txt` | ✅ | maturity stage of 6,647 images (official split) |
| `DateTypes_train.txt` / `_test.txt` | - | variety (also readable from the file name) |
| `ImagingSessions.txt` | - | date of each imaging session (S1 = 29/06/2016 … S6 = 21/09/2016) |
| `DateMaturity_5-classes-D/E_*.txt` | - | alternative 5-class versions |
| `HarvestinDecision_test.txt` | - | harvesting decision (other task) |

Line format: `\DATASET-1\B1.S1.B.1.JPG 1_Immature-1` (Windows line endings, handled by the code).

## 4. File names

`K5.S3.B.67.JPG` → variety **K** (Khalas), palm **K5**, imaging session **S3**, photo number 67.

| Letter | Variety |
|---|---|
| B | Barhi |
| K | Khalas |
| M | Meneifi |
| N | Naboot Saif |
| S | Sullaj |

The palm identifier is what makes protocols P2 (split by palm) and P3 (split by variety) possible.

## 5. Pre-processing

- Images are already 224 x 224: they are only converted to tensors and normalised with the ImageNet mean and standard deviation.
- Training augmentation: horizontal flip, rotation (±15°), small brightness/contrast changes. **No hue or saturation change**, because colour carries the maturity information.
- Images without a maturity label are not used.
