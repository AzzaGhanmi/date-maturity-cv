"""Load labels, build the three evaluation protocols and the PyTorch dataset.

Protocols (how images are divided into train / validation / test):
    P1 "random"  : images are shuffled at random. Photos of the same palm can
                   end up in train AND test -> risk of data leakage.
    P2 "palm"    : split by palm tree. A palm is entirely in train, OR in
                   validation, OR in test -> the test palms are never seen.
    P3 "variety" : leave-one-variety-out. One whole variety (e.g. Khalas) is
                   kept for testing -> generalization to an unseen variety.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

import config


# ---------------------------------------------------------------------------
# 1. Reading the labels
# ---------------------------------------------------------------------------
def parse_filename(filename: str) -> dict:
    """Decode the information stored in a file name.

    "K5.S3.B.67.JPG" -> variety "Khalas", palm "K5", session "S3".
    """
    parts = filename.split(".")
    palm = parts[0]                       # e.g. "K5"
    return {
        "variety": config.VARIETIES[palm[0]],
        "palm": palm,
        "session": parts[1],              # e.g. "S3"
    }


def read_label_file(path: Path) -> pd.DataFrame:
    """Read one annotation file.

    Each line looks like:  \\DATASET-1\\B1.S1.B.1.JPG 1_Immature-1
    The files use Windows line endings, so every line is stripped.
    """
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        image_path, label = line.split()
        filename = image_path.replace("\\", "/").split("/")[-1]
        stage = label.split("_", 1)[1]    # "1_Immature-1" -> "Immature-1"
        rows.append({"filename": filename, "stage": stage})
    return pd.DataFrame(rows)


def load_metadata(annotations_dir: Path = config.ANNOTATIONS_DIR,
                  images_dir: Path = config.IMAGES_DIR) -> pd.DataFrame:
    """Return one row per labelled image with all useful information.

    Columns: filename, stage, label (0-6), variety, palm, session,
             official_split ("train" or "test" in the authors' split).
    """
    frames = []
    for split_name, file_name in config.MATURITY_FILES.items():
        df = read_label_file(Path(annotations_dir) / file_name)
        df["official_split"] = split_name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    df["label"] = df["stage"].map(config.CLASS_TO_INDEX)
    unknown = df["label"].isna()
    if unknown.any():
        raise ValueError(f"Unknown stages: {df.loc[unknown, 'stage'].unique()}")
    df["label"] = df["label"].astype(int)

    info = df["filename"].apply(parse_filename).apply(pd.Series)
    df = pd.concat([df, info], axis=1)

    # Keep only images that really exist on disk.
    if Path(images_dir).exists():
        exists = df["filename"].apply(lambda f: (Path(images_dir) / f).exists())
        missing = int((~exists).sum())
        if missing:
            print(f"Warning: {missing} labelled images are missing on disk.")
        df = df[exists].reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 2. The three protocols
# ---------------------------------------------------------------------------
def split_random(df: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """P1: stratified random split 70 % / 15 % / 15 % on images."""
    df = df.copy()
    train_idx, rest_idx = train_test_split(
        df.index, test_size=0.30, stratify=df["label"], random_state=seed)
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=0.50, stratify=df.loc[rest_idx, "label"],
        random_state=seed)
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"
    return df


def split_by_palm(df: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """P2: split on palms. For each variety, about 20 % of its palms go to
    test, about 15 % to validation (at least one palm each), the rest to train.
    Doing it per variety keeps all 5 varieties in every part.
    """
    df = df.copy()
    rng = np.random.default_rng(seed)
    palm_to_split = {}
    for variety in sorted(df["variety"].unique()):
        palms = sorted(df.loc[df["variety"] == variety, "palm"].unique())
        rng.shuffle(palms)
        n_test = max(1, round(0.20 * len(palms)))
        n_val = max(1, round(0.15 * len(palms)))
        for i, palm in enumerate(palms):
            if i < n_test:
                palm_to_split[palm] = "test"
            elif i < n_test + n_val:
                palm_to_split[palm] = "val"
            else:
                palm_to_split[palm] = "train"
    df["split"] = df["palm"].map(palm_to_split)
    return df


def split_by_variety(df: pd.DataFrame, test_variety: str,
                     seed: int = config.SEED) -> pd.DataFrame:
    """P3: all images of `test_variety` form the test set. Among the other
    varieties, one random palm per variety is used for validation.
    """
    if test_variety not in df["variety"].unique():
        raise ValueError(f"Unknown variety: {test_variety}")
    df = df.copy()
    rng = np.random.default_rng(seed)
    df["split"] = "train"
    df.loc[df["variety"] == test_variety, "split"] = "test"
    for variety in sorted(df["variety"].unique()):
        if variety == test_variety:
            continue
        palms = sorted(df.loc[df["variety"] == variety, "palm"].unique())
        val_palm = rng.choice(palms)
        df.loc[df["palm"] == val_palm, "split"] = "val"
    return df


def make_split(df: pd.DataFrame, protocol: str, test_variety: str = None,
               seed: int = config.SEED) -> pd.DataFrame:
    """Apply the requested protocol and check it is correct."""
    if protocol == "random":
        out = split_random(df, seed)
    elif protocol == "palm":
        out = split_by_palm(df, seed)
        check_no_palm_leakage(out)
    elif protocol == "variety":
        out = split_by_variety(df, test_variety, seed)
        check_no_palm_leakage(out)
    else:
        raise ValueError("protocol must be 'random', 'palm' or 'variety'")
    return out


def check_no_palm_leakage(df: pd.DataFrame) -> None:
    """Raise an error if one palm appears in more than one split."""
    splits_per_palm = df.groupby("palm")["split"].nunique()
    leaking = splits_per_palm[splits_per_palm > 1]
    if len(leaking):
        raise AssertionError(f"Palms in several splits: {list(leaking.index)}")


def palm_overlap(df: pd.DataFrame, a: str = "train", b: str = "test") -> int:
    """Number of palms present in both split a and split b."""
    palms_a = set(df.loc[df["split"] == a, "palm"])
    palms_b = set(df.loc[df["split"] == b, "palm"])
    return len(palms_a & palms_b)


# ---------------------------------------------------------------------------
# 3. Image transforms and PyTorch dataset
# ---------------------------------------------------------------------------
def get_transforms(train: bool) -> transforms.Compose:
    """Pre-processing applied to every image.

    Data augmentation (train only) uses flips, small rotations and small
    brightness/contrast changes. Hue and saturation are NOT changed on
    purpose: colour is the main visual sign of maturity (green -> yellow/red
    -> brown), so changing it would corrupt the label.
    """
    normalize = transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)
    if train:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        normalize,
    ])


class DateDataset(Dataset):
    """Gives (image tensor, label) pairs to the PyTorch DataLoader."""

    def __init__(self, df: pd.DataFrame, images_dir: Path = config.IMAGES_DIR,
                 transform=None):
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        image = Image.open(self.images_dir / row["filename"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(row["label"])
