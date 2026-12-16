"""Central configuration of the project.

Every other script imports its paths and settings from here, so a value
only has to be changed in one place.
"""

from pathlib import Path

# --- Paths ---------------------------------------------------------------
# Root of the repository (the folder that contains src/).
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"            # the 8,079 images (224 x 224)
ANNOTATIONS_DIR = DATA_DIR / "annotations"  # the label files (.txt)
MODELS_DIR = ROOT_DIR / "models"            # trained weights (not on GitHub)
RESULTS_DIR = ROOT_DIR / "results"          # metrics, figures, tables

# Label files used for maturity classification (7 stages, official split).
MATURITY_FILES = {
    "train": "DateMaturity_7-classes_train.txt",
    "test": "DateMaturity_7-classes_test.txt",
}

# --- Classes -------------------------------------------------------------
# The 7 maturity stages defined by the dataset authors, in time order.
CLASSES = [
    "Immature-1",
    "Immature-2",
    "Pre-Khalal",
    "Khalal",
    "KhalalwithRutab",
    "Pre-Tamar",
    "Tamar",
]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}

# First letter of a file name -> date variety.
# Example: "K5.S3.B.67.JPG" -> variety K = Khalas, palm K5, session S3.
VARIETIES = {
    "B": "Barhi",
    "K": "Khalas",
    "M": "Meneifi",
    "N": "Naboot Saif",
    "S": "Sullaj",
}

# --- Training settings ---------------------------------------------------
SEED = 42            # fixed random seed -> reproducible splits and results
IMAGE_SIZE = 224     # images are already 224 x 224
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
PATIENCE = 4         # early stopping: stop after 4 epochs without progress

# ImageNet mean and std, required by models pre-trained on ImageNet.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
