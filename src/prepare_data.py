"""Extract the two downloaded zip files into the layout expected by the code.

Usage:
    python src/prepare_data.py \
        --images-zip "DATASET-1 (224 X 224).zip" \
        --annotations-zip "DATASET-1 (annotation files).zip"

Result:
    data/images/        8,079 .JPG files (flat folder)
    data/annotations/   10 .txt label files
"""

import argparse
import zipfile
from pathlib import Path

import config


def extract_flat(zip_path: Path, target_dir: Path, extension: str) -> int:
    """Copy every file with the given extension from the zip into target_dir.

    Sub-folders inside the zip are ignored: all files land directly in
    target_dir. Returns the number of extracted files.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            name = Path(member.filename).name
            if member.is_dir() or not name.lower().endswith(extension):
                continue
            (target_dir / name).write_bytes(archive.read(member))
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-zip", required=True, type=Path)
    parser.add_argument("--annotations-zip", required=True, type=Path)
    args = parser.parse_args()

    n_images = extract_flat(args.images_zip, config.IMAGES_DIR, ".jpg")
    n_labels = extract_flat(args.annotations_zip, config.ANNOTATIONS_DIR, ".txt")
    print(f"Images extracted:      {n_images}  -> {config.IMAGES_DIR}")
    print(f"Label files extracted: {n_labels}  -> {config.ANNOTATIONS_DIR}")


if __name__ == "__main__":
    main()
