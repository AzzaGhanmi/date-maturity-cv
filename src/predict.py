"""Predict the maturity stage of one image with a trained model.

Usage:
    python src/predict.py --image data/images/K5.S3.B.67.JPG
    python src/predict.py --image my_photo.jpg --experiment efficientnet_b0_random

Prints the 3 most likely stages and saves the Grad-CAM view next to the
results of the experiment (results/<experiment>/prediction_gradcam.png).
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

import config
from data_preprocessing import get_transforms
from gradcam import GradCAM, overlay
from model import build_model, get_last_conv_layer

DEFAULT_EXPERIMENT = "efficientnet_b0_palm"  # model evaluated on unseen palms


class MaturityPredictor:
    """Load a trained model once, then predict as many images as needed."""

    def __init__(self, experiment: str = DEFAULT_EXPERIMENT):
        metrics = json.loads((config.RESULTS_DIR / experiment / "metrics.json").read_text())
        self.model = build_model(metrics["model"], pretrained=False)
        weights = torch.load(config.MODELS_DIR / f"{experiment}.pt", map_location="cpu")
        self.model.load_state_dict(weights)
        self.model.eval()
        self.transform = get_transforms(train=False)
        self.cam_tool = GradCAM(self.model, get_last_conv_layer(self.model))

    def predict(self, image: Image.Image):
        """Return ({stage: probability}, Grad-CAM image as a numpy array)."""
        image = image.convert("RGB")
        tensor = self.transform(image)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(tensor.unsqueeze(0)), dim=1)[0]
        scores = {stage: float(p) for stage, p in zip(config.CLASSES, probabilities)}
        cam, _ = self.cam_tool(tensor)
        return scores, overlay(image, cam)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()

    predictor = MaturityPredictor(args.experiment)
    scores, cam_image = predictor.predict(Image.open(args.image))

    print(f"Image: {args.image.name}")
    for stage, p in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:3]:
        print(f"  {stage:<16} {p:6.1%}")

    out = config.RESULTS_DIR / args.experiment / "prediction_gradcam.png"
    Image.fromarray(cam_image).save(out)
    print(f"Grad-CAM saved in {out}")


if __name__ == "__main__":
    main()
