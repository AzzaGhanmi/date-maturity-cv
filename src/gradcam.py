"""Grad-CAM: show which part of the image the model looked at.

Idea: take the last convolutional layer, measure how much each of its
feature maps pushes the score of the predicted class (the gradients), and
combine the maps with these weights. Bright areas = important for the decision.

Usage:
    python src/gradcam.py --experiment efficientnet_b0_palm --n 8
Output:
    results/<experiment>/gradcam.png
"""

import argparse
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

import config
from data_preprocessing import get_transforms
from model import build_model, get_last_conv_layer


class GradCAM:
    def __init__(self, model, layer):
        self.model = model.eval()
        self.activations, self.gradients = None, None
        layer.register_forward_hook(self._save_activations)
        layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, image_tensor):
        """Return (heatmap 224x224 in [0, 1], predicted class index)."""
        output = self.model(image_tensor.unsqueeze(0))
        pred = int(output.argmax(dim=1))
        self.model.zero_grad()
        output[0, pred].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # one weight per map
        cam = torch.relu((weights * self.activations).sum(dim=1))[0]
        cam = cam / (cam.max() + 1e-8)
        cam = cv2.resize(cam.numpy(), (config.IMAGE_SIZE, config.IMAGE_SIZE))
        return cam, pred


def overlay(image: Image.Image, cam: np.ndarray) -> np.ndarray:
    """Put the heatmap on top of the original image."""
    rgb = np.array(image.resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 0.6, heat, 0.4, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--n", type=int, default=8, help="number of test images")
    args = parser.parse_args()

    out_dir = config.RESULTS_DIR / args.experiment
    model_name = json.loads((out_dir / "metrics.json").read_text())["model"]
    model = build_model(model_name, pretrained=False)
    model.load_state_dict(torch.load(config.MODELS_DIR / f"{args.experiment}.pt",
                                     map_location="cpu"))
    cam_tool = GradCAM(model, get_last_conv_layer(model))

    # Take the test images, mixing correct and wrong predictions.
    preds = pd.read_csv(out_dir / "predictions.csv")
    wrong = preds[preds["true"] != preds["pred"]].head(args.n // 2)
    right = preds[preds["true"] == preds["pred"]].head(args.n - len(wrong))
    sample = pd.concat([right, wrong])

    transform = get_transforms(train=False)
    fig, axes = plt.subplots(2, len(sample), figsize=(2.2 * len(sample), 5))
    axes = np.array(axes).reshape(2, -1)
    for col, (_, row) in enumerate(sample.iterrows()):
        image = Image.open(config.IMAGES_DIR / row["filename"]).convert("RGB")
        cam, pred = cam_tool(transform(image))
        axes[0, col].imshow(image)
        axes[0, col].set_title(f"True: {config.CLASSES[row['true']]}", fontsize=7)
        axes[1, col].imshow(overlay(image, cam))
        axes[1, col].set_title(f"Pred: {config.CLASSES[pred]}", fontsize=7)
        for ax in axes[:, col]:
            ax.axis("off")
    fig.suptitle(f"Grad-CAM - {args.experiment}")
    fig.tight_layout()
    fig.savefig(out_dir / "gradcam.png", dpi=150)
    print(f"Saved {out_dir / 'gradcam.png'}")


if __name__ == "__main__":
    main()
