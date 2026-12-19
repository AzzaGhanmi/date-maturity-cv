"""Demo web application: upload a photo of date bunches, get the maturity stage.

Usage:
    python app.py              # local address printed in the terminal
    python app.py --share      # also creates a public link (used on Colab)

Requires the trained weights in models/ and, for the example images,
the dataset in data/images/ (see data/README.md).
"""

import argparse
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from predict import DEFAULT_EXPERIMENT, MaturityPredictor  # noqa: E402


def example_images(experiment: str) -> list:
    """One test image per maturity stage, taken from palms never seen in training."""
    predictions = config.RESULTS_DIR / experiment / "predictions.csv"
    if not predictions.exists() or not config.IMAGES_DIR.exists():
        return []
    df = pd.read_csv(predictions)
    examples = []
    for label in range(len(config.CLASSES)):
        rows = df[df["true"] == label]
        if len(rows):
            path = config.IMAGES_DIR / rows.iloc[0]["filename"]
            if path.exists():
                examples.append([str(path)])
    return examples


def build_app(experiment: str) -> gr.Blocks:
    predictor = MaturityPredictor(experiment)

    def run(image):
        if image is None:
            return None, None
        return predictor.predict(image)

    with gr.Blocks(title="Date maturity estimation") as app:
        gr.Markdown(
            "# Date fruit maturity estimation\n"
            f"Model: **{experiment}** (EfficientNet-B0 fine-tuned, evaluated on unseen palms). "
            "Upload a photo of a date bunch: the model predicts one of the 7 maturity stages "
            "and Grad-CAM shows where it looked.")
        with gr.Row():
            image_in = gr.Image(type="pil", label="Photo of a date bunch")
            with gr.Column():
                label_out = gr.Label(num_top_classes=3, label="Predicted stage")
                cam_out = gr.Image(label="Grad-CAM (red = important for the decision)")
        button = gr.Button("Predict", variant="primary")
        button.click(run, inputs=image_in, outputs=[label_out, cam_out])
        examples = example_images(experiment)
        if examples:
            gr.Examples(examples, inputs=image_in,
                        label="Test images (one per stage, palms never seen in training)")
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--share", action="store_true", help="create a public link")
    args = parser.parse_args()
    build_app(args.experiment).launch(share=args.share)
