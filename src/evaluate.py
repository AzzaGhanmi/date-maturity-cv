"""Metrics, confusion matrix and results summary.

Usage (build one table from every finished experiment):
    python src/evaluate.py --summary
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw figures without a screen (Colab, servers)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

import config


@torch.no_grad()
def predict(model, loader, device):
    """Run the model on a whole DataLoader. Returns (true labels, predictions)."""
    model.eval()
    y_true, y_pred = [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        y_pred.extend(outputs.argmax(dim=1).cpu().tolist())
        y_true.extend(labels.tolist())
    return np.array(y_true), np.array(y_pred)


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy, macro F1 and per-class F1.

    Macro F1 = average of the F1 of each class, every class counting the same.
    It is the main metric because the test sets are imbalanced: a model that
    only predicts the biggest class can have a good accuracy but a bad F1.
    """
    labels = list(range(len(config.CLASSES)))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=config.CLASSES,
        output_dict=True, zero_division=0)
    # Some varieties never reach some stages (e.g. no Tamar for Meneifi).
    # A stage absent from the test set cannot be scored, so the macro F1 is
    # averaged only over the stages present in y_true.
    present = sorted(set(int(y) for y in y_true))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, labels=present, average="macro",
                             zero_division=0),
        "f1_per_class": {c: (report[c]["f1-score"] if i in present else None)
                         for i, c in enumerate(config.CLASSES)},
        "support_per_class": {c: int(report[c]["support"]) for c in config.CLASSES},
    }


def plot_confusion_matrix(y_true, y_pred, title: str, path: Path) -> None:
    """Save a confusion matrix normalised by row (each row sums to 100 %)."""
    labels = list(range(len(config.CLASSES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    cm = np.nan_to_num(cm) * 100

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Greys", vmin=0, vmax=100)
    ax.set_xticks(labels, config.CLASSES, rotation=45, ha="right")
    ax.set_yticks(labels, config.CLASSES)
    ax.set_xlabel("Predicted stage")
    ax.set_ylabel("True stage")
    ax.set_title(title)
    for i in labels:
        for j in labels:
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                    color="white" if cm[i, j] > 50 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="% of the true class")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize(results_dir: Path = config.RESULTS_DIR) -> pd.DataFrame:
    """Collect every results/<experiment>/metrics.json into one table."""
    rows = []
    for metrics_file in sorted(Path(results_dir).glob("*/metrics.json")):
        m = json.loads(metrics_file.read_text())
        rows.append({
            "experiment": metrics_file.parent.name,
            "model": m["model"],
            "protocol": m["protocol"],
            "test_variety": m.get("test_variety") or "-",
            "n_test": m["n_test"],
            "accuracy": round(m["test"]["accuracy"], 4),
            "f1_macro": round(m["test"]["f1_macro"], 4),
        })
    table = pd.DataFrame(rows)
    if len(table):
        table.to_csv(Path(results_dir) / "summary.csv", index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true",
                        help="write results/summary.csv from all experiments")
    args = parser.parse_args()
    if args.summary:
        print(summarize().to_string(index=False))
