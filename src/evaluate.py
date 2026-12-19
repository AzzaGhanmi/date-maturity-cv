"""Metrics, confusion matrix and results summary.

Usage:
    python src/evaluate.py --summary   # table of every finished experiment
    python src/evaluate.py --plots     # comparison figures in results/figures/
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


def plot_summary(results_dir: Path = config.RESULTS_DIR) -> None:
    """Draw two comparison figures from all experiments:
    - f1_by_protocol.png : test macro F1 of each model under each protocol
    - training_curves.png: validation macro F1 at every epoch
    """
    table = summarize(results_dir)
    fig_dir = Path(results_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Bar chart: one group of bars per protocol, one bar per model.
    table["setting"] = table.apply(
        lambda r: "P1 random" if r["protocol"] == "random" else
        "P2 palm" if r["protocol"] == "palm" else f"P3 {r['test_variety']}", axis=1)
    settings = ["P1 random", "P2 palm"] + sorted(
        s for s in table["setting"].unique() if s.startswith("P3"))
    models = [("efficientnet_b0", "EfficientNet-B0 (pre-trained)", "0.25"),
              ("simple_cnn", "Simple CNN (from scratch)", "0.65")]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.38
    for k, (model, label, colour) in enumerate(models):
        for i, setting in enumerate(settings):
            row = table[(table["model"] == model) & (table["setting"] == setting)]
            if len(row):
                value = row["f1_macro"].iloc[0]
                x = i + (k - 0.5) * width
                ax.bar(x, value, width, color=colour, label=label if i == 0 else None)
                ax.text(x, value + 0.01, f"{value:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(settings)), settings)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test macro F1")
    ax.set_title("Test macro F1 by evaluation protocol")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "f1_by_protocol.png", dpi=150)
    plt.close(fig)

    # 2. Validation curves of every experiment.
    fig, ax = plt.subplots(figsize=(8, 4))
    styles = {"random": "-", "palm": "--"}
    for history_file in sorted(Path(results_dir).glob("*/history.csv")):
        name = history_file.parent.name
        h = pd.read_csv(history_file)
        colour = "0.1" if name.startswith("efficientnet") else "0.6"
        style = next((v for k, v in styles.items() if f"_{k}" in name), ":")
        ax.plot(h["epoch"], h["val_f1_macro"], style, color=colour, marker=".", label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro F1")
    ax.set_title("Validation macro F1 during training")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", dpi=150)
    plt.close(fig)
    print(f"Figures saved in {fig_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true",
                        help="write results/summary.csv from all experiments")
    parser.add_argument("--plots", action="store_true",
                        help="draw comparison figures in results/figures/")
    args = parser.parse_args()
    if args.summary:
        print(summarize().to_string(index=False))
    if args.plots:
        plot_summary()
