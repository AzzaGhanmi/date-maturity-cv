"""Train one model under one protocol, then evaluate it on the test set.

Examples:
    python src/train.py --model efficientnet_b0 --protocol random
    python src/train.py --model efficientnet_b0 --protocol palm
    python src/train.py --model efficientnet_b0 --protocol variety --test-variety Khalas
    python src/train.py --model simple_cnn --protocol random --epochs 1 --limit 200   # quick test

Outputs (one folder per experiment):
    models/<experiment>.pt                 best weights (not pushed to GitHub)
    results/<experiment>/metrics.json      accuracy, macro F1, per-class F1
    results/<experiment>/history.csv       loss and scores at every epoch
    results/<experiment>/confusion_matrix.png
    results/<experiment>/split.csv         which image went to train/val/test
"""

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from data_preprocessing import (DateDataset, get_transforms, load_metadata,
                                make_split, palm_overlap)
from evaluate import compute_metrics, plot_confusion_matrix, predict
from model import build_model


def set_seed(seed: int) -> None:
    """Fix every random generator so that a run can be reproduced."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(labels: pd.Series) -> torch.Tensor:
    """Weight of each class in the loss = inverse of its frequency.

    Rare classes then count as much as frequent ones during training.
    A class absent from the training set gets weight 0.
    """
    counts = np.bincount(labels, minlength=len(config.CLASSES)).astype(float)
    weights = np.where(counts > 0, counts.sum() / (len(counts) * np.maximum(counts, 1)), 0.0)
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer, device) -> float:
    """One pass over the training data. Returns the average loss."""
    model.train()
    total_loss, n = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()          # 1. reset the gradients
        loss = criterion(model(images), labels)  # 2. forward pass + loss
        loss.backward()                # 3. backward pass (gradients)
        optimizer.step()               # 4. update the weights
        total_loss += loss.item() * len(labels)
        n += len(labels)
    return total_loss / n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="efficientnet_b0",
                        choices=["simple_cnn", "efficientnet_b0", "mobilenet_v3"])
    parser.add_argument("--protocol", default="random",
                        choices=["random", "palm", "variety"])
    parser.add_argument("--test-variety", default=None,
                        help="variety kept for testing (protocol 'variety')")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=None,
                        help="default: 1e-3 for simple_cnn, 3e-4 for pre-trained models")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--limit", type=int, default=None,
                        help="use only N images (quick test of the pipeline)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = args.lr or (1e-3 if args.model == "simple_cnn" else 3e-4)

    name = f"{args.model}_{args.protocol}"
    if args.protocol == "variety":
        name += "_" + args.test_variety.replace(" ", "")
    if args.limit:
        name += "_smoketest"
    out_dir = config.RESULTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ----- Data -----
    df = load_metadata()
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=args.seed)
    df = make_split(df, args.protocol, args.test_variety, args.seed)
    df[["filename", "variety", "palm", "stage", "split"]].to_csv(
        out_dir / "split.csv", index=False)

    parts = {s: df[df["split"] == s] for s in ["train", "val", "test"]}
    print(f"Experiment: {name}  |  device: {device}")
    print("Images:", {s: len(p) for s, p in parts.items()},
          "| palms shared by train and test:", palm_overlap(df))

    loaders = {
        s: DataLoader(DateDataset(p, transform=get_transforms(train=(s == "train"))),
                      batch_size=args.batch_size, shuffle=(s == "train"),
                      num_workers=args.num_workers)
        for s, p in parts.items()
    }

    # ----- Model, loss, optimizer -----
    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(parts["train"]["label"]).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ----- Training loop with early stopping on validation macro F1 -----
    best_f1, best_epoch, history = -1.0, 0, []
    weights_path = config.MODELS_DIR / f"{name}.pt"
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = run_epoch(model, loaders["train"], criterion, optimizer, device)
        scheduler.step()
        val = compute_metrics(*predict(model, loaders["val"], device))
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_accuracy": val["accuracy"], "val_f1_macro": val["f1_macro"]})
        print(f"Epoch {epoch:2d} | loss {train_loss:.4f} | val acc {val['accuracy']:.3f}"
              f" | val F1 {val['f1_macro']:.3f} | {time.time() - start:.0f}s")

        if val["f1_macro"] > best_f1:
            best_f1, best_epoch = val["f1_macro"], epoch
            torch.save(model.state_dict(), weights_path)
        elif epoch - best_epoch >= config.PATIENCE:
            print(f"Early stopping: no progress since epoch {best_epoch}.")
            break
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    # ----- Final evaluation of the best weights on the test set -----
    model.load_state_dict(torch.load(weights_path, map_location=device))
    y_true, y_pred = predict(model, loaders["test"], device)
    test = compute_metrics(y_true, y_pred)
    plot_confusion_matrix(y_true, y_pred, f"{name} (test)", out_dir / "confusion_matrix.png")
    pd.DataFrame({"filename": parts["test"]["filename"].values,
                  "true": y_true, "pred": y_pred}).to_csv(out_dir / "predictions.csv", index=False)

    metrics = {
        "model": args.model, "protocol": args.protocol,
        "test_variety": args.test_variety, "seed": args.seed,
        "epochs_run": len(history), "best_epoch": best_epoch, "lr": lr,
        "n_train": len(parts["train"]), "n_val": len(parts["val"]),
        "n_test": len(parts["test"]),
        "palms_shared_train_test": palm_overlap(df),
        "best_val_f1_macro": best_f1, "test": test,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"TEST  accuracy {test['accuracy']:.3f}  |  macro F1 {test['f1_macro']:.3f}")
    print(f"Saved in {out_dir}")


if __name__ == "__main__":
    main()
