"""
Plot training curves from a run's results.csv.

Ultralytics' built-in plotting can crash on some Windows setups, so this
recreates the standard graphs with matplotlib directly from the saved CSV.

Usage:
    python scripts/plot_training.py --run runs/detect/dog_breeds_yolov8s
Output:
    results/graphs/training_curves.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Plot YOLOv8 training curves from results.csv")
    parser.add_argument("--run", default="runs/detect/dog_breeds_yolov8s")
    parser.add_argument("--out", default="results/graphs/training_curves.png")
    return parser.parse_args()


def main():
    args = parse_args()
    csv = Path(args.run) / "results.csv"
    if not csv.exists():
        raise SystemExit(f"ERROR: {csv} not found")
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("YOLOv8s Training Curves - 6 Dog Breeds", fontsize=14)

    pairs = [
        (axes[0, 0], ["train/box_loss", "val/box_loss"], "Box loss"),
        (axes[0, 1], ["train/cls_loss", "val/cls_loss"], "Class loss"),
        (axes[0, 2], ["train/dfl_loss", "val/dfl_loss"], "DFL loss"),
        (axes[1, 0], ["metrics/precision(B)"], "Precision"),
        (axes[1, 1], ["metrics/recall(B)"], "Recall"),
        (axes[1, 2], ["metrics/mAP50(B)", "metrics/mAP50-95(B)"], "mAP50 and mAP50-95"),
    ]
    for ax, cols, title in pairs:
        for col in cols:
            if col in df.columns:
                ax.plot(epochs, df[col], label=col)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    print("Saved", out)


if __name__ == "__main__":
    main()
