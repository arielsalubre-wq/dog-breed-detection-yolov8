"""
Generate evaluation graphs (confusion matrix, precision-recall, F1) from the trained model.

Ultralytics' built-in plotter crashes on this machine, so this script computes the
graphs itself from real predictions on the validation split.

Usage:
    python scripts/make_graphs.py --weights models/best.pt
Outputs (results/graphs/):
    confusion_matrix.png, pr_curve.png, f1_curve.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO

IOU_THRESHOLD = 0.5


def iou_matrix(box, boxes):
    """IoU of one xyxy box against N xyxy boxes."""
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def load_gt(label_path, w, h):
    """Read a YOLO label file as (classes, xyxy boxes in pixels)."""
    classes, boxes = [], []
    if not label_path.exists():
        return np.array(classes, dtype=int), np.zeros((0, 4))
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        c, x, y, bw, bh = int(p[0]), *map(float, p[1:])
        classes.append(c)
        boxes.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    return np.array(classes, dtype=int), np.array(boxes).reshape(-1, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--split", default="valid")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--out", default="results/graphs")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.data).read_text())
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    nc = len(names)

    model = YOLO(args.weights)
    images = sorted((Path(args.data).parent / args.split / "images").glob("*"))
    results = model.predict(source=[str(p) for p in images], conf=args.conf,
                            verbose=False, device=0)

    matrix = np.zeros((nc + 1, nc + 1), dtype=int)   # rows true, cols predicted
    per_class = {c: [] for c in range(nc)}            # (conf, is_tp)
    gt_count = {c: 0 for c in range(nc)}

    for r in results:
        h, w = r.orig_shape
        gt_cls, gt_box = load_gt(Path(r.path).parent.parent / "labels" / (Path(r.path).stem + ".txt"), w, h)
        for c in gt_cls:
            gt_count[int(c)] += 1

        pred = sorted(zip(r.boxes.conf.tolist(), r.boxes.cls.tolist(), r.boxes.xyxy.tolist()),
                      key=lambda t: -t[0])
        matched = np.zeros(len(gt_box), dtype=bool)

        for conf, cls, box in pred:
            cls = int(cls)
            is_tp = False
            if len(gt_box):
                ious = iou_matrix(np.array(box), gt_box)
                ious[matched] = -1
                j = int(np.argmax(ious))
                if ious[j] >= IOU_THRESHOLD:
                    matched[j] = True
                    matrix[gt_cls[j], cls] += 1
                    is_tp = True
            if not is_tp:
                matrix[nc, cls] += 1          # false positive: background row
            per_class[cls].append((conf, is_tp))

        for j, was_matched in enumerate(matched):
            if not was_matched:
                matrix[gt_cls[j], nc] += 1   # missed dog: background column

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- confusion matrix ----
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap="Blues")
    labels = names + ["background"]
    ax.set_xticks(range(nc + 1)); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(nc + 1)); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix (IoU {IOU_THRESHOLD}, conf {args.conf})")
    for i in range(nc + 1):
        for j in range(nc + 1):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150); plt.close(fig)

    # ---- PR + F1 curves ----
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6))
    fig_f1, ax_f1 = plt.subplots(figsize=(8, 6))
    aps = []

    for c in range(nc):
        entries = sorted(per_class[c], key=lambda t: -t[0])
        if not entries or gt_count[c] == 0:
            continue
        confs = np.array([e[0] for e in entries])
        tps = np.cumsum([e[1] for e in entries])
        fps = np.cumsum([not e[1] for e in entries])
        recall = tps / gt_count[c]
        precision = tps / (tps + fps + 1e-9)
        # monotonic precision envelope
        for i in range(len(precision) - 2, -1, -1):
            precision[i] = max(precision[i], precision[i + 1])
        ap = float(np.trapezoid(precision, recall))
        aps.append(ap)
        ax_pr.plot(recall, precision, label=f"{names[c]}  AP50={ap:.3f}")
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        ax_f1.plot(confs, f1, label=f"{names[c]}  maxF1={f1.max():.3f}")

    ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"Precision-Recall at IoU {IOU_THRESHOLD}  (mean AP50 = {np.mean(aps):.3f})")
    ax_pr.grid(alpha=0.3); ax_pr.legend(fontsize=8)
    fig_pr.tight_layout(); fig_pr.savefig(out / "pr_curve.png", dpi=150); plt.close(fig_pr)

    ax_f1.set_xlabel("Confidence"); ax_f1.set_ylabel("F1")
    ax_f1.set_title(f"F1 vs Confidence at IoU {IOU_THRESHOLD}")
    ax_f1.grid(alpha=0.3); ax_f1.legend(fontsize=8)
    fig_f1.tight_layout(); fig_f1.savefig(out / "f1_curve.png", dpi=150); plt.close(fig_f1)

    print("Saved confusion_matrix.png, pr_curve.png, f1_curve.png to", out)


if __name__ == "__main__":
    main()
