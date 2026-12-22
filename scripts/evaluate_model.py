"""
Evaluate a trained YOLOv8 model and save the metrics.

Outputs:
  - console table: precision, recall, mAP50, mAP50-95, speed
  - per-class mAP50-95
  - results/metrics/eval_metrics.json
  - copies the key graphs into results/graphs/

Usage:
    python scripts/evaluate_model.py --weights runs/detect/dog_breeds_yolov8s/weights/best.pt --data dataset/data.yaml
    python scripts/evaluate_model.py --split test      # held-out test split
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 on the dog breed dataset")
    parser.add_argument("--weights", default="runs/detect/dog_breeds_yolov8s/weights/best.pt")
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001, help="low threshold for fair AP computation")
    parser.add_argument("--workers", type=int, default=0, help="dataloader workers (0 is safe on Windows)")
    parser.add_argument("--batch", type=int, default=4, help="validation batch size")
    parser.add_argument("--device", default=None, help="0 for GPU, cpu for CPU (default: auto)")
    parser.add_argument("--out", default="results/metrics/eval_metrics.json")
    return parser.parse_args()


def main():
    args = parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"ERROR: weights not found: {weights}. Train the model first.")

    from ultralytics import YOLO

    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]

    model = YOLO(str(weights))
    metrics = model.val(data=args.data, split=args.split, imgsz=args.imgsz, conf=args.conf,
                        workers=args.workers, batch=args.batch, device=args.device, plots=False)
    box = metrics.box

    speed = metrics.speed
    fps = 1000 / speed["inference"]

    print(f"\n===== {args.split.upper()} METRICS ({weights.name}) =====")
    print(f"Precision : {float(box.mp):.3f}")
    print(f"Recall    : {float(box.mr):.3f}")
    print(f"mAP50     : {float(box.map50):.3f}")
    print(f"mAP50-95  : {float(box.map):.3f}")
    print(f"\nSpeed (ms/image): preprocess={speed['preprocess']:.2f}  "
          f"inference={speed['inference']:.2f}  postprocess={speed['postprocess']:.2f}")
    print(f"Approx FPS: {fps:.1f}")

    per_class = {}
    print("\nPer-class mAP50-95:")
    for i, ap in enumerate(box.maps):
        name = names[i] if i < len(names) else str(i)
        per_class[name] = round(float(ap), 4)
        print(f"  {name:20s} {ap:.3f}")

    result = {
        "split": args.split,
        "weights": str(weights),
        "images": len(model.predictor.dataset) if getattr(model, "predictor", None) else None,
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "per_class_map50_95": per_class,
        "speed_ms_per_image": {
            "preprocess": round(speed["preprocess"], 2),
            "inference": round(speed["inference"], 2),
            "postprocess": round(speed["postprocess"], 2),
        },
        "fps": round(fps, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\nSaved", out)

    # Copy the graphs Ultralytics saved next to the metrics
    graph_dir = Path("results/graphs")
    graph_dir.mkdir(parents=True, exist_ok=True)
    for f in Path(metrics.save_dir).glob("*.png"):
        shutil.copy2(f, graph_dir / f.name)
    print("Graphs copied to", graph_dir)

    # Avoid the Windows/CUDA shutdown crash: all files are saved, exit clean.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
