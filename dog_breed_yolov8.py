"""
CSC 126 Final Project - Dog Breed Detection with YOLOv8
Name: Ariel Salubre | Section: FNHX1 | Instructor: Lyndon Obenza

One clean script with both parts of the project:
  - train()   : model training code using a YOLOv8 variant
  - predict() : model inference on unseen images or video

Usage
-----
Train:
    python dog_breed_yolov8.py train --data path/to/data.yaml

Predict on new images or a video:
    python dog_breed_yolov8.py predict --weights runs/detect/dog_breeds_yolov8s/weights/best.pt --source my_test_images

Requirements:
    pip install ultralytics
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def train(
    data_yaml: str,
    model_name: str = "yolov8s.pt",
    epochs: int = 40,
    imgsz: int = 640,
    batch: int = 16,
    patience: int = 10,
    name: str = "dog_breeds_yolov8s",
    device=None,
):
    """Train a YOLOv8 model on a YOLO-format dataset.

    Args:
        data_yaml: path to data.yaml (classes + split paths).
        model_name: YOLOv8 checkpoint to start from (n, s, m, l, x).
        epochs: training epochs (rubric: 20-50).
        imgsz: input image size.
        batch: images per step.
        patience: early-stop if no improvement for N epochs.
        name: name of the output run folder.
        device: 0 for GPU, "cpu" for CPU, None = auto.
    """
    model = YOLO(model_name)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        seed=42,
        device=device,
        name=name,
        exist_ok=True,
    )
    print(f"Done. Best weights: {Path(model.trainer.save_dir) / 'weights' / 'best.pt'}")
    return results


def predict(weights: str, source: str, conf: float = 0.25):
    """Run the trained model on unseen images or a video.

    Args:
        weights: path to best.pt.
        source: image file, image folder, or video file.
        conf: confidence threshold (0.25 = balanced default).
    """
    model = YOLO(weights)
    results = model.predict(source=source, conf=conf, save=True)

    for r in results:
        print(f"\n{Path(r.path).name} -> {len(r.boxes)} detection(s)")
        for box in r.boxes:
            x1, y1, x2, y2 = [round(v) for v in box.xyxy[0].tolist()]
            print(f"  {r.names[int(box.cls)]:15s} conf={float(box.conf):.2f} "
                  f"box=({x1},{y1},{x2},{y2})")

    if results:
        print(f"\nAnnotated output saved in: {results[0].save_dir}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dog breed detection with YOLOv8")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train the model")
    t.add_argument("--data", required=True, help="path to data.yaml")
    t.add_argument("--model", default="yolov8s.pt", help="YOLOv8 variant (default: yolov8s.pt)")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")

    p = sub.add_parser("predict", help="run inference on new data")
    p.add_argument("--weights", required=True, help="path to best.pt")
    p.add_argument("--source", required=True, help="image, folder, or video")
    p.add_argument("--conf", type=float, default=0.25)

    args = parser.parse_args()

    if args.command == "train":
        train(args.data, model_name=args.model, epochs=args.epochs,
              imgsz=args.imgsz, batch=args.batch, device=args.device)
    else:
        predict(args.weights, args.source, conf=args.conf)
