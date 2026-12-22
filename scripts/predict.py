"""
Run the trained YOLOv8 model on new images, a video, or the webcam.

Supports:
  - single image      --source photo.jpg
  - folder of images  --source my_test_images/
  - video file        --source clip.mp4
  - live webcam       --source 0

Annotated outputs are saved under outputs/ (images/ and videos/).
Every detection is printed with class, confidence and box.

Usage:
    python scripts/predict.py --weights runs/detect/dog_breeds_yolov8s/weights/best.pt --source my_test_images
    python scripts/predict.py --source clip.mp4 --conf 0.4
    python scripts/predict.py --source 0            # webcam
"""

import argparse
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def parse_args():
    parser = argparse.ArgumentParser(description="Detect dog breeds with YOLOv8")
    parser.add_argument("--weights", default="runs/detect/dog_breeds_yolov8s/weights/best.pt")
    parser.add_argument("--source", required=True, help="image, folder, video, or 0 for webcam")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args()


def print_detections(result):
    """Print one line per detected object."""
    name = Path(result.path).name
    print(f"\n{name} -> {len(result.boxes)} detection(s)")
    for box in result.boxes:
        x1, y1, x2, y2 = [round(v) for v in box.xyxy[0].tolist()]
        print(f"  {result.names[int(box.cls)]:15s} conf={float(box.conf):.2f} box=({x1},{y1},{x2},{y2})")


def main():
    args = parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"ERROR: weights not found: {weights}. Train the model first.")

    from ultralytics import YOLO

    model = YOLO(str(weights))

    # ---- live webcam ------------------------------------------------------
    if args.source == "0":
        print("Opening webcam - press 'q' in the window to stop.")
        model.predict(source=0, conf=args.conf, imgsz=args.imgsz, show=True, stream=True)
        return

    src = Path(args.source)
    if not src.exists():
        raise SystemExit(f"ERROR: source not found: {src}")

    is_video = src.suffix.lower() in VIDEO_EXTS
    out_dir = Path("outputs/videos" if is_video else "outputs/images")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = model.predict(source=str(src), conf=args.conf, imgsz=args.imgsz,
                            save=True, project=str(out_dir), name="predict", exist_ok=True)

    for idx, r in enumerate(results):
        if is_video and idx % 10:      # don't print every frame of a video
            continue
        print_detections(r)

    # Move annotated files into a flat, predictable place
    save_dir = Path(results[0].save_dir) if results else None
    if save_dir:
        for f in save_dir.iterdir():
            if f.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS:
                shutil.move(str(f), out_dir / f.name)
        print(f"\nAnnotated output saved in {out_dir}")


if __name__ == "__main__":
    main()
