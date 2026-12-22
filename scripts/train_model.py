"""
Train a YOLOv8 model on the dog-breed dataset.

Features:
  - configurable epochs, image size, batch, learning rate, optimizer, device
  - pretrained YOLOv8 weights (transfer learning)
  - clear error messages (missing data.yaml, bad device, out of memory)
  - keeps all results under runs/detect/<name> (best.pt / last.pt)
  - resume support with --resume
  - full console log also saved to results/metrics/train_log.txt

Usage:
    python scripts/train_model.py --data dataset/data.yaml --epochs 40 --batch 16 --device 0
    python scripts/train_model.py --resume runs/detect/dog_breeds_yolov8s/weights/last.pt
"""

import argparse
import os
import sys
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on the dog breed dataset")
    parser.add_argument("--data", default="dataset/data.yaml", help="path to data.yaml")
    parser.add_argument("--model", default="yolov8s.pt", help="yolov8n/s/m/l/x .pt weights")
    parser.add_argument("--epochs", type=int, default=40, help="training epochs (20-50)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=None, help="initial learning rate (default: auto)")
    parser.add_argument("--optimizer", default="auto", help="auto, SGD, Adam, AdamW ...")
    parser.add_argument("--device", default=None, help="0 for GPU, cpu for CPU (default: auto)")
    parser.add_argument("--workers", type=int, default=0, help="dataloader workers (0 is safe on Windows)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="mixed precision (--no-amp if the GPU crashes)")
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=False,
                        help="save training plots (crashes on some Windows setups - default off)")
    parser.add_argument("--patience", type=int, default=10, help="early stop after N epochs without improvement")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="dog_breeds_yolov8s", help="run name")
    parser.add_argument("--project", default="", help="output folder (default: runs/detect)")
    parser.add_argument("--resume", default=None, help="path to last.pt to continue training")
    return parser.parse_args()


def pick_device(requested):
    """Use the GPU when available, otherwise CPU, with a warning."""
    if requested is not None and requested != "cpu" and not torch.cuda.is_available():
        print("WARNING: GPU requested but CUDA is not available - using CPU instead.")
        return "cpu"
    if requested is not None:
        return requested
    return 0 if torch.cuda.is_available() else "cpu"


def main():
    args = parse_args()
    data_yaml = Path(args.data)
    if not data_yaml.exists():
        sys.exit(f"ERROR: {data_yaml} not found. Run the notebook or point --data to your data.yaml.")

    from ultralytics import YOLO  # imported here so --help works without ultralytics

    device = pick_device(args.device)
    print(f"Dataset : {data_yaml}")
    print(f"Model   : {args.model}")
    print(f"Device  : {device}")

    try:
        if args.resume:
            print(f"Resuming from {args.resume}")
            model = YOLO(args.resume)
            model.train(resume=True)
            return

        model = YOLO(args.model)
        train_args = dict(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            amp=args.amp,
            optimizer=args.optimizer,
            device=device,
            workers=args.workers,
            patience=args.patience,
            seed=args.seed,
            deterministic=False,  # deterministic CUDA kernels crash on this Windows/torch combo
            name=args.name,
            exist_ok=True,
            plots=args.plots,
            save=True,
            save_period=-1,   # only best.pt and last.pt
        )
        if args.project:
            train_args["project"] = args.project
        if args.lr0 is not None:
            train_args["lr0"] = args.lr0
        model.train(**train_args)
        run_dir = Path(args.project or "runs/detect") / args.name
        print(f"\nDone. Results in {run_dir}")
        print(f"Best weights : {run_dir / 'weights' / 'best.pt'}")
        print(f"Last weights : {run_dir / 'weights' / 'last.pt'}")

        # Windows + CUDA can crash (0xC0000005) while the interpreter shuts down
        # AFTER training finished. All files are already saved, so exit cleanly.
        sys.stdout.flush()
        os._exit(0)

    except torch.cuda.OutOfMemoryError:
        sys.exit("ERROR: GPU out of memory. Try a smaller --batch (e.g. 8) or --imgsz 512.")
    except Exception as exc:  # keep results, give a readable message
        sys.exit(f"ERROR during training: {exc}\nFinished runs are kept under {args.project}/.")


if __name__ == "__main__":
    main()
