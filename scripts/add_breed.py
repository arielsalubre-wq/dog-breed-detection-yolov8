"""
Add a new breed to the dataset.

Given a folder of photos of a new breed, this script:
  1. runs the current trained model to propose a dog box for each photo
  2. writes YOLO labels for the new class
  3. splits the photos into train/valid and copies them into the dataset
  4. backs up data.yaml and adds the class

By default it only shows a plan (dry run). Add --apply to really change the dataset.

After that, retrain:
    python scripts/train_model.py --model models/best.pt --epochs 40 --batch 8 --device 0 --name dog_breeds_7

Usage:
    python scripts/add_breed.py --breed shihTzu --images my_shih_tzu_photos
    python scripts/add_breed.py --breed shihTzu --images my_shih_tzu_photos --apply
"""

import argparse
import random
import shutil
from pathlib import Path

import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(description="Add a new breed to the dataset")
    p.add_argument("--breed", required=True, help="class name, e.g. shihTzu")
    p.add_argument("--images", required=True, help="folder with photos of the breed")
    p.add_argument("--data", default="dataset/data.yaml")
    p.add_argument("--weights", default="models/best.pt")
    p.add_argument("--min-conf", type=float, default=0.15, help="minimum box confidence")
    p.add_argument("--valid-split", type=float, default=0.2, help="fraction of photos for valid")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--apply", action="store_true", help="really modify the dataset")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    data_yaml = Path(args.data)
    dataset_dir = data_yaml.parent
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    names = list(names)

    if args.breed in names:
        class_id = names.index(args.breed)
        print(f"'{args.breed}' already exists as class {class_id} - adding more photos.")
    else:
        class_id = len(names)
        print(f"New class '{args.breed}' will get id {class_id}.")

    photos = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not photos:
        raise SystemExit(f"No images found in {args.images}")

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights} - train a model first.")

    from ultralytics import YOLO
    model = YOLO(str(weights))

    usable, skipped = [], []
    print(f"\nLooking for dogs in {len(photos)} photos...")
    for photo in photos:
        try:
            with Image.open(photo) as im:
                im.verify()
        except Exception:
            skipped.append((photo.name, "unreadable image"))
            continue
        result = model.predict(source=str(photo), conf=args.min_conf, verbose=False)[0]
        boxes = result.boxes.xyxyn.tolist() if len(result.boxes) else []
        if not boxes:
            skipped.append((photo.name, "no dog box found - label it by hand"))
            continue
        usable.append((photo, boxes))

    n_valid = max(1, int(len(usable) * args.valid_split)) if len(usable) > 2 else 0
    valid_set = set(random.sample([p for p, _ in usable], n_valid))
    print(f"Usable: {len(usable)} | for valid: {n_valid} | skipped: {len(skipped)}")
    for name, why in skipped[:10]:
        print(f"  skipped {name}: {why}")

    if not usable:
        raise SystemExit("No usable photos - nothing to add.")

    if not args.apply:
        print("\nDry run only. Re-run with --apply to copy the photos and update data.yaml.")
        return

    # ---- apply -----------------------------------------------------------
    shutil.copy2(data_yaml, data_yaml.with_suffix(".yaml.bak"))
    for photo, boxes in usable:
        split = "valid" if photo in valid_set else "train"
        img_out = dataset_dir / split / "images" / f"{args.breed}_{photo.stem}{photo.suffix}"
        lbl_out = dataset_dir / split / "labels" / f"{args.breed}_{photo.stem}.txt"
        shutil.copy2(photo, img_out)
        lines = []
        for x1, y1, x2, y2 in boxes:
            w, h = x2 - x1, y2 - y1
            lines.append(f"{class_id} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {w:.6f} {h:.6f}")
        lbl_out.write_text("\n".join(lines), encoding="utf-8")

    if args.breed not in names:
        cfg["names"] = names + [args.breed]
        cfg["nc"] = len(cfg["names"])
        data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"\nAdded {len(usable)} photos as '{args.breed}'. data.yaml backed up to data.yaml.bak")
    print("Next: retrain, e.g.")
    print(f"  python scripts/train_model.py --model {args.weights} --epochs 40 --batch 8 --device 0 --name dog_breeds_v2")


if __name__ == "__main__":
    main()
