"""
Prepare / improve the dataset version.

What it does:
  1. Runs the full dataset validation (pairing, labels, corrupt images, duplicates).
  2. Optionally creates an augmented TRAINING split (offline augmentation):
       - horizontal flip   (label x_center -> 1 - x_center)
       - brightness +20%    (labels unchanged)
     The valid/test splits are never augmented.

The official project version (Roboflow v1) uses no offline augmentation -
YOLOv8 already augments during training. This script exists so the dataset
version can be extended and compared if more data variety is wanted.

Usage:
    python scripts/prepare_dataset.py                       # audit only
    python scripts/prepare_dataset.py --augment --out dataset_aug
"""

import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageEnhance

sys.path.insert(0, str(Path(__file__).parent))
from validate_dataset import SPLIT_KEYS, load_config, split_dir, validate  # noqa: E402


def flip_image_and_labels(img_path: Path, lbl_path: Path, out_img: Path, out_lbl: Path):
    """Mirror the image and rewrite the boxes (x_center -> 1 - x_center)."""
    with Image.open(img_path) as im:
        im.transpose(Image.FLIP_LEFT_RIGHT).save(out_img, quality=95)

    if not lbl_path.exists():
        return False
    lines = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id = parts[0]
        x, y, w, h = map(float, parts[1:])
        lines.append(f"{cls_id} {1 - x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    out_lbl.write_text("\n".join(lines), encoding="utf-8")
    return True


def brighten_image(img_path: Path, out_img: Path, factor: float = 1.2):
    """Save a brighter copy of the image (boxes stay the same)."""
    with Image.open(img_path) as im:
        ImageEnhance.Brightness(im.convert("RGB")).enhance(factor).save(out_img, quality=95)


def build_augmented(dataset_dir: Path, data_yaml: Path, out_dir: Path):
    """Copy the dataset and add flipped/brightened copies of the training images."""
    cfg, _ = load_config(data_yaml)
    train_images = split_dir(cfg, data_yaml, "train")
    if train_images is None:
        raise SystemExit("data.yaml has no 'train' entry")

    out_dir.mkdir(parents=True, exist_ok=True)
    img_out = out_dir / "train" / "images"
    lbl_out = out_dir / "train" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    count = {"original": 0, "flipped": 0, "bright": 0}
    for img in sorted(train_images.iterdir()):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lbl = train_images.parent / "labels" / (img.stem + ".txt")

        shutil.copy2(img, img_out / img.name)
        if lbl.exists():
            shutil.copy2(lbl, lbl_out / lbl.name)
        count["original"] += 1

        if flip_image_and_labels(img, lbl, img_out / f"{img.stem}_flip{img.suffix}", lbl_out / f"{img.stem}_flip.txt"):
            count["flipped"] += 1

        brighten_image(img, img_out / f"{img.stem}_bright{img.suffix}")
        if lbl.exists():
            shutil.copy2(lbl, lbl_out / f"{img.stem}_bright.txt")
        count["bright"] += 1

    # Reuse the original valid/test splits with relative paths
    yaml_text = (
        "train: train/images\n"
        f"val: ../{dataset_dir.name}/{cfg['val']}\n"
        f"test: ../{dataset_dir.name}/{cfg['test']}\n\n"
        f"nc: {len(cfg['names'])}\n"
        f"names: {cfg['names']}\n"
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print(f"\nAugmented dataset written to {out_dir}")
    for k, v in count.items():
        print(f"  {k:8s}: {v}")
    print("Training images now:", count["original"] + count["flipped"] + count["bright"])


def main():
    parser = argparse.ArgumentParser(description="Validate and optionally augment the dataset")
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--augment", action="store_true", help="create an augmented training split")
    parser.add_argument("--out", default="dataset_aug", help="output folder for --augment")
    args = parser.parse_args()

    data_yaml = Path(args.data)
    report = validate(data_yaml)
    print(f"Validation: {len(report['problems'])} problem(s), "
          f"{report['summary']['total_images']} images, {report['summary']['total_boxes']} boxes")
    for p in report["problems"]:
        print("  -", p)

    if args.augment:
        build_augmented(data_yaml.parent, data_yaml, Path(args.out))
    else:
        print("Audit only. Add --augment to build an augmented training split.")


if __name__ == "__main__":
    main()
