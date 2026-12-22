"""
Validate a YOLOv8 dataset before training.

Checks:
  - data.yaml: split paths exist, nc matches the names list
  - image / label pairing: missing labels, orphan labels
  - label contents: token count, class id range, coordinates in [0,1], width/height > 0
  - image files: unreadable / corrupt images
  - duplicate images (MD5 hash)

Usage:
    python scripts/validate_dataset.py --data dataset/data.yaml
Output:
    console summary + results/metrics/dataset_validation.json
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_KEYS = ("train", "val", "test")


def load_config(data_yaml: Path):
    """Read data.yaml and return (config dict, class names list)."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = cfg.get("names", [])
    if isinstance(names, dict):  # Roboflow sometimes writes {0: 'a', 1: 'b'}
        names = [names[i] for i in sorted(names)]
    if not names:
        raise ValueError("data.yaml has no 'names' list")
    if cfg.get("nc") is not None and cfg["nc"] != len(names):
        raise ValueError(f"nc={cfg['nc']} but there are {len(names)} class names")
    return cfg, list(names)


def split_dir(cfg: dict, data_yaml: Path, key: str):
    """Resolve the images folder of a split, relative to data.yaml."""
    value = cfg.get(key)
    if not value:
        return None
    p = Path(value)
    if not p.is_absolute():
        p = (data_yaml.parent / p).resolve()
    return p


def labels_dir_for(images_dir: Path) -> Path:
    """train/images -> train/labels"""
    return images_dir.parent / "labels"


def check_image(path: Path):
    """Return (width, height) or None if the image cannot be read."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def check_label(path: Path, n_classes: int):
    """Validate one YOLO label file. Returns a list of problem strings."""
    problems = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            problems.append(f"line {line_no}: expected 5 values, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            problems.append(f"line {line_no}: non-numeric value")
            continue
        if not 0 <= cls_id < n_classes:
            problems.append(f"line {line_no}: class id {cls_id} outside 0..{n_classes - 1}")
        if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)):
            problems.append(f"line {line_no}: coordinates outside [0,1]")
        if w <= 0 or h <= 0:
            problems.append(f"line {line_no}: width/height must be positive")
        if x - w / 2 < -0.01 or y - h / 2 < -0.01 or x + w / 2 > 1.01 or y + h / 2 > 1.01:
            problems.append(f"line {line_no}: box extends outside the image")
    return problems


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(data_yaml: Path) -> dict:
    cfg, names = load_config(data_yaml)
    report = {
        "data_yaml": str(data_yaml),
        "classes": names,
        "splits": {},
        "problems": [],
        "duplicates": [],
        "summary": {},
    }

    seen_hashes = defaultdict(list)
    total_boxes = Counter()

    for key in SPLIT_KEYS:
        images_dir = split_dir(cfg, data_yaml, key)
        if images_dir is None:
            continue
        if not images_dir.exists():
            report["problems"].append(f"split '{key}': folder missing -> {images_dir}")
            continue
        label_dir = labels_dir_for(images_dir)

        images = [p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        labels = {p.stem for p in label_dir.glob("*.txt")} if label_dir.exists() else set()
        stems = {p.stem for p in images}

        info = {
            "path": str(images_dir),
            "images": len(images),
            "labels": len(labels),
            "missing_labels": sorted(stems - labels),
            "orphan_labels": sorted(labels - stems),
            "corrupt_images": [],
            "label_problems": {},
            "boxes": 0,
        }

        for img in images:
            size = check_image(img)
            if size is None:
                info["corrupt_images"].append(img.name)
                continue
            seen_hashes[md5(img)].append(str(img))

            lbl = label_dir / (img.stem + ".txt")
            if not lbl.exists():
                continue
            problems = check_label(lbl, len(names))
            if problems:
                info["label_problems"][lbl.name] = problems
            for line in lbl.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 5:
                    total_boxes[int(parts[0])] += 1

        info["boxes"] = sum(
            len([ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()])
            for p in label_dir.glob("*.txt")
        )
        report["splits"][key] = info

        if info["missing_labels"]:
            report["problems"].append(f"{key}: {len(info['missing_labels'])} images without a label file")
        if info["orphan_labels"]:
            report["problems"].append(f"{key}: {len(info['orphan_labels'])} label files without an image")
        if info["corrupt_images"]:
            report["problems"].append(f"{key}: {len(info['corrupt_images'])} corrupt images")
        if info["label_problems"]:
            report["problems"].append(f"{key}: {len(info['label_problems'])} label files with problems")

    duplicates = {h: paths for h, paths in seen_hashes.items() if len(paths) > 1}
    report["duplicates"] = list(duplicates.values())
    if duplicates:
        report["problems"].append(f"{len(duplicates)} duplicate image groups")

    report["summary"] = {
        "total_images": sum(s["images"] for s in report["splits"].values()),
        "total_boxes": sum(total_boxes.values()),
        "boxes_per_class": {names[i]: total_boxes[i] for i in range(len(names))},
        "ok": not report["problems"],
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="Validate a YOLOv8 dataset")
    parser.add_argument("--data", default="dataset/data.yaml", help="path to data.yaml")
    parser.add_argument("--out", default="results/metrics/dataset_validation.json")
    args = parser.parse_args()

    report = validate(Path(args.data))

    for key, info in report["splits"].items():
        print(f"[{key:5s}] images={info['images']:4d} labels={info['labels']:4d} boxes={info['boxes']:4d}")
    print("\nClasses:", ", ".join(report["classes"]))
    print("Boxes per class:", report["summary"]["boxes_per_class"])
    print("Total images:", report["summary"]["total_images"], "| total boxes:", report["summary"]["total_boxes"])

    if report["problems"]:
        print("\nPROBLEMS:")
        for p in report["problems"]:
            print("  -", p)
    else:
        print("\nNo problems found - dataset is ready for training.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nReport saved to", out)


if __name__ == "__main__":
    main()
