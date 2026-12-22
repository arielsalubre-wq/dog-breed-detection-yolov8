"""Dataset page: overview, breeds, gallery with filters, data quality checks."""

import subprocess
import sys
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from ui import badge, empty_state, hero, crumb, section, stat_card
from utils import (CLASS_COLORS, DATASET_DIR, PROJECT_ROOT, SCRIPTS_DIR,
                   load_dataset_config, load_validation_report, split_counts)


def _draw_boxes(img_path, split, names):
    image = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    lbl = DATASET_DIR / split / "labels" / (img_path.stem + ".txt")
    if lbl.exists():
        for line in lbl.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id, x, y, bw, bh = int(parts[0]), *map(float, parts[1:])
            x1, y1 = (x - bw / 2) * w, (y - bh / 2) * h
            x2, y2 = (x + bw / 2) * w, (y + bh / 2) * h
            color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = names[cls_id] if cls_id < len(names) else str(cls_id)
            draw.text((x1 + 4, max(y1 - 12, 2)), label, fill=color)
    return image


def _class_count():
    counts = Counter()
    for split in ("train", "valid", "test"):
        for lbl in (DATASET_DIR / split / "labels").glob("*.txt"):
            for line in lbl.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) >= 5:
                    counts[int(p[0])] += 1
    return counts


def _images_for_breed(images, split, class_id):
    keep = []
    for img in images:
        lbl = DATASET_DIR / split / "labels" / (img.stem + ".txt")
        if not lbl.exists():
            continue
        ids = {int(l.split()[0]) for l in lbl.read_text().splitlines() if len(l.split()) == 5}
        if class_id in ids:
            keep.append(img)
    return keep


def show_dataset():
    hero("database", "Dataset",
         "1,257 dog photos in YOLOv8 format - browse, filter and check the data.")
    crumb("Dataset")
    cfg, names = load_dataset_config()
    if cfg is None:
        st.error("dataset/data.yaml not found.")
        return

    counts = split_counts()
    boxes = _class_count()
    total_images = sum(c[0] for c in counts.values())
    total_boxes = sum(boxes.values())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("Photos", f"{total_images:,}", "train + valid + test", "image")
    with c2:
        stat_card("Classes", len(names), ", ".join(names[:2]) + " …", "paw")
    with c3:
        stat_card("Boxes", f"{total_boxes:,}", "bounding-box labels", "database")
    with c4:
        stat_card("Splits", "3", " · ".join(f"{k} {v[0]}" for k, v in counts.items()), "chart")

    tab_overview, tab_classes, tab_gallery, tab_validate = st.tabs(
        ["Overview", "Breeds", "Gallery", "Data check"])

    with tab_overview:
        left, right = st.columns([1, 1], gap="large")
        with left:
            section("Splits")
            st.table(pd.DataFrame(
                [{"split": k, "photos": v[0], "label files": v[1]} for k, v in counts.items()]))
            section("Folder structure")
            st.code(
                "dataset/\n"
                "|-- data.yaml      # classes + split paths\n"
                "|-- train/ images/ labels/\n"
                "|-- valid/ images/ labels/\n"
                "`-- test/  images/ labels/",
                language="text")
        with right:
            section("data.yaml")
            st.code((DATASET_DIR / "data.yaml").read_text(encoding="utf-8"), language="yaml")
            st.caption("Each label line is: class_id x_center y_center width height (0-1).")

    with tab_classes:
        section("Objects per breed")
        values = [boxes[i] for i in range(len(names))]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        bars = ax.bar(names, values,
                      color=[CLASS_COLORS[i % len(CLASS_COLORS)] for i in range(len(names))])
        ax.bar_label(bars)
        ax.set_ylabel("boxes")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", rotation=15)
        st.pyplot(fig)

        section("Breed cards")
        cols = st.columns(3)
        for i, name in enumerate(names):
            share = boxes[i] / total_boxes * 100 if total_boxes else 0
            with cols[i % 3]:
                stat_card(name, f"{boxes[i]}", f"{share:.1f}% of all boxes", "paw")

    with tab_gallery:
        section("Browse photos", "Filter by split and breed, or search a file name.")
        f1, f2, f3 = st.columns([2, 2, 3])
        split = f1.selectbox("Split", ["train", "valid", "test"])
        breed = f2.selectbox("Breed", ["Any breed"] + names)
        search = f3.text_input("Search file name", "")

        images = sorted((DATASET_DIR / split / "images").glob("*"))
        if search:
            images = [p for p in images if search.lower() in p.name.lower()]
        if breed != "Any breed":
            images = _images_for_breed(images, split, names.index(breed))

        if not images:
            empty_state("search", "No photos match", "Try another split, breed or search text.")
        else:
            per_page = 12
            pages = max(1, (len(images) + per_page - 1) // per_page)
            page = st.number_input("Page", 1, pages, 1) if pages > 1 else 1
            chunk = images[(page - 1) * per_page: page * per_page]

            grid = st.columns(4)
            for i, img in enumerate(chunk):
                with grid[i % 4]:
                    st.image(_draw_boxes(img, split, names), caption=img.name[:26],
                             width="stretch")
            st.caption(f"{len(images)} photos · page {page} of {pages}")

            with st.expander("Inspect one photo at full size"):
                choice = st.selectbox("Photo", [p.name for p in images])
                st.image(_draw_boxes(DATASET_DIR / split / "images" / choice, split, names),
                         caption=f"{split}/{choice}", width=640)

    with tab_validate:
        section("Data quality check",
                "Missing labels, orphan labels, bad coordinates, wrong class ids, corrupt images, duplicates.")
        if st.button("Run the dataset check", type="primary"):
            with st.spinner("Checking all 1,257 images..."):
                proc = subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "validate_dataset.py"),
                     "--data", str(DATASET_DIR / "data.yaml")],
                    capture_output=True, text=True, cwd=str(PROJECT_ROOT),
                    encoding="utf-8", errors="replace")
            st.code(proc.stdout or proc.stderr)

        report = load_validation_report()
        if report:
            if report["problems"]:
                st.markdown(badge("Problems found", "err"), unsafe_allow_html=True)
                st.error("; ".join(report["problems"]))
            else:
                st.markdown(badge("All checks passed", "ok"), unsafe_allow_html=True)
                st.success(f"{report['summary']['total_images']} images and labels are valid - "
                           f"no missing labels, no orphans, no corrupt files, no duplicates.")
