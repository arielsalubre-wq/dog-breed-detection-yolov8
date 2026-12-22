"""
Build the video/defense presentation (PowerPoint) for the CSC 126 final project.

Design: modern AI-project style - navy cover, cyan accents, rounded cards,
consistent header/footer, and big framed application screenshots.

Speaker notes on every slide say what to narrate.
Run again after changing results:

    python scripts/make_slides.py
Output:
    documentation/CSC126_Presentation.pptx
"""

import random
from pathlib import Path

import yaml
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# ------------------------------------------------------------------ palette
NAVY = RGBColor(0x0E, 0x1E, 0x30)
NAVY2 = RGBColor(0x16, 0x28, 0x3D)
NAVY3 = RGBColor(0x1E, 0x3A, 0x5F)
BLUE = RGBColor(0x25, 0x63, 0xEB)
BLUE2 = RGBColor(0x3B, 0x82, 0xF6)
SKY = RGBColor(0x93, 0xC5, 0xFD)
CYAN = RGBColor(0x67, 0xE8, 0xF9)
GREY = RGBColor(0x64, 0x74, 0x8B)
GREY2 = RGBColor(0x94, 0xA3, 0xB8)
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
LINE = RGBColor(0xE2, 0xE8, 0xF0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x05, 0x96, 0x69)
RED = RGBColor(0xB9, 0x1C, 0x1C)
AMBER = RGBColor(0xB4, 0x53, 0x09)

FONT = "Segoe UI"
OUT = Path("documentation/CSC126_Presentation.pptx")
GRAPHS = Path("results/graphs")
SLIDE_NO = [0]

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
prs.core_properties.title = "Dog Breed Detection Using YOLOv8"
prs.core_properties.author = "Ariel Salubre"
prs.core_properties.subject = "CSC 126 Final Project"


# ------------------------------------------------------------------ helpers
def blank():
    return prs.slides.add_slide(prs.slide_layouts[6])


def rect(slide, x, y, w, h, color, rounded=False, line=None):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE, x, y, w, h)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    if rounded:
        shape.adjustments[0] = 0.06
    return shape


def textbox(slide, x, y, w, h, anchor=None):
    box = slide.shapes.add_textbox(x, y, w, h)
    frame = box.text_frame
    frame.word_wrap = True
    if anchor:
        frame.vertical_anchor = anchor
    return frame


def para(frame, text, size=18, bold=False, color=NAVY, first=False, font=FONT,
         space=6, align=None):
    p = frame.paragraphs[0] if first else frame.add_paragraph()
    p.space_after = Pt(space)
    if align:
        p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font
    return p


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def footer(slide):
    SLIDE_NO[0] += 1
    rect(slide, Inches(0.6), Inches(7.04), Inches(12.13), Pt(1), LINE)
    tf = textbox(slide, Inches(0.6), Inches(7.10), Inches(10), Inches(0.3))
    para(tf, "Ariel Salubre · FNHX1 · CSC 126 Final Project · Dog Breed Detection with YOLOv8",
         10, False, GREY2, first=True, space=0)
    tf = textbox(slide, Inches(12.2), Inches(7.10), Inches(0.55), Inches(0.3))
    p = para(tf, str(SLIDE_NO[0]), 10, True, GREY2, first=True, space=0)
    p.alignment = PP_ALIGN.RIGHT


def slide_header(title, kicker=None):
    rect(slide_ref[0], 0, 0, prs.slide_width, Inches(0.09), BLUE2)
    slide = slide_ref[0]
    tf = textbox(slide, Inches(0.6), Inches(0.32), Inches(12.1), Inches(1.0))
    if kicker:
        para(tf, kicker.upper(), 11, True, BLUE2, first=True, space=2)
        para(tf, title, 28, True, NAVY, space=0)
    else:
        para(tf, title, 28, True, NAVY, first=True, space=0)


slide_ref = [None]


def start(title, kicker=None):
    slide = blank()
    slide_ref[0] = slide
    slide_header(title, kicker)
    return slide


def framed_picture(slide, path, x, y, width):
    """Picture on a white card with a soft offset shadow (fake depth, real image)."""
    with Image.open(path) as im:
        w_px, h_px = im.size
    img_h = width * h_px / w_px
    rect(slide, x + Inches(0.06), y + Inches(0.08), Inches(width), Inches(img_h),
         RGBColor(0xE2, 0xE8, 0xF0), rounded=True)
    rect(slide, x - Inches(0.05), y - Inches(0.05), Inches(width) + Inches(0.10),
         Inches(img_h) + Inches(0.10), WHITE, rounded=True, line=LINE)
    return slide.shapes.add_picture(str(path), x, y, width=Inches(width))


# ------------------------------------------------------------------ image assets
def cover_image():
    """A real dataset photo with its ground-truth box, rounded corners."""
    out = GRAPHS / "cover_dog.png"
    src = Path("dataset/test/images/pomeranian_66_jpg.rf.57b325f8348e9be7dbc98a92fb5b52ed.jpg")
    if not src.exists():
        src = sorted(Path("dataset/train/images").glob("*.jpg"))[0]

    im = Image.open(src).convert("RGB")
    w, h = im.size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=48, fill=255)
    rounded = Image.new("RGB", (w, h), (14, 30, 48))
    rounded.paste(im, (0, 0), mask)

    draw = ImageDraw.Draw(rounded)
    lbl = src.parent.parent / "labels" / (src.stem + ".txt")
    cfg = yaml.safe_load(Path("dataset/data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    if lbl.exists():
        parts = lbl.read_text().splitlines()[0].split()
        if len(parts) == 5:
            c, x, y, bw, bh = int(parts[0]), *map(float, parts[1:])
            box = [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]
            draw.rectangle(box, outline=(103, 232, 249), width=6)
            tag = names[c]
            tw = 9 * len(tag) + 24
            draw.rectangle([box[0], max(box[1] - 34, 0), box[0] + tw, max(box[1] - 4, 30)],
                           fill=(14, 30, 48))
            draw.text((box[0] + 12, max(box[1] - 30, 4)), tag, fill=(103, 232, 249))

    out.parent.mkdir(parents=True, exist_ok=True)
    rounded.save(out)
    return out


def dataset_samples():
    """A strip of 3 training photos with their ground-truth boxes."""
    out = GRAPHS / "dataset_samples.png"
    if out.exists():
        return out
    cfg = yaml.safe_load(Path("dataset/data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    colors = [(230, 25, 75), (60, 180, 75), (67, 99, 216),
              (245, 130, 49), (145, 30, 180), (0, 128, 128)]

    random.seed(3)
    picks = random.sample(sorted(Path("dataset/train/images").glob("*.jpg")), 3)
    tiles = []
    for path in picks:
        im = Image.open(path).convert("RGB").resize((420, 420))
        draw = ImageDraw.Draw(im)
        lbl = path.parent.parent / "labels" / (path.stem + ".txt")
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                c, x, y, w, h = int(parts[0]), *map(float, parts[1:])
                box = [(x - w / 2) * 420, (y - h / 2) * 420,
                       (x + w / 2) * 420, (y + h / 2) * 420]
                color = colors[c % len(colors)]
                draw.rectangle(box, outline=color, width=3)
                draw.text((box[0] + 4, max(box[1] - 12, 2)), names[c], fill=color)
        tiles.append(im)

    grid = Image.new("RGB", (420 * 3 + 20, 420), "white")
    for i, tile in enumerate(tiles):
        grid.paste(tile, (i * 430, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out)
    return out


def pick_prediction():
    """Prefer images we know were detected well."""
    preferred = ["husky_92", "pomeranian_66", "corgi_40", "bullDog_62", "golden_retriver_187"]
    files = sorted(Path("outputs/images").glob("*.jpg"))
    for key in preferred:
        for f in files:
            if f.name.startswith(key):
                return f
    return files[0] if files else None


# ------------------------------------------------------------------ slide types
def cover_slide():
    slide = blank()
    rect(slide, 0, 0, prs.slide_width, prs.slide_height, NAVY)
    # soft depth circles
    rect(slide, Inches(-1.6), Inches(-1.8), Inches(5.4), Inches(5.4), NAVY2, rounded=True)
    rect(slide, Inches(10.2), Inches(5.2), Inches(5.2), Inches(5.2), NAVY2, rounded=True)

    tf = textbox(slide, Inches(0.9), Inches(1.15), Inches(7.6), Inches(0.5))
    para(tf, "CSC 126  ·  FINAL PROJECT", 14, True, SKY, first=True, space=0)

    tf = textbox(slide, Inches(0.9), Inches(1.75), Inches(7.8), Inches(2.3))
    para(tf, "Dog Breed Detection", 46, True, WHITE, first=True, space=0)
    para(tf, "Using YOLOv8", 34, True, SKY, space=0)

    rect(slide, Inches(0.92), Inches(4.15), Inches(1.3), Pt(4), CYAN)

    tf = textbox(slide, Inches(0.9), Inches(4.45), Inches(7.2), Inches(1.6))
    para(tf, "Ariel Salubre", 24, True, WHITE, first=True, space=4)
    para(tf, "Section FNHX1", 15, False, RGBColor(0xC9, 0xD8, 0xE8), space=2)
    para(tf, "Instructor: Lyndon Obenza", 15, False, RGBColor(0xC9, 0xD8, 0xE8), space=2)
    para(tf, "Caraga State University - College of Computing and Information Sciences",
         12, False, RGBColor(0x8F, 0xA8, 0xC2))

    for i, label in enumerate(["1,257 images", "6 breeds", "mAP50 0.899", "97 img/s"]):
        x = Inches(0.9) + i * Inches(1.85)
        chip = rect(slide, x, Inches(6.35), Inches(1.7), Inches(0.45),
                    RGBColor(0x1B, 0x33, 0x50), rounded=True)
        frame = chip.text_frame
        frame.margin_top = frame.margin_bottom = 0
        p = frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = label
        run.font.size = Pt(12)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0xC9, 0xD8, 0xE8)
        run.font.name = FONT

    hero = cover_image()
    slide.shapes.add_picture(str(hero), Inches(8.35), Inches(1.55), width=Inches(4.35))
    rect(slide, Inches(8.22), Inches(1.42), Inches(4.62), Inches(4.62), RGBColor(0, 0, 0),
         rounded=True).fill.background()
    # thin cyan frame around the photo
    frame = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.28), Inches(1.48),
                                  Inches(4.5), Inches(4.5))
    frame.fill.background()
    frame.line.color.rgb = RGBColor(0x2A, 0x4A, 0x6E)
    frame.line.width = Pt(1.5)
    frame.adjustments[0] = 0.08

    notes(slide, "Hello. I am Ariel Salubre from section FNHX1, CSC 126, under Sir Lyndon Obenza. "
                 "This is my final project: dog breed detection using YOLOv8.")


def content_slide(title, kicker, bullets, image=None, notes_text="", image_top=Inches(1.55),
                  image_width=5.9):
    slide = start(title, kicker)

    text_w = Inches(12.0) if image is None else Inches(6.0)
    tf = textbox(slide, Inches(0.6), Inches(1.45), text_w, Inches(5.4))
    for i, item in enumerate(bullets):
        text, level = (item, 0) if isinstance(item, str) else item
        if level == 0:
            para(tf, text, 17, True, NAVY, first=(i == 0), space=8)
        else:
            para(tf, "–  " + text, 14, False, GREY, space=6)

    if image and image.exists():
        framed_picture(slide, image, Inches(7.0), image_top, image_width)

    footer(slide)
    notes(slide, notes_text)
    return slide


def cards_slide(title, kicker, cards, notes_text="", bottom=None):
    slide = start(title, kicker)
    n = len(cards)
    gap = Inches(0.3)
    width = int((Inches(12.13) - gap * (n - 1)) / n)
    x = Inches(0.6)
    for card in cards:
        rect(slide, x, Inches(1.6), width, Inches(4.35), LIGHT, rounded=True)
        rect(slide, x, Inches(1.6), width, Pt(5), card["color"])
        tf = textbox(slide, x + Inches(0.25), Inches(1.95), width - Inches(0.5), Inches(3.8))
        para(tf, card["heading"], 19, True, card["color"], first=True, space=6)
        if card.get("tag"):
            para(tf, card["tag"], 12, True, GREY, space=10)
        if card.get("big"):
            para(tf, card["big"], 36, True, NAVY, space=2)
        for line in card["lines"]:
            para(tf, "•  " + line, 13.5, False, NAVY, space=6)
        x += width + gap

    if bottom:
        tf = textbox(slide, Inches(0.6), Inches(6.15), Inches(12.1), Inches(0.7))
        para(tf, bottom, 14, True, GREY, first=True, space=0)

    footer(slide)
    notes(slide, notes_text)


def code_slide(title, kicker, code_lines, explain, notes_text=""):
    slide = start(title, kicker)
    rect(slide, Inches(0.6), Inches(1.55), Inches(7.9), Inches(4.9), NAVY, rounded=True)
    tf = textbox(slide, Inches(0.95), Inches(1.85), Inches(7.3), Inches(4.4))
    for i, line in enumerate(code_lines):
        color = SKY if line.strip().startswith("#") else RGBColor(0xD7, 0xE3, 0xEF)
        para(tf, line, 16, False, color, first=(i == 0), font="Consolas", space=5)

    tf = textbox(slide, Inches(8.95), Inches(1.65), Inches(3.8), Inches(4.8))
    para(tf, "What it means", 19, True, NAVY, first=True, space=12)
    for item in explain:
        para(tf, "•  " + item, 13.5, False, GREY, space=9)

    footer(slide)
    notes(slide, notes_text)


def two_panel(title, kicker, left, right, notes_text=""):
    slide = start(title, kicker)
    for i, (heading, color, lines) in enumerate([left, right]):
        x = Inches(0.6) + i * Inches(6.35)
        rect(slide, x, Inches(1.6), Inches(5.9), Inches(4.9), LIGHT, rounded=True)
        rect(slide, x, Inches(1.6), Inches(5.9), Pt(5), color)
        tf = textbox(slide, x + Inches(0.3), Inches(1.95), Inches(5.3), Inches(4.3))
        para(tf, heading, 22, True, color, first=True, space=14)
        for line in lines:
            para(tf, "•  " + line, 15, False, NAVY, space=10)

    footer(slide)
    notes(slide, notes_text)


def metrics_slide():
    slide = start("Evaluation Metrics", "Results")
    cards = [
        ("Precision", "0.868", "of all boxes drawn, how many were right"),
        ("Recall", "0.809", "of all real dogs, how many were found"),
        ("mAP50", "0.899", "overall score at 50% box overlap"),
        ("mAP50-95", "0.701", "stricter score - the main one"),
    ]
    x = Inches(0.6)
    for label, value, meaning in cards:
        rect(slide, x, Inches(1.55), Inches(2.9), Inches(2.15), LIGHT, rounded=True)
        tf = textbox(slide, x + Inches(0.2), Inches(1.7), Inches(2.55), Inches(1.9))
        para(tf, label, 14, True, GREY, first=True, space=2)
        para(tf, value, 38, True, BLUE, space=4)
        para(tf, meaning, 11.5, False, GREY)
        x += Inches(3.08)

    rect(slide, Inches(0.6), Inches(4.0), Inches(12.1), Inches(0.8), RGBColor(0xEC, 0xFD, 0xF5), rounded=True)
    tf = textbox(slide, Inches(0.9), Inches(4.12), Inches(11.6), Inches(0.6))
    para(tf, "Inference speed: 10.3 ms per image  ≈  97 images/second on the RTX 4050",
         16, True, GREEN, first=True, space=0)

    rect(slide, Inches(0.6), Inches(5.05), Inches(12.1), Inches(1.15), LIGHT, rounded=True)
    tf = textbox(slide, Inches(0.9), Inches(5.2), Inches(11.6), Inches(0.9))
    para(tf, "Held-out test split (126 images):  mAP50 0.880  ·  mAP50-95 0.702  ·  Precision 0.809  ·  Recall 0.842",
         15, True, NAVY, first=True, space=2)
    para(tf, "Almost the same as validation -> the model generalizes well.", 12.5, False, GREY)

    footer(slide)
    notes(slide, "These are the final metrics. Precision: of every box drawn, how many were "
                 "correct. Recall: of every real dog, how many were found. mAP50 is the overall "
                 "score at 50 percent overlap, mAP50-95 is stricter. Inference takes about 10 "
                 "milliseconds per image - around 97 per second. The held-out test split scored "
                 "almost the same, so the model generalizes well.")


def gallery_slide():
    slide = start("Evaluation Graphs", "Results")
    graphs = [
        ("confusion_matrix.png", "Confusion matrix - true breed vs predicted breed"),
        ("pr_curve.png", "Precision-recall curve per breed"),
        ("f1_curve.png", "F1 score vs confidence threshold"),
    ]
    x = Inches(0.6)
    for name, caption in graphs:
        path = GRAPHS / name
        if not path.exists():
            continue
        framed_picture(slide, path, x, Inches(1.7), 3.75)
        tf = textbox(slide, x, Inches(5.45), Inches(3.75), Inches(0.8))
        para(tf, caption, 12, False, GREY, first=True, align=PP_ALIGN.CENTER)
        x += Inches(4.05)

    tf = textbox(slide, Inches(0.6), Inches(6.25), Inches(12.1), Inches(0.5))
    para(tf, "Fluffy breeds with similar coats are the most mixed up - matching the per-breed scores.",
         13, True, NAVY, first=True, space=0)

    footer(slide)
    notes(slide, "These are the evaluation graphs. The confusion matrix shows which breeds get "
                 "mixed up - mostly the fluffy ones that look alike. The PR curve shows precision "
                 "against recall for each breed, and the F1 curve shows the best confidence "
                 "threshold.")


def app_overview_slide():
    slide = start("The App (Streamlit)", "Application")
    pages = [
        ("01", "Home", "Overview, stats and quick actions"),
        ("02", "Detect", "Photo, camera and video detection"),
        ("03", "Dataset", "Browse photos, breeds, data checks"),
        ("04", "Train", "Configure and monitor training"),
        ("05", "Evaluate", "Scores, per-breed charts, graphs"),
    ]
    gap = Inches(0.22)
    width = int((Inches(12.13) - gap * 4) / 5)
    x = Inches(0.6)
    for num, name, desc in pages:
        rect(slide, x, Inches(1.6), width, Inches(2.1), LIGHT, rounded=True)
        tf = textbox(slide, x + Inches(0.18), Inches(1.75), width - Inches(0.36), Inches(1.8))
        para(tf, num, 22, True, BLUE2, first=True, space=2)
        para(tf, name, 16, True, NAVY, space=2)
        para(tf, desc, 11, False, GREY)
        x += width + gap

    cmd = rect(slide, Inches(0.6), Inches(4.0), Inches(7.3), Inches(0.55), NAVY, rounded=True)
    tf = textbox(slide, Inches(0.85), Inches(4.08), Inches(6.9), Inches(0.4))
    para(tf, "$ python -m streamlit run app/main.py", 13, False, SKY, first=True,
         font="Consolas", space=0)

    home = GRAPHS / "app_home.png"
    if home.exists():
        framed_picture(slide, home, Inches(0.6), Inches(4.85), 8.2)
    tf = textbox(slide, Inches(9.1), Inches(4.85), Inches(3.6), Inches(2.0))
    para(tf, "Built with real tools", 14, True, NAVY, first=True, space=6)
    para(tf, "Streamlit frontend, Ultralytics YOLOv8 backend, OpenCV for video frames.",
         12, False, GREY)

    footer(slide)
    notes(slide, "Here is the app I made with Streamlit. It has five pages: Home, Detect, Dataset, "
                 "Train and Evaluate.")


def app_detect_slide():
    slide = start("The Detect Page in Action", "Application")
    shot = GRAPHS / "app_detect.png"
    if shot.exists():
        framed_picture(slide, shot, Inches(0.6), Inches(1.5), 8.6)

    tf = textbox(slide, Inches(9.55), Inches(1.55), Inches(3.3), Inches(4.9))
    para(tf, "What you see", 16, True, NAVY, first=True, space=10)
    for num, text in [
        ("1", "Model file selector - best.pt"),
        ("2", "Drag-and-drop photo upload"),
        ("3", "Annotated image with the box"),
        ("4", "Breed + confidence (92%)"),
        ("5", "Detection table and coordinates"),
    ]:
        para(tf, f"{num}.  {text}", 12.5, False, GREY, space=8)
    para(tf, "Pomeranian detected at 92% - the same photo scores 47% 'corgi' with last.pt, "
             "so using best.pt matters.", 11.5, False, BLUE2, space=6)

    footer(slide)
    notes(slide, "This is the Detect page. You choose the model, upload a photo, and get the box, "
                 "the breed and the confidence. This Pomeranian was detected at 92 percent with "
                 "best.pt. With last.pt the same photo was mislabeled as a corgi at 47 percent.")


def end_slide():
    slide = blank()
    rect(slide, 0, 0, prs.slide_width, prs.slide_height, NAVY)
    rect(slide, Inches(-1.8), Inches(5.0), Inches(5.4), Inches(5.4), NAVY2, rounded=True)

    rect(slide, Inches(0.92), Inches(3.35), Inches(1.3), Pt(4), CYAN)
    tf = textbox(slide, Inches(0.9), Inches(2.1), Inches(11.5), Inches(2.5))
    para(tf, "Thank you!", 50, True, WHITE, first=True, space=6)
    para(tf, "Questions?", 22, False, SKY)
    tf = textbox(slide, Inches(0.9), Inches(3.7), Inches(11.5), Inches(1.2))
    para(tf, "Ariel Salubre  ·  Section FNHX1  ·  CSC 126", 15, True,
         RGBColor(0xC9, 0xD8, 0xE8), first=True, space=3)
    para(tf, "Instructor: Lyndon Obenza  ·  Caraga State University", 12, False,
         RGBColor(0x8F, 0xA8, 0xC2))
    notes(slide, "To conclude: YOLOv8s trained on 1,257 images detects the six breeds well. "
                 "The limits are the small dataset and similar-looking breeds. Thank you for "
                 "watching - this was Ariel Salubre, FNHX1.")


# ------------------------------------------------------------------ build
cover_slide()

two_panel(
    "Project Overview", "Introduction",
    left=("What it does", BLUE,
          ["Photo in  →  box + breed + confidence out",
           "Detection says WHERE - a classifier only says what",
           "6 breeds: Beagle · bullDog · corgi · goldenRetriever · husky · pomeranian",
           "Model: YOLOv8s - a small, fast object detector"]),
    right=("Objectives", GREEN,
           ["Prepare and validate the YOLOv8 dataset",
            "Train 40 epochs and measure the standard metrics",
            "Test on unseen images and video",
            "Package it as an app + documentation"]),
    notes_text="The goal is simple: give it a photo, and it draws a box around the dog and names "
               "the breed. I used object detection instead of plain classification because the "
               "box also tells you where the dog is.")

slide = start("Dataset", "Data")
stats = [("1,257", "images"), ("6", "breeds"), ("1,718", "boxes"), ("880 / 251 / 126", "train / valid / test")]
x = Inches(0.6)
for value, label in stats:
    rect(slide, x, Inches(1.45), Inches(2.9), Inches(0.95), LIGHT, rounded=True)
    tf = textbox(slide, x + Inches(0.18), Inches(1.52), Inches(2.6), Inches(0.8))
    para(tf, value, 20, True, NAVY, first=True, space=0)
    para(tf, label, 11, False, GREY, space=0)
    x += Inches(3.08)

tf = textbox(slide, Inches(0.6), Inches(2.65), Inches(12.1), Inches(0.8))
para(tf, "6 Dog Breeds - Roboflow Universe (cv-project-v2), version 1  ·  License CC BY 4.0  ·  "
         "YOLOv8 format: data.yaml + images/labels per split", 13, False, GREY, first=True)

tf = textbox(slide, Inches(0.6), Inches(3.15), Inches(12.1), Inches(0.5))
para(tf, "Training photos with their ground-truth boxes:", 13, True, NAVY, first=True)

grid = dataset_samples()
if grid.exists():
    slide.shapes.add_picture(str(grid), Inches(0.6), Inches(3.6), width=Inches(12.1))

footer(slide)
notes(slide, "This is the 6 Dog Breeds dataset: 1,257 images - 880 train, 251 valid, 126 test - "
             "with 1,718 boxes across six breeds, license CC BY 4.0. At the bottom you can see "
             "training photos with their ground-truth boxes.")

cards_slide(
    "Dataset Preparation", "Data",
    [
        {"heading": "Preprocessing", "color": BLUE, "tag": "from Roboflow",
         "lines": ["Auto-orient - fixes rotated phone photos",
                   "Resize 640x640 - matches YOLOv8 input",
                   "Color kept - coat pattern identifies the breed"]},
        {"heading": "Augmentation", "color": GREEN, "tag": "training time",
         "lines": ["None saved in the dataset version - originals only",
                   "YOLOv8 augments during training: mosaic, flips, color jitter",
                   "Valid/test images never augmented - fair scores"]},
        {"heading": "Data check", "color": AMBER, "tag": "validate_dataset.py",
         "big": "0 problems",
         "lines": ["1,257 images checked",
                   "0 missing labels · 0 orphans",
                   "0 corrupt images · 0 duplicates"]},
    ],
    notes_text="Roboflow preprocessed the images: auto-orient and resize to 640. There is no "
               "offline augmentation, but YOLOv8 augments during training and never touches "
               "valid or test. My validation script checked all 1,257 images and found zero "
               "problems.")

code_slide(
    "Dataset Structure", "Data",
    [
        "dataset/",
        "├── data.yaml        # classes + splits",
        "├── train/",
        "│   ├── images/      # 880 photos",
        "│   └── labels/      # 880 boxes",
        "├── valid/           # 251 photos",
        "└── test/            # 126 photos",
        "",
        "# one label line:",
        "class_id  x  y  w  h    # all 0-1",
    ],
    explain=["data.yaml - class names + split paths",
             "images/ - the photos",
             "labels/ - one .txt per photo",
             "class_id x y w h - box center and size, normalized to 0-1"],
    notes_text="The structure is the standard YOLOv8 layout: data.yaml, then train, valid and "
               "test folders with images and labels. Each label line is the class id and the "
               "box, normalized between zero and one.")

cards_slide(
    "Model Choice: YOLOv8s", "Model",
    [
        {"heading": "YOLOv8n", "color": GREY, "big": "3.2M", "tag": "parameters",
         "lines": ["The lightest and fastest",
                   "May underfit 6 breeds",
                   "Best only for CPU-only setups"]},
        {"heading": "YOLOv8s - chosen", "color": BLUE, "big": "11.1M", "tag": "parameters · 28.7 GFLOPs",
         "lines": ["Trains in ~20 min on a 6 GB laptop GPU",
                   "Accurate enough for 6 breeds",
                   "Best balance of speed and accuracy"]},
        {"heading": "YOLOv8m / l / x", "color": GREY, "big": "25.9-68.2M", "tag": "parameters",
         "lines": ["Higher accuracy potential",
                   "Too heavy for 6 GB VRAM",
                   "Would overfit a small dataset"]},
    ],
    bottom="Pretrained on COCO, then fine-tuned on the 6 breeds - 11.1M parameters, 28.7 GFLOPs.",
    notes_text="I chose YOLOv8s: the dataset is small, so n might underfit, and m, l or x would be "
               "too heavy for my 6 GB laptop GPU. YOLOv8s trains fast and is accurate enough.")

slide = start("Training Setup", "Model")
settings = [
    ("Epochs", "40"), ("Image size", "640"), ("Batch", "8"), ("Optimizer", "AdamW · lr 0.001"),
    ("Early stop", "patience 10"), ("Seed", "42"), ("Device", "RTX 4050 (CUDA)"), ("Base weights", "yolov8s.pt"),
]
x0, y0 = Inches(0.6), Inches(1.45)
w, h, gap = Inches(2.95), Inches(0.95), Inches(0.12)
for i, (key, value) in enumerate(settings):
    row, col = divmod(i, 4)
    x = x0 + col * (w + gap)
    y = y0 + row * (h + gap)
    rect(slide, x, y, w, h, LIGHT, rounded=True)
    tf = textbox(slide, x + Inches(0.15), y + Inches(0.06), w - Inches(0.3), h - Inches(0.1))
    para(tf, key.upper(), 9.5, True, GREY, first=True, space=0)
    para(tf, value, 16, True, NAVY, space=0)

rect(slide, Inches(0.6), Inches(3.85), Inches(12.1), Inches(1.35), RGBColor(0xFD, 0xF3, 0xE3), rounded=True)
tf = textbox(slide, Inches(0.85), Inches(3.98), Inches(11.6), Inches(1.1))
para(tf, "Fixed along the way (Windows + CUDA quirks)", 14, True, AMBER, first=True, space=5)
para(tf, "workers=0  -  the Windows dataloader crashed", 12.5, False, NAVY, space=2)
para(tf, "AMP off, plots off  -  CUDA crashed on this GPU driver", 12.5, False, NAVY)

rect(slide, Inches(0.6), Inches(5.45), Inches(12.1), Inches(0.65), NAVY, rounded=True)
tf = textbox(slide, Inches(0.85), Inches(5.53), Inches(11.5), Inches(0.5))
para(tf, "python scripts/train_model.py --epochs 40 --batch 8 --device 0", 13, False,
     SKY, first=True, font="Consolas", space=0)

footer(slide)
notes(slide, "These are the training settings: 40 epochs, 640 pixels, batch 8, AdamW, on the "
             "RTX 4050. I fixed a Windows dataloader crash and a CUDA crash from mixed precision "
             "and plotting.")

content_slide(
    "Training Results", "Model",
    [
        "All 40 epochs completed",
        "Losses went down, mAP went up",
        "Best mAP50-95 at the last epoch -",
        ("more epochs could still help", 1),
        "Validation loss a bit higher than",
        ("training loss - mild overfitting,", 1),
        ("normal for a small dataset", 1),
    ],
    image=GRAPHS / "training_curves.png",
    notes_text="The training curves: losses go down, mAP goes up. The best score came at the "
               "last epoch, so more epochs could help. Validation loss is a bit higher than "
               "training loss - mild overfitting, normal for a small dataset.")

metrics_slide()
gallery_slide()

content_slide(
    "Testing on New Data", "Testing",
    [
        "Held-out test split (126 images):",
        ("mAP50 0.880 · mAP50-95 0.702", 1),
        "8 random test images:",
        ("7 of 8 correct, confidence 82-92%", 1),
        ("1 Corgi missed completely", 1),
        ("1 Beagle got a duplicate box", 1),
        "Video processed frame by frame,",
        ("annotated video saved in outputs/", 1),
    ],
    image=pick_prediction(),
    notes_text="For testing I used data the model never saw. The test split scored 0.880 mAP50. "
               "On 8 random images, 7 were correct with 82 to 92 percent confidence. One Corgi "
               "was missed and one Beagle got a duplicate box. A video was also processed.")

app_overview_slide()
app_detect_slide()

two_panel(
    "Limitations and Next Steps", "Conclusion",
    left=("Limitations", RED,
          ["Only 6 breeds - every dog is forced into one",
           "Small dataset - struggles with blur, distance, occlusion",
           "Similar fluffy breeds get confused",
           "Crowded scenes and mixed breeds are hard"]),
    right=("Recommendations", GREEN,
           ["More photos per breed, especially rare ones",
            "A larger model with a bigger GPU",
            "More breeds + a 'mixed breed' class",
            "Higher resolution for small dogs"]),
    notes_text="The limitations: six breeds only, a small dataset, and similar fluffy breeds get "
               "confused. Next time I would collect more photos per breed and try a bigger model.")

end_slide()

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"Saved {OUT} with {len(prs.slides)} slides")
