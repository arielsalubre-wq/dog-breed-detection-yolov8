"""Build a short demo video (slideshow) from held-out test images."""
import random
from pathlib import Path

import cv2

src_dir = Path("dataset/test/images")
images = sorted(src_dir.glob("*.jpg"))
random.seed(7)
picks = random.sample(images, 8)

out = cv2.VideoWriter("demo_slideshow.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 5, (640, 640))
for p in picks:
    frame = cv2.imread(str(p))
    frame = cv2.resize(frame, (640, 640))
    for _ in range(5):  # 1 second per image at 5 fps
        out.write(frame)
out.release()
print("Wrote demo_slideshow.mp4 with", len(picks), "test images")
