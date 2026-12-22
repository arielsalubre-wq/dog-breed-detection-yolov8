"""
Run YOLOv8 training with automatic resume after crashes.

On this Windows machine the CUDA stack sometimes crashes mid-epoch
(exit code 0xC0000005 / -1073741819). Training saves last.pt every epoch,
so the supervisor just relaunches with --resume and no completed work is lost.

Usage:
    python scripts/run_training.py
"""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = "dog_breeds_yolov8s"
LAST_WEIGHTS = PROJECT_ROOT / "runs/detect" / RUN_NAME / "weights" / "last.pt"
CONSOLE_LOG = PROJECT_ROOT / "results/metrics/train_console.txt"
MAX_ATTEMPTS = 15

BASE_CMD = [
    sys.executable, "-u", str(PROJECT_ROOT / "scripts/train_model.py"),
    "--data", "dataset/data.yaml",
    "--epochs", "40",
    "--imgsz", "640",
    "--batch", "8",
    "--device", "0",
    "--workers", "0",
    "--no-amp",              # stable on this GPU (AMP occasionally crashes CUDA)
    "--name", RUN_NAME,
]


def main():
    CONSOLE_LOG.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        cmd = BASE_CMD + (["--resume", str(LAST_WEIGHTS)] if LAST_WEIGHTS.exists() else [])
        print(f"\n=== attempt {attempt}/{MAX_ATTEMPTS} "
              f"({'resuming from last.pt' if LAST_WEIGHTS.exists() else 'starting fresh'}) ===",
              flush=True)

        with open(CONSOLE_LOG, "a", encoding="utf-8", errors="replace") as log:
            # synchronous CUDA calls: slower, but avoids async access violations
            env = dict(os.environ, CUDA_LAUNCH_BLOCKING="1")
            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=str(PROJECT_ROOT), env=env)

        print(f"=== attempt {attempt} exited with code {code} ===", flush=True)
        if code == 0:
            print("Training finished.")
            return

    print("Training kept crashing - check the GPU or driver.")
    sys.exit(1)


if __name__ == "__main__":
    main()
