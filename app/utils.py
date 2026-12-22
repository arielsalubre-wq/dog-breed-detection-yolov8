"""Shared helpers for the Streamlit app."""

import json
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
GRAPH_DIR = RESULTS_DIR / "graphs"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

CLASS_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080"]


def load_dataset_config():
    """Return (config dict, class names list) from dataset/data.yaml."""
    yaml_path = DATASET_DIR / "data.yaml"
    if not yaml_path.exists():
        return None, []
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = cfg.get("names", [])
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    return cfg, list(names)


def split_counts():
    """Images and labels per split, e.g. {'train': (880, 880), ...}"""
    counts = {}
    for split in ("train", "valid", "test"):
        img_dir = DATASET_DIR / split / "images"
        lbl_dir = DATASET_DIR / split / "labels"
        if img_dir.exists():
            counts[split] = (len(list(img_dir.glob("*"))), len(list(lbl_dir.glob("*.txt"))))
    return counts


def find_weights():
    """All best/last weights found in models/ and runs/, newest first."""
    found = []
    for pattern in ("models/*.pt", "runs/detect/*/weights/*.pt"):
        found.extend(PROJECT_ROOT.glob(pattern))
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def load_eval_metrics():
    """Read results/metrics/eval_metrics.json if it exists."""
    path = METRICS_DIR / "eval_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_validation_report():
    path = METRICS_DIR / "dataset_validation.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def training_history(run_dir: Path):
    """results.csv of a run as a DataFrame."""
    csv = Path(run_dir) / "results.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    return df


def list_runs():
    if not RUNS_DIR.exists():
        return []
    return sorted([p for p in RUNS_DIR.iterdir() if (p / "results.csv").exists()],
                  key=lambda p: p.stat().st_mtime, reverse=True)
