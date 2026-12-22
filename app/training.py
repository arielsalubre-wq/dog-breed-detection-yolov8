"""Train page: configure, run and monitor a YOLOv8 training job."""

import re
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st
import torch

from ui import badge, card, console_html, empty_state, hero, crumb, section
from utils import PROJECT_ROOT, RUNS_DIR, SCRIPTS_DIR, list_runs, training_history

VARIANTS = {
    "yolov8n.pt": "n - fastest, lowest accuracy",
    "yolov8s.pt": "s - fast and accurate (recommended)",
    "yolov8m.pt": "m - slower, more accurate",
    "yolov8l.pt": "l - slow, very accurate",
    "yolov8x.pt": "x - slowest, most accurate",
}


def _fmt(seconds):
    seconds = int(max(seconds, 0))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _read_run_metrics(run_dir: Path):
    """Latest row of results.csv - the real training numbers."""
    df = training_history(run_dir)
    if df is None or not len(df):
        return None
    row = df.iloc[-1]
    return {
        "epoch": int(row["epoch"]),
        "box_loss": float(row["train/box_loss"]),
        "val_box_loss": float(row["val/box_loss"]),
        "precision": float(row["metrics/precision(B)"]),
        "recall": float(row["metrics/recall(B)"]),
        "map50": float(row["metrics/mAP50(B)"]),
        "map5095": float(row["metrics/mAP50-95(B)"]),
    }


def _run_training(cmd, epochs: int, run_name: str, device_label: str):
    run_dir = RUNS_DIR / run_name

    status = st.empty()
    bar = st.progress(0.0, text="Launching...")

    section("Training dashboard")
    dash = st.empty()

    section("Live metrics", "Read from results.csv after every epoch")
    metric_slots = [c.empty() for c in st.columns(5)]

    section("Console")
    console_slot = st.empty()

    def draw_status(state: str, kind: str, epoch="0/0", elapsed=0.0, eta=0.0):
        status.markdown(
            badge(state, kind) +
            f' <span style="color:#64748b;font-size:.82rem">· {run_name} · '
            f'{device_label}</span>', unsafe_allow_html=True)
        with dash.container():
            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("Status", state)
            d2.metric("Epoch", epoch)
            d3.metric("Elapsed", _fmt(elapsed))
            d4.metric("ETA", _fmt(eta) if eta else "-")
            d5.metric("Device", device_label.split("·")[0].strip())

    draw_status("Training", "info")

    proc = subprocess.Popen(
        cmd, cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1)

    start = time.monotonic()
    lines = []
    seen_epoch = 0
    for line in proc.stdout:
        lines.append(line)
        match = re.match(r"\s*(\d+)/(\d+)\s+[\d.]+G", line)
        if match:
            cur, tot = int(match.group(1)), int(match.group(2))
            elapsed = time.monotonic() - start
            eta = (elapsed / cur) * (tot - cur) if cur else 0
            bar.progress(min(cur / tot, 1.0),
                         text=f"Epoch {cur}/{tot} · elapsed {_fmt(elapsed)} · ETA {_fmt(eta)}")
            draw_status("Training", "info", f"{cur}/{tot}", elapsed, eta)

            if cur != seen_epoch:
                seen_epoch = cur
                data = _read_run_metrics(run_dir)
                if data:
                    for slot, (label, value) in zip(metric_slots, [
                        ("mAP50", f"{data['map50']:.3f}"),
                        ("mAP50-95", f"{data['map5095']:.3f}"),
                        ("Precision", f"{data['precision']:.3f}"),
                        ("Recall", f"{data['recall']:.3f}"),
                        ("Box loss", f"{data['box_loss']:.3f}"),
                    ]):
                        slot.metric(label, value)

        if len(lines) % 5 == 0:
            console_slot.markdown(console_html(lines), unsafe_allow_html=True)

    proc.wait()
    duration = time.monotonic() - start
    console_slot.markdown(console_html(lines), unsafe_allow_html=True)

    # ---- completion summary ---------------------------------------------
    section("Summary")
    if proc.returncode == 0:
        bar.progress(1.0, text="Finished")
        draw_status("Completed", "ok", f"{epochs}/{epochs}", duration, 0)
        data = _read_run_metrics(run_dir)

        c1, c2, c3, c4 = st.columns(4)
        if data:
            c1.metric("mAP50", f"{data['map50']:.3f}")
            c2.metric("mAP50-95", f"{data['map5095']:.3f}")
            c3.metric("Precision", f"{data['precision']:.3f}")
            c4.metric("Recall", f"{data['recall']:.3f}")

        weights = run_dir / "weights" / "best.pt"
        st.success(f"Training finished in {_fmt(duration)}.")
        st.markdown(f"**Best weights:** `{weights}`")
        artifacts = [p.name for p in sorted(run_dir.rglob("*")) if p.is_file()]
        with st.expander("Training artifacts"):
            st.write(", ".join(artifacts))

        def go_eval():
            st.session_state["nav"] = "Evaluate"

        st.button("Open evaluation", type="primary", on_click=go_eval)
    else:
        draw_status("Failed", "err")
        st.error("Training stopped with an error. The console above shows the last lines - "
                 "scroll up for the cause.")
        st.caption("Tip: try a smaller batch size, another model variant, or CPU.")


def show_training():
    hero("bolt", "Train", "Start a YOLOv8 training run and watch it live.")
    crumb("Train")

    gpu = torch.cuda.is_available()
    if gpu:
        props = torch.cuda.get_device_properties(0)
        card("Hardware",
             f"{torch.cuda.get_device_name(0)} · {props.total_memory / 1e9:.1f} GB VRAM · "
             f"CUDA {torch.version.cuda} · torch {torch.__version__.split('+')[0]}")
        device_label = "GPU · RTX 4050"
    else:
        card("Hardware", "No GPU detected - training will run on CPU and be much slower.")
        device_label = "CPU"

    with st.form("train_form"):
        c1, c2, c3 = st.columns(3)
        variant = c1.selectbox("Model", list(VARIANTS), format_func=lambda v: VARIANTS[v], index=1)
        epochs = c2.slider("Epochs (20-50)", 20, 50, 40)
        imgsz = c3.selectbox("Image size", [512, 640], index=1)

        c4, c5, c6 = st.columns(3)
        batch = c4.selectbox("Batch size", [4, 8, 16], index=1)
        device = c5.radio("Device", ["GPU", "CPU"], horizontal=True,
                          disabled=not gpu, index=0 if gpu else 1)
        name = c6.text_input("Run name", "dog_breeds_yolov8s")

        submitted = st.form_submit_button("Start training", type="primary")

    if submitted:
        cmd = [sys.executable, "-u", str(SCRIPTS_DIR / "train_model.py"),
               "--data", "dataset/data.yaml", "--model", variant,
               "--epochs", str(epochs), "--imgsz", str(imgsz),
               "--batch", str(batch), "--device", "0" if device == "GPU" else "cpu",
               "--name", name]
        st.code(" ".join(cmd), language="bash")
        _run_training(cmd, epochs, name, device_label)

    section("Earlier runs")
    runs = list_runs()
    if not runs:
        empty_state("bolt", "No runs yet", "Configure a run above and press Start training.")
        return
    for run in runs:
        df = training_history(run)
        summary = f"{run.name} · {0 if df is None else len(df)} epochs"
        with st.expander(summary):
            if df is not None and len(df):
                st.dataframe(
                    df[["epoch", "metrics/precision(B)", "metrics/recall(B)",
                        "metrics/mAP50(B)", "metrics/mAP50-95(B)"]].tail(5),
                    hide_index=True)
                st.caption(f"Weights: {run / 'weights' / 'best.pt'}")
