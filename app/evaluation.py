"""Evaluate page: run validation and show metrics, per-breed scores and graphs."""

import subprocess
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ui import badge, empty_state, hero, crumb, section
from utils import (GRAPH_DIR, PROJECT_ROOT, SCRIPTS_DIR, find_weights,
                   load_eval_metrics)

GRAPH_NOTES = {
    "training_curves.png": "Loss and mAP for every training epoch",
    "confusion_matrix.png": "True breed vs predicted breed",
    "pr_curve.png": "Precision vs recall for each breed",
    "f1_curve.png": "F1 score vs confidence threshold",
}


def _metric_cards(metrics):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", metrics["precision"], help="Of all boxes drawn, how many were correct.")
    c2.metric("Recall", metrics["recall"], help="Of all real dogs, how many were found.")
    c3.metric("mAP50", metrics["map50"], help="Overall score at 50% box overlap.")
    c4.metric("mAP50-95", metrics["map50_95"], help="Stricter score - the main one.")

    speed = metrics["speed_ms_per_image"]
    st.caption(f"{speed['inference']} ms per image (~{metrics['fps']} images/second) · "
               f"split: {metrics['split']} · weights: {metrics['weights']}")


def _per_class_chart(per_class):
    df = pd.DataFrame({"breed": list(per_class), "mAP50-95": list(per_class.values())}) \
        .sort_values("mAP50-95")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bars = ax.barh(df["breed"], df["mAP50-95"], color="#2563eb")
    ax.bar_label(bars, fmt="%.3f")
    ax.set_xlabel("mAP50-95  (higher is better)")
    ax.set_xlim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    return df.sort_values("mAP50-95", ascending=False)


def show_evaluation():
    hero("chart", "Evaluate",
         "Measure the trained model - every number comes from the actual evaluation.")
    crumb("Evaluate")

    weights_list = find_weights()
    if not weights_list:
        empty_state("chart", "No trained weights", "Open the Train page and train a model first.")
        return

    c1, c2, c3 = st.columns([3, 2, 1])
    weights = c1.selectbox("Weights", weights_list, format_func=lambda p: str(p))
    split = c2.radio("Data", ["val", "test"], horizontal=True,
                     help="test = held-out data, use it only at the end")
    run = c3.button("Run evaluation", type="primary", width="stretch")

    if run:
        cmd = [sys.executable, str(SCRIPTS_DIR / "evaluate_model.py"),
               "--weights", str(weights), "--split", split]
        with st.status("Evaluating the model...", expanded=True) as status:
            proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True,
                                  text=True, encoding="utf-8", errors="replace")
            if proc.returncode == 0:
                status.update(label="Evaluation finished", state="complete", expanded=False)
            else:
                status.update(label="Evaluation failed", state="error")
                st.code(proc.stdout or proc.stderr)

    metrics = load_eval_metrics()
    if not metrics:
        st.info("Press Run evaluation to get the scores.")
        return

    section("Scores")
    _metric_cards(metrics)

    per_class = metrics.get("per_class_map50_95", {})
    if per_class:
        left, right = st.columns([3, 2], gap="large")
        with left:
            section("Per-breed performance", "mAP50-95 for each breed")
            df = _per_class_chart(per_class)
        with right:
            section("Ranking")
            for _, row in df.iterrows():
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;'
                    f'padding:6px 0;border-bottom:1px solid #eef2f7">'
                    f'<span style="font-weight:600">{row["breed"]}</span>'
                    f'<span>{row["mAP50-95"]:.3f}</span></div>',
                    unsafe_allow_html=True)

    section("Graphs")
    graphs = [g for g in sorted(GRAPH_DIR.glob("*.png"))
              if not g.name.startswith(("app_", "dataset_"))] if GRAPH_DIR.exists() else []
    if not graphs:
        empty_state("image", "No graphs yet", "Run the evaluation to generate them.")
        return
    cols = st.columns(2)
    for i, graph in enumerate(graphs):
        with cols[i % 2]:
            st.image(str(graph), width="stretch")
            st.caption(GRAPH_NOTES.get(graph.name, graph.name))
