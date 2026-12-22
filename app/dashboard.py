"""Home page: dashboard with stats, quick actions and project info."""

import streamlit as st

from ui import (badge, card, chips, crumb, empty_state, hero, section,
                stat_card)
from utils import (find_weights, list_runs, load_dataset_config,
                   load_eval_metrics, split_counts, training_history)


def show_dashboard():
    hero("paw", "Dog Breed Detector",
         "Find the dog in a photo, draw the box, name the breed - powered by YOLOv8s.")
    crumb("Home")

    cfg, names = load_dataset_config()
    counts = split_counts()
    metrics = load_eval_metrics()
    weights = find_weights()
    runs = list_runs()

    def go_to(page):
        st.session_state["nav"] = page

    c1, c2, c3, c4 = st.columns(4)
    c1.button("Detect a photo", type="primary", width="stretch",
              on_click=go_to, args=("Detect",))
    c2.button("Browse dataset", width="stretch", on_click=go_to, args=("Dataset",))
    c3.button("Train a model", width="stretch", on_click=go_to, args=("Train",))
    c4.button("View scores", width="stretch", on_click=go_to, args=("Evaluate",))

    # ---- overview stats -------------------------------------------------
    section("Overview")
    images = sum(c[0] for c in counts.values()) if counts else 0
    best_map = "-"
    if runs:
        df = training_history(runs[0])
        if df is not None and len(df):
            best_map = f"{df['metrics/mAP50-95(B)'].max():.3f}"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("Dataset", f"{images:,}", f"{len(names)} breeds · YOLOv8 format", "database")
    with c2:
        stat_card("Model", "YOLOv8s", f"{len(weights)} weight file(s)" if weights else "not trained yet", "chip")
    with c3:
        stat_card("Best mAP50-95", best_map, "highest in latest run", "chart")
    with c4:
        stat_card("Speed", f"{metrics['fps']:.0f} img/s" if metrics else "-", "on the GPU", "bolt")

    left, right = st.columns([3, 2], gap="large")

    with left:
        section("Supported breeds", "Classes learned from dataset/data.yaml")
        chips(*names)

        section("What can I do here?")
        r1, r2 = st.columns(2)
        with r1:
            card("Detect", "Upload a photo, take a camera shot or process a video - boxes, breeds and confidence scores appear instantly.")
            st.write("")
            card("Train", "Configure a YOLOv8 run (variant, epochs, batch, device) and watch the live progress and console.")
        with r2:
            card("Dataset", "Browse all 1,257 photos, filter by split or breed, and run the data quality checks.")
            st.write("")
            card("Evaluate", "Precision, recall, mAP50, mAP50-95, speed, per-breed scores and the evaluation graphs.")

    with right:
        section("Latest evaluation")
        if metrics:
            st.markdown(badge("results/metrics/eval_metrics.json", "info"), unsafe_allow_html=True)
            st.metric("Precision", metrics["precision"])
            st.metric("Recall", metrics["recall"])
            st.metric("mAP50", metrics["map50"])
            st.metric("mAP50-95", metrics["map50_95"])
            st.caption(f"{metrics['speed_ms_per_image']['inference']} ms/image · "
                       f"~{metrics['fps']} FPS · split: {metrics['split']}")
        else:
            empty_state("chart", "No scores yet",
                        "Train a model, then open the Evaluate page to measure it.")

        with st.expander("What do the scores mean?"):
            st.markdown(
                "- **Precision** - of all boxes the model drew, how many were right\n"
                "- **Recall** - of all the real dogs, how many it found\n"
                "- **mAP50** - overall score at 50% box overlap\n"
                "- **mAP50-95** - stricter score, averaged over tighter overlaps")

    # ---- training runs ---------------------------------------------------
    section("Training runs", "Every run keeps its weights, logs and results")
    if not runs:
        empty_state("bolt", "No runs yet", "Open the Train page to start your first YOLOv8 run.")
        return
    for run in runs:
        df = training_history(run)
        epochs = len(df) if df is not None else 0
        best = f"{df['metrics/mAP50-95(B)'].max():.3f}" if df is not None and len(df) else "-"
        with st.expander(f"{run.name}   ·   {epochs} epochs   ·   best mAP50-95 {best}"):
            if df is not None and len(df):
                st.dataframe(
                    df[["epoch", "metrics/precision(B)", "metrics/recall(B)",
                        "metrics/mAP50(B)", "metrics/mAP50-95(B)"]].tail(5),
                    hide_index=True)
            st.caption(f"Folder: {run}")
