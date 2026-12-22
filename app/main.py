"""
Dog Breed Detector - Streamlit app (CSC 126 Final Project)

Run from the project root:
    python -m streamlit run app/main.py
"""

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from dashboard import show_dashboard          # noqa: E402
from dataset_manager import show_dataset      # noqa: E402
from detection import show_detection          # noqa: E402
from evaluation import show_evaluation        # noqa: E402
from training import show_training            # noqa: E402
from ui import CSS, svg                       # noqa: E402
from utils import (find_weights, list_runs, load_dataset_config,  # noqa: E402
                   split_counts)

st.set_page_config(
    page_title="Dog Breed Detector - CSC 126",
    page_icon="🐶",
    layout="wide",
)
st.markdown(CSS, unsafe_allow_html=True)

PAGES = {
    "Home": show_dashboard,
    "Detect": show_detection,
    "Dataset": show_dataset,
    "Train": show_training,
    "Evaluate": show_evaluation,
}

if "nav" not in st.session_state:
    st.session_state["nav"] = "Home"

with st.sidebar:
    st.markdown(
        f'<div class="side-brand"><div class="logo">{svg("paw")}</div>'
        f'<div><h3>Dog Breed Detector</h3><p>CSC 126 · Final Project</p></div></div>',
        unsafe_allow_html=True)
    st.caption("Ariel Salubre · FNHX1\nInstructor: Lyndon Obenza")
    st.divider()
    page = st.radio("Navigation", list(PAGES), key="nav", label_visibility="collapsed")
    st.divider()

    cfg, names = load_dataset_config()
    counts = split_counts()
    weights = find_weights()
    runs = list_runs()
    total = sum(c[0] for c in counts.values()) if counts else 0
    st.markdown(
        f'<div class="side-info">'
        f'<b>Dataset</b> · {total} photos · {len(names)} breeds<br>'
        f'<b>Model</b> · YOLOv8s {"· trained" if weights else "· not trained"}<br>'
        f'<b>Runs</b> · {len(runs)}<br><br>'
        f'Roboflow Universe · CC BY 4.0</div>',
        unsafe_allow_html=True)

PAGES[page]()
