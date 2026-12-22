"""Detect page: upload a photo, a camera shot or a video and see the boxes."""

import io
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from PIL import Image as PILImage

from ui import badge, empty_state, hero, crumb, section
from utils import OUTPUT_DIR, find_weights


@st.cache_resource
def load_model(weights_path: str, mtime: float):
    from ultralytics import YOLO
    return YOLO(weights_path)


def _detect(model, image_bytes, conf, suffix=".jpg"):
    tmp = Path(tempfile.gettempdir()) / f"upload{suffix}"
    tmp.write_bytes(image_bytes)
    result = model.predict(source=str(tmp), conf=conf, verbose=False)[0]
    return result, result.plot()[:, :, ::-1]      # BGR -> RGB for display


def _result_panel(result, annotated, conf):
    boxes = result.boxes
    left, right = st.columns([5, 4], gap="large")

    with left:
        st.image(annotated, caption="Annotated result", width="stretch")
        buffer = io.BytesIO()
        PILImage.fromarray(annotated).save(buffer, format="PNG")
        st.download_button("Download annotated image", buffer.getvalue(),
                           file_name="prediction.png", mime="image/png")

    with right:
        if len(boxes) == 0:
            st.markdown(badge("No dog detected", "warn"), unsafe_allow_html=True)
            st.caption(f"I searched with confidence {conf:.2f}. Try a clearer photo, "
                       "a bigger dog, or lower the confidence in Settings.")
            return

        st.markdown(badge(f"{len(boxes)} dog(s) detected", "ok"), unsafe_allow_html=True)
        for box in boxes:
            name = result.names[int(box.cls)]
            confv = float(box.conf)
            x1, y1, x2, y2 = [round(v) for v in box.xyxy[0].tolist()]
            st.markdown(f"**{name}** · {confv:.0%} confidence")
            st.progress(confv)
            st.caption(f"box ({x1}, {y1}) → ({x2}, {y2})")

        st.dataframe(pd.DataFrame([{
            "Breed": result.names[int(b.cls)],
            "Confidence": f"{float(b.conf):.0%}",
            "Box": ", ".join(str(round(v)) for v in b.xyxy[0].tolist()),
        } for b in boxes]), hide_index=True)


def _process_video(model, video_bytes, conf):
    src = Path(tempfile.gettempdir()) / "upload_video.mp4"
    src.write_bytes(video_bytes)

    cap = cv2.VideoCapture(str(src))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    out_path = OUTPUT_DIR / "videos" / "annotated_upload.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                            fps, (width, height))

    progress = st.progress(0.0, text="Drawing boxes on each frame...")
    frame_no = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(model.predict(frame, conf=conf, verbose=False)[0].plot())
        frame_no += 1
        if total:
            progress.progress(min(frame_no / total, 1.0), text=f"Frame {frame_no}/{total}")
    cap.release()
    writer.release()
    progress.progress(1.0, text="Done")

    st.video(str(out_path))
    st.download_button("Download the annotated video", out_path.read_bytes(),
                       file_name="annotated_upload.mp4", mime="video/mp4")


def show_detection():
    hero("search", "Detect", "Give the model a photo of a dog - it draws the box and names the breed.")
    crumb("Detect")

    weights_list = find_weights()
    if not weights_list:
        empty_state("chip", "No trained model yet", "Open the Train page to train your first model.")
        return

    top1, top2 = st.columns([3, 2])
    weights = top1.selectbox("Model file", weights_list, format_func=lambda p: str(p))
    with top2, st.expander("Settings"):
        conf = st.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05,
                        help="Higher = only very sure detections. Lower = more boxes, more mistakes.")

    try:
        model = load_model(str(weights), weights.stat().st_mtime)
    except Exception as exc:
        st.error(f"Could not load the model: {exc}")
        return

    tab_photo, tab_camera, tab_video = st.tabs(["Photo", "Camera", "Video"])

    with tab_photo:
        uploaded = st.file_uploader("Drag and drop a dog photo", type=["jpg", "jpeg", "png"])
        if uploaded:
            preview, result_col = st.columns([5, 4], gap="large")
            with preview:
                st.image(uploaded.getvalue(), caption=uploaded.name, width="stretch")
            with result_col:
                st.markdown(badge("Photo ready", "info"), unsafe_allow_html=True)
                st.caption("Press the button to run YOLOv8s on this photo.")
                if st.button("Run detection", type="primary", key="run_photo"):
                    with st.spinner("Running YOLOv8s..."):
                        result, annotated = _detect(model, uploaded.getvalue(), conf)
                    st.session_state["photo_result"] = (result, annotated, conf)

            if "photo_result" in st.session_state:
                section("Result")
                _result_panel(*st.session_state["photo_result"])

    with tab_camera:
        photo = st.camera_input("Take a photo (needs a webcam)")
        if photo:
            with st.spinner("Running YOLOv8s..."):
                result, annotated = _detect(model, photo.getvalue(), conf)
            section("Result")
            _result_panel(result, annotated, conf)

    with tab_video:
        video = st.file_uploader("Choose a short video", type=["mp4", "avi", "mov"])
        if video:
            st.caption("Every frame is processed, so short clips work best.")
            if st.button("Process the video", type="primary"):
                _process_video(model, video.getvalue(), conf)
