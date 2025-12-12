import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import tempfile
import time

from services.detection_pipeline import HelmetDetectionPipeline
from services.audio_service import play_success_sound

st.set_page_config(layout = "wide")

MODEL_PATH = "models/best.pt"
SUCCESS_SOUND_PATH = "assets/alert.mp3"

@st.cache_resource
def load_detection_pipeline():
    return HelmetDetectionPipeline(MODEL_PATH)

try:
    pipeline = load_detection_pipeline()
except Exception as e:
    st.error(f"Error initializing detection pipeline. Check if {MODEL_PATH} exists {e}")
    st.stop()

# streamlit UI setup
st.title("🚧 Helmet Detection & Safety Verification System")

st.sidebar.title("Input Source")
options = ["Image File", "Video File", "Live Camera"]
source_type = st.sidebar.selectbox("Select Input Source", options)

result_col, status_col = st.columns([3,1])
status_col.markdown("### Status")

# for Image file processing:
if source_type == "Image File":
    uploaded_file = st.sidebar.file_uploader(
        "Upload an image (JPG, PNG)", type = ["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype = np.uint8)
        original_image = cv2.imdecode(file_bytes, 1)

        with st.spinner("Analyzing image..."):
            annotated_image_bgr, detected_classes = pipeline.detect(original_image.copy())

            annotated_image_rgb = cv2.cvtColor(annotated_image_bgr, cv2.COLOR_BGR2RGB)

            result_col.image(annotated_image_rgb, caption = "Annotated Image", use_container_width = True)

            if "helmet" in detected_classes:
                status_col.success("HELMET DETECTED!")
                play_success_sound(SUCCESS_SOUND_PATH)
            else:
                status_col.warning("NO HELMET DETECTED.")


# for Video file processing:
elif source_type == "Video File":
    uploaded_video = st.sidebar.file_uploader(
        "Upload a video file (MP4, MOV, AVI)", type = ["mp4", "mov", "avi"]
    )

    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete = False)
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)

        st_frame = result_col.empty()
        st_status = status_col.empty()

        fps = cap.get(cv2.CAP_PROP_FPS)
        try:
            fps = float(fps)
        except:
            fps = 0

        delay = int(1000/ fps) if fps and fps > 0 else 33

        st_status.info("Starting video analysis...")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            annotated_frame_bgr, detected_classes = pipeline.detect(frame.copy())

            annotated_frame_rgb = cv2.cvtColor(annotated_frame_bgr, cv2.COLOR_BGR2RGB)

            st_frame.image(annotated_frame_rgb, caption = "Processed Video Frame", channels = "RGB", use_container_width = True)

            if "helmet" in detected_classes:
                st_status.success("HELMET DETECTED!")
                play_success_sound(SUCCESS_SOUND_PATH)
            else:
                st_status.info("Scanning...")

            time.sleep(delay/1000)

        cap.release()
        st_status.success("Video analysis complete.")
        os.unlink(tfile.name)


# for Live-Camera processing:
elif source_type == "Live Camera":
    st.warning("Ensure no other application is using your webcam.")

    run_camera = st.sidebar.checkbox("Run Live Detection", key = "run_cam_start")
    stop_live = st.sidebar.checkbox("Stop Live Detection", key = "stop_live_cam")

    if run_camera and not stop_live:

        st_frame = result_col.empty()
        st_status = status_col.empty()

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st_status.error("Could not open webcam.")
            cap.release()
        else:
            while True:
                stop_live = st.session_state.stop_live_cam

                if stop_live:
                    break

                ret, frame = cap.read()
                if not ret:
                    st_status.error("Failed to grab frame.")
                    break

                annotated_frame_bgr, detected_classes = pipeline.detect(frame.copy())
                annotated_frame_rgb = cv2.cvtColor(annotated_frame_bgr, cv2.COLOR_BGR2RGB)

                st_frame.image(annotated_frame_rgb, caption = "Live Camera Feed", channels = "RGB", use_container_width = True)

                if "helmet" in detected_classes:
                    st_status.success("HELMET DETECTED!")
                    play_success_sound(SUCCESS_SOUND_PATH)
                else:
                    st_status.info("Live Scanning...")

                time.sleep(0.01)

        cap.release()
        st_status.success("Live Detection stopped!")
        st.session_state.stop_live_cam = False
        st.experimental_rerun()
        



