import streamlit as st
import os
import tempfile
import cv2
import re
import time
from collections import defaultdict, Counter
from ultralytics import YOLO
from fast_plate_ocr import LicensePlateRecognizer

st.set_page_config(page_title="PLATE NUMBER", layout="centered")
st.title("Detect plate number by YOLO + OCR")

source_type = st.radio("Source", ["Upload video (.mp4)", "Link stream (.m3u8)"])

video_path = None
uploaded_file = None
stream_link = None

if source_type == "Upload video (.mp4)":
    uploaded_file = st.file_uploader("Select video", type=["mp4"])
    if uploaded_file:
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp_file.write(uploaded_file.read())
        video_path = temp_file.name
        st.success(f" Uploaded video: {video_path}")

elif source_type == "Link stream (.m3u8)":
    stream_link = st.text_input("Paste .m3u8 stream link here")
    if stream_link.strip() != "":
        video_path = stream_link
        st.success(f" Succes")

plate_output = st.empty()
frame_placeholder = st.empty()
detected_plates_display = []

if video_path:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error(" Cannot open video source. Please check the file or link.")
    else:
        model = YOLO("/home/tuanh/projet/projet/plate_number/runs/detect/train_yolo_nano/weights/best.pt")
        model_text = LicensePlateRecognizer("cct-xs-v1-global-model")

        ocr_buffer = defaultdict(list)
        confirmed_plates = {}
        confirmed_plates_values = set()
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            results = model.track(source=frame, persist=True)

            for r in results:
                if r.boxes.id is None:
                    continue

                boxes = r.boxes.xyxy.cpu().numpy()
                ids = r.boxes.id.cpu().numpy()

                for box, track_id in zip(boxes, ids):
                    x1, y1, x2, y2 = map(int, box)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    if track_id in confirmed_plates:
                        final_plate = confirmed_plates[track_id]
                        cv2.putText(frame, final_plate, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (190, 255, 255), 2)
                        continue

                    crop = frame[y1:y2, x1:x2]
                    plate_text = model_text.run(crop)

                    if plate_text:
                        text = plate_text[0]
                        clean_text = re.sub(r'[^A-Z0-9]', '', text)
                        ocr_buffer[track_id].append(clean_text)

                        if len(ocr_buffer[track_id]) >= 7:
                            most_common, count = Counter(ocr_buffer[track_id]).most_common(1)[0]
                            if count >= 4 and most_common not in confirmed_plates_values:
                                confirmed_plates[track_id] = most_common
                                confirmed_plates_values.add(most_common)
                                detected_plates_display.append(most_common)

                                PLATES_PER_ROW = 3
                                rows = [
                                    " &nbsp;&nbsp; ".join(
                                        [f"<span style='color:green;font-weight:bold'>{p}</span>" for p in detected_plates_display[i:i+PLATES_PER_ROW]]
                                    )
                                    for i in range(0, len(detected_plates_display), PLATES_PER_ROW)
                                ]

                                plate_output.markdown(
                                    "### Plate number:<br>" + "<br>".join(rows),
                                    unsafe_allow_html=True
                                )

            resized = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb, caption=f"Processing frame {frame_count}", channels="RGB")

        cap.release()
