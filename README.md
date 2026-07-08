# Plate Number Detection App

This project detects **car/motorbike license plates** from video using **YOLOv8-nano** for object detection and `fast_plate_ocr` for plate number recognition.  
Built with **Streamlit** for interactive web UI.

---

##  Features

- Detect license plates using custom YOLOv8n model
- Recognize text on plates using `fast_plate_ocr`
- Upload and process video (.mp4) via Streamlit UI
- Display detected plate numbers live

---

##  Project Structure
├── app.py # Streamlit main app
├── requirements.txt # All required packages
├── data/ # (optional) contains sample videos
├── runs/ # YOLOv8 training outputs
└── weights/
└── best.pt # Trained YOLOv8n weights
└── Video test

2. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # on Linux/macOS
venv\Scripts\activate     # on Windows

3. Install dependencies

pip install -r requirements.txt


streamlit run app.py

🎥 You can either:

1. **Upload a local video file (.mp4)**  
   → Simply select the file using the upload button.

**OR**

2. **Stream from a YouTube video**  
   → Use the `yt-dlp` tool to extract a direct streaming link:


yt-dlp -g -f best "https://www.youtube.com/watch?v=WxgtahHmhiw"
This command will return a direct .m3u8 video link, for example:

https://rr2---sn-8pxuuxa-i5ek.googlevideo.com/...
Copy and paste this link into the input box labeled "Link stream (.m3u8)" in the Streamlit app.

Make sure the YouTube video has high quality and is currently live or available.
Otherwise, the extracted link may not work properly or may expire.

## Démo

[![Voir la démo](assets/demo-thumbnail.png)](assets/demo_plate_number.mp4)