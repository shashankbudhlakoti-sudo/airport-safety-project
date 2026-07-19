"""
RTSP stream ka REAL error dekhne ke liye — backend jis machine pe chalta hai wahin run karo.
Requires: pip install opencv-python
"""

import os
import time

# Verbose FFmpeg logging enable karo (real error dikhega)
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "32"  # debug level
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|stimeout;15000000|max_delay;15000000"
)

import cv2

RTSP_URL = "rtsp://service:Camera-2026@192.168.0.2/rtsp_tunnel"

print(f"Connecting to: {RTSP_URL}")
print("-" * 60)

start = time.time()
cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

print(f"isOpened(): {cap.isOpened()}  (took {time.time() - start:.2f}s)")

if cap.isOpened():
    ret, frame = cap.read()
    print(f"Frame read: {ret}")
    if ret:
        print(f"Frame shape: {frame.shape}")
else:
    print("Stream open FAILED — real FFmpeg error should be printed ABOVE this line (stderr).")

cap.release()