import cv2

url = "rtsp://service:Camera-2026@192.168.1.10/rtsp_tunnel"

cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

print("OpenCV:", cv2.__version__)
print("Opened:", cap.isOpened())

ret, frame = cap.read()
print("Read:", ret)

if ret:
    print("Frame shape:", frame.shape)

cap.release()