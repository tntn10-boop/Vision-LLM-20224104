import cv2
import numpy as np
pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "appsink"
)

green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

def find_contours(frame):
    # 전처리
    blur = cv2.GaussianBlur(frame, (7, 7), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    # Color Segmentation
    mask = cv2.inRange(lab, green_lower, green_upper)
    # Morphological Operation
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contour_lst, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contour_lst


def circle_of(contour):
    # 최소 외접원 반지름 + 무게중심
    (x, y), radius = cv2.minEnclosingCircle(contour)
    M = cv2.moments(contour)
    if M["m00"] != 0:
        center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
    else:
        center = (int(x), int(y))
    return center, radius


cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    contour_lst = find_contours(frame)
    if len(contour_lst) > 0:
        contour = max(contour_lst, key=cv2.contourArea)
        center, radius = circle_of(contour)
        cv2.circle(frame, center, int(radius), (255,0,0), 3)
        cv2.circle(frame, center, 5, (255,0,0), -1)

    cv2.imshow("Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()