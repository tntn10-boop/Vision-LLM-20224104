# 최종 프로젝트 1. 물건의 마지막 위치 기억하기
# YOLO_TensorRT.py와 같은 폴더에서 실행. 카메라 창에서 q를 누르면 종료.
import json
import os
from ultralytics import YOLO
import cv2
import time


model = YOLO("src/models/YOLO/yolo11n_int8.engine")

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=60/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

if not cap.isOpened():
    print("카메라를 열 수 없습니다.")
    exit()

# 1장 딕셔너리 응용. 왼쪽은 YOLO가 알려주는 이름, 오른쪽은 음성으로 쓸 이름.
names = {
    "cell phone": "휴대폰", "laptop": "노트북", "mouse": "마우스",
    "keyboard": "키보드", "remote": "리모컨", "book": "책",
    "cup": "컵", "bottle": "물병", "backpack": "가방", "umbrella": "우산"
}

# 화면을 세로 3줄, 가로 3칸으로 나눈다. 위치[행][열] 순서.
positions = [
    ["왼쪽 위", "가운데 위", "오른쪽 위"],
    ["왼쪽 가운데", "정중앙", "오른쪽 가운데"],
    ["왼쪽 아래", "가운데 아래", "오른쪽 아래"]
]

# 6장 A-3, A-4, A-7. 이전 실행에서 마지막으로 본 위치를 먼저 읽는다.
JSON_PATH = "object_memory.json"
TEMP_JSON_PATH = "object_memory_tmp.json"
memory = {}
if os.path.exists(JSON_PATH):
    with open(JSON_PATH, "r", encoding="utf-8") as file:
        memory = json.load(file)["memory"]


def save_memory(camera_on, current):
    data = {"camera_on": camera_on, "current": current, "memory": memory}
    # 6장 A-7. 다른 프로그램이 작성 중인 파일을 읽지 않게 한다.
    with open(TEMP_JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)
    os.replace(TEMP_JSON_PATH, JSON_PATH)


last_save = 0
previous = {}
print("카메라 창에서 q를 누르면 종료합니다.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("카메라 영상을 읽을 수 없습니다.")
        break

    # object_tracking.py의 time.time()으로 촬영 시각 기록
    now = time.time()
    height, width = frame.shape[:2]
    results = model.predict(source=frame, conf=0.25, iou=0.5, verbose=False)
    result = results[0]

    # 6장 A-2. 이번 화면에 보이는 물건만 모은다.
    current = {}
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        label = result.names[class_id]
        if label not in names:
            continue

        name = names[label]
        x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

        # 응용 1. 사각형 중심을 구한 뒤 3칸 중 몇 번째인지 계산한다.
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        col = int(center_x * 3 / width)
        row = int(center_y * 3 / height)
        if 0 <= row < 3 and 0 <= col < 3:
            if name not in current:
                current[name] = []
            current[name].append(positions[row][col])

    # 응용 2. 보인 물건만 갱신한다. 안 보이는 물건은 이전 기록이 남는다.
    for name, places in current.items():
        memory[name] = {"places": places, "last_seen": now}

    # 위치가 바뀌거나 물건이 나타나거나 사라지면 바로 저장한다.
    # 변화가 없어도 1초마다 마지막으로 본 시간을 갱신한다.
    if current != previous or now - last_save >= 1:
        save_memory(True, current)
        last_save = now
    previous = current

    # 2장 cv2.line 응용. 물건 인식이 끝난 화면에 구분선을 그린다.
    output_frame = result.plot()
    for i in [1, 2]:
        x = width * i // 3
        y = height * i // 3
        cv2.line(output_frame, (x, 0), (x, height), (0, 255, 255), 1)
        cv2.line(output_frame, (0, y), (width, y), (0, 255, 255), 1)
    cv2.imshow("Object Memory", output_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

save_memory(False, {})
cap.release()
cv2.destroyAllWindows()
