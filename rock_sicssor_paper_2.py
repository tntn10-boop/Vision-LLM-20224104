import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import random
import time

# 중간 점 기준으로 각도 계산하는 함수
def calculate_angle(p1, p2, p3):
    vector1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vector2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])

    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    cosine = np.dot(vector1, vector2) / (magnitude1 * magnitude2)
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")  # 모델 경로 지정하는 옵션
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=2)                   # 모델 경로와 최대 손 개수 지정
hand_detector = vision.HandLandmarker.create_from_options(options)                              # 해당 옵션으로 손 검출하는 객체 생성
connections = vision.HandLandmarksConnections.HAND_CONNECTIONS                                  # 각 landmark를 잇는 연결선 정보

finger_tips = (4, 8, 12, 16, 20)  # 손가락 끝 landmark의 index
angle_threshold = 160             # 손가락 펼쳐짐 여부 판단 각도 임계값

# 각 손가락의 각도를 계산할 landmark index
finger_angle_points1 = (
    (1, 2, 3),      # 엄지: 2번 중심
    (5, 6, 7),      # 검지: 6번 중심
    (9, 10, 11),    # 중지: 10번 중심
    (13, 14, 15),   # 약지: 14번 중심
    (17, 18, 19),   # 소지: 18번 중심
)
finger_angle_points2 = (
    (1, 2, 3),      # 엄지: 2번 중심
    (5, 6, 7),      # 검지: 6번 중심
    (9, 10, 11),    # 중지: 10번 중심
    (13, 14, 15),   # 약지: 14번 중심
    (17, 18, 19),   # 소지: 18번 중심
)

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)
messages = ["rock", "sicssor", "paper"]
message = random.choice(messages)
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
last_change = time.time()
while True:
    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    # 프레임 높이와 너비
    h, w = frame.shape[:2]

    # 이미지 좌우 반전 및 RGB로 색공간 변환 (전처리)
    frame = cv2.flip(frame, 0)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 프레임 내 손 탐지
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = hand_detector.detect(mp_image)

    # 좌우 반전된 화면을 기준으로 왼손과 오른손 정보 변경
    labels = ["Left" if handedness[0].category_name == "Right" else "Right" for handedness in result.handedness]
    labels1 = "Left" if "Left" in labels else ""
    labels2 = "Right" if "Right" in labels else ""
    # 감지된 모든 손에서 펼쳐진 손가락 개수 계산
    total_finger_count1 = 0
    total_finger_count2 = 0
    for hand in result.hand_landmarks:
        for point1_idx, point2_idx, point3_idx in finger_angle_points1:
            angle = calculate_angle(
                hand[point1_idx],
                hand[point2_idx],
                hand[point3_idx],
            )

            if angle >= angle_threshold:
                total_finger_count1 += 1
    for hand in result.hand_landmarks:
            for point4_idx, point5_idx, point6_idx in finger_angle_points2:
                angle = calculate_angle(
                    hand[point4_idx],
                    hand[point5_idx],
                    hand[point6_idx],
                )
    
                if angle >= angle_threshold:
                    total_finger_count2 += 1
                
    # 화면 좌측 상단에 손 개수와 펼친 손가락 개수 표시
    cv2.putText(frame, f"Hands: {len(result.hand_landmarks)}", (20,35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    if total_finger_count1 == 0:
       cv2.putText(frame, f"Hand: rock", (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    elif total_finger_count1 == 2:
        cv2.putText(frame, f"Hand: sicssor", (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    elif total_finger_count1 == 5:
        cv2.putText(frame, f"Hand: paper", (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    else:
        cv2.putText(frame, f"Hand: ", (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2) 
    if total_finger_count2 == 0:
           cv2.putText(frame, f"Hand: rock", (100,200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    elif total_finger_count2 == 2:
            cv2.putText(frame, f"Hand: sicssor", (100,200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    elif total_finger_count2 == 5:
            cv2.putText(frame, f"Hand: paper", (100,200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    else:
            cv2.putText(frame, f"Hand: ", (100,200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2) 
        
    if time.time() - last_change >=5:
            last_change = time.time()
            message = random.choice(messages)

    cv2.putText(frame, f"rival: {message}", (50,100), cv2.FONT_HERSHEY_SIMPLEX, 1,(0,255,0),2)

    if (total_finger_count1 == 0 and total_finger_count2 == 2) or (total_finger_count1 == 2 and total_finger_count2 == 5) or (total_finger_count1 == 5 and total_finger_count2 == 0):
        cv2.putText(frame, f"1 Wins", (50,150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2) 
    elif (total_finger_count1 == 0 and total_finger_count2 == 5) or (total_finger_count1 == 2 and total_finger_count2 == 0) or (total_finger_count1 == 5 and total_finger_count2 == 2):
        cv2.putText(frame, f"1 Lose", (50,150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2) 
    else:
        cv2.putText(frame, f"draw", (50,150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    # 화면 우측 상단에 왼손/오른손/양손 여부 표시
    handedness_text1 = " / ".join(labels1)
    text_size = cv2.getTextSize(handedness_text1, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
    text_x = w - text_size[0] - 20
    cv2.putText(frame, handedness_text1, (text_x, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    handedness_text2 = " / ".join(labels2)
    text_size = cv2.getTextSize(handedness_text2, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
    text_x = w - text_size[0] - 20
    cv2.putText(frame, handedness_text2, (text_x, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    
    # 탐지 결과의 각 손마다 선과 점 그리기
    for hand in result.hand_landmarks:
        h, w = frame.shape[:2]  # 프레임 높이와 너비
        points = [(int(p.x * w), int(p.y * h)) for p in hand]  # 프레임 높이와 너비 길이 기준 각 landmark 좌표

        # landmark를 연결하는 선 (skeleton) 그리기
        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], (0, 255, 0), 2)

        # 각 관절 (landmark)에 점 그리기 (손가락 끝은 빨간 점, 그 외에는 파란 점)
        for i, point in enumerate(points):
            color = (0, 0, 255) if i in finger_tips else (255, 0, 0)
            cv2.circle(frame, point, 6 if i in finger_tips else 4, color, -1)

    cv2.imshow("MediaPipe Hand Detection", frame)

hand_detector.close()
cap.release()
cv2.destroyAllWindows()
