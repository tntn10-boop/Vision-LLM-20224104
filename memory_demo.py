# 기존 Gemma.py 옆에 저장하고 VS Code에서 이 파일만 ▶ 실행하세요.
# 첫 화면이 뜨면 음성 비서도 켜집니다. 터미널에서 q + 엔터로 둘 다 종료합니다.
import os
import sys
import json
import time
import subprocess

# VS Code에서 다른 폴더를 열고 실행해도 이 파일 옆의 실습 모델을 찾는다.
os.chdir(os.path.dirname(os.path.abspath(__file__)))
if os.path.isfile(".venv/bin/python") and not os.path.samefile(sys.prefix, ".venv"):
    os.execv(".venv/bin/python", [".venv/bin/python", os.path.abspath(__file__)] + sys.argv[1:])


status_path = "src/audio/.memory_status"
os.makedirs("src/audio", exist_ok=True)
def state(text):
    with open(status_path + ".tmp", "w") as f:
        f.write(text)
    os.replace(status_path + ".tmp", status_path)

if len(sys.argv) > 1 and sys.argv[1] == "voice":
    # 6장 C-3. 음성 질문과 답변
    from llama_cpp import Llama


    MIC_DEVICE = "default"
    AUDIO_FILE = "src/audio/input.wav"
    WHISPER_PATH = "whisper.cpp/build-cpu/bin/whisper-cli"
    WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
    RECORD_SECONDS = 5

    PIPER_PYTHON = ".piper_venv/bin/python"
    PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"
    OUTPUT_FILE = "src/audio/response.wav"


    # 6장 C-3, 질의응답.py. 함수 아래의 테스트 호출은 제외했다.
    def speech_to_text():
        subprocess.run(
            [
                "arecord",
                "-D", MIC_DEVICE,
                "-f", "S16_LE",
                "-r", "16000",
                "-c", "1",
                "-d", str(RECORD_SECONDS),
                AUDIO_FILE,
            ],
            check=True,
        )

        state("Listening")
        result = subprocess.run(
            [
                WHISPER_PATH,
                "-m", WHISPER_MODEL,
                "-f", AUDIO_FILE,
                "-l", "ko",
                "--no-timestamps",
            ],
            text=True,
            capture_output=True,
            check=True,
        )

        return result.stdout.strip()


    def text_to_speech(text):
        subprocess.run(
            [
                PIPER_PYTHON,
                "-m",
                "piper",
                "-m",
                PIPER_MODEL,
                "-f",
                OUTPUT_FILE,
                "--",
                text,
            ],
            check=True,
        )

        subprocess.run(
            [
                "aplay",
                OUTPUT_FILE,
            ],
            check=True,
        )


    # Gemma.py에서 모델을 불러오는 부분. 질문할 때마다 다시 불러오지 않는다.
    MODEL_PATH = "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
    CONTEXT_WINDOW = 2048
    MAX_TOKENS = 16


    llm = Llama(
        model_path=MODEL_PATH,
        n_gpu_layers=-1,
        n_ctx=CONTEXT_WINDOW,
        n_batch=32,
        n_ubatch=32,
        verbose=False,
    )


    JSON_PATH = "object_memory.json"
    names = ["휴대폰", "노트북", "마우스", "키보드", "리모컨", "책", "컵", "물병", "가방", "우산"]


    # Gemma.py의 대화 코드를 응용해 질문에서 찾고 싶은 물건을 고른다.
    def find_object(question):
        # 6장 A-4, A-5. YOLO 기록을 짧은 문장으로 바꿔 질문과 함께 보낸다.
        vision_text = ""
        if os.path.exists(JSON_PATH):
            with open(JSON_PATH, "r", encoding="utf-8") as file:
                data = json.load(file)
            for name, record in data["memory"].items():
                vision_text += f"{name}: {', '.join(record['places'])}. "

        prompt = (
            f"카메라가 마지막으로 본 위치: {vision_text}\n"
            f"물건 목록: {', '.join(names)}\n"
            "질문에서 찾는 물건 이름 하나만 목록에 적힌 대로 출력해. "
            "핸드폰, 스마트폰, 폰은 휴대폰이야. 백팩은 가방이야. "
            "목록에 없거나 질문이 불분명하면 없음이라고 출력해.\n"
            f"질문: {question}"
        )
        messages = [{"role": "user", "content": prompt}]
        response = llm.create_chat_completion(messages=messages, max_tokens=MAX_TOKENS)
        result = response["choices"][0]["message"]["content"].strip()
        print("[Gemma]", result)

        if result in names:
            return result

        # 답이 한 단어 형식이 아니면 질문 속 물건 이름을 직접 확인한다.
        if "핸드폰" in question or "스마트폰" in question:
            return "휴대폰"
        for name in names:
            if name == "책" and ("책상" in question or "책가방" in question):
                continue
            if name in question:
                return name
        return ""


    # 6장 A-4의 detections_to_text 응용. 질문을 처리한 뒤 최신 파일을 읽는다.
    def location_answer(name):
        if name == "":
            return "찾을 물건 이름을 하나만 다시 말해 주세요."
        if not os.path.exists(JSON_PATH):
            return "아직 카메라 기록이 없습니다. 카메라를 먼저 실행해 주세요."

        with open(JSON_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

        memory = data["memory"]
        if name not in memory:
            return f"{name}. 아직 발견한 기록이 없어요."

        record = memory[name]
        places = ", ".join(record["places"])
        seconds = int(time.time() - record["last_seen"])

        # 마지막 탐지가 오래됐거나 카메라가 꺼졌으면 과거 기록으로 답한다.
        if data["camera_on"] and name in data["current"] and 0 <= seconds < 2:
            return f"{name}. 지금 화면 {places}에 보여요."

        if seconds < 0:
            return f"{name}. 마지막으로 본 위치는 화면 {places}예요."
        if seconds < 2:
            when = "방금"
        elif seconds < 60:
            when = f"{seconds}초 전"
        elif seconds < 3600:
            when = f"{seconds // 60}분 전"
        elif seconds < 86400:
            when = f"{seconds // 3600}시간 전"
        else:
            when = f"{seconds // 86400}일 전"

        return f"{name}. {when} 화면 {places}에서 마지막으로 봤어요."


    print("찾을 수 있는 물건:", ", ".join(names))
    while True:
        state("Ready")
        question = input("\n엔터 = 5초 녹음 / 직접 질문 입력 / q = 종료 > ").strip()
        if question == "q":
            break

        if question == "":
            print("지금 말하세요.")
            try:
                state("Recording")
                question = speech_to_text()
            except (OSError, subprocess.CalledProcessError) as e:
                print("음성 입력 실패", e)
                continue
            print("[Whisper]", question)

        if question == "" or question in ["끝", "끝.", "감사합니다", "감사합니다."]:
            print("질문을 인식하지 못했습니다. 다시 엔터를 누르세요.")
            continue

        state("Thinking")
        name = find_object(question)
        answer = location_answer(name)
        print("[답변]", answer)
        try:
            state("Speaking")
            text_to_speech(answer)
        except (OSError, subprocess.CalledProcessError) as e:
            print("음성 출력 실패", e)

else:
    # 6장 A-7. 카메라와 기록 저장
    from ultralytics import YOLO
    import cv2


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
    streak = {}
    state("Loading")
    print("카메라 준비 중...", flush=True)
    assistant = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("카메라 영상을 읽을 수 없습니다.")
                break

            # object_tracking.py의 time.time()으로 촬영 시각 기록
            now = time.time()
            height, width = frame.shape[:2]

            # 5프레임 연속으로 같은 칸에서 확인한 물건만 표시
            result = model.predict(source=frame, conf=0.65, iou=0.5, verbose=False)[0]
            current, counts, seen = {}, {}, []
            for box in result.boxes:
                label = result.names[int(box.cls[0].item())]
                if label not in names:
                    continue
                x1,y1,x2,y2 = box.xyxy[0].cpu().tolist()
                x,y = (x1+x2)/2, (y1+y2)/2
                row,col = int(3*y/height), int(3*x/width)
                if not (0 <= row < 3 and 0 <= col < 3):
                    continue
                name = names[label]
                key = (name,row,col)
                counts[key] = streak.get(key,0) + 1
                if counts[key] >= 5:
                    seen.append((name,x,y,positions[row][col]))
                    cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),(90,220,90),2)
                    cv2.putText(frame,label,(int(x1),max(22,int(y1)-6)),0,0.6,(90,220,90),2)
            streak = counts

            # 가까운 물건을 기준으로 방향 설명
            for name,x,y,place in seen:
                best, hint = (width/3)**2, ""
                for other,u,v,_ in seen:
                    dx,dy = x-u,y-v
                    dist = dx*dx + dy*dy
                    if other == name or dist >= best or dist < 30**2:
                        continue
                    best = dist
                    if abs(dx) >= abs(dy):
                        side = "오른쪽" if dx > 0 else "왼쪽"
                    else:
                        side = "아래쪽" if dy > 0 else "위쪽"
                    hint = ", " + other + " " + side
                if name not in current:
                    current[name] = []
                current[name].append(place + hint)
            for name, places in current.items():
                memory[name] = {"places": places, "last_seen": now}

            # 위치가 바뀌거나 물건이 나타나거나 사라지면 바로 저장한다.
            # 변화가 없어도 1초마다 마지막으로 본 시간을 갱신한다.
            if current != previous or now - last_save >= 1:
                save_memory(True, current)
                last_save = now
            previous = current


            with open(status_path) as f:
                status = f.read()
            cv2.rectangle(frame,(10,10),(190,48),(30,30,30),-1)
            cv2.putText(frame,status,(20,37),0,0.7,(255,255,255),2)
            cv2.imshow("Object Memory", frame)
            # 첫 화면이 뜨면 이 파일의 음성 부분을 같은 터미널에서 한 번만 실행한다.
            # 6장 subprocess.run은 완료를 기다린다. 여기서는 동시에 실행하려고 Popen을 쓴다.
            if assistant is None:
                print("카메라 연결 완료. Gemma 로딩 중...", flush=True)
                assistant = subprocess.Popen([sys.executable, __file__, "voice"])
            if assistant.poll() is not None:  # 터미널에서 q를 입력하면 음성 프로그램이 종료됨
                break
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if assistant is not None and assistant.poll() is None:
            assistant.terminate()
            try:
                assistant.wait(timeout=5)
            except subprocess.TimeoutExpired:
                assistant.kill()
                assistant.wait()
        save_memory(False, {})
        print("카메라와 음성 비서를 종료했습니다.")
