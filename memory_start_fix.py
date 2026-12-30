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

if len(sys.argv) > 1 and sys.argv[1] == "voice":
    # 6장 C-3. 음성 질문과 답변
    from llama_cpp import Llama


    MIC_DEVICE = "auto"
    AUDIO_FILE = "src/audio/input.wav"
    WHISPER_PATH = "whisper.cpp/build-cpu/bin/whisper-cli"
    WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
    RECORD_SECONDS = 5

    PIPER_PYTHON = ".piper_venv/bin/python"
    PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"
    OUTPUT_FILE = "src/audio/response.wav"


    # 6장 C-3, 질의응답.py. 함수 아래의 테스트 호출은 제외했다.
    # 6장 C-1의 arecord -l 결과에서 USB 녹음 장치 번호를 읽는다.
    def get_microphone():
        if MIC_DEVICE != "auto":
            return MIC_DEVICE
        result = subprocess.run(
            ["env", "LC_ALL=C", "arecord", "-l"], capture_output=True, text=True
        )
        devices = []
        for line in result.stdout.split("\n"):
            if line.startswith("card ") and ", device " in line and "USB" in line.upper():
                card = line.split(":")[0].split()[-1]
                device = line.split(", device ")[-1].split(":")[0]
                if card.isdigit() and device.isdigit():
                    devices.append(f"plughw:{card},{device}")
        if len(devices) == 1:
            return devices[0]
        # USB 장치를 하나로 특정하기 어려우면 시스템 기본 입력을 사용한다.
        return "default"


    def speech_to_text():
        device = get_microphone()
        command = ["arecord", "-D", device, "-f", "S16_LE", "-r", "16000",
                   "-c", "1", "-d", str(RECORD_SECONDS), AUDIO_FILE]
        # 기본 입력은 오디오 서버를 그대로 사용한다.
        if device != "default":
            command = ["pasuspender", "--"] + command

        print(f"[녹음] {device} / 지금 5초 동안 말하세요.", flush=True)
        subprocess.run(command, check=True)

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
        question = input("\n엔터 = 5초 녹음 / 직접 질문 입력 / mic = 장치 확인 / q = 종료 > ").strip()
        if question == "q":
            break
        if question == "mic":
            try:
                subprocess.run(["arecord", "-l"])
                print("현재 설정:", get_microphone())
                print("예: card 3, device 0 이면 mic 3,0 입력. 기본 입력은 mic default, 자동은 mic auto")
            except OSError as error:
                print("[장치 확인 실패]", error)
            continue
        if question.startswith("mic "):
            setting = question[4:].strip()
            numbers = setting.split(",")
            if setting in ["default", "auto"]:
                MIC_DEVICE = setting
            elif len(numbers) == 2 and numbers[0].isdigit() and numbers[1].isdigit():
                MIC_DEVICE = "plughw:" + setting
            else:
                print("mic 3,0 처럼 입력하세요.")
                continue
            print("이번 실행의 마이크 설정:", MIC_DEVICE)
            continue

        if question == "":
            # 3장 try / except 응용. 녹음 실패 시 이전 녹음 파일을 읽지 않고 질문으로 돌아간다.
            try:
                os.makedirs("src/audio", exist_ok=True)
                question = speech_to_text()
            except subprocess.CalledProcessError as error:
                if error.cmd[0] == WHISPER_PATH:
                    print("[Whisper 실패]", (error.stderr or str(error))[-500:])
                else:
                    print("[녹음 실패]", error)
                    print("mic 로 장치를 확인하거나 mic default 입력 후 다시 엔터를 누르세요.")
                continue
            except OSError as error:
                print("[음성 입력 실패]", error)
                print("터미널에서 질문을 글자로 입력할 수 있습니다.")
                continue
            print("[Whisper]", question)

        if question == "" or question in ["끝", "끝.", "감사합니다", "감사합니다."]:
            print("질문을 인식하지 못했습니다. 다시 엔터를 누르세요.")
            continue

        name = find_object(question)
        answer = location_answer(name)
        print("[답변]", answer)
        try:
            os.makedirs("src/audio", exist_ok=True)
            text_to_speech(answer)
        except (OSError, subprocess.CalledProcessError) as error:
            print("[음성 출력 실패]", error)
            print("위의 [답변]을 확인하세요. 다음 질문을 입력할 수 있습니다.")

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
