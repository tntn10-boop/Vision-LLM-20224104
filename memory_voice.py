# 최종 프로젝트 2. 물건 위치를 질문하고 음성으로 듣기
# 6장 A-7처럼 카메라와 별도 터미널에서 실행한다.
import json
import os
import time
import subprocess
from llama_cpp import Llama


MIC_DEVICE = "plughw:2,0"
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
            "pasuspender", "--",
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
    question = input("\n엔터 = 5초 녹음 / 직접 질문 입력 / q = 종료 > ").strip()
    if question == "q":
        break

    if question == "":
        print("지금 말하세요.")
        question = speech_to_text()
        print("[Whisper]", question)

    if question == "" or question in ["끝", "끝.", "감사합니다", "감사합니다."]:
        print("질문을 인식하지 못했습니다. 다시 엔터를 누르세요.")
        continue

    name = find_object(question)
    answer = location_answer(name)
    print("[답변]", answer)
    text_to_speech(answer)
