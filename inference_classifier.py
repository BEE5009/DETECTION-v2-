import pickle
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mediapipe as mp
import threading
import io
from pygame import mixer
from labels import resolve_label_name

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    gTTS = None
    GTTS_AVAILABLE = False
    print("Warning: gtts not installed; voice output disabled. Install with: pip install gTTS")

USE_BLINK_TRIGGER = False
VALID_THAI_LABELS = {
    'ก','ข','ค','ฆ','ง','จ','ฉ','ช','ซ','ฌ','ญ','ฎ','ฏ','ฐ','ฑ','ฒ','ณ','ด','ต','ถ','ท','ธ','น','บ','ป','ผ','ฝ','พ','ฟ','ภ','ม','ย','ร','ล','ว','ศ','ษ','ส','ห','ฬ','อ','ฮ',
    'สระอะ','สระอา','สระอำ','สระอุ','สระอู','สระแอ','สระเอ'
}

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'model.p'

# เริ่มต้นระบบเสียง (เรียกใช้งานครั้งเดียว)
mixer.init()

# ตั้งค่าฟอนต์ภาษาไทยสำหรับแสดงบนหน้าจอ
THAI_FONT_PATHS = [
    r'C:\Windows\Fonts\THSarabun.ttf',
    r'C:\Windows\Fonts\THSarabun New.ttf',
    r'C:\Windows\Fonts\LeelawUI.ttf',
    r'C:\Windows\Fonts\tahoma.ttf',
]

def get_thai_font():
    for font_path in THAI_FONT_PATHS:
        if Path(font_path).exists(): return font_path
    return None

THAI_FONT = get_thai_font()

def draw_thai_text(frame, text, position, size=32, color=(0, 255, 0)):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    draw = ImageDraw.Draw(pil_image)
    font = ImageFont.truetype(THAI_FONT, size) if THAI_FONT else ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

# --- 1. ตั้งค่า MediaPipe สำหรับตรวจจับมือ ---
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
EYE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def create_hand_landmarker():
    model_path = BASE_DIR / 'hand_landmarker.task'
    if not model_path.exists():
        print(f"Warning: hand_landmarker.task not found at {model_path}. Hand landmark detection disabled.")
        return None

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options, running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=2
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)

HAND_LANDMARKER = create_hand_landmarker()

def extract_image_features(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (32, 32))
    return np.asarray(gray, dtype=float).reshape(-1) / 255.0


def extract_hand_features(frame):
    features = np.zeros(126, dtype=float)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    try:
        result = HAND_LANDMARKER.detect(image)
        if result and result.hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(result.hand_landmarks[:2]):
                start_offset = hand_idx * 63
                for lm_idx, landmark in enumerate(hand_landmarks):
                    features[start_offset + (lm_idx * 3)] = landmark.x
                    features[start_offset + (lm_idx * 3) + 1] = landmark.y
                    features[start_offset + (lm_idx * 3) + 2] = landmark.z
    except Exception:
        pass
    return features


def is_hand_present(frame):
    if HAND_LANDMARKER is None:
        return False

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    try:
        result = HAND_LANDMARKER.detect(image)
        return bool(result and result.hand_landmarks)
    except Exception:
        return False


def check_eyes_closed(frame):
    """ฟังก์ชันตรวจจับว่าผู้ใช้หลับตาอยู่หรือไม่ โดยใช้ Haar cascade ตรวจตาในใบหน้า"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
    if len(faces) == 0:
        return False

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        eyes = EYE_CASCADE.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(eyes) >= 2:
            return False
        return True
    return False

# --- 2. ฟังก์ชันบอทประมวลผลและเทรนเสียงอ่านสด (Dynamic TTS) ---
def speak_word_worker(text_to_speak):
    if not text_to_speak.strip():
        return
    if not GTTS_AVAILABLE:
        print("Warning: gtts not installed; cannot play voice output.")
        return
    try:
        # บอทจะทำการเรียนรู้และแปลงตัวหนังสือภาษาไทยเป็นไฟล์เสียงทันที
        tts = gTTS(text=text_to_speak, lang='th')
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        
        # เล่นเสียงออกลำโพง
        mixer.music.load(fp, 'mp3')
        mixer.music.play()
    except Exception as e:
        print(f"เกิดข้อผิดพลาดในการเล่นเสียง: {e}")

def main():
    global USE_BLINK_TRIGGER

    if not MODEL_PATH.exists():
        print("ไม่พบไฟล์โมเดล กรุณารัน train_classifier.py ก่อน")
        return

    with MODEL_PATH.open('rb') as f:
        model = pickle.load(f)['model']

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if sys.platform.startswith('win') else cv2.VideoCapture(0)
    
    # ตัวแปรระบบควบคุมการพิมพ์
    current_word = ""          # คำศัพท์ที่กำลังผสมอยู่ เช่น "ก็"
    predicted_character = ""   # ตัวอักษรปัจจุบันที่มือทำท่าอยู่
    eyes_were_closed = False   # สถานะเฟรมก่อนหน้าเพื่อทำระบบ Debounce (กันตัวอักษรเด้งซ้ำ)
    
    print("=== ระบบเขียนคำด้วยภาษามือ + สั่งบันทึกด้วยการกระพริบตา ===")
    print("1. ทำท่าภาษามือให้ระบบตรวจจับ")
    print("2. กด [Y] เพื่อเปิด/ปิดโหมด blink capture")
    print("3. เมื่อมือขึ้นและตัวอักษรแสดงผล ให้กระพริบตา 1 ครั้งเพื่อบันทึกตัวอักษร")
    print("4. กดปุ่ม [R] บนคีย์บอร์ด เพื่อสั่งให้ AI อ่านคำนั้นออกมา")
    print("5. กดปุ่ม [T] เพื่อลบตัวอักษรตัวสุดท้าย")
    print("6. กดปุ่ม [Q] เพื่อออกจากโปรแกรม")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)

        hand_present = is_hand_present(frame)
        predicted_character = ""
        if hand_present:
            features = extract_image_features(frame)
            pred = model.predict([features])
            predicted_character = str(pred[0])
            if predicted_character not in VALID_THAI_LABELS:
                predicted_character = ""

        # ตรวจจับการหลับตาเมื่อเปิดใช้งาน
        is_closed = check_eyes_closed(frame) if USE_BLINK_TRIGGER else False
        
        # กลไกบันทึกอักษรเมื่อมีมือและกระพริบตาหนึ่งครั้ง
        if USE_BLINK_TRIGGER:
            if not hand_present:
                eyes_were_closed = False
            elif is_closed:
                eyes_were_closed = True
            elif eyes_were_closed and predicted_character:
                current_word += predicted_character
                print(f"บันทึกอักษร: {predicted_character} -> คำปัจจุบันคือ: {current_word}")
                eyes_were_closed = False

        # --- ส่วนแสดงผลบนหน้าจอกล้อง ---
        # แสดงตัวอักษรที่กำลังทำท่าอยู่ปัจจุบัน
        text_live = f"ท่าทางปัจจุบัน: {predicted_character if predicted_character else 'รอท่าทาง...'}"
        frame = draw_thai_text(frame, text_live, (20, 30), size=28, color=(255, 255, 0))
        
        # แสดงสถานะการตรวจจับมือและการจับ blink
        hand_text = "ตรวจจับมือ: พร้อม" if hand_present else "ตรวจจับมือ: รอมือ"
        frame = draw_thai_text(frame, hand_text, (20, 70), size=22, color=(0, 255, 0) if hand_present else (0, 255, 255))

        blink_status = "Blink Capture: ON" if USE_BLINK_TRIGGER else "Blink Capture: OFF"
        blink_color = (0, 255, 0) if USE_BLINK_TRIGGER else (0, 255, 255)
        frame = draw_thai_text(frame, blink_status, (20, 105), size=20, color=blink_color)
        if USE_BLINK_TRIGGER:
            frame = draw_thai_text(frame, "กด Y แล้วกระพริบตา 1 ครั้งเพื่อเพิ่มตัวอักษร", (20, 130), size=20, color=(255, 255, 0))
        else:
            frame = draw_thai_text(frame, "กด Y เพื่อเปิดโหมด blink capture", (20, 130), size=20, color=(200, 200, 200))

        # แสดงคำเต็มๆ ที่ผสมได้ ณ ตอนนั้น
        frame = draw_thai_text(frame, f"คำที่ผสมได้: {current_word}", (20, 170), size=36, color=(0, 255, 255))
        frame = draw_thai_text(frame, "กด [R] อ่านเสียง | [T] ลบตัวสุดท้าย | [Y] เปิด/ปิด blink | [Q] ออก", (20, 460), size=20, color=(200, 200, 200))

        cv2.imshow('Sign Language Writer', frame)
        
        # ตรวจจับการกดปุ่มบนคีย์บอร์ด
        key = cv2.waitKey(1) & 0xFF
        if key == ord('r') or key == ord('R'):
            print(f"กำลังส่งคำว่า '{current_word}' ไปให้ AI ประมวลผลเสียง...")
            threading.Thread(target=speak_word_worker, args=(current_word,), daemon=True).start()
            current_word = ""
        elif key == ord('t') or key == ord('T'):
            if current_word:
                current_word = current_word[:-1]
                print(f"ลบตัวอักษรล่าสุดแล้ว: {current_word}")
            else:
                print("ไม่มีตัวอักษรให้ลบ")
        elif key == ord('y') or key == ord('Y'):
            USE_BLINK_TRIGGER = not USE_BLINK_TRIGGER
            status = 'เปิด' if USE_BLINK_TRIGGER else 'ปิด'
            print(f"{status} blink capture แล้ว")
            eyes_were_closed = False
        elif key == ord('q') or key == ord('Q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()