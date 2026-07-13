import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mediapipe as mp

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

THAI_FONT_PATHS = [
    r'C:\Windows\Fonts\THSarabun.ttf',
    r'C:\Windows\Fonts\THSarabun New.ttf',
    r'C:\Windows\Fonts\LeelawUI.ttf',
    r'C:\Windows\Fonts\LeelaUIb.ttf',
    r'C:\Windows\Fonts\tahoma.ttf',
]

def get_thai_font():
    for font_path in THAI_FONT_PATHS:
        if Path(font_path).exists():
            return font_path
    return None

THAI_FONT = get_thai_font()

def draw_thai_text(frame, text, position):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    draw = ImageDraw.Draw(pil_image)

    if THAI_FONT is not None:
        font = ImageFont.truetype(THAI_FONT, 32) # ปรับฟอนต์ให้ใหญ่ขึ้นนิดนึง
    else:
        font = ImageFont.load_default()

    draw.text(position, text, font=font, fill=(0, 255, 0)) 
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


BASE_DIR = Path(__file__).resolve().parent

# ลิสต์จุดเชื่อมต่อเพื่อวาดเส้นมือ
MY_HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

def create_hand_landmarker():
    model_path = BASE_DIR / 'hand_landmarker.task'
    if not model_path.exists():
        print(f"Warning: ไม่พบไฟล์โมเดลมือที่ {model_path}")
        return None
        
    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,                                # <-- จับได้สูงสุด 2 มือ
        min_hand_detection_confidence=0.6,          # <-- ต้องมั่นใจ 60% ขึ้นไปถึงจะจับ ลดการจับมั่ว
        min_hand_presence_confidence=0.6
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)

HAND_LANDMARKER = None

def get_hand_landmarker():
    global HAND_LANDMARKER
    if HAND_LANDMARKER is None:
        HAND_LANDMARKER = create_hand_landmarker()
    return HAND_LANDMARKER

def draw_simple_hand_overlay(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    
    landmarker = get_hand_landmarker()
    if landmarker is None:
        return frame
        
    try:
        result = landmarker.detect(image)
    except Exception:
        return frame

    if result is None or not result.hand_landmarks:
        return frame

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            for landmark in hand_landmarks:
                cx = int(landmark.x * frame.shape[1])
                cy = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (cx, cy), 3, (0, 255, 255), -1) # เปลี่ยนสีจุดเป็นเหลืองให้ชัดขึ้น

            for connection in MY_HAND_CONNECTIONS:
                start = hand_landmarks[connection[0]]
                end = hand_landmarks[connection[1]]
                start_pt = (int(start.x * frame.shape[1]), int(start.y * frame.shape[0]))
                end_pt = (int(end.x * frame.shape[1]), int(end.y * frame.shape[0]))
                cv2.line(frame, start_pt, end_pt, (255, 0, 0), 2) # ขยายเส้นให้หนาขึ้นเป็นระดับ 2

    return frame


from labels import THAI_LABELS

MODEL_PATH = BASE_DIR / 'model.p'

def extract_features(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (32, 32))
    return np.asarray(gray, dtype=float).reshape(-1) / 255.0

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f'Model file not found: {MODEL_PATH}\nPlease run train_classifier.py first.'
        )

    with MODEL_PATH.open('rb') as f:
        return pickle.load(f)['model']

def create_camera_capture():
    for index in range(3):
        if sys.platform.startswith('win'):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(index)
            
        if cap.isOpened():
            # ปรับแต่งกล้องให้ลื่นไหล (ลดภาระการประมวลผล)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            return cap
    raise RuntimeError('Unable to open a camera device.')

labels_dict = {index: label for index, label in enumerate(THAI_LABELS)}

def print_label_reference():
    print('Label reference (ASCII-safe):')
    for index, label in enumerate(THAI_LABELS):
        try:
            print(f'{index:2d} -> {label}')
        except UnicodeEncodeError:
            print(f'{index:2d} -> <thai-label>')

def main():
    cap = None
    try:
        model = load_model()
        cap = create_camera_capture()
        print_label_reference()
        print(">> กดปุ่ม 'Q' บนคีย์บอร์ดเพื่อปิดโปรแกรม")
    except (FileNotFoundError, RuntimeError) as exc:
        print(exc)
        return

    try:
        while True:
            try:
                ret, frame = cap.read()
                if not ret or frame is None:
                    print('Could not read frame from camera. Exiting.')
                    break
                
                # พลิกภาพซ้าย-ขวาให้เหมือนกระจก (จะช่วยให้ผู้ใช้กะระยะมือง่ายขึ้น)
                frame = cv2.flip(frame, 1)

                features = extract_features(frame)
                prediction = model.predict([features])
                predicted_value = prediction[0]
                
                if isinstance(predicted_value, (np.integer, int)):
                    predicted_character = labels_dict[int(predicted_value)]
                else:
                    predicted_character = str(predicted_value)

                # วาดเส้นมือและผลลัพธ์
                frame = draw_simple_hand_overlay(frame)
                frame = draw_thai_text(frame, f"คำทำนาย: {predicted_character}", (15, 30))
                
                cv2.imshow('Sign Language Detector', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            except cv2.error as exc:
                print(f'Camera display error: {exc}')
                break
    except Exception as exc:
        print(f'Inference stopped: {exc}')
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()