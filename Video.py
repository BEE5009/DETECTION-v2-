import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

try:
    from labels import THAI_LABELS
except ImportError:
    print("ไม่พบไฟล์ labels.py จะใช้ Label เริ่มต้นแทน")
    THAI_LABELS = ['ก', 'ข', 'ค']  # เปลี่ยนเป็นตัวอย่างภาษาไทยตามที่คุณต้องการ

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data' / 'video'
MODEL_PATH = BASE_DIR / 'video_model.p'
DATA_DIR.mkdir(parents=True, exist_ok=True)

CLIPS_PER_CLASS = 3
RECORD_SECONDS = 2.0
FRAME_SIZE = (32, 32)

THAI_FONT_PATHS = [
    r'C:\Windows\Fonts\THSarabun.ttf',
    r'C:\Windows\Fonts\THSarabun New.ttf',
    r'C:\Windows\Fonts\THSarabunIT๙.ttf',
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


def draw_thai_text(frame, text, position, size=28, color=(255, 255, 255), thickness=2):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    draw = ImageDraw.Draw(pil_image)

    if THAI_FONT is not None:
        font = ImageFont.truetype(THAI_FONT, size)
    else:
        font = ImageFont.load_default()

    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def create_camera_capture():
    for index in range(3):
        if sys.platform.startswith('win'):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(index)
            
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"เชื่อมต่อกล้อง (Index: {index}) สำเร็จ!")
                return cap
            else:
                cap.release()
                
    raise RuntimeError('ไม่สามารถเปิดกล้องได้ โปรดตรวจสอบว่ามีโปรแกรมอื่น(เช่น Zoom/Meet) ใช้งานกล้องอยู่หรือไม่')


def create_hand_landmarker():
    model_path = BASE_DIR / 'hand_landmarker.task'
    if not model_path.exists():
        return None

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


HAND_LANDMARKER = None

def get_hand_landmarker():
    global HAND_LANDMARKER
    if HAND_LANDMARKER is None:
        HAND_LANDMARKER = create_hand_landmarker()
    return HAND_LANDMARKER


def draw_simple_hand_overlay(frame):
    if not hasattr(frame, 'shape'):
        return frame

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
                cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)

            for connection in mp.solutions.hands.HAND_CONNECTIONS:
                start = hand_landmarks[connection[0]]
                end = hand_landmarks[connection[1]]
                start_pt = (int(start.x * frame.shape[1]), int(start.y * frame.shape[0]))
                end_pt = (int(end.x * frame.shape[1]), int(end.y * frame.shape[0]))
                cv2.line(frame, start_pt, end_pt, (255, 0, 0), 1)

    return frame


def extract_features_from_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, FRAME_SIZE)
    return np.asarray(gray, dtype=float).reshape(-1) / 255.0


def extract_features_from_frame_with_landmarks(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    
    landmarker = get_hand_landmarker()
    if landmarker is None:
         return extract_features_from_frame(frame)
         
    try:
        result = landmarker.detect(image)
    except Exception:
        return extract_features_from_frame(frame)

    if not result.hand_landmarks:
        return extract_features_from_frame(frame)

    hand_landmarks = result.hand_landmarks[0]
    landmarks = []
    for landmark in hand_landmarks:
        landmarks.extend([landmark.x, landmark.y, landmark.z])

    if len(landmarks) < 63:
        landmarks.extend([0.0] * (63 - len(landmarks)))

    return np.asarray(landmarks, dtype=float)


def extract_features_from_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frames.append(frame)

    cap.release()
    if not frames:
        return None

    sample_indices = np.linspace(0, len(frames) - 1, num=min(8, len(frames)), dtype=int)
    features = []
    for index in sample_indices:
        features.append(extract_features_from_frame_with_landmarks(frames[index]))

    feature_vector = np.mean(np.stack(features, axis=0), axis=0)
    return feature_vector


def collect_videos():
    print("กำลังเตรียมเปิดกล้อง...")
    try:
        cap = create_camera_capture()
    except RuntimeError as exc:
        print(exc)
        time.sleep(3)
        return

    current_index = 0
    print('\n--- เข้าสู่โหมดถ่ายวีดีโอ (Video Collection Mode) ---')
    print('ปุ่ม [A]         : ย้อนกลับคำศัพท์ (เช่น ข -> ก)')
    print('ปุ่ม [D]         : ถัดไปคำศัพท์ (เช่น ก -> ข)')
    print('ปุ่ม [Q]         : เริ่มบันทึกวีดีโอ (ครั้งละ 2 วินาที)')
    print('ปุ่ม [ESC]       : ปิดโปรแกรม\n')
    print(f'>> คำศัพท์เริ่มต้น: {THAI_LABELS[current_index]}')

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print('สัญญาณภาพหลุดหรือไม่สามารถดึงภาพได้')
                time.sleep(2)
                break

            display_frame = draw_simple_hand_overlay(frame.copy())
            label_name = THAI_LABELS[current_index]
            
            display_frame = draw_thai_text(display_frame, f'ปัจจุบัน: {label_name}', (10, 30), size=24, color=(255, 255, 255))
            display_frame = draw_thai_text(display_frame, 'A: ก่อนหน้า | D: ถัดไป | Q: บันทึก | ESC: ออก', (10, 60), size=20, color=(0, 255, 255))
            
            cv2.imshow('Video Collection', display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('a'):
                current_index = (current_index - 1) % len(THAI_LABELS)
                print(f'>> เปลี่ยนเป็น: {THAI_LABELS[current_index]}')
            elif key == ord('d'):
                current_index = (current_index + 1) % len(THAI_LABELS)
                print(f'>> เปลี่ยนเป็น: {THAI_LABELS[current_index]}')
            elif key == 27:
                break
            elif key == ord('q'):
                class_dir = DATA_DIR / str(current_index)
                class_dir.mkdir(parents=True, exist_ok=True)
                clip_count = len(list(class_dir.glob('*.mp4')))
                output_path = class_dir / f'clip_{clip_count}.mp4'

                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(str(output_path), fourcc, 15.0, (frame.shape[1], frame.shape[0]))
                if not writer.isOpened():
                    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'MJPG'), 15.0, (frame.shape[1], frame.shape[0]))

                print(f"กำลังบันทึกวีดีโอ: {label_name} ({RECORD_SECONDS} วินาที)...")
                start_time = cv2.getTickCount()
                while (cv2.getTickCount() - start_time) / cv2.getTickFrequency() < RECORD_SECONDS:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    display_frame = draw_simple_hand_overlay(frame.copy())
                    display_frame = draw_thai_text(display_frame, f'กำลังบันทึก: {label_name}', (10, 30), size=24, color=(0, 0, 255))
                    cv2.imshow('Video Collection', display_frame)
                    writer.write(frame)
                    cv2.waitKey(1)

                writer.release()
                print(f'บันทึกเสร็จสิ้น: {output_path}')

    finally:
        if 'cap' in locals() and cap is not None:
            cap.release()
        cv2.destroyAllWindows()


def build_video_dataset():
    X = []
    y = []

    class_dirs = sorted([path for path in DATA_DIR.iterdir() if path.is_dir()])
    for class_dir in class_dirs:
        label_index = class_dir.name
        if not label_index.isdigit():
            continue
        for video_path in sorted(class_dir.glob('*.mp4')):
            features = extract_features_from_video(video_path)
            if features is None:
                continue
            X.append(features)
            y.append(int(label_index))

    if not X:
        raise RuntimeError('ไม่พบวีดีโอในโฟลเดอร์ กรุณาถ่ายวีดีโอก่อนทำการเทรน')

    return np.asarray(X, dtype=float), np.asarray(y)


def train_video_model():
    print("กำลังเริ่มฝึกสอนโมเดล (Training)...")
    try:
        X, y = build_video_dataset()
    except RuntimeError as exc:
        print(exc)
        return

    if len(np.unique(y)) < 2:
        print('จำเป็นต้องมีข้อมูลอย่างน้อย 2 คลาส (คำศัพท์ 2 คำ) ในการฝึกสอนโมเดล')
        return

    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, stratify=y)
    model = RandomForestClassifier(random_state=42)
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    score = accuracy_score(predictions, y_test)
    print(f'ความแม่นยำ (Accuracy): {score * 100:.2f}%')

    with MODEL_PATH.open('wb') as f:
        pickle.dump({'model': model, 'labels': THAI_LABELS}, f)

    print(f'บันทึกโมเดลเรียบร้อยแล้วที่: {MODEL_PATH}')


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--collect', action='store_true', help='รันโหมดถ่ายวีดีโอ (ค่าเริ่มต้น)')
    parser.add_argument('--train', action='store_true', help='รันโหมดฝึกสอนโมเดล (Train)')
    args = parser.parse_args()

    if args.train:
        train_video_model()
    else:
        collect_videos()


if __name__ == '__main__':
    main()