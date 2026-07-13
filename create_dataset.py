import pickle
from pathlib import Path
import cv2
import numpy as np
from labels import resolve_label_name

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
VIDEO_DIR = DATA_DIR / 'video'
OUTPUT_FILE = BASE_DIR / 'data.pickle'

DATA_DIR.mkdir(parents=True, exist_ok=True)

def extract_features(img):
    """แปลงภาพให้อยู่ในรูปแบบ Grayscale ขนาด 32x32 พิกเซลตามโมเดลรูปภาพเดิม"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (32, 32))
    return np.asarray(gray, dtype=float).reshape(-1) / 255.0

data = []
labels = []

# --- ส่วนที่ 1: อ่านไฟล์รูปภาพปกติจาก data/ (ที่ไม่ใช่โฟลเดอร์ video) ---
class_dirs = sorted([path for path in DATA_DIR.iterdir() if path.is_dir() and path.name != 'video'])

for class_dir in class_dirs:
    dir_name = class_dir.name
    for img_path in sorted(class_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f'Skipping unreadable image: {img_path}')
            continue

        features = extract_features(img)
        label_name = resolve_label_name(dir_name)

        data.append(features.tolist())
        labels.append(label_name)

# --- ส่วนที่ 2: แกะเฟรมจากไฟล์วิดีโอ (.mp4) ใน data/video/ เข้ามาร่วมด้วย ---
if VIDEO_DIR.exists():
    video_class_dirs = sorted([path for path in VIDEO_DIR.iterdir() if path.is_dir()])
    
    for v_class_dir in video_class_dirs:
        dir_name = v_class_dir.name  # เช่น '0', '1', '2'
        
        for video_path in sorted(v_class_dir.iterdir()):
            if not video_path.is_file() or video_path.suffix.lower() not in ['.mp4', '.avi', '.mov']:
                continue
            
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                print(f'Skipping unreadable video: {video_path}')
                continue
            
            frame_count = 0
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                
                # สกัดฟีเจอร์จากทุกเฟรมในวิดีโอมาเป็นพิกเซล 32x32 แบบรูปภาพ
                features = extract_features(frame)
                label_name = resolve_label_name(dir_name)
                
                data.append(features.tolist())
                labels.append(label_name)
                frame_count += 1
                
            cap.release()
            print(f'Processed video {video_path.name}: Extracted {frame_count} frames as samples.')

# --- สรุปและบันทึกข้อมูล ---
if not data:
    print('No training data found in data/ or data/video/. Creating an empty dataset file.')
else:
    print(f'Total samples collected from images and videos: {len(data)}')

with OUTPUT_FILE.open('wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print(f'Saved {len(data)} samples to {OUTPUT_FILE}')