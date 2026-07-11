import pickle
from pathlib import Path

import cv2
import numpy as np

from labels import resolve_label_name

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
OUTPUT_FILE = BASE_DIR / 'data.pickle'
DATA_DIR.mkdir(parents=True, exist_ok=True)


def extract_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (32, 32))
    return np.asarray(gray, dtype=float).reshape(-1) / 255.0


data = []
labels = []

class_dirs = sorted([path for path in DATA_DIR.iterdir() if path.is_dir()])
if not class_dirs:
    print('No class folders found in data/. Creating an empty dataset file.')

for class_dir in class_dirs:
    dir_name = class_dir.name
    class_dir = DATA_DIR / dir_name
    if not class_dir.is_dir():
        continue

    for img_path in sorted(class_dir.iterdir()):
        if not img_path.is_file():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f'Skipping unreadable image: {img_path}')
            continue

        features = extract_features(img)
        label_name = resolve_label_name(dir_name)

        data.append(features.tolist())
        labels.append(label_name)

with OUTPUT_FILE.open('wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print(f'Saved {len(data)} samples to {OUTPUT_FILE}')
