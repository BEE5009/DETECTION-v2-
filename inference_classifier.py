import pickle
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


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
        font = ImageFont.truetype(THAI_FONT, 28)
    else:
        font = ImageFont.load_default()

    draw.text(position, text, font=font, fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def draw_simple_hand_overlay(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 200:
            x, y, w, h = cv2.boundingRect(largest)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            center = (x + w // 2, y + h // 2)
            cv2.circle(frame, center, 6, (0, 0, 255), -1)
            cv2.line(frame, center, (x + w, y + h), (255, 0, 0), 2)

    return frame


from labels import THAI_LABELS, describe_label

BASE_DIR = Path(__file__).resolve().parent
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
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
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

                features = extract_features(frame)
                prediction = model.predict([features])
                predicted_value = prediction[0]
                if isinstance(predicted_value, (np.integer, int)):
                    predicted_character = labels_dict[int(predicted_value)]
                else:
                    predicted_character = str(predicted_value)

                frame = draw_simple_hand_overlay(frame)
                frame = draw_thai_text(frame, predicted_character, (10, 30))
                cv2.imshow('frame', frame)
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
