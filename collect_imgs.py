from pathlib import Path
import sys
sys.stdout.reconfigure(encoding='utf-8')
import cv2
import numpy as np

from labels import THAI_LABELS

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
if not DATA_DIR.exists():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

number_of_classes = len(THAI_LABELS)
dataset_size = 100


def create_camera_capture():
    for index in range(3):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            return cap
    raise RuntimeError('Unable to open a camera device.')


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


def main():
    cap = None
    try:
        cap = create_camera_capture()
    except RuntimeError as exc:
        print(exc)
        return

    try:
        for j in range(number_of_classes):
            class_name = THAI_LABELS[j]
            class_dir = DATA_DIR / str(j)
            class_dir.mkdir(parents=True, exist_ok=True)

            print(f'Collecting data for class {j} ({class_name})')

            while True:
                try:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        raise RuntimeError('Failed to capture frame from camera.')

                    frame = draw_simple_hand_overlay(frame)
                    cv2.putText(frame, 'Ready? Press "Q" ! :)', (100, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3,
                                (0, 255, 0), 3, cv2.LINE_AA)
                    cv2.imshow('frame', frame)
                    if cv2.waitKey(25) & 0xFF == ord('q'):
                        break
                except cv2.error as exc:
                    print(f'Unable to display camera feed: {exc}')
                    return

            counter = 0
            while counter < dataset_size:
                try:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        raise RuntimeError('Failed to capture frame from camera.')

                    frame = draw_simple_hand_overlay(frame)
                    cv2.imshow('frame', frame)
                    cv2.waitKey(25)

                    output_path = class_dir / f'{counter}.jpg'
                    success = cv2.imwrite(str(output_path), frame)
                    if not success:
                        raise RuntimeError(f'Could not save image to {output_path}')

                    counter += 1
                except cv2.error as exc:
                    print(f'Unable to continue capture: {exc}')
                    return
    except RuntimeError as exc:
        print(exc)
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
