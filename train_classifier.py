import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from labels import THAI_LABELS, resolve_label_name

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'data.pickle'
MODEL_PATH = BASE_DIR / 'model.p'


def load_training_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f'Training data file not found: {DATA_PATH}\nPlease run create_dataset.py first.'
        )

    with DATA_PATH.open('rb') as f:
        data_dict = pickle.load(f)

    if not data_dict.get('data'):
        raise RuntimeError('No training data found. Run create_dataset.py first.')

    return data_dict


def main():
    try:
        data_dict = load_training_data()
    except (FileNotFoundError, RuntimeError) as exc:
        print(exc)
        return

    data = np.asarray(data_dict['data'], dtype=float)
    labels = np.asarray([resolve_label_name(label) for label in data_dict['labels']])

    if len(data) == 0 or len(labels) == 0:
        print('No training samples were found. Collect some images first.')
        return

    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(data) < 4:
        x_train, x_test = data, data
        y_train, y_test = labels, labels
    else:
        x_train, x_test, y_train, y_test = train_test_split(
            data,
            labels,
            test_size=0.2,
            shuffle=True,
            stratify=labels,
        )

    model = RandomForestClassifier(random_state=42)
    model.fit(x_train, y_train)

    y_predict = model.predict(x_test)
    score = accuracy_score(y_predict, y_test)

    print(f'{score * 100:.2f}% of samples were classified correctly!')

    with MODEL_PATH.open('wb') as f:
        pickle.dump({'model': model}, f)

    print(f'Saved model to {MODEL_PATH}')


if __name__ == '__main__':
    main()
