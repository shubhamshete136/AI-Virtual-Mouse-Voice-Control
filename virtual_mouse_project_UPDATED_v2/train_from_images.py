# train_from_images.py
import os, argparse, cv2, numpy as np, joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import mediapipe as mp

mp_hands = mp.solutions.hands

def extract_landmarks_from_image(image_path, hands, include_z=False):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = hands.process(img_rgb)
    if not res.multi_hand_landmarks:
        return None
    lm = res.multi_hand_landmarks[0].landmark
    coords = []
    for l in lm:
        coords.append(l.x)
        coords.append(l.y)
        if include_z:
            coords.append(l.z)
    return coords

def get_all_image_files(base_dir, exts=None):
    if exts is None:
        exts = ('.jpg', '.jpeg', '.png', '.bmp')
    files = []
    for label_folder in os.listdir(base_dir):
        label_path = os.path.join(base_dir, label_folder)
        if not os.path.isdir(label_path):
            continue
        for root, _, filenames in os.walk(label_path):
            for fn in filenames:
                if fn.lower().endswith(exts):
                    files.append((os.path.join(root, fn), label_folder))
    return files

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', required=True)
    parser.add_argument('--model_out', default='model/gesture_svm.joblib')
    parser.add_argument('--include_z', action='store_true')
    parser.add_argument('--min_examples_per_label', type=int, default=5)
    args = parser.parse_args()

    image_dir = args.image_dir
    if not os.path.exists(image_dir):
        raise FileNotFoundError(f'image_dir not found: {image_dir}')

    files = get_all_image_files(image_dir)
    if not files:
        raise FileNotFoundError(f'No image files found under {image_dir}. Ensure structure: {image_dir}\\<label>\\image.jpg')

    mp_h = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
    X, y, skipped = [], [], 0
    for path, label in files:
        feats = extract_landmarks_from_image(path, mp_h, include_z=args.include_z)
        if feats is None:
            skipped += 1
            continue
        X.append(feats); y.append(label)
    mp_h.close()

    if not X:
        raise RuntimeError(f'No landmarks extracted from any images. Skipped {skipped} images.')

    X = np.array(X, dtype=float); y = np.array(y)
    unique, counts = np.unique(y, return_counts=True)
    counts_map = dict(zip(unique, counts))
    insufficient = [lbl for lbl, c in counts_map.items() if c < args.min_examples_per_label]
    if insufficient:
        print('Warning: These labels have fewer than', args.min_examples_per_label, 'examples:', insufficient)

    print('Feature shape:', X.shape)
    print('Labels counts:', counts_map)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    clf = make_pipeline(StandardScaler(), SVC(kernel='rbf', probability=True))
    print('Training...')
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print('\n=== Classification report ==='); print(classification_report(y_test, preds))

    os.makedirs(os.path.dirname(args.model_out) or '.', exist_ok=True)
    joblib.dump(clf, args.model_out)
    print('Saved model to', args.model_out)

if __name__ == '__main__':
    main()
