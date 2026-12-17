# extract_landmarks.py
import os
import argparse
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
from tqdm import tqdm

mp_hands = mp.solutions.hands

def extract_from_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with mp_hands.Hands(static_image_mode=True, max_num_hands=1,
                        min_detection_confidence=0.5) as hands:
        res = hands.process(img_rgb)
        if not res.multi_hand_landmarks:
            return None
        lm = res.multi_hand_landmarks[0].landmark
        # flatten x,y,z for 21 landmarks -> length 63
        vec = []
        for pt in lm:
            vec.extend([pt.x, pt.y, pt.z])
        return vec

def main(root_dir, out_csv):
    rows = []
    # folder structure: root_dir/<label>/*.jpg
    for label in sorted(os.listdir(root_dir)):
        label_dir = os.path.join(root_dir, label)
        if not os.path.isdir(label_dir):
            continue
        for fname in tqdm(os.listdir(label_dir), desc=f'Processing {label}'):
            if not fname.lower().endswith(('.jpg','.png','.jpeg')):
                continue
            path = os.path.join(label_dir, fname)
            vec = extract_from_image(path)
            if vec is None:
                # skip images with no detected hand
                continue
            row = vec + [label]
            rows.append(row)

    if not rows:
        raise RuntimeError("No landmarks extracted. Check images and mediapipe availability.")
    cols = [f'lm{i}_{c}' for i in range(21) for c in ('x','y','z')] + ['label']
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to {out_csv}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, help='root image directory; subfolders=labels')
    parser.add_argument('--out', default='landmarks.csv', help='output CSV file')
    args = parser.parse_args()
    main(args.root, args.out)
