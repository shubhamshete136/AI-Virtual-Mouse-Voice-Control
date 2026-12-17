# debug_mediapipe_check.py
# Run on a small sample of images to see whether MediaPipe detects hands.
# Usage:
#   python debug_mediapipe_check.py --image_dir "dataset\\preprocessed_dataset" --samples 20 --out debug_outputs

import os, argparse, cv2
import mediapipe as mp
from pathlib import Path
import math

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def collect_image_paths(base_dir, max_samples_per_label=5, exts=None):
    if exts is None:
        exts = ('.jpg', '.jpeg', '.png', '.bmp')
    samples = []
    for label in sorted(os.listdir(base_dir)):
        label_dir = os.path.join(base_dir, label)
        if not os.path.isdir(label_dir):
            continue
        files = [os.path.join(label_dir, f) for f in sorted(os.listdir(label_dir)) if f.lower().endswith(exts)]
        if not files:
            continue
        take = files[:max_samples_per_label]
        for p in take:
            samples.append((p, label))
    return samples

def upscale_if_small(img, min_dim=600):
    h, w = img.shape[:2]
    if max(h, w) < min_dim:
        scale = min_dim / float(max(h, w))
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return img

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', required=True)
    parser.add_argument('--samples', type=int, default=30, help='total sample images to check')
    parser.add_argument('--out', default='debug_outputs')
    parser.add_argument('--min_det_conf', type=float, default=0.3)
    parser.add_argument('--min_track_conf', type=float, default=0.3)
    args = parser.parse_args()

    base = args.image_dir
    if not os.path.exists(base):
        raise FileNotFoundError(base)

    # gather a few images per label
    candidates = collect_image_paths(base, max_samples_per_label=5)
    if not candidates:
        raise RuntimeError('No images found in dataset folder structure.')

    # limit total
    candidates = candidates[:args.samples]

    os.makedirs(args.out, exist_ok=True)

    hands = mp_hands.Hands(static_image_mode=True,
                           max_num_hands=2,
                           min_detection_confidence=args.min_det_conf,
                           min_tracking_confidence=args.min_track_conf)
    total = 0
    detected = 0
    details = {}
    for path, label in candidates:
        total += 1
        img = cv2.imread(path)
        if img is None:
            print('Unreadable image:', path); continue
        img = upscale_if_small(img, min_dim=800)  # help detection if images small
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands.process(img_rgb)
        out_name = os.path.join(args.out, f"{label}__{Path(path).name}")
        if res.multi_hand_landmarks:
            detected += 1
            details.setdefault(label, 0)
            details[label] += 1
            for handlm in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(img, handlm, mp_hands.HAND_CONNECTIONS)
            cv2.putText(img, 'HAND', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        else:
            cv2.putText(img, 'NO HAND', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        cv2.imwrite(out_name, img)
        print(f"Processed {path} -> {'DETECTED' if res.multi_hand_landmarks else 'NOT'} -> saved to {out_name}")

    hands.close()
    print('\\nSummary:')
    print(f"Total sample images checked: {total}")
    print(f"Images with detected hand(s): {detected}")
    print("Detected per label (partial):", details)
    print(f"Annotated images written to folder: {args.out}")
    print("Open several images in the output folder to inspect why detection failed (e.g., tiny hands, occlusion, weird colors).")

if __name__ == '__main__':
    main()
