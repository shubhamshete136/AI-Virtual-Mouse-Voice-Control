"""
collect_gesture_data.py

Live data-collection tool for training a personalized gesture SVM.

Why this exists: the dataset shipped under dataset/preprocessed_dataset/
turned out to be pre-rendered skeleton *images* (red dots + lines on a
black background), not photographs. MediaPipe's hand detector finds 0
hands in them, and reconstructing landmark identity from the dot/line
pixels was attempted and does not work reliably (see
tools/reconstruct_landmarks.py for the attempt and why it fails - the
palm region has extra connecting edges that break simple graph-topology
matching, and dot detection itself isn't even consistent across poses).
Rather than train on guessed labels, this script captures fresh,
correctly-labeled landmark data straight from your webcam through the
*same* MediaPipe pipeline virtual_mouse.py uses at runtime, so there is
zero label ambiguity and zero train/runtime feature mismatch.

Usage:
    python collect_gesture_data.py

Controls (shown on screen):
    1 = idle           4 = right_click
    2 = move           5 = scroll
    3 = left_click      6 = drag
    SPACE = capture one labeled sample of the currently-held key
    q  = quit and save

Recommendation: capture 150-300 samples per gesture, varying hand
distance from the camera and slight rotation, for a model that
generalizes. Output goes to dataset/collected/session_<timestamp>.csv,
directly consumable by train_model.py:

    python train_model.py --data_dir dataset/collected --model_out model/gesture_svm.joblib
"""

import cv2
import mediapipe as mp
import os
import time
import csv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "dataset", "collected")
os.makedirs(OUT_DIR, exist_ok=True)

LABELS = {
    ord("1"): "idle",
    ord("2"): "move",
    ord("3"): "left_click",
    ord("4"): "right_click",
    ord("5"): "scroll",
    ord("6"): "drag",
}

COLUMNS = [f"lm{i}_{c}" for i in range(21) for c in ("x", "y", "z")] + ["label"]


def main():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Camera could not be opened.", flush=True)
        return

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands_model = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    session_path = os.path.join(OUT_DIR, f"session_{int(time.time())}.csv")

    counts = {name: 0 for name in LABELS.values()}
    current_label = None

    print(f"[COLLECT] Writing to {session_path}", flush=True)
    print(
        "[COLLECT] Press a number key (1-6) to select a gesture, then "
        "SPACE to capture a sample. 'q' to quit.",
        flush=True,
    )

    with open(session_path, "w", newline="") as f:

        writer = csv.writer(f)
        writer.writerow(COLUMNS)

        try:
            while True:

                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Camera frame unavailable.", flush=True)
                    break

                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands_model.process(rgb)

                lm = None
                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    lm = hand.landmark
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                y0 = 30
                for key, name in LABELS.items():
                    tag = f"[{chr(key)}] {name}: {counts[name]}"
                    color = (0, 255, 150) if current_label == name else (180, 180, 180)
                    cv2.putText(frame, tag, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                    y0 += 24

                cv2.putText(
                    frame, "SPACE = capture | q = quit", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1
                )

                if lm is None:
                    cv2.putText(
                        frame, "no hand detected", (10, h - 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 220), 1
                    )

                cv2.imshow("Gesture Data Collection", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key in LABELS:
                    current_label = LABELS[key]

                if key == ord(" ") and current_label is not None and lm is not None:
                    row = []
                    for pt in lm:
                        row.extend([pt.x, pt.y, pt.z])
                    row.append(current_label)
                    writer.writerow(row)
                    f.flush()
                    counts[current_label] += 1
                    print(f"[COLLECT] +1 {current_label} (total {counts[current_label]})", flush=True)

        finally:
            cap.release()
            cv2.destroyAllWindows()
            hands_model.close()

    total = sum(counts.values())
    print(f"[COLLECT] Done. {total} samples saved to {session_path}", flush=True)
    print(f"[COLLECT] Per-class counts: {counts}", flush=True)


if __name__ == "__main__":
    main()
