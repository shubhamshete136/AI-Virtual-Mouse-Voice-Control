"""
Reconstruct MediaPipe-style (x, y) hand landmarks from the pre-rendered
skeleton images in dataset/preprocessed_dataset/<label>/*.jpg.

These images are NOT photographs - MediaPipe's hand detector finds 0
hands in them (verified empirically). They are wireframe visualizations
(red dots = landmarks, gray lines = MediaPipe's HAND_CONNECTIONS) that
someone rendered from an earlier, separate landmark-extraction pass. The
landmark *coordinates* are recoverable from the dot pixel positions; the
landmark *identity* (which dot is landmark #8 vs #12) is recovered from
the drawn connection graph, matched against MediaPipe's known topology.
"""

import os
import cv2
import numpy as np
from itertools import combinations

# MediaPipe's canonical 21-point hand connection graph.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def detect_dots(img):
    """Find the 21 red landmark-dot centroids."""
    b = img[:, :, 0].astype(int)
    g = img[:, :, 1].astype(int)
    r = img[:, :, 2].astype(int)
    redness = r - (b + g) / 2
    mask = ((redness > 25) & (r > 60)).astype(np.uint8) * 255

    mask = cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=1)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    pts = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= 2:
            pts.append(centroids[i])
    return np.array(pts)


def line_supported(img_gray, p1, p2, n_samples=12, thresh=30, min_frac=0.75):
    """Check whether a fairly continuous non-background line exists
    directly between two points (i.e. an edge was drawn between them)."""
    xs = np.linspace(p1[0], p2[0], n_samples).astype(int)
    ys = np.linspace(p1[1], p2[1], n_samples).astype(int)
    h, w = img_gray.shape
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)
    vals = img_gray[ys, xs]
    hit = (vals > thresh).mean()
    return hit >= min_frac


def build_graph(pts, img_gray, max_edge_frac=0.55):
    n = len(pts)
    diag = np.hypot(*img_gray.shape)
    adj = [set() for _ in range(n)]
    for i, j in combinations(range(n), 2):
        d = np.hypot(*(pts[i] - pts[j]))
        if d > max_edge_frac * diag or d < 1:
            continue
        if line_supported(img_gray, pts[i], pts[j]):
            adj[i].add(j)
            adj[j].add(i)
    return adj


def resolve_identity(pts, adj):
    """Map detected-dot indices -> canonical MediaPipe landmark indices
    (0..20), using degree signature + a geometric tie-break for
    left/right-symmetric fingers."""

    n = len(pts)
    if n != 21:
        return None

    deg = [len(a) for a in adj]

    wrist_candidates = [i for i in range(n) if deg[i] == 5]
    if len(wrist_candidates) != 1:
        return None
    wrist = wrist_candidates[0]

    neighbors = list(adj[wrist])
    if len(neighbors) != 5:
        return None

    by_deg = {}
    for nb in neighbors:
        by_deg.setdefault(deg[nb], []).append(nb)

    if len(by_deg.get(2, [])) != 1 or len(by_deg.get(3, [])) != 2 or len(by_deg.get(4, [])) != 2:
        return None

    thumb_base = by_deg[2][0]
    d3_pair = by_deg[3]
    d4_pair = by_deg[4]

    # Disambiguate index (thumb side) vs pinky (far side) via cross product.
    wp = pts[wrist]
    v_thumb = pts[thumb_base] - wp

    def side(node):
        v = pts[node] - wp
        return v_thumb[0] * v[1] - v_thumb[1] * v[0]

    d3_sorted = sorted(d3_pair, key=side)
    # index is the one on the same rotational side as thumb (smallest
    # absolute angular offset); pinky is the far one. We use the sign
    # relative to thumb: index should be closest in angle to thumb.
    def angle_to_thumb(node):
        v = pts[node] - wp
        cosang = np.dot(v_thumb, v) / (np.linalg.norm(v_thumb) * np.linalg.norm(v) + 1e-9)
        return -cosang  # smaller angle -> larger cos -> sort ascending on -cos

    d3_by_angle = sorted(d3_pair, key=angle_to_thumb)
    index_base = d3_by_angle[0]
    pinky_base = d3_by_angle[1]

    # middle connects to index_base's chain; ring connects to pinky_base's chain
    middle_base = None
    ring_base = None
    for d4 in d4_pair:
        if d4 in adj[index_base]:
            middle_base = d4
        if d4 in adj[pinky_base]:
            ring_base = d4
    if middle_base is None or ring_base is None or middle_base == ring_base:
        return None

    mapping = {wrist: 0, thumb_base: 1, index_base: 5, middle_base: 9,
               ring_base: 13, pinky_base: 17}

    chains = {
        1: [2, 3, 4],
        5: [6, 7, 8],
        9: [10, 11, 12],
        13: [14, 15, 16],
        17: [18, 19, 20],
    }

    for base_node, base_label in [(thumb_base, 1), (index_base, 5), (middle_base, 9),
                                    (ring_base, 13), (pinky_base, 17)]:
        prev = wrist
        cur = base_node
        for label in chains[base_label]:
            nxts = [x for x in adj[cur] if x != prev and x not in mapping]
            if len(nxts) != 1:
                return None
            nxt = nxts[0]
            mapping[nxt] = label
            prev, cur = cur, nxt

    if len(mapping) != 21:
        return None

    ordered = np.zeros((21, 2), dtype=float)
    for dot_idx, landmark_idx in mapping.items():
        ordered[landmark_idx] = pts[dot_idx]

    return ordered


def reconstruct(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pts = detect_dots(img)
    if len(pts) != 21:
        return None
    adj = build_graph(pts, gray)
    landmarks = resolve_identity(pts, adj)
    return landmarks


if __name__ == "__main__":
    import sys
    for folder in ["01", "02", "03", "04", "05"]:
        base = f"dataset/preprocessed_dataset/{folder}"
        files = sorted(os.listdir(base))[:15]
        ok = 0
        for fn in files:
            lm = reconstruct(os.path.join(base, fn))
            if lm is not None:
                ok += 1
        print(f"{folder}: reconstructed {ok}/{len(files)}")
