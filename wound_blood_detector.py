"""Visual blood and wound screening module for SafeStep camera frames.

Uses local skin-relative contrast + multi-color-space filtering for candidate
region proposal, mouth/lip keypoint masking, and a trained 5-fold CV RF+MLP
classifier over 24 chromatic, local-contrast, boundary, texture, and shape features.
Note: Visual screening aid only; not a certified medical diagnostic tool.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np

WOUND_BLOOD_CLASSES = ("normal", "wound", "blood")
WOUND_BLOOD_FEATURE_NAMES = [
    "mean_r_norm",
    "mean_g_norm",
    "mean_b_norm",
    "r_over_g",
    "r_over_b",
    "r_minus_max_gb",
    "mean_h_redness",
    "mean_s_norm",
    "mean_v_norm",
    "mean_l_norm",
    "mean_a_norm",
    "mean_b_lab_norm",
    "v_std_norm",
    "a_std_norm",
    "delta_l_skin",
    "delta_a_skin",
    "r_g_diff_skin",
    "texture_lap",
    "edge_sharpness",
    "dark_core_frac",
    "skin_ring_ratio",
    "area_fraction",
    "compactness",
    "elongation_ratio",
]


def build_candidate_mask(
    proc_bgr: np.ndarray,
    non_mouth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute HSV, LAB, YCrCb, Laplacian, skin_mask, and refined candidate mask."""
    hsv = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    lab = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, _ = cv2.split(lab)
    ycrcb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2YCrCb)
    _, cr_ch, cb_ch = cv2.split(ycrcb)

    b_ch, g_ch, r_ch = cv2.split(proc_bgr)
    r_f = r_ch.astype(np.float32)
    g_f = g_ch.astype(np.float32)
    max_gb = np.maximum(g_f, b_ch.astype(np.float32))

    if non_mouth is None:
        non_mouth = np.ones(proc_bgr.shape[:2], dtype=bool)

    skin_mask = (
        (cr_ch >= 128)
        & (cr_ch <= 178)
        & (cb_ch >= 75)
        & (cb_ch <= 132)
        & (l_ch >= 42)
        & (a_ch < 152)
        & non_mouth
    ).astype(np.uint8)

    # Local skin-relative redness & luminance contrast (helps detect wounds across lighting/skin tones)
    a_bg = cv2.GaussianBlur(a_ch.astype(np.float32), (31, 31), 0)
    l_bg = cv2.GaussianBlur(l_ch.astype(np.float32), (31, 31), 0)
    local_a_spike = a_ch.astype(np.float32) - a_bg
    local_l_drop = l_bg - l_ch.astype(np.float32)

    # Strong absolute crimson/blood OR clear localized reddish/dark lesion spike over surrounding skin
    abs_crimson = (
        ((h_ch <= 11) | (h_ch >= 166))
        & (s_ch >= 68)
        & (v_ch >= 20)
        & (v_ch <= 220)
        & (a_ch >= 144)
        & (r_f > 1.42 * (max_gb + 2.0))
        & ((r_f - max_gb) >= 24.0)
    )
    local_lesion = (
        ((h_ch <= 16) | (h_ch >= 162))
        & (s_ch >= 48)
        & (v_ch >= 22)
        & (v_ch <= 222)
        & (r_f > 1.25 * (max_gb + 2.0))
        & (local_a_spike >= 6.5)
        & ((a_ch >= 139) | (local_l_drop >= 10.0))
    )
    cand_raw = ((abs_crimson | local_lesion) & non_mouth).astype(np.uint8)

    k_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cand_mask = cv2.morphologyEx(cand_raw, cv2.MORPH_OPEN, k_clean)
    cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_CLOSE, k_clean)

    gray = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    return hsv, lab, ycrcb, lap, skin_mask, cand_mask


def extract_region_features(
    proc_bgr: np.ndarray,
    hsv: np.ndarray,
    lab: np.ndarray,
    ycrcb: np.ndarray,
    lap: np.ndarray,
    skin_mask: np.ndarray,
    comp_mask: np.ndarray,
    bx: int,
    by: int,
    bw: int,
    bh: int,
    area: int,
    roi_area: float,
) -> np.ndarray:
    """Extract 24 scale- and resolution-invariant visual features from a candidate region."""
    ph, pw = proc_bgr.shape[:2]
    sl = (slice(by, by + bh), slice(bx, bx + bw))
    m = comp_mask[sl] > 0
    if not np.any(m):
        return np.zeros(len(WOUND_BLOOD_FEATURE_NAMES), dtype=np.float32)

    bgr_px = proc_bgr[sl][m].astype(np.float32)
    b_m, g_m, r_m = float(np.mean(bgr_px[:, 0])), float(np.mean(bgr_px[:, 1])), float(np.mean(bgr_px[:, 2]))

    hsv_px = hsv[sl][m].astype(np.float32)
    h_vals = hsv_px[:, 0]
    h_dist = np.minimum(h_vals, 180.0 - h_vals)
    mean_h_redness = float(np.clip(1.0 - np.mean(h_dist) / 30.0, 0.0, 1.0))
    mean_s_norm = float(np.mean(hsv_px[:, 1]) / 255.0)
    mean_v_norm = float(np.mean(hsv_px[:, 2]) / 255.0)
    v_std_norm = float(np.std(hsv_px[:, 2]) / 64.0)
    dark_core_frac = float(np.mean(hsv_px[:, 2] < 105.0))

    lab_px = lab[sl][m].astype(np.float32)
    mean_l = float(np.mean(lab_px[:, 0]))
    mean_a = float(np.mean(lab_px[:, 1]))
    mean_b_lab = float(np.mean(lab_px[:, 2]))
    a_std_norm = float(np.std(lab_px[:, 1]) / 32.0)

    tex = float(np.mean(lap[sl][m]))

    # Boundary edge sharpness along region border
    k3 = np.ones((3, 3), dtype=np.uint8)
    sub_u8 = m.astype(np.uint8)
    border = (cv2.dilate(sub_u8, k3) - cv2.erode(sub_u8, k3)) > 0
    edge_sharp = float(np.mean(lap[sl][border])) if np.any(border) else tex

    pad = max(8, int(round(0.35 * max(bw, bh))))
    sx1, sy1 = max(0, bx - pad), max(0, by - pad)
    sx2, sy2 = min(pw, bx + bw + pad), min(ph, by + bh + pad)
    ring_skin_mask = skin_mask[sy1:sy2, sx1:sx2] > 0
    ring_ratio = float(np.mean(ring_skin_mask)) if ring_skin_mask.size else 0.0

    if np.any(ring_skin_mask):
        skin_l = float(np.mean(lab[sy1:sy2, sx1:sx2, 0][ring_skin_mask]))
        skin_a = float(np.mean(lab[sy1:sy2, sx1:sx2, 1][ring_skin_mask]))
        skin_bgr = proc_bgr[sy1:sy2, sx1:sx2][ring_skin_mask].astype(np.float32)
        skin_rg = float(np.mean(skin_bgr[:, 2] - skin_bgr[:, 1]))
        delta_l_skin = (skin_l - mean_l) / 255.0
        delta_a_skin = (mean_a - skin_a) / 255.0
        r_g_diff_skin = ((r_m - g_m) - skin_rg) / 255.0
    else:
        delta_l_skin = 0.0
        delta_a_skin = (mean_a - 135.0) / 255.0
        r_g_diff_skin = (r_m - g_m) / 255.0

    area_frac = float(np.clip(area / max(roi_area, 1.0), 0.0, 1.0))
    bbox_area = float(max(1, bw * bh))
    compactness = float(np.clip(area / bbox_area, 0.0, 1.0))
    elongation_ratio = float(min(bw, bh) / max(1.0, float(max(bw, bh))))

    r_over_g = float(np.clip(r_m / max(g_m, 8.0), 0.0, 10.0))
    r_over_b = float(np.clip(r_m / max(b_m, 8.0), 0.0, 10.0))
    r_minus_max_gb = float((r_m - max(g_m, b_m)) / 255.0)

    return np.asarray(
        [
            r_m / 255.0,
            g_m / 255.0,
            b_m / 255.0,
            r_over_g,
            r_over_b,
            r_minus_max_gb,
            mean_h_redness,
            mean_s_norm,
            mean_v_norm,
            mean_l / 255.0,
            mean_a / 255.0,
            mean_b_lab / 255.0,
            v_std_norm,
            a_std_norm,
            delta_l_skin,
            delta_a_skin,
            r_g_diff_skin,
            float(np.clip(tex / 40.0, 0.0, 2.5)),
            float(np.clip(edge_sharp / 40.0, 0.0, 2.5)),
            dark_core_frac,
            ring_ratio,
            area_frac,
            compactness,
            elongation_ratio,
        ],
        dtype=np.float32,
    )


class WoundBloodDetector:
    """Detects candidate blood patches and skin-adjacent wound regions on a person."""

    def __init__(self, model_path: Path | None = None, history_len: int = 5) -> None:
        self.blood_hist: deque[float] = deque(maxlen=history_len)
        self.wound_hist: deque[float] = deque(maxlen=history_len)
        self.clf: Any = None
        self.model_error: str = ""
        if model_path is not None:
            self.load_model(model_path)

    def load_model(self, model_path: Path) -> None:
        if model_path.exists():
            try:
                loaded = joblib.load(model_path)
                self.clf = loaded["model"]
                self.model_error = ""
            except Exception as exc:
                self.clf = None
                self.model_error = str(exc)[:180]

    def reset(self) -> None:
        self.blood_hist.clear()
        self.wound_hist.clear()

    @staticmethod
    def _mouth_mask(
        shape_hw: tuple[int, int],
        kps_xy: np.ndarray | None,
        kps_conf: np.ndarray | None,
    ) -> np.ndarray:
        """Create an exclusion mask (255 = ignore) over the mouth/lips area using face keypoints."""
        h, w = shape_hw
        mask = np.zeros((h, w), dtype=np.uint8)
        if kps_xy is None or len(kps_xy) < 5:
            return mask

        def valid(idx: int) -> bool:
            c = float(kps_conf[idx]) if kps_conf is not None and idx < len(kps_conf) else 1.0
            return c >= 0.25 and (kps_xy[idx][0] > 1 or kps_xy[idx][1] > 1)

        if not valid(0):
            return mask
        nose = kps_xy[0][:2]
        if valid(1) and valid(2):
            eye_dist = float(np.linalg.norm(kps_xy[1][:2] - kps_xy[2][:2]))
        elif valid(3) and valid(4):
            eye_dist = 0.45 * float(np.linalg.norm(kps_xy[3][:2] - kps_xy[4][:2]))
        else:
            eye_dist = max(14.0, 0.04 * h)

        eye_dist = max(10.0, min(eye_dist, 0.25 * w))
        mouth_cx = int(round(float(nose[0])))
        mouth_cy = int(round(float(nose[1]) + 0.72 * eye_dist))
        rx = max(10, int(round(0.85 * eye_dist)))
        ry = max(8, int(round(0.65 * eye_dist)))
        cv2.ellipse(mask, (mouth_cx, mouth_cy), (rx, ry), 0, 0, 360, 255, -1)
        return mask

    def _classify_regions(self, feats: list[np.ndarray]) -> list[tuple[str, float, float]]:
        """Return list of (label, p_blood, p_wound) per region."""
        if not feats:
            return []
        if self.clf is not None:
            try:
                probs = self.clf.predict_proba(np.asarray(feats, dtype=np.float32))
                classes = [str(c) for c in self.clf.classes_]
                i_b = classes.index("blood") if "blood" in classes else -1
                i_w = classes.index("wound") if "wound" in classes else -1
                out = []
                for row in probs:
                    pb = float(row[i_b]) if i_b >= 0 else 0.0
                    pw = float(row[i_w]) if i_w >= 0 else 0.0
                    lbl = classes[int(np.argmax(row))]
                    out.append((lbl, pb, pw))
                return out
            except Exception:
                pass

        out = []
        for f in feats:
            r_g, r_b, a_n, da, tex, ring, area_f = f[3], f[4], f[10], f[15], f[17], f[20], f[21]
            if area_f > 0.22:
                out.append(("normal", 0.05, 0.05))
            elif r_g > 1.75 and r_b > 1.85 and a_n > 0.57 and (ring > 0.12 or tex > 0.10):
                out.append(("blood", 0.80, 0.10))
            elif r_g > 1.28 and (a_n > 0.54 or da > 0.04) and ring > 0.18 and tex > 0.07:
                out.append(("wound", 0.12, 0.75))
            else:
                out.append(("normal", 0.05, 0.05))
        return out

    def analyze(
        self,
        frame: np.ndarray,
        box: tuple[int, int, int, int] | None,
        kps_xy: np.ndarray | None = None,
        kps_conf: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Analyze person ROI for visible blood or skin-adjacent wound regions."""
        fh, fw = frame.shape[:2]
        if box is None:
            self.blood_hist.append(0.0)
            self.wound_hist.append(0.0)
            return {
                "blood_detected": False,
                "wound_detected": False,
                "blood_confidence": 0.0,
                "wound_confidence": 0.0,
                "blood_boxes": [],
                "wound_boxes": [],
                "status": "standby",
            }

        x, y, bw, bh = box
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + bw), min(fh, y + bh)
        roi_w, roi_h = x2 - x1, y2 - y1
        if roi_w < 24 or roi_h < 24:
            self.blood_hist.append(0.0)
            self.wound_hist.append(0.0)
            return {
                "blood_detected": False,
                "wound_detected": False,
                "blood_confidence": 0.0,
                "wound_confidence": 0.0,
                "blood_boxes": [],
                "wound_boxes": [],
                "status": "clear",
            }

        roi = frame[y1:y2, x1:x2]
        proc_scale = 1.0
        max_dim = max(roi_w, roi_h)
        if max_dim > 360:
            proc_scale = 360.0 / float(max_dim)
            pw = max(24, int(round(roi_w * proc_scale)))
            ph = max(24, int(round(roi_h * proc_scale)))
            proc = cv2.resize(roi, (pw, ph), interpolation=cv2.INTER_AREA)
        else:
            proc = roi
            ph, pw = proc.shape[:2]

        mouth_full = self._mouth_mask((fh, fw), kps_xy, kps_conf)
        mouth_roi = mouth_full[y1:y2, x1:x2]
        mouth_proc = cv2.resize(mouth_roi, (pw, ph), interpolation=cv2.INTER_NEAREST) if proc_scale != 1.0 else mouth_roi
        non_mouth = mouth_proc == 0

        hsv, lab, ycrcb, lap, skin_mask, cand_mask = build_candidate_mask(proc, non_mouth)

        roi_area = float(pw * ph)
        min_area = max(16.0, 0.0006 * roi_area)

        n_c, _, stats_c, _ = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
        cand_boxes: list[tuple[int, int, int, int]] = []
        cand_feats: list[np.ndarray] = []

        for idx in range(1, n_c):
            cx, cy, cw, ch, area = [int(v) for v in stats_c[idx]]
            if area < min_area:
                continue
            feat = extract_region_features(proc, hsv, lab, ycrcb, lap, skin_mask, cand_mask, cx, cy, cw, ch, area, roi_area)
            cand_boxes.append((cx, cy, cw, ch))
            cand_feats.append(feat)

        preds = self._classify_regions(cand_feats)
        blood_boxes: list[tuple[int, int, int, int]] = []
        wound_boxes: list[tuple[int, int, int, int]] = []
        blood_score = 0.0
        wound_score = 0.0

        for (cx, cy, cw, ch), (lbl, pb, pw_prob) in zip(cand_boxes, preds):
            fx1 = x1 + int(round(cx / proc_scale))
            fy1 = y1 + int(round(cy / proc_scale))
            fw_c = max(6, int(round(cw / proc_scale)))
            fh_c = max(6, int(round(ch / proc_scale)))

            if lbl == "blood" and pb >= 0.55:
                blood_boxes.append((fx1, fy1, fw_c, fh_c))
                blood_score = max(blood_score, pb)
            elif lbl == "wound" and pw_prob >= 0.55:
                wound_boxes.append((fx1, fy1, fw_c, fh_c))
                wound_score = max(wound_score, pw_prob)

        self.blood_hist.append(blood_score)
        self.wound_hist.append(wound_score)

        blood_hits = sum(1 for v in self.blood_hist if v >= 0.55)
        wound_hits = sum(1 for v in self.wound_hist if v >= 0.55)
        blood_conf = round(float(np.mean(self.blood_hist)), 3)
        wound_conf = round(float(np.mean(self.wound_hist)), 3)

        blood_detected = blood_hits >= 3 and blood_conf >= 0.42
        wound_detected = wound_hits >= 3 and wound_conf >= 0.42

        status = "blood" if blood_detected else ("wound" if wound_detected else "clear")
        return {
            "blood_detected": blood_detected,
            "wound_detected": wound_detected,
            "blood_confidence": blood_conf,
            "wound_confidence": wound_conf,
            "blood_boxes": blood_boxes[:5],
            "wound_boxes": wound_boxes[:5],
            "status": status,
        }
