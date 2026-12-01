"""Resolution-invariant biomechanical pose & temporal fall-detection engine."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np

POSTURE_CLASSES = ("standing", "sitting", "sleeping", "bending")
POSTURE_LABELS = {
    "standing": "Standing",
    "sitting": "Sitting",
    "sleeping": "Sleeping",
    "bending": "Bending",
    "fall": "Fall Detected",
    "none": "No Person",
}

SKELETON_EDGES = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

POSTURE_FEATURE_NAMES = [
    "aspect_ratio",
    "log_aspect_ratio",
    "torso_angle_norm",
    "full_body_angle_norm",
    "head_above_hip_norm",
    "head_in_box_y",
    "hip_in_box_y",
    "shoulder_in_box_y",
    "torso_to_box_h",
    "torso_to_box_w",
    "thigh_dy_norm",
    "thigh_dx_norm",
    "shin_dy_norm",
    "shin_dx_norm",
    "leg_dy_norm",
    "knee_angle_norm",
    "hip_angle_norm",
    "ankle_in_box_y",
    "knee_in_box_y",
    "has_torso",
    "has_knee",
    "has_ankle",
    "clipped_bottom",
    "sh_y_rel",
    "hip_y_rel",
    "knee_y_rel",
    "ankle_y_rel",
    "nose_y_rel",
    "sh_x_spread",
    "hip_x_spread",
    "knee_x_spread",
    "ankle_x_spread",
]

TEMPORAL_FEATURE_NAMES = [
    "pre_torso_angle",
    "post_torso_angle",
    "delta_torso_angle",
    "max_torso_tilt_rate",
    "pre_aspect",
    "post_aspect",
    "delta_aspect",
    "total_head_drop_body",
    "total_hip_drop_body",
    "peak_head_down_speed_body",
    "peak_hip_down_speed_body",
    "peak_center_down_speed_frame",
    "post_head_above_hip",
    "post_leg_dy",
    "post_motion_energy",
    "pre_upright_score",
    "post_horizontal_score",
    "window_duration",
]


def _is_valid_pt(pt: np.ndarray, conf: float | None, min_conf: float = 0.20) -> bool:
    if pt is None or len(pt) < 2:
        return False
    x, y = float(pt[0]), float(pt[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    if x <= 1.0 and y <= 1.0:
        return False
    if conf is not None and float(conf) < min_conf:
        return False
    return True


def _pair_point(
    kps: np.ndarray,
    confs: np.ndarray | None,
    i: int,
    j: int,
    min_conf: float = 0.20,
) -> tuple[np.ndarray | None, float]:
    pts = []
    weights = []
    for idx in (i, j):
        if idx < len(kps):
            c = float(confs[idx]) if confs is not None and idx < len(confs) else 1.0
            if _is_valid_pt(kps[idx], c, min_conf):
                pts.append(kps[idx][:2].astype(np.float64))
                weights.append(max(c, 0.1))
    if not pts:
        return None, 0.0
    w_arr = np.asarray(weights, dtype=np.float64)
    mean_pt = np.average(np.stack(pts, axis=0), axis=0, weights=w_arr)
    return mean_pt, float(np.mean(w_arr))


def _head_point(kps: np.ndarray, confs: np.ndarray | None, min_conf: float = 0.18) -> tuple[np.ndarray | None, float]:
    pts = []
    weights = []
    for idx in (0, 1, 2, 3, 4):
        if idx < len(kps):
            c = float(confs[idx]) if confs is not None and idx < len(confs) else 1.0
            if _is_valid_pt(kps[idx], c, min_conf):
                pts.append(kps[idx][:2].astype(np.float64))
                weights.append(max(c, 0.1) * (1.4 if idx == 0 else 1.0))
    if not pts:
        return None, 0.0
    w_arr = np.asarray(weights, dtype=np.float64)
    return np.average(np.stack(pts, axis=0), axis=0, weights=w_arr), float(np.max(w_arr))


def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float | None:
    ba = a - b
    bc = c - b
    na = float(np.linalg.norm(ba))
    nc = float(np.linalg.norm(bc))
    if na < 2.0 or nc < 2.0:
        return None
    cos_v = float(np.clip(np.dot(ba, bc) / (na * nc), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_v)))


def _best_side_angles(
    kps: np.ndarray,
    confs: np.ndarray | None,
    min_conf: float = 0.20,
) -> tuple[float | None, float | None]:
    knee_angles = []
    hip_angles = []
    for s_idx, h_idx, k_idx, a_idx in ((5, 11, 13, 15), (6, 12, 14, 16)):
        c_s = float(confs[s_idx]) if confs is not None else 1.0
        c_h = float(confs[h_idx]) if confs is not None else 1.0
        c_k = float(confs[k_idx]) if confs is not None else 1.0
        c_a = float(confs[a_idx]) if confs is not None else 1.0
        if (
            _is_valid_pt(kps[h_idx], c_h, min_conf)
            and _is_valid_pt(kps[k_idx], c_k, min_conf)
            and _is_valid_pt(kps[a_idx], c_a, min_conf)
        ):
            ang = _joint_angle(kps[h_idx][:2], kps[k_idx][:2], kps[a_idx][:2])
            if ang is not None:
                knee_angles.append(ang)
        if (
            _is_valid_pt(kps[s_idx], c_s, min_conf)
            and _is_valid_pt(kps[h_idx], c_h, min_conf)
            and _is_valid_pt(kps[k_idx], c_k, min_conf)
        ):
            ang = _joint_angle(kps[s_idx][:2], kps[h_idx][:2], kps[k_idx][:2])
            if ang is not None:
                hip_angles.append(ang)
    mean_knee = float(np.mean(knee_angles)) if knee_angles else None
    mean_hip = float(np.mean(hip_angles)) if hip_angles else None
    return mean_knee, mean_hip


def _pair_spread(
    kps: np.ndarray,
    confs: np.ndarray | None,
    i: int,
    j: int,
    scale: float,
    min_conf: float = 0.20,
) -> float:
    ci = float(confs[i]) if confs is not None else 1.0
    cj = float(confs[j]) if confs is not None else 1.0
    if _is_valid_pt(kps[i], ci, min_conf) and _is_valid_pt(kps[j], cj, min_conf):
        return float(np.clip(abs(float(kps[i][0]) - float(kps[j][0])) / max(scale, 1.0), 0.0, 2.5))
    return 0.0


def extract_posture_features(
    box: tuple[float, float, float, float],
    kps_xy: np.ndarray,
    kps_conf: np.ndarray | None,
    frame_w: int,
    frame_h: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract 32 resolution-invariant biomechanical features from one detection."""
    x, y, w, h = [float(v) for v in box]
    w = max(w, 4.0)
    h = max(h, 4.0)
    fw = float(max(frame_w, 1))
    fh = float(max(frame_h, 1))

    kps = np.asarray(kps_xy, dtype=np.float64)
    confs = np.asarray(kps_conf, dtype=np.float64) if kps_conf is not None else None

    aspect = float(np.clip(w / h, 0.15, 4.5))
    log_aspect = float(math.log(aspect))

    head, head_c = _head_point(kps, confs)
    sh, sh_c = _pair_point(kps, confs, 5, 6)
    hip, hip_c = _pair_point(kps, confs, 11, 12)
    knee, knee_c = _pair_point(kps, confs, 13, 14)
    ankle, ankle_c = _pair_point(kps, confs, 15, 16)

    has_torso = float(sh is not None and hip is not None)
    has_knee = float(knee is not None)
    has_ankle = float(ankle is not None)
    clipped_bottom = float((y + h) >= 0.96 * fh)

    if sh is not None and hip is not None:
        torso_len = float(np.linalg.norm(sh - hip))
    elif head is not None and hip is not None:
        torso_len = float(0.72 * np.linalg.norm(head - hip))
    else:
        torso_len = 0.36 * max(w, h)
    torso_len = max(torso_len, 0.14 * max(w, h), 6.0)

    # Torso tilt from upright vertical (0 = upright, 90 = horizontal, >90 = inverted)
    if sh is not None and hip is not None:
        dx = float(sh[0] - hip[0])
        dy = float(hip[1] - sh[1])
        torso_angle = float(math.degrees(math.atan2(abs(dx), dy)))
    elif head is not None and hip is not None:
        dx = float(head[0] - hip[0])
        dy = float(hip[1] - head[1])
        torso_angle = float(math.degrees(math.atan2(abs(dx), dy)))
    else:
        torso_angle = float(math.degrees(math.atan2(w * 0.65, h)))

    # Full-body axis angle (from lowest reliable lower-body point up to head/shoulder)
    top_pt = head if head is not None else sh
    bot_pt = ankle if ankle is not None else (knee if knee is not None else hip)
    if top_pt is not None and bot_pt is not None and np.linalg.norm(bot_pt - top_pt) > 4.0:
        fdx = float(top_pt[0] - bot_pt[0])
        fdy = float(bot_pt[1] - top_pt[1])
        full_body_angle = float(math.degrees(math.atan2(abs(fdx), fdy)))
    else:
        full_body_angle = torso_angle

    if head is not None and hip is not None:
        head_above_hip = float(np.clip((hip[1] - head[1]) / torso_len, -1.5, 2.2))
    elif sh is not None and hip is not None:
        head_above_hip = float(np.clip(((hip[1] - sh[1]) / torso_len) * 1.28, -1.5, 2.2))
    else:
        head_above_hip = float(np.clip(math.cos(math.radians(torso_angle)) * 1.1, -1.5, 2.2))

    head_in_box_y = float(np.clip((head[1] - y) / h, -0.2, 1.2)) if head is not None else 0.16
    sh_in_box_y = float(np.clip((sh[1] - y) / h, -0.2, 1.2)) if sh is not None else 0.25
    hip_in_box_y = float(np.clip((hip[1] - y) / h, -0.2, 1.2)) if hip is not None else 0.56
    knee_in_box_y = float(np.clip((knee[1] - y) / h, -0.2, 1.2)) if knee is not None else 0.74
    ankle_in_box_y = float(np.clip((ankle[1] - y) / h, -0.2, 1.2)) if ankle is not None else 0.92

    torso_to_box_h = float(np.clip(torso_len / h, 0.05, 3.0))
    torso_to_box_w = float(np.clip(torso_len / w, 0.05, 3.0))

    if hip is not None and knee is not None:
        thigh_dy = float(np.clip((knee[1] - hip[1]) / torso_len, -1.5, 2.0))
        thigh_dx = float(np.clip(abs(knee[0] - hip[0]) / torso_len, 0.0, 2.0))
    else:
        # Neutral defaults conditioned on aspect/torso orientation if knees are occluded
        thigh_dy = 0.25 if (torso_angle < 40 and torso_to_box_h > 0.45 and clipped_bottom < 0.5) else 0.80
        thigh_dx = 0.35

    if knee is not None and ankle is not None:
        shin_dy = float(np.clip((ankle[1] - knee[1]) / torso_len, -1.5, 2.0))
        shin_dx = float(np.clip(abs(ankle[0] - knee[0]) / torso_len, 0.0, 2.0))
    else:
        shin_dy = 0.85 if torso_angle < 45 else 0.10
        shin_dx = 0.20 if torso_angle < 45 else 0.80

    if hip is not None and ankle is not None:
        leg_dy = float(np.clip((ankle[1] - hip[1]) / torso_len, -1.5, 3.0))
    elif hip is not None and knee is not None:
        leg_dy = float(np.clip(thigh_dy + (0.85 if torso_angle < 45 else 0.05), -1.5, 3.0))
    else:
        leg_dy = 1.65 if torso_angle < 45 and torso_to_box_h < 0.42 else 0.90

    knee_angle, hip_angle = _best_side_angles(kps, confs)
    if knee_angle is None:
        # Estimate smoothly if occluded
        if torso_angle > 55:
            knee_angle = 155.0
        elif thigh_dy < 0.48:
            knee_angle = 95.0
        else:
            knee_angle = 170.0
    if hip_angle is None:
        if torso_angle > 55:
            hip_angle = 155.0
        elif thigh_dy < 0.48:
            hip_angle = 100.0
        else:
            hip_angle = 170.0

    sh_y_rel = sh_in_box_y
    hip_y_rel = hip_in_box_y
    knee_y_rel = knee_in_box_y
    ankle_y_rel = ankle_in_box_y
    nose_y_rel = head_in_box_y

    sh_spread = _pair_spread(kps, confs, 5, 6, max(w, torso_len))
    hip_spread = _pair_spread(kps, confs, 11, 12, max(w, torso_len))
    knee_spread = _pair_spread(kps, confs, 13, 14, max(w, torso_len))
    ankle_spread = _pair_spread(kps, confs, 15, 16, max(w, torso_len))

    vec = np.asarray(
        [
            aspect,
            log_aspect,
            torso_angle / 180.0,
            full_body_angle / 180.0,
            head_above_hip,
            head_in_box_y,
            hip_in_box_y,
            sh_in_box_y,
            torso_to_box_h,
            torso_to_box_w,
            thigh_dy,
            thigh_dx,
            shin_dy,
            shin_dx,
            leg_dy,
            knee_angle / 180.0,
            hip_angle / 180.0,
            ankle_in_box_y,
            knee_in_box_y,
            has_torso,
            has_knee,
            has_ankle,
            clipped_bottom,
            sh_y_rel,
            hip_y_rel,
            knee_y_rel,
            ankle_y_rel,
            nose_y_rel,
            sh_spread,
            hip_spread,
            knee_spread,
            ankle_spread,
        ],
        dtype=np.float32,
    )

    # Approximate full body height scale for resolution-invariant velocity normalization
    body_scale_px = max(torso_len * 3.1, max(w, h), 20.0)
    head_y_px = float(head[1]) if head is not None else float(y + 0.15 * h)
    hip_y_px = float(hip[1]) if hip is not None else float(y + 0.55 * h)
    center_y_px = float(y + 0.5 * h)
    center_x_px = float(x + 0.5 * w)

    info = {
        "aspect_ratio": round(aspect, 3),
        "torso_angle": round(torso_angle, 1),
        "full_body_angle": round(full_body_angle, 1),
        "knee_angle": round(knee_angle, 1),
        "hip_angle": round(hip_angle, 1),
        "head_above_hip": round(head_above_hip, 3),
        "thigh_dy": round(thigh_dy, 3),
        "leg_dy": round(leg_dy, 3),
        "torso_to_box_h": round(torso_to_box_h, 3),
        "has_torso": bool(has_torso),
        "has_knee": bool(has_knee),
        "has_ankle": bool(has_ankle),
        "clipped_bottom": bool(clipped_bottom),
        "body_scale_px": body_scale_px,
        "head_y_norm": head_y_px / fh,
        "hip_y_norm": hip_y_px / fh,
        "center_y_norm": center_y_px / fh,
        "center_x_norm": center_x_px / fw,
        "head_y_body": head_y_px / body_scale_px,
        "hip_y_body": hip_y_px / body_scale_px,
        "box_bottom_norm": (y + h) / fh,
    }
    return vec, info


def heuristic_posture_probs(info: dict[str, Any]) -> dict[str, float]:
    """Transparent biomechanical fallback probabilities over POSTURE_CLASSES."""
    ta = info["torso_angle"]
    fba = info["full_body_angle"]
    aspect = info["aspect_ratio"]
    thigh_dy = info["thigh_dy"]
    leg_dy = info["leg_dy"]
    knee_ang = info["knee_angle"]
    hip_ang = info["hip_angle"]
    head_hip = info["head_above_hip"]
    has_knee = info["has_knee"]
    t_box_h = info["torso_to_box_h"]
    clipped = info["clipped_bottom"]

    scores = {"standing": 0.05, "sitting": 0.05, "sleeping": 0.05, "bending": 0.05}

    # Horizontal / lying / sleeping cues
    if ta >= 54 or fba >= 60 or aspect >= 1.05:
        scores["sleeping"] += 3.0 + (ta - 50) * 0.05 + max(0.0, aspect - 0.9) * 1.5
    if head_hip < 0.38 and aspect > 0.85:
        scores["sleeping"] += 1.5

    # Upright vs bent
    if ta < 38 and head_hip > 0.55 and aspect < 1.05:
        if has_knee:
            if thigh_dy < 0.50 or knee_ang < 136 or (hip_ang < 136 and leg_dy < 1.40):
                scores["sitting"] += 3.2
            else:
                scores["standing"] += 3.2
        else:
            if t_box_h > 0.50 and not clipped:
                scores["sitting"] += 2.2
            else:
                scores["standing"] += 2.4

    # Bending forward while standing
    if 30 <= ta <= 65 and leg_dy > 0.95 and aspect < 1.05 and knee_ang > 125:
        scores["bending"] += 2.6

    total = sum(scores.values())
    return {k: v / total for k, v in scores.items()}


class TemporalStateTracker:
    """Smooths live posture labels and computes spatio-temporal features for fall detection."""

    def __init__(self, window_seconds: float = 2.6, ema_alpha: float = 0.42):
        self.window_seconds = window_seconds
        self.ema_alpha = ema_alpha
        self.obs: deque[dict[str, Any]] = deque(maxlen=120)
        self.ema_probs: dict[str, float] = {k: 0.25 for k in POSTURE_CLASSES}
        self.current_posture: str = "none"
        self.posture_conf: float = 0.0
        self.candidate_posture: str = "none"
        self.candidate_streak: int = 0
        self.fall_streak: int = 0

    def reset(self) -> None:
        self.obs.clear()
        self.ema_probs = {k: 0.25 for k in POSTURE_CLASSES}
        self.current_posture = "none"
        self.posture_conf = 0.0
        self.candidate_posture = "none"
        self.candidate_streak = 0
        self.fall_streak = 0

    def update(
        self,
        now: float,
        vec: np.ndarray,
        info: dict[str, Any],
        posture_clf: Any | None = None,
        fall_clf: Any | None = None,
    ) -> dict[str, Any]:
        # 1. Single-frame posture probabilities
        if posture_clf is not None:
            try:
                probs_arr = posture_clf.predict_proba([vec])[0]
                classes = [str(c) for c in posture_clf.classes_]
                raw_probs = {c: float(p) for c, p in zip(classes, probs_arr)}
                for c in POSTURE_CLASSES:
                    raw_probs.setdefault(c, 0.0)
            except Exception:
                raw_probs = heuristic_posture_probs(info)
        else:
            raw_probs = heuristic_posture_probs(info)

        # Blend with transparent biomechanical guardrail so extreme horizontal or upright
        # geometry never gets misclassified if a custom model has small sample count.
        heur = heuristic_posture_probs(info)
        blended = {k: 0.82 * raw_probs[k] + 0.18 * heur[k] for k in POSTURE_CLASSES}

        if self.current_posture == "none":
            self.ema_probs = dict(blended)
        else:
            a = self.ema_alpha
            self.ema_probs = {k: a * blended[k] + (1.0 - a) * self.ema_probs[k] for k in POSTURE_CLASSES}

        best_label = max(POSTURE_CLASSES, key=lambda k: self.ema_probs[k])
        best_prob = float(self.ema_probs[best_label])

        # Hysteresis: require 2 consecutive agreeing updates before switching label
        if self.current_posture == "none":
            self.current_posture = best_label
            self.posture_conf = best_prob
        elif best_label == self.current_posture:
            self.candidate_posture = best_label
            self.candidate_streak = 0
            self.posture_conf = best_prob
        else:
            if best_label == self.candidate_posture:
                self.candidate_streak += 1
            else:
                self.candidate_posture = best_label
                self.candidate_streak = 1
            if self.candidate_streak >= 2 or best_prob >= 0.78:
                self.current_posture = best_label
                self.posture_conf = best_prob
                self.candidate_streak = 0

        # 2. Record temporal observation
        self.obs.append(
            {
                "t": float(now),
                "info": info,
                "probs": dict(raw_probs),
                "posture": self.current_posture,
            }
        )
        cutoff = now - self.window_seconds
        while len(self.obs) > 2 and self.obs[0]["t"] < cutoff:
            self.obs.popleft()

        # 3. Extract temporal features and evaluate fall probability
        t_feats, t_meta = self.extract_temporal_features()
        fall_prob, rule_fall = self._evaluate_fall(t_feats, t_meta, info, fall_clf)

        return {
            "posture": self.current_posture,
            "posture_label": POSTURE_LABELS.get(self.current_posture, self.current_posture.title()),
            "posture_confidence": round(self.posture_conf, 3),
            "posture_probs": {k: round(v, 3) for k, v in self.ema_probs.items()},
            "fall_prob": round(fall_prob, 3),
            "fall_candidate": rule_fall,
            "temporal_meta": t_meta,
        }

    def extract_temporal_features(self) -> tuple[np.ndarray, dict[str, float]]:
        items = list(self.obs)
        if len(items) < 2:
            info = items[-1]["info"]
            vec = np.array(
                [
                    info["torso_angle"] / 180.0,
                    info["torso_angle"] / 180.0,
                    0.0,
                    0.0,
                    info["aspect_ratio"],
                    info["aspect_ratio"],
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    info["head_above_hip"],
                    info["leg_dy"],
                    0.0,
                    0.5,
                    0.5 if info["torso_angle"] > 50 else 0.0,
                    0.0,
                ],
                dtype=np.float32,
            )
            return vec, {
                "pre_ta": info["torso_angle"],
                "post_ta": info["torso_angle"],
                "delta_ta": 0.0,
                "max_tilt_rate": 0.0,
                "peak_head_down_body": 0.0,
                "peak_center_down_frame": 0.0,
                "total_head_drop_body": 0.0,
                "post_motion": 0.0,
                "duration": 0.0,
            }

        n = len(items)
        split_pre = max(1, int(n * 0.40))
        split_post = max(split_pre, int(n * 0.60))
        pre = items[:split_pre]
        post = items[split_post:] if split_post < n else items[-1:]

        pre_ta = float(np.mean([it["info"]["torso_angle"] for it in pre]))
        post_ta = float(np.mean([it["info"]["torso_angle"] for it in post]))
        delta_ta = post_ta - pre_ta

        pre_asp = float(np.mean([it["info"]["aspect_ratio"] for it in pre]))
        post_asp = float(np.mean([it["info"]["aspect_ratio"] for it in post]))
        delta_asp = post_asp - pre_asp

        pre_head_y = float(np.mean([it["info"]["head_y_body"] for it in pre]))
        post_head_y = float(np.mean([it["info"]["head_y_body"] for it in post]))
        total_head_drop_body = post_head_y - pre_head_y

        pre_hip_y = float(np.mean([it["info"]["hip_y_body"] for it in pre]))
        post_hip_y = float(np.mean([it["info"]["hip_y_body"] for it in post]))
        total_hip_drop_body = post_hip_y - pre_hip_y

        max_tilt_rate = 0.0
        peak_head_down = 0.0
        peak_hip_down = 0.0
        peak_center_down_frame = 0.0

        for i in range(1, n):
            dt = items[i]["t"] - items[i - 1]["t"]
            if dt < 0.02:
                continue
            # Also look across ~0.25s span to reduce single-frame jitter
            j = i - 1
            while j > 0 and (items[i]["t"] - items[j]["t"]) < 0.22:
                j -= 1
            span = max(items[i]["t"] - items[j]["t"], 0.04)

            a_i = items[i]["info"]
            a_j = items[j]["info"]

            tilt_rate = (a_i["torso_angle"] - a_j["torso_angle"]) / span
            if tilt_rate > max_tilt_rate:
                max_tilt_rate = tilt_rate

            # Normalize vertical change by average body scale in those frames
            avg_scale = 0.5 * (a_i["body_scale_px"] + a_j["body_scale_px"])
            dh_head = (a_i["head_y_norm"] - a_j["head_y_norm"]) / max(span, 0.04)
            dh_hip = (a_i["hip_y_norm"] - a_j["hip_y_norm"]) / max(span, 0.04)
            dh_cen = (a_i["center_y_norm"] - a_j["center_y_norm"]) / max(span, 0.04)

            head_body_rate = (a_i["head_y_body"] - a_j["head_y_body"]) / span
            hip_body_rate = (a_i["hip_y_body"] - a_j["hip_y_body"]) / span

            # Smooth with frame-normalized drop if body_scale fluctuates during collapse
            head_rate = max(head_body_rate, dh_head * 1.45)
            hip_rate = max(hip_body_rate, dh_hip * 1.45)

            if head_rate > peak_head_down:
                peak_head_down = head_rate
            if hip_rate > peak_hip_down:
                peak_hip_down = hip_rate
            if dh_cen > peak_center_down_frame:
                peak_center_down_frame = dh_cen

        post_head_hip = float(np.mean([it["info"]["head_above_hip"] for it in post]))
        post_leg_dy = float(np.mean([it["info"]["leg_dy"] for it in post]))

        if len(post) >= 2:
            motions = []
            for k in range(1, len(post)):
                dt = max(post[k]["t"] - post[k - 1]["t"], 0.03)
                dx = post[k]["info"]["center_x_norm"] - post[k - 1]["info"]["center_x_norm"]
                dy = post[k]["info"]["center_y_norm"] - post[k - 1]["info"]["center_y_norm"]
                motions.append(math.hypot(dx, dy) / dt)
            post_motion = float(np.mean(motions))
        else:
            post_motion = 0.0

        pre_upright = float(
            np.mean([it["probs"].get("standing", 0.0) + it["probs"].get("sitting", 0.0) for it in pre])
        )
        post_horiz = float(np.mean([it["probs"].get("sleeping", 0.0) for it in post]))
        duration = float(items[-1]["t"] - items[0]["t"])

        vec = np.asarray(
            [
                pre_ta / 180.0,
                post_ta / 180.0,
                delta_ta / 180.0,
                np.clip(max_tilt_rate / 180.0, -2.0, 4.0),
                pre_asp,
                post_asp,
                delta_asp,
                np.clip(total_head_drop_body, -2.0, 3.0),
                np.clip(total_hip_drop_body, -2.0, 3.0),
                np.clip(peak_head_down, 0.0, 6.0),
                np.clip(peak_hip_down, 0.0, 6.0),
                np.clip(peak_center_down_frame, 0.0, 4.0),
                post_head_hip,
                post_leg_dy,
                np.clip(post_motion, 0.0, 4.0),
                pre_upright,
                post_horiz,
                np.clip(duration, 0.0, 5.0),
            ],
            dtype=np.float32,
        )
        meta = {
            "pre_ta": round(pre_ta, 1),
            "post_ta": round(post_ta, 1),
            "delta_ta": round(delta_ta, 1),
            "max_tilt_rate": round(max_tilt_rate, 1),
            "peak_head_down_body": round(peak_head_down, 3),
            "peak_center_down_frame": round(peak_center_down_frame, 3),
            "total_head_drop_body": round(total_head_drop_body, 3),
            "post_motion": round(post_motion, 3),
            "duration": round(duration, 2),
        }
        return vec, meta

    def _evaluate_fall(
        self,
        t_vec: np.ndarray,
        meta: dict[str, float],
        info: dict[str, Any],
        fall_clf: Any | None,
    ) -> tuple[float, bool]:
        # Hard biomechanical prerequisites so sitting upright or sleeping peacefully NEVER triggers fall:
        # 1. Current body must actually be collapsed / horizontal / low-head (not sitting upright!)
        is_collapsed_now = (
            info["torso_angle"] >= 46.0
            or info["full_body_angle"] >= 54.0
            or info["aspect_ratio"] >= 0.94
            or info["head_above_hip"] <= 0.42
        )
        if not is_collapsed_now or meta["duration"] < 0.45:
            return 0.0, False

        # 2. Must show genuine rapid downward motion OR rapid torso tilt (separates Fall from Sleeping)
        rapid_drop = (
            meta["peak_head_down_body"] >= 0.55
            or meta["peak_center_down_frame"] >= 0.38
            or meta["total_head_drop_body"] >= 0.28
        )
        rapid_tilt = meta["max_tilt_rate"] >= 48.0 or (meta["delta_ta"] >= 28.0 and meta["duration"] <= 2.4)
        dynamic_event = rapid_drop or (rapid_tilt and meta["post_ta"] >= 48.0)

        if not dynamic_event:
            # Gradually lying down to sleep -> low fall probability
            return 0.08, False

        if fall_clf is not None:
            try:
                probs = fall_clf.predict_proba([t_vec])[0]
                classes = [str(c) for c in fall_clf.classes_]
                if "fall" in classes:
                    p_fall = float(probs[classes.index("fall")])
                else:
                    p_fall = float(probs[-1])
            except Exception:
                p_fall = 0.78 if (rapid_drop and rapid_tilt) else 0.45
        else:
            p_fall = 0.82 if (rapid_drop and (rapid_tilt or info["torso_angle"] >= 52)) else 0.40

        is_fall = bool(p_fall >= 0.62 and is_collapsed_now and dynamic_event)
        return p_fall, is_fall
