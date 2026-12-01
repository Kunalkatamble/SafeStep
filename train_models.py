"""Train and cross-validate SafeStep posture and temporal fall classifiers."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pose_engine import (
    POSTURE_CLASSES,
    POSTURE_FEATURE_NAMES,
    TEMPORAL_FEATURE_NAMES,
    TemporalStateTracker,
    extract_posture_features,
    heuristic_posture_probs,
)

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

RESOLUTIONS = [(640, 480), (854, 480), (1280, 720), (1920, 1080)]


def _rot_y(pts: np.ndarray, yaw_deg: float) -> np.ndarray:
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    r = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return pts @ r.T


def _rot_x(pts: np.ndarray, pitch_deg: float) -> np.ndarray:
    a = math.radians(pitch_deg)
    c, s = math.cos(a), math.sin(a)
    r = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    return pts @ r.T


def _rot_z(pts: np.ndarray, roll_deg: float) -> np.ndarray:
    a = math.radians(roll_deg)
    c, s = math.cos(a), math.sin(a)
    r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return pts @ r.T


def _build_3d_pose(
    rng: np.random.Generator,
    posture: str,
    torso_tilt_override: float | None = None,
) -> np.ndarray:
    """Return (17, 3) COCO joints in meters, origin near mid-ankle/ground, Y up."""
    pts = np.zeros((17, 3), dtype=np.float64)
    sw = rng.uniform(0.18, 0.23)  # half shoulder width
    hw = rng.uniform(0.11, 0.15)  # half hip width

    if posture == "standing":
        stride = rng.uniform(-0.18, 0.18)
        lean = rng.uniform(-8.0, 8.0) if torso_tilt_override is None else torso_tilt_override
        ankle_l = np.array([-hw, 0.05, stride])
        ankle_r = np.array([hw, 0.05, -stride])
        knee_l = np.array([-hw, 0.48, stride * 0.55 + rng.uniform(-0.03, 0.03)])
        knee_r = np.array([hw, 0.48, -stride * 0.55 + rng.uniform(-0.03, 0.03)])
        hip_l = np.array([-hw, 0.90, 0.0])
        hip_r = np.array([hw, 0.90, 0.0])

        torso_h = rng.uniform(0.46, 0.54)
        rad = math.radians(lean)
        sh_z = math.sin(rad) * torso_h
        sh_y = 0.90 + math.cos(rad) * torso_h
        sh_l = np.array([-sw, sh_y, sh_z])
        sh_r = np.array([sw, sh_y, sh_z])

        arm_raise_l = rng.uniform(-0.25, 0.35)
        arm_raise_r = rng.uniform(-0.25, 0.35)
        elb_l = sh_l + np.array([-0.06, -0.26 + arm_raise_l * 0.3, 0.06 + arm_raise_l * 0.2])
        elb_r = sh_r + np.array([0.06, -0.26 + arm_raise_r * 0.3, 0.06 + arm_raise_r * 0.2])
        wri_l = elb_l + np.array([-0.02, -0.22 + arm_raise_l * 0.35, 0.10 + arm_raise_l * 0.2])
        wri_r = elb_r + np.array([0.02, -0.22 + arm_raise_r * 0.35, 0.10 + arm_raise_r * 0.2])

        head_c = np.array([0.0, sh_y + 0.18, sh_z + 0.02])

    elif posture == "sitting":
        slouch = rng.uniform(-8.0, 18.0) if torso_tilt_override is None else torso_tilt_override
        seat_h = rng.uniform(0.42, 0.52)
        thigh_len = rng.uniform(0.38, 0.46)
        shin_len = rng.uniform(0.36, 0.44)
        hip_l = np.array([-hw, seat_h, 0.0])
        hip_r = np.array([hw, seat_h, 0.0])
        knee_drop = rng.uniform(-0.04, 0.10)
        knee_l = np.array([-hw * 1.05, seat_h - knee_drop, thigh_len])
        knee_r = np.array([hw * 1.05, seat_h - knee_drop, thigh_len])
        tuck = rng.uniform(-0.06, 0.10)
        ankle_l = np.array([-hw, max(0.04, seat_h - knee_drop - shin_len), thigh_len - tuck])
        ankle_r = np.array([hw, max(0.04, seat_h - knee_drop - shin_len), thigh_len - tuck])

        torso_h = rng.uniform(0.46, 0.54)
        rad = math.radians(slouch)
        sh_z = math.sin(rad) * torso_h
        sh_y = seat_h + math.cos(rad) * torso_h
        sh_l = np.array([-sw, sh_y, sh_z])
        sh_r = np.array([sw, sh_y, sh_z])
        elb_l = sh_l + np.array([-0.04, -0.24, 0.12])
        elb_r = sh_r + np.array([0.04, -0.24, 0.12])
        wri_l = elb_l + np.array([0.04, -0.05, 0.22])
        wri_r = elb_r + np.array([-0.04, -0.05, 0.22])
        head_c = np.array([0.0, sh_y + 0.18, sh_z + 0.03])

    elif posture == "bending":
        bend_deg = rng.uniform(38.0, 68.0) if torso_tilt_override is None else torso_tilt_override
        ankle_l = np.array([-hw, 0.05, 0.0])
        ankle_r = np.array([hw, 0.05, 0.0])
        knee_l = np.array([-hw, 0.46, 0.04])
        knee_r = np.array([hw, 0.46, 0.04])
        hip_l = np.array([-hw, 0.86, -0.06])
        hip_r = np.array([hw, 0.86, -0.06])

        torso_h = rng.uniform(0.46, 0.54)
        rad = math.radians(bend_deg)
        sh_z = -0.06 + math.sin(rad) * torso_h
        sh_y = 0.86 + math.cos(rad) * torso_h
        sh_l = np.array([-sw, sh_y, sh_z])
        sh_r = np.array([sw, sh_y, sh_z])
        elb_l = sh_l + np.array([0.0, -0.24, 0.06])
        elb_r = sh_r + np.array([0.0, -0.24, 0.06])
        wri_l = elb_l + np.array([0.0, -0.24, 0.05])
        wri_r = elb_r + np.array([0.0, -0.24, 0.05])
        head_c = np.array([0.0, sh_y + math.cos(rad) * 0.16, sh_z + math.sin(rad) * 0.16])

    else:  # sleeping / lying horizontally
        bed_h = rng.uniform(0.05, 0.45)
        curl = rng.uniform(0.0, 0.28)
        # Lying mostly along X axis (left/right) or Z axis (towards/away camera)
        direction = 1.0 if rng.random() < 0.5 else -1.0
        tilt = rng.uniform(-14.0, 14.0) if torso_tilt_override is None else (torso_tilt_override - 90.0)
        rad = math.radians(tilt)
        hip_c = np.array([0.0, bed_h + 0.10, 0.0])
        hip_l = hip_c + np.array([0.0, 0.0, -hw * 0.8])
        hip_r = hip_c + np.array([0.0, 0.0, hw * 0.8])
        sh_c = hip_c + np.array([direction * 0.50 * math.cos(rad), 0.50 * math.sin(rad) + rng.uniform(0.0, 0.07), 0.0])
        sh_l = sh_c + np.array([0.0, 0.03, -sw * 0.9])
        sh_r = sh_c + np.array([0.0, 0.03, sw * 0.9])
        head_c = sh_c + np.array([direction * 0.18 * math.cos(rad), 0.04 + 0.18 * math.sin(rad), 0.0])
        knee_l = hip_l + np.array([-direction * (0.40 - curl * 0.4), curl * 0.18, 0.05])
        knee_r = hip_r + np.array([-direction * (0.40 - curl * 0.4), curl * 0.15, 0.08])
        ankle_l = knee_l + np.array([-direction * 0.38, -curl * 0.15, -0.02])
        ankle_r = knee_r + np.array([-direction * 0.38, -curl * 0.12, -0.02])
        elb_l = sh_l + np.array([-direction * 0.15, 0.02, -0.10])
        elb_r = sh_r + np.array([-direction * 0.15, 0.02, 0.10])
        wri_l = elb_l + np.array([direction * 0.12, 0.02, 0.08])
        wri_r = elb_r + np.array([direction * 0.12, 0.02, -0.08])

    pts[0] = head_c + np.array([0.0, 0.0, 0.04])
    pts[1] = head_c + np.array([-0.03, 0.03, 0.04])
    pts[2] = head_c + np.array([0.03, 0.03, 0.04])
    pts[3] = head_c + np.array([-0.07, 0.01, 0.0])
    pts[4] = head_c + np.array([0.07, 0.01, 0.0])
    pts[5], pts[6] = sh_l, sh_r
    pts[7], pts[8] = elb_l, elb_r
    pts[9], pts[10] = wri_l, wri_r
    pts[11], pts[12] = hip_l, hip_r
    pts[13], pts[14] = knee_l, knee_r
    pts[15], pts[16] = ankle_l, ankle_r
    return pts


def _project_to_2d(
    rng: np.random.Generator,
    pts3d: np.ndarray,
    frame_w: int,
    frame_h: int,
    yaw_deg: float,
    pitch_deg: float,
    scale_rel: float,
    cx_rel: float,
    cy_rel: float,
    jitter_px: float = 2.0,
    occlude_lower: bool = False,
) -> tuple[tuple[float, float, float, float], np.ndarray, np.ndarray]:
    """Project 3D COCO skeleton onto 2D image plane with realistic camera perspective."""
    p = _rot_y(pts3d, yaw_deg)
    p = _rot_x(p, pitch_deg)

    # Perspective divide (camera at z = +dist)
    cam_dist = rng.uniform(2.6, 5.2)
    z = np.clip(cam_dist - p[:, 2], 1.2, 12.0)
    proj_x = p[:, 0] / z
    proj_y = -p[:, 1] / z  # Y-up in 3D -> Y-down in image

    # Map normalized meter-ish projection to pixels
    px_scale = frame_h * scale_rel * cam_dist / 1.75
    kps_xy = np.stack([cx_rel * frame_w + proj_x * px_scale, cy_rel * frame_h + proj_y * px_scale], axis=1)

    confs = rng.uniform(0.65, 0.98, size=17)
    if occlude_lower:
        confs[13:17] = rng.uniform(0.02, 0.14, size=4)
        kps_xy[13:17] = 0.0

    # Random small keypoint jitter
    valid_mask = confs >= 0.20
    kps_xy[valid_mask] += rng.normal(0.0, jitter_px, size=(int(np.sum(valid_mask)), 2))

    # Bounding box from valid keypoints with realistic padding
    pts_valid = kps_xy[valid_mask]
    x1 = float(np.min(pts_valid[:, 0])) - 0.08 * px_scale
    y1 = float(np.min(pts_valid[:, 1])) - 0.10 * px_scale
    x2 = float(np.max(pts_valid[:, 0])) + 0.08 * px_scale
    y2 = float(np.max(pts_valid[:, 1])) + 0.08 * px_scale

    x1 = max(0.0, min(frame_w - 10.0, x1))
    y1 = max(0.0, min(frame_h - 10.0, y1))
    x2 = max(x1 + 16.0, min(float(frame_w), x2))
    y2 = max(y1 + 16.0, min(float(frame_h), y2))

    box = (x1, y1, x2 - x1, y2 - y1)
    return box, kps_xy, confs


def generate_posture_dataset(samples_per_class: int = 1600, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []

    for cls in POSTURE_CLASSES:
        for _ in range(samples_per_class):
            fw, fh = RESOLUTIONS[int(rng.integers(0, len(RESOLUTIONS)))]
            pts3d = _build_3d_pose(rng, cls)
            if cls == "sleeping":
                # Keep sleeping visible from wide range of horizontal views, plus foreshortened views
                yaw = rng.uniform(-180.0, 180.0)
                if abs(abs(yaw) - 90.0) < 22.0 and rng.random() < 0.55:
                    yaw += 35.0
                pitch = rng.uniform(8.0, 38.0)
                occlude_lower = rng.random() < 0.12
            elif cls == "sitting":
                yaw = rng.uniform(-110.0, 110.0)
                pitch = rng.uniform(0.0, 26.0)
                occlude_lower = rng.random() < 0.22  # desk/table occlusion
            elif cls == "bending":
                # Bending is easiest/clearest in oblique/side view, also front
                yaw = rng.choice([-1.0, 1.0]) * rng.uniform(20.0, 105.0)
                pitch = rng.uniform(2.0, 24.0)
                occlude_lower = False
            else:  # standing
                yaw = rng.uniform(-180.0, 180.0)
                pitch = rng.uniform(-5.0, 24.0)
                occlude_lower = False

            scale_rel = rng.uniform(0.32, 0.88)
            cx_rel = rng.uniform(0.25, 0.75)
            cy_rel = rng.uniform(0.60, 0.88) if cls != "sleeping" else rng.uniform(0.45, 0.80)
            jitter = rng.uniform(1.0, 4.0) * (fh / 720.0)

            box, kps_xy, confs = _project_to_2d(
                rng,
                pts3d,
                fw,
                fh,
                yaw,
                pitch,
                scale_rel,
                cx_rel,
                cy_rel,
                jitter_px=jitter,
                occlude_lower=occlude_lower,
            )
            vec, _ = extract_posture_features(box, kps_xy, confs, fw, fh)
            X_list.append(vec)
            y_list.append(cls)

    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list)


def _simulate_temporal_sequence(
    rng: np.random.Generator,
    kind: str,
    posture_clf: VotingClassifier,
) -> np.ndarray:
    """Simulate a 2.5-second (13 frames @ 5 Hz) 3D trajectory and extract temporal features."""
    fw, fh = RESOLUTIONS[int(rng.integers(0, len(RESOLUTIONS)))]
    yaw = rng.uniform(-130.0, 130.0)
    pitch = rng.uniform(4.0, 28.0)
    scale_rel = rng.uniform(0.35, 0.82)
    cx_rel = rng.uniform(0.28, 0.72)
    cy_rel = rng.uniform(0.65, 0.85)
    jitter = rng.uniform(1.0, 3.0) * (fh / 720.0)

    n_frames = 13
    dt = 0.20
    tracker = TemporalStateTracker(window_seconds=2.6)

    stand_pts = _build_3d_pose(rng, "standing")
    sit_pts = _build_3d_pose(rng, "sitting")
    bend_pts = _build_3d_pose(rng, "bending")
    sleep_pts = _build_3d_pose(rng, "sleeping")

    # Build a fallen 3D pose on the floor (y ~ 0.08)
    fall_pts = _build_3d_pose(rng, "sleeping")
    fall_pts[:, 1] -= np.min(fall_pts[:, 1]) - 0.05  # right on floor

    seq_vecs = []
    seq_infos = []
    seq_times = []
    for step in range(n_frames):
        t = step * dt
        u = step / (n_frames - 1)

        if kind == "fall_from_stand":
            if u < 0.30:
                pts = stand_pts
            elif u < 0.62:
                alpha = ((u - 0.30) / 0.32) ** 1.4
                pts = (1.0 - alpha) * stand_pts + alpha * fall_pts
            else:
                pts = fall_pts + rng.normal(0.0, 0.008, size=fall_pts.shape)

        elif kind == "fall_from_sit":
            if u < 0.35:
                pts = sit_pts
            elif u < 0.68:
                alpha = ((u - 0.35) / 0.33) ** 1.3
                pts = (1.0 - alpha) * sit_pts + alpha * fall_pts
            else:
                pts = fall_pts + rng.normal(0.0, 0.008, size=fall_pts.shape)

        elif kind == "sit_down_fast":
            if u < 0.35:
                pts = stand_pts
            elif u < 0.65:
                alpha = (u - 0.35) / 0.30
                pts = (1.0 - alpha) * stand_pts + alpha * sit_pts
            else:
                pts = sit_pts

        elif kind == "lie_down_sleep":
            if u < 0.15:
                pts = sit_pts
            elif u < 0.85:
                alpha = (u - 0.15) / 0.70
                pts = (1.0 - alpha) * sit_pts + alpha * sleep_pts
            else:
                pts = sleep_pts

        elif kind == "already_sleeping":
            pts = sleep_pts + rng.normal(0.0, 0.006, size=sleep_pts.shape)

        elif kind == "bend_and_recover":
            if u < 0.25:
                pts = stand_pts
            elif u < 0.60:
                alpha = (u - 0.25) / 0.35
                pts = (1.0 - alpha) * stand_pts + alpha * bend_pts
            else:
                alpha = (u - 0.60) / 0.40
                pts = (1.0 - alpha) * bend_pts + alpha * stand_pts

        else:  # standing_walking
            pts = stand_pts + rng.normal(0.0, 0.015, size=stand_pts.shape)

        box, kps_xy, confs = _project_to_2d(
            rng, pts, fw, fh, yaw, pitch, scale_rel, cx_rel, cy_rel, jitter_px=jitter
        )
        vec, info = extract_posture_features(box, kps_xy, confs, fw, fh)
        seq_vecs.append(vec)
        seq_infos.append(info)
        seq_times.append(t)

    try:
        probs_batch = posture_clf.predict_proba(np.asarray(seq_vecs, dtype=np.float32))
        classes = [str(c) for c in posture_clf.classes_]
    except Exception:
        probs_batch = None
        classes = []

    t_vec = None
    for idx in range(n_frames):
        info = seq_infos[idx]
        if probs_batch is not None:
            raw_probs = {c: float(p) for c, p in zip(classes, probs_batch[idx])}
        else:
            raw_probs = heuristic_posture_probs(info)
        tracker.obs.append(
            {"t": seq_times[idx], "info": info, "probs": raw_probs, "posture": max(raw_probs, key=raw_probs.get)}
        )
        t_vec, _ = tracker.extract_temporal_features()

    assert t_vec is not None
    return t_vec


def generate_fall_dataset(
    posture_clf: VotingClassifier,
    samples_per_group: int = 750,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []

    fall_kinds = ["fall_from_stand", "fall_from_sit"]
    non_fall_kinds = ["sit_down_fast", "lie_down_sleep", "already_sleeping", "bend_and_recover", "standing_walking"]

    for _ in range(samples_per_group):
        kind = fall_kinds[int(rng.integers(0, len(fall_kinds)))]
        X_list.append(_simulate_temporal_sequence(rng, kind, posture_clf))
        y_list.append("fall")

    for _ in range(samples_per_group):
        kind = non_fall_kinds[int(rng.integers(0, len(non_fall_kinds)))]
        X_list.append(_simulate_temporal_sequence(rng, kind, posture_clf))
        y_list.append("normal")

    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list)


def build_posture_ensemble() -> VotingClassifier:
    rf = RandomForestClassifier(
        n_estimators=80, max_depth=16, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=1
    )
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=350, early_stopping=True, random_state=42),
    )
    return VotingClassifier(estimators=[("rf", rf), ("mlp", mlp)], voting="soft", weights=[1, 1])


def build_fall_ensemble() -> VotingClassifier:
    rf = RandomForestClassifier(
        n_estimators=70, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=1
    )
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(48, 24), max_iter=350, early_stopping=True, random_state=42),
    )
    return VotingClassifier(estimators=[("rf", rf), ("mlp", mlp)], voting="soft", weights=[1, 1])


def train_and_save() -> dict:
    print("Generating multi-resolution 3D-projected posture dataset...", flush=True)
    X_pos, y_pos = generate_posture_dataset(samples_per_class=1600, seed=42)
    posture_clf = build_posture_ensemble()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pos_pred = cross_val_predict(posture_clf, X_pos, y_pos, cv=skf)
    pos_report = classification_report(y_pos, y_pos_pred, output_dict=True)
    pos_cm = confusion_matrix(y_pos, y_pos_pred, labels=list(POSTURE_CLASSES)).tolist()
    print(f"Posture 5-fold CV accuracy: {pos_report['accuracy']:.4f}", flush=True)
    print(classification_report(y_pos, y_pos_pred, digits=4), flush=True)

    posture_clf.fit(X_pos, y_pos)
    joblib.dump(
        {
            "model": posture_clf,
            "classes": list(POSTURE_CLASSES),
            "feature_names": POSTURE_FEATURE_NAMES,
            "cv_accuracy": round(float(pos_report["accuracy"]), 4),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        },
        MODELS_DIR / "posture_classifier.joblib",
    )

    print("Generating temporal fall-vs-ADL dataset...", flush=True)
    X_fall, y_fall = generate_fall_dataset(posture_clf, samples_per_group=800, seed=123)
    fall_clf = build_fall_ensemble()
    y_fall_pred = cross_val_predict(fall_clf, X_fall, y_fall, cv=skf)
    fall_report = classification_report(y_fall, y_fall_pred, output_dict=True)
    fall_cm = confusion_matrix(y_fall, y_fall_pred, labels=["normal", "fall"]).tolist()
    print(f"Fall 5-fold CV accuracy: {fall_report['accuracy']:.4f}", flush=True)
    print(classification_report(y_fall, y_fall_pred, digits=4), flush=True)

    fall_clf.fit(X_fall, y_fall)
    joblib.dump(
        {
            "model": fall_clf,
            "classes": ["normal", "fall"],
            "feature_names": TEMPORAL_FEATURE_NAMES,
            "cv_accuracy": round(float(fall_report["accuracy"]), 4),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        },
        MODELS_DIR / "fall_classifier.joblib",
    )

    summary = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "posture_model": {
            "classes": list(POSTURE_CLASSES),
            "samples": int(len(y_pos)),
            "cv_accuracy": round(float(pos_report["accuracy"]), 4),
            "macro_f1": round(float(pos_report["macro avg"]["f1-score"]), 4),
            "confusion_matrix": pos_cm,
        },
        "fall_model": {
            "classes": ["normal", "fall"],
            "samples": int(len(y_fall)),
            "cv_accuracy": round(float(fall_report["accuracy"]), 4),
            "fall_precision": round(float(fall_report["fall"]["precision"]), 4),
            "fall_recall": round(float(fall_report["fall"]["recall"]), 4),
            "fall_f1": round(float(fall_report["fall"]["f1-score"]), 4),
            "confusion_matrix": fall_cm,
        },
    }
    (MODELS_DIR / "model_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved trained models and report to models/.")
    return summary


if __name__ == "__main__":
    train_and_save()
