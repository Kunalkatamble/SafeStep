"""Train and cross-validate the SafeStep Wound & Blood visual screening classifier."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from wound_blood_detector import (
    WOUND_BLOOD_CLASSES,
    WOUND_BLOOD_FEATURE_NAMES,
    build_candidate_mask,
    extract_region_features,
)

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
WB_MODEL_FILE = MODELS_DIR / "wound_blood_classifier.joblib"
REPORT_FILE = MODELS_DIR / "model_report.json"

# Six diverse skin tones in BGR (fair, light, warm medium, olive/tan, brown, deep brown)
SKIN_TONES_BGR = [
    (184, 206, 236),
    (162, 188, 224),
    (128, 158, 204),
    (102, 136, 182),
    (78, 106, 148),
    (56, 78, 114),
]


def _render_candidate_patch(rng: np.random.Generator, cls: str) -> np.ndarray | None:
    """Render diverse realistic lesion, blood, and hard-negative scenes and extract 24 features."""
    pw, ph = 220, 320
    roi_area = float(pw * ph)
    skin_bgr = np.asarray(SKIN_TONES_BGR[int(rng.integers(0, len(SKIN_TONES_BGR)))], dtype=np.float32)

    # Simulate indoor lighting & webcam white-balance variation
    light_scale = rng.uniform(0.70, 1.15)
    wb_shift = rng.uniform(0.92, 1.08, size=3).astype(np.float32)
    skin_arr = np.clip(skin_bgr * light_scale * wb_shift, 22, 245).astype(np.uint8)

    bg = tuple(int(v) for v in rng.integers(32, 115, size=3))
    img = np.full((ph, pw, 3), bg, dtype=np.uint8)
    img[20:300, 30:190] = skin_arr

    # Natural skin micro-texture
    noise = rng.integers(-6, 7, size=(ph, pw, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cx = int(rng.integers(68, 152))
    cy = int(rng.integers(75, 245))

    if cls == "normal":
        kind = int(rng.integers(0, 4))
        if kind == 0:
            # Large red/maroon shirt or sweater covering lower torso
            shirt_bgr = (
                int(rng.integers(12, 48)),
                int(rng.integers(14, 48)),
                int(rng.integers(135, 215)),
            )
            y_top = int(rng.integers(85, 140))
            img[y_top:ph - 8, 10:pw - 10] = shirt_bgr
        elif kind == 1:
            # Red graphic / logo / cushion on clothing (no skin surround)
            img[100:ph - 10, 10:pw - 10] = (44, 48, 60)
            cy_c = int(rng.integers(150, 255))
            rw, rh = int(rng.integers(24, 58)), int(rng.integers(18, 44))
            cv2.rectangle(
                img,
                (cx - rw // 2, cy_c - rh // 2),
                (cx + rw // 2, cy_c + rh // 2),
                (int(rng.integers(18, 45)), int(rng.integers(20, 50)), int(rng.integers(175, 232))),
                -1,
            )
        elif kind == 2:
            # Soft warm lighting / mild blush / flush on skin
            flush = np.clip(skin_arr.astype(np.int16) + np.array([-12, -10, 22]), 0, 255).tolist()
            overlay = img.copy()
            cv2.ellipse(overlay, (cx, cy), (int(rng.integers(18, 34)), int(rng.integers(14, 26))), 0, 0, 360, flush, -1)
            img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
        else:
            # Skin shadow / crease / watch band (darker luminance, not red lesion)
            shad = np.clip(skin_arr.astype(np.int16) - np.array([28, 28, 24]), 0, 255).tolist()
            cv2.ellipse(img, (cx, cy), (int(rng.integers(14, 28)), int(rng.integers(8, 16))), rng.uniform(0, 180), 0, 360, shad, -1)

    elif cls == "wound":
        w_kind = int(rng.integers(0, 4))
        if w_kind == 0:
            # Superficial scrape / abrasion (raw pinkish-red dermis + granular spots)
            rx, ry = int(rng.integers(12, 26)), int(rng.integers(8, 17))
            ang = float(rng.uniform(0, 180))
            outer = (int(rng.integers(45, 78)), int(rng.integers(52, 86)), int(rng.integers(148, 198)))
            inner = (int(rng.integers(26, 48)), int(rng.integers(32, 54)), int(rng.integers(112, 156)))
            cv2.ellipse(img, (cx, cy), (rx, ry), ang, 0, 360, outer, -1)
            for _ in range(int(rng.integers(4, 10))):
                ox, oy = int(rng.integers(-rx + 2, rx - 1)), int(rng.integers(-ry + 2, ry - 1))
                cv2.circle(img, (cx + ox, cy + oy), int(rng.integers(1, 4)), inner, -1)
        elif w_kind == 1:
            # Linear cut / laceration (thin elongated streak on skin)
            length = int(rng.integers(22, 48))
            ang_rad = float(rng.uniform(0, np.pi))
            dx, dy = int(round(np.cos(ang_rad) * length * 0.5)), int(round(np.sin(ang_rad) * length * 0.5))
            inflamed = (int(rng.integers(48, 78)), int(rng.integers(56, 86)), int(rng.integers(148, 190)))
            cut_core = (int(rng.integers(18, 36)), int(rng.integers(20, 40)), int(rng.integers(92, 138)))
            cv2.line(img, (cx - dx, cy - dy), (cx + dx, cy + dy), inflamed, int(rng.integers(6, 10)))
            cv2.line(img, (cx - dx, cy - dy), (cx + dx, cy + dy), cut_core, int(rng.integers(2, 4)))
        elif w_kind == 2:
            # Crusted / scabbed wound (brownish-red center + raw pink margin)
            rx, ry = int(rng.integers(11, 22)), int(rng.integers(9, 18))
            ang = float(rng.uniform(0, 180))
            margin = (int(rng.integers(46, 72)), int(rng.integers(56, 84)), int(rng.integers(150, 192)))
            scab = (int(rng.integers(20, 40)), int(rng.integers(28, 48)), int(rng.integers(88, 128)))
            cv2.ellipse(img, (cx, cy), (rx, ry), ang, 0, 360, margin, -1)
            cv2.ellipse(img, (cx, cy), (max(4, rx - 4), max(3, ry - 4)), ang, 0, 360, scab, -1)
        else:
            # Bruised laceration with irregular jagged border
            rx, ry = int(rng.integers(12, 24)), int(rng.integers(8, 16))
            raw = (int(rng.integers(38, 66)), int(rng.integers(42, 68)), int(rng.integers(132, 178)))
            dark = (int(rng.integers(24, 42)), int(rng.integers(22, 42)), int(rng.integers(86, 126)))
            for _ in range(4):
                ox, oy = int(rng.integers(-6, 7)), int(rng.integers(-5, 6))
                cv2.ellipse(img, (cx + ox, cy + oy), (rx // 2 + 4, ry // 2 + 3), rng.uniform(0, 180), 0, 360, raw, -1)
            cv2.line(img, (cx - rx // 2, cy), (cx + rx // 2, cy + 3), dark, 3)

    else:  # blood
        if rng.random() < 0.35:
            img[110:ph - 10, 15:pw - 15] = (52, 58, 70)  # clothing/floor surface
        r_main = int(rng.integers(12, 30))
        blood_outer = (int(rng.integers(6, 22)), int(rng.integers(8, 24)), int(rng.integers(128, 190)))
        blood_core = (int(rng.integers(3, 14)), int(rng.integers(5, 15)), int(rng.integers(72, 118)))
        cv2.circle(img, (cx, cy), r_main, blood_outer, -1)
        cv2.circle(img, (cx + int(rng.integers(-4, 5)), cy + int(rng.integers(-4, 5))), max(5, r_main // 2), blood_core, -1)
        for _ in range(int(rng.integers(2, 5))):
            sx = cx + int(rng.integers(-r_main - 10, r_main + 11))
            sy = cy + int(rng.integers(-r_main - 10, r_main + 11))
            cv2.circle(img, (sx, sy), int(rng.integers(3, 8)), blood_outer, -1)

    if rng.random() < 0.55:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.4, 0.8))

    hsv, lab, ycrcb, lap, skin_mask, cand_mask = build_candidate_mask(img)
    n_c, _, stats_c, _ = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
    if n_c <= 1:
        return None
    best_idx = 1 + int(np.argmax(stats_c[1:, cv2.CC_STAT_AREA]))
    bx, by, bw, bh, area = [int(v) for v in stats_c[best_idx]]
    if area < 16:
        return None
    return extract_region_features(img, hsv, lab, ycrcb, lap, skin_mask, cand_mask, bx, by, bw, bh, area, roi_area)


def train_wound_blood(samples_per_class: int = 1800, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []
    for cls in WOUND_BLOOD_CLASSES:
        collected = 0
        attempts = 0
        while collected < samples_per_class and attempts < samples_per_class * 6:
            attempts += 1
            feat = _render_candidate_patch(rng, cls)
            if feat is not None:
                X_list.append(feat)
                y_list.append(cls)
                collected += 1

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list)

    rf = RandomForestClassifier(
        n_estimators=100, max_depth=16, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=1
    )
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=380, early_stopping=True, random_state=42),
    )
    clf = VotingClassifier(estimators=[("rf", rf), ("mlp", mlp)], voting="soft", weights=[1, 1])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(clf, X, y, cv=skf)
    rep = classification_report(y, y_pred, output_dict=True)
    cm = confusion_matrix(y, y_pred, labels=list(WOUND_BLOOD_CLASSES)).tolist()
    print(f"Wound/Blood 5-fold CV accuracy ({len(y)} samples): {rep['accuracy']:.4f}", flush=True)
    print(classification_report(y, y_pred, digits=4), flush=True)

    clf.fit(X, y)
    joblib.dump(
        {
            "model": clf,
            "classes": list(WOUND_BLOOD_CLASSES),
            "feature_names": WOUND_BLOOD_FEATURE_NAMES,
            "cv_accuracy": round(float(rep["accuracy"]), 4),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        },
        WB_MODEL_FILE,
    )

    existing = {}
    if REPORT_FILE.exists():
        try:
            existing = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing["wound_blood_model"] = {
        "classes": list(WOUND_BLOOD_CLASSES),
        "samples": int(len(y)),
        "cv_accuracy": round(float(rep["accuracy"]), 4),
        "macro_f1": round(float(rep["macro avg"]["f1-score"]), 4),
        "confusion_matrix": cm,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    REPORT_FILE.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return existing["wound_blood_model"]


if __name__ == "__main__":
    train_wound_blood()
