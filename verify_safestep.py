"""End-to-end verification of SafeStep models, API endpoints, and multi-resolution pose pipeline."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import app as safestep_app  # noqa: E402
from pose_engine import TemporalStateTracker, extract_posture_features  # noqa: E402
from train_models import _build_3d_pose, _project_to_2d  # noqa: E402
from wound_blood_detector import WoundBloodDetector  # noqa: E402


def verify_wound_blood_detector() -> None:
    rng = np.random.default_rng(7)
    box = (100, 40, 220, 400)

    # Helper: create realistic skin patch inside person ROI (BGR warm skin tone ~ B:130, G:160, R:205)
    def make_person_frame(skin_noise: bool = True) -> np.ndarray:
        frame = np.full((480, 640, 3), 40, dtype=np.uint8)
        frame[40:440, 100:320] = (128, 158, 204)
        if skin_noise:
            noise = rng.integers(-6, 7, size=(400, 220, 3), dtype=np.int16)
            frame[40:440, 100:320] = np.clip(frame[40:440, 100:320].astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return frame

    # Case A: Clean skin -> clear
    det = WoundBloodDetector(model_path=safestep_app.WB_MODEL_FILE)
    assert det.clf is not None, "WoundBlood classifier not loaded!"
    clean = make_person_frame()
    for _ in range(4):
        res = det.analyze(clean, box)
    assert not res["blood_detected"] and not res["wound_detected"], f"False positive on clean skin: {res}"

    # Case B: Large solid red shirt (>35% of ROI) -> rejected as clothing
    det.reset()
    shirt = make_person_frame()
    shirt[180:430, 110:310] = (20, 25, 175)
    for _ in range(4):
        res = det.analyze(shirt, box)
    assert not res["blood_detected"] and not res["wound_detected"], f"False positive on red shirt: {res}"

    # Case C: Localized textured blood patch on skin -> blood_detected
    det.reset()
    blood_f = make_person_frame()
    cv2.circle(blood_f, (210, 240), 22, (12, 16, 145), -1)
    cv2.circle(blood_f, (215, 244), 11, (8, 10, 95), -1)
    for _ in range(4):
        res = det.analyze(blood_f, box)
    assert res["blood_detected"], f"Missed blood patch: {res}"

    # Case D: Localized textured abrasion/wound on skin -> wound_detected
    det.reset()
    wound_f = make_person_frame()
    cv2.ellipse(wound_f, (205, 250), (18, 12), 15, 0, 360, (42, 52, 158), -1)
    cv2.line(wound_f, (192, 248), (218, 254), (24, 28, 105), 3)
    for _ in range(4):
        res = det.analyze(wound_f, box)
    assert res["wound_detected"] or res["blood_detected"], f"Missed wound patch: {res}"

    # Case E: Linear cut/laceration streak on darker skin -> wound_detected
    det.reset()
    cut_f = np.full((480, 640, 3), 40, dtype=np.uint8)
    cut_f[40:440, 100:320] = (78, 106, 148)
    cv2.line(cut_f, (185, 220), (235, 232), (56, 68, 168), 8)
    cv2.line(cut_f, (185, 220), (235, 232), (24, 28, 112), 3)
    for _ in range(4):
        res = det.analyze(cut_f, box)
    assert res["wound_detected"] or res["blood_detected"], f"Missed linear cut on darker skin: {res}"

    # Case F: Mouth/lips area masked out by face keypoints -> clear
    det.reset()
    face_f = make_person_frame()
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros(17, dtype=np.float32)
    kps[0], confs[0] = (210, 110), 0.95  # nose
    kps[1], confs[1] = (195, 92), 0.95   # L eye
    kps[2], confs[2] = (225, 92), 0.95   # R eye (eye_dist=30 -> mouth ~ (210, 132))
    cv2.ellipse(face_f, (210, 132), (14, 7), 0, 0, 360, (25, 30, 165), -1)
    for _ in range(4):
        res = det.analyze(face_f, box, kps, confs)
    assert not res["blood_detected"] and not res["wound_detected"], f"False positive on mouth/lips: {res}"
    print("Wound & Blood Detector tests: 6/6 passed (clean, red shirt, blood, abrasion, linear cut, lip mask)")


def main() -> None:
    client = TestClient(safestep_app.app)

    r_home = client.get("/")
    assert r_home.status_code == 200 and "SafeStep" in r_home.text
    r_health = client.get("/api/health").json()
    print("Health:", r_health)
    assert r_health["posture_model_ready"] and r_health["fall_model_ready"] and r_health["wound_blood_model_ready"]

    # Contacts API add / test / delete round-trip
    rc = client.post("/api/contacts", json={"name": "Test Caregiver", "relation": "Family", "phone": "+91 99999 00000", "email": ""})
    assert rc.status_code == 200 and rc.json()["ok"]
    cid = rc.json()["contact"]["id"]
    rt = client.post("/api/contacts/test")
    assert rt.status_code == 200 and len(rt.json()["dispatched"]) >= 1
    rd = client.delete(f"/api/contacts/{cid}")
    assert rd.status_code == 200 and rd.json()["ok"]
    safestep_app.monitor.message_log.clear()

    for q in ("480p", "720p", "1080p", "auto"):
        rs = client.post("/api/settings", json={"quality": q, "wound_blood_screening": True})
        assert rs.status_code == 200 and rs.json()["quality"] == q
    status_data = client.get("/api/status").json()
    assert "blood_detected" in status_data and "prediction_history" in status_data
    verify_wound_blood_detector()

    posture_clf = safestep_app.monitor.posture_clf
    fall_clf = safestep_app.monitor.fall_clf
    rng = np.random.default_rng(2026)

    resolutions = {
        "480p": (854, 480),
        "720p": (1280, 720),
        "1080p": (1920, 1080),
    }
    scenarios = [
        ("standing_steady", "standing", False),
        ("sitting_steady", "sitting", False),
        ("sleeping_steady", "sleeping", False),
        ("bending_steady", "bending", False),
        ("sit_down_fast", "sitting", False),
        ("lie_down_slow_sleep", "sleeping", False),
        ("fall_from_standing", "fall", True),
    ]

    passed = 0
    total = 0
    for res_name, (fw, fh) in resolutions.items():
        for scen_name, expected, expect_fall in scenarios:
            for trial in range(8):
                tracker = TemporalStateTracker(window_seconds=2.6)
                yaw = rng.uniform(-110, 110)
                pitch = rng.uniform(5, 25)
                stand_p = _build_3d_pose(rng, "standing")
                sit_p = _build_3d_pose(rng, "sitting")
                sleep_p = _build_3d_pose(rng, "sleeping")
                bend_p = _build_3d_pose(rng, "bending")
                fall_p = _build_3d_pose(rng, "sleeping")
                fall_p[:, 1] -= np.min(fall_p[:, 1]) - 0.05

                last_out = None
                fall_hits = 0
                for step in range(15):
                    t = step * 0.20
                    u = step / 14.0
                    if scen_name == "standing_steady":
                        pts = stand_p
                    elif scen_name == "sitting_steady":
                        pts = sit_p
                    elif scen_name == "sleeping_steady":
                        pts = sleep_p
                    elif scen_name == "bending_steady":
                        pts = bend_p
                    elif scen_name == "sit_down_fast":
                        if u < 0.3:
                            pts = stand_p
                        elif u > 0.6:
                            pts = sit_p
                        else:
                            a = (u - 0.3) / 0.3
                            pts = (1 - a) * stand_p + a * sit_p
                    elif scen_name == "lie_down_slow_sleep":
                        if u < 0.1:
                            pts = sit_p
                        elif u > 0.85:
                            pts = sleep_p
                        else:
                            a = (u - 0.1) / 0.75
                            pts = (1 - a) * sit_p + a * sleep_p
                    else:
                        if u < 0.25:
                            pts = stand_p
                        elif u > 0.55:
                            pts = fall_p
                        else:
                            a = ((u - 0.25) / 0.30) ** 1.4
                            pts = (1 - a) * stand_p + a * fall_p

                    box, kps_xy, confs = _project_to_2d(
                        rng, pts, fw, fh, yaw, pitch, 0.58, 0.5, 0.72, jitter_px=1.8 * (fh / 720.0)
                    )
                    vec, info = extract_posture_features(box, kps_xy, confs, fw, fh)
                    last_out = tracker.update(t, vec, info, posture_clf=posture_clf, fall_clf=fall_clf)
                    if last_out["fall_candidate"]:
                        fall_hits += 1

                total += 1
                if expect_fall:
                    ok = fall_hits >= 2
                else:
                    ok = (last_out["posture"] == expected) and (fall_hits == 0)

                if ok:
                    passed += 1
                else:
                    print(
                        f"MISMATCH [{res_name}] {scen_name} trial={trial}: "
                        f"posture={last_out['posture']} fall_hits={fall_hits} fall_prob={last_out['fall_prob']}"
                    )

    print(f"Multi-resolution scenario test: {passed}/{total} passed ({100.0 * passed / total:.1f}%)")
    assert passed / total >= 0.96, "Accuracy below 96%!"

    safestep_app.monitor.load_pose()
    assert safestep_app.monitor.model is not None, safestep_app.monitor.model_error
    for res_name, (fw, fh) in resolutions.items():
        dummy = np.zeros((fh, fw, 3), dtype=np.uint8)
        imgsz = safestep_app.monitor._inference_imgsz(fh)
        t0 = time.perf_counter()
        _ = safestep_app.monitor.model.track(
            dummy, persist=False, verbose=False, conf=0.25, imgsz=imgsz, classes=[0], device="cpu"
        )
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"YOLOv8n-pose CPU inference [{res_name} {fw}x{fh}, imgsz={imgsz}]: {ms:.1f} ms")


if __name__ == "__main__":
    main()
