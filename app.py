"""SafeStep — Multi-Resolution Elderly Fall & Posture Detection Backend."""

from __future__ import annotations

import csv
import io
import json
import os
import threading
import time
import urllib.request
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

from pose_engine import (  # noqa: E402
    POSTURE_CLASSES,
    POSTURE_LABELS,
    SKELETON_EDGES,
    TemporalStateTracker,
    extract_posture_features,
)
from wound_blood_detector import WoundBloodDetector  # noqa: E402

CFG_FILE = ROOT / "config.json"
CFG = json.loads(CFG_FILE.read_text(encoding="utf-8"))
DATA_DIR = ROOT / "datasets"
DATA_DIR.mkdir(exist_ok=True)
CUSTOM_DATA_FILE = DATA_DIR / "custom_sequences.jsonl"
CONTACTS_FILE = DATA_DIR / "emergency_contacts.json"
NOTIF_CFG_FILE = DATA_DIR / "notification_config.json"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
POSE_WEIGHTS = MODELS_DIR / "yolov8n-pose.pt"
POSTURE_MODEL_FILE = MODELS_DIR / "posture_classifier.joblib"
FALL_MODEL_FILE = MODELS_DIR / "fall_classifier.joblib"
WB_MODEL_FILE = MODELS_DIR / "wound_blood_classifier.joblib"
REPORT_FILE = MODELS_DIR / "model_report.json"

SEQUENCE_SECONDS = 5.0
SAMPLE_INTERVAL = 0.20

QUALITY_PRESETS: dict[str, tuple[int, int, int]] = {
    "auto": (1280, 720, 640),
    "480p": (854, 480, 480),
    "720p": (1280, 720, 640),
    "1080p": (1920, 1080, 640),
    "1440p": (2560, 1440, 640),
}

POSTURE_BGR: dict[str, tuple[int, int, int]] = {
    "standing": (125, 200, 60),
    "sitting": (235, 175, 55),
    "sleeping": (235, 130, 165),
    "bending": (45, 170, 245),
    "fall": (68, 68, 240),
}

ALL_RECORD_LABELS = (*POSTURE_CLASSES, "fall")


def _reset_tracker(model: Any) -> None:
    try:
        pred = getattr(model, "predictor", None)
        if pred and getattr(pred, "trackers", None):
            for tr in pred.trackers:
                tr.reset()
    except Exception:
        pass


class Monitor:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.cap: cv2.VideoCapture | None = None

        self.running = False
        self.camera_ok = False
        self.frame: bytes | None = None
        self.source = "webcam"  # "webcam" | "video"
        self.video_path: Path | None = None
        self.quality = str(CFG["camera"].get("quality", "auto")).lower()
        if self.quality not in QUALITY_PRESETS:
            self.quality = "auto"
        self.camera_index = int(CFG["camera"].get("index", 0))
        self.show_skeleton = bool(CFG["pose"].get("show_skeleton", True))
        self.wound_blood_enabled = bool(CFG["pose"].get("wound_blood_screening", True))

        self.state = "IDLE"
        self.message = "Ready to monitor"
        self.person = False
        self.posture = "none"
        self.posture_label = POSTURE_LABELS["none"]
        self.posture_confidence = 0.0
        self.posture_probs: dict[str, float] = {k: 0.0 for k in POSTURE_CLASSES}
        self.tilt: float | None = None
        self.knee_angle: float | None = None
        self.fall_probability = 0.0

        self.wb_detector = WoundBloodDetector(model_path=WB_MODEL_FILE)
        self.blood_detected = False
        self.wound_detected = False
        self.blood_confidence = 0.0
        self.wound_confidence = 0.0
        self.wb_status = "standby"
        self.last_wb_alert = 0.0
        self.wb_alert_until = 0.0
        self.alert_kind = "none"  # "none" | "fall" | "injury"
        self.contacts: list[dict[str, Any]] = self._load_contacts()
        self.webhook_url: str = self._load_webhook()
        self.message_log: list[dict[str, Any]] = []

        self.fps = 0.0
        self.camera_fps = 0.0
        self.actual_width = 0
        self.actual_height = 0
        self.detect_count = 0

        self.mode = "Pose model checking"
        self.model: Any = None
        self.model_attempt = False
        self.model_error = ""
        self.inference_error = ""

        self.posture_clf: Any = None
        self.fall_clf: Any = None
        self.model_report: dict[str, Any] = {}
        self.classifier_error = ""

        self.tracker = TemporalStateTracker(window_seconds=2.6, ema_alpha=0.42)
        self.prediction_history: deque[dict[str, Any]] = deque(maxlen=60)
        self._last_hist_t = 0.0
        self.alerts: list[dict[str, Any]] = []
        self.activity_log: list[dict[str, Any]] = []
        self.last_alert = 0.0
        self.alert_until = 0.0
        self.alert_acknowledged = False
        self.alert_seq = 0
        self._last_logged_posture = "none"
        self._posture_stable_since = 0.0

        self.training: dict[str, Any] = {
            "active": False,
            "label": None,
            "started": 0.0,
            "frames": [],
            "temporal": None,
            "last_sample": 0.0,
            "duration": SEQUENCE_SECONDS,
            "last_result": "Pre-trained multi-resolution models active.",
        }
        self.load_classifiers()

    def load_classifiers(self) -> None:
        self.classifier_error = ""
        try:
            if POSTURE_MODEL_FILE.exists():
                loaded = joblib.load(POSTURE_MODEL_FILE)
                self.posture_clf = loaded["model"]
            if FALL_MODEL_FILE.exists():
                loaded_f = joblib.load(FALL_MODEL_FILE)
                self.fall_clf = loaded_f["model"]
            if REPORT_FILE.exists():
                self.model_report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
            self.wb_detector.load_model(WB_MODEL_FILE)
        except Exception as exc:
            self.classifier_error = str(exc)[:200]

    def _load_contacts(self) -> list[dict[str, Any]]:
        if CONTACTS_FILE.exists():
            try:
                data = json.loads(CONTACTS_FILE.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
            except Exception:
                pass
        return []

    def _save_contacts(self) -> None:
        CONTACTS_FILE.write_text(json.dumps(self.contacts, indent=2), encoding="utf-8")

    def _load_webhook(self) -> str:
        if NOTIF_CFG_FILE.exists():
            try:
                return str(json.loads(NOTIF_CFG_FILE.read_text(encoding="utf-8")).get("webhook_url", ""))
            except Exception:
                pass
        return ""

    def set_webhook(self, url: str) -> dict[str, Any]:
        cleaned = url.strip()
        if cleaned and not (cleaned.startswith("https://") or cleaned.startswith("http://")):
            return {"ok": False, "error": "Webhook URL must start with http:// or https://"}
        self.webhook_url = cleaned
        NOTIF_CFG_FILE.write_text(json.dumps({"webhook_url": cleaned}, indent=2), encoding="utf-8")
        return {"ok": True, "webhook_url": self.webhook_url}

    def add_contact(self, name: str, relation: str, phone: str, email: str) -> dict[str, Any]:
        n = name.strip()
        p = phone.strip()
        e = email.strip()
        r = relation.strip() or "Caregiver"
        if not n:
            return {"ok": False, "error": "Contact name is required."}
        if not p and not e:
            return {"ok": False, "error": "Enter a phone number or email address."}
        item = {"id": uuid.uuid4().hex[:8], "name": n, "relation": r, "phone": p, "email": e}
        self.contacts.append(item)
        self._save_contacts()
        return {"ok": True, "contact": item, "contacts": self.contacts}

    def remove_contact(self, cid: str) -> dict[str, Any]:
        before = len(self.contacts)
        self.contacts = [c for c in self.contacts if c.get("id") != cid]
        if len(self.contacts) != before:
            self._save_contacts()
        return {"ok": True, "contacts": self.contacts}

    def dispatch_emergency_messages(self, event_title: str, detail: str, is_test: bool = False) -> list[dict[str, Any]]:
        now_str = time.strftime("%H:%M:%S")
        msg_text = f"SOS ALERT (SafeStep): {event_title} — {detail} at {now_str}."
        if not self.contacts:
            entry = {
                "time": now_str,
                "recipient": "No contacts configured",
                "target": "Add a caregiver contact below",
                "message": msg_text,
                "status": "No contacts",
            }
            self.message_log.insert(0, entry)
            self.message_log = self.message_log[:20]
            return [entry]

        sent_entries = []
        for c in self.contacts:
            target = c.get("phone") or c.get("email") or "—"
            status = "Webhook sending…" if self.webhook_url else ("Simulated SMS/Alert (local)" if not is_test else "Test Alert Queued (local)")
            entry = {
                "time": now_str,
                "recipient": f"{c['name']} ({c.get('relation', 'Caregiver')})",
                "target": target,
                "message": msg_text,
                "status": status,
            }
            self.message_log.insert(0, entry)
            sent_entries.append(entry)
        self.message_log = self.message_log[:20]

        if self.webhook_url:
            url = self.webhook_url
            payload = json.dumps({"title": f"SafeStep: {event_title}", "message": msg_text, "contacts": self.contacts}).encode("utf-8")

            def _send_webhook() -> None:
                try:
                    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=5):
                        pass
                    for ent in sent_entries:
                        ent["status"] = "Webhook delivered"
                except Exception as exc:
                    for ent in sent_entries:
                        ent["status"] = f"Webhook error: {str(exc)[:50]}"

            threading.Thread(target=_send_webhook, daemon=True, name="safestep-webhook").start()
        return sent_entries

    def load_pose(self) -> None:
        with self.lock:
            if self.model is not None:
                return
            self.model_attempt = True
            if not POSE_WEIGHTS.exists():
                self.model_error = "Pose weights missing. Run download_pose_weights.bat."
                self.mode = "Pose weights missing"
                return
            try:
                from ultralytics import YOLO

                self.model = YOLO(str(POSE_WEIGHTS))
                self.mode = "YOLOv8n Pose"
                self.model_error = ""
            except Exception as exc:
                self.model_error = f"Pose load error: {str(exc)[:180]}"
                self.mode = "Pose load error"
                self.model = None

    def set_settings(
        self,
        quality: str | None = None,
        camera_index: int | None = None,
        show_skeleton: bool | None = None,
        wound_blood_screening: bool | None = None,
    ) -> dict[str, Any]:
        restart_needed = False
        if quality is not None:
            q = quality.lower().strip()
            if q not in QUALITY_PRESETS:
                return {"ok": False, "error": f"Unsupported quality '{quality}'. Use auto, 480p, 720p, or 1080p."}
            if q != self.quality:
                self.quality = q
                if self.running and self.source == "webcam":
                    restart_needed = True
        if camera_index is not None:
            idx = max(0, min(9, int(camera_index)))
            if idx != self.camera_index:
                self.camera_index = idx
                if self.running and self.source == "webcam":
                    restart_needed = True
        if show_skeleton is not None:
            self.show_skeleton = bool(show_skeleton)
        if wound_blood_screening is not None:
            self.wound_blood_enabled = bool(wound_blood_screening)
            if not self.wound_blood_enabled:
                self.wb_detector.reset()
                self.blood_detected = False
                self.wound_detected = False
                self.blood_confidence = 0.0
                self.wound_confidence = 0.0
                self.wb_status = "disabled"
                self.wb_alert_until = 0.0

        if restart_needed:
            self.halt()
            self.start(source="webcam")
        return {
            "ok": True,
            "quality": self.quality,
            "camera_index": self.camera_index,
            "show_skeleton": self.show_skeleton,
            "wound_blood_screening": self.wound_blood_enabled,
        }

    def start(self, source: str = "webcam", video_path: Path | None = None) -> dict[str, Any]:
        if source == "video" and video_path is not None:
            self.halt()
            self.source = "video"
            self.video_path = video_path
        elif self.worker and self.worker.is_alive():
            return {"ok": True, "message": "Monitoring is already running."}
        else:
            self.source = "webcam"

        self.stop_event.clear()
        self.tracker.reset()
        self.wb_detector.reset()
        self.alert_until = 0.0
        self.wb_alert_until = 0.0
        self.alert_kind = "none"
        self.alert_acknowledged = False
        self.blood_detected = False
        self.wound_detected = False
        self.blood_confidence = 0.0
        self.wound_confidence = 0.0
        self.wb_status = "standby" if self.wound_blood_enabled else "disabled"
        self.running = True
        self.camera_ok = False
        self.person = False
        self.posture = "none"
        self.posture_label = POSTURE_LABELS["none"]
        self.posture_confidence = 0.0
        self.state = "STARTING"
        self.message = "Opening test video…" if self.source == "video" else f"Opening webcam ({self.quality.upper()})…"
        if self.model is not None:
            _reset_tracker(self.model)

        self.worker = threading.Thread(target=self.loop, daemon=True, name="safestep-monitor")
        self.worker.start()
        return {"ok": True, "message": self.message}

    def halt(self) -> dict[str, Any]:
        self.running = False
        self.stop_event.set()
        cap = self.cap
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if self.worker and self.worker.is_alive() and threading.current_thread() != self.worker:
            self.worker.join(timeout=2.5)
        self.camera_ok = False
        self.person = False
        self.posture = "none"
        self.posture_label = POSTURE_LABELS["none"]
        self.posture_confidence = 0.0
        self.tilt = None
        self.knee_angle = None
        self.fall_probability = 0.0
        self.wb_detector.reset()
        self.blood_detected = False
        self.wound_detected = False
        self.blood_confidence = 0.0
        self.wound_confidence = 0.0
        self.wb_status = "standby" if self.wound_blood_enabled else "disabled"
        self.wb_alert_until = 0.0
        self.alert_kind = "none"
        self.state = "IDLE"
        self.message = "Monitoring stopped"
        with self.lock:
            self.frame = None
        return {"ok": True, "message": "Monitoring stopped"}

    def open_source(self) -> tuple[cv2.VideoCapture | None, np.ndarray | None]:
        if self.source == "video" and self.video_path and self.video_path.exists():
            cap = cv2.VideoCapture(str(self.video_path))
            if not cap.isOpened():
                cap.release()
                return None, None
            ok, probe = cap.read()
            if ok and probe is not None:
                self.actual_height, self.actual_width = probe.shape[:2]
                self.camera_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                if self.camera_fps <= 1.0 or self.camera_fps > 120.0:
                    self.camera_fps = 25.0
                self.cap = cap
                return cap, probe
            cap.release()
            return None, None

        target_w, target_h, _ = QUALITY_PRESETS.get(self.quality, (1280, 720, 640))
        idx = self.camera_index
        attempts: list[tuple[int, int]] = []
        if os.name == "nt":
            attempts.extend([(idx, cv2.CAP_DSHOW), (idx, cv2.CAP_MSMF)])
        attempts.extend([(idx, cv2.CAP_ANY)] + [(i, cv2.CAP_ANY) for i in range(4) if i != idx])

        res_fallbacks = [(target_w, target_h)]
        if self.quality == "480p":
            res_fallbacks.append((640, 480))

        for cam, backend in attempts:
            cap = cv2.VideoCapture(cam, backend)
            if not cap.isOpened():
                cap.release()
                continue
            if os.name == "nt" and backend == cv2.CAP_DSHOW:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            req_w, req_h = res_fallbacks[0]
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
            cap.set(cv2.CAP_PROP_FPS, int(CFG["camera"].get("fps", 30)))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, probe = cap.read()
            if ok and probe is not None:
                probe = self._apply_quality_scaling(probe)
                self.actual_height, self.actual_width = probe.shape[:2]
                self.camera_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                if self.camera_fps <= 1.0 or self.camera_fps > 120.0:
                    self.camera_fps = 30.0
                self.cap = cap
                return cap, probe
            cap.release()
        return None, None

    def _apply_quality_scaling(self, frame: np.ndarray) -> np.ndarray:
        """If an explicit lower preset (e.g. 480p/720p) is requested and hardware sends larger, downscale."""
        if self.quality == "auto":
            return frame
        _, target_h, _ = QUALITY_PRESETS[self.quality]
        h, w = frame.shape[:2]
        if h > target_h + 16 and self.quality in ("480p", "720p"):
            new_w = max(2, int(round(w * (target_h / h))))
            if new_w % 2 == 1:
                new_w += 1
            return cv2.resize(frame, (new_w, target_h), interpolation=cv2.INTER_AREA)
        return frame

    def _inference_imgsz(self, frame_h: int) -> int:
        if self.quality in QUALITY_PRESETS and self.quality != "auto":
            return QUALITY_PRESETS[self.quality][2]
        return 480 if frame_h <= 540 else int(CFG["pose"].get("image_size", 640))

    def draw_overlay(
        self,
        frame: np.ndarray,
        box: tuple[int, int, int, int],
        kps_xy: np.ndarray,
        kps_conf: np.ndarray | None,
        posture: str,
        confidence: float,
        alert: bool,
    ) -> None:
        fh, fw = frame.shape[:2]
        scale = max(0.55, min(2.0, fh / 720.0))
        thick = max(1, int(round(2 * scale)))

        key = "fall" if alert else posture
        color = POSTURE_BGR.get(key, (125, 200, 60))
        x, y, w, h = box
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw - 1, x + w), min(fh - 1, y + h)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick + 1)

        if self.show_skeleton and kps_xy is not None:
            line_t = max(1, int(round(2.5 * scale)))
            dot_r = max(2, int(round(4 * scale)))
            for a, b in SKELETON_EDGES:
                if a < len(kps_xy) and b < len(kps_xy):
                    ca = float(kps_conf[a]) if kps_conf is not None else 1.0
                    cb = float(kps_conf[b]) if kps_conf is not None else 1.0
                    pa, pb = kps_xy[a][:2], kps_xy[b][:2]
                    if ca >= 0.20 and cb >= 0.20 and (pa[0] > 1 or pa[1] > 1) and (pb[0] > 1 or pb[1] > 1):
                        cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (245, 225, 90), line_t, cv2.LINE_AA)
            for idx, pt in enumerate(kps_xy):
                c = float(kps_conf[idx]) if kps_conf is not None else 1.0
                if c >= 0.20 and (pt[0] > 1 or pt[1] > 1):
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), dot_r, (255, 255, 255), -1, cv2.LINE_AA)

        label_text = "FALL DETECTED" if alert else f"{POSTURE_LABELS.get(posture, posture.title())} {int(round(confidence * 100))}%"
        font_scale = 0.56 * scale
        (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        pad_x = int(round(8 * scale))
        pad_y = int(round(6 * scale))
        pill_top = max(0, y1 - th - 2 * pad_y)
        pill_right = min(fw - 1, x1 + tw + 2 * pad_x)
        cv2.rectangle(frame, (x1, pill_top), (pill_right, y1 if y1 > th + 2 * pad_y else pill_top + th + 2 * pad_y), color, -1)
        text_y = (y1 - pad_y) if y1 > th + 2 * pad_y else (pill_top + th + pad_y - 2)
        cv2.putText(frame, label_text, (x1 + pad_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (15, 23, 34), thick, cv2.LINE_AA)

    def draw_wb_boxes(
        self,
        frame: np.ndarray,
        blood_boxes: list[tuple[int, int, int, int]],
        wound_boxes: list[tuple[int, int, int, int]],
    ) -> None:
        fh, fw = frame.shape[:2]
        scale = max(0.55, min(1.8, fh / 720.0))
        thick = max(1, int(round(2 * scale)))
        for bx, by, bw, bh in blood_boxes:
            cv2.rectangle(frame, (bx, by), (min(fw - 1, bx + bw), min(fh - 1, by + bh)), (45, 45, 225), thick)
            cv2.putText(frame, "BLOOD", (bx, max(16, by - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, (65, 65, 255), thick, cv2.LINE_AA)
        for wx, wy, ww, wh in wound_boxes:
            cv2.rectangle(frame, (wx, wy), (min(fw - 1, wx + ww), min(fh - 1, wy + wh)), (40, 145, 240), thick)
            cv2.putText(frame, "WOUND", (wx, max(16, wy - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, (60, 170, 255), thick, cv2.LINE_AA)

    def _log_posture_transition(self, posture: str, now: float) -> None:
        if posture == "none":
            return
        if posture != self._last_logged_posture:
            if self._posture_stable_since == 0.0:
                self._posture_stable_since = now
            elif now - self._posture_stable_since >= 1.2:
                prev_label = POSTURE_LABELS.get(self._last_logged_posture, self._last_logged_posture.title())
                curr_label = POSTURE_LABELS.get(posture, posture.title())
                msg = f"Posture: {curr_label}" if self._last_logged_posture == "none" else f"{prev_label} → {curr_label}"
                self.activity_log.insert(0, {"time": time.strftime("%H:%M:%S"), "type": "posture", "message": msg})
                self.activity_log = self.activity_log[:20]
                self._last_logged_posture = posture
                self._posture_stable_since = 0.0
        else:
            self._posture_stable_since = 0.0

    def acknowledge_alert(self) -> dict[str, Any]:
        self.alert_acknowledged = True
        self.alert_until = 0.0
        self.wb_alert_until = 0.0
        self.alert_kind = "none"
        for a in self.alerts:
            a["acknowledged"] = True
        self.activity_log.insert(0, {"time": time.strftime("%H:%M:%S"), "type": "ack", "message": "Alert acknowledged"})
        self.activity_log = self.activity_log[:20]
        return {"ok": True}

    def training_status(self) -> dict[str, Any]:
        counts = {k: 0 for k in ALL_RECORD_LABELS}
        if CUSTOM_DATA_FILE.exists():
            for line in CUSTOM_DATA_FILE.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    lbl = row.get("label")
                    if lbl in counts:
                        counts[lbl] += 1
                except Exception:
                    continue
        tr = self.training
        rem = max(0.0, round(tr["duration"] - (time.monotonic() - tr["started"]), 1)) if tr["active"] else 0.0
        return {
            "active": tr["active"],
            "label": tr["label"],
            "seconds_remaining": rem,
            "frames_collected": len(tr["frames"]),
            "counts": counts,
            "trained": self.posture_clf is not None and self.fall_clf is not None,
            "last_result": tr["last_result"],
            "classifier_error": self.classifier_error,
            "model_report": self.model_report,
        }

    def begin_training(self, label: str) -> dict[str, Any]:
        lbl = label.lower().strip()
        if lbl not in ALL_RECORD_LABELS:
            return {"ok": False, "error": f"Choose one of: {', '.join(ALL_RECORD_LABELS)}."}
        if not self.running or not self.camera_ok:
            return {"ok": False, "error": "Start camera or test video first."}
        if self.model is None:
            return {"ok": False, "error": self.model_error or "Pose model is not loaded."}
        if not self.person:
            return {"ok": False, "error": "Person not detected in view yet."}
        if self.training["active"]:
            return {"ok": False, "error": "Recording already in progress."}
        self.training = {
            "active": True,
            "label": lbl,
            "started": time.monotonic(),
            "frames": [],
            "temporal": None,
            "last_sample": 0.0,
            "duration": SEQUENCE_SECONDS,
            "last_result": f"Recording {lbl.upper()}…",
        }
        return {"ok": True, "message": f"Recording {lbl.upper()} for 5 seconds."}

    def finish_training(self) -> None:
        tr = self.training
        if not tr["active"]:
            return
        frames = tr["frames"]
        t_vec = tr["temporal"]
        lbl = tr["label"]
        tr["active"] = False
        if len(frames) < 6:
            tr["last_result"] = f"Capture skipped: only {len(frames)} valid pose frames detected."
            return
        row = {
            "label": lbl,
            "captured_at": datetime.now().isoformat(timespec="seconds"),
            "resolution": f"{self.actual_width}x{self.actual_height}",
            "sample_frames": len(frames),
            "posture_frames": frames,
            "temporal_features": t_vec,
        }
        with CUSTOM_DATA_FILE.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")
        tr["last_result"] = f"Saved {lbl.upper()} sequence ({len(frames)} frames at {self.actual_width}×{self.actual_height})."

    def _record_training_step(self, vec: np.ndarray, t_vec: np.ndarray, now: float) -> None:
        if not self.training["active"]:
            return
        if now - self.training["last_sample"] >= SAMPLE_INTERVAL:
            self.training["frames"].append(vec.astype(float).tolist())
            self.training["temporal"] = t_vec.astype(float).tolist()
            self.training["last_sample"] = now
        if now - self.training["started"] >= self.training["duration"]:
            self.finish_training()

    def loop(self) -> None:
        cap, probe = self.open_source()
        if cap is None or probe is None:
            self.camera_ok = False
            self.state = "ERROR"
            self.message = (
                "Could not read test video."
                if self.source == "video"
                else "Unable to open webcam. Check Windows camera privacy or switch camera index."
            )
            self.running = False
            return

        self.camera_ok = True
        self.state = "CAMERA"
        src_name = "Test video" if self.source == "video" else "Camera"
        self.message = f"{src_name} live at {self.actual_width}×{self.actual_height}"
        self.running = True

        jpg_q = int(CFG["camera"].get("jpeg_quality", 82))
        ok0, first_jpg = cv2.imencode(".jpg", probe, [cv2.IMWRITE_JPEG_QUALITY, jpg_q])
        if ok0:
            with self.lock:
                self.frame = first_jpg.tobytes()

        self.load_pose()
        prev = time.monotonic()
        smooth_fps = 0.0
        fall_streak = 0
        recovery_streak = 0
        fallback_cpu = False
        frame_delay = (1.0 / max(self.camera_fps, 15.0)) if self.source == "video" else 0.0

        while not self.stop_event.is_set():
            loop_t0 = time.monotonic()
            ok, frame = cap.read()
            if not ok or frame is None:
                if self.source == "video":
                    # Loop test video cleanly
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.tracker.reset()
                    if self.model is not None:
                        _reset_tracker(self.model)
                    time.sleep(0.05)
                    continue
                time.sleep(0.01)
                continue

            frame = self._apply_quality_scaling(frame)
            fh, fw = frame.shape[:2]
            self.actual_width, self.actual_height = fw, fh

            person = False
            box: tuple[int, int, int, int] | None = None
            kps_xy: np.ndarray | None = None
            kps_conf: np.ndarray | None = None

            if self.model is not None:
                try:
                    dev = "cpu" if fallback_cpu or not CFG["pose"].get("use_gpu", True) else "0"
                    imgsz = self._inference_imgsz(fh)
                    conf_thr = float(CFG["pose"].get("confidence", 0.25))
                    res = self.model.track(
                        frame,
                        persist=True,
                        verbose=False,
                        conf=conf_thr,
                        imgsz=imgsz,
                        classes=[0],
                        device=dev,
                    )[0]
                    self.detect_count = len(res.boxes) if res.boxes is not None else 0
                    self.inference_error = ""
                    if res.boxes is not None and len(res.boxes):
                        confs = res.boxes.conf.cpu().numpy()
                        # Prefer primary largest/confident person in frame
                        xyxy_all = res.boxes.xyxy.cpu().numpy()
                        areas = (xyxy_all[:, 2] - xyxy_all[:, 0]) * (xyxy_all[:, 3] - xyxy_all[:, 1])
                        scores = confs * np.sqrt(np.maximum(areas, 1.0))
                        ix = int(np.argmax(scores))
                        x1, y1, x2, y2 = xyxy_all[ix].astype(int)
                        box = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                        person = True
                        if res.keypoints is not None:
                            kps_xy = res.keypoints.xy[ix].cpu().numpy()
                            if getattr(res.keypoints, "conf", None) is not None:
                                kps_conf = res.keypoints.conf[ix].cpu().numpy()
                except Exception as exc:
                    if not fallback_cpu:
                        fallback_cpu = True
                        self.inference_error = f"Switched to CPU: {str(exc)[:100]}"
                    else:
                        self.inference_error = str(exc)[:140]
                    self.detect_count = 0

            now = time.monotonic()
            if person and box is not None and kps_xy is not None:
                self.person = True
                vec, info = extract_posture_features(box, kps_xy, kps_conf, fw, fh)
                out = self.tracker.update(now, vec, info, posture_clf=self.posture_clf, fall_clf=self.fall_clf)
                t_vec, _ = self.tracker.extract_temporal_features()
                self._record_training_step(vec, t_vec, now)

                self.posture = out["posture"]
                self.posture_label = out["posture_label"]
                self.posture_confidence = out["posture_confidence"]
                self.posture_probs = out["posture_probs"]
                self.tilt = info["torso_angle"]
                self.knee_angle = info["knee_angle"]
                self.fall_probability = out["fall_prob"]

                sustained = max(2, int(CFG["fall"].get("sustained_frames", 4)))
                fall_streak = fall_streak + 1 if out["fall_candidate"] else 0
                cooldown = float(CFG["fall"].get("alert_cooldown", 10))
                alert_dur = float(CFG["fall"].get("alert_duration", 10))

                if fall_streak >= sustained and now >= self.alert_until and (time.time() - self.last_alert) > cooldown:
                    self.alert_until = now + alert_dur
                    self.last_alert = time.time()
                    self.alert_acknowledged = False
                    self.alert_seq += 1
                    alert_item = {
                        "id": self.alert_seq,
                        "time": time.strftime("%H:%M:%S"),
                        "message": f"Fall detected ({fw}×{fh})",
                        "resolution": f"{fw}×{fh}",
                        "acknowledged": False,
                    }
                    self.alerts.insert(0, alert_item)
                    self.alerts = self.alerts[:12]
                    self.activity_log.insert(0, {"time": alert_item["time"], "type": "fall", "message": "FALL DETECTED"})
                    self.activity_log = self.activity_log[:20]
                    self.dispatch_emergency_messages("Fall Detected", f"Camera resolution {fw}×{fh}")

                # Auto-clear alert early if person stands/sits upright steadily
                if now < self.alert_until and self.posture in ("standing", "sitting") and info["torso_angle"] < 35.0:
                    recovery_streak += 1
                    if recovery_streak >= int(CFG["fall"].get("recovery_frames", 10)):
                        self.alert_until = 0.0
                        recovery_streak = 0
                else:
                    recovery_streak = 0

                active_alert = now < self.alert_until and not self.alert_acknowledged
                if active_alert:
                    self.posture = "fall"
                    self.posture_label = POSTURE_LABELS["fall"]
                    self.state = "ALERT"
                    self.message = "Fall detected — check on the person immediately"
                else:
                    self.state = "TRACKING"
                    self.message = f"{self.posture_label} · {int(round(self.posture_confidence * 100))}% confidence"
                    self._log_posture_transition(self.posture, now)

                # Wound & Blood visual screening
                wb_res = None
                if self.wound_blood_enabled:
                    wb_res = self.wb_detector.analyze(frame, box, kps_xy, kps_conf)
                    self.blood_detected = bool(wb_res["blood_detected"])
                    self.wound_detected = bool(wb_res["wound_detected"])
                    self.blood_confidence = float(wb_res["blood_confidence"])
                    self.wound_confidence = float(wb_res["wound_confidence"])
                    self.wb_status = str(wb_res["status"])
                    if (self.blood_detected or self.wound_detected) and now >= self.wb_alert_until and (time.time() - self.last_wb_alert) > cooldown:
                        self.wb_alert_until = now + alert_dur
                        self.last_wb_alert = time.time()
                        self.alert_acknowledged = False
                        self.alert_seq += 1
                        lbl_wb = "Blood detected" if self.blood_detected else "Possible wound detected"
                        alert_item = {
                            "id": self.alert_seq,
                            "time": time.strftime("%H:%M:%S"),
                            "type": "injury",
                            "message": f"{lbl_wb} ({fw}×{fh})",
                            "resolution": f"{fw}×{fh}",
                            "acknowledged": False,
                        }
                        self.alerts.insert(0, alert_item)
                        self.alerts = self.alerts[:12]
                        self.activity_log.insert(0, {"time": alert_item["time"], "type": "injury", "message": lbl_wb.upper()})
                        self.activity_log = self.activity_log[:20]
                        self.dispatch_emergency_messages(lbl_wb, f"Camera resolution {fw}×{fh}")
                else:
                    self.blood_detected = False
                    self.wound_detected = False
                    self.blood_confidence = 0.0
                    self.wound_confidence = 0.0
                    self.wb_status = "disabled"

                wb_alert_active = now < self.wb_alert_until and not self.alert_acknowledged
                self.alert_kind = "fall" if active_alert else ("injury" if wb_alert_active else "none")
                if wb_alert_active and not active_alert:
                    self.state = "ALERT"

                self.draw_overlay(frame, box, kps_xy, kps_conf, self.posture, self.posture_confidence, active_alert)
                if wb_res is not None:
                    self.draw_wb_boxes(frame, wb_res["blood_boxes"], wb_res["wound_boxes"])
            else:
                self.person = False
                fall_streak = 0
                recovery_streak = 0
                self.posture = "none"
                self.posture_label = POSTURE_LABELS["none"]
                self.posture_confidence = 0.0
                self.tilt = None
                self.knee_angle = None
                self.fall_probability = 0.0
                self.wb_detector.reset()
                self.blood_detected = False
                self.wound_detected = False
                self.blood_confidence = 0.0
                self.wound_confidence = 0.0
                self.wb_status = "standby" if self.wound_blood_enabled else "disabled"
                self.tracker.reset()
                self.state = "CAMERA" if self.camera_ok else "ERROR"
                self.message = "Waiting for pose model…" if self.model is None else "Monitoring · no person in frame"

            if now - self._last_hist_t >= 0.5:
                self._last_hist_t = now
                self.prediction_history.append(
                    {
                        "t": time.strftime("%H:%M:%S"),
                        "fall": round(float(self.fall_probability), 3),
                        "blood": round(float(self.blood_confidence), 3),
                        "wound": round(float(self.wound_confidence), 3),
                    }
                )

            # Subtle recording indicator on frame when collecting custom sequence
            if self.training["active"]:
                scale = max(0.55, min(1.8, fh / 720.0))
                left = max(0.0, self.training["duration"] - (now - self.training["started"]))
                rec_txt = f"REC {str(self.training['label']).upper()} {left:.1f}s"
                cv2.putText(
                    frame,
                    rec_txt,
                    (int(18 * scale), int(38 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75 * scale,
                    (60, 215, 255),
                    max(1, int(round(2 * scale))),
                    cv2.LINE_AA,
                )

            dt = now - prev
            prev = now
            smooth_fps = 0.8 * smooth_fps + 0.2 * (1.0 / max(dt, 0.001))
            self.fps = round(smooth_fps, 1)

            enc, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, jpg_q])
            if enc:
                with self.lock:
                    self.frame = jpg.tobytes()

            if frame_delay > 0.0:
                elapsed = time.monotonic() - loop_t0
                if elapsed < frame_delay:
                    time.sleep(min(0.05, frame_delay - elapsed))

        try:
            cap.release()
        except Exception:
            pass
        self.cap = None
        self.camera_ok = False

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        fall_active = bool(self.running and now < self.alert_until and not self.alert_acknowledged)
        wb_active = bool(self.running and now < self.wb_alert_until and not self.alert_acknowledged)
        alert_active = fall_active or wb_active
        alert_type = "fall" if fall_active else ("injury" if wb_active else "none")
        return {
            "running": self.running,
            "camera_connected": self.camera_ok,
            "source": self.source,
            "quality": self.quality,
            "camera_index": self.camera_index,
            "show_skeleton": self.show_skeleton,
            "wound_blood_screening": self.wound_blood_enabled,
            "person_detected": self.person,
            "state": self.state,
            "message": self.message,
            "posture": self.posture,
            "posture_label": self.posture_label,
            "posture_confidence": self.posture_confidence,
            "posture_probs": self.posture_probs,
            "tilt_degrees": self.tilt,
            "knee_angle": self.knee_angle,
            "fall_probability": self.fall_probability,
            "blood_detected": self.blood_detected,
            "wound_detected": self.wound_detected,
            "blood_confidence": self.blood_confidence,
            "wound_confidence": self.wound_confidence,
            "wb_status": self.wb_status,
            "alert_active": alert_active,
            "alert_type": alert_type,
            "fps": self.fps,
            "camera_fps": round(self.camera_fps, 1),
            "resolution": f"{self.actual_width}×{self.actual_height}" if self.actual_width else "—",
            "detector": self.mode,
            "pose_model_available": self.model is not None,
            "posture_model_ready": self.posture_clf is not None,
            "fall_model_ready": self.fall_clf is not None,
            "wound_blood_model_ready": self.wb_detector.clf is not None,
            "contacts_count": len(self.contacts),
            "message_log": self.message_log[:8],
            "model_error": self.model_error,
            "inference_error": self.inference_error,
            "recent_alerts": self.alerts[:8],
            "activity_log": self.activity_log[:12],
            "prediction_history": list(self.prediction_history),
        }

    def latest(self) -> bytes | None:
        with self.lock:
            return self.frame


monitor = Monitor()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=monitor.load_pose, daemon=True, name="safestep-pose-preload").start()
    yield
    monitor.halt()


app = FastAPI(title="SafeStep — Elderly Fall & Posture Detection", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return (ROOT / "templates" / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status() -> dict[str, Any]:
    return monitor.status()


@app.post("/api/start")
async def start(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    if payload:
        monitor.set_settings(
            quality=payload.get("quality"),
            camera_index=payload.get("camera_index"),
            show_skeleton=payload.get("show_skeleton"),
            wound_blood_screening=payload.get("wound_blood_screening"),
        )
    return monitor.start(source="webcam")


@app.post("/api/stop")
def stop() -> dict[str, Any]:
    return monitor.halt()


@app.post("/api/settings")
async def update_settings(request: Request) -> JSONResponse:
    payload = await request.json()
    res = monitor.set_settings(
        quality=payload.get("quality"),
        camera_index=payload.get("camera_index"),
        show_skeleton=payload.get("show_skeleton"),
        wound_blood_screening=payload.get("wound_blood_screening"),
    )
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.post("/api/upload_video")
async def upload_video(request: Request) -> JSONResponse:
    filename = request.headers.get("x-filename", "test_video.mp4")
    ext = Path(filename).suffix.lower()
    if ext not in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        return JSONResponse({"ok": False, "error": "Unsupported video format. Use MP4, AVI, MOV, MKV, or WEBM."}, status_code=400)
    body = await request.body()
    if not body or len(body) < 1024:
        return JSONResponse({"ok": False, "error": "Uploaded video file is empty or invalid."}, status_code=400)
    target = DATA_DIR / f"temp_test_video{ext}"
    target.write_bytes(body)
    res = monitor.start(source="video", video_path=target)
    return JSONResponse(res, status_code=200)


@app.post("/api/alerts/ack")
def ack_alert() -> dict[str, Any]:
    return monitor.acknowledge_alert()


@app.get("/video")
def video() -> StreamingResponse:
    def stream():
        interval = float(CFG["camera"].get("stream_interval", 0.025))
        while True:
            img = monitor.latest()
            if img:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + img + b"\r\n"
            time.sleep(interval)

    return StreamingResponse(stream(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/training/status")
def training_status() -> dict[str, Any]:
    return monitor.training_status()


@app.post("/api/training/start")
async def training_start(request: Request) -> JSONResponse:
    payload = await request.json()
    res = monitor.begin_training(str(payload.get("label", "")))
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.post("/api/training/stop")
def training_stop() -> dict[str, Any]:
    if monitor.training["active"]:
        monitor.training["active"] = False
        monitor.training["last_result"] = "Recording cancelled."
    return {"ok": True, "message": "Recording cancelled."}


@app.post("/api/training/train")
def train_classifier() -> JSONResponse:
    if monitor.training["active"]:
        return JSONResponse({"ok": False, "error": "Finish or cancel active recording first."}, status_code=400)
    try:
        from sklearn.metrics import classification_report
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from train_models import build_fall_ensemble, build_posture_ensemble, generate_fall_dataset, generate_posture_dataset

        X_pos, y_pos = generate_posture_dataset(samples_per_class=1400, seed=42)
        custom_pos_X = []
        custom_pos_y = []
        custom_fall_X = []
        custom_fall_y = []

        if CUSTOM_DATA_FILE.exists():
            for line in CUSTOM_DATA_FILE.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                lbl = row.get("label")
                if lbl in POSTURE_CLASSES:
                    for vec in row.get("posture_frames", []):
                        if len(vec) == 32:
                            custom_pos_X.append(vec)
                            custom_pos_y.append(lbl)
                    if row.get("temporal_features") and len(row["temporal_features"]) == 18:
                        custom_fall_X.append(row["temporal_features"])
                        custom_fall_y.append("normal")
                elif lbl == "fall" and row.get("temporal_features") and len(row["temporal_features"]) == 18:
                    custom_fall_X.append(row["temporal_features"])
                    custom_fall_y.append("fall")

        if custom_pos_X:
            # Weight custom webcam samples 6x so the user's camera angle adapts strongly
            rep_X = np.repeat(np.asarray(custom_pos_X, dtype=np.float32), 6, axis=0)
            rep_y = np.repeat(np.asarray(custom_pos_y), 6, axis=0)
            X_pos = np.concatenate([X_pos, rep_X], axis=0)
            y_pos = np.concatenate([y_pos, rep_y], axis=0)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        posture_clf = build_posture_ensemble()
        y_pos_pred = cross_val_predict(posture_clf, X_pos, y_pos, cv=skf)
        pos_rep = classification_report(y_pos, y_pos_pred, output_dict=True)
        posture_clf.fit(X_pos, y_pos)
        joblib.dump(
            {
                "model": posture_clf,
                "classes": list(POSTURE_CLASSES),
                "cv_accuracy": round(float(pos_rep["accuracy"]), 4),
                "trained_at": datetime.now().isoformat(timespec="seconds"),
            },
            POSTURE_MODEL_FILE,
        )

        X_fall, y_fall = generate_fall_dataset(posture_clf, samples_per_group=700, seed=123)
        if custom_fall_X:
            rep_fX = np.repeat(np.asarray(custom_fall_X, dtype=np.float32), 8, axis=0)
            rep_fy = np.repeat(np.asarray(custom_fall_y), 8, axis=0)
            X_fall = np.concatenate([X_fall, rep_fX], axis=0)
            y_fall = np.concatenate([y_fall, rep_fy], axis=0)

        fall_clf = build_fall_ensemble()
        y_fall_pred = cross_val_predict(fall_clf, X_fall, y_fall, cv=skf)
        fall_rep = classification_report(y_fall, y_fall_pred, output_dict=True)
        fall_clf.fit(X_fall, y_fall)
        joblib.dump(
            {
                "model": fall_clf,
                "classes": ["normal", "fall"],
                "cv_accuracy": round(float(fall_rep["accuracy"]), 4),
                "trained_at": datetime.now().isoformat(timespec="seconds"),
            },
            FALL_MODEL_FILE,
        )

        summary = {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "custom_posture_frames": len(custom_pos_X),
            "custom_temporal_sequences": len(custom_fall_X),
            "posture_model": {"cv_accuracy": round(float(pos_rep["accuracy"]), 4)},
            "fall_model": {
                "cv_accuracy": round(float(fall_rep["accuracy"]), 4),
                "fall_f1": round(float(fall_rep["fall"]["f1-score"]), 4),
            },
        }
        REPORT_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        monitor.load_classifiers()
        return JSONResponse(
            {
                "ok": True,
                "posture_cv_accuracy": summary["posture_model"]["cv_accuracy"],
                "fall_cv_accuracy": summary["fall_model"]["cv_accuracy"],
                "message": "Models trained & validated with 5-fold cross-validation.",
            }
        )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"Training failed: {str(exc)[:220]}"}, status_code=500)


@app.post("/api/training/reset")
def reset_custom_training() -> JSONResponse:
    if CUSTOM_DATA_FILE.exists():
        CUSTOM_DATA_FILE.unlink()
    monitor.training["last_result"] = "Cleared custom recordings. Retrain to restore pure base models."
    return JSONResponse({"ok": True, "message": "Custom recordings cleared."})


@app.get("/api/training/export")
def export_dataset() -> Any:
    if not CUSTOM_DATA_FILE.exists():
        return JSONResponse({"ok": False, "error": "No custom recordings yet."}, status_code=404)
    rows = [json.loads(line) for line in CUSTOM_DATA_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    buf = io.StringIO()
    wr = csv.writer(buf)
    wr.writerow(["label", "captured_at", "resolution", "sample_frames"] + [f"temporal_{i:02d}" for i in range(18)])
    for r in rows:
        wr.writerow([r.get("label"), r.get("captured_at"), r.get("resolution"), r.get("sample_frames")] + (r.get("temporal_features") or []))
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="safestep_custom_sequences.csv"'},
    )


@app.get("/api/contacts")
def list_contacts() -> dict[str, Any]:
    return {
        "contacts": monitor.contacts,
        "message_log": monitor.message_log[:12],
        "webhook_url": monitor.webhook_url,
    }


@app.post("/api/contacts")
async def create_contact(request: Request) -> JSONResponse:
    payload = await request.json()
    res = monitor.add_contact(
        name=str(payload.get("name", "")),
        relation=str(payload.get("relation", "")),
        phone=str(payload.get("phone", "")),
        email=str(payload.get("email", "")),
    )
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.delete("/api/contacts/{cid}")
def delete_contact(cid: str) -> dict[str, Any]:
    return monitor.remove_contact(cid)


@app.post("/api/contacts/test")
def test_contacts() -> dict[str, Any]:
    entries = monitor.dispatch_emergency_messages("Test SOS Alert", "Caregiver connection test", is_test=True)
    return {"ok": True, "dispatched": entries}


@app.post("/api/contacts/webhook")
async def save_webhook(request: Request) -> JSONResponse:
    payload = await request.json()
    res = monitor.set_webhook(str(payload.get("webhook_url", "")))
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "camera": monitor.camera_ok,
        "pose_loaded": monitor.model is not None,
        "posture_model_ready": monitor.posture_clf is not None,
        "fall_model_ready": monitor.fall_clf is not None,
        "wound_blood_model_ready": monitor.wb_detector.clf is not None,
    }
