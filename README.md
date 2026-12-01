# SafeStep — Elderly Fall, Posture, Wound & Blood Monitor

Local webcam and uploaded-video elderly care monitoring system built with **FastAPI**, **OpenCV**, **YOLOv8n-Pose**, and **Scikit-Learn** ensemble classifiers (`Standing`, `Sitting`, `Sleeping`, `Bending`, `Fall Detected`, plus visual `Wound` / `Blood` screening).

## Key Features
- **Multi-Resolution Pose & Video Support**: Works across `Auto`, `480p`, `720p`, and `1080p` webcam streams as well as uploaded test videos via `/api/upload_video`. Biomechanical keypoints are normalized by person scale and frame dimensions so predictions hold across resolutions (`pose_engine.py`).
- **Posture vs. Fall Separation**:
  - **Posture Classifier**: Classifies `Standing`, `Sitting`, `Sleeping`, and `Bending` using scale-invariant joint angles, torso tilt, and confidence-gated keypoint ratios with EMA smoothing.
  - **Temporal Fall Classifier**: Evaluates normalized downward head/hip velocity, rapid torso tilt transitions, and post-impact horizontal posture (`TemporalStateTracker`) to distinguish sudden falls from sitting or lying down calmly.
- **Visual Wound & Blood Screening (`wound_blood_detector.py`)**: Uses local skin-relative contrast + multi-color-space candidate region proposal, mouth/lip keypoint masking (to avoid false triggers on lips/mouth), and a 24-feature RF+MLP classifier (`normal`, `wound`, `blood`).
- **Caregiver Soft-UI Dashboard (`templates/index.html`, `static/style.css`)**:
  - Multi-color Neumorphic Soft-UI theme with **Light Mode / Dark Mode** toggle
  - Live **Prediction Graph** tracking `Blood`, `Wound`, and `Fall` prediction confidence levels
  - Audible Web Audio alerts featuring **SOS Morse (`··· --- ···`)** alongside selectable alert tones, with alert acknowledgement (`/api/alerts/ack`)
  - **Emergency Contacts & Webhook Dispatch** (`/api/contacts`, `/api/contacts/webhook`) and custom room calibration endpoints (`/api/training/*`)

## 5-Fold Cross-Validation Summary
Reported in local `models/model_report.json` after training:
- **Posture Model** (`6,400` samples · 4 classes): `99.86%` CV accuracy (`0.9986` macro F1)
- **Fall Model** (`1,600` clips · 2 classes): `99.19%` CV accuracy (`0.9876` fall precision, `0.9962` fall recall, `0.9919` fall F1)
- **Wound & Blood Model** (`5,400` samples · 3 classes): `96.02%` CV accuracy (`0.9602` macro F1)

## Quick Start (Windows)
1. Install dependencies from `requirements.txt` (Python 3.10+):
   ```powershell
   pip install -r requirements.txt
   ```
2. Download pose weights (`download_pose_weights.bat`) and train local `.joblib` models (excluded from git via `.gitignore`):
   ```powershell
   python train_models.py
   python train_wound_blood.py
   ```
3. Start the server (or double-click `run_backend.bat`):
   ```powershell
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```
4. Open **http://127.0.0.1:8000** in your browser.

## Project Files
- `app.py` — FastAPI backend, MJPEG video stream (`/video`), camera/video pipeline, custom training, and emergency contact/webhook dispatch endpoints.
- `pose_engine.py` — 32-feature resolution-invariant biomechanical extractor and `TemporalStateTracker`.
- `wound_blood_detector.py` — Visual wound/blood screening detector with lip/mouth masking and 24 skin-contrast features.
- `train_models.py`, `train_wound_blood.py` — Dataset synthesis, training, and 5-fold cross-validation scripts.
- `verify_safestep.py` — Automated verification suite for wound/blood checks and multi-resolution scenarios.
- `templates/index.html`, `static/style.css` — Caregiver monitoring dashboard UI.
- `config.json` — Camera, pose, and fall threshold configuration.

> **Disclaimer:** SafeStep is a student/research prototype and visual screening aid only. It must not be relied upon as a certified medical or emergency response device.
