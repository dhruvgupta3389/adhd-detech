#!/usr/bin/env bash
# One-time setup on Raspberry Pi OS (Bookworm, 64-bit) on a Pi 5.  Run:  bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

sudo apt update
sudo apt install -y python3-picamera2 python3-tk python3-venv mpv

# venv that can still see the apt-installed picamera2 and tkinter
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install mediapipe opencv-python-headless matplotlib py7zr

mkdir -p models stimuli sessions
[ -f models/pose_landmarker_lite.task ] || curl -fL -o models/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
[ -f models/face_landmarker.task ] || curl -fL -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

.venv/bin/python -c "import session; session.ensure_calibration_clip(); print('calibration clip ready')"
.venv/bin/python test_metrics.py
rpicam-hello -t 2000 >/dev/null 2>&1 && echo "camera OK" || echo "WARNING: camera test failed - check the ribbon cable"
echo
echo "Setup done. Copy your stimulus videos (+ .events.csv files) into stimuli/ and start with:"
echo "  .venv/bin/python app.py"
