"""Pi only: record the child with the Pi camera while mpv plays calibration clip + stimulus fullscreen.

Writes into the session folder:
  video.avi            MJPG, CAM_SIZE @ CAM_FPS
  camera_ts.csv        frame,mono_s                (time.monotonic() when each frame arrived)
  stimulus_clock.csv   mono_s,item,video_pos_s     (item = calib | stim; rows also at pause/resume)
  events.csv           time_s,type,label,source    (planned events copied + operator key marks)
Every CSV is flushed while running, so a crash keeps what was recorded.
"""
import csv
import json
import socket
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import config as C

HERE = Path(__file__).resolve().parent
CALIB_CLIP = HERE / "stimuli" / "calibration.mp4"
SOCK = "/tmp/scbos-mpv.sock"


def ensure_calibration_clip(path=CALIB_CLIP, seconds=10, fps=30, size=(1280, 720)):
    """10 s pulsing yellow star in the screen centre on black ('look at the star')."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    cx, cy = size[0] // 2, size[1] // 2
    for i in range(seconds * fps):
        img = np.zeros((size[1], size[0], 3), np.uint8)
        r = 90 + 25 * np.sin(i / fps * 2 * np.pi)
        ang = np.arange(10) * np.pi / 5 - np.pi / 2
        rad = np.where(np.arange(10) % 2 == 0, r, r * 0.45)
        pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)
        cv2.fillPoly(img, [pts], (0, 215, 255))   # BGR yellow
        vw.write(img)
    vw.release()
    return path


class Recorder(threading.Thread):
    def __init__(self, out):
        super().__init__(daemon=True)
        from picamera2 import Picamera2     # imported here so the rest of the project runs on a PC
        self.cam = Picamera2()
        # libcamera "RGB888" arrives as BGR byte order, which is what OpenCV expects
        cfg = self.cam.create_video_configuration(main={"size": C.CAM_SIZE, "format": "RGB888"},
                                                  controls={"FrameRate": C.CAM_FPS})
        self.cam.configure(cfg)
        self.cam.start()
        first = self.cam.capture_array()
        if first is None or first.size == 0 or float(first.mean()) < 1.0:
            self.cam.stop()
            raise RuntimeError("camera check failed: no image (cable / lens cap / lighting?)")
        self.writer = cv2.VideoWriter(str(out / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                                      C.CAM_FPS, C.CAM_SIZE)
        if not self.writer.isOpened():
            self.cam.stop()
            raise RuntimeError("cannot open video writer")
        self.ts_file = open(out / "camera_ts.csv", "w", newline="")
        self.ts = csv.writer(self.ts_file)
        self.ts.writerow(["frame", "mono_s"])
        self.stop_flag = threading.Event()
        self.frames = 0

    def run(self):
        while not self.stop_flag.is_set():
            frame = self.cam.capture_array()
            mono = time.monotonic()
            self.writer.write(frame)
            self.ts.writerow([self.frames, f"{mono:.4f}"])
            self.frames += 1
            if self.frames % C.CAM_FPS == 0:
                self.ts_file.flush()

    def finish(self):
        self.stop_flag.set()
        self.join(timeout=5)
        self.writer.release()
        self.cam.stop()
        self.ts_file.close()


def _connect(timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(SOCK)
            return s
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("mpv did not start (no IPC socket)")


def copy_planned_events(stimulus, ev_writer):
    planned = stimulus.with_suffix(".events.csv")
    if not planned.exists():
        return 0
    n = 0
    with open(planned, newline="") as f:
        for r in csv.DictReader(f):
            ev_writer.writerow([float(r["time_s"]), r["type"].strip(), r["label"].strip(), "planned"])
            n += 1
    return n


def run_session(out, stimulus, progress=print):
    out, stimulus = Path(out), Path(stimulus)
    calib = ensure_calibration_clip()
    ev_file = open(out / "events.csv", "w", newline="")
    clk_file = open(out / "stimulus_clock.csv", "w", newline="")
    ev, clk = csv.writer(ev_file), csv.writer(clk_file)
    ev.writerow(["time_s", "type", "label", "source"])
    clk.writerow(["mono_s", "item", "video_pos_s"])
    n_planned = copy_planned_events(stimulus, ev)
    ev_file.flush()
    progress(f"{n_planned} planned events loaded")

    rec = Recorder(out)          # raises before anything is shown to the child if the camera fails
    rec.start()
    progress("camera recording; starting playback")
    Path(SOCK).unlink(missing_ok=True)
    proc = subprocess.Popen(["mpv", "--fs", "--really-quiet", "--keep-open=no",
                             f"--input-conf={HERE / 'input.conf'}", f"--input-ipc-server={SOCK}",
                             str(calib), str(stimulus)])
    state = {"pos": None, "item": "calib", "stim_seen": False, "marks": 0}
    try:
        sock = _connect()
        for i, prop in enumerate(("time-pos", "playlist-pos", "pause"), 1):
            sock.sendall((json.dumps({"command": ["observe_property", i, prop]}) + "\n").encode())
        buf = b""
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break                      # mpv exited
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                now = time.monotonic()
                if msg.get("event") == "property-change":
                    name, data = msg.get("name"), msg.get("data")
                    if name == "playlist-pos" and data is not None:
                        state["item"] = "calib" if data == 0 else "stim"
                        state["stim_seen"] |= data == 1
                    elif name == "time-pos" and data is not None:
                        state["pos"] = float(data)
                        clk.writerow([f"{now:.4f}", state["item"], f"{data:.3f}"])
                    elif name == "pause" and state["pos"] is not None:
                        clk.writerow([f"{now:.4f}", state["item"], f"{state['pos']:.3f}"])
                        if state["item"] == "stim":
                            ev.writerow([f"{state['pos']:.3f}", "note", "paused" if data else "resumed", "key"])
                elif msg.get("event") == "client-message":
                    args = msg.get("args", [])
                    if len(args) == 2 and args[0] == "mark" and state["item"] == "stim" and state["pos"] is not None:
                        ev.writerow([f"{state['pos']:.3f}", "event", C.KEY_LABELS.get(args[1], f"mark {args[1]}"), "key"])
                        state["marks"] += 1
                ev_file.flush()
                clk_file.flush()
    finally:
        proc.wait(timeout=30)
        rec.finish()
        ev_file.close()
        clk_file.close()
    progress(f"recording stopped: {rec.frames} frames, {state['marks']} key marks")
    return {"completed": state["stim_seen"], "camera_frames": rec.frames, "key_marks": state["marks"]}
