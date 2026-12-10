"""Video -> per-frame landmarks (frames.csv). Runs on the Pi or any PC.

usage: python analyse.py SESSION_DIR [--video FILE] [--calib-seconds N]

Without camera_ts.csv / stimulus_clock.csv (e.g. a webcam test clip on Windows) the video's own
clock is used as stimulus time and the first --calib-seconds are treated as the calibration clip.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import config as C
import metrics as M

HERE = Path(__file__).resolve().parent
POSE_MODEL = HERE / "models" / "pose_landmarker_lite.task"
FACE_MODEL = HERE / "models" / "face_landmarker.task"
NOSE, LSH, RSH, LWR, RWR, LIX, RIX = 0, 11, 12, 15, 16, 19, 20   # 19/20 = index fingertips
VIS = 0.5
COLUMNS = ["frame", "mono_s", "phase", "t_stim", "child_found", "ambiguous", "n_people", "face_found",
           "nose_x", "nose_y", "lsh_x", "lsh_y", "rsh_x", "rsh_y", "lwr_x", "lwr_y", "rwr_x", "rwr_y",
           "lix_x", "lix_y", "rix_x", "rix_y",
           "scale", "yaw", "pitch", "smile", "brow_down", "jaw_open"]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def frame_clock(session, cap):
    """mono time of every camera frame + dropped-frame count."""
    ts = session / "camera_ts.csv"
    if ts.exists():
        mono = np.array([float(r["mono_s"]) for r in read_csv(ts)])
        gaps = np.diff(mono)
        med = float(np.median(gaps)) if len(gaps) else 1 / C.CAM_FPS
        dropped = int(np.sum(np.maximum(np.round(gaps / med) - 1, 0)))
        return mono, 1 / med, dropped
    fps = cap.get(cv2.CAP_PROP_FPS) or C.CAM_FPS
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return np.arange(n) / fps, fps, 0


def stimulus_mapper(session, calib_seconds):
    """Returns f(mono) -> (phase, t_stim). Phases: calib, stim, other."""
    clock = session / "stimulus_clock.csv"
    if not clock.exists():
        return lambda m: (("calib" if m < calib_seconds else "stim"), m - calib_seconds)
    rows = read_csv(clock)
    seg = {}
    for item in ("calib", "stim"):
        r = [(float(x["mono_s"]), float(x["video_pos_s"])) for x in rows if x["item"] == item]
        if r:
            seg[item] = np.array(sorted(r))

    def f(m):
        for item, arr in seg.items():
            if arr[0, 0] <= m <= arr[-1, 0]:
                # interp holds position across pauses (session logs a row at pause start and end)
                return item, float(np.interp(m, arr[:, 0], arr[:, 1]))
        return "other", math.nan
    return f


def _pt(lms, i, aspect):
    p = lms[i]
    if (getattr(p, "visibility", 1.0) or 0) < VIS:
        return math.nan, math.nan
    return p.x * aspect, p.y          # x scaled so both axes are in image-height units


def _bbox(lms, aspect):
    pts = [(p.x * aspect, p.y) for p in lms if (getattr(p, "visibility", 1.0) or 0) >= VIS]
    if len(pts) < 3:
        return None
    a = np.array(pts)
    lo, hi = a.min(0), a.max(0)
    return float(np.prod(hi - lo)), float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)


def head_angles(matrix):
    pitch, yaw, _roll = cv2.RQDecomp3x3(np.asarray(matrix)[:3, :3])[0]
    return float(yaw), float(pitch)


def analyse(session, video=None, calib_seconds=0.0, progress=print):
    session = Path(session)
    video = Path(video) if video else next(p for p in (session / "video.avi", session / "video.mp4") if p.exists())
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video}")
    mono, src_fps, dropped = frame_clock(session, cap)
    to_stim = stimulus_mapper(session, calib_seconds)
    step = max(1, round(src_fps / C.ANALYSE_FPS))

    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_poses=2))
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(FACE_MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_faces=2,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True))

    out_path = session / "frames.csv"
    started, idx, last_ms, prev_center, n_rows = time.time(), -1, -1, None, 0
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            idx += 1
            if idx % step or idx >= len(mono):
                continue
            phase, t_stim = to_stim(mono[idx])
            if phase == "other":
                continue
            h, wd = bgr.shape[:2]
            aspect = wd / h
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            ms = max(int(mono[idx] * 1000), last_ms + 1)
            last_ms = ms
            pres, fres = pose.detect_for_video(img, ms), face.detect_for_video(img, ms)

            people = [(lms, _bbox(lms, aspect)) for lms in pres.pose_landmarks]
            people = [(lms, b) for lms, b in people if b]
            ci, ambiguous = M.select_child([b for _, b in people], prev_center)
            row = {k: math.nan for k in COLUMNS}
            row.update(frame=idx, mono_s=round(mono[idx], 4), phase=phase, t_stim=round(t_stim, 3),
                       child_found=int(ci is not None), ambiguous=int(ambiguous), n_people=len(people),
                       face_found=0)
            if ci is not None:
                lms, box = people[ci]
                prev_center = box[1:]
                for name, li in (("nose", NOSE), ("lsh", LSH), ("rsh", RSH), ("lwr", LWR), ("rwr", RWR),
                                 ("lix", LIX), ("rix", RIX)):
                    row[name + "_x"], row[name + "_y"] = _pt(lms, li, aspect)
                row["scale"] = math.hypot(row["lsh_x"] - row["rsh_x"], row["lsh_y"] - row["rsh_y"])
                # the child's face = the detected face whose nose tip is nearest the child's pose nose
                if fres.face_landmarks and not math.isnan(row["nose_x"]):
                    d = [math.hypot(f[1].x * aspect - row["nose_x"], f[1].y - row["nose_y"])
                         for f in fres.face_landmarks]
                    j = int(np.argmin(d))
                    if d[j] < 0.75 * (row["scale"] if row["scale"] > 0 else 0.1):
                        row["face_found"] = 1
                        row["yaw"], row["pitch"] = head_angles(fres.facial_transformation_matrixes[j])
                        bs = {c.category_name: c.score for c in fres.face_blendshapes[j]}
                        row["smile"] = (bs.get("mouthSmileLeft", 0) + bs.get("mouthSmileRight", 0)) / 2
                        row["brow_down"] = (bs.get("browDownLeft", 0) + bs.get("browDownRight", 0)) / 2
                        row["jaw_open"] = bs.get("jawOpen", 0)
            w.writerow([("" if isinstance(row[k], float) and math.isnan(row[k]) else
                         round(row[k], 4) if isinstance(row[k], float) else row[k]) for k in COLUMNS])
            n_rows += 1
            if n_rows % 200 == 0:
                progress(f"analysed {n_rows} frames ({time.time() - started:.0f} s)")
    cap.release()
    pose.close()
    face.close()

    info = {"video": video.name, "src_fps": round(src_fps, 2), "analysed_frames": n_rows,
            "camera_frames": len(mono), "dropped_frames": dropped,
            "analysis_seconds": round(time.time() - started, 1), "calib_seconds_flag": calib_seconds}
    (session / "analysis.json").write_text(json.dumps(info, indent=2))
    progress(f"done: {n_rows} frames in {info['analysis_seconds']} s")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--video")
    ap.add_argument("--calib-seconds", type=float, default=0.0)
    a = ap.parse_args()
    analyse(a.session, a.video, a.calib_seconds)
