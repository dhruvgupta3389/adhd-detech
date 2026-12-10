"""Calibration knobs. Real rooms, cameras and children differ: tune these after dry runs.

Distances are in shoulder-widths (scale-free), times in seconds, angles in degrees.
"""

VERSION = "scbos-1.0"

# --- capture (Pi) ---
CAM_SIZE = (640, 480)
CAM_FPS = 30
ANALYSE_FPS = 10              # analyse every Nth frame so that ~10 fps is processed

# --- orientation ("head oriented to screen") ---
YAW_TOL = 20.0                # allowed deviation from this child's calibrated head pose
PITCH_TOL = 15.0
LOOKAWAY_MIN_S = 0.5          # shorter gaps are treated as detection flicker
RECOVERY_HOLD_S = 3.0         # oriented this long = recovered

# --- movement ---
MOVE_BURST_THR = 0.15         # per-second mean landmark motion (shoulder-widths per frame)
OUT_OF_SEAT_DY = 0.8          # head moved this far vertically from baseline = out of seat

# --- event / instruction windows ---
EVENT_PRE_S = 10.0
EVENT_POST_S = 10.0
INSTRUCTION_WINDOW_S = 8.0

# --- action detectors ---
CLAP_CLOSE = 0.35             # fingertip-to-fingertip distance counted as "hands together"
CLAP_OPEN = 0.6               # ...and as "apart again"
CLAP_MIN_CYCLES = 2
RAISE_MARGIN = 0.1            # wrist this far above the shoulder line
RAISE_MIN_S = 0.5
TOUCH_DIST = 0.5              # fingertip within this distance of the nose (adult test: touch 0.3-0.45, hand by head 0.68+)
TOUCH_MIN_S = 0.2
STAND_DY = 0.6                # head moves this far up (stand) / down (sit) from pre-instruction baseline
STAND_MIN_S = 0.5

# --- child selection ---
AMBIGUOUS_AREA_RATIO = 0.8    # two people whose sizes are this similar = ambiguous frame
MAX_TRACK_JUMP = 0.25         # max centre jump (image fraction) for frame-to-frame tracking

# --- operator key marks (keys 1-9 in mpv) ---
KEY_LABELS = {
    "1": "left seat",
    "2": "distress",
    "3": "returned to task",
    "4": "parent intervened",
    "5": "external distraction",
    "6": "mark 6",
    "7": "mark 7",
    "8": "mark 8",
    "9": "mark 9",
}

CHILD_ID_PATTERN = r"^[A-Z]{1,3}\d{2,5}$"   # coded IDs like C001 only, never names
