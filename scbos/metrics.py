"""Pure behaviour-metric functions. No video, no MediaPipe: everything here is testable with numbers.

Conventions: `t` = stimulus time (s) per analysed frame; `F` = dict of per-frame numpy arrays with keys
nose_x/y, lsh_x/y, rsh_x/y, lwr_x/y, rwr_x/y (normalised image coords, y grows DOWN),
scale (shoulder width), yaw, pitch (deg), child_found (bool). Missing values are NaN.
"""
import warnings

import numpy as np

import config as C


# ---------- small helpers ----------
def runs(mask):
    """(start, end_exclusive) index pairs for each run of True."""
    m = np.concatenate([[0], np.asarray(mask, bool).astype(int), [0]])
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _dt(t):
    return float(np.median(np.diff(t))) if len(t) > 1 else 0.0


def run_duration(t, s, e):
    return float(t[e - 1] - t[s] + _dt(t))


def first_hold(t, mask, min_s):
    """Time at which `mask` first starts a run lasting >= min_s, else None."""
    for s, e in runs(mask):
        if run_duration(t, s, e) >= min_s - 1e-9:
            return float(t[s])
    return None


def angdiff(a, b):
    return (np.asarray(a) - b + 180.0) % 360.0 - 180.0


def _window(t, t0, length):
    return (t >= t0) & (t <= t0 + length)


# ---------- child selection ----------
def select_child(cands, prev_center):
    """cands: list of (area, cx, cy). Smallest person is the child; when two people are similar in
    size (ambiguous), keep tracking whoever is nearest the previous child position.
    Returns (index or None, ambiguous)."""
    if not cands:
        return None, False
    order = sorted(range(len(cands)), key=lambda i: cands[i][0])
    smallest = order[0]
    ambiguous = len(cands) >= 2 and cands[order[0]][0] / cands[order[1]][0] > C.AMBIGUOUS_AREA_RATIO
    if ambiguous and prev_center is not None:
        d = [np.hypot(c[1] - prev_center[0], c[2] - prev_center[1]) for c in cands]
        j = int(np.argmin(d))
        if d[j] <= C.MAX_TRACK_JUMP:
            return j, True
    return smallest, ambiguous


# ---------- movement ----------
def movement(F):
    """Per-frame mean displacement of the visible nose/shoulders/wrists, in shoulder-widths. First frame NaN.
    Points out of view (NaN, e.g. hands below the frame) are skipped, not allowed to blank the whole frame."""
    pts = np.stack([np.stack([F[k + "_x"], F[k + "_y"]], axis=1)
                    for k in ("nose", "lsh", "rsh", "lwr", "rwr")], axis=1)  # (N, 5, 2)
    step = np.linalg.norm(np.diff(pts, axis=0), axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN frame -> NaN is fine
        d = np.nanmean(step, axis=1) / F["scale"][1:]
    return np.concatenate([[np.nan], d])


def bursts(per_sec_movement):
    """Number of separate seconds-runs where movement exceeds the burst threshold."""
    return len(runs(np.nan_to_num(per_sec_movement) > C.MOVE_BURST_THR))


# ---------- calibration / orientation / seat ----------
def calibrate(F, calib_mask):
    """Child's own 'looking at the screen' head pose and seated head height from the star clip.
    Falls back to the whole-session median (flagged) if the calibration had too few face frames."""
    use = calib_mask & ~np.isnan(F["yaw"])
    ok = int(use.sum()) >= 5
    if not ok:
        use = ~np.isnan(F["yaw"])
    if not use.any():
        return {"ok": False, "yaw": np.nan, "pitch": np.nan, "nose_y": np.nan, "scale": np.nan}
    yaw = F["yaw"][use]
    ref = np.nanmedian(yaw)
    return {
        "ok": ok,
        "yaw": float(ref + np.nanmedian(angdiff(yaw, ref))),
        "pitch": float(np.nanmedian(F["pitch"][use])),
        "nose_y": float(np.nanmedian(F["nose_y"][use])),
        "scale": float(np.nanmedian(F["scale"][use])),
    }


def oriented(F, cal):
    """Head within tolerance of the calibrated pose. Missing face = not oriented."""
    with np.errstate(invalid="ignore"):
        ori = (np.abs(angdiff(F["yaw"], cal["yaw"])) <= C.YAW_TOL) & \
              (np.abs(angdiff(F["pitch"], cal["pitch"])) <= C.PITCH_TOL)
    return np.asarray(ori, bool)


def smooth_oriented(t, ori):
    """Fill not-oriented gaps shorter than LOOKAWAY_MIN_S (detection flicker)."""
    ori = ori.copy()
    for s, e in runs(~ori):
        if s > 0 and e < len(ori) and run_duration(t, s, e) < C.LOOKAWAY_MIN_S:
            ori[s:e] = True
    return ori


def out_of_seat(F, cal):
    """Child not detected, or head moved far vertically from the seated baseline."""
    with np.errstate(invalid="ignore"):
        moved = np.abs(F["nose_y"] - cal["nose_y"]) / cal["scale"] > C.OUT_OF_SEAT_DY
    return ~np.asarray(F["child_found"], bool) | moved


def orientation_summary(t, ori):
    if len(t) == 0:
        return {"pct_oriented": np.nan, "lookaways": 0, "longest_oriented_s": 0.0}
    rs = runs(ori)
    return {
        "pct_oriented": 100.0 * float(np.mean(ori)),
        "lookaways": sum(1 for s, e in runs(~ori) if s > 0),
        "longest_oriented_s": max((run_duration(t, s, e) for s, e in rs), default=0.0),
    }


def recovery_time(t, ori, t0):
    """Seconds from event t0 until the head is oriented again for RECOVERY_HOLD_S after the first
    look-away within EVENT_POST_S. 0.0 = did not look away; None = never re-oriented."""
    away = np.flatnonzero((t >= t0) & (t <= t0 + C.EVENT_POST_S) & ~ori)
    if not len(away):
        return 0.0
    sel = t >= t[away[0]]
    start = first_hold(t[sel], ori[sel], C.RECOVERY_HOLD_S)
    return None if start is None else start - t0


# ---------- instruction-response action detectors ----------
# Each returns latency in seconds from instruction time t0, or None if not seen in the window.
def _hand(F, side):
    """Index fingertip where visible, else wrist (and wrist only for old frames.csv without fingertips).
    Fingertips separate 'hands together' / 'finger on nose' far better than wrists (webcam test 2026-12-11)."""
    wx, wy = F[side + "wr_x"], F[side + "wr_y"]
    if side + "ix_x" not in F:
        return wx, wy
    tip = ~np.isnan(F[side + "ix_x"])
    return np.where(tip, F[side + "ix_x"], wx), np.where(tip, F[side + "ix_y"], wy)


def detect_clap(t, F, t0):
    w = _window(t, t0, C.INSTRUCTION_WINDOW_S)
    (lx, ly), (rx, ry) = _hand(F, "l"), _hand(F, "r")
    d = np.hypot(lx - rx, ly - ry) / F["scale"]
    armed, cycles, first = False, 0, None
    for ti, di in zip(t[w], d[w]):
        if np.isnan(di):
            continue
        if di > C.CLAP_OPEN:
            armed = True
        elif di < C.CLAP_CLOSE and armed:
            armed, cycles = False, cycles + 1
            first = ti if first is None else first
            if cycles >= C.CLAP_MIN_CYCLES:
                return float(first - t0)
    return None


def detect_raise_hand(t, F, t0):
    w = _window(t, t0, C.INSTRUCTION_WINDOW_S)
    line = (F["lsh_y"] + F["rsh_y"]) / 2 - C.RAISE_MARGIN * F["scale"]
    with np.errstate(invalid="ignore"):
        up = (F["lwr_y"] < line) | (F["rwr_y"] < line)
    hit = first_hold(t[w], up[w], C.RAISE_MIN_S)
    return None if hit is None else hit - t0


def detect_touch_head(t, F, t0):
    w = _window(t, t0, C.INSTRUCTION_WINDOW_S)
    (lx, ly), (rx, ry) = _hand(F, "l"), _hand(F, "r")
    dl = np.hypot(lx - F["nose_x"], ly - F["nose_y"])
    dr = np.hypot(rx - F["nose_x"], ry - F["nose_y"])
    with np.errstate(invalid="ignore"):
        near = np.fmin(dl, dr) / F["scale"] < C.TOUCH_DIST
    hit = first_hold(t[w], near[w], C.TOUCH_MIN_S)
    return None if hit is None else hit - t0


def _vertical(t, F, t0, sign):
    pre = (t >= t0 - 1.0) & (t < t0)
    if not np.any(~np.isnan(F["nose_y"][pre])):
        return None
    base, sc = np.nanmedian(F["nose_y"][pre]), np.nanmedian(F["scale"][pre])
    w = _window(t, t0, C.INSTRUCTION_WINDOW_S)
    with np.errstate(invalid="ignore"):
        moved = sign * (F["nose_y"] - base) / sc > C.STAND_DY
    hit = first_hold(t[w], moved[w], C.STAND_MIN_S)
    return None if hit is None else hit - t0


def detect_stand_up(t, F, t0):
    return _vertical(t, F, t0, -1)   # head goes up = y decreases


def detect_sit_down(t, F, t0):
    return _vertical(t, F, t0, +1)


DETECTORS = {
    "clap": detect_clap,
    "raise_hand": detect_raise_hand,
    "touch_head": detect_touch_head,
    "stand_up": detect_stand_up,
    "sit_down": detect_sit_down,
}
