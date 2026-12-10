"""Smallest checks that fail if the metric logic breaks. Run: python test_metrics.py"""
import numpy as np

import metrics as M

FPS = 10


def still_child(n):
    """Seated child, shoulders 0.2 apart, hands resting low, facing the screen."""
    t = np.arange(n) / FPS
    F = {
        "nose_x": np.full(n, 0.5), "nose_y": np.full(n, 0.40),
        "lsh_x": np.full(n, 0.6), "lsh_y": np.full(n, 0.55),
        "rsh_x": np.full(n, 0.4), "rsh_y": np.full(n, 0.55),
        "lwr_x": np.full(n, 0.65), "lwr_y": np.full(n, 0.85),
        "rwr_x": np.full(n, 0.35), "rwr_y": np.full(n, 0.85),
        "scale": np.full(n, 0.2),
        "yaw": np.full(n, 5.0), "pitch": np.full(n, -10.0),
        "child_found": np.ones(n, bool),
    }
    return t, F


def test_orientation_and_recovery():
    t, F = still_child(300)                       # 30 s
    F["yaw"][100:150] = 60.0                       # real look-away 10-15 s
    F["yaw"][200:202] = 60.0                       # 0.2 s flicker: must not count
    cal = M.calibrate(F, t < 5)
    assert cal["ok"] and abs(cal["yaw"] - 5) < 1e-6
    ori = M.smooth_oriented(t, M.oriented(F, cal))
    s = M.orientation_summary(t, ori)
    assert s["lookaways"] == 1, s
    assert abs(s["pct_oriented"] - 100 * 250 / 300) < 1e-6, s
    assert abs(M.recovery_time(t, ori, 10.0) - 5.0) < 1e-6      # oriented again at 15 s, holds >= 3 s
    # event at 2 s, child turns away 8 s later (10 s) -> recovery counted to re-orientation at 15 s
    assert abs(M.recovery_time(t, ori, 2.0) - 13.0) < 1e-6
    assert M.recovery_time(t, ori, 16.0) == 0.0                 # never looked away after event
    F["yaw"][:] = 60.0
    assert M.recovery_time(t, M.oriented(F, cal), 0.0) is None


def test_out_of_seat_and_movement():
    t, F = still_child(100)
    F["nose_y"][50:70] = 0.15                      # head 1.25 shoulder-widths higher = standing
    F["child_found"][80:90] = False
    cal = M.calibrate(F, t < 3)
    oos = M.out_of_seat(F, cal)
    assert oos.sum() == 30, oos.sum()
    mv = M.movement(F)
    assert np.isnan(mv[0]) and mv[10] == 0 and mv[50] > 0
    F["lwr_x"][:] = F["lwr_y"][:] = np.nan                       # one hand out of frame all session
    mv = M.movement(F)
    assert mv[10] == 0 and mv[50] > 0, "hidden hand must not blank movement"


def test_detectors():
    t, F = still_child(200)
    t0 = 5.0
    assert all(fn(t, F, t0) is None for fn in M.DETECTORS.values()), "still child must trigger nothing"

    # clap: hands together/apart twice starting at 6 s
    _, C1 = still_child(200)
    for s, e in [(60, 63), (66, 69)]:
        C1["lwr_x"][s:e] = 0.51
        C1["rwr_x"][s:e] = 0.49
        C1["lwr_y"][s:e] = C1["rwr_y"][s:e] = 0.7
    assert abs(M.detect_clap(t, C1, t0) - 1.0) < 1e-6

    _, R = still_child(200)
    R["rwr_y"][70:80] = 0.3                        # wrist above shoulders for 1 s at 7 s
    assert abs(M.detect_raise_hand(t, R, t0) - 2.0) < 1e-6

    _, T = still_child(200)
    T["lwr_x"][55:60], T["lwr_y"][55:60] = 0.52, 0.42   # hand on nose at 5.5 s
    assert abs(M.detect_touch_head(t, T, t0) - 0.5) < 1e-6

    _, S = still_child(200)
    S["nose_y"][80:] = 0.2                         # head up by 1 shoulder-width at 8 s
    assert abs(M.detect_stand_up(t, S, t0) - 3.0) < 1e-6
    assert M.detect_sit_down(t, S, t0) is None

    # fingertips (when present) decide touch: hand held beside the head is not a touch, finger on nose is
    _, P = still_child(200)
    P["lix_x"], P["lix_y"] = P["lwr_x"].copy(), P["lwr_y"].copy() - 0.05
    P["rix_x"], P["rix_y"] = P["rwr_x"].copy(), P["rwr_y"].copy() - 0.05
    P["lwr_x"][55:], P["lwr_y"][55:] = 0.62, 0.50       # wrist up by the head...
    P["lix_x"][55:], P["lix_y"][55:] = 0.64, 0.30       # ...fingertip 0.72 shoulder-widths from nose
    assert M.detect_touch_head(t, P, t0) is None
    P["lix_x"][80:], P["lix_y"][80:] = 0.52, 0.42       # fingertip on nose at 8 s
    assert abs(M.detect_touch_head(t, P, t0) - 3.0) < 1e-6

    # outside the window = not a response
    assert M.detect_raise_hand(t, R, 15.0) is None


def test_select_child():
    adult, child = (0.20, 0.3, 0.5), (0.06, 0.7, 0.5)
    assert M.select_child([adult, child], None) == (1, False)
    a, b = (0.10, 0.3, 0.5), (0.09, 0.7, 0.5)    # similar sizes -> ambiguous, keep tracking
    assert M.select_child([a, b], (0.31, 0.5)) == (0, True)
    assert M.select_child([], None) == (None, False)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all metric checks passed")
