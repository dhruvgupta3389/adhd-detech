"""frames.csv + events.csv -> seconds.csv, coding_sheet.csv, report.pdf

usage: python report.py SESSION_DIR
Observational measures only. No diagnosis, no emotion labels, no comparison to norms.
"""
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import config as C  # noqa: E402
import metrics as M  # noqa: E402

FOOTER = "Behavioural observation only - not a diagnostic tool. Values are not compared to norms."
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"     # categorical slots 1-3 (validated set)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
HAND_ACTIONS = ("clap", "raise_hand", "touch_head")
BODY_ACTIONS = ("stand_up", "sit_down")
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})


# ---------- loading ----------
def load_frames(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("frames.csv is empty: no frames were analysed")
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    phase = np.array(cols.pop("phase"))
    F = {k: np.array([float(x) if x != "" else np.nan for x in v]) for k, v in cols.items()}
    for k in ("child_found", "ambiguous", "face_found"):
        F[k] = F[k].astype(bool)
    return phase, F


def load_events(session):
    p = Path(session) / "events.csv"
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return sorted(({"time_s": float(r["time_s"]), "type": r["type"], "label": r["label"],
                        "source": r.get("source", "planned")} for r in csv.DictReader(f)),
                      key=lambda e: e["time_s"])


def _json(p):
    return json.loads(p.read_text()) if p.exists() else {}


def fmt(v, nd=1):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def nanmean(a):
    a = np.asarray(a, float)
    return float(np.nanmean(a)) if np.any(~np.isnan(a)) else math.nan


# ---------- computing ----------
def compute(session):
    session = Path(session)
    phase, F = load_frames(session / "frames.csv")
    cal = M.calibrate(F, phase == "calib")
    s = phase == "stim"
    t = F["t_stim"][s]
    Fs = {k: v[s] for k, v in F.items()}
    if len(t) == 0:
        raise RuntimeError("no stimulus frames analysed")
    ori = M.smooth_oriented(t, M.oriented(Fs, cal)) if not math.isnan(cal["yaw"]) else np.zeros(len(t), bool)
    oos = M.out_of_seat(Fs, cal) if not math.isnan(cal["nose_y"]) else ~Fs["child_found"]
    mv = M.movement(Fs)
    hands_vis = ~np.isnan(Fs["lwr_x"]) | ~np.isnan(Fs["rwr_x"])
    head_vis = ~np.isnan(Fs["nose_y"])

    # per second
    sec = np.floor(t).astype(int)
    seconds = []
    for k in np.unique(sec):
        m = sec == k
        seconds.append({"second": int(k), "movement": nanmean(mv[m]), "oriented": float(ori[m].mean()),
                        "out_of_seat": float(oos[m].mean()), "face": float(Fs["face_found"][m].mean()),
                        "smile": nanmean(Fs["smile"][m]), "brow_down": nanmean(Fs["brow_down"][m]),
                        "jaw_open": nanmean(Fs["jaw_open"][m])})
    sec_t = np.array([r["second"] for r in seconds])
    sec_mv = np.array([r["movement"] for r in seconds])

    events = load_events(session)
    end = float(t.max())
    starts = [e for e in events if e["type"] == "segment"]
    if not starts or starts[0]["time_s"] > t.min() + 0.5:
        starts = [{"time_s": float(t.min()), "label": "(start)"}] + starts
    segments = []
    for i, sg in enumerate(starts):
        a, b = sg["time_s"], starts[i + 1]["time_s"] if i + 1 < len(starts) else end + 1e-6
        m = (t >= a) & (t < b)
        if not m.any():
            continue
        sm = (sec_t >= a) & (sec_t < b)
        segments.append({"segment": sg["label"], "start_s": a, "dur_s": float(min(b, end) - a),
                         **M.orientation_summary(t[m], ori[m]),
                         "movement": nanmean(mv[m]), "bursts": M.bursts(sec_mv[sm]),
                         "pct_out_of_seat": 100 * float(oos[m].mean()),
                         "smile": nanmean(Fs["smile"][m]), "brow_down": nanmean(Fs["brow_down"][m]),
                         "jaw_open": nanmean(Fs["jaw_open"][m])})

    ev_rows = []
    for e in (e for e in events if e["type"] == "event"):
        t0 = e["time_s"]
        pre = (t >= t0 - C.EVENT_PRE_S) & (t < t0)
        post = (t >= t0) & (t <= t0 + C.EVENT_POST_S)
        ev_rows.append({**e, "move_change": nanmean(mv[post]) - nanmean(mv[pre]),
                        "looked_away": bool(post.any() and (~ori[post]).any()),
                        "left_seat": bool(post.any() and oos[post].any()),
                        "recovery_s": M.recovery_time(t, ori, t0)})

    ins_rows = []
    for e in (e for e in events if e["type"] == "instruction"):
        fn = M.DETECTORS.get(e["label"])
        lat = fn(t, Fs, e["time_s"]) if fn else None
        near = int(np.argmin(np.abs(t - e["time_s"])))
        win = (t >= e["time_s"]) & (t <= e["time_s"] + C.INSTRUCTION_WINDOW_S)
        # an action we could not see is "not visible", never "no" (hands off-frame; head above frame when standing)
        vis = hands_vis if e["label"] in HAND_ACTIONS else head_vis if e["label"] in BODY_ACTIONS else None
        visible = vis is None or not win.any() or float(vis[win].mean()) >= 0.5
        ins_rows.append({**e, "known": fn is not None, "responded": lat is not None, "latency_s": lat,
                         "visible": visible,
                         "oriented_at_instruction": bool(ori[near])})

    quality = {"child_detected_pct": 100 * float(Fs["child_found"].mean()),
               "face_detected_pct": 100 * float(Fs["face_found"].mean()),
               "ambiguous_child_pct": 100 * float(Fs["ambiguous"].mean()),
               "hands_visible_pct": 100 * float(hands_vis.mean()),
               "calibration_ok": cal["ok"], **_json(session / "analysis.json")}
    return {"t": t, "mv": mv, "ori": ori, "oos": oos, "seconds": seconds, "segments": segments,
            "events": ev_rows, "instructions": ins_rows, "quality": quality, "cal": cal,
            "meta": _json(session / "meta.json"), "all_events": events}


# ---------- writing ----------
def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None or (isinstance(v, float) and math.isnan(v)) else
                            round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def action_seen(i):
    if i["responded"]:
        return "yes"
    if not i["known"]:
        return "unknown action"
    if i["visible"]:
        return "no"
    return "hands not visible" if i["label"] in HAND_ACTIONS else "child out of view"


def coding_sheet(path, R):
    cols = ["row_type", "time_s", "label", "sys_oriented", "sys_out_of_seat", "sys_movement_burst",
            "sys_responded", "sys_latency_s", "coder_oriented", "coder_out_of_seat",
            "coder_movement_burst", "coder_responded", "coder_latency_s", "coder_notes"]
    rows = [{"row_type": "second", "time_s": r["second"], "sys_oriented": int(r["oriented"] >= 0.5),
             "sys_out_of_seat": int(r["out_of_seat"] >= 0.5),
             "sys_movement_burst": int(np.nan_to_num(r["movement"]) > C.MOVE_BURST_THR)} for r in R["seconds"]]
    rows += [{"row_type": "instruction", "time_s": i["time_s"], "label": i["label"],
              "sys_responded": action_seen(i), "sys_latency_s": i["latency_s"]} for i in R["instructions"]]
    write_csv(path, rows, cols)


def _page(pdf, fig):
    fig.text(0.5, 0.02, FOOTER, ha="center", fontsize=7, color=INK2)
    pdf.savefig(fig)
    plt.close(fig)


def _table_pages(pdf, title, header, rows, per_page=28):
    for p in range(0, max(len(rows), 1), per_page):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.06, 0.95, title + (" (cont.)" if p else ""), fontsize=12, weight="bold")
        chunk = rows[p:p + per_page] or [["(none)"] + [""] * (len(header) - 1)]
        ax = fig.add_axes([0.04, 0.08, 0.92, 0.84])
        ax.axis("off")
        tb = ax.table(cellText=chunk, colLabels=header, loc="upper center", cellLoc="left")
        tb.auto_set_font_size(False)
        tb.set_fontsize(7)
        tb.scale(1, 1.4)
        for (r, _), cell in tb.get_celld().items():
            cell.set_edgecolor(GRID)
            if r == 0:
                cell.set_text_props(weight="bold")
                cell.set_height(cell.get_height() * 2)     # headers wrap onto two lines
        _page(pdf, fig)


def write_pdf(path, R):
    q, meta, cal = R["quality"], R["meta"], R["cal"]
    with PdfPages(path) as pdf:
        # page 1 - session and data quality
        fig = plt.figure(figsize=(8.27, 11.69))
        lines = [
            ("SCBOS behavioural observation report", 15, "bold"),
            ("", 9, "normal"),
            (f"Child ID: {meta.get('child_id', '-')}     Date: {meta.get('date', '-')}", 10, "normal"),
            (f"Stimulus: {meta.get('stimulus', '-')}     Software: {meta.get('version', C.VERSION)}", 10, "normal"),
            ("", 9, "normal"),
            ("Data quality", 12, "bold"),
            (f"Child detected in {q['child_detected_pct']:.0f}% of analysed frames; "
             f"face detected in {q['face_detected_pct']:.0f}%.", 9, "normal"),
            (f"Ambiguous child selection (two similar-sized people): {q['ambiguous_child_pct']:.0f}% of frames.", 9, "normal"),
            (f"At least one hand visible in {q['hands_visible_pct']:.0f}% of frames"
             + (" - LOW: hand actions may be missed." if q['hands_visible_pct'] < 50 else "."), 9, "normal"),
            *([("   Frame the camera to include the child's lap/table.", 9, "normal")]
              if q['hands_visible_pct'] < 50 else []),
            (f"Calibration (look-at-star clip): {'OK' if cal['ok'] else 'FAILED - whole-session head pose used as reference'}.", 9, "normal"),
            (f"Camera frames dropped during recording: {q.get('dropped_frames', '-')} of {q.get('camera_frames', '-')}.", 9, "normal"),
            (f"Analysed at {C.ANALYSE_FPS} fps: {q.get('analysed_frames', '-')} frames.", 9, "normal"),
            ("", 9, "normal"),
            ("How to read this", 12, "bold"),
            ("'Head oriented' = head pose within tolerance of this child's own calibrated screen-facing pose.", 9, "normal"),
            ("It is head direction, not eye gaze. Facial values are movement features (0-1), not emotions.", 9, "normal"),
            ("Movement = mean landmark motion per frame in shoulder-widths. Landmark models are trained", 9, "normal"),
            ("mostly on adults; accuracy on young children has not yet been validated against human coding.", 9, "normal"),
        ]
        y = 0.94
        for text, size, weight in lines:
            fig.text(0.07, y, text, fontsize=size, weight=weight)
            y -= 0.028 if size < 12 else 0.035
        _page(pdf, fig)

        seg_rows = [[s["segment"][:28], fmt(s["start_s"]), fmt(s["dur_s"]), fmt(s["pct_oriented"], 0),
                     s["lookaways"], fmt(s["longest_oriented_s"]), fmt(s["movement"], 3), s["bursts"],
                     fmt(s["pct_out_of_seat"], 0), fmt(s["smile"], 2), fmt(s["brow_down"], 2),
                     fmt(s["jaw_open"], 2)] for s in R["segments"]]
        _table_pages(pdf, "Segment summary", ["Segment", "Start\ns", "Dur\ns", "% head\noriented", "Look-\naways",
                                              "Longest\noriented s", "Move-\nment", "Bursts", "% out\nof seat",
                                              "Smile", "Brow\ndown", "Jaw\nopen"], seg_rows)

        # page - timelines (one measure per panel, one axis each)
        S = R["seconds"]
        x = [r["second"] for r in S]
        fig, axes = plt.subplots(4, 1, figsize=(8.27, 11.69), sharex=True)
        fig.subplots_adjust(top=0.93, bottom=0.08, hspace=0.35, left=0.1, right=0.95)
        fig.text(0.07, 0.96, "Per-second timelines (stimulus time)", fontsize=12, weight="bold")
        panels = [("Movement (shoulder-widths/frame)", [("movement", BLUE, None)]),
                  ("Fraction of second head oriented", [("oriented", BLUE, None)]),
                  ("Fraction of second out of seat / not detected", [("out_of_seat", BLUE, None)]),
                  ("Facial movement features (0-1)", [("smile", BLUE, "smile"), ("brow_down", ORANGE, "brow down"),
                                                      ("jaw_open", AQUA, "jaw open")])]
        for ax, (title, series) in zip(axes, panels):
            for key, col, lab in series:
                ax.plot(x, [r[key] for r in S], color=col, lw=1.5, label=lab)
            ax.set_title(title, loc="left", fontsize=9)
            ax.grid(axis="y", color=GRID, lw=0.6)
            for e in R["all_events"]:
                if e["type"] == "segment":
                    continue
                ax.axvline(e["time_s"], color=INK2, lw=0.8, ls="--" if e["type"] == "instruction" else ":")
            if len(series) > 1:
                ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
        for e in R["all_events"]:
            if e["type"] != "segment":
                axes[0].annotate(e["label"][:14], (e["time_s"], 1.0), xycoords=("data", "axes fraction"),
                                 rotation=90, fontsize=6, color=INK2, va="top", ha="right")
        axes[-1].set_xlabel("seconds   (dashed = instruction, dotted = event)")
        _page(pdf, fig)

        ins = [[fmt(i["time_s"]), i["label"], action_seen(i),
                fmt(i["latency_s"]), "yes" if i["oriented_at_instruction"] else "no"] for i in R["instructions"]]
        _table_pages(pdf, "Instruction-response", ["Time s", "Instruction", "Action seen", "Latency s",
                                                   "Head oriented\nat instruction"], ins)
        ev = [[fmt(e["time_s"]), e["label"][:30], e["source"], fmt(e["move_change"], 3),
               "yes" if e["looked_away"] else "no", "yes" if e["left_seat"] else "no",
               fmt(e["recovery_s"]) if e["recovery_s"] is not None else "not within session"] for e in R["events"]]
        _table_pages(pdf, "Event responses", ["Time s", "Event", "Source", "Movement\nchange", "Looked\naway",
                                              "Left\nseat", f"Recovery s\n(oriented {C.RECOVERY_HOLD_S:.0f} s)"], ev)


def report(session, progress=print):
    session = Path(session)
    R = compute(session)
    write_csv(session / "seconds.csv", R["seconds"], list(R["seconds"][0]))
    coding_sheet(session / "coding_sheet.csv", R)
    write_pdf(session / "report.pdf", R)
    progress(f"report written: {session / 'report.pdf'}")
    return session / "report.pdf"


if __name__ == "__main__":
    report(sys.argv[1])
