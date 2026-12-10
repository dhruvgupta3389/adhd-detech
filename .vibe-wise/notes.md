# vibe-wise notes: SCBOS V1 (2026-12-10)

## What was built
`scbos/` is a Raspberry Pi 5 program. A child watches a video while the Pi camera films them. The program then measures *observable behaviour* and writes a PDF and CSV files for a clinician.

**It never says "ADHD yes/no" and never labels emotions.** That was your deliberate choice: camera data cannot diagnose ADHD in a 3.5-year-old.

## The pipeline, one step per file
1. **`session.py`** (Pi only) records and plays at the same time.
   - A camera thread grabs frames into `video.avi` and writes the exact time of each frame to `camera_ts.csv`.
   - `mpv` plays a 10 s pulsing star and then your video.
   - Python listens to mpv over a socket (mpv's JSON IPC) and records:
     - the playback position, in `stimulus_clock.csv`
     - pause and resume, so the timeline does not shift
     - operator key presses 1–9, in `events.csv`
   - Both files use the same clock (`time.monotonic()`). That lets each camera frame be matched to *the second of the video the child was watching*. This matching is the core of the whole system.
2. **`analyse.py`** turns the video into numbers. It runs on any PC.
   - At 10 frames per second it runs two MediaPipe models:
     - **Pose:** nose, shoulder and wrist points, for up to 2 people.
     - **Face:** head angles (yaw and pitch) plus "blendshapes", 0–1 scores of facial muscle movement.
   - The child is taken to be the *smallest* person. If the two people are about the same size, it follows whoever was the child in the frame before.
   - Output: `frames.csv`, one row per analysed frame.
3. **`metrics.py`** is pure maths with no video, so it can be unit-tested. It measures in "shoulder-widths", so the numbers do not change when the child sits closer or further away.
   - **Calibration:** during the star clip, the child's typical head angle becomes *their own* "looking at the screen" reference.
   - **Oriented:** within ±20° yaw and ±15° pitch of that reference. Gaps shorter than 0.5 s are ignored as flicker.
   - **Recovery time:** after an event, how long until the head is back on the screen for 3 s in a row. This is the seed of the Behavioural Regulation Index.
   - **Instruction detectors** are simple geometric rules:

     | Instruction | Rule |
     |---|---|
     | clap | wrists come together twice |
     | raise hand | a wrist goes above the shoulder line |
     | touch head | a wrist comes near the nose |
     | stand / sit | the head moves up or down compared with the previous second |
4. **`report.py`** writes:
   - `seconds.csv`
   - tables per segment, per event and per instruction
   - timelines
   - `report.pdf`, with a "not diagnostic" footer on every page
   - `coding_sheet.csv`, with empty columns where a human observer fills in what *they* saw. Comparing the two later validates the system.
5. **`export.py`** makes an AES-256 7z with `py7zr`. It reopens the archive with the password before it deletes anything.
6. **`app.py`** is the Tkinter menu that runs steps 1 → 4. Background work talks to the window only through a queue, because Tkinter is not thread-safe.

## Key ideas worth remembering
- **Keep hardware code in one file.** Only `session.py` needs the Pi, so everything else could be tested on Windows.
- **Flush data while recording.** A crash then loses seconds, not the whole session.
- **Per-child calibration beats fixed thresholds.** The camera sits above the screen, so "looking at the screen" means a downward head tilt, and the amount differs for every child.
- **All thresholds live in `config.py`.** A real room will need tuning.

## Verified so far (on Windows)
- `test_metrics.py` passes. It covers look-aways, recovery, all 5 action detectors, and child selection.
- End-to-end with synthetic data:
  - Real MediaPipe runs, and simulated dropped frames are detected.
  - Report numbers match the values planted in the data: raise-hand latency 2.0 s, recovery 7.0 s.
  - Export accepts the right password, rejects a wrong one and a too-short one, and deletes only after the archive is verified.

**Not yet verified:**
- `session.py` on a real Pi (camera plus mpv)
- accuracy on real children

## Known limits (also in the README)
- Choosing the smallest person can fail when a parent is close to the camera.
- Data stays unencrypted on the Pi until it is exported.
- Head direction is not eye gaze.
- The models are trained mostly on adults.

## 2026-12-11 - First real-person test (webcam clip) and 3 fixes
Guided 76 s webcam clip of an adult (scratch `webcam_test.py` showed prompts on screen at known times = ground truth).
Raise hand (2.0 s) and touch nose (3.2 s) were detected correctly. The test exposed three real bugs:
1. **Movement went blank when a hand was out of view.** `movement()` averaged 5 points with plain `mean`, so one NaN
   wrist made the whole frame NaN. Fix: `np.nanmean` over the visible points. Lesson: on real video, missing
   landmarks are normal, not an edge case - every average over landmarks must skip NaN.
2. **Recovery time said 0.1 s while "looked away" said yes.** Recovery was measured from the event to the first 3 s of
   orientation - but a child still facing the screen at the event (who turns away a few seconds later) already
   satisfies that. Fix: find the first look-away within EVENT_POST_S, then measure until re-oriented. 0 = never looked away.
3. **"Clap: no" when the hands were simply off-camera.** Laptop camera only saw hands 43% of the time. A clinical report
   must not turn "could not see" into "did not do". Fix: hand actions with hands visible <50% of the response window
   report "hands not visible"; page 1 now shows hands-visible % with a framing warning.
Still open: stand up / sit down not detected (head moved ~0.3 shoulder-widths vs STAND_DY 0.6) - need to know if the
person fully stood; look-away test was weak because prompts were on screen (had to look back to read them).

## 2026-12-11 (later) - Clip 2 (spoken prompts, better framing) and fingertip fix
Spoken instructions (Windows speech in one long-lived PowerShell process, so no start-up delay) let the person look
away for real. Framing the lap raised hands-visible from 43% to 100%.
Frame-level data showed clap and touch-nose were *near misses* with wrists. Wrists are the wrong point: in a clap the
wrists stay ~0.45 shoulder-widths apart, and touching the nose leaves the wrist a hand-length below it (0.62) - about the
same as a hand resting beside the head (0.68). Index fingertips (pose points 19/20) separate them cleanly:
clap 0.19-0.32 vs apart 1.2; nose touch 0.30-0.45 vs hand by head 0.68+. So `analyse.py` now records lix/rix, and
`metrics._hand()` uses the fingertip where visible, else the wrist. TOUCH_DIST 0.6 -> 0.5 (fingertip units).
Result on both clips: clap, raise hand, touch nose all detected. Lesson: when a detector "nearly" fires, look at
frame-level numbers before nudging a threshold - the fix here was measuring the right body point, not a looser number.
Still open: stand up / sit down never fired (head did not rise in either clip).
Stand-up result confirmed correct: the tester only half-rose, so "no" was right. Same visibility rule extended:
if the head (nose) is missing >50% of a stand_up/sit_down window, the report says "child out of view", not "no"
(a standing child's head can leave the top of the frame). Stand-up has still never been seen to fire on a real
full stand - that true-positive check is pending (needs a full stand in the real Pi setup).

## 2026-12-11 - Pushed to GitHub (dhruvgupta3389/adhd-detcte, private)
.gitignore keeps out .claude/, .env*, .venv/, child data (sessions/, video files, .7z exports), stimulus videos and
the model files (setup.sh downloads them). .gitattributes forces LF on *.sh so setup.sh runs on the Pi.
Gotcha: "receiving end does not support this repository's hash algorithm" meant the GitHub repo was SHA-256 and the
local repo SHA-1. Packet trace showed `object-format=sha256` and a 64-zero id. Fix: `git init --object-format=sha256`.
A repo's hash format cannot be converted later - clones of this repo need Git 2.29+.
