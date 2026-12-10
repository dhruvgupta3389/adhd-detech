# SCBOS V1 – behavioural observation on Raspberry Pi 5

> **This is not a diagnostic tool.** It records *observable behaviour* for a clinician to interpret:
> movement, head orientation, facial movement features, and responses to instructions and events.
> There is no ADHD yes/no output, no emotion labelling, and no comparison to norms.

## Hardware
- Raspberry Pi 5 8 GB
- Camera Module 3, placed **on top of the screen** and facing the child
- One HDMI screen with speakers
- The child sits about 1–1.5 m from the screen

## Setup (once, on the Pi)
```bash
bash setup.sh
```

## Stimulus videos
Put each video in `stimuli/`. Next to each video, add an events file with the same name:

```
stimuli/story1.mp4
stimuli/story1.events.csv
```

In `story1.events.csv`, times are in seconds from the start of the video:
```
time_s,type,label
0,segment,intro
30,segment,difficult task
45,instruction,clap
70,instruction,raise_hand
95,instruction,touch_head
120,instruction,stand_up
135,instruction,sit_down
150,event,tower falls
```

| Type | What it does |
|---|---|
| `segment` | Starts a new part of the summary table. |
| `instruction` | The label must be `clap`, `raise_hand`, `touch_head`, `stand_up` or `sit_down`. The report shows whether the action was seen within 8 s, and how fast. |
| `event` | Anything the child reacts to. The report shows the movement change, any look-away or leaving the seat, and the recovery time. |

## Running a session
1. Start the app: `.venv/bin/python app.py`
2. Enter a **coded** child ID such as `C001`. The app refuses names.
3. Pick the stimulus video.
4. Tick "keep raw video" **only** if the consent covers storing video.
5. Press **Start**. The screen shows a pulsing star for 10 s ("look at the star"). This calibrates *this child's* screen-facing head pose. The stimulus plays after it.
6. During playback, the operator uses these keys:

   | Key | Meaning |
   |---|---|
   | 1 | left seat |
   | 2 | distress |
   | 3 | returned to task |
   | 4 | parent intervened |
   | 5 | external distraction |
   | 6–9 | free marks |
   | p / space | pause |
   | q | stop |

   The labels can be changed in `config.py` (`KEY_LABELS`).
7. Analysis then runs on the Pi and takes a few minutes. The output goes to `sessions/<ID>_<date>/`:

   | File | Contents |
   |---|---|
   | `report.pdf` | The clinician report. |
   | `seconds.csv` | Values for each second. |
   | `frames.csv` | Raw landmarks, 10 per second. |
   | `coding_sheet.csv` | Blank columns for a human coder (validation). |
   | `events.csv`, `meta.json`, `analysis.json` | Session details. |

   If "keep raw video" was not ticked, the raw video is deleted after analysis.

## Export (encrypted)
1. Click **Export to USB**.
2. Choose the sessions, the USB folder and a password of at least 10 characters.

The app writes an AES-256 7z file. File names inside it are hidden too. It then checks the archive with that password. Pi copies are deleted only after that check, and only if you ticked the option and confirmed. To open the archive on a PC, use 7-Zip.

## Testing on a PC (no Pi needed)
```bash
python test_metrics.py
python analyse.py my_test_session --video clip.mp4 --calib-seconds 5
python report.py my_test_session
```
On a PC there are no Pi clock files. Instead, the first `--calib-seconds` of the clip count as the calibration star. To score instructions and events, put an `events.csv` (`time_s,type,label,source`) in the session folder.

## Known limits (read before using results)
- **Child selection:** the system treats the *smallest* detected person as the child. This fails when the parent leans back, sits farther away, or holds the child on their lap. Frames where it is unsure are flagged as ambiguous in the report. The upgrade path is a seat zone drawn by the operator.
- **Data on the Pi is not encrypted until export.**
  - Export regularly and delete the Pi copies after export.
  - Keep raw video only when it is needed.
  - Check that this matches your ethics approval.
- Head orientation is not eye gaze.
- The landmark models are trained mostly on adults. Validate against human coding (`coding_sheet.csv`) before relying on any measure.
- While playback is paused, frames are counted at the pause time.
- All thresholds are in `config.py`. Tune them after dry runs in the real room.
- Recording and playback share the Pi's CPU. The report shows how many camera frames were dropped. If many were dropped, lower `CAM_SIZE` or `CAM_FPS`.
