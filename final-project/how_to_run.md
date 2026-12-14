# How to run BantAI-Aral

All commands are run from the `final-project/` folder on Windows (cmd). The app runs on the CPU, so no GPU is needed.

## 1. Setup (once)

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
cd final-project
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

`--python .venv\Scripts\python.exe` makes sure the packages go into this project's `.venv` and not into another active environment.

The trained models must be in `runs/`:
- `runs/eye_state/eye_model.pt` (eye state, MobileNetV2)
- `runs/phone_detection/train/weights/best.pt` (phone detector, YOLOv8n)

The MediaPipe face model (`app/face_landmarker.task`) downloads by itself on the first run.

In VS Code, pick the interpreter `final-project\.venv\Scripts\python.exe` (`Ctrl+Shift+P` → **Python: Select Interpreter**) so the editor stops underlining the imports.

## 2. Activate the environment (every new terminal)

```
cd final-project
.venv\Scripts\activate
```

The prompt should now start with `(final-project)`. Close other apps that use the camera (Zoom, Teams).

## 3. Check the alarm rules (no camera needed)

```
python app/test_rules.py
```

It should print `All rule checks passed.`

## 4. Calibrate the head tilt

```
python app/bantay_aral.py --calibrate
```

A window shows a large `pitch:` number. Alarms are off in this mode.

1. Look at the screen normally and note the pitch.
2. Look down at a notebook as if writing and note the pitch.
3. Press `q`.

Set `PITCH_DOWN_DEG` in the settings block at the top of `app/bantay_aral.py` to a value between the two. If looking down gives a *smaller* number than looking at the screen, change `pitch > PITCH_DOWN_DEG` to `pitch < PITCH_DOWN_DEG` in the main loop.

## 5. Run the app on the webcam

```
python app/bantay_aral.py
```

Loading takes about 10–20 s. The overlay (top-left) shows FPS, phone status, p_closed per eye and head pitch. Press `q` to quit. The terminal then prints the average FPS.

| Do this | Expected |
|---|---|
| Look at the screen normally | p_closed near 0.0, no alarm |
| Close your eyes for 3 s | sound + **"Wake up!"** after about 2 s |
| Look down at notes, eyes lowered | "WRITING (eye rule paused)", no alarm |
| Hold your phone in view for 4 s | orange box, sound + **"Put your phone away!"** after about 2–3 s |
| Keep the phone there | the alarm repeats every 5 s, not nonstop |
| Cover the camera | "no face", no eye alarm |

To compare with the pretrained COCO model:

```
python app/bantay_aral.py --phone-model yolov8n.pt
```

## 6. System test on a recorded session

1. Record a video of yourself studying with a few planned distractions (phone, eyes closed, writing notes).
2. Run the app on it and log every alarm:
   ```
   python app/bantay_aral.py --source path\to\video.mp4 --log events.csv
   ```
   Times in `events.csv` are seconds into the video.
3. Watch the video and write `labels.csv` by hand, one row per real distraction:
   ```
   start_s,end_s,type
   10,20,phone
   60,62.5,eyes
   ```
   `type` is `phone` or `eyes`.
4. Score it:
   ```
   python app/score_events.py events.csv labels.csv
   ```
   - **Precision:** the share of alarms that fell inside a real labeled event (up to 1 s after it ends).
   - **Recall:** the share of labeled events that got at least one alarm.

## Command-line options

| Option | Meaning |
|---|---|
| `--source 0` | webcam index (default 0), or a video file path |
| `--log events.csv` | write one CSV row per alarm |
| `--calibrate` | show the head pitch large and turn alarms off |
| `--phone-model PATH` | other YOLO weights, e.g. `yolov8n.pt` |

All thresholds (seconds, ratios, confidence, cooldown) are in the settings block at the top of `app/bantay_aral.py`.

## Privacy

Everything runs locally. The app never saves frames or video. The only file it writes is the optional `--log` CSV.
