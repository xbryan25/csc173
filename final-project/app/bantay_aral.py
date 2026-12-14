"""BantAI-Aral: a study-focus webcam app.

Watches the student through the webcam and raises an alarm (sound + red banner) when:
  - a phone is visible for most of the last 3 seconds  -> "Put your phone away!"
  - both eyes stay closed for 2 seconds                 -> "Wake up!"
The eye rule is paused while the head is tilted down (writing notes), because lowered
eyelids look closed from the camera.

Run:   python app/bantay_aral.py --source 0                 (webcam)
       python app/bantay_aral.py --source session.mp4 --log events.csv
       python app/bantay_aral.py --calibrate                (pick PITCH_DOWN_DEG)
Nothing is saved except the optional --log CSV. Press q to quit.
"""

import argparse
import csv
import math
import time
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image
from torch import nn
from torchvision import models, transforms
from ultralytics import YOLO
from ultralytics.engine.results import Results

# ---------------- Settings (all the numbers in one place) ----------------
ROOT = Path(__file__).resolve().parent.parent  # final-project/
EYE_WEIGHTS = ROOT / "runs/eye_state/eye_model.pt"
PHONE_WEIGHTS = ROOT / "runs/phone_detection/train/weights/best.pt"
FACE_TASK = Path(__file__).resolve().parent / "face_landmarker.task"
FACE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

P_CLOSED_THRESHOLD = 0.5  # eye counts as closed if p_closed > this
EYE_CLOSED_SECONDS = 2.0  # eyes closed this long -> "Wake up!"
PITCH_DOWN_DEG = (
    22.0  # head pitch above this = writing posture (set it with --calibrate)
)

PHONE_EVERY_N_FRAMES = 3  # run YOLO on every 3rd frame (CPU is slow)
PHONE_IMGSZ = 320  # YOLO input size (faster than 640, almost the same mAP)
PHONE_CONF = 0.45  # minimum YOLO confidence
PHONE_MAX_AREA = 0.5  # ignore boxes bigger than 50% of the frame (they were nonsense)
PHONE_WINDOW_SECONDS = 3.0  # sliding window length
PHONE_RATIO = 0.6  # phone found in >= 60% of checks in the window -> alarm
PHONE_MIN_CHECKS = 3  # need at least this many checks before judging the window

COOLDOWN_SECONDS = 5.0  # same alarm can't repeat sooner than this
BANNER_SECONDS = 3.0  # how long the red banner stays on screen

MESSAGES = {"phone": "Put your phone away!", "eyes": "Wake up!"}
# Custom alarm sounds (WAV only: winsound can't play MP3). Missing file -> Windows system sound.
SOUNDS = {k: Path(__file__).resolve().parent / "sounds" / f"{k}.wav" for k in MESSAGES}

# ---------------- Eye model preprocessing (must match the training notebook) ----------------
EYE_LANDMARKS = {  # MediaPipe Face Mesh indices around each eye
    "right": [
        33,
        7,
        163,
        144,
        145,
        153,
        154,
        155,
        133,
        173,
        157,
        158,
        159,
        160,
        161,
        246,
    ],
    "left": [
        362,
        382,
        381,
        380,
        374,
        373,
        390,
        249,
        263,
        466,
        388,
        387,
        386,
        385,
        384,
        398,
    ],
}
CROP_SCALE = 1.6  # crop side = eye width x this

eval_tf = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def crop_eyes(rgb, landmarks, scale=CROP_SCALE):
    """rgb: HxWx3 uint8 image. landmarks: MediaPipe face landmarks (normalized x, y).
    Returns one square grayscale PIL crop per eye, centred on the eye."""
    h, w = rgb.shape[:2]
    gray = Image.fromarray(rgb).convert("L")
    crops = []
    for idx in EYE_LANDMARKS.values():
        xs = np.array([landmarks[i].x for i in idx]) * w
        ys = np.array([landmarks[i].y for i in idx]) * h
        cx, cy = xs.mean(), ys.mean()
        side = (xs.max() - xs.min()) * scale
        box = (
            int(cx - side / 2),
            int(cy - side / 2),
            int(cx + side / 2),
            int(cy + side / 2),
        )
        crops.append(gray.crop(box))
    return crops


# ---------------- Alarm rules (plain functions so test_rules.py can check them) ----------------
def eyes_alarm_due(closed_since, now):
    """True if the eyes have been closed (since time closed_since) for long enough."""
    return closed_since is not None and now - closed_since >= EYE_CLOSED_SECONDS


def phone_alarm_due(window, now):
    """window: deque of (time, phone_found) for YOLO-checked frames.
    Drops checks older than the window, then True if enough of the rest found a phone."""
    while window and now - window[0][0] > PHONE_WINDOW_SECONDS:
        window.popleft()
    if len(window) < PHONE_MIN_CHECKS:
        return False
    found = sum(1 for _, f in window if f)
    return found / len(window) >= PHONE_RATIO


def head_pitch_deg(matrix):
    """Up/down head angle (rotation around the x axis) from MediaPipe's 4x4 face transform."""
    r = np.asarray(matrix)[:3, :3]
    return math.degrees(math.atan2(r[2, 1], r[2, 2]))


# ---------------- Alarm sound (never blocks the video loop) ----------------
try:
    import winsound

    def play_alarm(kind):
        if SOUNDS[kind].exists():  # custom WAV for this alarm type
            winsound.PlaySound(
                str(SOUNDS[kind]), winsound.SND_FILENAME | winsound.SND_ASYNC
            )  # ASYNC = don't wait
        else:
            winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)
except ImportError:  # not Windows

    def play_alarm(kind):
        print("\a", end="", flush=True)


# ---------------- Model loading ----------------
def load_eye_model():
    """MobileNetV2 with a 2-class head (0 = closed, 1 = open), same as in training."""
    m = models.mobilenet_v2(weights=None)
    m.classifier[1] = nn.Linear(m.last_channel, 2)
    m.load_state_dict(torch.load(EYE_WEIGHTS, map_location="cpu"))
    m.eval()
    return m


def load_face_landmarker():
    """MediaPipe Face Landmarker (pretrained). Downloads the model file once."""
    if not FACE_TASK.exists():
        print("Downloading face_landmarker.task ...")
        urllib.request.urlretrieve(FACE_TASK_URL, FACE_TASK)
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(FACE_TASK)),
        running_mode=vision.RunningMode.VIDEO,  # video mode: tracks the face between frames
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        output_facial_transformation_matrixes=True,  # needed for head pitch
    )
    return vision.FaceLandmarker.create_from_options(options)


# ---------------- Drawing helpers ----------------
def put(img, text, y, color=(255, 255, 255), scale=0.6):
    """Write one line of overlay text with a black outline so it reads on any background."""
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def draw_banner(img, text):
    """Big red banner across the top of the frame."""
    cv2.rectangle(img, (0, 0), (img.shape[1], 80), (0, 0, 255), -1)
    cv2.putText(img, text, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)


# ---------------- Main loop ----------------
def main():
    # Command-line options
    ap = argparse.ArgumentParser(description="BantAI-Aral study-focus monitor")
    ap.add_argument(
        "--source", default="0", help="webcam index (0) or a video file path"
    )
    ap.add_argument("--log", help="CSV file to write one row per alarm")
    ap.add_argument(
        "--calibrate", action="store_true", help="show head pitch big, no alarms"
    )
    ap.add_argument(
        "--phone-model",
        default=str(PHONE_WEIGHTS),
        help="YOLO weights (e.g. yolov8n.pt for the pretrained COCO model)",
    )
    args = ap.parse_args()

    # Load the three models
    eye_model = load_eye_model()
    landmarker = load_face_landmarker()
    phone_model = YOLO(args.phone_model)
    # Our model has one class "phone"; pretrained COCO calls it "cell phone" (class 67)
    phone_classes = [
        i for i, n in phone_model.names.items() if n in ("phone", "cell phone")
    ]

    # Open webcam or video file
    is_webcam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_webcam else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source {args.source}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Optional alarm log
    # Closed at the end of main(); buffering=1 writes each row to disk at once, so a crash can't lose alarms
    log_file = open(args.log, "w", newline="", buffering=1) if args.log else None  # noqa: SIM115
    log = csv.writer(log_file) if log_file else None
    if log:
        log.writerow(["wall_time", "video_time_s", "type"])

    # State that carries over between frames
    closed_since = None  # time the eyes first looked closed (None = open)
    phone_window = deque()  # (time, phone_found) for recent YOLO checks
    phone_boxes = []  # last YOLO boxes, drawn on every frame
    last_alarm = {"phone": -1e9, "eyes": -1e9}
    banner_text, banner_until = "", -1.0
    frame_idx, fps = 0, 0.0
    t_start = t_prev = time.monotonic()

    while True:
        ok, frame = cap.read()
        if not ok:
            break  # end of video or camera error
        # "now" = video time for files (so logs match the recording), real time for the webcam
        now = (time.monotonic() - t_start) if is_webcam else frame_idx / video_fps
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )  # OpenCV gives BGR, models want RGB

        # --- Face landmarks + head pitch ---
        result = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(now * 1000)
        )
        face_found = bool(result.face_landmarks)
        pitch = p_closed = None
        if face_found:
            pitch = head_pitch_deg(result.facial_transformation_matrixes[0])
            # --- Eye state: crop both eyes, classify them in one batch ---
            crops = crop_eyes(rgb, result.face_landmarks[0])
            with torch.no_grad():
                probs = torch.softmax(
                    eye_model(torch.stack([eval_tf(c) for c in crops])), dim=1
                )
            p_closed = probs[:, 0].tolist()  # [right eye, left eye]
        # Writing posture if the head is tilted down past the calibrated angle
        writing = pitch is not None and pitch > PITCH_DOWN_DEG

        # --- Eye rule: closed timer resets on open eyes, no face, or writing posture ---
        eyes_closed = p_closed is not None and sum(p_closed) / 2 > P_CLOSED_THRESHOLD
        if eyes_closed and not writing:
            closed_since = now if closed_since is None else closed_since
        else:
            closed_since = None

        # --- Phone detection on every Nth frame, results go into the sliding window ---
        if frame_idx % PHONE_EVERY_N_FRAMES == 0:
            # predict() returns one Results per image; next(iter(...)) takes the first (only) one
            det = next(
                iter(
                    phone_model.predict(
                        frame,
                        imgsz=PHONE_IMGSZ,
                        conf=PHONE_CONF,
                        classes=phone_classes,
                        verbose=False,
                    )
                )
            )
            # a detection model always fills .boxes (this also tells the editor the types)
            assert isinstance(det, Results) and det.boxes is not None
            phone_boxes = [
                b + [c]
                for b, c in zip(det.boxes.xyxy.tolist(), det.boxes.conf.tolist())
                if (b[2] - b[0]) * (b[3] - b[1]) <= PHONE_MAX_AREA * w * h
            ]
            phone_window.append((now, bool(phone_boxes)))

        # --- Fire alarms (not in calibrate mode), with a cooldown per alarm type ---
        due = {
            "eyes": eyes_alarm_due(closed_since, now),
            "phone": phone_alarm_due(phone_window, now),
        }
        for kind, is_due in due.items():
            if (
                is_due
                and not args.calibrate
                and now - last_alarm[kind] >= COOLDOWN_SECONDS
            ):
                last_alarm[kind] = now
                banner_text, banner_until = MESSAGES[kind], now + BANNER_SECONDS
                play_alarm(kind)
                print(f"[{now:7.1f}s] ALARM: {MESSAGES[kind]}")
                if log:
                    log.writerow(
                        [
                            datetime.now().isoformat(timespec="seconds"),
                            f"{now:.2f}",
                            kind,
                        ]
                    )

        # --- FPS (smoothed so the number doesn't jump around) ---
        t_now = time.monotonic()
        instant_fps = 1 / max(t_now - t_prev, 1e-6)
        fps = instant_fps if fps == 0 else 0.9 * fps + 0.1 * instant_fps
        t_prev = t_now

        # --- Overlay ---
        for x1, y1, x2, y2, c in phone_boxes:
            cv2.rectangle(
                frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 165, 255), 2
            )
            cv2.putText(
                frame,
                f"phone {c:.2f}",
                (int(x1), max(15, int(y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                2,
            )
        if args.calibrate:
            put(
                frame,
                f"pitch: {pitch:+.1f} deg" if pitch is not None else "pitch: no face",
                h // 2,
                (0, 255, 255),
                1.5,
            )
            put(
                frame,
                f"PITCH_DOWN_DEG = {PITCH_DOWN_DEG}  (writing if pitch is above)",
                h // 2 + 40,
            )
        eye_text = f"{p_closed[0]:.2f} / {p_closed[1]:.2f}" if p_closed else "no face"
        pitch_text = f"{pitch:+.1f}" if pitch is not None else "-"
        if writing:
            pitch_text += "  WRITING (eye rule paused)"
        y = 110
        lines = [
            f"FPS: {fps:.1f}",
            f"phone: {'YES' if phone_boxes else 'no'}",
            f"eyes p_closed R/L: {eye_text}",
            f"head pitch: {pitch_text}",
        ]
        for line in lines:
            put(frame, line, y)
            y += 28
        if now < banner_until:
            draw_banner(frame, banner_text)

        cv2.imshow("BantAI-Aral (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        frame_idx += 1

    # --- Clean up and report FPS for the write-up ---
    elapsed = time.monotonic() - t_start
    print(
        f"Processed {frame_idx} frames in {elapsed:.1f} s -> average FPS {frame_idx / max(elapsed, 1e-6):.1f}"
    )
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    if log_file:
        log_file.close()


if __name__ == "__main__":
    main()
