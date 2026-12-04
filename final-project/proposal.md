
# CSC173 Deep Computer Vision Project Proposal
**Student:** Bryan Miguel C. Agan, 2023-0022 \
**Date:** December 4, 2026

## 1. Project Title 
**BantAI-Aral: A Real-Time Webcam Focus Monitor Using Phone Detection and Eye-State Classification to Combat Study Distractions**

## 2. Problem Statement
Students today study with a smartphone within arm's reach, and apps built around endless feeds and constant notifications make it easy to lose focus without noticing. A quick check of the phone can turn into a long scroll, and long study sessions often end with the student dozing off or drifting away from the work. Existing tools such as app blockers only control the device they are installed on, so they cannot see a student scrolling on a second phone, nodding off, or staring away from the screen. BantAI-Aral uses a webcam to detect these visible signs of distraction in real time and warns the student with an alarm and an on-screen message before a moment of distraction becomes a lost hour. The system targets students studying at a laptop or a computer with a webcam (screen work, with paper notes allowed). Distraction on the screen itself, such as a YouTube/Facebook tab, is out of scope and left to existing website blockers.

## 3. Objectives
**Core Objectives:**
- Develop and train a deep computer vision system that detects two distraction signals from a webcam: a phone in view and eyes closed.
- Implement a complete training pipeline (data preprocessing, model training, validation, and evaluation) for two models:
  - **Eye-state classifier** (open/closed): target ≥ 93% accuracy and F1 on a person-disjoint test split.
  - **Phone detector**: target mAP@0.5 ≥ 0.60 on the held-out test split.
- Combine the models with time-based rules in a real-time desktop app that plays an alarm and shows a warning message when a distraction lasts longer than a set threshold.
- Evaluate the whole system on ~10 minutes of my own scripted study sessions, targeting ≥ 80% of distraction events caught and ≤ 1 false alarm per 5 minutes.

**Stretch goals (optional, if time allows):**
- "No face" rule: warn when no face is detected for ≥ 10 s (student left the desk or fell asleep face-down).
- Head-pose look-away rule: warn when the head is turned away from the screen for ≥ 5 s.
- Full-screen warning that escalates on repeated distraction and unlocks only when the camera sees the student refocus.

## 4. Dataset Plan
- **Source:**
  - **MRL Eye Dataset**: 84,898 eye images (infrared, various lighting, with/without glasses) from 37 people. http://mrl.cs.vsb.cz/eyedataset.html
  - **Roboflow "Mobile phone detection"** (1,778 images) to add more close-up, in-hand phone examples. https://universe.roboflow.com/adpm/mobile-phone-detection-bcj0g
  - **Own recordings (test only)**: ~10 minutes of webcam video of myself studying, with planned distractions, used only for the final system evaluation.
- **Classes:**
  - Eye-state classifier: `open`, `closed`
  - Phone detector: `cell_phone`
- **Acquisition:**
  - Download MRL directly from the source site (or its Kaggle mirror). Split by person (e.g., 26 train / 6 validation / 5 test) so the same person's eyes never appear in both training and testing.
  - Download only the COCO images that contain a phone (filter annotations with pycocotools / the Ultralytics helper), not the full 20 GB dataset.
  - Export the Roboflow set in YOLOv8 format, if used.
  - Record my own test sessions with OpenCV and label each distraction event's start and end time by hand.

## 5. Technical Approach
- **Architecture sketch** (optional parts marked with *):
  ```
  Webcam frame
     ├─► YOLOv8n phone detector (every 3rd frame) ───► phone_visible?
     └─► MediaPipe Face Landmarker
            ├─► eye crops (grayscale) ─► MobileNetV2 eye classifier ─► eyes_closed?
            ├─► simple head-tilt check (landmark positions) ──────────► writing_posture?
            └─► *full head pose (yaw/pitch) ─────────────────────────► *looking_away? / *no_face?
                                     │
                                     ▼
              Rule engine (signal held for N seconds)
              • phone ≥ 3 s       → "Put the phone down!"
              • eyes closed ≥ 2 s → "Wake up!"
                (paused while head is tilted down in a writing posture)
              • *looking away ≥ 5 s → "Eyes back on your work"
              • *no face ≥ 10 s     → "Are you still there?"
                                     │
                                     ▼
              Alarm sound + warning banner
              (*escalates to a full-screen warning)
  ```
- **Model:**
  - Eye state: **MobileNetV2** (ImageNet-pretrained), fine-tuned on MRL eye crops (96×96, grayscale copied to 3 channels).
  - Phone: **YOLOv8n** (COCO-pretrained), fine-tuned on the phone images.
  - Face and eye localization: **MediaPipe Face Landmarker** (pretrained, no training), also used for the simple head-tilt check.
- **Framework:** PyTorch (torchvision for MobileNetV2, Ultralytics for YOLOv8), OpenCV for the webcam app.
- **Hardware:** Google Colab (free T4 GPU) for training; my laptop's CPU for running the live app.

## 6. Expected Challenges & Mitigations
- **Challenge:** The MRL eye images are infrared, but my webcam records color. \
  **Solution:** Convert webcam eye crops to grayscale, use brightness/contrast augmentation during training, and measure the drop on my own recordings.

- **Challenge:** My webcam eye crops (from MediaPipe) may be framed differently from MRL's tight single-eye crops. \
  **Solution:** Crop tightly around each eye and visually compare a few of my crops with MRL samples before training.

- **Challenge:** The phone dataset may not match a phone held in front of a laptop webcam. \
  **Solution:** Use scale/crop augmentation, tilt the laptop screen so the camera sees my hands, and compare the pretrained YOLOv8n (before fine-tuning) against my fine-tuned model to show what training added.
  
- **Challenge:** A phone lying on the desk (not in use) would still be detected. \
  **Solution:** Keep the phone off the desk during study mode, and only count phone detections whose bounding box is large enough to be held up near the camera.

- **Challenge:** Data leakage: MRL has many images per person, so a random split inflates accuracy. \
  **Solution:** Split by person ID, not by image.

- **Challenge:** False alarms from normal behavior (blinking, glancing away). \
  **Solution:** Time thresholds: a signal must last 2–3 s before an alarm fires.

- **Challenge:** When the student looks down to write, the eyelids lower and the eye model may wrongly read them as "closed." \
  **Solution:** A simple head-tilt check from the face landmarks pauses the eye-state rule while the student is in a writing posture.

- **Challenge:** The camera cannot see what is outside its view (a phone held below the desk, distraction in another browser tab). \
  **Solution:** Clearly state these cases as out of scope. (Stretch goal: treat "no face detected" as its own warning.)

- **Challenge:** Running several components per frame may be slow on a laptop CPU. \
  **Solution:** Use small models (YOLOv8n, MobileNetV2) and run the phone detector every 3rd frame.

- **Challenge:** Tight timeline. \
  **Solution:** Build in tiers: (1) eye model + alarm, (2) + phone detector, (3) stretch goals. Tiers 1 and 2 are committed; each tier is a complete, working system.

- **Challenge:** Privacy, since the webcam is always on. \
  **Solution:** Process all frames locally, store nothing, and design it as an opt-in tool for self-use, not for monitoring others.
