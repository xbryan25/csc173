# CSC173 Deep Computer Vision Project Progress Report
**Student:** Bryan Miguel C. Agan, 2023-0022  
**Date:** December 11, 2026 \
**Repository:** [https://github.com/xbryan25/bantAI-aral](https://github.com/xbryan25/bantAI-aral)  

## 🗓️ Timeline So Far
| Date | Milestone |
|------|-----------|
| Dec 3-4 | Topic chosen; proposal written and submitted |
| Dec 7 | Eye-state model trained and tested (MRL, split by person) |
| Dec 8 | Phone dataset replaced; phone model trained; data leak found and handled with a clean test set |
| Dec 8-10 | First version of the app (`app/bantay_aral.py`), rule tests and scoring script |
| Dec 11 | Repo cleanup and this progress report |

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | Eye: 84,898 images (MRL). Phone: 6,217 images (Roboflow school-phone set) |
| Initial Training | ✅ Completed | Eye: 7 epochs (early stopping, best = epoch 5). Phone: 50 epochs (best = epoch 49) |
| Baseline Evaluation | ✅ Completed | Pretrained YOLOv8n vs. fine-tuned, on a leak-free test set |
| Model Fine-tuning | ✅ Completed | MobileNetV2 (ImageNet) → eye state; YOLOv8n (COCO) → phone |
| App Integration | 🔄 In Progress | First version of `app/bantay_aral.py` combines both models + MediaPipe; head-tilt calibration and live testing remaining |
| System Evaluation | ⏳ Pending | Recorded study sessions scored with `app/score_events.py` |

## 1. Dataset Progress
BantAI-Aral uses two datasets, one per model.

**Datasets used:**
- **Eye-state model:** [MRL Eye Dataset](http://mrl.cs.vsb.cz/eyedataset.html) (infrared eye crops, open/closed).
- **Phone detector:** [Mobile Phone Detection in School Environments](https://universe.roboflow.com/university-of-north-texas-towap/mobile-phone-detection-in-school-enviroments) (University of North Texas, hosted on Roboflow Universe), exported in YOLOv8 format.

### ⚠️ Dataset change since the proposal (phone detector)
The proposal planned to use the Roboflow Universe dataset [Mobile phone detection (ADPM)](https://universe.roboflow.com/adpm/mobile-phone-detection-bcj0g). After downloading and inspecting it, it was dropped and replaced, because:

| Problem with the proposed dataset | Why it mattered |
|---|---|
| Only 200 original photos (137 train, each copied ~7× by augmentation; 43 val; 20 test) | Far from "abundant"; a 20-image test set makes the score unreliable |
| Side-view photos of only a few people, in one room | Doesn't match a front-facing laptop webcam |
| Boxes covered the head + phone for one class ("on Call") but only the phone + hands for the other ("Using Phone") | Inconsistent labels; unfair comparison with COCO's phone-only boxes |
| No phone-free images | The model never sees "no phone", raising false-alarm risk |

The replacement dataset has 2,191 original photos (6,217 including augmented training copies), with many different people, settings and phones, and phone-only boxes. No model was fully trained on the old dataset.

| | Eye-state model | Phone detector |
|---|---|---|
| **Dataset** | MRL Eye Dataset | Mobile Phone Detection in School Environments |
| **Total images** | 84,898 (37 people) | 6,217 (2,191 original photos; the rest are augmented training copies) |
| **Train/Val/Test split** | By person: 26 / 6 / 5 people (test = 12,469 images) | 5,242 / 547 / 428 images |
| **Classes** | 2: `closed`, `open` | 1: `phone` |
| **Preprocessing** | Grayscale → 3 channels, resize 96×96, ImageNet normalization | Image size 640 for training (320 in the app), YOLO default augmentation |
| **Augmentation** | Flip, rotation ±10°, brightness/contrast, slight blur (train only) | Roboflow augmented copies in train (mosaic, cutout; ~4 copies per original) + Ultralytics defaults |

**Data checks done:**
- **Eye data split by person, not by image**, so no person appears in two splits (checked with assertions). The split was chosen so validation and test each hold ~15% of the images with a ~49% closed share, like the full dataset.
- **Phone data leak found and handled.** A filename check showed 87 of the 385 original test photos (23%) also appear in training. The phone model was therefore re-evaluated on a **clean test set of 275 unseen photos** (one copy each, no overlap with train or validation).

**Sample data preview** 

MRL Eye Dataset: \
![Eye state dataset sample](images/eye_state_dataset_sample.png)

Mobile Phone Detection in School Environments: \
![Phone dataset sample](images/phone_dataset_sample.jpg)

## 2. Training Progress

**Training Curves**

Eye-state model (MobileNetV2):
![Eye training curves](images/eye_state_training_curves.png)

Phone detector (YOLOv8n):
![Phone training curves](images/phone_detector_training_curves.png)

**Current Metrics (validation, best saved epoch):**

Eye-state model, epoch 5 of 7:
| Metric | Train | Val |
|--------|-------|-----|
| Loss | 0.030 | 0.024 |
| Accuracy | 98.9% | 99.2% |
| F1 (macro) | — | 0.992 |

Validation loss is lower than training loss because training images are augmented (rotation, blur, brightness), which makes them harder than the clean validation images.

Phone detector, epoch 49 of 50:
| Metric | Train | Val |
|--------|-------|-----|
| Box loss | 0.732 | 1.093 |
| Class loss | 0.773 | 0.851 |
| mAP@0.5 | — | 84.5% |
| mAP@0.5:0.95 | — | 63.6% |
| Precision | — | 0.883 |
| Recall | — | 0.767 |

(Ultralytics reports mAP, precision and recall on validation only.)

**Test results (run once, on data never used for training):**

| Eye-state model (12,469 images, 5 unseen people) | Value |
|---|---|
| Accuracy | 98.8% |
| F1 (macro) | 0.988 |
| Precision / Recall (closed) | 0.994 / 0.983 |

| Phone detector (clean test set: 275 photos, 292 phones) | Pretrained YOLOv8n | Fine-tuned YOLOv8n |
|---|---|---|
| mAP@0.5 | 0.492 | **0.865** |
| mAP@0.5:0.95 | 0.319 | **0.601** |
| Precision | 0.738 | **0.881** |
| Recall | 0.377 | **0.788** |

Eye state confusion matrix: \
![Eye confusion matrix](images/eye_state_confusion_matrix.png)

Phone detector confusion matrix: \
![Phone confusion matrix (clean test set)](images/phone_detector_confusion_matrix.png)

**Error analysis (eye model):**
![Misclassified eye crops](images/eye_state_misclassified.png)

**Checks on my own webcam:**
- Eye model (hand-cropped eyes from my webcam photos): open and closed predicted correctly; looking down at notes gave p(closed) = 0.99, so the app pauses the eye rule in a writing posture.
- Phone model (14 webcam photos, "any visible phone" rule): fine-tuned 10/14 correct vs. pretrained 6/14. Phones held at the ear were missed by both.

**CPU speed (Colab CPU):** eye model ≈ 11 ms per eye crop; YOLOv8n 153 ms/image at 640 vs. 57 ms at 320 (validation mAP@0.5 0.845 vs. 0.817), so the app runs YOLO at 320 on every 3rd frame.

## 3. App Progress
The first version of the app (`app/bantay_aral.py`) runs on a laptop CPU and combines both models with MediaPipe:
- **Two alarm rules:** a phone visible in at least 60% of checks over 3 s → "Put your phone away!"; both eyes closed for 2 s → "Wake up!" (sound + red banner, with a 5 s cooldown).
- **Writing-posture pause:** the eye rule is paused while the head is tilted down, using the head pitch from MediaPipe's face transformation matrix.
- **Options:** `--source` (webcam or a recorded video), `--log` (one CSV row per alarm), `--calibrate` (shows head pitch to set the threshold), `--phone-model` (compare with the pretrained YOLOv8n).
- **Helper scripts:** `app/test_rules.py` checks the alarm rules without a camera; `app/score_events.py` scores logged alarms against hand-labeled events (precision / recall).

## 4. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Proposed phone dataset (ADPM, Roboflow Universe) too small: 200 originals, side views, inconsistent head+phone boxes | ✅ Fixed | Replaced with "Mobile Phone Detection in School Environments" (2,191 original photos, phone-only boxes); see Section 1 |
| Phone dataset splits share photos (23% of test originals also in train) | ✅ Fixed | Re-evaluated on a clean, leak-free test set (275 photos); retraining with clean splits is future work |
| Risk of person-level leakage in eye data | ✅ Fixed | Split by person with assertions proving no overlap |
| Looking down to write looks like closed eyes (p = 0.99) | 🔄 In Progress | Eye rule paused when head pitch shows a writing posture; threshold calibration with `--calibrate` remaining |
| Box size can't separate a held phone from a desk phone | ✅ Fixed | Rule changed to "any visible phone for most of 3 s"; boxes over 50% of the frame ignored |
| YOLOv8n slow on a laptop CPU | ✅ Fixed | `imgsz=320` (~2.7× faster) and detection on every 3rd frame |
| MRL is infrared, webcam is color | ✅ Fixed | Grayscale preprocessing + brightness/contrast augmentation; verified on own webcam crops |
| Colab disconnects during training | ✅ Fixed | Best checkpoint saved to Google Drive during training; resume cell for YOLO |
| Dim lighting lowers phone-detection confidence | ⏳ Ongoing | Testing in good vs. dim light; documenting as a usage condition |
| Phone held at the ear often missed | ⏳ Ongoing | Documented as a limitation (phone mostly hidden by hand and head) |

## 5. Next Steps (Before Final Submission)
- [ ] Calibrate the head-tilt threshold and set `PITCH_DOWN_DEG`
- [ ] Live webcam test of every rule (checklist in `how_to_run.md`) and measure the laptop FPS
- [ ] Record ~10 minutes of study sessions with planned distractions, label them, and score the system with `app/score_events.py` (precision / recall per alarm type)
- [ ] Record a demo video (live demo + backup)
- [ ] Write the complete README.md with results, discussion, limitations and ethical considerations
