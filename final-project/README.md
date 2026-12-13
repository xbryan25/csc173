# BantAI-Aral: A Real-Time Webcam Focus Monitor Using Phone Detection and Eye-State Classification
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Bryan Miguel C. Agan, 2023-0022  
**Semester:** AY 2026-2027 Sem 1
**Repository:** [xbryan25/bantAI-aral](https://github.com/xbryan25/bantAI-aral)  
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org) [![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.230-purple)](https://github.com/ultralytics/ultralytics)

## Abstract
Students study with a smartphone within arm's reach, and long sessions often end in scrolling or dozing off. App blockers only control the device they run on, so they cannot see a second phone or a student falling asleep. BantAI-Aral (*bantay*, "guard", + AI + *aral*, "study") is a real-time webcam app that detects these two visible distractions and warns the student with a voice alarm and an on-screen banner. It combines two fine-tuned models: a MobileNetV2 eye-state classifier trained on the MRL Eye Dataset (84,898 images, split by person) and a YOLOv8n phone detector trained on a Roboflow school-phone dataset, with MediaPipe face landmarks for eye cropping and a head-pitch check that pauses the eye rule while the student writes notes. Time-based rules (a phone in at least 60% of checks over 3 s; eyes closed for 2 s) turn frame-level predictions into alarms. The eye model reached 98.8% accuracy and 0.988 F1 on people never seen in training. After finding that 23% of the phone dataset's test photos leaked from its training split, the detector was evaluated on a cleaned test set, where fine-tuning raised mAP@0.5 from 0.492 to 0.865. In a 5-minute scripted study session on a laptop CPU, the system caught all 3 eye-closure events with no false alarms, but only 1 of 4 phone events, showing a clear gap between dataset accuracy and real webcam use.

## Table of Contents
- [BantAI-Aral: A Real-Time Webcam Focus Monitor Using Phone Detection and Eye-State Classification](#bantai-aral-a-real-time-webcam-focus-monitor-using-phone-detection-and-eye-state-classification)
  - [Abstract](#abstract)
  - [Table of Contents](#table-of-contents)
  - [Introduction](#introduction)
    - [Problem Statement](#problem-statement)
    - [Objectives](#objectives)
  - [Related Work](#related-work)
  - [Methodology](#methodology)
    - [Dataset](#dataset)
    - [Architecture](#architecture)
    - [Training Code Snippet](#training-code-snippet)
  - [Experiments \& Results](#experiments--results)
    - [Metrics](#metrics)
    - [Whole-system evaluation](#whole-system-evaluation)
    - [Proposal objectives vs. outcomes](#proposal-objectives-vs-outcomes)
    - [Demo](#demo)
  - [Discussion](#discussion)
  - [Ethical Considerations](#ethical-considerations)
  - [Conclusion](#conclusion)
  - [Installation](#installation)
  - [References](#references)
  - [GitHub Pages](#github-pages)

## Introduction
### Problem Statement
Students today study with a smartphone within arm's reach, and apps built around endless feeds and constant notifications make it easy to lose focus without noticing. A quick check of the phone can turn into a long scroll, and long study sessions often end with the student dozing off. Existing tools such as app blockers only control the device they are installed on, so they cannot see a student scrolling on a second phone or nodding off. BantAI-Aral uses a webcam to detect these visible signs of distraction in real time and warns the student before a moment of distraction becomes a lost hour. It targets students studying at a laptop or computer with a webcam (screen work, with paper notes allowed), and runs entirely on a laptop CPU so any student can use it without a GPU. Distraction on the screen itself, such as a YouTube tab, is out of scope and left to existing website blockers.

### Objectives
- Detect two distraction signals from a webcam: a phone in view and eyes closed.
- Build a complete training pipeline for two models: an eye-state classifier (target ≥ 93% accuracy and F1 on a person-disjoint test split) and a phone detector (target mAP@0.5 ≥ 0.60 on a held-out test split).
- Combine both models with time-based rules in a real-time desktop app that plays an alarm and shows a warning when a distraction lasts longer than a threshold.
- Evaluate the whole system on scripted study sessions, targeting ≥ 80% of distraction events caught and ≤ 1 false alarm per 5 minutes.

![BantAI-Aral running](images/with_phone.jpg)

![BantAI-Aral running](images/closed_eyes.jpg)

## Related Work
- **Camera-based distraction detection.** Driver-monitoring work classifies distraction postures, including texting and phone calls, with CNN ensembles from a fixed in-car camera [9]. BantAI-Aral applies the same idea to a student at a desk, with a front-facing laptop webcam.
- **Phone-use detection.** FPI-Det provides 22,879 images with face and phone annotations for phone-use detection across workplace, education, transportation and public scenes, and benchmarks YOLO and DETR detectors [10]. It shows that a visible phone does not always mean phone use, a limitation this project also runs into.
- **Drowsiness and eye state.** The eye aspect ratio from facial landmarks is a classic, training-free way to detect blinks and eye closure [8]. This project instead trains a CNN on the large MRL Eye Dataset [5], which contains varied eyes, glasses and lighting, and uses landmarks only to locate and crop the eyes [6, 7].
- **Student engagement.** DAiSEE recognizes engagement, boredom and confusion in e-learning videos [11], but its labels describe an affective state over a 10-second clip, not a specific action that a student can fix right away.
- **Transfer learning.** Both models start from pretrained weights: MobileNetV2 [2] from ImageNet [3] and YOLOv8n [1] from COCO [4].
- **Gap addressed:** a lightweight, self-use study assistant that combines phone detection and eye-state classification, handles the "looking down to write" case, runs in real time on a laptop CPU, and is evaluated as a whole system on real webcam sessions, not only on dataset images.

## Methodology
### Dataset
| | Eye-state classifier | Phone detector |
|---|---|---|
| **Source** | [MRL Eye Dataset](http://mrl.cs.vsb.cz/eyedataset.html) [5] | [Mobile Phone Detection in School Environments](https://universe.roboflow.com/university-of-north-texas-towap/mobile-phone-detection-in-school-enviroments) (Roboflow Universe) [12] |
| **Size** | 84,898 infrared eye crops, 37 people | 6,217 images (2,191 original photos + augmented training copies) |
| **Classes** | `closed`, `open` | `phone` |
| **Split** | **By person:** 26 / 6 / 5 people (test = 12,469 images) | 5,242 / 547 / 428 images; evaluated on a **cleaned test set** of 275 photos (see below) |
| **Preprocessing** | Grayscale → 3 channels, 96×96, ImageNet normalization | 640×640 for training (320 in the app) |
| **Augmentation** | Flip, rotation ±10°, brightness/contrast, slight blur (train only) | Roboflow mosaic and cutout copies (~4 per original) + Ultralytics defaults |

![Eye state dataset sample](images/eye_state_dataset_sample.png)
![Phone dataset sample](images/phone_dataset_sample.jpg)

**Data integrity checks**
- **Eye data split by person.** MRL has many images per person, so a random split would let the model "recognize the person." Whole people were assigned to train, validation or test, with assertions proving no overlap. Among 1,000 random person-splits, the one where validation and test each held about 15% of the images with a closed-eye share close to the full dataset (~49%) was chosen.
- **Phone data leak found and fixed.** Matching Roboflow source filenames showed that 87 of the 385 original test photos (23%) also appeared in training. The detector was therefore evaluated on a **clean test set** of 275 photos whose originals appear nowhere in training or validation, one copy each.
- **Dataset change from the proposal.** The proposed Roboflow dataset ("Mobile phone detection", ADPM) turned out to have only 200 original photos: side views of a few people, inconsistent boxes (head + phone vs. phone + hands), and no phone-free images. It was replaced before any full training.

### Architecture
![Model Diagram](images/architecture.png)

- **Phone detector:** YOLOv8n [1], an anchor-free one-stage detector with a CSP-style backbone and a decoupled head, fine-tuned from COCO weights. In the app it runs on every 3rd frame at 320 px.
- **Eye-state classifier:** MobileNetV2 [2] (inverted residual blocks, 2.23 M parameters), fine-tuned from ImageNet weights, with its 1,000-class head replaced by a 2-class layer.
- **Face landmarks:** MediaPipe Face Landmarker [6, 7] (pretrained, not retrained) finds 478 face landmarks; 16 points around each eye define a square eye crop, and the face transformation matrix gives the head pitch.
- **Rules:**
  - Phone: detected (confidence ≥ 0.45, box ≤ 50% of the frame) in ≥ 60% of checks over the last 3 s → "Put your phone away!"
  - Eyes: average p(closed) of both eyes > 0.5 for ≥ 2 s → "Wake up!", paused while head pitch > 22° (writing posture; calibrated per user with `--calibrate`)
  - 5 s cooldown per alarm type; alarms play a voice clip and show a red banner.

**Hyperparameters**

| Parameter | Eye-state classifier | Phone detector |
|-----------|-------|-------|
| Pretrained weights | ImageNet (MobileNetV2) | COCO (YOLOv8n) |
| Input size | 96×96 | 640×640 |
| Batch size | 128 | 16 |
| Optimizer | Adam | AdamW (selected by Ultralytics `optimizer=auto`) |
| Learning rate | 1e-4 | 0.002 |
| Epochs | up to 8, early stopping (patience 2) → ran 7, best epoch 5 | 50, early stopping (patience 10) → ran 50, best epoch 49 |
| Loss | Class-weighted cross-entropy | YOLO box + classification + DFL losses |
| Other | Mixed precision; seed 42 | Mosaic off for the last 10 epochs; seed 42 |
| Training time (Colab T4) | ~15 min (≈125 s/epoch) | ~56 min |

### Training Code Snippet
Eye-state classifier (`notebooks/eye_state/eye_state.ipynb`):
```python
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.last_channel, 2)        # 0 = closed, 1 = open
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
# each epoch: train, validate, save to Drive when validation F1 improves, stop after 2 epochs without improvement
```
Phone detector (`notebooks/phone_detection/phone_detection.ipynb`):
```python
model = YOLO("yolov8n.pt")                                     # COCO-pretrained
model.train(data="phones_data.yaml", epochs=50, patience=10, imgsz=640, batch=16, seed=42)
```

## Experiments & Results
### Metrics
**Phone detector** (clean test set: 275 unseen photos, 292 phones, 24 phone-free):

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Inference Time (ms) |
|-------|---------|--------------|-----------|--------|---------------------|
| Baseline (pretrained YOLOv8n, COCO "cell phone") | 0.492 | 0.319 | 0.738 | 0.377 | 4.4 (T4 GPU) |
| **This one (fine-tuned YOLOv8n)** | **0.865** | **0.601** | **0.881** | **0.788** | **4.4 (T4 GPU)** · 57 (CPU, 320 px) |

On the original, leaky test split the fine-tuned model scored mAP@0.5 0.910, so the leak inflated the result by about 4.5 points. Running at 320 px instead of 640 px is ~2.7× faster on CPU (57 vs. 153 ms per image) and lowers validation mAP@0.5 only slightly (0.817 vs. 0.845).

**Eye-state classifier** (test set: 12,469 images of 5 people never seen in training):

| Model | Accuracy | F1 (macro) | Precision / Recall (closed) | Precision / Recall (open) | Inference Time (ms) |
|-------|----------|------------|-----------------------------|---------------------------|---------------------|
| **This one (fine-tuned MobileNetV2)** | **98.8%** | **0.988** | 0.994 / 0.983 | 0.982 / 0.994 | ~11 per eye crop (CPU) |

![Eye training curves](images/eye_state_training_curves.png)
![Phone training curves](images/phone_detector_training_curves.png)
![Eye confusion matrix](images/eye_state_confusion_matrix.png)
![Phone confusion matrix (clean test set)](images/phone_detector_confusion_matrix.png)

**Checks on my own webcam photos**
- Eye model (hand-cropped webcam eyes): open and closed were classified correctly, but looking down at notes gave p(closed) = 0.99. This finding led to the head-pitch pause.
- Phone model (14 webcam photos): the fine-tuned model found 6 of 10 visible phones vs. 2 of 10 for the pretrained model. Under the final "any visible phone" rule, fine-tuned scored 10/14 correct vs. pretrained 6/14. Box size could not separate a held phone (5–19% of the frame) from a desk phone (5–20%), so a planned size rule was dropped.

### Whole-system evaluation
A 5-minute scripted session was recorded with the laptop webcam (4 phone events, 3 eye events, and several situations that should not alarm: writing, a quick phone glance, blinks, a hand on the cheek, a phone-shaped object). The recording was fed to the app (`--source session.mp4 --log`), and alarms were scored against hand labels with `app/score_events.py` (an alarm counts if it falls within a labeled event, with 1 s tolerance).

| Alarm | Events | Detected | False alarms | Precision | Recall |
|---|---|---|---|---|---|
| 😴 Eyes closed | 3 | **3** | **0** | 1.00 | **1.00** |
| 📵 Phone | 4 | **1** | 1 | 0.67 | **0.25** |
| **Overall** | 7 | **4 (57%)** | 1 in 5 min | | |

| Event | Result |
|---|---|
| Phone held up (0:30) | ✅ Detected (alarm at 31.9 s and again at 36.9 s, after the cooldown) |
| Phone lying on the desk (2:15) | ❌ Missed |
| Phone at the ear (3:10) | ❌ Missed (known limitation) |
| Phone held up again (3:40) | ❌ Missed |
| Eyes closed ×3 | ✅ All detected |
| Quick phone glance (~2:05) | ⚠️ False alarm at 123.3 s (the glance likely lasted over 2 s) |
| Writing ×2, blinks, hand on cheek, phone-shaped object | ✅ No alarm |

**Speed:** 19.1 FPS on Intel Core i3-1115G4, NVIDIA MX350 GPU.

### Proposal objectives vs. outcomes
| Proposal objective / plan | Outcome | Status |
|---|---|---|
| Detect phone in view and eyes closed from a webcam | Both implemented in one app | ✅ Achieved |
| Eye-state classifier ≥ 93% accuracy and F1, person-disjoint test | 98.8% accuracy, 0.988 F1 on 5 unseen people | ✅ Achieved |
| Phone detector mAP@0.5 ≥ 0.60 on held-out test | 0.865 on a cleaned, leak-free test set (0.492 before fine-tuning) | ✅ Achieved |
| Real-time desktop app with time-based rules, alarm and warning | Built: voice alarm + banner, cooldown, calibration, logging, ~[X] FPS on CPU | ✅ Achieved |
| Whole-system test on ~10 min of scripted sessions | 5-minute session (shorter than planned) | ⚠️ Partly |
| ≥ 80% of distraction events caught | 4 of 7 (57%): eyes 3/3, phone 1/4 | ❌ Not met |
| ≤ 1 false alarm per 5 minutes | 1 false alarm in 5 minutes | ✅ Met |
| Phone dataset: Roboflow "Mobile phone detection" (ADPM) | Replaced with "Mobile Phone Detection in School Environments" (too small, inconsistent boxes) | 🔄 Changed |
| Ignore desk phones with a box-size rule | Dropped: held and desk phone sizes overlap; any visible phone now counts | 🔄 Changed |
| Head tilt from landmark positions | Implemented with the face transformation matrix (head pitch) | 🔄 Changed method |

### Demo
![Detection Demo](images/demo.gif)  
[Full presentation video: [link](https://drive.google.com/file/d/1FzlcZRTk_KPzxHVHizVHu5CCKpnu68g0/view?usp=sharing)]

## Discussion
- **Strengths**
  - The eye pipeline works well end to end: 98.8% on unseen people, and 3/3 eye events caught live with zero false alarms.
  - The writing-posture pause works: two writing periods caused no "Wake up!" alarms, although the eye model alone reads lowered eyelids as closed (p = 0.99).
  - Time-based rules filter out blinks, glances, a hand on the cheek and a phone-shaped object.
  - It runs on a laptop CPU in real time, with everything processed locally.
- **Limitations**
  - Phone detection does not transfer well to the webcam. Test-set mAP@0.5 was 0.865, but live recall was 0.25. Likely causes: the reduced 320 px input makes a desk phone tiny; detections flicker between frames (motion blur, hands covering the phone, the back of the phone facing the camera) against a strict 60% window; and dataset photos differ from front-facing webcam frames.
  - A phone at the ear is mostly hidden by the hand and head, and was missed in both the photo test and the session.
  - Rectangular objects can be detected as phones (mitigated by the confidence threshold [and rules]).
  - The camera only sees what is in view (a phone under the desk), and it detects behavior, not attention (daydreaming while facing the screen counts as focused).
  - MRL is infrared while webcams record color (handled with grayscale), and dim lighting lowers confidence.
  - The phone dataset's train/validation splits also overlap, so the best-epoch choice may be slightly optimistic. The system test is a single 5-minute session of one person.
- **Insights**
  - **Checking the data mattered more than tuning:** the split by person, the dataset replacement and the leak check each changed the conclusions. The leak alone inflated mAP@0.5 by about 4.5 points.
  - **Fine-tuning mattered most for recall:** phone recall rose from 0.377 to 0.788 on the clean test set.
  - **A model score is not a system score:** a 0.865 mAP detector became a 0.25-recall alarm. Rules, input size and the camera view matter as much as the model.
  - **Testing on my own webcam early** exposed the writing-posture problem before the app was built.

## Ethical Considerations
- **Bias:** MRL covers only 37 people, and its demographics beyond gender are not documented. The phone dataset comes from varied school photos, not Filipino classrooms or laptop webcams. Both models may work worse for people, eyes, eyewear and phones underrepresented in the data, and the system was tested on only one person.
- **Privacy:** both training datasets are public but contain people (eye crops and photos of phone users). The app processes every frame in memory on the user's own computer and never saves frames or video; the only file it writes is an optional alarm log. The system-test recording shows only the author, with consent.
- **Misuse:** the same pipeline could be repurposed to monitor students in exams or employees at work. BantAI-Aral is designed as an opt-in, self-use study aid for a cooperative user. With 57% event recall and occasional false alarms, it must never be used to judge or punish anyone.

## Conclusion
BantAI-Aral shows that two small, fine-tuned models and simple time-based rules can run on a laptop CPU as a real-time study assistant. The eye-state classifier exceeded its target (98.8% accuracy on unseen people), and the eye pipeline, including the writing-posture pause, worked reliably in a live session. The phone detector also exceeded its target on a cleaned test set (mAP@0.5 0.865, up from 0.492), but caught only 1 of 4 phone events on the webcam, so the system missed the proposal's 80% overall detection target while meeting the false-alarm target. Future directions:
1. **Close the webcam gap for phones:** collect front-facing webcam training images with phone-free examples, run detection at 640 px, and loosen the 60% window.
2. **Retrain the phone model on leak-free splits** with more epochs (validation mAP was still rising at epoch 49 of 50), and try a newer CPU-oriented detector such as YOLO26n.
3. **Add the stretch features:** a no-face warning, a head-pose look-away rule, and phone-use (not just phone-presence) detection using face–phone interaction cues [10].

## Installation
Everything needed (code, trained weights, setup steps) is in the repository: **[github.com/xbryan25/bantAI-aral](https://github.com/xbryan25/bantAI-aral)**.

1. Clone the repo: `git clone https://github.com/xbryan25/bantAI-aral.git`
2. Follow **[how_to_run.md](https://github.com/xbryan25/bantAI-aral/blob/main/how_to_run.md)** (Python 3.12 + uv setup, head-tilt calibration, running on the webcam or a video).
3. Trained weights are included in `runs/eye_state/` and `runs/phone_detection/train/weights/`.

**requirements.txt:**
```
ultralytics==8.4.230
mediapipe
opencv-python
torch
torchvision
numpy
pillow
```

## References
[1] Jocher, G., Chaurasia, A., and Qiu, J. "Ultralytics YOLOv8," version 8.0.0, Ultralytics, 2023. https://github.com/ultralytics/ultralytics  
[2] Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., and Chen, L.-C. "MobileNetV2: Inverted Residuals and Linear Bottlenecks," CVPR, 2018.  
[3] Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., and Fei-Fei, L. "ImageNet: A Large-Scale Hierarchical Image Database," CVPR, 2009.  
[4] Lin, T.-Y., et al. "Microsoft COCO: Common Objects in Context," ECCV, 2014.  
[5] Fusek, R. "Pupil Localization Using Geodesic Distance," Advances in Visual Computing (ISVC 2018), Springer, 2018. doi:10.1007/978-3-030-03801-4_38. Dataset: http://mrl.cs.vsb.cz/eyedataset.html  
[6] Kartynnik, Y., Ablavatski, A., Grishchenko, I., and Grundmann, M. "Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs," CVPR Workshop on Computer Vision for AR/VR, 2019. arXiv:1907.06724  
[7] Lugaresi, C., et al. "MediaPipe: A Framework for Building Perception Pipelines," arXiv:1906.08172, 2019.  
[8] Soukupová, T., and Čech, J. "Real-Time Eye Blink Detection using Facial Landmarks," 21st Computer Vision Winter Workshop (CVWW), 2016.  
[9] Eraqi, H. M., Abouelnaga, Y., Saad, M. H., and Moustafa, M. N. "Driver Distraction Identification with an Ensemble of Convolutional Neural Networks," Journal of Advanced Transportation, 2019. doi:10.1155/2019/4125865  
[10] Gao, J., Wang, T., Zhang, Y., Zhang, Y., Wang, C., Dong, A., and Wang, Z. "FPI-Det: A Face–Phone Interaction Dataset for Phone-Use Detection and Understanding," arXiv:2509.09111, 2025.  
[11] Gupta, A., D'Cunha, A., Awasthi, K., and Balasubramanian, V. "DAiSEE: Towards User Engagement Recognition in the Wild," arXiv:1609.01885, 2016.  
[12] University of North Texas. "Mobile Phone Detection in School Enviroments" [dataset], Roboflow Universe. https://universe.roboflow.com/university-of-north-texas-towap/mobile-phone-detection-in-school-enviroments (accessed Dec. 2026).

## GitHub Pages
View this project site: [https://xbryan25.github.io/csc173/final-project/](https://xbryan25.github.io/csc173/final-project/)