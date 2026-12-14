"""Score the app's alarm log against hand-labeled distraction events of a recorded session.

Run: python app/score_events.py events.csv labels.csv
  events.csv : written by bantay_aral.py --log     (columns: wall_time, video_time_s, type)
  labels.csv : written by hand, one row per event  (columns: start_s, end_s, type)
               type is "phone" or "eyes"; times are seconds into the video.
An alarm is correct if it falls inside a labeled event of the same type (plus TOLERANCE).
A labeled event is detected if at least one alarm falls inside it.
"""
import csv
import sys

TOLERANCE = 1.0   # seconds after the labeled end that still count (alarm reacts a bit late)

events_path, labels_path = sys.argv[1], sys.argv[2]
with open(events_path, newline="") as f:
    alarms = [(float(r["video_time_s"]), r["type"]) for r in csv.DictReader(f)]
with open(labels_path, newline="") as f:
    labels = [(float(r["start_s"]), float(r["end_s"]), r["type"]) for r in csv.DictReader(f)]


def inside(t, label):
    return label[0] <= t <= label[1] + TOLERANCE


for kind in ("phone", "eyes"):
    a = [t for t, k in alarms if k == kind]
    l = [lab for lab in labels if lab[2] == kind]
    correct_alarms = sum(1 for t in a if any(inside(t, lab) for lab in l))     # precision side
    detected = sum(1 for lab in l if any(inside(t, lab) for t in a))           # recall side
    precision = correct_alarms / len(a) if a else float("nan")
    recall = detected / len(l) if l else float("nan")
    print(f"{kind:5s}: alarms {len(a)} (correct {correct_alarms}, false {len(a) - correct_alarms}) | "
          f"events {len(l)} (detected {detected}, missed {len(l) - detected}) | "
          f"precision {precision:.2f}  recall {recall:.2f}")
