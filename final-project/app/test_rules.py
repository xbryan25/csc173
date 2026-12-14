"""Quick checks of the two alarm rules with fake timestamps (no camera or models).
Run: python app/test_rules.py"""
from collections import deque

from bantay_aral import eyes_alarm_due, phone_alarm_due

# Eye rule: fires only after EYE_CLOSED_SECONDS (2 s) of closed eyes
assert not eyes_alarm_due(None, 10.0)          # eyes open -> never
assert not eyes_alarm_due(10.0, 11.5)          # closed 1.5 s -> not yet
assert eyes_alarm_due(10.0, 12.0)              # closed 2.0 s -> alarm

# Phone rule: 3 s window, >= 60% of checks must see a phone, at least 3 checks
w = deque([(0.0, True), (0.3, True)])
assert not phone_alarm_due(w, 0.3)             # only 2 checks -> too few to judge
times = [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7]      # 10 checks inside 3 s
w = deque(zip(times, [True] * 6 + [False] * 4))
assert phone_alarm_due(w, 2.7)                 # 6/10 = 60% -> alarm
w = deque(zip(times, [True] * 5 + [False] * 5))
assert not phone_alarm_due(w, 2.7)             # 5/10 = 50% -> no alarm
w = deque([(0.0, True), (0.3, True), (0.6, True), (4.0, False), (4.3, False), (4.6, False)])
assert not phone_alarm_due(w, 4.6)             # old phone checks fall out of the window
assert len(w) == 3                             # ...and are removed

print("All rule checks passed.")
