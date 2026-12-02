"""Gesture rules on hand-made skeletons (person facing the camera, torso = 100 px).

    cd Camera && ../.venv/bin/python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person_detection import KEYPOINTS, GestureController, Person, classify_pose  # noqa: E402

# facing the camera: the person's RIGHT side is on the image LEFT
BASE = {"nose": (300, 150), "left_eye": (305, 145), "right_eye": (295, 145),
        "left_ear": (312, 150), "right_ear": (288, 150),
        "left_shoulder": (330, 200), "right_shoulder": (270, 200),
        "left_elbow": (340, 250), "right_elbow": (260, 250),
        "left_wrist": (345, 300), "right_wrist": (255, 300),
        "left_hip": (320, 300), "right_hip": (280, 300),
        "left_knee": (320, 380), "right_knee": (280, 380),
        "left_ankle": (320, 460), "right_ankle": (280, 460)}

RIGHT_UP = {"right_elbow": (265, 150), "right_wrist": (262, 90)}
LEFT_UP = {"left_elbow": (335, 150), "left_wrist": (338, 90)}
POINT_IMAGE_LEFT = {"right_elbow": (215, 200), "right_wrist": (160, 205)}    # arm out to image left
POINT_IMAGE_RIGHT = {"left_elbow": (385, 200), "left_wrist": (440, 205)}


def person(changes=None, tid=1, conf=1.0):
    j = dict(BASE, **(changes or {}))
    kp = np.array([[*j[n], conf] for n in KEYPOINTS], dtype=float)
    return Person((250, 80, 350, 470), 0.9, tid, 3.0, True, kp)


def test_standing_is_no_gesture():
    assert classify_pose(person()) is None


def test_single_frame_rules():
    assert classify_pose(person(RIGHT_UP)) == "arm_up"
    assert classify_pose(person({**RIGHT_UP, **LEFT_UP})) == "both_arms_up"
    assert classify_pose(person(POINT_IMAGE_LEFT)) == "point_left"
    assert classify_pose(person(POINT_IMAGE_RIGHT)) == "point_right"


def test_unsure_joints_are_ignored():
    assert classify_pose(person({**RIGHT_UP, **LEFT_UP}, conf=0.2)) is None


def run(ctrl, frames, t0=0.0, fps=30, tid=1):
    out, t = None, t0
    for changes in frames:
        out = ctrl.update(t, [person(changes, tid)])
        t += 1 / fps
    return out, t


def test_operator_lock_and_commands():
    c = GestureController()
    out, t = run(c, [RIGHT_UP] * 40)                 # arm up before anyone is operator: ignored
    assert out["operator_id"] is None and out["command"] is None
    out, t = run(c, [{**RIGHT_UP, **LEFT_UP}] * 40, t)
    assert out["operator_id"] == 1 and out["command"] == "stop"
    out, t = run(c, [RIGHT_UP] * 40, t)
    assert out["command"] == "follow"
    out, t = run(c, [None] * 40, t)                  # arm down: follow keeps going
    assert out["command"] == "follow"
    out, t = run(c, [POINT_IMAGE_LEFT] * 40, t)
    assert out["command"] == "turn_left"
    out, t = run(c, [None] * 40, t)                  # arm down: turning stops
    assert out["command"] == "stop"


def test_short_flick_does_not_count():
    c = GestureController()
    out, _ = run(c, [{**RIGHT_UP, **LEFT_UP}] * 10 + [None] * 30)   # 0.33 s only
    assert out["operator_id"] is None


def test_other_people_are_ignored():
    c = GestureController()
    run(c, [{**RIGHT_UP, **LEFT_UP}] * 40, tid=1)
    t = 40 / 30
    for _ in range(40):                              # person #2 points, operator #1 stands still
        out = c.update(t, [person(None, 1), person(POINT_IMAGE_LEFT, 2)])
        t += 1 / 30
    assert out["operator_id"] == 1 and out["command"] == "stop"


def test_wave():
    c = GestureController()
    run(c, [{**RIGHT_UP, **LEFT_UP}] * 40)
    frames = []
    for i in range(60):                              # right hand above shoulder, swinging +-40 px
        x = 262 + 40 * np.sin(2 * np.pi * 2 * i / 30)
        frames.append({"right_elbow": (262, 190), "right_wrist": (x, 160)})
    out, _ = run(c, frames, t0=40 / 30)
    assert out["command"] == "come"


def test_operator_lost():
    c = GestureController()
    out, t = run(c, [{**RIGHT_UP, **LEFT_UP}] * 40)
    assert out["operator_id"] == 1
    out = c.update(t + 4.0, [])                      # nobody seen for 4 s
    assert out["operator_id"] is None and out["command"] == "stop"
