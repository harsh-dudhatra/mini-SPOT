# Camera: person detection for Mini-SPOT

Goal: the Intel RealSense **D435i** on the robot finds people in real time and tells the robot
**where they are and how far away** (for following / stopping / avoiding).

Robot setup this is built for: **Jetson Orin Nano**, **ROS 2 Humble**, D435i.

## How it works

```
 image source                      PersonDetector (person_detection/detector.py)
 ─────────────                     ──────────────────────────────────────────────
 video file   (now, on the Mac) ─┐
 RealSense .bag recording  (next) ├──► YOLO11n "person" ──► ByteTrack ──► distance ──► people:
 ROS 2 camera topics   (on robot) ┘    (find people)       (same ID per    (depth or      box, ID,
                                                            person)         estimate)      distance [m]
```

- **YOLO11n-pose** (Ultralytics) finds people **and their body skeleton** (17 joints: shoulders,
  elbows, wrists, hips, knees, ...) in the color image. The skeleton is what gestures will be read
  from. `--model yolo11n.pt` = boxes only (finds smaller / further people, no skeleton).
  The pose model needs people at least ~150 px tall (D435i at 640x480: up to ~5 m), so it misses
  the tiny far-away people in `vtest.avi` — test it with the webcam instead.
- **ByteTrack** keeps the same ID for each person across frames, so a person isn't lost when
  one shaky frame (robot walking) misses them.
- **Distance:** with the D435i, the median depth inside the person's box (measured).
  Without depth (plain video), a rough estimate from the box height (marked `~`).
- Only the image source changes between Mac, recordings and the robot — the detector is the same.

## Gestures (body only)

`person_detection/gestures.py` reads gestures from the skeleton. Only one person, the
**operator**, can command the robot:

| Gesture (hold ~1 s) | Command |
|---|---|
| Both arms up | become operator / **stop** |
| One arm up | **follow** (keeps going after the arm comes down) |
| Wave (hand above shoulder, side to side) | **come** |
| Arm stretched out to the side | **turn left / right** (as the robot sees it; only while held) |

Other people's gestures are ignored. If the operator is out of view for 3 s, the robot stops and
waits for someone to raise both arms. Rules are scaled by the person's torso length, so they work
near and far. Tests: `../.venv/bin/python -m pytest tests -q`.

## Run it on the Mac (no camera)

```bash
cd ~/Documents/Studies/mini-SPOT/Camera
../.venv/bin/python demo_video.py            # data/vtest.avi -> data/vtest_people.mp4
../.venv/bin/python demo_video.py --show     # with a live window (q to quit)
../.venv/bin/python demo_video.py --video 0  # MacBook webcam, live skeletons (q to quit)
sudo ../.venv/bin/python demo_realsense.py   # D435i color + measured depth (macOS needs sudo)
```

The test clip `data/vtest.avi` is OpenCV's standard pedestrian sample (people walking across
a square). Get it with:

```bash
mkdir -p data && curl -L -o data/vtest.avi https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi
```

The YOLO weights (`yolo11n.pt`, ~5 MB) download automatically the first time.

## Files

| File | What it is |
|---|---|
| `person_detection/detector.py` | `PersonDetector`: YOLO + tracking + distance. Reused unchanged on the robot. |
| `demo_video.py` | Runs the detector on a video file or webcam, draws boxes / IDs / distance / skeletons, saves an annotated video. |
| `person_detection/gestures.py` | Gesture rules, hold-time filter, operator lock -> one robot command. |
| `tests/test_gestures.py` | Gesture tests on hand-made skeletons. |
| `demo_realsense.py` | Same live with the D435i: color + aligned depth, so distance is measured. |
| `requirements.txt` | Python packages. |
| `data/` | Test videos and outputs (not in git). |

## Roadmap

| Step | What | Status |
|---|---|---|
| 1 | Detector + tracking + distance + body skeleton, tested on video / webcam on the Mac | ✅ |
| 1b | Body-gesture rules (arms up, pointing, waving) + hold time + operator lock | ✅ (tests; webcam check) |
| 2 | Real depth: test with a RealSense `.bag` recording (color + depth) | ⬜ |
| 3 | ROS 2 Humble node: subscribe to `realsense2_camera` topics, publish people | ⬜ |
| 4 | On the robot: TensorRT export (`yolo11n.engine`) for full speed on the Orin Nano | ⬜ |
