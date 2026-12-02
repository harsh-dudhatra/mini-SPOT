"""
Person detection + tracking + distance, independent of where the images come from.

    video file / webcam / RealSense .bag / ROS 2 topics  -->  PersonDetector.update(color, depth)
                                                          -->  list[Person]: box, track id, distance

The same class is used by the Mac demo (demo_video.py) and, later, by the ROS 2 node on the
Jetson Orin Nano. Only the image source changes.

Distance:
  * with a depth image (RealSense D435i, aligned to color): median depth inside the person box,
    ignoring invalid (0) pixels  -> real measurement
  * without depth (plain video): pinhole estimate from the box height, assuming a person is
    ~1.7 m tall -> rough (about +-20 %), only so the demo shows something
"""

from dataclasses import dataclass

import numpy as np

PERSON_CLASS = 0                 # COCO class id of "person"
PERSON_HEIGHT_M = 1.7            # assumed height for the no-depth estimate
D435I_COLOR_HFOV_DEG = 69.0      # D435i color camera horizontal field of view

# the 17 body joints of the COCO pose models (yolo11n-pose.pt), in this order
KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
             "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
             "left_wrist", "right_wrist", "left_hip", "right_hip",
             "left_knee", "right_knee", "left_ankle", "right_ankle"]
# pairs of joints connected by a bone (for drawing the skeleton)
SKELETON = [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
            ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
            ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
            ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
            ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
            ("nose", "left_eye"), ("nose", "right_eye"), ("left_eye", "left_ear"),
            ("right_eye", "right_ear")]


@dataclass
class Person:
    box: tuple                   # (x1, y1, x2, y2) pixels
    confidence: float
    track_id: int | None         # stays the same for one person across frames (None if lost)
    distance_m: float | None     # metres from the camera (None if unknown)
    from_depth: bool             # True: measured with depth, False: estimated from box size
    keypoints: np.ndarray | None = None   # pose model only: 17 x (x, y, confidence), COCO order

    def joint(self, name, min_conf=0.5):
        """(x, y) of a body joint, e.g. "right_wrist", or None if not seen well enough."""
        if self.keypoints is None:
            return None
        x, y, c = self.keypoints[KEYPOINTS.index(name)]
        return (float(x), float(y)) if c >= min_conf else None

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


def focal_length_px(image_width, hfov_deg=D435I_COLOR_HFOV_DEG):
    return (image_width / 2) / np.tan(np.radians(hfov_deg) / 2)


def distance_from_depth(box, depth, depth_scale=0.001, shrink=0.3):
    """Median depth [m] of the middle part of the box (edges often hit the background).

    depth: HxW array aligned to the color image (RealSense: uint16 in millimetres -> scale 0.001)
    shrink: fraction of the box removed on each side before taking the median
    """
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    xa, xb = int(x1 + shrink * w), int(x2 - shrink * w)
    ya, yb = int(y1 + shrink * h), int(y2 - shrink * h)
    patch = depth[max(ya, 0):max(yb, ya + 1), max(xa, 0):max(xb, xa + 1)]
    valid = patch[patch > 0]
    if valid.size < 10:
        return None
    return float(np.median(valid)) * depth_scale


def distance_from_box(box, image_width, hfov_deg=D435I_COLOR_HFOV_DEG, person_height_m=PERSON_HEIGHT_M):
    """Rough distance [m] from the box height (only valid if the whole person is visible)."""
    height_px = box[3] - box[1]
    if height_px < 5:
        return None
    return focal_length_px(image_width, hfov_deg) * person_height_m / height_px


class PersonDetector:
    """YOLO person detector with ByteTrack tracking (Ultralytics).

    model: "yolo11n-pose.pt" (box + 17-joint skeleton, for gestures) or "yolo11n.pt" (box only);
           on the Jetson, the TensorRT export ("yolo11n-pose.engine") for full speed.
    """

    def __init__(self, model="yolo11n-pose.pt", conf=0.4, imgsz=416, device=None, tracker="bytetrack.yaml",
                 hfov_deg=D435I_COLOR_HFOV_DEG):
        from ultralytics import YOLO

        self.model = YOLO(model)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device or _best_device()
        self.tracker = tracker
        self.hfov_deg = hfov_deg

    def update(self, color, depth=None, depth_scale=0.001):
        """Detect + track people in one BGR frame; depth (optional) must be aligned to color."""
        result = self.model.track(color, persist=True, tracker=self.tracker, classes=[PERSON_CLASS],
                                  conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        people = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return people
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        kpts = result.keypoints.data.cpu().numpy() if result.keypoints is not None else [None] * len(boxes)
        for xyxy, conf, tid, kp in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), ids, kpts):
            box = tuple(xyxy)
            dist, measured = None, False
            if depth is not None:
                dist = distance_from_depth(box, depth, depth_scale)
                measured = dist is not None
            if dist is None:
                dist = distance_from_box(box, color.shape[1], self.hfov_deg)
            people.append(Person(box, float(conf), tid, dist, measured, kp))
        return people


def _best_device():
    try:
        import torch
        if torch.cuda.is_available():
            return 0                         # Jetson / NVIDIA GPU
        if torch.backends.mps.is_available():
            return "mps"                     # Apple Silicon Mac
    except ImportError:
        pass
    return "cpu"
