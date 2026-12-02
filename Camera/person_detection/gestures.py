"""
Body gestures from the pose skeleton -> robot commands.

Three layers, each simple on its own:

  1. classify_pose(person, history)   one frame -> raw gesture ("both_arms_up", "point_left", ...)
                                      rules on joint positions, scaled by the person's torso length
                                      so they work at any distance
  2. GestureFilter                    a gesture only counts after it is HELD (~0.8 s, most frames)
                                      -> random arm movements don't trigger anything
  3. GestureController                one OPERATOR: whoever raises both arms takes control; only
                                      their gestures become commands; lost for 3 s -> stop + free

Gesture             rule (image coordinates, y grows downwards)          command
------------------  ---------------------------------------------------  -----------
both_arms_up        both wrists above the head                           stop (+ take control)
wave                one hand above the shoulder, moving side to side     come
arm_up              one wrist above the head, the other arm down         follow
point_left/right    one arm stretched out sideways at shoulder height    turn_left / turn_right

Left/right are as seen by the CAMERA (= the robot): pointing towards the left side of the image
means "robot, turn left", no matter which arm is used.
"""

from collections import deque

COMMANDS = {"both_arms_up": "stop", "wave": "come", "arm_up": "follow",
            "point_left": "turn_left", "point_right": "turn_right"}
MOMENTARY = {"turn_left", "turn_right"}   # only while the arm is held out; then back to "stop"
# "follow" and "come" keep going after the arm comes down, until the next gesture


def _mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def body_scale(person):
    """Torso length in pixels (shoulder middle -> hip middle); falls back to 1.5 x shoulder width."""
    ls, rs = person.joint("left_shoulder"), person.joint("right_shoulder")
    lh, rh = person.joint("left_hip"), person.joint("right_hip")
    if ls and rs and (lh or rh):
        sh = _mid(ls, rs)
        hip = _mid(lh, rh) if lh and rh else (lh or rh)
        return abs(hip[1] - sh[1]) or None
    if ls and rs:
        return 1.5 * abs(ls[0] - rs[0]) or None
    return None


def _head_y(person, shoulder_y, scale):
    nose = person.joint("nose")
    return nose[1] if nose else shoulder_y - 0.4 * scale


def _arm(person, side):
    return person.joint(f"{side}_shoulder"), person.joint(f"{side}_elbow"), person.joint(f"{side}_wrist")


def arm_raised(person, side, scale):
    """Wrist clearly above the head (and above the elbow)."""
    sh, el, wr = _arm(person, side)
    if not (sh and wr):
        return False
    head = _head_y(person, sh[1], scale)
    return wr[1] < head - 0.1 * scale and (el is None or wr[1] < el[1])


def hand_up(person, side, scale):
    """Wrist above the shoulder (lower bar than arm_raised; used for waving)."""
    sh, _, wr = _arm(person, side)
    return bool(sh and wr and wr[1] < sh[1] - 0.15 * scale)


def pointing(person, side, scale):
    """Arm stretched out sideways at about shoulder height -> -1 (image left), +1 (right), 0."""
    sh, el, wr = _arm(person, side)
    if not (sh and wr):
        return 0
    level = abs(wr[1] - sh[1]) < 0.4 * scale
    out = abs(wr[0] - sh[0]) > 0.8 * scale
    straight = el is None or (min(sh[0], wr[0]) - 0.1 * scale <= el[0] <= max(sh[0], wr[0]) + 0.1 * scale)
    if level and out and straight:
        return -1 if wr[0] < sh[0] else 1
    return 0


def is_waving(wrist_xs, scale, min_swings=2, min_amplitude=0.25):
    """wrist_xs: recent x positions of a raised wrist. Waving = the hand changed direction at
    least `min_swings` times, each swing at least `min_amplitude` x torso length (ignores jitter)."""
    if len(wrist_xs) < 4 or not scale:
        return False
    th = min_amplitude * scale
    direction, extreme, swings = 0, wrist_xs[0], 0
    for x in wrist_xs[1:]:
        if direction == 0:
            if abs(x - extreme) > th:
                direction, extreme = (1 if x > extreme else -1), x
        elif (x - extreme) * direction > 0:
            extreme = x                                  # still moving the same way
        elif abs(x - extreme) > th:
            swings, direction, extreme = swings + 1, -direction, x   # turned around
    return swings >= min_swings


def classify_pose(person, wrist_history=None):
    """One frame -> raw gesture name or None.
    wrist_history: {"left": [x, ...], "right": [x, ...]} recent wrist x positions (for waving)."""
    scale = body_scale(person)
    if not scale:
        return None
    up = {s: arm_raised(person, s, scale) for s in ("left", "right")}
    if up["left"] and up["right"]:
        return "both_arms_up"
    if wrist_history:
        for s in ("left", "right"):
            if hand_up(person, s, scale) and is_waving(wrist_history.get(s, []), scale):
                return "wave"
    if up["left"] or up["right"]:
        return "arm_up"
    for s in ("left", "right"):
        p = pointing(person, s, scale)
        if p:
            return "point_left" if p < 0 else "point_right"
    return None


class GestureFilter:
    """Per person: a gesture is CONFIRMED once it has been seen in >= `ratio` of the frames of the
    last `hold_s` seconds (and the person has been watched that long)."""

    def __init__(self, hold_s=0.8, ratio=0.7, wave_window_s=1.5):
        self.hold_s, self.ratio, self.wave_window_s = hold_s, ratio, wave_window_s
        self.raw = deque()                               # (t, gesture)
        self.wrists = {"left": deque(), "right": deque()}  # (t, x) of raised wrists
        self.confirmed = None

    def update(self, t, person):
        scale = body_scale(person)
        for s in ("left", "right"):
            q = self.wrists[s]
            wr = person.joint(f"{s}_wrist")
            if wr and scale and hand_up(person, s, scale):
                q.append((t, wr[0]))
            else:
                q.clear()                                # hand went down -> wave starts over
            while q and t - q[0][0] > self.wave_window_s:
                q.popleft()
        g = classify_pose(person, {s: [x for _, x in q] for s, q in self.wrists.items()})
        self.raw.append((t, g))
        while self.raw and t - self.raw[0][0] > self.hold_s:
            self.raw.popleft()
        span = t - self.raw[0][0]
        votes = [x for _, x in self.raw]
        best = max(set(votes), key=votes.count)
        if span >= 0.9 * self.hold_s and best is not None and votes.count(best) >= self.ratio * len(votes):
            self.confirmed = best
        elif votes.count(self.confirmed) < 0.3 * len(votes):
            self.confirmed = None                        # gesture clearly ended
        return g, self.confirmed


class GestureController:
    """Turns people + their gestures into ONE robot command, listening to one operator only.

    update(t, people) -> dict(command, operator_id, gestures={track_id: (raw, confirmed)}, event)
      command: "stop" | "come" | "follow" | "turn_left" | "turn_right" | None (no operator yet)
      event:   text when something changed (new operator, new command, operator lost), else None
    """

    def __init__(self, hold_s=0.8, lost_after_s=3.0):
        self.hold_s, self.lost_after_s = hold_s, lost_after_s
        self.filters = {}
        self.last_seen = {}
        self.operator = None
        self.command = None

    def update(self, t, people):
        gestures, event = {}, None
        for p in people:
            if p.track_id is None or p.keypoints is None:
                continue
            f = self.filters.setdefault(p.track_id, GestureFilter(self.hold_s))
            gestures[p.track_id] = f.update(t, p)
            self.last_seen[p.track_id] = t
        for tid in [k for k, v in self.last_seen.items() if t - v > self.lost_after_s]:
            del self.last_seen[tid]
            self.filters.pop(tid, None)

        if self.operator is not None and self.operator not in self.last_seen:
            event = f"operator #{self.operator} lost -> stop, waiting for someone to raise both arms"
            self.operator, self.command = None, "stop"
        if self.operator is None:
            for tid, (_, conf) in gestures.items():
                if conf == "both_arms_up":
                    self.operator, self.command = tid, "stop"
                    event = f"#{tid} is now the operator (both arms up) -> stop"
                    break
        elif self.operator in gestures:
            conf = gestures[self.operator][1]
            new = COMMANDS.get(conf)
            if new is None and self.command in MOMENTARY:
                new = "stop"                             # arm came down -> stop turning
            if new and new != self.command:
                self.command = new
                event = f"operator #{self.operator}: {conf or 'arm down'} -> {new}"
        return {"command": self.command, "operator_id": self.operator, "gestures": gestures, "event": event}
