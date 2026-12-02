"""Run person detection + tracking + body skeleton on a video file or webcam.

    cd Camera
    ../.venv/bin/python demo_video.py                         # data/vtest.avi -> data/vtest_people.mp4
    ../.venv/bin/python demo_video.py --show                  # also show a live window (q to quit)
    ../.venv/bin/python demo_video.py --realtime              # live window at the video's real speed
    ../.venv/bin/python demo_video.py --video my_clip.mp4 --model yolo11n.pt   # boxes only, no skeleton
    ../.venv/bin/python demo_video.py --video 0              # live MacBook camera (q to quit)

Without a depth camera the distance is only estimated from the box height ("~"); with the
D435i it will be measured from depth.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2

from person_detection import SKELETON, GestureController, PersonDetector

HERE = Path(__file__).parent
# no screen (e.g. logged in over SSH to the Jetson): never open a window, just print + save video
HEADLESS = sys.platform.startswith("linux") and not os.environ.get("DISPLAY")


def draw_skeleton(frame, person):
    """Bones in light blue, joints as small dots; joints the model isn't sure about are skipped."""
    for a, b in SKELETON:
        pa, pb = person.joint(a), person.joint(b)
        if pa and pb:
            cv2.line(frame, tuple(map(int, pa)), tuple(map(int, pb)), (255, 200, 0), 2)
    if person.keypoints is not None:
        for x, y, c in person.keypoints:
            if c >= 0.5:
                cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)


def draw(frame, people, fps, gestures=None):
    """gestures: GestureController.update() result (None = boxes and skeletons only)."""
    g = gestures or {"gestures": {}, "operator_id": None, "command": None}
    for p in people:
        draw_skeleton(frame, p)
        x1, y1, x2, y2 = map(int, p.box)
        is_op = p.track_id is not None and p.track_id == g["operator_id"]
        color = (0, 200, 0) if is_op else (0, 140, 255)        # operator green, others orange
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_op else 2)
        dist = "" if p.distance_m is None else f" {'' if p.from_depth else '~'}{p.distance_m:.1f} m"
        label = f"#{p.track_id if p.track_id is not None else '?'}{dist}"
        raw, confirmed = g["gestures"].get(p.track_id, (None, None))
        if confirmed or raw:
            label += f"  {confirmed or raw}{'' if confirmed else '...'}"   # ... = not held long enough yet
        if is_op:
            label = "OPERATOR " + label
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"{len(people)} people  {fps:.0f} fps", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    if gestures is not None:
        text = (f"COMMAND: {g['command'].upper()}" if g["command"]
                else "no operator - raise BOTH arms to take control")
        cv2.putText(frame, text, (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(frame, text, (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=str(HERE / "data" / "vtest.avi"),
                        help="video file, or a camera number: 0 = MacBook webcam")
    parser.add_argument("--hfov", type=float, default=69.0,
                        help="camera horizontal field of view [deg] for the distance estimate "
                             "(D435i color: 69, MacBook webcam: roughly 60-70)")
    parser.add_argument("--out", default=None, help="annotated output video (default: <video>_people.mp4)")
    parser.add_argument("--model", default="yolo11n-pose.pt", help="yolo11n-pose.pt (skeleton, default) / yolo11n.pt (boxes only) / yolo11s-pose.pt (more accurate)")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--show", action="store_true", help="show a live window")
    parser.add_argument("--realtime", action="store_true",
                        help="play a video file at its real speed in the live window (implies --show)")
    args = parser.parse_args()

    live = args.video.isdigit()                  # "0" = first camera (MacBook webcam), "1" = next one
    cap = cv2.VideoCapture(int(args.video) if live else args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if live:
        args.show = True                         # a live camera: show a window (unless headless)
        out_path = args.out or str(HERE / "data" / "camera_people.mp4")
    else:
        out_path = args.out or str(Path(args.video).with_name(Path(args.video).stem + "_people.mp4"))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    video_fps = 30 if live else (cap.get(cv2.CAP_PROP_FPS) or 10)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (w, h))
    if args.realtime:
        args.show = True
    if HEADLESS and args.show:
        print("no screen (SSH): not showing a window; gestures are printed, video is saved")
        args.show = False
    frame_period = 1.0 / video_fps if args.realtime and not live else 0.0   # a camera is real time anyway

    detector = PersonDetector(model=args.model, conf=args.conf, imgsz=args.imgsz,
                              hfov_deg=args.hfov)
    controller = GestureController()
    print(f"device: {detector.device}   video: {args.video} ({w}x{h})")
    print("gestures (operator only):  both arms up = take control / STOP   one arm up = FOLLOW   "
          "wave = COME   arm out to the side = TURN left/right")
    frames, ids, t_total, fps = 0, set(), 0.0, 0.0
    try:
        while True:
            t_frame = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            people = detector.update(frame)
            dt = time.perf_counter() - t0
            t_total += dt
            fps = 0.9 * fps + 0.1 / dt if frames else 1 / dt
            frames += 1
            ids.update(p.track_id for p in people if p.track_id is not None)
            t_now = time.perf_counter() if live else frames / video_fps     # video files: video time
            gest = controller.update(t_now, people)
            if gest["event"]:
                print(f"[{t_now:6.1f} s] {gest['event']}")
            writer.write(draw(frame, people, fps, gest))
            if args.show:
                cv2.imshow("people", frame)
                # --realtime: wait the rest of this frame's time slot, so the video plays at its own speed
                wait_ms = max(1, int((frame_period - (time.perf_counter() - t_frame)) * 1000))
                if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                    break
            elif live and frames % 30 == 0:
                print(f"{len(people)} people  {fps:.0f} fps  command: {gest['command']}")
    except KeyboardInterrupt:                    # Ctrl+C stops a headless live run cleanly
        pass
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"{frames} frames, average {frames / t_total:.1f} fps (detection + tracking only), "
          f"{len(ids)} different people tracked")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
