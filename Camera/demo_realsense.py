"""Live person detection with the RealSense D435i: color + depth -> measured distance.

    cd Camera
    sudo ../.venv/bin/python demo_realsense.py          # macOS needs sudo for USB access
    ../.venv/bin/python demo_realsense.py               # Linux / Jetson (udev rules installed)
    ... demo_realsense.py --bag recording.bag           # play a recorded .bag instead of the camera

q to quit (over SSH there is no window: people / distances / command are printed, Ctrl+C quits). Distance is the median depth inside each person's box (no "~" = measured).
"""
import argparse
import time

import cv2
import numpy as np
import pyrealsense2 as rs

from demo_video import HEADLESS, draw
from person_detection import GestureController, PersonDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bag", default=None, help="play a .bag recording instead of the live camera")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--model", default="yolo11n-pose.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--no-depth-view", action="store_true", help="hide the colored depth image")
    args = parser.parse_args()

    pipeline, config = rs.pipeline(), rs.config()
    if args.bag:
        config.enable_device_from_file(args.bag)
    else:
        config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    profile = pipeline.start(config)
    dev = profile.get_device()
    depth_scale = dev.first_depth_sensor().get_depth_scale()   # usually 0.001 (mm -> m)
    print(f"camera: {dev.get_info(rs.camera_info.name)}  depth scale {depth_scale}")
    align = rs.align(rs.stream.color)                           # depth pixels -> color pixels
    colorizer = rs.colorizer()

    detector = PersonDetector(model=args.model, conf=args.conf)
    print(f"device: {detector.device}")
    controller = GestureController()
    fps = 0.0
    try:
        while True:
            frames = align.process(pipeline.wait_for_frames())
            color_f, depth_f = frames.get_color_frame(), frames.get_depth_frame()
            if not color_f or not depth_f:
                continue
            color = np.asanyarray(color_f.get_data()).copy()
            depth = np.asanyarray(depth_f.get_data())
            t0 = time.perf_counter()
            people = detector.update(color, depth, depth_scale)
            dt = time.perf_counter() - t0
            fps = 0.9 * fps + 0.1 / dt if fps else 1 / dt
            gest = controller.update(time.perf_counter(), people)
            if gest["event"]:
                print(gest["event"])
            view = draw(color, people, fps, gest)
            if not args.no_depth_view:
                dview = np.asanyarray(colorizer.colorize(depth_f).get_data())
                view = np.hstack([view, cv2.resize(dview, (view.shape[1], view.shape[0]))])
            if HEADLESS:                                         # SSH, no screen: print instead
                for p in people:
                    print(f"  #{p.track_id} {p.distance_m:.2f} m" if p.distance_m else f"  #{p.track_id} ?")
                print(f"{len(people)} people  {fps:.0f} fps  command: {gest['command']}")
                continue
            cv2.imshow("realsense people", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
