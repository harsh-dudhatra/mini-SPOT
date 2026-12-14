"""Person following on the real D435i: YOLO pose + gestures (Camera/) + map / A* / follower (follow/).

Without --send nothing is sent to the motors. Every frame it prints (and draws) the walking command
(vx, wz) the robot WOULD get, so the whole pipeline can be checked with the camera in your hand or
on a tripod before it goes on the robot.

    python follow_live.py                          # live D435i, window if there is a screen
    python follow_live.py --record live.mp4        # also save what it sees (useful over SSH)
    python follow_live.py --cam-height 0.25 --tilt 10   # where the camera is: height above floor [m], tilt down [deg]
    python follow_live.py --send                   # + drive the robot: run `python -m sim.rl_deploy --follow` too
    python follow_live.py --send --fixed-camera    # same, camera on a desk (odometry stays at 0, no spinning map)

Raise both arms -> you become the operator. Then one arm up = follow, both arms
up again = stop (or use --auto-start). Ctrl+C (or q in the window) quits.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "Camera"))

from follow import CameraModel, FollowConfig, Odometry, PersonFollower, person_position, scan_depth  # noqa: E402
from follow.link import CommandSender  # noqa: E402
from person_detection import GestureController, PersonDetector  # noqa: E402

HEADLESS = sys.platform.startswith("linux") and not os.environ.get("DISPLAY")


def camera_model(intr, height, tilt_deg):
    """Real intrinsics of the (aligned) color stream; camera at `height` above the floor."""
    cam = CameraModel.from_fov(intr.width, intr.height, 58.0, pos_body=(0.0, 0.0, 0.0), tilt_down_deg=tilt_deg)
    cam.fx, cam.fy, cam.cx, cam.cy = intr.fx, intr.fy, intr.ppx, intr.ppy
    return cam


def draw_map(follower, pose, t, size=360):
    g = follower.grid
    occ = g.occupied(t)
    img = np.full((g.n, g.n, 3), 235, np.uint8)
    cost = follower.debug.cost
    if cost is not None:
        img[~np.isfinite(cost)] = (190, 190, 255)
    if occ is not None:
        img[occ] = (40, 40, 200)

    def px(xy):
        c = g.to_cell(xy)
        return int(c[1]), int(c[0])                  # (col, row) -> image x, y before flipping

    if follower.debug.path is not None:
        pts = np.array([px(p) for p in follower.debug.path], np.int32)
        cv2.polylines(img, [pts], False, (0, 160, 0), 1)
    cv2.circle(img, px(pose[:2]), 3, (0, 0, 0), -1)
    if follower.debug.person is not None:
        cv2.circle(img, px(follower.debug.person), 3, (200, 0, 200), -1)
    img = cv2.flip(cv2.transpose(img), -1)          # x forward = up, y left = left
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam-height", type=float, default=0.25, help="camera height above the floor [m]")
    ap.add_argument("--tilt", type=float, default=10.0, help="camera tilt down [deg]")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--model", default=os.path.join(ROOT, "Camera", "yolo11n-pose.pt"))
    ap.add_argument("--fixed-camera", action="store_true",
                    help="camera on a desk/tripod, not on the robot: with --send, don't move the odometry")
    ap.add_argument("--no-strafe", action="store_true", help="vy = 0: forward + turn only")
    ap.add_argument("--auto-start", action="store_true", help="follow the operator as soon as both arms go up")
    ap.add_argument("--send", action="store_true",
                    help="send the command to the walking controller (python -m sim.rl_deploy --follow)")
    ap.add_argument("--record", default=None, help="save the view to this .mp4")
    args = ap.parse_args()

    pipeline, config = rs.pipeline(), rs.config()
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    profile = pipeline.start(config)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    cam = camera_model(intr, args.cam_height, args.tilt)
    R_level = np.eye(3)                              # no IMU here: camera assumed level apart from the tilt
    print(f"camera {intr.width}x{intr.height} fx {intr.fx:.0f}, height {args.cam_height} m, tilt {args.tilt} deg")

    detector = PersonDetector(model=args.model)
    print(f"YOLO on {detector.device}")
    gestures = GestureController()
    follower = PersonFollower(FollowConfig(strafe=not args.no_strafe))
    odom = Odometry()            # dry run: the camera doesn't move, pose stays 0; --send: dead reckoning
    sender = CommandSender() if args.send else None  # from the commanded speed (until IMU yaw rate is wired in)
    t_prev = None
    writer, t_start, n, last_print = None, time.perf_counter(), 0, 0.0
    try:
        while True:
            frames = align.process(pipeline.wait_for_frames())
            cf, df = frames.get_color_frame(), frames.get_depth_frame()
            if not cf or not df:
                continue
            color = np.asanyarray(cf.get_data()).copy()
            depth_raw = np.asanyarray(df.get_data())
            depth = depth_raw.astype(np.float32) * depth_scale
            t = time.perf_counter() - t_start
            t0 = time.perf_counter()

            people = detector.update(color, depth_raw, depth_scale)
            g = gestures.update(t, people)
            if g["event"]:
                print(">>", g["event"])
            op = next((p for p in people if p.track_id == g["operator_id"]), None)
            if g["command"] == "follow" or (args.auto_start and op is not None):
                if follower.state == "idle":
                    follower.start(t)
            elif g["command"] == "stop" and follower.state != "idle":
                follower.stop()

            mask = None
            seen = None
            if op is not None:
                x1, y1, x2, y2 = [int(v) for v in op.box]
                mask = np.zeros(depth.shape, bool)
                mask[max(y1, 0):y2, max(x1, 0):x2] = True
                seen = person_position(depth, cam, R_level, args.cam_height, box=op.box)
            scan = scan_depth(depth, cam, R_level, args.cam_height, person_mask=mask, self_box=(0.0, 0.0))
            vx, vy, wz = follower.update(t, odom.pose, scan, None if seen is None else seen[0])
            if sender is not None:
                sender.send(vx, vy, wz, follower.debug.state)
                if t_prev is not None and not args.fixed_camera:
                    odom.update(t - t_prev, vx, vy, wz)
            t_prev = t
            ms = (time.perf_counter() - t0) * 1000
            n += 1

            dbg = follower.debug
            line = (f"t {t:6.1f}s  {ms:4.0f} ms  people {len(people)}  op {g['operator_id']}  "
                    f"gesture-cmd {g['command']}  state {dbg.state:9s}  "
                    f"person {'-' if seen is None else f'{seen[0][0]:.2f},{seen[0][1]:.2f} m'}  "
                    f"obstacle pts {len(scan.points):4d}  plan {dbg.plan_ms:4.0f} ms  "
                    f"-> vx {vx:+.2f} vy {vy:+.2f} m/s  wz {wz:+.2f} rad/s{'  E-STOP' if dbg.estop else ''}")
            if HEADLESS and t - last_print > 0.5:
                print(line)
                last_print = t

            if not HEADLESS or writer is not None or args.record:
                view = color.copy()
                for p in people:
                    c = (0, 200, 0) if p.track_id == g["operator_id"] else (160, 160, 160)
                    x1, y1, x2, y2 = [int(v) for v in p.box]
                    cv2.rectangle(view, (x1, y1), (x2, y2), c, 2)
                    cv2.putText(view, f"#{p.track_id}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
                cv2.putText(view, f"{dbg.state}  vx {vx:+.2f}  vy {vy:+.2f}  wz {wz:+.2f}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                dview = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255 / 4.0), cv2.COLORMAP_JET)
                h = view.shape[0]
                side = np.vstack([cv2.resize(dview, (h // 2 * 4 // 3, h // 2)),
                                  cv2.resize(draw_map(follower, odom.pose, t), (h // 2 * 4 // 3, h // 2))])
                out = np.hstack([view, side])
                if args.record:
                    if writer is None:
                        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                                 (out.shape[1], out.shape[0]))
                    writer.write(out)
                if not HEADLESS:
                    cv2.imshow("follow (dry run)", out)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        if sender is not None:
            sender.close()
        if writer is not None:
            writer.release()
            print("saved", args.record)
        cv2.destroyAllWindows()
        print(f"{n} frames, {n / max(time.perf_counter() - t_start, 1e-6):.1f} fps")


if __name__ == "__main__":
    main()
