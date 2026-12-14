"""Person following in MuJoCo: the trained walking policy + follow/ (map, A*/Dijkstra, follower)
+ a virtual D435i + a walking person who raises both arms to start it.

    python -m sim_follow.run_demo                        # full course, live window, saves logs/follow_full.mp4
    python -m sim_follow.run_demo --scenario doorway     # open / box / doorway / corner / vanish / full
    python -m sim_follow.run_demo --drift                # odometry with scale error + gyro drift
    python -m sim_follow.run_demo --method dijkstra      # Dijkstra instead of A* (same paths, slower)
    python -m sim_follow.run_demo --all                  # every scenario (with and without drift), table
    python -m sim_follow.run_demo --headless             # no window (faster), still saves the video
    python -m sim_follow.run_demo --record ~/Desktop/follow.mp4   # HD video, 3D view + camera/depth/map
    mjpython -m sim_follow.run_demo --viewer             # real MuJoCo viewer (path drawn in 3D) +
                                                         # camera, depth and map in their own windows

Window (q = quit):  top left: follow camera | top right: what the robot's camera sees
                    bottom left: depth image | bottom right: the robot's map + planned path
Plain python is enough (no mjpython needed): everything is drawn with OpenCV.
"""
import argparse
import math
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from follow import FollowConfig, Odometry, PersonFollower, level_rotation, person_position, scan_depth
from follow.follower import FOLLOWING, IDLE, SEARCHING
from sim.DDRandomisationWrapper import make_env
from sim.rl_command import load_policy, plain_policy

from .scene import build_scene, obstacles
from .sim_camera import SimD435i
from .target import WalkingPerson

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "sim" / "models" / "command_ppo"

_TO_DOOR = [(1.6, 0.0), (2.6, -0.7), (4.4, -0.4), (5.6, 1.0)]
SCENARIOS = {
    "open":    dict(desc="open floor, person walks a curve and stops for a while",
                    waypoints=[(1.6, 0.0), (2.4, -1.3, 6.0), (5.0, -1.7)]),
    "box":     dict(desc="a box between robot and person",
                    waypoints=[(1.6, 0.0), (2.6, -0.7), (4.2, -0.3), (4.6, 0.9), (5.6, 1.0)]),
    "doorway": dict(desc="through a 1 m doorway",
                    waypoints=_TO_DOOR + [(7.4, 1.0), (7.9, 2.4)]),
    "corner":  dict(desc="through the doorway, then round the corner out of sight",
                    waypoints=_TO_DOOR + [(7.3, 1.0), (7.3, -0.4), (7.1, -2.9)]),
    "vanish":  dict(desc="person walks away and is gone: search, then give up",
                    waypoints=[(1.6, 0.0), (2.4, -1.3), (3.8, -1.7)], vanish_after_end=2.0),
    "full":    dict(desc="everything: box, a stop, doorway, corner",
                    waypoints=_TO_DOOR[:3] + [(4.4, -0.4, 5.0), (5.6, 1.0), (7.3, 1.0), (7.3, -0.4), (7.1, -2.9)]),
}
PANEL = (480, 360)            # width, height of each of the 4 panels


# ---------------------------------------------------------------- helpers
def yaw_of(quat):
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def robot_contacts(model, data, obstacle_geoms, robot_geoms):
    for k in range(data.ncon):
        g1, g2 = data.contact[k].geom1, data.contact[k].geom2
        if (g1 in obstacle_geoms and g2 in robot_geoms) or (g2 in obstacle_geoms and g1 in robot_geoms):
            return True
    return False


def fit(img, size=PANEL):
    w, h = size
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    small = cv2.resize(img, (int(iw * s), int(ih * s)))
    out = np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    out[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return out


def put(img, text, y, color=(255, 255, 255), x=8, scale=0.5):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


STATE_COLOR = {IDLE: (200, 200, 200), FOLLOWING: (80, 230, 80), SEARCHING: (60, 200, 255)}


def draw_map(follower, t, pose, size=PANEL[1], panel=PANEL):
    """The robot's own map (odometry frame): obstacles, no-go zone, path, robot, person."""
    g, dbg = follower.grid, follower.debug
    n = g.n
    occ = g.occupied(t)
    img = np.full((n, n, 3), 40, np.uint8)
    cost = dbg.cost if dbg.cost is not None else g.cost_map(t, follower.cfg.lethal_radius, follower.cfg.soft_radius)
    soft = np.clip((cost - 1) / 8, 0, 1)
    soft[~np.isfinite(cost)] = 0
    img[..., 2] = np.clip(40 + 90 * soft, 0, 255).astype(np.uint8)
    img[~np.isfinite(cost)] = (40, 40, 120)
    img[occ] = (235, 235, 235)
    img = np.transpose(img, (1, 0, 2))[::-1]                  # rows = y (up), cols = x (right)
    k = size / n
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)

    def px(xy):
        c = (np.asarray(xy) - g.origin) / g.res
        return int(c[0] * k), int((n - c[1]) * k)

    if dbg.path is not None:
        pts = np.array([px(p) for p in dbg.path], np.int32)
        cv2.polylines(img, [pts], False, (80, 230, 80), 2, cv2.LINE_AA)
    if dbg.goal is not None:
        cv2.circle(img, px(dbg.goal), 5, (255, 255, 0), 1, cv2.LINE_AA)
    if dbg.person is not None:
        cv2.circle(img, px(dbg.person), 7, (255, 80, 255) if dbg.person_visible else (150, 80, 150), -1, cv2.LINE_AA)
    x, y, yaw = pose
    tip = px((x + 0.3 * math.cos(yaw), y + 0.3 * math.sin(yaw)))
    left = px((x + 0.18 * math.cos(yaw + 2.5), y + 0.18 * math.sin(yaw + 2.5)))
    right = px((x + 0.18 * math.cos(yaw - 2.5), y + 0.18 * math.sin(yaw - 2.5)))
    cv2.fillPoly(img, [np.array([tip, left, right], np.int32)], (0, 220, 255), cv2.LINE_AA)
    out = np.zeros((panel[1], panel[0], 3), np.uint8)
    out[:, (panel[0] - size) // 2:(panel[0] - size) // 2 + size] = img
    put(out, "robot's map (6 x 6 m, odometry frame)", 18)
    put(out, "white: obstacles  blue: no-go  green: path", panel[1] - 10, (200, 200, 200), scale=0.42)
    return out


# ---------------------------------------------------------------- one run
def run(scenario="full", drift=False, show=True, video=None, method="astar", model_path=DEFAULT_MODEL,
        plain=False, speed=1.0, seed=0, verbose=True, viewer=False, record=None):
    sc = SCENARIOS[scenario]
    person = WalkingPerson(sc["waypoints"], speed=0.15)
    if "vanish_after_end" in sc:
        person.vanish_at = person.end_time + sc["vanish_after_end"]
    duration = person.end_time + (30.0 if "vanish_after_end" not in sc else 20.0)

    xml = build_scene()
    env = make_env(xml_path=xml, terrain=False, command=(0.0, 0.0, 0.0), max_episode_s=1e6,
                   bump_height=(0.0, 0.0), slope_deg=(0.0, 0.0), side_slope_deg=(0.0, 0.0),
                   push_force=(0.0, 0.0), randomize=False, seed=seed)
    base = env.unwrapped
    m, d = base.model, base.data
    obs, _ = env.reset(seed=seed)
    act = plain_policy() if plain else load_policy(model_path)
    trunk_h = base.target_height

    cam = SimD435i(m, seed=seed)
    chase = mujoco.Renderer(m, 480, 640) if (show or video) else None
    chase_cam = mujoco.MjvCamera()
    chase_cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    chase_cam.trackbodyid = base.trunk
    chase_cam.distance, chase_cam.elevation = 2.8, -30.0

    follower = PersonFollower(FollowConfig(method=method))
    odom = Odometry(scale=1.08, gyro_bias=0.01, noise=0.01, seed=seed) if drift else Odometry()
    obs_geoms = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("obs")}
    robot_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and not
                   (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("person")}
    obstacle_shapes = obstacles()

    mjv = None
    if viewer:                                            # the real MuJoCo viewer (macOS: run with mjpython)
        from mujoco import viewer as mj_viewer
        mjv = mj_viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False)
        mjv.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        mjv.cam.trackbodyid = base.trunk
        mjv.cam.distance, mjv.cam.elevation, mjv.cam.azimuth = 3.5, -35.0, 200.0
        show = False
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        panel_q = ctx.Queue(maxsize=2)
        panel_proc = ctx.Process(target=_panel_window_process, args=(panel_q,), daemon=True)
        panel_proc.start()

    writer = None
    if video:
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * PANEL[0], 2 * PANEL[1]))

    rec = None
    if record:                                    # HD recording: 3D view + camera, depth, map; 25 fps = real time
        Path(record).parent.mkdir(parents=True, exist_ok=True)
        rec = cv2.VideoWriter(str(record), cv2.VideoWriter_fourcc(*"avc1"), 25, (1920, 1080))
        hd = mujoco.Renderer(m, 1080, 1280)
        hd_cam = mujoco.MjvCamera()
        hd_cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        hd_cam.trackbodyid = base.trunk
        hd_cam.distance, hd_cam.elevation = 3.4, -32.0
        hd_cam.azimuth = 0.0
        side = None

    t0_sim = d.time
    steps_per_frame = 5                                    # 50 Hz control, camera + planning at 10 Hz
    started = False
    stats = dict(fell=False, contact_steps=0, min_clear=np.inf, dists=[], plan_ms=[], estops=0)
    cmd = (0.0, 0.0, 0.0)
    wall0 = time.time()
    step = 0
    quit_ = False
    while d.time - t0_sim < duration and not quit_:
        t = d.time - t0_sim
        person.apply(m, d, t)
        if step % steps_per_frame == 0:
            color, depth, mask = cam.capture(d)
            R_level = level_rotation(obs[0:3])
            scan = scan_depth(depth, cam.cam, R_level, trunk_h, person_mask=mask)
            seen = person_position(depth, cam.cam, R_level, trunk_h, mask=mask) if mask.sum() > 150 else None
            # Option A: "both arms up" is recognised once they were up for 1.5 s (as the gesture code would)
            if not started and t >= person.arms_up[1] and seen is not None:
                follower.start(t)
                started = True
                if verbose:
                    print(f"[{t:5.1f} s] both arms up -> following")
            prev_state = follower.state
            cmd = follower.update(t, odom.pose, scan, None if seen is None else seen[0])
            base.set_command(np.array(cmd), follower.state)
            dbg = follower.debug
            if verbose and follower.state != prev_state:
                print(f"[{t:5.1f} s] {prev_state} -> {follower.state}")
            if dbg.plan_ms:
                stats["plan_ms"].append(dbg.plan_ms)
            stats["estops"] += dbg.estop

            if mjv is not None:
                if not mjv.is_running():
                    quit_ = True
                draw_in_viewer(mjv, follower, t)
                mjv.sync()
                if not panel_q.full():                   # camera, depth and map in their own windows
                    cam_p, dep_p = camera_panels(color, depth, mask, follower.debug, seen)
                    panel_q.put([("robot camera", cam_p), ("depth", dep_p),
                                 ("robot map", draw_map(follower, t, odom.pose))])
                lag = t / speed - (time.time() - wall0)
                if lag > 0:
                    time.sleep(lag)
            if rec is not None:
                cam_p, dep_p = camera_panels(color, depth, mask, follower.debug, seen, size=(640, 360))
                side = np.vstack([cam_p, dep_p, draw_map(follower, t, odom.pose, size=360, panel=(640, 360))])
            if show or writer:
                frame = compose(color, depth, mask, follower, t, odom.pose, cmd, chase, chase_cam, d, base, seen, stats)
                if writer:
                    writer.write(frame)
                if show:
                    cv2.imshow("Mini-SPOT person following", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        quit_ = True
                    lag = t / speed - (time.time() - wall0)
                    if lag > 0:
                        time.sleep(lag)

        if rec is not None and step % 2 == 0 and side is not None:
            rec.write(record_frame(hd, hd_cam, d, base, follower, t, cmd, side, scenario))
        obs, _, term, _, info = env.step(act(obs))
        odom.update(base.control_dt, *info["vel"])
        step += 1

        # ground truth for the results
        x, y = d.qpos[base.root_qpos:base.root_qpos + 2]
        clear = min(o.distance(x, y) for o in obstacle_shapes)
        stats["min_clear"] = min(stats["min_clear"], clear)
        if robot_contacts(m, d, obs_geoms, robot_geoms):
            stats["contact_steps"] += 1
        p, _, _, present = person.state(t)
        if follower.state == FOLLOWING and present:
            stats["dists"].append(float(np.hypot(p[0] - x, p[1] - y)))
        if term:
            stats["fell"] = True
            if verbose:
                print(f"[{t:5.1f} s] robot fell")
            break

    x, y = d.qpos[base.root_qpos:base.root_qpos + 2]
    p, _, _, present = person.state(d.time - t0_sim)
    final_dist = float(np.hypot(p[0] - x, p[1] - y)) if present else None
    if writer:
        writer.release()
    if rec is not None:
        rec.release()
        hd.close()
    if mjv is not None:
        panel_q.put(None)
        panel_proc.join(timeout=3)
        mjv.close()
    if chase:
        chase.close()
    cam.renderer.close()
    env.close()
    if show:
        cv2.destroyAllWindows()

    vanish = "vanish_after_end" in sc
    ok = (not stats["fell"]) and stats["contact_steps"] == 0 and (
        follower.state == IDLE if vanish else (final_dist is not None and final_dist < 2.0))
    dists = np.array(stats["dists"]) if stats["dists"] else np.array([np.nan])
    return dict(scenario=scenario, drift=drift, ok=ok, fell=stats["fell"],
                contacts=stats["contact_steps"], min_clear=stats["min_clear"],
                mean_dist=float(np.nanmean(dists)), min_dist=float(np.nanmin(dists)),
                final_dist=final_dist, final_state=follower.state, estops=stats["estops"],
                plan_ms=float(np.mean(stats["plan_ms"])) if stats["plan_ms"] else 0.0,
                plan_ms_max=float(np.max(stats["plan_ms"])) if stats["plan_ms"] else 0.0,
                sim_s=d.time - t0_sim)


def draw_in_viewer(mjv, follower, t):
    mjv.user_scn.ngeom = 0
    draw_overlay(mjv.user_scn, follower, t)


def draw_overlay(scn, follower, t):
    """Planned path (green), where the robot thinks the person is (purple) and the no-go
    obstacles it has mapped (small red marks), drawn into the 3D scene. Map coordinates are the
    odometry frame, which starts at the robot's start pose (= the world frame without drift)."""
    dbg, g = follower.debug, follower.grid

    def add(kind, size, pos, rgba, frm=None, to=None):
        if scn.ngeom >= scn.maxgeom:
            return
        geom = scn.geoms[scn.ngeom]
        if frm is not None:
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, size, frm, to)
        else:
            mujoco.mjv_initGeom(geom, kind, size, pos, np.eye(3).ravel(), rgba)
        scn.ngeom += 1

    occ = np.argwhere(g.occupied(t))
    for ij in occ[::2][:600]:
        x, y = g.to_world(ij)
        add(mujoco.mjtGeom.mjGEOM_BOX, np.array([g.res / 2, g.res / 2, 0.005]), np.array([x, y, 0.005]),
            np.array([1.0, 0.2, 0.2, 0.6], np.float32))
    if dbg.path is not None:
        for a, b in zip(dbg.path[:-1], dbg.path[1:]):
            add(None, 0.015, None, np.array([0.2, 1.0, 0.2, 1.0], np.float32),
                np.array([a[0], a[1], 0.02]), np.array([b[0], b[1], 0.02]))
    if dbg.person is not None:
        add(mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.25, 0.25, 0.01]),
            np.array([dbg.person[0], dbg.person[1], 0.01]),
            np.array([1.0, 0.3, 1.0, 0.7 if dbg.person_visible else 0.3], np.float32))


def record_frame(hd, hd_cam, d, base, follower, t, cmd, side, scenario):
    """One 1920x1080 frame: big 3D follow view (path drawn in) | camera, depth, map."""
    yaw = math.degrees(yaw_of(d.qpos[base.root_qpos + 3:base.root_qpos + 7]))
    diff = (yaw - hd_cam.azimuth + 180) % 360 - 180
    hd_cam.azimuth += 0.05 * diff                                 # swing smoothly behind the robot
    hd.update_scene(d, camera=hd_cam)
    draw_overlay(hd.scene, follower, t)
    view = hd.render()[:, :, ::-1].copy()
    dbg = follower.debug
    put(view, f"Mini-SPOT person following  |  scenario: {scenario}", 34, scale=0.9)
    put(view, f"t = {t:5.1f} s", 70, scale=0.8)
    put(view, f"state: {dbg.state.upper()}", 104, STATE_COLOR[dbg.state], scale=0.8)
    if dbg.distance is not None and dbg.state != IDLE:
        put(view, f"distance to person: {dbg.distance:.2f} m", 138, scale=0.8)
    put(view, f"command: vx {cmd[0]:+.2f} m/s   vy {cmd[1]:+.2f} m/s   wz {cmd[2]:+.2f} rad/s", 172, scale=0.8)
    if dbg.estop:
        put(view, "EMERGENCY STOP", 206, (60, 60, 255), scale=0.8)
    put(view, "green: planned path   purple: person (as the robot sees it)   red: mapped obstacles",
        1060, (220, 220, 220), scale=0.6)
    return np.hstack([view, side])


def camera_panels(color, depth, mask, dbg, seen, size=PANEL):
    """What the robot's camera sees (with the person's box + distance) and the depth image."""
    rgb = color[:, :, ::-1].copy()
    if mask.any():
        ys, xs = np.nonzero(mask)
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        cv2.rectangle(rgb, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0) if dbg.state != IDLE else (0, 140, 255), 2)
        if seen is not None:
            put(rgb, f"{seen[1]:.2f} m", max(int(y1) - 4, 12), x=int(x1), scale=0.45)
    cam_panel = fit(rgb, size)
    put(cam_panel, "robot camera (virtual D435i)", 18)
    put(cam_panel, f"state: {dbg.state.upper()}", 40, STATE_COLOR[dbg.state])
    dep = np.clip(depth / 4.0, 0, 1)
    dep_img = cv2.applyColorMap((255 - dep * 255).astype(np.uint8), cv2.COLORMAP_JET)
    dep_img[depth == 0] = 0
    dep_panel = fit(dep_img, size)
    put(dep_panel, "depth (red = near, blue = 4 m+, black = none)", 18)
    return cam_panel, dep_panel


def _panel_window_process(queue):
    """Separate process with its own OpenCV windows (the MuJoCo viewer owns this process's
    main thread on macOS, so the 2D windows can't live here)."""
    import cv2 as cv
    placed = set()
    while True:
        item = queue.get()
        if item is None:
            break
        for k, (name, img) in enumerate(item):
            cv.imshow(name, img)
            if name not in placed:
                cv.moveWindow(name, 20 + 500 * k, 40)
                placed.add(name)
        cv.waitKey(1)
    cv.destroyAllWindows()


def compose(color, depth, mask, follower, t, pose, cmd, chase, chase_cam, d, base, seen, stats):
    dbg = follower.debug
    # follow camera behind the robot
    yaw = yaw_of(d.qpos[base.root_qpos + 3:base.root_qpos + 7])
    chase_cam.azimuth = math.degrees(yaw)                 # look the way the robot faces
    chase.update_scene(d, camera=chase_cam)
    view = fit(chase.render()[:, :, ::-1])
    put(view, f"t = {t:5.1f} s", 18)
    put(view, f"state: {dbg.state.upper()}", 40, STATE_COLOR[dbg.state])
    if dbg.distance is not None and dbg.state != IDLE:
        put(view, f"distance to person: {dbg.distance:.2f} m", 62)
    put(view, f"command: vx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  wz {cmd[2]:+.2f}", 84)
    if dbg.estop:
        put(view, "EMERGENCY STOP", 106, (60, 60, 255))
    if stats["contact_steps"]:
        put(view, f"bumped an obstacle ({stats['contact_steps']} steps)", 128, (60, 60, 255))
    cam_panel, dep_panel = camera_panels(color, depth, mask, dbg, seen)
    top = np.hstack([view, cam_panel])
    bottom = np.hstack([dep_panel, draw_map(follower, t, pose)])
    return np.vstack([top, bottom])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="full")
    ap.add_argument("--drift", action="store_true", help="odometry: 8 %% distance error + 0.01 rad/s gyro drift")
    ap.add_argument("--method", choices=("astar", "dijkstra"), default="astar")
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--viewer", action="store_true",
                    help="real MuJoCo viewer with the path drawn in 3D (macOS: start with mjpython)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed of the live window")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--plain", action="store_true", help="plain paper gait instead of the trained policy")
    ap.add_argument("--record", default=None, metavar="FILE.mp4",
                    help="record an HD video (3D view + camera, depth, map), real-time speed, no window")
    ap.add_argument("--all", action="store_true", help="run every scenario with and without drift (headless)")
    args = ap.parse_args()

    if args.all:
        rows = []
        for drift in (False, True):
            for name in SCENARIOS:
                r = run(name, drift, show=False, video=None, method=args.method, model_path=args.model,
                        plain=args.plain, verbose=False)
                rows.append(r)
                print_row(r, header=len(rows) == 1)
        print(f"\n{sum(r['ok'] for r in rows)}/{len(rows)} passed")
        return

    video = None if args.no_video else ROOT / "logs" / f"follow_{args.scenario}{'_drift' if args.drift else ''}.mp4"
    print(f"scenario '{args.scenario}': {SCENARIOS[args.scenario]['desc']}")
    if args.record:
        video = None
    r = run(args.scenario, args.drift, show=not (args.headless or args.record), video=video, method=args.method,
            model_path=args.model, plain=args.plain, speed=args.speed, viewer=args.viewer, record=args.record)
    print_row(r, header=True)
    if video or args.record:
        print(f"video: {args.record or video}")


def print_row(r, header=False):
    if header:
        print(f"{'scenario':>9} {'drift':>5} | {'result':>6} | {'fell':>4} {'bumps':>5} {'closest':>7} | "
              f"{'dist mean':>9} {'min':>5} {'end':>5} | {'end state':>9} {'e-stops':>7} | {'plan ms':>11}")
    end = "-" if r["final_dist"] is None else f"{r['final_dist']:.2f}"
    print(f"{r['scenario']:>9} {'yes' if r['drift'] else 'no':>5} | {'PASS' if r['ok'] else 'FAIL':>6} | "
          f"{'yes' if r['fell'] else 'no':>4} {r['contacts']:>5} {r['min_clear']:>6.2f}m | "
          f"{r['mean_dist']:>8.2f}m {r['min_dist']:>5.2f} {end:>5} | {r['final_state']:>9} {r['estops']:>7} | "
          f"{r['plan_ms']:>5.1f} / {r['plan_ms_max']:>4.0f}")


if __name__ == "__main__":
    main()
