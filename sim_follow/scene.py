"""Builds the MuJoCo scene: Mini-SPOT with a D435i camera on its nose, a room with obstacles and a
doorway, and a person (mocap bodies, so the script moves them; they don't push the robot).

The robot file (assets/mini_spot.xml) is not changed: a copy with the camera added is written to a
temporary folder together with the scene.
"""
import os
import re
import tempfile
from dataclasses import dataclass

import numpy as np

ASSETS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets"))

# camera on the robot (also used by sim_camera.py to build the matching CameraModel)
CAM_POS = (0.17, 0.0, 0.05)      # m, in the trunk frame: front edge of the body, slightly above
CAM_TILT_DEG = 10.0              # tilted down
CAM_VFOV_DEG = 58.0              # D435i depth: 87 x 58 deg (with a 16:9 image -> ~89 deg wide)


@dataclass
class Box:
    x: float
    y: float
    hx: float                    # half sizes
    hy: float
    height: float
    rgba: str = "0.55 0.45 0.35 1"

    def distance(self, px, py):
        dx = max(abs(px - self.x) - self.hx, 0.0)
        dy = max(abs(py - self.y) - self.hy, 0.0)
        return float(np.hypot(dx, dy))


@dataclass
class Post:
    x: float
    y: float
    r: float
    height: float
    rgba: str = "0.35 0.45 0.55 1"

    def distance(self, px, py):
        return max(float(np.hypot(px - self.x, py - self.y)) - self.r, 0.0)


WALL = "0.75 0.75 0.72 1"
ROOM_X, ROOM_Y = (-2.0, 11.0), (-4.0, 4.0)
DOOR_X, DOOR_Y, DOOR_W = 6.5, 1.0, 1.0           # doorway in the inner wall: centre y, width


def obstacles():
    """Everything the robot can bump into (also used to measure clearance)."""
    t = 0.05
    (x0, x1), (y0, y1) = ROOM_X, ROOM_Y
    walls = [Box((x0 + x1) / 2, y0 - t, (x1 - x0) / 2 + t, t, 1.0, WALL),
             Box((x0 + x1) / 2, y1 + t, (x1 - x0) / 2 + t, t, 1.0, WALL),
             Box(x0 - t, 0.0, t, (y1 - y0) / 2, 1.0, WALL),
             Box(x1 + t, 0.0, t, (y1 - y0) / 2, 1.0, WALL)]
    d0, d1 = DOOR_Y - DOOR_W / 2, DOOR_Y + DOOR_W / 2           # inner wall with a doorway
    walls += [Box(DOOR_X, (y0 + d0) / 2, t, (d0 - y0) / 2, 1.0, WALL),
              Box(DOOR_X, (d1 + y1) / 2, t, (y1 - d1) / 2, 1.0, WALL)]
    stuff = [Box(3.2, 0.25, 0.25, 0.35, 0.5),                    # box in the middle of the way
             Box(1.0, -2.6, 0.4, 0.3, 0.6),                      # clutter
             Box(4.6, 2.6, 0.5, 0.4, 0.7),
             Box(8.4, -2.2, 0.4, 0.4, 0.6),
             Post(8.6, 0.6, 0.15, 0.9),
             Post(9.4, 2.3, 0.15, 0.9),
             Post(2.4, 2.0, 0.12, 0.9)]
    return walls + stuff


def _obstacle_xml(obs):
    out = []
    for k, o in enumerate(obs):
        if isinstance(o, Box):
            out.append(f'<geom name="obs{k}" type="box" pos="{o.x} {o.y} {o.height / 2}" '
                       f'size="{o.hx} {o.hy} {o.height / 2}" rgba="{o.rgba}"/>')
        else:
            out.append(f'<geom name="obs{k}" type="cylinder" pos="{o.x} {o.y} {o.height / 2}" '
                       f'size="{o.r} {o.height / 2}" rgba="{o.rgba}"/>')
    return "\n    ".join(out)


PERSON_XML = """
    <body name="person" mocap="true" pos="1.6 0 0">
      <geom name="person_lleg" type="capsule" fromto="0 0.09 0.06 0 0.09 0.86" size="0.07" rgba="0.15 0.2 0.35 1" contype="0" conaffinity="0"/>
      <geom name="person_rleg" type="capsule" fromto="0 -0.09 0.06 0 -0.09 0.86" size="0.07" rgba="0.15 0.2 0.35 1" contype="0" conaffinity="0"/>
      <geom name="person_body" type="capsule" fromto="0 0 0.95 0 0 1.38" size="0.17" rgba="0.75 0.2 0.2 1" contype="0" conaffinity="0"/>
      <geom name="person_head" type="sphere" pos="0 0 1.62" size="0.11" rgba="0.85 0.68 0.55 1" contype="0" conaffinity="0"/>
    </body>
    <body name="person_larm" mocap="true" pos="1.6 0.24 1.45">
      <geom name="person_larm" type="capsule" fromto="0 0 0 0 0 -0.6" size="0.05" rgba="0.75 0.2 0.2 1" contype="0" conaffinity="0"/>
    </body>
    <body name="person_rarm" mocap="true" pos="1.6 -0.24 1.45">
      <geom name="person_rarm" type="capsule" fromto="0 0 0 0 0 -0.6" size="0.05" rgba="0.75 0.2 0.2 1" contype="0" conaffinity="0"/>
    </body>
"""


def build_scene():
    """Writes the scene to a temporary folder, returns the path of the scene XML."""
    robot = open(os.path.join(ASSETS, "mini_spot.xml")).read()
    t = np.radians(CAM_TILT_DEG)
    cam = (f'<camera name="d435i" pos="{CAM_POS[0]} {CAM_POS[1]} {CAM_POS[2]}" '
           f'xyaxes="0 -1 0 {np.sin(t):.6f} 0 {np.cos(t):.6f}" fovy="{CAM_VFOV_DEG}"/>')
    robot, n = re.subn(r'(<site name="imu_site"[^>]*/>)', r'\1\n      ' + cam, robot, count=1)
    assert n == 1, "could not find imu_site in mini_spot.xml to attach the camera"

    scene = f"""<mujoco model="mini-spot person following">
  <include file="mini_spot_cam.xml"/>
  <visual>
    <global offwidth="1920" offheight="1080" azimuth="120" elevation="-25"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.32 0.34 0.36"
      rgb2="0.26 0.28 0.3" markrgb="0.6 0.6 0.6" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="2 2" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="4 0 6" dir="0 0 -1" directional="true" diffuse="0.6 0.6 0.6"/>
    <light pos="0 0 4" dir="0.3 0.2 -1" diffuse="0.3 0.3 0.3"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
    {_obstacle_xml(obstacles())}
    {PERSON_XML}
  </worldbody>
</mujoco>
"""
    folder = tempfile.mkdtemp(prefix="minispot_follow_")
    os.symlink(os.path.join(ASSETS, "CAD_Files"), os.path.join(folder, "CAD_Files"))   # robot meshes
    with open(os.path.join(folder, "mini_spot_cam.xml"), "w") as f:
        f.write(robot)
    path = os.path.join(folder, "scene_follow.xml")
    with open(path, "w") as f:
        f.write(scene)
    return path
