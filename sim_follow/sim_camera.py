"""Virtual RealSense D435i: renders color, depth [m] and the person's pixel mask from the camera on
the robot's nose (see scene.py), plus a camera model for follow/ that matches it exactly.

Option A: the person mask comes straight from MuJoCo (which pixels show the person's geoms),
standing in for the YOLO detector. Depth gets D435i-like noise (grows with distance squared) and
nothing beyond max_range, like the real camera.
"""
import mujoco
import numpy as np

from follow import CameraModel

from .scene import CAM_POS, CAM_TILT_DEG, CAM_VFOV_DEG


class SimD435i:
    def __init__(self, model, width=424, height=240, noise=True, max_range=6.0, seed=0):
        self.model = model
        self.renderer = mujoco.Renderer(model, height, width)
        self.cam = CameraModel.from_fov(width, height, CAM_VFOV_DEG, CAM_POS, CAM_TILT_DEG)
        self.noise = noise
        self.max_range = max_range
        self.rng = np.random.default_rng(seed)
        self.person_geoms = np.array([g for g in range(model.ngeom)
                                      if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
                                      .startswith("person")])

    def capture(self, data):
        """Returns color (HxWx3 RGB uint8), depth (HxW float32 metres, 0 = no reading),
        person mask (HxW bool)."""
        r = self.renderer
        r.update_scene(data, camera="d435i")
        color = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(data, camera="d435i")
        depth = r.render().astype(np.float32)
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(data, camera="d435i")
        seg = r.render()
        r.disable_segmentation_rendering()
        mask = (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(seg[:, :, 0], self.person_geoms)
        if self.noise:
            depth = depth + self.rng.normal(0.0, 1.0, depth.shape).astype(np.float32) * 0.004 * depth ** 2
        depth[(depth > self.max_range) | (depth < 0.1)] = 0.0
        return color, depth, mask
