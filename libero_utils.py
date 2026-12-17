"""Shared helpers for running Dream2Flow on LIBERO (runs in the LIBERO env).

Frame conventions
-----------------
* Dream2Flow's planner works in the URDF root frame of the Panda (``panda_link0``).
  We therefore express *everything* we hand to Dream2Flow (camera extrinsics,
  flow, initial joints) in LIBERO's ``robot0_link0`` frame, not the MuJoCo world.
* Camera extrinsics are camera-to-base, OpenCV axes (x right, y down, z forward),
  which is what ``dream2flow.flow.geometry.depth_to_world_points`` expects.
* Depth is metric (meters), shape (H, W); invalid pixels are 0.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.env_wrapper import ControlEnv

GRIP_SITE = "gripper0_grip_site"
BASE_BODY = "robot0_link0"

# Video generators (Veo) and Dream2Flow's depth extractors work at 1280x720.
DEFAULT_W, DEFAULT_H = 1280, 720


# --------------------------------------------------------------------------- env
@dataclass
class TaskHandle:
    suite_name: str
    task_id: int
    language: str
    bddl_file: str
    init_states: np.ndarray


def get_task(suite_name: str, task_id: int) -> TaskHandle:
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    # Load directly with weights_only=False: LIBERO's own loader breaks on torch>=2.6.
    init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    init_states = torch.load(init_path, weights_only=False)
    return TaskHandle(suite_name, task_id, task.language, bddl, np.asarray(init_states))


def make_env(task: TaskHandle):
    """LIBERO env WITHOUT its own offscreen renderer.

    All images come from HiResRenderer (one mujoco.Renderer). LIBERO's own renderer would be a
    second GPU context in the same process; on some cluster nodes two EGL contexts deadlock in
    the driver. Set D2F_LIBERO_OFFSCREEN=1 to get the old behaviour (LIBERO renderer on).
    """
    if os.environ.get("D2F_LIBERO_OFFSCREEN") == "1":
        env = OffScreenRenderEnv(bddl_file_name=task.bddl_file, camera_heights=128, camera_widths=128)
    else:
        env = ControlEnv(bddl_file_name=task.bddl_file, has_renderer=False, has_offscreen_renderer=False,
                         use_camera_obs=False)
    env.seed(0)
    env.reset()
    return env


def mj(env):
    """Raw mujoco (model, data)."""
    return env.sim.model._model, env.sim.data._data


def settle(env, n: int = 10):
    """Same 'wait for objects to drop' steps LIBERO evaluation uses."""
    for _ in range(n):
        env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))


# ----------------------------------------------------------------------- frames
def body_pose(env, body: str) -> np.ndarray:
    m, d = mj(env)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    T = np.eye(4)
    T[:3, :3] = d.xmat[bid].reshape(3, 3)
    T[:3, 3] = d.xpos[bid]
    return T


def site_pose(env, site: str = GRIP_SITE) -> np.ndarray:
    m, d = mj(env)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
    T = np.eye(4)
    T[:3, :3] = d.site_xmat[sid].reshape(3, 3)
    T[:3, 3] = d.site_xpos[sid]
    return T


def world_T_base(env) -> np.ndarray:
    return body_pose(env, BASE_BODY)


def camera_calibration(env, camera: str, width: int, height: int):
    """Returns (K 3x3, base_T_cam 4x4 OpenCV convention)."""
    m, d = mj(env)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cid < 0:
        raise ValueError(f"camera {camera!r} not in model")
    fovy = np.deg2rad(m.cam_fovy[cid])
    f = 0.5 * height / np.tan(0.5 * fovy)
    K = np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])
    world_T_cam = np.eye(4)
    # MuJoCo cameras look down -z with y up; flip y,z to get OpenCV axes.
    world_T_cam[:3, :3] = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    world_T_cam[:3, 3] = d.cam_xpos[cid]
    base_T_cam = np.linalg.inv(world_T_base(env)) @ world_T_cam
    return K, base_T_cam


def look_at_camera(env, camera: str, pos, lookat, fovy: float | None = None):
    """Move an existing camera to world position `pos`, pointing at world point `lookat`.

    Changes the loaded model in memory only (LIBERO's files are untouched). Call it after
    make_env() and before rendering or reading the calibration; every script that renders the
    same scene must apply the same override (they do it via libero_meta.json["camera_override"]).
    """
    m, d = mj(env)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cid < 0:
        raise ValueError(f"camera {camera!r} not in model")
    pos, lookat = np.asarray(pos, float), np.asarray(lookat, float)
    f = lookat - pos
    f /= np.linalg.norm(f)
    z = -f                                    # MuJoCo cameras look down their -z axis
    up = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R_world = np.stack([x, y, z], 1)
    # express relative to the camera's parent body
    pid = m.cam_bodyid[cid]
    R_parent, p_parent = d.xmat[pid].reshape(3, 3), d.xpos[pid]
    R_local = R_parent.T @ R_world
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R_local.flatten())
    m.cam_pos[cid] = R_parent.T @ (pos - p_parent)
    m.cam_quat[cid] = quat
    if fovy is not None:
        m.cam_fovy[cid] = fovy
    mujoco.mj_forward(m, d)


def apply_camera_override(env, meta: dict):
    """Re-apply a custom camera saved by export_scene.py (no-op if none)."""
    ov = meta.get("camera_override")
    if ov:
        look_at_camera(env, meta["camera"], ov["pos"], ov["lookat"], ov.get("fovy"))


class HiResRenderer:
    """RGB / metric depth / segmentation at arbitrary resolution, upright."""

    def __init__(self, env, width: int = DEFAULT_W, height: int = DEFAULT_H):
        m, _ = mj(env)
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, height)
        self.env = env
        self.r = mujoco.Renderer(m, height=height, width=width)

    def _render(self, camera, mode):
        _, d = mj(self.env)
        self.r.disable_depth_rendering()
        self.r.disable_segmentation_rendering()
        if mode == "depth":
            self.r.enable_depth_rendering()
        self.r.update_scene(d, camera=camera)
        if mode == "seg":
            return self._read_seg()
        return self.r.render()

    def _read_seg(self):
        """Segmentation of the current scene as (H, W, 2) = (object id, object type), -1 = background.

        Same as mujoco.Renderer's segmentation mode, but robust to the anti-aliased (multisampled) offscreen
        buffer some GPUs/drivers use: blended edge pixels decode to ids that belong to no geom, which makes
        mujoco's own lookup raise IndexError (seen on LIBERO-Spatial scenes); those pixels become background."""
        r = self.r
        sc = r._scene
        flags = sc.flags.copy()
        sc.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
        sc.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True
        try:
            if r._gl_context:
                r._gl_context.make_current()
            img = np.empty((r.height, r.width, 3), np.uint8)
            mujoco.mjr_render(r._rect, sc, r._mjr_context)
            mujoco.mjr_readPixels(img, None, r._rect, r._mjr_context)
        finally:
            np.copyto(sc.flags, flags)
        img = np.flipud(img).astype(np.uint32)          # readPixels is bottom-up; Renderer.render flips too
        segimage = img[..., 0] + img[..., 1] * 256 + img[..., 2] * 65536
        n = sc.ngeom
        lut = np.full((max(n + 1, int(segimage.max()) + 1), 2), -1, np.int32)
        for g in sc.geoms[:n]:
            if g.segid != -1:
                lut[g.segid + 1] = (g.objid, g.objtype)
        return lut[segimage]

    def rgb(self, camera):
        return self._render(camera, "rgb").copy()

    def depth(self, camera, max_depth: float = 10.0):
        dep = self._render(camera, "depth").astype(np.float32)
        dep[(dep <= 0) | (dep > max_depth)] = 0.0
        return dep

    def object_mask(self, camera, obj_name: str):
        geoms = object_geom_ids(self.env, obj_name)
        seg = self._render(camera, "seg")
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        return is_geom & np.isin(seg[..., 0], geoms)

    def object_visibility(self, camera, obj_name: str):
        """(visible px, px it would cover with nothing in front of it, does it touch the image border)."""
        geoms = object_geom_ids(self.env, obj_name)
        visible = int(self.object_mask(camera, obj_name).sum())
        _, d = mj(self.env)
        self.r.disable_depth_rendering()
        self.r.disable_segmentation_rendering()
        self.r.update_scene(d, camera=camera)
        sc = self.r.scene
        gid = int(mujoco.mjtObj.mjOBJ_GEOM)
        for i in range(sc.ngeom):                     # move everything but the object out of the way
            g = sc.geoms[i]
            if not (g.objtype == gid and g.objid in geoms):
                g.pos[:] = (0.0, 0.0, -1000.0)
        seg = self._read_seg()
        full = (seg[..., 1] == gid) & np.isin(seg[..., 0], geoms)
        border = bool(full[0].any() or full[-1].any() or full[:, 0].any() or full[:, -1].any())
        return visible, int(full.sum()), border

    def robot_mask(self, camera):
        """Pixels showing the robot (arm, gripper, mount)."""
        seg = self._render(camera, "seg")
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        return is_geom & np.isin(seg[..., 0], robot_geom_ids(self.env))

    def close(self):
        self.r.close()


# ---------------------------------------------------------------------- objects
def robot_geom_ids(env) -> np.ndarray:
    m, _ = mj(env)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in m.geom_bodyid]
    return np.array([g for g, n in enumerate(names) if n.startswith(("robot0_", "gripper0_", "mount0_"))], int)


def object_root_body(env, obj_name: str) -> int:
    return env.env.obj_body_id[obj_name]


def object_geom_ids(env, obj_name: str) -> np.ndarray:
    m, _ = mj(env)
    root = object_root_body(env, obj_name)
    return np.where(m.body_rootid[m.geom_bodyid] == root)[0]


def object_aabb_world(env, obj_name: str):
    """World-frame AABB (lo, hi) over all geoms of an object."""
    m, d = mj(env)
    pts = []
    for g in object_geom_ids(env, obj_name):
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        corners = c + h * np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        pts.append(corners @ R.T + p)
    pts = np.concatenate(pts)
    return pts.min(0), pts.max(0)


def object_positions_base(env) -> dict:
    T_bw = np.linalg.inv(world_T_base(env))
    out = {}
    for name in list(env.env.objects_dict) + list(env.env.fixtures_dict):
        if name not in env.env.obj_body_id:
            continue
        p = env.env.sim.data.body_xpos[env.env.obj_body_id[name]]
        out[name] = (T_bw[:3, :3] @ p + T_bw[:3, 3]).tolist()
    return out


def prompt_from_name(obj_name: str) -> str:
    """'alphabet_soup_1' -> 'alphabet soup'."""
    parts = obj_name.split("_")
    if parts[-1].isdigit():
        parts = parts[:-1]
    return " ".join(parts)


# --------------------------------------------------------------------- control
def rot_to_axisangle(R: np.ndarray) -> np.ndarray:
    cos = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    ang = np.arccos(cos)
    if ang < 1e-6:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(axis)
    if n < 1e-9:  # ang ~ pi
        w, V = np.linalg.eigh(R)
        axis = V[:, np.argmax(w)]
        n = 1.0
    return axis / n * ang


def osc_action(env, target_T_world: np.ndarray, gripper: float,
               pos_scale: float = 0.05, rot_scale: float = 0.5) -> np.ndarray:
    """One OSC_POSE delta action steering the grip site to a world-frame pose.

    robosuite 1.4 OSC_POSE: action in [-1,1] maps to +/-0.05 m and +/-0.5 rad,
    orientation deltas are left-multiplied in the world frame.
    """
    cur = site_pose(env)
    dp = (target_T_world[:3, 3] - cur[:3, 3]) / pos_scale
    dr = rot_to_axisangle(target_T_world[:3, :3] @ cur[:3, :3].T) / rot_scale
    a = np.zeros(7)
    a[:3] = np.clip(dp, -1, 1)
    a[3:6] = np.clip(dr, -1, 1)
    a[6] = gripper
    return a


def move_to(env, target_T_world, gripper, max_steps=80, tol=0.005, on_step=None):
    for _ in range(max_steps):
        env.step(osc_action(env, target_T_world, gripper))
        if on_step:
            on_step()
        if np.linalg.norm(site_pose(env)[:3, 3] - target_T_world[:3, 3]) < tol:
            break


def grasp_motion(env, obj: str, grasp_depth: float = 0.03, yaw_deg: float = 0.0,
                 offset_xy=(0.0, 0.0), on_step=None):
    """Scripted top-down grasp: approach above, descend, close. Object is NOT lifted.

    Returns the grasp pose function pose(z) and grasp height, for callers that probe.
    Shared by export_scene.py (to find a grasp) and execute_plan.py (to record it).
    """
    lo, hi = object_aabb_world(env, obj)
    center = (lo + hi) / 2
    center[:2] += np.asarray(offset_xy, dtype=np.float64)
    height = hi[2] - lo[2]
    grasp_z = hi[2] - min(grasp_depth, 0.5 * height)

    R = site_pose(env)[:3, :3]
    if yaw_deg:
        c, s = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R

    def pose(z):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [center[0], center[1], z]
        return T

    move_to(env, pose(hi[2] + 0.10), gripper=-1, max_steps=150, tol=0.01, on_step=on_step)
    move_to(env, pose(grasp_z), gripper=-1, max_steps=100, tol=0.004, on_step=on_step)
    for _ in range(25):
        env.step(osc_action(env, pose(grasp_z), gripper=1))
        if on_step:
            on_step()
    return pose, grasp_z


def robot_joints(env):
    """(7 arm joints, finger opening for URDF panda_finger_joint1 in [0, 0.04])."""
    robot = env.env.robots[0]
    q = env.sim.data.qpos
    arm = np.asarray(q[robot._ref_joint_pos_indexes], dtype=np.float64)
    fingers = np.asarray(q[robot._ref_gripper_joint_pos_indexes], dtype=np.float64)
    finger = float(np.clip(np.abs(fingers).mean(), 0.0, 0.04))
    return arm, finger


def get_state(env) -> np.ndarray:
    return env.sim.get_state().flatten()


def set_state(env, state: np.ndarray):
    env.set_init_state(state)
