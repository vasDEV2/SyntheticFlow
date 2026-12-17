"""Record a real LIBERO rollout as an "oracle" video for testing Dream2Flow (LIBERO env).

Replays: start scene -> scripted grasp -> an existing plan -> release, rendering the
scene camera at 1280x720 the whole time. The result is a new scene directory that
looks exactly like one where a video model produced rgb.mp4, so you can run the
normal create_3d_flow -> plan_and_visualize_flow -> execute_plan.py chain on it.
Because the motion really happened in the simulator, it also stores ground truth:

  rgb.mp4                 1280x720 video of the rollout (frame 0 = camera_rgb.png)
  depth_frames_gt.pt      true metric depth for every video frame (T, H, W)
  gt_object_poses_base.npy  true object pose per video frame, robot-base frame (T, 4, 4)
  oracle_info.json        what was recorded, final LIBERO success of the rollout
  + all scene files copied from --scene-dir (start image, depth, calibration, grasp...)

The source plan can come from anywhere; the easy choice is the synthetic test plan:
  make_test_flow.py -> plan_and_visualize_flow  (in the source scene)

Example:
  python make_oracle_video.py --scene-dir $S --out ${S}_oracle
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from scipy.spatial.transform import Rotation

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "core"))
import libero_utils as U

COPY_FILES = [
    "camera_rgb.png", "initial_depth.pt", "camera_calibration_info.json", "scene_data.yaml",
    "libero_meta.json", "init_state.npy", "grasp_state.npy", "object_mask.png", "initial_joints.txt",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene-dir", required=True, help="exported scene that already has a plan")
    p.add_argument("--plan", default="trajectory_optimization_plan.pt")
    p.add_argument("--out", required=True, help="new scene directory for the oracle video")
    p.add_argument("--steps-per-waypoint", type=int, default=3)
    p.add_argument("--max-frames", type=int, default=192, help="video length (Veo 8 s @ 24 fps = 192)")
    p.add_argument("--fps", type=int, default=24)
    return p.parse_args()


def pose7_to_T(p):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(p[3:]).as_matrix()
    T[:3, 3] = p[:3]
    return T


def main():
    a = parse_args()
    src = Path(a.scene_dir).expanduser().resolve()
    out = Path(a.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    for f in COPY_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, out / f)

    meta = json.loads((src / "libero_meta.json").read_text())
    plan = torch.load(src / a.plan, map_location="cpu", weights_only=False)
    ee = plan["ee_trajectory"].numpy().astype(np.float64)

    task = U.get_task(meta["suite"], meta["task_id"])
    env = U.make_env(task)
    rend = U.HiResRenderer(env, meta["width"], meta["height"])
    cam, obj = meta["camera"], meta["object"]
    obj_body = U.object_root_body(env, obj)

    U.set_state(env, np.load(src / "init_state.npy"))
    base_T_world = np.linalg.inv(U.world_T_base(env))

    # every sim step is a candidate frame; we keep (rgb, depth, object pose) per step
    rgbs, depths, poses = [], [], []

    def obj_pose_base():
        T = np.eye(4)
        T[:3, :3] = env.sim.data.body_xmat[obj_body].reshape(3, 3)
        T[:3, 3] = env.sim.data.body_xpos[obj_body]
        return base_T_world @ T

    def record():
        rgbs.append(rend.rgb(cam))
        depths.append(rend.depth(cam))
        poses.append(obj_pose_base())

    def step(action):
        env.step(action)
        record()

    record()  # frame 0 == the exported start image
    first_frame_diff = float(np.abs(rgbs[0].astype(int) - imageio.imread(src / "camera_rgb.png").astype(int)).mean())

    # ---- scripted grasp (same recipe/parameters export_scene.py found) ----
    yaw = meta.get("grasp_yaw_deg", 0.0)
    off = np.array(meta.get("grasp_offset_xy", [0.0, 0.0]))
    lo, hi = U.object_aabb_world(env, obj)
    center = (lo + hi) / 2
    center[:2] += off
    grasp_z = hi[2] - min(0.03, 0.5 * (hi[2] - lo[2]))
    R = U.site_pose(env)[:3, :3]
    if yaw:
        c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R

    def pose(z):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [center[0], center[1], z]
        return T

    for target, grip, n, tol in [(pose(hi[2] + 0.10), -1, 150, 0.01), (pose(grasp_z), -1, 100, 0.004)]:
        for _ in range(n):
            step(U.osc_action(env, target, grip))
            if np.linalg.norm(U.site_pose(env)[:3, 3] - target[:3, 3]) < tol:
                break
    for _ in range(25):
        step(U.osc_action(env, pose(grasp_z), 1))

    # ---- execute the plan relative to the current grip (same as execute_plan.py) ----
    world_T_base = np.linalg.inv(base_T_world)
    site0 = U.site_pose(env)
    X0_inv = np.linalg.inv(pose7_to_T(ee[0]))
    for k, p in enumerate(ee):
        T = world_T_base @ (pose7_to_T(p) @ X0_inv) @ base_T_world @ site0
        for _ in range(a.steps_per_waypoint + (30 if k == len(ee) - 1 else 0)):
            step(U.osc_action(env, T, 1.0))

    # ---- release and back off ----
    hold = U.site_pose(env)
    for _ in range(40):
        step(U.osc_action(env, hold, -1.0))
    up = hold.copy()
    up[2, 3] += 0.08
    for _ in range(30):
        step(U.osc_action(env, up, -1.0))
    success = bool(env.check_success())

    # ---- keep max_frames evenly spaced frames (always including frame 0 and the last) ----
    keep = np.linspace(0, len(rgbs) - 1, min(a.max_frames, len(rgbs))).round().astype(int)
    imageio.mimwrite(out / "rgb.mp4", [rgbs[i] for i in keep], fps=a.fps, quality=9, macro_block_size=1)
    torch.save(torch.from_numpy(np.stack([depths[i] for i in keep])), out / "depth_frames_gt.pt")
    np.save(out / "gt_object_poses_base.npy", np.stack([poses[i] for i in keep]))
    for stale in ["depth_frames.pt", "tracks_2d.pt", "object_flow_result.pt", "trajectory_optimization_plan.pt"]:
        (out / stale).unlink(missing_ok=True)

    info = {
        "source_scene": str(src), "source_plan": a.plan, "sim_steps": len(rgbs),
        "video_frames": int(len(keep)), "fps": a.fps, "rollout_success": success,
        "first_frame_mean_abs_diff": first_frame_diff,
        "object_start_base": poses[0][:3, 3].tolist(), "object_end_base": poses[-1][:3, 3].tolist(),
    }
    (out / "oracle_info.json").write_text(json.dumps(info, indent=2))
    print(f"oracle scene: {out}")
    print(f"  rollout success (LIBERO): {success}")
    print(f"  {len(rgbs)} sim steps -> {len(keep)} video frames @ {a.fps} fps")
    print(f"  frame 0 vs camera_rgb.png mean abs diff: {first_frame_diff:.2f} (should be ~0)")
    d = poses[-1][:3, 3] - poses[0][:3, 3]
    print(f"  object moved dx={d[0]:+.3f} dy={d[1]:+.3f} dz={d[2]:+.3f} m")
    rend.close()
    env.close()


if __name__ == "__main__":
    main()
