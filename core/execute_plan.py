"""Execute a Dream2Flow plan in LIBERO (run in the LIBERO env).

Restores the post-grasp state written by export_scene.py, then makes the gripper
follow the planned end-effector trajectory with LIBERO's default OSC_POSE
controller, gripper closed. Optionally releases at the end, then reports
LIBERO's task success.

The plan's ee_trajectory is panda_hand_tcp in the robot-base frame. We replay
its motion *relative to the first waypoint* (X_k X_0^-1), applied to the sim
grip site. Relative motion does not depend on which hand-fixed point is tracked,
so the small TCP vs grip-site offset (and their 90 deg yaw difference) cancels.

Example:
  python execute_plan.py --scene-dir ../Dream2Flow/data/libero_object_t0 --video rollout.mp4

Round-trip test video (arm starts at home, can unoccluded in frame 0):
  python execute_plan.py --scene-dir $S --record-approach --video rgb.mp4 --video-size 1280x720 --save-gt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from scipy.spatial.transform import Rotation

import libero_utils as U


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene-dir", required=True)
    p.add_argument("--plan", default="trajectory_optimization_plan.pt")
    p.add_argument("--steps-per-waypoint", type=int, default=3)
    p.add_argument("--settle-steps", type=int, default=30, help="extra steps on the final waypoint")
    p.add_argument("--no-release", action="store_true", help="keep the gripper closed at the end")
    p.add_argument("--target-object", default="",
                   help="also report whether the object ends ON this object (e.g. plate_1), independent of the "
                        "LIBERO task check - for runs that move a different object than the task names")
    p.add_argument("--lower-before-release", type=float, default=0.0, metavar="M",
                   help="before opening the gripper, move straight down up to M meters (e.g. 0.05), stopping "
                        "early when the held object touches something (basket floor, table) or the arm stalls")
    p.add_argument("--video", help="write an mp4 of the rollout (path relative to scene dir)")
    p.add_argument("--video-camera", default=None, help="default: the scene's camera")
    p.add_argument("--video-size", default="640x360")
    p.add_argument("--save-states", default="",
                   help="save the sim state of every video frame to this .npy (in the scene dir); "
                        "screen_views.py re-renders them from other cameras")
    p.add_argument("--save-gt", action="store_true",
                   help="with --video: also save, for every video frame, the true depth (gt_depth_frames.pt), "
                        "object mask (gt_object_masks.npz) and object pose (gt_object_poses.npy, robot base frame), "
                        "for debug_depth.py")
    p.add_argument("--record-approach", action="store_true",
                   help="start from the pre-grasp scene (init_state.npy) and also perform + record the "
                        "approach and grasp, so frame 0 matches camera_rgb.png / initial_depth.pt")
    return p.parse_args()


def pose7_to_T(p):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(p[3:]).as_matrix()  # xyzw
    T[:3, 3] = p[:3]
    return T


def object_touching_scene(env, obj_name: str) -> str | None:
    """Name of a non-robot geom the held object is in contact with, or None."""
    m, d = U.mj(env)
    obj_geoms = set(U.object_geom_ids(env, obj_name).tolist())
    for i in range(d.ncon):
        g1, g2 = d.contact[i].geom1, d.contact[i].geom2
        if (g1 in obj_geoms) == (g2 in obj_geoms):
            continue
        other = g2 if g1 in obj_geoms else g1
        body = U.mujoco.mj_id2name(m, U.mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[other]) or ""
        if body.startswith(("robot0_", "gripper0_")):
            continue
        return body
    return None


def object_on_target(env, obj_name: str, target: str) -> dict:
    """Does the (released) object rest on the target? contact with the target's geoms and above its centre."""
    m, d = U.mj(env)
    og = set(U.object_geom_ids(env, obj_name).tolist())
    tg = set(U.object_geom_ids(env, target).tolist())
    contact = any((d.contact[i].geom1 in og and d.contact[i].geom2 in tg) or
                  (d.contact[i].geom2 in og and d.contact[i].geom1 in tg) for i in range(d.ncon))
    po = env.sim.data.body_xpos[U.object_root_body(env, obj_name)]
    pt = env.sim.data.body_xpos[U.object_root_body(env, target)]
    dxy = float(np.linalg.norm(po[:2] - pt[:2]))
    return {"target": target, "on_target": bool(contact and po[2] >= pt[2] - 0.005),
            "contact": bool(contact), "xy_dist_m": dxy}


def lower_until_contact(env, obj_name: str, max_m: float, grab=None, grab_every: int = 3,
                        step_m: float = 0.004, max_steps: int = 200) -> dict:
    """Move the grip site straight down (orientation held, gripper closed) until the held object touches
    something that is not the robot, the arm stalls, or max_m is used up."""
    start = U.site_pose(env)
    target = start.copy()
    z_goal = start[2, 3] - max_m
    reason, stall, last_z = "full distance", 0, start[2, 3]
    for k in range(max_steps):
        hit = object_touching_scene(env, obj_name)
        if hit is not None and k > 0:
            reason = f"object touched {hit}"
            break
        target[2, 3] = max(z_goal, U.site_pose(env)[2, 3] - step_m)
        env.step(U.osc_action(env, target, gripper=1.0))
        if grab and k % grab_every == 0:
            grab()
        z = U.site_pose(env)[2, 3]
        stall = stall + 1 if last_z - z < 0.0005 else 0
        last_z = z
        if z <= z_goal + 0.002:
            break
        if stall >= 8:
            reason = "arm stopped descending"
            break
    else:
        reason = "step limit"
    # brief settle so the object rests before the fingers open
    hold = U.site_pose(env)
    for _ in range(5):
        env.step(U.osc_action(env, hold, gripper=1.0))
    return {"requested_m": max_m, "lowered_m": float(start[2, 3] - U.site_pose(env)[2, 3]), "stop_reason": reason}


def main():
    a = parse_args()
    scene = Path(a.scene_dir).expanduser().resolve()
    meta = json.loads((scene / "libero_meta.json").read_text())
    plan = torch.load(scene / a.plan, map_location="cpu", weights_only=False)
    ee = plan["ee_trajectory"].numpy().astype(np.float64)  # (T, 7) base frame, xyzw

    task = U.get_task(meta["suite"], meta["task_id"])
    env = U.make_env(task)
    U.apply_camera_override(env, meta)

    frames, rend = [], None
    if a.video:
        w, h = map(int, a.video_size.split("x"))
        rend = U.HiResRenderer(env, w, h)
        cam = a.video_camera or meta["camera"]
    gt_depth, gt_masks, gt_poses = [], [], []
    obj_root = U.object_root_body(env, meta["object"])

    states = []

    def grab_frame():
        frames.append(rend.rgb(cam))
        if a.save_states:
            states.append(U.get_state(env))
        if a.save_gt:
            gt_depth.append(rend.depth(cam).astype(np.float16))
            gt_masks.append(rend.object_mask(cam, meta["object"]))
            T = np.eye(4)
            T[:3, :3] = env.sim.data.body_xmat[obj_root].reshape(3, 3)
            T[:3, 3] = env.sim.data.body_xpos[obj_root]
            gt_poses.append(np.linalg.inv(U.world_T_base(env)) @ T)

    if a.save_gt and not a.video:
        raise SystemExit("--save-gt needs --video (ground truth is saved per video frame)")
    grab = grab_frame if rend else None

    if a.record_approach:
        # Same scripted grasp export_scene.py found, replayed from the pre-grasp scene.
        U.set_state(env, np.load(scene / "init_state.npy"))
        if grab:
            grab()  # frame 0 == camera_rgb.png
        counter = {"n": 0}

        def on_step():
            counter["n"] += 1
            if grab and counter["n"] % a.steps_per_waypoint == 0:
                grab()

        U.grasp_motion(env, meta["object"], meta.get("grasp_depth", 0.03),
                       meta.get("grasp_yaw_deg", 0.0), meta.get("grasp_offset_xy", [0.0, 0.0]), on_step=on_step)
        approach_frames = len(frames)
        drift = np.linalg.norm(U.site_pose(env)[:3, 3] - np.array(meta["grasp_site_T_world"])[:3, 3])
        print(f"approach + grasp recorded: {approach_frames} frames "
              f"(grip site {drift*100:.1f} cm from the exported grasp)")
    else:
        U.set_state(env, np.load(scene / "grasp_state.npy"))
        approach_frames = 0

    world_T_base = U.world_T_base(env)
    base_T_world = np.linalg.inv(world_T_base)
    site0 = U.site_pose(env)
    X0_inv = np.linalg.inv(pose7_to_T(ee[0]))
    targets = [world_T_base @ (pose7_to_T(p) @ X0_inv) @ base_T_world @ site0 for p in ee]

    obj_body = U.object_root_body(env, meta["object"])
    track_err = []
    for k, T in enumerate(targets):
        n = a.steps_per_waypoint + (a.settle_steps if k == len(targets) - 1 else 0)
        for _ in range(n):
            env.step(U.osc_action(env, T, gripper=1.0))
        if grab:
            grab()
        track_err.append(np.linalg.norm(U.site_pose(env)[:3, 3] - T[:3, 3]))
    lower_info = {"requested_m": a.lower_before_release, "lowered_m": 0.0, "stop_reason": "not requested"}
    if a.lower_before_release > 0 and not a.no_release:
        lower_info = lower_until_contact(env, meta["object"], a.lower_before_release, grab, a.steps_per_waypoint)
        print(f"lowered {lower_info['lowered_m']*100:.1f} cm before release ({lower_info['stop_reason']})")
    obj_before_release = (base_T_world @ np.r_[env.sim.data.body_xpos[obj_body], 1])[:3]

    if not a.no_release:
        hold = U.site_pose(env)
        for i in range(40):
            env.step(U.osc_action(env, hold, gripper=-1.0))
            if grab and i % a.steps_per_waypoint == 0:
                grab()
        up = hold.copy()
        up[2, 3] += 0.08
        for i in range(30):
            env.step(U.osc_action(env, up, gripper=-1.0))
            if grab and i % a.steps_per_waypoint == 0:
                grab()

    success = bool(env.check_success())
    target_info = object_on_target(env, meta["object"], a.target_object) if a.target_object else None
    if target_info:
        print(f"object on {a.target_object}: {target_info['on_target']} "
              f"(contact {target_info['contact']}, {100 * target_info['xy_dist_m']:.1f} cm from its centre)")
    obj_final = (base_T_world @ np.r_[env.sim.data.body_xpos[obj_body], 1])[:3]
    result = {
        "success": success,
        "waypoints": len(targets),
        "approach_frames": approach_frames,
        "mean_tracking_error_m": float(np.mean(track_err)),
        "max_tracking_error_m": float(np.max(track_err)),
        "object_before_release_base": obj_before_release.tolist(),
        "lower_before_release": lower_info,
        "object_final_base": obj_final.tolist(),
        "target_check": target_info,
    }
    (scene / "libero_rollout.json").write_text(json.dumps(result, indent=2))

    if a.save_states and states:
        np.save(scene / a.save_states, np.stack(states))
        print(f"saved {len(states)} sim states -> {scene / a.save_states}")
    if a.save_gt and frames:
        torch.save(torch.from_numpy(np.stack(gt_depth)), scene / "gt_depth_frames.pt")
        np.savez_compressed(scene / "gt_object_masks.npz", masks=np.stack(gt_masks))
        np.save(scene / "gt_object_poses.npy", np.stack(gt_poses))
        (scene / "gt_info.json").write_text(json.dumps({
            "video": a.video, "frames": len(frames), "camera": cam, "video_size": a.video_size,
            "object": meta["object"], "record_approach": bool(a.record_approach)}, indent=2))
        print(f"ground truth saved for {len(frames)} frames (gt_depth_frames.pt, gt_object_masks.npz, gt_object_poses.npy)")
    if frames:
        out = scene / a.video
        imageio.mimwrite(out, frames, fps=20, quality=8, macro_block_size=1)
        print(f"video: {out}")
    print(f"LIBERO success: {success}")
    print(f"tracking error: mean {result['mean_tracking_error_m']*100:.1f} cm, "
          f"max {result['max_tracking_error_m']*100:.1f} cm over {len(targets)} waypoints")
    print(f"object final (base frame): {np.round(obj_final, 3).tolist()}")
    if rend:
        rend.close()
    env.close()


if __name__ == "__main__":
    main()
