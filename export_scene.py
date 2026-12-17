"""Export a LIBERO task as a Dream2Flow scene directory (run in the LIBERO env).

Writes everything dream2flow.scripts.create_3d_flow / plan_and_visualize_flow read:

  camera_rgb.png               start image (1280x720 by default, matches Veo output)
  initial_depth.pt             metric depth, (H, W) float32
  camera_calibration_info.json {camera: {intrinsics 3x3, extrinsics 4x4 cam->robot base}}
  scene_data.yaml              instruction + object_name (GroundingDINO prompt)
  initial_joints.txt           8 joints (7 arm + finger) at the grasp, for the planner
                               (also written as robot_start_joints in scene_data.yaml)

plus LIBERO-side files used by execute_plan.py:

  libero_meta.json             suite/task/init, object, camera, base pose, sanity checks
  init_state.npy               MuJoCo state matching camera_rgb.png
  grasp_state.npy              MuJoCo state after the scripted grasp (plan starts here)
  object_mask.png              ground-truth object mask (debugging / test flow)
  robot_mask.png               robot pixels in camera_rgb.png (PnP occlusion check ignores them)

Optional --demo-hdf5: replay a LIBERO demo and also write rgb.mp4 + depth_frames.pt,
so you can run create_3d_flow in "local file" + "playback" mode with no video model
and no GPU depth model (oracle sanity check).

Example:
  python export_scene.py --suite libero_object --task-id 0 --out ../Dream2Flow/data/libero_object_t0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import yaml

import libero_utils as U


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", default="libero_object",
                   help="libero_spatial | libero_object | libero_goal | libero_10 | libero_90")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--init-idx", type=int, default=0, help="which of the 50 fixed init states")
    p.add_argument("--out", help="scene directory to create (required unless --list-cameras)")
    p.add_argument("--camera", default="agentview",
                   help="agentview | frontview | sideview | birdview | galleryview | robot0_robotview "
                        "(not robot0_eye_in_hand: Dream2Flow needs a fixed camera)")
    p.add_argument("--camera-pos", help="custom camera position x,y,z (world frame, m); moves --camera. Use --camera-pos=... if a value starts with -")
    p.add_argument("--camera-lookat", help="point the custom camera looks at x,y,z (world frame, m). Use --camera-lookat=... if a value starts with -")
    p.add_argument("--camera-fovy", type=float, help="custom vertical field of view (deg)")
    p.add_argument("--list-cameras", action="store_true", help="print camera names/positions and exit")
    p.add_argument("--width", type=int, default=U.DEFAULT_W)
    p.add_argument("--height", type=int, default=U.DEFAULT_H)
    p.add_argument("--object", help="LIBERO object to move (default: first obj_of_interest)")
    p.add_argument("--object-prompt", help="GroundingDINO text (default: derived from --object)")
    p.add_argument("--instruction", help="override the LIBERO language instruction (video prompt)")
    p.add_argument("--grasp-depth", type=float, default=0.03,
                   help="how far below the object's top to close the fingers (m)")
    p.add_argument("--grasp-yaw", type=float, default=None, help="force gripper yaw (deg); default: auto-search")
    p.add_argument("--grasp-offset", help="force grasp point offset 'dx,dy' (m, world) from object center")
    p.add_argument("--no-grasp", action="store_true", help="skip scripted grasp")
    p.add_argument("--demo-hdf5", help="LIBERO demo file to replay into rgb.mp4 + depth_frames.pt")
    p.add_argument("--demo-idx", type=int, default=0)
    p.add_argument("--demo-max-frames", type=int, default=200)
    return p.parse_args()


def scripted_grasp(env, obj: str, grasp_depth: float, yaw_deg: float, offset_xy=(0.0, 0.0)) -> dict:
    """Top-down grasp (U.grasp_motion), then a 5 cm lift probe, then restore the grasp state."""
    pose, grasp_z = U.grasp_motion(env, obj, grasp_depth, yaw_deg, offset_xy)
    grasp_state = U.get_state(env)
    _, finger = U.robot_joints(env)

    # Probe: lift 5 cm, see whether the object follows, then restore.
    z0 = env.sim.data.body_xpos[U.object_root_body(env, obj)][2]
    U.move_to(env, pose(grasp_z + 0.05), gripper=1, max_steps=40)
    lifted = float(env.sim.data.body_xpos[U.object_root_body(env, obj)][2] - z0)
    U.set_state(env, grasp_state)

    return {
        "grasp_state": grasp_state,
        "finger_opening": finger,
        "probe_lift_m": lifted,
        "grasp_ok": bool(lifted > 0.03 and finger > 0.002),
        "yaw_deg": yaw_deg,
        "offset_xy": [float(v) for v in offset_xy],
    }


def grasp_candidates(env, obj, a):
    """Explicit user choice, else center then rim points (for bowls/plates), each at 2 yaws."""
    if a.grasp_yaw is not None or a.grasp_offset is not None:
        off = [float(v) for v in a.grasp_offset.split(",")] if a.grasp_offset else [0.0, 0.0]
        return [(a.grasp_yaw or 0.0, off)]
    lo, hi = U.object_aabb_world(env, obj)
    rx, ry = np.maximum((hi[:2] - lo[:2]) / 2 - 0.015, 0.0)
    offsets = [(0, 0), (-rx, 0), (rx, 0), (0, -ry), (0, ry)]
    return [(yaw, off) for off in offsets for yaw in (0.0, 90.0)]


def find_grasp(env, obj, a, init_state):
    best = None
    for yaw, off in grasp_candidates(env, obj, a):
        U.set_state(env, init_state)
        g = scripted_grasp(env, obj, a.grasp_depth, yaw, off)
        print(f"  grasp try yaw={yaw:>4.0f} offset=({off[0]:+.3f},{off[1]:+.3f}) -> lift {g['probe_lift_m']*100:.1f} cm")
        if best is None or g["probe_lift_m"] > best["probe_lift_m"]:
            best = g
        if g["grasp_ok"]:
            break
    U.set_state(env, best["grasp_state"])
    return best


def check_unprojection(depth, mask, K, base_T_cam, obj_center_base) -> float:
    ys, xs = np.nonzero(mask & (depth > 0))
    if len(xs) == 0:
        return float("nan")
    z = depth[ys, xs]
    pc = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], 1)
    pb = pc @ base_T_cam[:3, :3].T + base_T_cam[:3, 3]
    return float(np.linalg.norm(pb.mean(0)[:2] - obj_center_base[:2]))  # xy (surface vs center in z)


def replay_demo(env, rend, path, idx, cam, max_frames):
    import h5py

    with h5py.File(path, "r") as f:
        states = f[f"data/demo_{idx}/states"][()]
    keep = np.linspace(0, len(states) - 1, min(max_frames, len(states))).round().astype(int)
    frames, depths = [], []
    for i in keep:
        U.set_state(env, states[i])
        frames.append(rend.rgb(cam))
        depths.append(rend.depth(cam))
    U.set_state(env, states[0])
    return states[0], np.stack(frames), np.stack(depths)


def main():
    a = parse_args()
    if not a.out and not a.list_cameras:
        raise SystemExit("--out is required")
    out = Path(a.out or ".").expanduser().resolve()
    if not a.list_cameras:
        out.mkdir(parents=True, exist_ok=True)

    task = U.get_task(a.suite, a.task_id)
    env = U.make_env(task)
    if a.list_cameras:
        m, d = U.mj(env)
        U.mujoco.mj_forward(m, d)
        print("cameras (world position):")
        for i in range(m.ncam):
            print(f"  {U.mujoco.mj_id2name(m, U.mujoco.mjtObj.mjOBJ_CAMERA, i):22s} {np.round(d.cam_xpos[i], 2).tolist()}")
        print("objects (world position):")
        for name in env.env.objects_dict:
            print(f"  {name:22s} {np.round(env.sim.data.body_xpos[env.env.obj_body_id[name]], 2).tolist()}")
        return
    if a.camera == "robot0_eye_in_hand":
        raise SystemExit("robot0_eye_in_hand moves with the arm; Dream2Flow needs a fixed camera.")
    camera_override = None
    if a.camera_pos or a.camera_lookat or a.camera_fovy:
        if not (a.camera_pos and a.camera_lookat):
            raise SystemExit("--camera-pos and --camera-lookat go together")
        camera_override = {"pos": [float(v) for v in a.camera_pos.split(",")],
                           "lookat": [float(v) for v in a.camera_lookat.split(",")],
                           "fovy": a.camera_fovy}
        U.apply_camera_override(env, {"camera": a.camera, "camera_override": camera_override})
    rend = U.HiResRenderer(env, a.width, a.height)
    obj = a.object or env.env.obj_of_interest[0]
    if obj not in env.env.objects_dict:
        raise SystemExit(f"--object {obj!r} not movable here; choose from {list(env.env.objects_dict)}")
    prompt = a.object_prompt or U.prompt_from_name(obj)
    instruction = a.instruction or task.language

    if a.demo_hdf5:
        init_state, frames, depths = replay_demo(env, rend, a.demo_hdf5, a.demo_idx, a.camera, a.demo_max_frames)
        imageio.mimwrite(out / "rgb.mp4", frames, fps=24, quality=9, macro_block_size=1)
        torch.save(torch.from_numpy(depths), out / "depth_frames.pt")
        print(f"demo replay: {len(frames)} frames -> rgb.mp4, depth_frames.pt")
    else:
        U.set_state(env, task.init_states[a.init_idx])
        U.settle(env)
        init_state = U.get_state(env)

    rgb = rend.rgb(a.camera)
    depth = rend.depth(a.camera)
    mask = rend.object_mask(a.camera, obj)
    K, base_T_cam = U.camera_calibration(env, a.camera, a.width, a.height)

    imageio.imwrite(out / "camera_rgb.png", rgb)
    imageio.imwrite(out / "object_mask.png", (mask * 255).astype(np.uint8))
    imageio.imwrite(out / "robot_mask.png", (rend.robot_mask(a.camera) * 255).astype(np.uint8))
    torch.save(torch.from_numpy(depth), out / "initial_depth.pt")
    (out / "camera_calibration_info.json").write_text(json.dumps(
        {a.camera: {"intrinsics": K.tolist(), "extrinsics": base_T_cam.tolist()}}, indent=2))
    np.save(out / "init_state.npy", init_state)
    scene_data = {"instruction": instruction, "object_name": prompt}
    # Other objects in the scene, for contrastive prompting (D2F_DISTRACTORS).
    distractors = []
    for name in env.env.objects_dict:
        ph = U.prompt_from_name(name)
        if name != obj and ph != prompt and ph not in distractors:
            distractors.append(ph)
    (out / "distractors.txt").write_text(". ".join(distractors) + ".\n")

    objs_base = U.object_positions_base(env)
    unproj_err = check_unprojection(depth, mask, K, base_T_cam, np.array(objs_base[obj]))

    meta = {
        "suite": a.suite, "task_id": a.task_id, "init_idx": a.init_idx,
        "demo_hdf5": a.demo_hdf5, "demo_idx": a.demo_idx if a.demo_hdf5 else None,
        "language": task.language, "instruction": instruction,
        "object": obj, "object_prompt": prompt, "camera": a.camera, "camera_override": camera_override,
        "width": a.width, "height": a.height,
        "world_T_base": U.world_T_base(env).tolist(),
        "objects_base_frame": objs_base,
        "mask_pixels": int(mask.sum()),
        "unprojection_xy_error_m": unproj_err,
    }

    if not a.no_grasp:
        g = find_grasp(env, obj, a, init_state)
        np.save(out / "grasp_state.npy", g["grasp_state"])
        arm, finger = U.robot_joints(env)
        (out / "initial_joints.txt").write_text(",".join(f"{v:.6f}" for v in [*arm, finger]) + "\n")
        # plan_and_visualize_flow only reads initial_joints.txt if no default exists, and it always
        # builds one -- robot_start_joints in scene_data.yaml is what it actually honors.
        scene_data["robot_start_joints"] = [round(float(v), 6) for v in [*arm, finger]]
        meta.update(grasp_ok=g["grasp_ok"], probe_lift_m=g["probe_lift_m"], finger_opening=g["finger_opening"],
                    grasp_yaw_deg=g["yaw_deg"], grasp_offset_xy=g["offset_xy"], grasp_depth=a.grasp_depth,
                    grasp_site_T_world=U.site_pose(env).tolist())
    (out / "scene_data.yaml").write_text(yaml.safe_dump(scene_data, sort_keys=False))
    (out / "libero_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\nScene written to {out}")
    print(f"  task        : [{a.suite} #{a.task_id}] {task.language}")
    print(f"  camera      : {a.camera}" + (f"  (custom: pos {camera_override['pos']} -> {camera_override['lookat']})" if camera_override else ""))
    print(f"  object      : {obj}  (prompt: '{prompt}', {meta['mask_pixels']} mask px)")
    print(f"  distractors : {'. '.join(distractors)}  (distractors.txt)")
    print(f"  unprojection: object mask centroid vs body xy = {unproj_err*100:.1f} cm")
    if not a.no_grasp:
        print(f"  grasp       : {'OK' if meta['grasp_ok'] else 'FAILED'} (probe lift {meta['probe_lift_m']*100:.1f} cm)")
        if not meta["grasp_ok"]:
            print("    -> try --grasp-depth, --grasp-offset dx,dy / --grasp-yaw, or another --init-idx")
    rend.close()
    env.close()


if __name__ == "__main__":
    main()
