"""Generated vs true trajectory, for a LIBERO test video recorded with --save-gt (Dream2Flow env).

Truth: where the object really was in every video frame (gt_object_poses.npy, written by
       `execute_plan.py --record-approach --save-gt`).
Generated: where the object would be if it moved rigidly with Dream2Flow's planned gripper
       (trajectory_optimization_plan.pt), mapped onto the same video frames.
Also drawn: the raw 3D flow centroid (what the planner was asked to follow).

Writes trajectory_compare.png (x, y, z over time, top-down path, error over time) and
trajectory_compare.json; prints a summary.

Example:
  python compare_trajectories.py --scene-dir $S
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation


def T7(p):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(p[3:]).as_matrix()
    T[:3, 3] = p[:3]
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--plan", default="trajectory_optimization_plan.pt")
    ap.add_argument("--flow", default="object_flow_result.pt")
    a = ap.parse_args()
    S = Path(a.scene_dir).expanduser().resolve()

    if not (S / "gt_object_poses.npy").exists():
        raise SystemExit("gt_object_poses.npy not found: record the video with "
                         "`execute_plan.py --record-approach --video rgb.mp4 --video-size 1280x720 --save-gt`")
    poses = np.load(S / "gt_object_poses.npy")                    # (F, 4, 4) object pose per video frame, base frame
    F = len(poses)
    ee = torch.load(S / a.plan, map_location="cpu", weights_only=False)["ee_trajectory"].numpy().astype(np.float64)
    flow = torch.load(S / a.flow, map_location="cpu", weights_only=False)["flow"]
    P, V = flow.position.numpy().astype(np.float64), flow.valid_mask.numpy().astype(bool)
    T = len(P)
    n = len(ee)
    step = max(1, T // 50)                                          # the planner's own subsampling rule
    if len(range(0, T, step)) != n:
        step = next((s for s in range(1, T + 1) if len(range(0, T, s)) == n), None)
    if step is None:
        raise SystemExit(f"plan has {n} steps but the flow has {T} frames: the plan was made from a different "
                         f"flow. Re-run the planner on the current {a.flow}.")
    frames = np.arange(0, T, step)[:n]
    if T != F:
        print(f"note: flow has {T} frames, ground truth {F}; comparing the first {min(T, F)}")
    keep = frames < F
    frames, ee = frames[keep], ee[keep]

    # truth: object position (body origin) and orientation per video frame
    true_pos = poses[:, :3, 3]
    # generated: object pose = (planned gripper motion since step 0) applied to the true start pose
    X0_inv = np.linalg.inv(T7(ee[0]))
    gen = np.stack([T7(p) @ X0_inv @ poses[0] for p in ee])
    gen_pos = gen[:, :3, 3]
    true_at = true_pos[frames]
    start = true_pos[0]

    flow_c = np.array([P[t][V[t]].mean(0) if V[t].any() else np.full(3, np.nan) for t in range(min(T, F))])
    flow_c = flow_c - flow_c[0] + start                            # same reference point as the truth

    err = np.linalg.norm(gen_pos - true_at, axis=1)
    rot_err = np.array([np.degrees(Rotation.from_matrix(g[:3, :3] @ poses[f][:3, :3].T).magnitude())
                        for g, f in zip(gen, frames)])
    true_lift = (true_pos[:, 2] - start[2])
    gen_lift = (gen_pos[:, 2] - start[2])
    true_travel = np.linalg.norm(true_pos[:, :2] - start[:2], axis=1)
    gen_travel = np.linalg.norm(gen_pos[:, :2] - start[:2], axis=1)

    summary = {
        "frames_compared": int(len(frames)),
        "position_error_cm": {"median": float(np.median(err) * 100), "mean": float(err.mean() * 100),
                              "max": float(err.max() * 100), "final": float(err[-1] * 100)},
        "orientation_error_deg": {"median": float(np.median(rot_err)), "max": float(rot_err.max())},
        "max_lift_cm": {"true": float(true_lift.max() * 100), "generated": float(gen_lift.max() * 100)},
        "final_horizontal_travel_cm": {"true": float(true_travel[frames[-1]] * 100), "generated": float(gen_travel[-1] * 100)},
        "final_position_true_cm": ((true_at[-1] - start) * 100).round(1).tolist(),
        "final_position_generated_cm": ((gen_pos[-1] - start) * 100).round(1).tolist(),
    }
    rj = S / "libero_rollout.json"
    if rj.exists():
        r = json.loads(rj.read_text())
        summary["executed_in_libero"] = {"success": r["success"],
                                         "object_before_release_cm": ((np.array(r["object_before_release_base"]) - start) * 100).round(1).tolist()}
    (S / "trajectory_compare.json").write_text(json.dumps({
        "summary": summary,
        "per_step": [{"video_frame": int(f), "true_cm": ((t - start) * 100).round(2).tolist(),
                      "generated_cm": ((g - start) * 100).round(2).tolist(), "error_cm": round(float(e) * 100, 2)}
                     for f, t, g, e in zip(frames, true_at, gen_pos, err)]}, indent=2))

    # ---- plot
    fig = plt.figure(figsize=(16, 9))
    names = ["x (forward)", "y (left)", "z (height)"]
    for i in range(3):
        ax = fig.add_subplot(2, 3, i + 1)
        ax.plot(np.arange(F), (true_pos[:, i] - start[i]) * 100, "k", lw=2.5, label="true")
        ax.plot(frames, (gen_pos[:, i] - start[i]) * 100, "tab:red", lw=1.8, label="generated (plan)")
        ax.plot(np.arange(len(flow_c)), (flow_c[:, i] - start[i]) * 100, "tab:blue", lw=1, ls="--", label="3D flow centroid")
        ax.set_title(f"object {names[i]} relative to start (cm)")
        ax.set_xlabel("video frame")
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend()
    ax = fig.add_subplot(2, 3, 4)
    ax.plot((true_pos[:, 0] - start[0]) * 100, (true_pos[:, 1] - start[1]) * 100, "k", lw=2.5, label="true")
    ax.plot((gen_pos[:, 0] - start[0]) * 100, (gen_pos[:, 1] - start[1]) * 100, "tab:red", lw=1.8, label="generated")
    ax.plot((flow_c[:, 0] - start[0]) * 100, (flow_c[:, 1] - start[1]) * 100, "tab:blue", lw=1, ls="--", label="flow")
    ax.plot(0, 0, "ko", ms=8)
    ax.plot((true_at[-1, 0] - start[0]) * 100, (true_at[-1, 1] - start[1]) * 100, "ks", ms=9, mfc="none")
    ax.plot((gen_pos[-1, 0] - start[0]) * 100, (gen_pos[-1, 1] - start[1]) * 100, "s", color="tab:red", ms=9, mfc="none")
    ax.set_title("top-down path (cm); circle = start, squares = end")
    ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)"); ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=0.3)
    ax = fig.add_subplot(2, 3, 5)
    ax.plot((true_travel) * 100, true_lift * 100, "k", lw=2.5, label="true")
    ax.plot(gen_travel * 100, gen_lift * 100, "tab:red", lw=1.8, label="generated")
    ax.set_title("side view: height vs horizontal distance (cm)")
    ax.set_xlabel("horizontal distance from start (cm)"); ax.set_ylabel("height (cm)"); ax.grid(alpha=0.3)
    ax = fig.add_subplot(2, 3, 6)
    ax.plot(frames, err * 100, "tab:red", label="position error (cm)")
    ax.plot(frames, rot_err, "tab:purple", label="orientation error (deg)")
    ax.set_title("generated vs true, over time"); ax.set_xlabel("video frame"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(S / "trajectory_compare.png", dpi=100)

    s = summary
    print(f"compared {s['frames_compared']} plan steps against the true object motion")
    print(f"position error:   median {s['position_error_cm']['median']:.1f} cm, max {s['position_error_cm']['max']:.1f} cm, "
          f"final {s['position_error_cm']['final']:.1f} cm")
    print(f"orientation err:  median {s['orientation_error_deg']['median']:.1f} deg, max {s['orientation_error_deg']['max']:.1f} deg")
    print(f"max lift:         true {s['max_lift_cm']['true']:.1f} cm, generated {s['max_lift_cm']['generated']:.1f} cm")
    print(f"final travel:     true {s['final_horizontal_travel_cm']['true']:.1f} cm, generated {s['final_horizontal_travel_cm']['generated']:.1f} cm")
    print(f"final position:   true {s['final_position_true_cm']} cm, generated {s['final_position_generated_cm']} cm (from start)")
    if "executed_in_libero" in s:
        e = s["executed_in_libero"]
        print(f"executed:         object before release {e['object_before_release_cm']} cm, LIBERO success {e['success']}")
    print(f"wrote {S / 'trajectory_compare.png'}\nwrote {S / 'trajectory_compare.json'}")


if __name__ == "__main__":
    main()
