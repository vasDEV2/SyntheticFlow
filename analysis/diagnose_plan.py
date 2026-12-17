"""Where is the motion lost: flow, plan, or execution? (Dream2Flow env)

Prints, over time:
  valid%        share of flow points Dream2Flow trusts at that timestep
  flow z/xy     the object's centroid according to the 3D flow (valid points only)
  stuck%        valid points that have moved < 3 cm from where they started
                (high while the centroid has moved = points stuck on the table / background)
  plan z/xy     where the object would be if it moved rigidly with the PLANNED gripper
  plan err      mean distance between those planned points and the flow points
Then, if libero_rollout.json exists, where the object actually ended up.

Also writes diagnose_plan.png (height and horizontal travel over time).

Example:
  python diagnose_plan.py --scene-dir $S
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


def T_from_pose7(p):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(p[3:]).as_matrix()
    T[:3, 3] = p[:3]
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--flow", default="object_flow_result.pt")
    ap.add_argument("--plan", default="trajectory_optimization_plan.pt")
    ap.add_argument("--rows", type=int, default=14)
    a = ap.parse_args()
    scene = Path(a.scene_dir).expanduser().resolve()

    fr = torch.load(scene / a.flow, map_location="cpu", weights_only=False)["flow"]
    P = fr.position.numpy().astype(np.float64)          # (T, N, 3)
    V = fr.valid_mask.numpy().astype(bool)              # (T, N)
    T, N, _ = P.shape

    plan = torch.load(scene / a.plan, map_location="cpu", weights_only=False)
    ee = plan["ee_trajectory"].numpy().astype(np.float64)
    n = len(ee)
    step = next(s for s in range(1, T + 1) if len(range(0, T, s)) == n)   # planner's subsampling
    idx = np.arange(0, T, step)[:n]

    # where the planner thinks the object is: particles rigidly attached to the planned gripper
    X0_inv = np.linalg.inv(T_from_pose7(ee[0]))
    local = (X0_inv[:3, :3] @ P[0].T).T + X0_inv[:3, 3]
    planned = np.stack([(T_from_pose7(p)[:3, :3] @ local.T).T + T_from_pose7(p)[:3, 3] for p in ee])  # (n, N, 3)

    def centroid(pts, m):
        return pts[m].mean(0) if m.any() else np.full(3, np.nan)

    flow_c = np.array([centroid(P[t], V[t]) for t in idx])
    plan_c = np.array([centroid(planned[k], V[t]) for k, t in enumerate(idx)])
    start = flow_c[0]
    moved = np.linalg.norm(P - P[0], axis=-1)                               # (T, N)
    stuck = np.array([(moved[t][V[t]] < 0.03).mean() * 100 if V[t].any() else np.nan for t in idx])
    valid = V[idx].mean(1) * 100
    err = np.array([np.linalg.norm(planned[k] - P[t], axis=-1)[V[t]].mean() if V[t].any() else np.nan
                    for k, t in enumerate(idx)])

    print(f"flow: {T} frames x {N} points; plan: {n} timesteps (every {step} frames)\n")
    print(f"{'frame':>5} {'valid%':>6} {'flow dz':>8} {'flow dxy':>8} {'stuck%':>6} | {'plan dz':>8} {'plan dxy':>8} {'plan err':>8}")
    for r in np.linspace(0, n - 1, min(a.rows, n)).round().astype(int):
        fd, pd = flow_c[r] - start, plan_c[r] - start
        print(f"{idx[r]:5d} {valid[r]:6.0f} {fd[2]*100:7.1f}c {np.hypot(*fd[:2])*100:7.1f}c {stuck[r]:6.0f} | "
              f"{pd[2]*100:7.1f}c {np.hypot(*pd[:2])*100:7.1f}c {err[r]*100:7.1f}c")
    print("(c = cm, relative to the object's start position)")

    fz, pz = (flow_c[:, 2] - start[2]), (plan_c[:, 2] - start[2])
    fxy = np.hypot(*(flow_c[:, :2] - start[:2]).T)
    pxy = np.hypot(*(plan_c[:, :2] - start[:2]).T)
    print("\nsummary")
    print(f"  flow : max lift {np.nanmax(fz)*100:5.1f} cm, end lift {fz[-1]*100:5.1f} cm, end travel {fxy[-1]*100:5.1f} cm")
    print(f"  plan : max lift {np.nanmax(pz)*100:5.1f} cm, end lift {pz[-1]*100:5.1f} cm, end travel {pxy[-1]*100:5.1f} cm")
    moving = np.linalg.norm(flow_c - start, axis=1) > 0.05     # frames where the object should be away from start
    stuck_moving = np.nanmax(stuck[moving]) if moving.any() else float("nan")
    print(f"  worst plan-vs-flow error {np.nanmax(err)*100:.1f} cm; min valid {np.nanmin(valid):.0f}%; "
          f"max stuck while the object is away from its start {stuck_moving:.0f}%")

    rj = scene / "libero_rollout.json"
    if rj.exists():
        r = json.loads(rj.read_text())
        ob, of = np.array(r["object_before_release_base"]), np.array(r["object_final_base"])
        print(f"  LIBERO: object before release {np.round((ob - start)*100, 1).tolist()} cm from start, "
              f"tracking error mean {r['mean_tracking_error_m']*100:.1f} / max {r['max_tracking_error_m']*100:.1f} cm, "
              f"success {r['success']}")
        print(f"          plan end {np.round((plan_c[-1] - start)*100, 1).tolist()} cm from start")

    print("\nhow to read it")
    print("  flow lifts briefly then returns   -> the FLOW is wrong (tracking / depth / video); planner is innocent")
    print("  high stuck% while the video shows the object carried -> points stuck on background (tracking)")
    print("  flow fine, plan much lower        -> planner compromise (mixed good/bad points or weights)")
    print("  plan fine, LIBERO object near start -> execution: object slipped out of the grasp")

    t_axis = idx
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(t_axis, fz * 100, label="flow"); ax[0].plot(t_axis, pz * 100, label="plan")
    ax[0].set_title("object height above start (cm)"); ax[0].set_xlabel("video frame"); ax[0].legend()
    ax[1].plot(t_axis, fxy * 100, label="flow"); ax[1].plot(t_axis, pxy * 100, label="plan")
    ax[1].set_title("horizontal travel from start (cm)"); ax[1].set_xlabel("video frame"); ax[1].legend()
    ax[2].plot(t_axis, valid, label="valid %"); ax[2].plot(t_axis, stuck, label="stuck %")
    ax[2].set_title("flow point health"); ax[2].set_xlabel("video frame"); ax[2].set_ylim(0, 105); ax[2].legend()
    fig.tight_layout()
    fig.savefig(scene / "diagnose_plan.png", dpi=100)
    print(f"\nwrote {scene / 'diagnose_plan.png'}")


if __name__ == "__main__":
    main()
