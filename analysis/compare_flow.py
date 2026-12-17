"""Score a Dream2Flow 3D flow against the simulator's ground truth (Dream2Flow env).

Use on a scene made by make_oracle_video.py. For every particle Dream2Flow
tracked, the true position at frame t is its frame-0 position moved by the
object's true rigid motion (gt_object_poses_base.npy). Reports the 3D error over
time and writes flow_vs_gt.png.

Example:
  python compare_flow.py --scene-dir ${S}_oracle --flow flow_generate.pt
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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene-dir", required=True)
    p.add_argument("--flow", nargs="+", default=["object_flow_result.pt"], help="one or more flow files to compare")
    return p.parse_args()


def score(scene: Path, flow_file: str, gt: np.ndarray):
    flow = torch.load(scene / flow_file, map_location="cpu", weights_only=False)["flow"]
    pos = flow.position.numpy().astype(np.float64)       # (T, N, 3)
    valid = flow.valid_mask.numpy().astype(bool)
    T = min(len(pos), len(gt))
    if len(pos) != len(gt):
        print(f"  note: flow has {len(pos)} frames, ground truth {len(gt)}; comparing the first {T}")

    # Frame-0 particles in the object's frame, then moved by the true object motion.
    # Using the flow's own frame-0 points isolates tracking/depth error over time from
    # the (separate) frame-0 offset, which is reported on its own.
    p0 = pos[0]
    local = (np.linalg.inv(gt[0]) @ np.c_[p0, np.ones(len(p0))].T).T[:, :3]
    gt_pos = np.einsum("tij,nj->tni", gt[:T, :3, :3], local) + gt[:T, None, :3, 3]

    err = np.linalg.norm(pos[:T] - gt_pos, axis=-1)
    err[~valid[:T]] = np.nan
    per_t = np.nanmean(err, axis=1)
    cen_est = np.array([np.nanmean(np.where(valid[t, :, None], pos[t], np.nan), 0) for t in range(T)])
    cen_gt = gt_pos.mean(1)
    return {
        "T": T, "per_t": per_t, "cen_est": cen_est, "cen_gt": cen_gt,
        "mean_err_cm": float(np.nanmean(per_t) * 100),
        "final_err_cm": float(per_t[-1] * 100),
        "centroid_final_err_cm": float(np.linalg.norm(cen_est[-1] - cen_gt[-1]) * 100),
        "valid_pct": float(valid[:T].mean() * 100),
        "est_displacement_m": (cen_est[-1] - cen_est[0]).tolist(),
        "gt_displacement_m": (cen_gt[-1] - cen_gt[0]).tolist(),
    }


def main():
    a = parse_args()
    scene = Path(a.scene_dir).expanduser().resolve()
    gt = np.load(scene / "gt_object_poses_base.npy")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    summary = {}
    for f in a.flow:
        r = score(scene, f, gt)
        summary[f] = {k: v for k, v in r.items() if k not in ("per_t", "cen_est", "cen_gt")}
        d_est, d_gt = np.array(r["est_displacement_m"]), np.array(r["gt_displacement_m"])
        print(f"\n{f}")
        print(f"  particle error vs ground truth: mean {r['mean_err_cm']:.1f} cm, final {r['final_err_cm']:.1f} cm")
        print(f"  object-center final error     : {r['centroid_final_err_cm']:.1f} cm")
        print(f"  displacement est {np.round(d_est, 3).tolist()} vs true {np.round(d_gt, 3).tolist()} m")
        print(f"  valid tracks: {r['valid_pct']:.0f}%")
        axes[0].plot(np.arange(r["T"]), r["per_t"] * 100, label=f)
        axes[1].plot(r["cen_est"][:, 0], r["cen_est"][:, 1], label=f"{f} (estimated)")
    axes[1].plot(r["cen_gt"][:, 0], r["cen_gt"][:, 1], "k--", lw=2, label="ground truth")
    axes[0].set_xlabel("video frame"); axes[0].set_ylabel("mean particle error (cm)")
    axes[0].set_title("3D flow error vs simulator ground truth"); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("x (m)"); axes[1].set_ylabel("y (m)"); axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].set_title("object-center path, top-down"); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(scene / "flow_vs_gt.png", dpi=110)
    (scene / "flow_vs_gt.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {scene / 'flow_vs_gt.png'} and flow_vs_gt.json")


if __name__ == "__main__":
    main()
