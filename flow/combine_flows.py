#!/usr/bin/env python
"""Hybrid 3D flow: horizontal motion (x, y) from one flow, height (z) from the other.

Separate from both pipelines; it only reads two finished flow files of the same video and writes a third.
Default (--mode xy_depth_z_pnp): x and y from the video-depth flow (create_3d_flow, SpaTrackerV2),
height from the PnP flow (create_3d_flow_pnp). --mode xy_pnp_z_depth is the reverse.

The result keeps the PnP flow's points and shape (rigid, its orientation per frame, its stop frame) and
moves them each frame so that:
    centroid x, y = PnP's frame-0 centroid + the depth flow's centroid motion in x, y since frame 0
    centroid z    = PnP's centroid z
All in the robot-base frame (x forward, y left, z up). Only motion since frame 0 is taken from the depth
flow, so the two flows may use different points on the object.

  python combine_flows.py --scene-dir $T            # object_flow_result_depth.pt + _pnp.pt -> object_flow_result.pt
If the scene has LIBERO ground truth (gt_object_poses.npy), it prints the centroid error of all three flows
against the truth, split into horizontal (x, y) and height (z), and writes combine_report.json.
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch


def centroids(res, T):
    pos = res["flow"].position[:T].float().numpy()
    vm = res["flow"].valid_mask
    vm = np.ones(pos.shape[:2], bool) if vm is None else vm[:T].numpy().astype(bool)
    c = np.full((T, 3), np.nan)
    for t in range(T):
        if vm[t].any():
            c[t] = np.median(pos[t][vm[t]], axis=0)          # median: robust to a few bad points
        elif t > 0:
            c[t] = c[t - 1]                                   # no valid point: hold the last value
    if np.isnan(c[0]).any():
        raise SystemExit("flow has no valid points in frame 0")
    return c, pos


def smooth(x, k):
    if k <= 1:
        return x
    out = x.copy()
    for t in range(len(x)):
        out[t] = np.median(x[max(0, t - k // 2): t + k // 2 + 1], axis=0)
    return out


def true_centroids(G, P0, T):
    """Truth: frame-0 points moved with the object's true relative pose."""
    inv0 = np.linalg.inv(G[0])
    return np.array([((G[t] @ inv0)[:3, :3] @ P0.T).T.mean(0) + (G[t] @ inv0)[:3, 3] for t in range(T)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--depth-flow", default="object_flow_result_depth.pt")
    ap.add_argument("--pnp-flow", default="object_flow_result_pnp.pt")
    ap.add_argument("--out", default="object_flow_result.pt")
    ap.add_argument("--mode", default="xy_depth_z_pnp", choices=["xy_depth_z_pnp", "xy_pnp_z_depth"])
    ap.add_argument("--smooth", type=int, default=5, help="median filter (frames) on the depth flow's centroid")
    a = ap.parse_args()
    S = Path(a.scene_dir).expanduser()

    dres = torch.load(S / a.depth_flow, map_location="cpu", weights_only=False)
    pres = torch.load(S / a.pnp_flow, map_location="cpu", weights_only=False)
    Td, Tp = len(dres["flow"].position), len(pres["flow"].position)
    T = min(Td, Tp)                                           # PnP may have stopped early: keep its end
    cd, Pd = centroids(dres, T)
    cp, Pp = centroids(pres, T)
    cd = smooth(cd, a.smooth)
    dmove = cd - cd[0]                                         # depth flow's own motion since frame 0
    target = cp.copy()
    if a.mode == "xy_depth_z_pnp":
        target[:, :2] = cp[0, :2] + dmove[:, :2]
    else:
        target[:, 2] = cp[0, 2] + dmove[:, 2]
    shift = target - cp                                        # per frame, same for every point
    pos = pres["flow"].position[:T].float().numpy() + shift[:, None, :]

    from dream2flow.flow.object_flow import ObjectFlow
    f = pres["flow"]
    out = dict(pres)
    out["flow"] = ObjectFlow(position=torch.tensor(pos, dtype=f.position.dtype),
                             valid_mask=None if f.valid_mask is None else f.valid_mask[:T].clone(),
                             rgb=None if f.rgb is None else f.rgb[:T].clone(),
                             normals=None if f.normals is None else f.normals[:T].clone())
    if out.get("pixel_trajectories") is not None:
        out["pixel_trajectories"] = out["pixel_trajectories"][:T].clone()
    torch.save(out, S / a.out)
    print(f"{a.mode}: depth flow {Td} frames, PnP flow {Tp} frames -> hybrid {T} frames -> {S / a.out}")
    print(f"  end of motion (cm, x / y / z): depth {np.round(100 * dmove[-1], 1)}, "
          f"PnP {np.round(100 * (cp[-1] - cp[0]), 1)}, hybrid {np.round(100 * (target[-1] - target[0]), 1)}")

    rep = {"mode": a.mode, "frames": T, "depth_frames": Td, "pnp_frames": Tp}
    gp = S / "gt_object_poses.npy"
    if gp.exists():
        G = np.load(gp)
        if len(G) < T:
            print(f"  (ground truth has {len(G)} frames, flow {T}: comparing the first {len(G)})")
        n = min(T, len(G))
        truth_p = true_centroids(G, Pp[0], n)                  # PnP / hybrid share PnP's points
        truth_d = true_centroids(G, Pd[0], n)                  # depth flow has its own points
        hyb = target[:n]
        rows = {}
        for name, c, tr in [("depth", cd[:n] - cd[0] + truth_d[0], truth_d),
                            ("pnp", cp[:n], truth_p), ("hybrid", hyb, truth_p)]:
            e = c - tr
            rows[name] = {"xy_median_cm": float(np.median(np.linalg.norm(e[:, :2], axis=1)) * 100),
                          "z_median_cm": float(np.median(np.abs(e[:, 2])) * 100),
                          "3d_median_cm": float(np.median(np.linalg.norm(e, axis=1)) * 100),
                          "3d_final_cm": float(np.linalg.norm(e[-1]) * 100)}
        rep["error_vs_truth"] = rows
        print("  centroid error vs LIBERO truth (cm):      xy median   z median   3D median   3D final")
        for name, r in rows.items():
            print(f"    {name:7s}                               {r['xy_median_cm']:7.1f}   {r['z_median_cm']:7.1f}"
                  f"    {r['3d_median_cm']:7.1f}    {r['3d_final_cm']:7.1f}")
    (S / "combine_report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
