#!/usr/bin/env python
"""Cut the end off a 3D object flow before planning.

Use when the last part of the flow is wrong in 3D, for example when the object
goes into a container, gets hidden by its walls and the PnP / depth lift drifts.
The planner then ends where the cut flow ends; run execute_plan.py with
--lower-before-release to put the object down from there.

  # show where the flow goes, frame by frame, relative to the target (no changes)
  python truncate_flow.py --scene-dir $G --target basket_1
  # cut automatically at the frame where the object is closest above the target
  python truncate_flow.py --scene-dir $G --target basket_1 --auto
  # or cut at a frame you picked from the table / flow_overlay.mp4
  python truncate_flow.py --scene-dir $G --frames 170
  # undo
  python truncate_flow.py --scene-dir $G --restore

The full flow is kept as object_flow_result_full.pt; cutting always starts from it.
"""
import argparse, json, os, shutil
import numpy as np
import torch


def centroids(res):
    pos = res["flow"].position.float().numpy()            # (T, N, 3)
    vm = res["flow"].valid_mask
    vm = np.ones(pos.shape[:2], bool) if vm is None else vm.numpy().astype(bool)
    c = np.full((pos.shape[0], 3), np.nan)
    for t in range(pos.shape[0]):
        if vm[t].any():
            c[t] = pos[t][vm[t]].mean(0)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--flow", default="object_flow_result.pt")
    ap.add_argument("--target", help="LIBERO object to place onto/into, e.g. basket_1 (from libero_meta.json)")
    ap.add_argument("--frames", type=int, help="keep flow frames [0, FRAMES)")
    ap.add_argument("--auto", action="store_true", help="cut where the object is horizontally closest to --target, after it was lifted")
    ap.add_argument("--min-lift", type=float, default=0.05, help="--auto only considers frames at least this high (m) above the start")
    ap.add_argument("--restore", action="store_true", help="put the full flow back")
    a = ap.parse_args()

    path = os.path.join(a.scene_dir, a.flow)
    full = path.replace(".pt", "_full.pt")
    if a.restore:
        if os.path.exists(full):
            shutil.copy(full, path); print("restored full flow ->", path)
        else:
            print("nothing to restore (no", full, ")")
        return
    if not os.path.exists(full):
        shutil.copy(path, full)                     # keep the original once
    res = torch.load(full, map_location="cpu", weights_only=False)
    c = centroids(res)
    T = len(c)

    tgt = None
    if a.target:
        meta = json.load(open(os.path.join(a.scene_dir, "libero_meta.json")))
        objs = meta.get("objects_base_frame", {})
        if a.target not in objs:
            raise SystemExit(f"{a.target} not in libero_meta.json objects: {sorted(objs)}")
        tgt = np.array(objs[a.target])
    lift = c[:, 2] - c[0, 2]
    dxy = np.linalg.norm(c[:, :2] - tgt[:2], axis=1) if tgt is not None else None

    print(f"flow has {T} frames.  start centroid {np.round(c[0], 3)}" +
          (f"   target {a.target} at {np.round(tgt, 3)}" if tgt is not None else ""))
    print(" frame      x       y       z    lift(cm)" + ("  dist-to-target xy(cm)" if tgt is not None else ""))
    step = max(1, T // 30)
    for t in list(range(0, T, step)) + ([T - 1] if (T - 1) % step else []):
        row = f" {t:5d}  {c[t,0]:6.3f}  {c[t,1]:6.3f}  {c[t,2]:6.3f}  {100*lift[t]:7.1f}"
        if dxy is not None:
            row += f"  {100*dxy[t]:8.1f}"
        print(row)

    keep = None
    if a.frames:
        keep = int(np.clip(a.frames, 2, T))
    elif a.auto:
        if tgt is None:
            raise SystemExit("--auto needs --target")
        ok = np.where(lift >= a.min_lift)[0]
        if len(ok) == 0:
            raise SystemExit(f"object never rises {a.min_lift} m above its start; not cutting")
        best = ok[np.nanargmin(dxy[ok])]
        keep = int(best) + 1
        print(f"\nclosest above target at frame {best}: {100*dxy[best]:.1f} cm from {a.target} (xy), "
              f"{100*lift[best]:.1f} cm above start; final frame was {100*dxy[-1]:.1f} cm away")
    if keep is None:
        print("\n(no changes; pass --auto or --frames N to cut)")
        return

    f = res["flow"]
    from dream2flow.flow.object_flow import ObjectFlow
    res["flow"] = ObjectFlow(position=f.position[:keep].clone(),
                             valid_mask=None if f.valid_mask is None else f.valid_mask[:keep].clone(),
                             rgb=None if f.rgb is None else f.rgb[:keep].clone(),
                             normals=None if f.normals is None else f.normals[:keep].clone())
    if res.get("pixel_trajectories") is not None:
        res["pixel_trajectories"] = res["pixel_trajectories"][:keep].clone()
    torch.save(res, path)
    print(f"kept frames 0..{keep-1} of {T} -> {path}   (full flow in {os.path.basename(full)})")
    print("now re-run the planner, then execute_plan.py with --lower-before-release 0.25")


if __name__ == "__main__":
    main()
