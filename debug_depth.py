"""Debug Dream2Flow's depth and tracking: a video of the depth field plus accuracy numbers (Dream2Flow env).

Reads what create_3d_flow saved in the scene dir (with patch 0003 applied):
  rgb.mp4, depth_frames.pt (raw video depth), depth_calibration.json, tracks_visibility.pt,
  object_flow_result.pt, initial_depth.pt (true frame-0 depth), camera_calibration_info.json
and, if present, LIBERO ground truth written by `execute_plan.py --save-gt`:
  gt_depth_frames.pt, gt_object_masks.npz, gt_object_poses.npy

Writes:
  depth_debug.mp4      2x2 per frame:  RGB + tracks | estimated depth (m) + tracks
                                       true depth (m) | depth error (cm)          [with ground truth]
                                       raw depth     | change since frame 0 (cm) [without]
                       track dots: green = valid, red = rejected (occluded or no depth),
                       white rings = where the point truly is (ground truth only)
  depth_report.json    all numbers (summary + per frame)
  depth_report.png     the numbers over time

Numbers, and what they tell you:
  frame-0 depth error     estimated vs true depth on the first frame, on the object and whole image
  background drift        how much the estimated depth of things that should not move changes over time
  rigidity residual       how far the 3D points deviate from moving as one rigid body (no ground truth
                          needed; a rigid object should stay near 0)
  [GT] depth error        estimated vs true depth on the object, every frame
  [GT] 2D track error     tracked pixel vs the point's true pixel (median)
  [GT] lost tracks        share of visible points more than 5 px from their true pixel
  [GT] depth error at the true pixel   depth map error alone, independent of tracking
  [GT] 3D point error     final 3D flow point vs where that point truly is
  [GT] visibility agreement   CoTracker's visible/occluded vs the truth

Example:
  python debug_depth.py --scene-dir $S
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


# ----------------------------------------------------------------- helpers
def load_video(path: Path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames)


def bilinear(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Sample img (H,W) at float pixel coords uv (N,2); NaN outside."""
    H, W = img.shape
    u, v = uv[:, 0], uv[:, 1]
    out = np.full(len(uv), np.nan)
    ok = (u >= 0) & (v >= 0) & (u <= W - 1) & (v <= H - 1)
    u0 = np.clip(np.floor(u[ok]).astype(int), 0, W - 2)
    v0 = np.clip(np.floor(v[ok]).astype(int), 0, H - 2)
    du, dv = u[ok] - u0, v[ok] - v0
    out[ok] = (img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u0 + 1] * du * (1 - dv)
               + img[v0 + 1, u0] * (1 - du) * dv + img[v0 + 1, u0 + 1] * du * dv)
    return out


def project(P_base, K, base_T_cam):
    cam_T_base = np.linalg.inv(base_T_cam)
    pc = P_base @ cam_T_base[:3, :3].T + cam_T_base[:3, 3]
    z = pc[:, 2]
    uv = np.stack([K[0, 0] * pc[:, 0] / z + K[0, 2], K[1, 1] * pc[:, 1] / z + K[1, 2]], 1)
    return uv, z


def kabsch(A, B):
    """Best rigid R,t with B ~ R A + t; returns R, t, per-point residual."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = cb - R @ ca
    return R, t, np.linalg.norm(A @ R.T + t - B, axis=1)


def depth_stats(est, true, mask):
    m = mask & (est > 0) & (true > 0)
    if m.sum() < 10:
        return {"pixels": int(m.sum())}
    e, g = est[m], true[m]
    err = np.abs(e - g)
    return {"pixels": int(m.sum()), "median_abs_err_cm": float(np.median(err) * 100),
            "mean_abs_err_cm": float(err.mean() * 100), "abs_rel": float((err / g).mean()),
            "rmse_cm": float(np.sqrt((err ** 2).mean()) * 100),
            "delta_1.25": float((np.maximum(e / g, g / e) < 1.25).mean())}


def colorize(depth, lo, hi):
    d = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
    c = cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1].copy()
    c[depth <= 0] = 0
    return c


def label(img, lines, y0=8):
    """White text on a dark translucent box (survives video compression)."""
    if not lines:
        return
    font, sc = cv2.FONT_HERSHEY_SIMPLEX, 0.5
    w = max(cv2.getTextSize(t, font, sc, 1)[0][0] for t in lines) + 12
    h = 20 * len(lines) + 8
    box = img[y0:y0 + h, 4:4 + w]
    box[:] = (box * 0.35).astype(img.dtype)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (10, y0 + 18 + 20 * i), font, sc, (255, 255, 255), 1, cv2.LINE_AA)


def nanmed(x):
    x = np.asarray(x, float)
    return float(np.nanmedian(x)) if np.isfinite(x).any() else float("nan")


# ----------------------------------------------------------------- main
def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN columns when a metric does not apply
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--camera", default=None)
    ap.add_argument("--video-scale", type=float, default=0.5, help="size of each panel vs 1280x720")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--max-points", type=int, default=150, help="points drawn in the video")
    a = ap.parse_args()
    S = Path(a.scene_dir).expanduser().resolve()

    # ---- inputs
    calib = json.loads((S / "camera_calibration_info.json").read_text())
    cam = a.camera or next(iter(calib))
    K = np.array(calib[cam]["intrinsics"])
    E = np.array(calib[cam]["extrinsics"])                        # cam -> robot base (OpenCV)
    rgb = load_video(S / "rgb.mp4")
    pnp = (S / "pnp_report.json").exists() and (S / "pnp_report.json").stat().st_mtime >= (S / "object_flow_result.pt").stat().st_mtime - 5
    raw = None
    if not pnp:
        raw = torch.load(S / "depth_frames.pt", map_location="cpu").float().numpy()
        if raw.ndim == 4:
            raw = raw[:, 0]
    true0 = torch.load(S / "initial_depth.pt", map_location="cpu").float().numpy()
    res = torch.load(S / "object_flow_result.pt", map_location="cpu", weights_only=False)
    flow = res["flow"]
    P = flow.position.numpy().astype(np.float64)                  # (T, N, 3)
    V = flow.valid_mask.numpy().astype(bool)
    tracks = res["pixel_trajectories"].numpy().astype(np.float64) if res.get("pixel_trajectories") is not None \
        else torch.load(S / "tracks_2d.pt").numpy().astype(np.float64)
    region = res["region_mask"].numpy().astype(bool)
    vis_path = S / "tracks_visibility.pt"
    vis = torch.load(vis_path).numpy().astype(bool) if vis_path.exists() else None

    T, N, _ = P.shape
    H, W = true0.shape
    problems = []
    n_raw = len(raw) if raw is not None else T
    if len(rgb) != T or n_raw != T:
        problems.append(f"frame counts differ: rgb.mp4 {len(rgb)}, depth_frames.pt {n_raw}, flow {T} "
                        f"(stale files? rerun create_3d_flow with patch 0003)")
    T = min(T, len(rgb), n_raw)

    cal_path = S / "depth_calibration.json"
    scale, shift, est, consist = float("nan"), float("nan"), None, np.nan
    if pnp:
        pass  # PnP flow: no video depth; 3D comes from first-frame depth + per-frame rigid pose
    elif cal_path.exists():
        c = json.loads(cal_path.read_text())
        scale, shift = c["scale"], c["shift"]
    else:  # same scale-only fit Dream2Flow does, on the tracked region at frame 0
        m = region & (raw[0] > 0) & (true0 > 0)
        scale, shift = float((raw[0][m] @ true0[m]) / (raw[0][m] @ raw[0][m])), 0.0
        problems.append("depth_calibration.json missing (patch 0003 not applied): scale re-estimated")
    if not pnp:
        est = np.where(raw > 0, raw * scale + shift, 0.0)          # metric depth Dream2Flow used
        # consistency: flow depth must equal calibrated depth at the tracked pixel
        zf = np.stack([project(P[t], K, E)[1] for t in range(T)])
        zd = np.stack([bilinear(est[t], tracks[t]) for t in range(T)])
        consist = np.nanmedian(np.abs(zf - zd)[V[:T]]) if V[:T].any() else np.nan
    if np.isfinite(consist) and consist > 0.01:
        problems.append(f"flow depth disagrees with depth_frames.pt by {consist*100:.1f} cm median "
                        f"(depth_frames.pt is probably from a different run)")

    gt = (S / "gt_depth_frames.pt").exists()
    if gt:
        gtd = torch.load(S / "gt_depth_frames.pt").float().numpy()
        gtm = np.load(S / "gt_object_masks.npz")["masks"]
        poses = np.load(S / "gt_object_poses.npy")
        if len(gtd) != len(rgb):
            problems.append(f"ground truth has {len(gtd)} frames but rgb.mp4 has {len(rgb)}; ignoring it")
            gt = False
    # ---- per-frame metrics
    rows = []
    base_valid = ((est[0] > 0) & ~region) if est is not None else None
    if gt:
        # Each tracked point is the surface point at its query pixel in frame 0. Use the TRUE
        # frame-0 depth there (not the flow's estimated depth, whose error would otherwise shift the
        # reference points off the object and corrupt every ground-truth tracking number).
        z0 = bilinear(true0, tracks[0])
        good0 = np.isfinite(z0) & (z0 > 0)
        z0 = np.where(good0, z0, np.nan)
        pc0 = np.stack([(tracks[0][:, 0] - K[0, 2]) * z0 / K[0, 0], (tracks[0][:, 1] - K[1, 2]) * z0 / K[1, 1], z0], 1)
        P0_true = pc0 @ E[:3, :3].T + E[:3, 3]
        local = (np.linalg.inv(poses[0])[:3, :3] @ P0_true.T).T + np.linalg.inv(poses[0])[:3, 3]
    for t in range(T):
        r = {"frame": t, "valid_pct": float(V[t].mean() * 100)}
        if vis is not None:
            r["visible_pct"] = float(vis[t].mean() * 100)
        # rigidity (no ground truth needed): fit P0 -> Pt over points valid at both
        both = V[0] & V[t]
        if both.sum() >= 4:
            R, tt, resid = kabsch(P[0][both], P[t][both])
            r["rigidity_residual_cm"] = float(np.median(resid) * 100)
            r["rigid_inlier_pct"] = float((resid < 0.02).mean() * 100)
            r["rigid_lift_cm"] = float((P[0][both].mean(0) @ R.T + tt - P[0][both].mean(0))[2] * 100)
        r["flow_centroid_lift_cm"] = float((P[t][V[t]].mean(0)[2] - P[0][V[0]].mean(0)[2]) * 100) if V[t].any() else np.nan
        # background drift: estimated depth change where nothing should move
        if est is None:
            static = None
        elif gt:
            static = (np.abs(gtd[t] - gtd[0]) < 0.002) & (gtd[0] > 0) & (est[t] > 0) & (est[0] > 0)
        else:
            static = base_valid & (est[t] > 0)
        r["background_drift_cm"] = (float(np.median(np.abs(est[t][static] - est[0][static])) * 100)
                                    if static is not None and static.any() else np.nan)
        if gt:
            r["depth_object"] = depth_stats(est[t], gtd[t], gtm[t]) if est is not None else {}
            r["depth_image"] = depth_stats(est[t], gtd[t], np.ones_like(gtm[t])) if est is not None else {}
            Pt = (poses[t][:3, :3] @ local.T).T + poses[t][:3, 3]           # where the points truly are
            uv_true, z_true = project(Pt, K, E)
            surf = bilinear(gtd[t], uv_true)
            truly_visible = good0 & np.isfinite(surf) & (surf > z_true - 0.01)
            e2d = np.linalg.norm(tracks[t] - uv_true, axis=1)
            r["true_visible_pct"] = float(truly_visible.mean() * 100)
            r["track_err_px"] = nanmed(e2d[truly_visible])
            r["lost_track_pct"] = float((e2d[truly_visible] > 5).mean() * 100) if truly_visible.any() else np.nan
            r["depth_err_at_true_pixel_cm"] = (nanmed(np.abs(bilinear(est[t], uv_true) - z_true)[truly_visible] * 100)
                                               if est is not None else np.nan)
            r["point_err_3d_cm"] = nanmed(np.linalg.norm(P[t] - Pt, axis=1)[V[t] & good0] * 100) if (V[t] & good0).any() else np.nan
            r["true_centroid_lift_cm"] = float((np.nanmean(Pt[:, 2]) - np.nanmean(P0_true[:, 2])) * 100)
            if vis is not None:
                r["visibility_agreement_pct"] = float((vis[t] == truly_visible).mean() * 100)
            r["_uv_true"] = uv_true
            r["_e2d"] = e2d
        rows.append(r)

    # ---- video
    sw, sh = int(W * a.video_scale), int(H * a.video_scale)
    lo, hi = np.percentile(true0[true0 > 0], [2, 98])
    keep = np.linspace(0, N - 1, min(N, a.max_points)).round().astype(int)
    out_mp4 = S / "depth_debug.mp4"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (2 * sw, 2 * sh))
    for t in range(T):
        r = rows[t]
        pa = rgb[t].copy()
        if est is None:   # PnP: show the rigid fit (flow projected) on the image instead of a depth map
            pb = rgb[t].copy()
            uvf, _ = project(P[t], K, E)
            for i in keep:
                if np.all(np.isfinite(uvf[i])):
                    cv2.drawMarker(pb, tuple(np.round(uvf[i]).astype(int)), (0, 160, 255), cv2.MARKER_CROSS, 9, 2)
        else:
            pb = colorize(est[t], lo, hi)
        if est is None:
            pc = colorize(gtd[t], lo, hi) if gt else np.zeros_like(pa)
            pd = np.zeros_like(pa)
        elif gt:
            pc = colorize(gtd[t], lo, hi)
            err = np.where((est[t] > 0) & (gtd[t] > 0), np.abs(est[t] - gtd[t]) * 100, 0)
            pd = cv2.applyColorMap((np.clip(err / 10, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1].copy()
        else:
            rr = raw[t][raw[t] > 0]
            pc = colorize(raw[t], *(np.percentile(rr, [2, 98]) if rr.size else (0, 1)))
            chg = np.where((est[t] > 0) & (est[0] > 0), np.abs(est[t] - est[0]) * 100, 0)
            pd = cv2.applyColorMap((np.clip(chg / 10, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1].copy()
        for img in (pa, pb):
            for i in keep:
                p = tuple(np.round(tracks[t, i]).astype(int))
                cv2.circle(img, p, 4, (0, 255, 0) if V[t, i] else (255, 0, 0), -1, cv2.LINE_AA)
                if gt:
                    if np.all(np.isfinite(r["_uv_true"][i])):
                        q = tuple(np.round(r["_uv_true"][i]).astype(int))
                        cv2.circle(img, q, 6, (255, 255, 255), 1, cv2.LINE_AA)
        panels = [cv2.resize(x, (sw, sh)) for x in (pa, pb, pc, pd)]
        label(panels[0], [f"RGB + tracks  frame {t}/{T-1}",
                          f"valid {r['valid_pct']:.0f}%" + (f"  visible {r['visible_pct']:.0f}%" if "visible_pct" in r else "")]
              + ([f"track err {r['track_err_px']:.1f}px  lost {r['lost_track_pct']:.0f}%  truly visible {r['true_visible_pct']:.0f}%"] if gt else []))
        label(panels[1], ([f"PnP rigid fit (blue +) vs tracks (dots)"] if est is None else
                          [f"estimated depth  {lo:.2f}-{hi:.2f} m  (scale {scale:.3f})"]) + [
                          f"rigidity resid {r.get('rigidity_residual_cm', np.nan):.1f} cm"]
              + ([f"3D point err {r['point_err_3d_cm']:.1f} cm"] if gt else []))
        if est is None:
            label(panels[2], ["true depth (LIBERO)"] if gt else ["(no video depth: PnP flow)"])
            label(panels[3], ["(no video depth: PnP flow)"])
        elif gt:
            do = r["depth_object"]
            label(panels[2], ["true depth (LIBERO)", f"object depth err {do.get('median_abs_err_cm', np.nan):.1f} cm (median)"])
            label(panels[3], ["|estimated - true| depth, 0-10 cm",
                              f"background drift {r['background_drift_cm']:.1f} cm"])
        else:
            label(panels[2], ["raw video depth (before scaling)"])
            label(panels[3], ["depth change since frame 0, 0-10 cm",
                              f"background drift {r['background_drift_cm']:.1f} cm (static scene should be ~0)"])
        grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
        writer.write(cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    writer.release()

    # ---- report
    def col(key, sub=None):
        return np.array([(r.get(key, {}) or {}).get(sub, np.nan) if sub else r.get(key, np.nan) for r in rows], float)

    f0_obj = depth_stats(est[0], true0, region) if est is not None else {}
    f0_img = depth_stats(est[0], true0, np.ones_like(region)) if est is not None else {}
    summary = {
        "frames": T, "points": N, "camera": cam, "depth_scale": scale, "depth_shift": shift,
        "ground_truth": bool(gt), "problems": problems, "flow_method": "pnp" if pnp else "video depth",
        "consistency_flow_vs_depth_cm": float(consist * 100) if np.isfinite(consist) else None,
        "frame0_depth_on_tracked_object": f0_obj, "frame0_depth_whole_image": f0_img,
        "valid_pct_min": float(np.nanmin(col("valid_pct"))),
        "background_drift_cm_median": nanmed(col("background_drift_cm")),
        "background_drift_cm_max": float(np.nanmax(col("background_drift_cm"))),
        "rigidity_residual_cm_median": nanmed(col("rigidity_residual_cm")),
        "rigidity_residual_cm_max": float(np.nanmax(col("rigidity_residual_cm"))),
        "flow_max_lift_cm": float(np.nanmax(col("flow_centroid_lift_cm"))),
    }
    if gt:
        summary.update({
            "true_max_lift_cm": float(np.nanmax(col("true_centroid_lift_cm"))),
            "object_depth_err_cm_median": nanmed(col("depth_object", "median_abs_err_cm")),
            "object_depth_err_cm_max": float(np.nanmax(col("depth_object", "median_abs_err_cm"))),
            "image_depth_err_cm_median": nanmed(col("depth_image", "median_abs_err_cm")),
            "track_err_px_median": nanmed(col("track_err_px")),
            "track_err_px_max": float(np.nanmax(col("track_err_px"))),
            "lost_track_pct_max": float(np.nanmax(col("lost_track_pct"))),
            "depth_err_at_true_pixel_cm_median": nanmed(col("depth_err_at_true_pixel_cm")),
            "point_err_3d_cm_median": nanmed(col("point_err_3d_cm")),
            "point_err_3d_cm_max": float(np.nanmax(col("point_err_3d_cm"))),
        })
        if vis is not None:
            summary["visibility_agreement_pct_mean"] = float(np.nanmean(col("visibility_agreement_pct")))
    per_frame = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    (S / "depth_report.json").write_text(json.dumps({"summary": summary, "per_frame": per_frame}, indent=2,
                                                    default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else o))

    t = np.arange(T)
    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    ax[0, 0].plot(t, col("background_drift_cm"), label="background drift")
    if gt:
        ax[0, 0].plot(t, col("depth_object", "median_abs_err_cm"), label="object depth error")
        ax[0, 0].plot(t, col("depth_err_at_true_pixel_cm"), label="depth error at true point pixel")
    ax[0, 0].set_title("depth (cm)"); ax[0, 0].legend(); ax[0, 0].set_xlabel("frame")
    ax[0, 1].plot(t, col("rigidity_residual_cm"), label="rigidity residual (cm)")
    if gt:
        ax[0, 1].plot(t, col("point_err_3d_cm"), label="3D point error (cm)")
        ax[0, 1].plot(t, col("track_err_px"), label="2D track error (px)")
        ax[0, 1].plot(t, col("lost_track_pct"), label="lost tracks (% > 5 px)")
    ax[0, 1].set_title("tracking / 3D"); ax[0, 1].legend(); ax[0, 1].set_xlabel("frame")
    ax[1, 0].plot(t, col("valid_pct"), label="valid (used by planner)")
    if vis is not None:
        ax[1, 0].plot(t, col("visible_pct"), label="CoTracker says visible")
    if gt:
        ax[1, 0].plot(t, col("true_visible_pct"), label="truly visible")
    ax[1, 0].set_ylim(0, 105); ax[1, 0].set_title("points (%)"); ax[1, 0].legend(); ax[1, 0].set_xlabel("frame")
    ax[1, 1].plot(t, col("flow_centroid_lift_cm"), label="flow centroid")
    ax[1, 1].plot(t, col("rigid_lift_cm"), label="best rigid fit")
    if gt:
        ax[1, 1].plot(t, col("true_centroid_lift_cm"), label="truth", lw=2, color="k")
    ax[1, 1].set_title("object height above start (cm)"); ax[1, 1].legend(); ax[1, 1].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(S / "depth_report.png", dpi=100)

    # ---- print
    print(f"{T} frames x {N} points, camera {cam}, depth scale {scale:.4f} shift {shift:.4f}, "
          f"ground truth: {'yes' if gt else 'no (frame 0 only)'}")
    for p_ in problems:
        print(f"  !! {p_}")
    fo = f0_obj.get("median_abs_err_cm", np.nan)
    fi = f0_img.get("median_abs_err_cm", np.nan)
    if est is None:
        print("flow method:         PnP (2D tracks + first-frame depth; no video depth, so depth rows are skipped)")
    else:
        print(f"frame-0 depth error: tracked object {fo:.2f} cm, whole image {fi:.2f} cm (median)")
        print(f"background drift:    median {summary['background_drift_cm_median']:.2f} cm, max {summary['background_drift_cm_max']:.2f} cm")
    print(f"rigidity residual:   median {summary['rigidity_residual_cm_median']:.2f} cm, max {summary['rigidity_residual_cm_max']:.2f} cm")
    print(f"valid points:        min {summary['valid_pct_min']:.0f}%")
    print(f"object lift:         flow {summary['flow_max_lift_cm']:.1f} cm" + (f", truth {summary['true_max_lift_cm']:.1f} cm" if gt else ""))
    if gt:
        if est is not None:
            print(f"object depth error:  median {summary['object_depth_err_cm_median']:.2f} cm, worst frame {summary['object_depth_err_cm_max']:.2f} cm")
        print(f"2D track error:      median {summary['track_err_px_median']:.1f} px, worst frame {summary['track_err_px_max']:.1f} px")
        print(f"lost tracks:         up to {summary['lost_track_pct_max']:.0f}% of visible points are >5 px off their true position")
        if est is not None:
            print(f"depth err @ true px: median {summary['depth_err_at_true_pixel_cm_median']:.2f} cm  (depth map alone)")
        print(f"3D point error:      median {summary['point_err_3d_cm_median']:.2f} cm, worst frame {summary['point_err_3d_cm_max']:.2f} cm")
        if vis is not None:
            print(f"visibility agreement {summary['visibility_agreement_pct_mean']:.0f}% of points")
    print(f"wrote {out_mp4}\nwrote {S / 'depth_report.png'}\nwrote {S / 'depth_report.json'}")


if __name__ == "__main__":
    main()
