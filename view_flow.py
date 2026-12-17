"""Render a Dream2Flow object flow to files you can download (Dream2Flow env).

Writes into the scene directory:
  flow_overlay.mp4   flow points projected into the camera, drawn on rgb.mp4
                     (or on camera_rgb.png if there is no video), with trails
  flow_3d.png        3D view + top-down view of the object's centroid path
                     and the particles at start / middle / end

The 3D flow is projected with the scene's own camera calibration, so points that
land on the object in the overlay also confirm the 3D reconstruction is right.

Example:
  python view_flow.py --scene-dir $S
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene-dir", required=True)
    p.add_argument("--flow", default="object_flow_result.pt")
    p.add_argument("--camera", default=None, help="camera name (default: only one in the calibration file)")
    p.add_argument("--trail", type=int, default=12, help="frames of trail behind each point")
    p.add_argument("--max-points", type=int, default=300)
    p.add_argument("--fps", type=int, default=12)
    return p.parse_args()


def load_video(path: Path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def main():
    a = parse_args()
    scene = Path(a.scene_dir).expanduser().resolve()
    res = torch.load(scene / a.flow, map_location="cpu", weights_only=False)
    flow = res["flow"]
    pos = flow.position.numpy().astype(np.float64)            # (T, N, 3) robot-base frame
    valid = flow.valid_mask.numpy().astype(bool)               # (T, N)
    T, N, _ = pos.shape

    calib = json.loads((scene / "camera_calibration_info.json").read_text())
    cam = a.camera or next(iter(calib))
    K = np.array(calib[cam]["intrinsics"])
    E = np.linalg.inv(np.array(calib[cam]["extrinsics"]))      # base -> camera

    # project every particle at every timestep into the image
    pc = pos @ E[:3, :3].T + E[:3, 3]
    z = np.clip(pc[..., 2], 1e-6, None)
    uv = np.stack([K[0, 0] * pc[..., 0] / z + K[0, 2], K[1, 1] * pc[..., 1] / z + K[1, 2]], -1)

    keep = np.linspace(0, N - 1, min(N, a.max_points)).round().astype(int)
    colors = (plt.cm.hsv(np.linspace(0, 1, len(keep), endpoint=False))[:, :3][:, ::-1] * 255).astype(int)

    video = scene / "rgb.mp4"
    frames = load_video(video) if video.exists() else []
    still = cv2.imread(str(scene / "camera_rgb.png"))
    H, W = still.shape[:2]
    src = "rgb.mp4" if frames else "camera_rgb.png (no rgb.mp4 found)"

    out_path = scene / "flow_overlay.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    for t in range(T):
        if frames:
            img = frames[min(round(t * (len(frames) - 1) / max(T - 1, 1)), len(frames) - 1)]
            img = cv2.resize(img, (W, H)) if img.shape[:2] != (H, W) else img.copy()
        else:
            img = still.copy()
        img = (img * 0.75).astype(np.uint8)
        for j, i in enumerate(keep):
            c = tuple(int(v) for v in colors[j])
            for s in range(max(1, t - a.trail), t + 1):
                if valid[s, i] and valid[s - 1, i]:
                    p0 = tuple(np.round(uv[s - 1, i]).astype(int))
                    p1 = tuple(np.round(uv[s, i]).astype(int))
                    cv2.line(img, p0, p1, c, 1, cv2.LINE_AA)
            if valid[t, i]:
                cv2.circle(img, tuple(np.round(uv[t, i]).astype(int)), 3, c, -1, cv2.LINE_AA)
        cv2.putText(img, f"flow t={t}/{T-1}  valid={valid[t].mean()*100:.0f}%", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(img)
    writer.release()

    # 3D + top-down plots of the centroid path
    cen = np.array([pos[t][valid[t]].mean(0) if valid[t].any() else np.full(3, np.nan) for t in range(T)])
    fig = plt.figure(figsize=(13, 6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for t, col, lab in [(0, "tab:blue", "start"), (T // 2, "tab:orange", "middle"), (T - 1, "tab:green", "end")]:
        p = pos[t][valid[t]]
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=3, c=col, label=f"particles @ {lab}")
    ax.plot(cen[:, 0], cen[:, 1], cen[:, 2], "k-", lw=2, label="centroid path")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("3D object flow (robot base frame)")
    ax.legend(loc="upper left", fontsize=8)
    rng = np.nanmax(np.ptp(pos.reshape(-1, 3), 0)) / 2
    mid = np.nanmean(pos.reshape(-1, 3), 0)
    ax.set_xlim(mid[0] - rng, mid[0] + rng); ax.set_ylim(mid[1] - rng, mid[1] + rng); ax.set_zlim(mid[2] - rng, mid[2] + rng)

    ax2 = fig.add_subplot(1, 2, 2)
    sc = ax2.scatter(cen[:, 0], cen[:, 1], c=np.arange(T), cmap="viridis", s=12)
    ax2.plot(cen[0, 0], cen[0, 1], "o", ms=10, mfc="none", mec="tab:blue", label="start")
    ax2.plot(cen[-1, 0], cen[-1, 1], "s", ms=10, mfc="none", mec="tab:green", label="end")
    ax2.set_xlabel("x (m)"); ax2.set_ylabel("y (m)"); ax2.set_aspect("equal", adjustable="datalim")
    ax2.set_title("top-down centroid path (color = time)")
    ax2.legend(fontsize=8)
    fig.colorbar(sc, ax=ax2, label="timestep")
    fig.tight_layout()
    fig.savefig(scene / "flow_3d.png", dpi=110)

    d = cen[-1] - cen[0]
    print(f"flow: {T} timesteps x {N} particles, {valid.mean()*100:.0f}% valid on average")
    print(f"centroid moved dx={d[0]:+.3f} dy={d[1]:+.3f} dz={d[2]:+.3f} m; max height gain "
          f"{np.nanmax(cen[:, 2]) - cen[0, 2]:+.3f} m")
    print(f"overlay drawn on {src}")
    print(f"wrote {out_path}\nwrote {scene / 'flow_3d.png'}")


if __name__ == "__main__":
    main()
