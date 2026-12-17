#!/usr/bin/env python
"""Show what the PnP flow trusted: SAM2 object mask + tracked points on every video frame.

  python view_masks.py --scene-dir $G          (Dream2Flow env)  ->  $G/mask_check.mp4

green tint  = SAM2's object mask for that frame
green dot   = track used (on the mask and visible)
red dot     = track dropped (off the mask / hidden; "kept" = share of points not dropped for good)
top text    = frame, % of tracks used, mask area, height, whether depth was held, where the flow ended
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--video", default="rgb.mp4")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--fps", type=int, default=12)
    a = ap.parse_args()
    S = Path(a.scene_dir).expanduser()

    cap, frames = cv2.VideoCapture(str(S / a.video)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    tracks = torch.load(S / "tracks_2d.pt", weights_only=False).numpy()
    used = torch.load(S / "tracks_visibility.pt", weights_only=False).numpy().astype(bool)
    mpath = S / "object_masks_video.npz"
    masks = None
    if mpath.exists():
        z = np.load(mpath)
        shp = tuple(z["shape"])
        masks = np.unpackbits(z["masks"], axis=-1)[..., :shp[2]].astype(bool)
    else:
        print("object_masks_video.npz not found: SAM2 video tracking did not run "
              "(look for a '[pnp] object mask tracking unavailable' line in the flow log)")
    rep = json.loads((S / "pnp_report.json").read_text())
    per = {r["frame"]: r for r in rep["per_frame"]}
    end = (rep["summary"].get("ended_early") or {})
    end_f = end.get("frame") if "ignored" not in end else None
    onset_f, det_f = end.get("onset_frame"), end.get("detected_frame")

    T = min(len(frames), len(tracks))
    out = []
    for t in range(T):
        img = np.asarray(frames[t])[..., :3].copy()
        if masks is not None and t < len(masks):
            m = masks[t]
            img[m] = (0.55 * img[m] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
            area = int(m.sum())
        else:
            area = -1
        for (u, v), ok in zip(tracks[t], used[t]):
            if np.isfinite(u) and np.isfinite(v):
                cv2.circle(img, (int(u), int(v)), 4, (0, 220, 0) if ok else (230, 0, 0), -1)
        r = per.get(t, {})
        txt = (f"t={t}  used {used[t].mean()*100:.0f}%  on-mask {r.get('on_mask_pct')}%  mask {area}px  "
               f"displaced {r.get('displaced_pct')}%  kept {r.get('alive_pct')}%  "
               f"h {r.get('height_cm')}cm  held {r.get('depth_held', False)}")
        if onset_f is not None and t == onset_f:
            txt += "   [OCCLUSION STARTS]"
        if det_f is not None and t == det_f:
            txt += "   [occlusion confirmed]"
        if end_f is not None and t >= end_f:
            txt += f"   [flow ended at {end_f}]"
        cv2.rectangle(img, (0, 0), (img.shape[1], 44), (0, 0, 0), -1)
        cv2.putText(img, txt, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if a.scale != 1:
            img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
        out.append(img)
    h, w = out[0].shape[:2]
    wr = cv2.VideoWriter(str(S / "mask_check.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    for f in out:
        wr.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    wr.release()
    print(f"wrote {S / 'mask_check.mp4'}  ({T} frames)")
    print("summary:", rep["summary"].get("ended_early"))


if __name__ == "__main__":
    main()
