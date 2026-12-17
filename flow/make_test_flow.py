"""Write a synthetic object_flow_result.pt for an exported LIBERO scene (Dream2Flow env).

Stand-in for create_3d_flow when you want to test the LIBERO plumbing
(frames, planner, executor) without a video model or GPU vision models.
Particles come from the ground-truth object mask + depth; the motion is a
scripted lift -> carry -> lower onto a target.

Example (LIBERO-Object task 0: soup -> basket):
  python make_test_flow.py --scene-dir ../Dream2Flow/data/libero_object_t0 --target basket_1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dream2flow.flow.object_flow import ObjectFlow
from dream2flow.flow.object_flow_result import ObjectFlowResult


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene-dir", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--target", help="LIBERO object/fixture name to carry the object over")
    g.add_argument("--to", help="target x,y,z for the particle centroid (robot base frame)")
    p.add_argument("--above-target", type=float, default=0.12, help="final height above --target body (m)")
    p.add_argument("--lift", type=float, default=0.15)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--num-particles", type=int, default=256)
    return p.parse_args()


def smooth(t):
    return t * t * (3 - 2 * t)


def main():
    a = parse_args()
    scene = Path(a.scene_dir).expanduser().resolve()
    meta = json.loads((scene / "libero_meta.json").read_text())
    calib = json.loads((scene / "camera_calibration_info.json").read_text())[meta["camera"]]
    K, E = np.array(calib["intrinsics"]), np.array(calib["extrinsics"])
    depth = torch.load(scene / "initial_depth.pt").numpy()
    mask = np.array(Image.open(scene / "object_mask.png")) > 127

    ys, xs = np.nonzero(mask & (depth > 0))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(xs), size=min(a.num_particles, len(xs)), replace=False)
    xs, ys = xs[pick], ys[pick]
    z = depth[ys, xs]
    pc = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], 1)
    P0 = pc @ E[:3, :3].T + E[:3, 3]
    c0 = P0.mean(0)

    if a.target:
        tgt = np.array(meta["objects_base_frame"][a.target], dtype=np.float64)
        goal = np.array([tgt[0], tgt[1], tgt[2] + a.above_target])
    else:
        goal = np.array([float(v) for v in a.to.split(",")])

    # Piecewise path for the centroid: lift (25%), carry at height (50%), lower (25%).
    top = max(c0[2], goal[2]) + a.lift
    keys = np.array([c0, [c0[0], c0[1], top], [goal[0], goal[1], top], goal])
    seg_t = np.array([0.0, 0.25, 0.75, 1.0])
    path = []
    for t in np.linspace(0, 1, a.frames):
        i = min(np.searchsorted(seg_t, t, side="right") - 1, 2)
        u = smooth((t - seg_t[i]) / (seg_t[i + 1] - seg_t[i]))
        path.append(keys[i] + u * (keys[i + 1] - keys[i]))
    path = np.stack(path)
    pos = P0[None] + (path - c0)[:, None]

    flow = ObjectFlow(position=torch.tensor(pos, dtype=torch.float32))
    flow.initialize_color()
    result = ObjectFlowResult(flow=flow, initial_pixel_coords=torch.tensor(np.stack([xs, ys], 1)),
                              region_mask=torch.from_numpy(mask))
    out = scene / "object_flow_result.pt"
    result.save(str(out))
    print(f"wrote {out}: {a.frames} frames x {len(P0)} particles; centroid {np.round(c0,3)} -> {np.round(goal,3)}")


if __name__ == "__main__":
    main()
