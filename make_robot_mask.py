#!/usr/bin/env python
"""Write robot_mask.png (robot pixels in camera_rgb.png) for a scene exported before this file existed.

The PnP flow's occlusion check uses first-frame depth as the static scene; the robot moves, so its
pixels are ignored there. New exports write robot_mask.png themselves.

  python make_robot_mask.py --scene-dir $G          (LIBERO env, same EGL exports as export_scene.py)
"""
import argparse, json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

import libero_utils as U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    a = ap.parse_args()
    S = Path(a.scene_dir).expanduser()
    meta = json.loads((S / "libero_meta.json").read_text())
    env = U.make_env(U.get_task(meta["suite"], meta["task_id"]))
    U.apply_camera_override(env, meta)
    U.set_state(env, np.load(S / "init_state.npy"))
    rend = U.HiResRenderer(env, meta["width"], meta["height"])
    mask = rend.robot_mask(meta["camera"])
    imageio.imwrite(S / "robot_mask.png", (mask * 255).astype(np.uint8))
    print(f"wrote {S / 'robot_mask.png'}  ({int(mask.sum())} robot pixels, {mask.mean()*100:.1f}% of the image)")
    rend.close()
    env.close()


if __name__ == "__main__":
    main()
