"""Which LIBERO object did Dream2Flow's detector pick? (LIBERO env)

Renders the ground-truth mask of every object in the scene (at init_state.npy, the
state camera_rgb.png shows) and compares each with Dream2Flow's region_mask.png.
Prints the overlap per object, best match first, and the export_scene.py command
that re-does the grasp on that object.

Example:
  python identify_object.py --scene-dir $S
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "core"))
import libero_utils as U


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene-dir", required=True)
    p.add_argument("--mask", default="region_mask.png", help="mask to identify (default: Dream2Flow's SAM mask)")
    p.add_argument("--json", default="", help="also write the ranking to this json file (in the scene dir)")
    return p.parse_args()


def main():
    a = parse_args()
    scene = Path(a.scene_dir).expanduser().resolve()
    meta = json.loads((scene / "libero_meta.json").read_text())
    det = np.array(Image.open(scene / a.mask).convert("L")) > 127

    env = U.make_env(U.get_task(meta["suite"], meta["task_id"]))
    U.apply_camera_override(env, meta)
    U.set_state(env, np.load(scene / "init_state.npy"))
    rend = U.HiResRenderer(env, meta["width"], meta["height"])
    if det.shape != (meta["height"], meta["width"]):
        raise SystemExit(f"{a.mask} is {det.shape}, expected {(meta['height'], meta['width'])}")

    rows = []
    for name in env.env.objects_dict:
        m = rend.object_mask(meta["camera"], name)
        inter = int((m & det).sum())
        union = int((m | det).sum())
        rows.append((inter / max(union, 1), inter / max(det.sum(), 1), name))
    rows.sort(reverse=True)

    print(f"Dream2Flow mask: {int(det.sum())} px   (task object: {meta['object']})\n")
    print(f"{'object':28s} {'IoU':>6s} {'mask px on it':>14s}")
    for iou, frac, name in rows:
        flag = "  <- task object" if name == meta["object"] else ""
        print(f"{name:28s} {iou:6.2f} {frac*100:13.0f}%{flag}")

    best_iou, _, best = rows[0]
    if a.json:
        (scene / a.json).write_text(json.dumps({"task_object": meta["object"], "best": best, "best_iou": best_iou,
                                                "ranking": [{"object": n, "iou": i, "mask_share": f}
                                                            for i, f, n in rows]}, indent=2))
    print()
    if best_iou < 0.3:
        print("No object matches the mask well (IoU < 0.3): the mask may cover several objects or background.")
    elif best == meta["object"]:
        print("The detector picked the task object; grasp and flow already agree.")
    else:
        print(f"The detector picked '{best}', but the grasp was exported for '{meta['object']}'.")
        print("To make the robot grasp the detected object, re-export into the same folder (keeps rgb.mp4 and the flow):")
        print(f"  python export_scene.py --suite {meta['suite']} --task-id {meta['task_id']} --init-idx {meta['init_idx']} "
              f"--object {best} --object-prompt \"{meta['object_prompt']}\" --out {scene}")
    rend.close()
    env.close()


if __name__ == "__main__":
    main()
