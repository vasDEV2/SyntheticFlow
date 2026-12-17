#!/usr/bin/env python
"""Run only Dream2Flow's object detection (GroundingDINO + SAM2) on a scene's first image.

Same selector, prompt (scene_data.yaml object_name) and thresholds as create_3d_flow; writes
region_mask_check.png / region_bbox_check.png. Then identify_object.py --mask region_mask_check.png tells
which LIBERO object it picked.   (dream2flow env)

  python detect_region.py --scene-dir $S
"""
import argparse, shutil, tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from dream2flow.flow.region_selectors import GroundedRegionSelector, GroundedRegionSelectorConfig

ap = argparse.ArgumentParser()
ap.add_argument("--scene-dir", required=True)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
import os
os.environ.pop("D2F_GT_MASK", None)          # always the real detector here
S = Path(a.scene_dir).expanduser()
name = yaml.safe_load((S / "scene_data.yaml").read_text())["object_name"]
img = torch.from_numpy(np.array(Image.open(S / "camera_rgb.png").convert("RGB"))).float().div(255.0).to(a.device)
sel = GroundedRegionSelector(GroundedRegionSelectorConfig(), device=a.device)
with tempfile.TemporaryDirectory() as d:
    mask = sel.extract_region(d, img, name)
    for f, g in [("region_mask.png", "region_mask_check.png"), ("region_bbox.png", "region_bbox_check.png")]:
        if (Path(d) / f).exists():
            shutil.copy(Path(d) / f, S / g)
m = np.asarray(mask.cpu()).astype(bool)
if not (S / "region_mask_check.png").exists():
    Image.fromarray((m * 255).astype(np.uint8)).save(S / "region_mask_check.png")
print(f"detected '{name}': {int(m.sum())} px -> {S / 'region_mask_check.png'}")
