"""Try several object prompts with Dream2Flow's own GroundingDINO + SAM2 (Dream2Flow env).

Runs exactly the region selector create_3d_flow uses (same models, same 0.4 / 0.3
thresholds, same "first box wins" rule) on a scene's start image, once per prompt,
and saves an overlay per prompt so you can pick the phrase that finds the right object.

Example:
  python test_prompts.py --scene-dir $S --prompts "alphabet soup" "soup can" "red can"
Uses contrastive prompting: the other objects in the scene (distractors.txt, written by
export_scene.py) are added to the prompt so each box gets labeled with the phrase it matches;
the chosen box is the highest-scoring one labeled as the target. Prints every box with its
score, label, and (if object_mask.png exists) how much of the true target it covers.
Outputs in $S/prompt_tests/:  <prompt>.png  (blue = true target, yellow = boxes, red = chosen)
Then put the winning phrase in scene_data.yaml -> object_name.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from dream2flow.flow.region_selectors import GroundedRegionSelector, GroundedRegionSelectorConfig


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene-dir", required=True)
    p.add_argument("--image", default="camera_rgb.png", help="image in the scene dir to test on")
    p.add_argument("--prompts", nargs="+", required=True, help='phrases to try, e.g. "soup can" "red can"')
    p.add_argument("--box-threshold", type=float, default=0.4, help="Dream2Flow default: 0.4")
    p.add_argument("--text-threshold", type=float, default=0.3, help="Dream2Flow default: 0.3")
    p.add_argument("--distractors", default=None,
                   help='other objects, e.g. "tomato sauce. milk." (default: distractors.txt in the scene dir; '
                        'pass "" to disable)')
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    a = parse_args()
    scene = Path(a.scene_dir).expanduser().resolve()
    out = scene / "prompt_tests"
    out.mkdir(exist_ok=True)

    pil = Image.open(scene / a.image).convert("RGB")
    image = torch.from_numpy(np.array(pil)).float().div(255.0).to(a.device)

    cfg = GroundedRegionSelectorConfig(save_intermediate_results=False,
                                       grounding_dino_box_threshold=a.box_threshold,
                                       grounding_dino_text_threshold=a.text_threshold)
    selector = GroundedRegionSelector(cfg, device=a.device)

    gt_path = scene / "object_mask.png"
    gt = np.array(Image.open(gt_path).convert("L")) > 127 if gt_path.exists() else None

    if a.distractors is None:
        dfile = scene / "distractors.txt"
        a.distractors = dfile.read_text() if dfile.exists() else ""
    distractors = selector._parse_phrases(a.distractors)
    print(f"distractors: {distractors if distractors else 'none'}")

    for prompt in a.prompts:
        name = re.sub(r"[^a-zA-Z0-9]+", "_", prompt).strip("_") or "prompt"
        det = selector.detect(pil, prompt, distractors)
        boxes, scores = det["boxes"].cpu(), det["scores"].cpu()

        vis_img = pil.copy()
        if gt is not None:  # ground-truth target in blue
            v = np.array(vis_img).astype(np.float32)
            v[gt] = 0.6 * v[gt] + 0.4 * np.array([0, 0, 255])
            vis_img = Image.fromarray(v.astype(np.uint8))
        draw = ImageDraw.Draw(vis_img)
        draw.text((10, 10), f"prompt: {prompt}   (blue = true target, yellow = boxes, red = chosen)", fill="white")

        print(f"\n{prompt!r}: {len(boxes)} box(es) above {a.box_threshold}")
        for i, (b, sc, lab) in enumerate(zip(boxes.tolist(), scores.tolist(), det["labels"])):
            x0, y0, x1, y1 = [int(v) for v in b]
            hit = ""
            if gt is not None:
                inside = gt[max(y0, 0):y1, max(x0, 0):x1].sum() / max(gt.sum(), 1)
                hit = f"  covers {inside*100:3.0f}% of true target"
            owner = det["phrases"][det["owners"][i]] if det["owners"][i] is not None else "?"
            tag = "  <- CHOSEN" if i == det["chosen"] else ""
            print(f"   box {i}: score {sc:.2f}  label '{lab}' -> {owner}{hit}{tag}")
            chosen = i == det["chosen"]
            draw.rectangle(b, outline="red" if chosen else "yellow", width=3 if chosen else 2)
            draw.text((x0, max(y0 - 12, 0)), f"{sc:.2f} {lab}", fill="red" if chosen else "yellow")
        if det["chosen"] is None:
            print("   -> nothing chosen")
        else:
            print(f"   -> {det['reason']}")
        vis_img.save(out / f"{name}.png")
    print(f"\nimages in {out}")

if __name__ == "__main__":
    main()
