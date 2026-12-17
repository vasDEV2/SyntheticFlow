#!/usr/bin/env python
"""How reliable is GroundingDINO + SAM2 across the views of one run?  (any env with numpy + Pillow)

For every view folder of a run_views.sh output, compares Dream2Flow's detected mask (test/region_mask.png)
with the true mask of the task's object (src/object_mask.png, rendered by LIBERO), and reads which object
was picked in OBJECT=auto runs (src/detected_object.json).

A view counts as a correct detection when IoU >= 0.5 with the task object.
Writes dino_report.csv and dino_report.txt in the run folder.

  python dino_report.py $D2F/data/views_t2_i3_depth
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def mask(p):
    return np.array(Image.open(p).convert("L")) > 127 if p.exists() else None


def main(run):
    run = Path(run)
    meta0 = None
    rows = []
    for vd in sorted(run.glob("view[0-9][0-9]")):
        S, T = vd / "src", vd / "test"
        meta = json.loads((S / "libero_meta.json").read_text()) if (S / "libero_meta.json").exists() else {}
        meta0 = meta0 or meta
        det = mask(T / "region_mask.png")
        gt = mask(T / "object_mask.png")
        if gt is None:
            gt = mask(S / "object_mask.png")
        pick = json.loads((S / "detected_object.json").read_text()) if (S / "detected_object.json").exists() else {}
        iou = None
        if det is not None and gt is not None and det.shape == gt.shape:
            iou = float((det & gt).sum() / max((det | gt).sum(), 1))
        roll = json.loads((T / "libero_rollout.json").read_text()) if (T / "libero_rollout.json").exists() else {}
        tc = roll.get("target_check") or {}
        rows.append({
            "view": vd.name,
            "task_object": pick.get("task_object", meta.get("object")),
            "moved_object": meta.get("object"),
            "dino_picked": pick.get("best"),
            "dino_pick_iou": None if not pick else round(pick.get("best_iou", 0), 2),
            "mask_iou_vs_moved_object": None if iou is None else round(iou, 2),
            "detected_px": None if det is None else int(det.sum()),
            "true_px": None if gt is None else int(gt.sum()),
            "correct_detection": None if iou is None else iou >= 0.5,
            "success": tc.get("on_target", roll.get("success")) if roll else None,
        })
    if not rows:
        sys.exit(f"no view folders in {run}")
    with open(run / "dino_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    have = [r for r in rows if r["correct_detection"] is not None]
    ok = [r for r in have if r["correct_detection"]]
    lines = [f"run {run.name}: {len(rows)} views, prompt '{meta0.get('object_prompt', '?')}'",
             f"detection matches the moved object (IoU>=0.5): {len(ok)}/{len(have)}"]
    picks = [r["dino_picked"] for r in rows if r["dino_picked"] is not None]
    if picks:
        from collections import Counter
        task = rows[0]["task_object"]
        c = Counter(p or "nothing clear" for p in picks)
        lines.append(f"objects GroundingDINO picked (task object {task}): " +
                     ", ".join(f"{k} x{v}" for k, v in c.most_common()))
    for label, sel in [("correct detection", lambda r: r["correct_detection"] is True),
                       ("wrong detection", lambda r: r["correct_detection"] is False)]:
        g = [r for r in rows if sel(r) and r["success"] is not None]
        if g:
            lines.append(f"success with {label}: {sum(bool(r['success']) for r in g)}/{len(g)}")
    bad = [r for r in have if not r["correct_detection"]]
    if bad:
        lines.append("views with a wrong detection: " +
                     ", ".join(f"{r['view']} (IoU {r['mask_iou_vs_moved_object']})" for r in bad))
    (run / "dino_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    for r in sys.argv[1:] or ["."]:
        main(r)
