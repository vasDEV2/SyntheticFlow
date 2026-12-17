#!/usr/bin/env bash
# GroundingDINO + SAM2 on many LIBERO scenes from the default camera: which object does it segment?
# For each suite/task/init: export the scene (no grasp), run Dream2Flow's detector with the task's
# object name, and match the mask against every object's true mask (identify_object.py).
# Output: $OUT/<suite>_t<task>_i<init>/ + $OUT/dino_scan.csv / .txt (wrong detections listed).
#
#   bash dino_scan.sh                                   # libero_object tasks 0-9, inits 0-2
#   SUITES="libero_object libero_spatial" TASKS="0 1 2 3 4" INITS="0 1" bash dino_scan.sh
set -u
D2F=${D2F:-$HOME/scratch/d2f/dream2flow/Dream2Flow}
BRIDGE=${BRIDGE:-$HOME/scratch/d2f/dream2flow-libero}
ENV_LIBERO=${ENV_LIBERO:-libero}; ENV_D2F=${ENV_D2F:-dream2flow}
SUITES=${SUITES:-libero_object}; TASKS=${TASKS:-0 1 2 3 4 5 6 7 8 9}; INITS=${INITS:-0 1 2}
OUT=${OUT:-$D2F/data/dino_scan}
source "$(conda info --base)/etc/profile.d/conda.sh"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | cut -d, -f1)
mkdir -p "$OUT"

for SU in $SUITES; do for TK in $TASKS; do for IN in $INITS; do
    S="$OUT/${SU}_t${TK}_i${IN}"
    [ -f "$S/detected_object.json" ] && { echo "$S done"; continue; }
    rm -rf "$S"
    echo "[$(date +%H:%M:%S)] $SU task $TK init $IN"
    conda activate "$ENV_LIBERO"
    python "$BRIDGE/core/export_scene.py" --suite "$SU" --task-id "$TK" --init-idx "$IN" --out "$S" --no-grasp \
        > "$OUT/${SU}_t${TK}_i${IN}.export.log" 2>&1 || { echo "  export failed"; continue; }
    conda activate "$ENV_D2F"
    python "$BRIDGE/detection/detect_region.py" --scene-dir "$S" > "$S/detect.log" 2>&1 || { echo "  detect failed"; continue; }
    conda activate "$ENV_LIBERO"
    python "$BRIDGE/detection/identify_object.py" --scene-dir "$S" --mask region_mask_check.png --json detected_object.json \
        > "$S/identify.log" 2>&1 || { echo "  identify failed"; continue; }
    python -c "import json;d=json.load(open('$S/detected_object.json'));print('  task object', d['task_object'], '-> picked', d['best'], 'IoU %.2f' % d['best_iou'])"
done; done; done

conda activate "$ENV_D2F"
python - "$OUT" <<'EOF'
import csv, json, sys, yaml
from pathlib import Path
out = Path(sys.argv[1]); rows = []
for d in sorted(p for p in out.iterdir() if (p / "detected_object.json").exists()):
    j = json.loads((d / "detected_object.json").read_text())
    task_iou = next((r["iou"] for r in j["ranking"] if r["object"] == j["task_object"]), 0.0)
    prompt = yaml.safe_load((d / "scene_data.yaml").read_text())["object_name"]
    rows.append({"scene": d.name, "prompt": prompt, "task_object": j["task_object"], "picked": j["best"],
                 "picked_iou": round(j["best_iou"], 2), "iou_with_task_object": round(task_iou, 2),
                 "correct": task_iou >= 0.5})
with open(out / "dino_scan.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
bad = [r for r in rows if not r["correct"]]
lines = [f"{len(rows)} scenes, correct detection (IoU>=0.5 with the task object): {len(rows) - len(bad)}/{len(rows)}"]
lines += [f"  WRONG {r['scene']}: prompt '{r['prompt']}' -> {r['picked']} (IoU {r['picked_iou']}; task object IoU {r['iou_with_task_object']})" for r in bad]
(out / "dino_scan.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
EOF
