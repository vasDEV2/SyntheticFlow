#!/bin/bash
# Run the LIBERO ground-truth-video experiment for several camera views, one after another.
#
# Per view:
#   1  export the scene from that camera                                  (libero env)
#   2  scene_data.yaml: "salad dressing" -> "salad dressing bottle"
#   3  synthetic lift/carry/lower flow + plan for it                      (dream2flow env)
#   4  run it in LIBERO, record rgb.mp4 + true depth/poses (the "video")  (libero env)
#   5  test scene = scene files + that video (no synthetic flow/plan)
#   6  3D flow on the video (METHOD: pnp | depth | depth_old), checks, depth/tracking report (dream2flow env)
#   7  plan on that flow                                                   (dream2flow env)
#   8  execute in LIBERO with lowering before release                      (libero env)
#   9  compare with the truth                                              (dream2flow env)
# At the end: $OUT/summary.csv (one row per view) and $OUT/summary.txt.
#
# Usage (inside an salloc GPU job, or with sbatch):
#   bash run_views.sh                      # 10 views, task 2 init 3
#   TASK=2 INIT=3 NVIEWS=10 bash run_views.sh
#   VIEWS="0 3 7" bash run_views.sh        # only these view numbers
#   SKIP_DONE=1 bash run_views.sh          # skip views that already finished (resume)
#   METHOD=depth bash run_views.sh         # SpaTrackerV2 video depth (RGB + known intrinsics) instead of PnP
#   METHOD=depth_old bash run_views.sh     # SpaTrackerV2 as upstream (BGR + guessed intrinsics), for comparison
#   METHOD=hybrid bash run_views.sh        # x, y from video depth + height from PnP (combine_flows.py)
#
#SBATCH -J d2f_views
#SBATCH -q coe-grade
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-node=h100:1
#SBATCH --mem-per-gpu=96G
#SBATCH --time=5:00:00
#SBATCH -o d2f_views_%j.log

set -u

# ---------------------------------------------------------------- settings (override from the shell)
D2F=${D2F:-$HOME/scratch/d2f/dream2flow/Dream2Flow}
BRIDGE=${BRIDGE:-$HOME/scratch/d2f/dream2flow-libero}
ENV_LIBERO=${ENV_LIBERO:-libero}
ENV_D2F=${ENV_D2F:-dream2flow}
SUITE=${SUITE:-libero_object}
TASK=${TASK:-2}
INIT=${INIT:-3}
TARGET=${TARGET:-basket_1}                       # where the object goes
NVIEWS=${NVIEWS:-10}
DIST=${DIST:-0.7}                                # camera distance(s) from the look-at point (m), e.g. "0.65,0.75"
AZIMUTHS=${AZIMUTHS:--45,-30,-15,0,15,30,45}     # candidate angles around the front (deg)
ELEVATIONS=${ELEVATIONS:-35,45,55,65,75}         # candidate heights (deg above the table)
SCREEN_ONLY=${SCREEN_ONLY:-0}                    # 1 = choose the views and stop (for splitting runs over jobs)
MAX_LOS=${MAX_LOS:-1.0}                          # keep views whose carry motion is mostly across the image:
                                                 #   share along the line of sight <= MAX_LOS (e.g. 0.5); 1 = off
LOS_EXTRA=${LOS_EXTRA:-0}                        # of the NVIEWS, this many have the most line-of-sight motion
                                                 #   (expected depth failures, to show them)
MIN_VISIBLE=${MIN_VISIBLE:-0.7}                  # share of the object that must stay visible while carried
VIEWS=${VIEWS:-}                                 # e.g. "0 3 7"; empty = all
# flow method: pnp (create_3d_flow_pnp, stop rules) | depth (original Dream2Flow SpaTrackerV2 video depth with
# patch 0005: RGB input + known intrinsics) | depth_old (same, but upstream's BGR input + guessed intrinsics)
METHOD=${METHOD:-pnp}; export METHOD
# | hybrid (both flows, then combine_flows.py: x, y from the depth flow, height from the PnP flow)
case "$METHOD" in pnp) SUFFIX="" ;; depth) SUFFIX="_depth" ;; depth_old) SUFFIX="_depth_old" ;; hybrid) SUFFIX="_hybrid" ;;
    *) echo "METHOD must be pnp, depth, depth_old or hybrid"; exit 1 ;; esac
OUT=${OUT:-$D2F/data/views_t${TASK}_i${INIT}${SUFFIX}}
RENAME_FROM=${RENAME_FROM:-salad dressing}
RENAME_TO=${RENAME_TO:-salad dressing bottle}
SKIP_DONE=${SKIP_DONE:-0}
OBJECT=${OBJECT:-}; export OBJECT                               # object the robot moves: empty = the task's object,
                                                 #   a name (e.g. akita_black_bowl_2), or "auto" = whichever object
                                                 #   GroundingDINO picks for the prompt in that view (re-exported per view)
VIDEO_DIR=${VIDEO_DIR:-}                         # folder of generated videos view00.mp4, view01.mp4 ...: flow runs on
                                                 #   these instead of the LIBERO ground-truth video (views without one are skipped)
VIEWS_FROM=${VIEWS_FROM:-}                       # reuse the camera views of an earlier run folder (its views.json)
GT_MASK=${GT_MASK:-0}                            # 1 = use the scene's true object mask instead of GroundingDINO+SAM2
                                                 #     (needed when the scene has look-alike objects, e.g. two black
                                                 #     bowls in LIBERO-Spatial)
LOWER=${LOWER:-0.3}                              # --lower-before-release for the test run
FLOW_ARGS=${FLOW_ARGS:-}                         # extra args for the flow step, e.g. "--occlusion-margin 6" (pnp)

# ---------------------------------------------------------------- environment helpers
if [ -z "${ACTIVATE_LIBERO:-}" ]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    use_libero() { conda deactivate >/dev/null 2>&1; conda activate "$ENV_LIBERO"; }
    use_d2f()    { conda deactivate >/dev/null 2>&1; conda activate "$ENV_D2F"; }
else                                             # for testing without conda
    use_libero() { eval "$ACTIVATE_LIBERO"; }
    use_d2f()    { eval "$ACTIVATE_D2F"; }
fi
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | cut -d, -f1)
export PYTHONUNBUFFERED=1

mkdir -p "$OUT"
LOG="$OUT/run.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
# run a step: name, logfile, timeout (s), command...
step() {
    local name=$1 logf=$2 tmo=$3; shift 3
    say "  $name"
    if ! timeout -k 10 "$tmo" "$@" >"$logf" 2>&1; then
        say "  FAILED: $name (see $logf)"; tail -5 "$logf" | sed 's/^/      /' | tee -a "$LOG"
        return 1
    fi
}

say "task $SUITE/$TASK init $INIT -> $OUT   (node $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-?})"

# ---------------------------------------------------------------- 0. camera views without occlusion
# One probe rollout of the same task (export, synthetic lift/carry/lower, plan, run) saves the sim state of
# every frame. screen_views.py re-renders those states from candidate cameras (+-45 deg around the front,
# several heights, DIST m away) and keeps the NVIEWS views in which the object stays most visible while it
# is carried (>= MIN_VISIBLE of it in every frame, never leaving the image).
PROBE="$OUT/_probe"
if [ -n "$VIEWS_FROM" ] && [ ! -f "$OUT/views.json" ]; then cp "$VIEWS_FROM/views.json" "$OUT/views.json" && say "views from $VIEWS_FROM"; fi
OBJFLAG=""; [ -n "$OBJECT" ] && [ "$OBJECT" != auto ] && OBJFLAG="--object $OBJECT"
if [ ! -f "$OUT/views.json" ]; then
    rm -rf "$PROBE"
    use_libero
    step "probe export" "$OUT/probe_export.log" 900 python "$BRIDGE/core/export_scene.py" --suite "$SUITE" --task-id "$TASK" \
        --init-idx "$INIT" --out "$PROBE" $OBJFLAG \
        || { say "probe export failed; stopping"; exit 1; }
    # the probe uses the suite's own agentview camera; the object must be visible in it
    grep -q " 0 mask px" "$OUT/probe_export.log" && { say "probe: object not visible in the probe camera; stopping"; exit 1; }
    use_d2f
    step "probe synthetic flow" "$OUT/probe_flow.log" 600 python "$BRIDGE/flow/make_test_flow.py" --scene-dir "$PROBE" \
        --target "$TARGET" --above-target 0.08 --lift 0.15 --frames 120 || { say "probe flow failed; stopping"; exit 1; }
    ( cd "$D2F" && step "probe plan" "$OUT/probe_plan.log" 1800 python -m dream2flow.scripts.plan_and_visualize_flow \
        --scene-dir "$PROBE" --camera-name agentview < /dev/null ) || { say "probe plan failed; stopping"; exit 1; }
    use_libero
    step "probe rollout (sim states)" "$OUT/probe_record.log" 1800 python -u "$BRIDGE/core/execute_plan.py" --scene-dir "$PROBE" \
        --record-approach --video probe.mp4 --video-size 320x180 --save-states states.npy --lower-before-release 0.25 \
        || { say "probe rollout failed; stopping"; exit 1; }
    step "screen camera views" "$OUT/screen_views.log" 3600 python "$BRIDGE/benchmark/screen_views.py" --scene-dir "$PROBE" \
        --states states.npy --target "$TARGET" --out "$OUT/views.json" --keep "$NVIEWS" --dist "$DIST" \
        --min-visible "$MIN_VISIBLE" --azimuths="$AZIMUTHS" --elevations="$ELEVATIONS" \
        --max-los "$MAX_LOS" --los-extra "$LOS_EXTRA" \
        || { say "view screening failed; stopping"; exit 1; }
    grep -E "carry:|carry motion|only|chose|  view " "$OUT/screen_views.log" | tee -a "$LOG"
fi
use_libero
cat "$OUT/views.json" | python -c "import json,sys;d=json.load(sys.stdin);[print(f\"  view {v['view']}: az {v['azimuth_deg']} el {v['elevation_deg']} pos {v['pos']} carry visible min {v.get('min_visible')}\") for v in d['views']]" | tee -a "$LOG"

[ "$SCREEN_ONLY" = 1 ] && { say "views chosen -> $OUT/views.json (SCREEN_ONLY=1, stopping)"; exit 0; }
ALL=$(python -c "import json;print(' '.join(str(v['view']) for v in json.load(open('$OUT/views.json'))['views']))")
[ -n "$VIEWS" ] && ALL="$VIEWS"

# ---------------------------------------------------------------- per view
for V in $ALL; do
    VD="$OUT/view$(printf %02d $V)"; S="$VD/src"; T="$VD/test"; L="$VD/logs"
    if [ "$SKIP_DONE" = 1 ] && [ -f "$T/trajectory_compare.json" ]; then say "view $V: done already, skipping"; continue; fi
    rm -rf "$VD"; mkdir -p "$L"
    read POS LOOK < <(python -c "import json;v=[v for v in json.load(open('$OUT/views.json'))['views'] if v['view']==$V][0];print(','.join(map(str,v['pos'])),','.join(map(str,v['lookat'])))")
    say "=== view $V   camera $POS -> $LOOK"

    # 1. export from this camera
    use_libero
    step "1 export" "$L/1_export.log" 900 python "$BRIDGE/core/export_scene.py" --suite "$SUITE" --task-id "$TASK" \
        --init-idx "$INIT" --out "$S" --camera-pos=$POS --camera-lookat=$LOOK $OBJFLAG || continue
    if [ "$OBJECT" = auto ]; then
        # which object does GroundingDINO pick in this view? move that one
        python - "$S/scene_data.yaml" "$RENAME_FROM" "$RENAME_TO" <<'PYEOF'
import sys
p, a, b = sys.argv[1:]
s = open(p).read()
if a != b:
    s = s.replace(b, "\x00").replace(a, b).replace("\x00", b)
open(p, "w").write(s)
PYEOF
        use_d2f
        step "1b detect (GroundingDINO)" "$L/1b_detect.log" 900 python "$BRIDGE/detection/detect_region.py" --scene-dir "$S" || continue
        use_libero
        step "1c which object" "$L/1c_identify.log" 600 python "$BRIDGE/detection/identify_object.py" --scene-dir "$S" \
            --mask region_mask_check.png --json detected_object.json || continue
        PICK=$(python -c "import json;d=json.load(open('$S/detected_object.json'));print(d['best'] if d['best_iou']>=0.3 else '')")
        TOBJ=$(python -c "import json;print(json.load(open('$S/libero_meta.json'))['object'])")
        say "  GroundingDINO picked: ${PICK:-nothing clear} (task object $TOBJ)"
        if [ -n "$PICK" ] && [ "$PICK" != "$TOBJ" ]; then
            mv "$S" "$S.first" && step "1d re-export for $PICK" "$L/1d_export.log" 900 python "$BRIDGE/core/export_scene.py" \
                --suite "$SUITE" --task-id "$TASK" --init-idx "$INIT" --out "$S" --camera-pos=$POS --camera-lookat=$LOOK \
                --object "$PICK" || continue
            cp "$S.first"/{region_mask_check.png,region_bbox_check.png,detected_object.json} "$S/" 2>/dev/null; rm -rf "$S.first"
        fi
    fi
    MPX=$(python -c "import json;print(json.load(open('$S/libero_meta.json'))['mask_pixels'])")
    if [ "$MPX" -lt 300 ]; then say "  object hardly visible from this view ($MPX px), skipping"; continue; fi

    # 2. object name in scene_data.yaml
    python - "$S/scene_data.yaml" "$RENAME_FROM" "$RENAME_TO" <<'EOF'
import re, sys
p, a, b = sys.argv[1:]
s = open(p).read()
s2 = s
if a != b:                                     # protect text that already says b, so it isn't renamed twice
    s2 = s2.replace(b, "\x00").replace(a, b).replace("\x00", b)
open(p, "w").write(s2)
print("    " + "\n    ".join(l for l in s2.splitlines() if l.startswith(("instruction", "object_name"))))
EOF

    # 3. synthetic motion into the target + its plan
    use_d2f
    step "3a synthetic flow" "$L/3a_test_flow.log" 600 python "$BRIDGE/flow/make_test_flow.py" --scene-dir "$S" \
        --target "$TARGET" --above-target 0.08 --lift 0.15 --frames 120 || continue
    ( cd "$D2F" && step "3b plan synthetic" "$L/3b_plan_src.log" 1800 python -m dream2flow.scripts.plan_and_visualize_flow \
        --scene-dir "$S" --camera-name agentview < /dev/null ) || continue

    # 4. record the ground-truth video
    use_libero
    step "4 record GT video" "$L/4_record.log" 1800 python -u "$BRIDGE/core/execute_plan.py" --scene-dir "$S" --record-approach \
        --video rgb.mp4 --video-size 1280x720 --save-gt --lower-before-release 0.25 --target-object "$TARGET" || continue
    GTOK=$(python -c "import json;d=json.load(open('$S/libero_rollout.json'));t=d.get('target_check') or {};print(d['success'], '| on target:', t.get('on_target'))")
    say "  GT video: LIBERO success $GTOK"

    # 5. test scene
    mkdir -p "$T"
    for f in camera_rgb.png initial_depth.pt camera_calibration_info.json scene_data.yaml libero_meta.json init_state.npy \
             grasp_state.npy object_mask.png robot_mask.png initial_joints.txt distractors.txt rgb.mp4 \
             gt_depth_frames.pt gt_object_masks.npz gt_object_poses.npy gt_info.json; do
        [ -f "$S/$f" ] && cp "$S/$f" "$T/"
    done
    if [ -n "$VIDEO_DIR" ]; then
        # generated video in place of the ground truth; GT-motion files no longer match it, so drop them
        GV="$VIDEO_DIR/view$(printf %02d $V).mp4"
        [ -f "$GV" ] || { say "  no generated video $GV; skipping view"; continue; }
        ffmpeg -y -loglevel error -i "$GV" -vf scale=1280:720 -an -c:v libx264 -pix_fmt yuv420p "$T/rgb.mp4" \
            || { say "  could not read $GV; skipping view"; continue; }
        cp "$GV" "$T/generated_original.mp4"
        rm -f "$T"/gt_depth_frames.pt "$T"/gt_object_masks.npz "$T"/gt_object_poses.npy "$T"/gt_info.json
        say "  using generated video $GV"
    fi

    # 6. 3D flow on the recorded video + checks
    use_d2f
    if [ "$GT_MASK" = 1 ]; then export D2F_GT_MASK="$T/object_mask.png"; else unset D2F_GT_MASK; fi
    if [ "$METHOD" = pnp ]; then
        ( cd "$D2F" && step "6a PnP flow" "$L/6a_flow.log" 2400 python -m dream2flow.scripts.create_3d_flow_pnp \
            --scene-dir "$T" --camera-name agentview $FLOW_ARGS ) || continue
        grep -E "flow ENDED|occlusion starts|object never|\[pnp\]" "$L/6a_flow.log" | sed 's/^/    /' | tee -a "$LOG"
        CHECKS="python view_masks.py --scene-dir '$T' && python view_flow.py --scene-dir '$T'"
    elif [ "$METHOD" = hybrid ]; then
        ( cd "$D2F" && step "6a depth flow (for x, y)" "$L/6a_flow_depth.log" 2400 bash -c \
            "python -m dream2flow.scripts.create_3d_flow --scene-dir '$T' --camera-name agentview \
             --video-generation-method 'local file' --video-path rgb.mp4 --depth-mode generate \
             --output-path '$T/object_flow_result_depth.pt' < /dev/null; test -f '$T/object_flow_result_depth.pt'" ) || continue
        ( cd "$D2F" && step "6a PnP flow (for height)" "$L/6a_flow.log" 2400 python -m dream2flow.scripts.create_3d_flow_pnp \
            --scene-dir "$T" --camera-name agentview --output-path object_flow_result_pnp.pt $FLOW_ARGS ) || continue
        step "6a combine flows" "$L/6a_combine.log" 300 python "$BRIDGE/flow/combine_flows.py" --scene-dir "$T" || continue
        grep -E "flow ENDED|\[spatracker\]" "$L/6a_flow_depth.log" "$L/6a_flow.log" | sed 's/^.*log://; s/^/    /' | tee -a "$LOG"
        sed -n '1,8p' "$L/6a_combine.log" | sed 's/^/    /' | tee -a "$LOG"
        CHECKS="python view_flow.py --scene-dir '$T'"
    else
        OLDFLAGS=""; [ "$METHOD" = depth_old ] && OLDFLAGS="--spatracker-bgr --spatracker-predicted-intrinsics"
        ( cd "$D2F" && step "6a depth flow ($METHOD)" "$L/6a_flow.log" 2400 bash -c \
            "python -m dream2flow.scripts.create_3d_flow --scene-dir '$T' --camera-name agentview \
             --video-generation-method 'local file' --video-path rgb.mp4 --depth-mode generate $OLDFLAGS $FLOW_ARGS \
             < /dev/null; test -f '$T/object_flow_result.pt'" ) || continue   # an EOFError at the viewer prompt is fine
        grep -E "\[spatracker\]|\[calib\]|Scale:" "$L/6a_flow.log" | sed 's/^/    /' | tee -a "$LOG"
        CHECKS="python view_flow.py --scene-dir '$T'"
    fi
    cp "$L/6a_flow.log" "$T/flow_log.txt"
    step "6b check videos" "$L/6b_views.log" 900 bash -c "cd '$BRIDGE' && $CHECKS"
    step "6c depth/track report" "$L/6c_debug.log" 900 python "$BRIDGE/analysis/debug_depth.py" --scene-dir "$T"
    python -c "import json;s=json.load(open('$T/depth_report.json'))['summary'];print('    3D point err median %s cm, object depth err median %s cm, track err median %s px' % tuple(None if s.get(k) is None else round(s[k],1) for k in ('point_err_3d_cm_median','object_depth_err_cm_median','track_err_px_median')))" 2>/dev/null | tee -a "$LOG"

    # 7. plan on the flow
    ( cd "$D2F" && step "7 plan" "$L/7_plan.log" 1800 python -m dream2flow.scripts.plan_and_visualize_flow \
        --scene-dir "$T" --camera-name agentview < /dev/null ) || continue
    step "7b diagnose plan" "$L/7b_diag.log" 600 python "$BRIDGE/analysis/diagnose_plan.py" --scene-dir "$T"

    # 8. execute
    use_libero
    step "8 execute" "$L/8_execute.log" 1800 python -u "$BRIDGE/core/execute_plan.py" --scene-dir "$T" --video rollout_rt.mp4 \
        --lower-before-release "$LOWER" --target-object "$TARGET" || continue
    tail -4 "$L/8_execute.log" | sed 's/^/    /' | tee -a "$LOG"

    # 9. compare with the truth
    use_d2f
    step "9 compare" "$L/9_compare.log" 600 python "$BRIDGE/analysis/compare_trajectories.py" --scene-dir "$T"
done

# ---------------------------------------------------------------- summary
use_d2f
python - "$OUT" <<'EOF'
import csv, json, sys
from pathlib import Path
out = Path(sys.argv[1])
views = json.load(open(out / "views.json"))["views"]
def j(p):
    try: return json.load(open(p))
    except Exception: return None
rows = []
for v in views:
    vd = out / f"view{v['view']:02d}"
    if not vd.exists():
        continue
    S, T = vd / "src", vd / "test"
    meta, gt, rep = j(S / "libero_meta.json"), j(S / "libero_rollout.json"), j(T / "pnp_report.json")
    roll, cmp = j(T / "libero_rollout.json"), j(T / "trajectory_compare.json")
    dr = ((j(T / "depth_report.json") or {}).get("summary") or {})
    cr = ((j(T / "combine_report.json") or {}).get("error_vs_truth") or {})
    cv = lambda n, k: None if n not in cr else round(cr[n][k], 1)
    spt = j(T / "spatracker_info.json") or {}
    r1 = lambda k: None if dr.get(k) is None else round(dr[k], 1)
    end = (rep or {}).get("summary", {}).get("ended_early") or {}
    cs = (cmp or {}).get("summary", {})
    rows.append({
        "view": v["view"], "azimuth": v["azimuth_deg"], "elevation": v["elevation_deg"], "distance": v.get("distance_m"),
        "camera_pos": " ".join(map(str, v["pos"])),
        "object_mask_px": (meta or {}).get("mask_pixels"),
        "carry_visible_min": v.get("min_visible"), "placing_visible_min": v.get("placing_min_visible"),
        "los_share": v.get("los_share"), "view_group": v.get("group"),
        "gt_video_success": (gt or {}).get("success"),
        "flow_frames": (rep or {}).get("summary", {}).get("frames"),
        "video_frames": (rep or {}).get("summary", {}).get("video_frames"),
        "flow_end_kind": end.get("kind"), "occlusion_onset": end.get("onset_frame"),
        "occlusion_signal": end.get("signal"),
        "pos_err_median_cm": round(cs["position_error_cm"]["median"], 1) if cs else None,
        "pos_err_final_cm": round(cs["position_error_cm"]["final"], 1) if cs else None,
        "rot_err_median_deg": round(cs["orientation_error_deg"]["median"], 1) if cs else None,
        "method": __import__("os").environ.get("METHOD", "pnp"),
        "video": "generated" if (T / "generated_original.mp4").exists() else "libero_gt",
        "spatracker_input": f"{spt.get('colour_order','')} / {spt.get('intrinsics','')}" if spt else None,
        "depth_scale": r1("depth_scale"),
        "point_err_3d_cm_median": r1("point_err_3d_cm_median"),
        "object_depth_err_cm_median": r1("object_depth_err_cm_median"),
        "depth_err_at_true_pixel_cm_median": r1("depth_err_at_true_pixel_cm_median"),
        "track_err_px_median": r1("track_err_px_median"),
        "max_lift_cm_flow_vs_true": f"{r1('flow_max_lift_cm')} / {r1('true_max_lift_cm')}",
        "hybrid_xy_err_cm": cv("hybrid", "xy_median_cm"), "hybrid_z_err_cm": cv("hybrid", "z_median_cm"),
        "hybrid_3d_err_cm": cv("hybrid", "3d_median_cm"), "depth_3d_err_cm": cv("depth", "3d_median_cm"),
        "pnp_3d_err_cm": cv("pnp", "3d_median_cm"),
        "libero_success": (roll or {}).get("success"),
        "moved_object": (meta or {}).get("object"),
        "on_target": ((roll or {}).get("target_check") or {}).get("on_target"),
        "object_final_base": " ".join(f"{x:.3f}" for x in (roll or {}).get("object_final_base", [])) or None,
        "stopped_at": "done" if roll else next((s for s, f in [("export", S / "libero_meta.json"),
                       ("gt video", S / "rgb.mp4"), ("flow", T / "object_flow_result.pt"),
                       ("plan", T / "trajectory_optimization_plan.pt")] if not f.exists()), "execute"),
    })
if rows:
    ok_key = "on_target" if __import__("os").environ.get("OBJECT") else "libero_success"
    for r in rows:
        r["success"] = r.get(ok_key)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    ok = sum(1 for r in rows if r["success"])
    lines = [f"{len(rows)} views run ({rows[0]['method']}), success ({ok_key}) {ok}/{len(rows)}", ""]
    for r in rows:
        lines.append(f"view {r['view']:2d} az {r['azimuth']:>6} el {r['elevation']:>5} d {r.get('distance')} vis {r['carry_visible_min']}: success={r['success']} obj={r['moved_object']}  "
                     f"flow {r['flow_frames']}/{r['video_frames']} ({r['flow_end_kind']}, onset {r['occlusion_onset']})  "
                     f"3D pt err {r['point_err_3d_cm_median']} cm  plan err median {r['pos_err_median_cm']} cm "
                     f"final {r['pos_err_final_cm']} cm  [{r['stopped_at']}]")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n-> {out / 'summary.csv'}")
EOF
say "all done -> $OUT/summary.csv"
