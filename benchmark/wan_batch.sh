#!/usr/bin/env bash
# Generate one Wan 2.2 TI2V-5B video per camera view of a finished run_views.sh run.
# Conditioning image = that view's first frame (viewXX/src/camera_rgb.png); prompt = the task instruction
# from its scene_data.yaml (or PROMPT). Output: $GEN/view00.mp4, view01.mp4, ... -> use as VIDEO_DIR.
#
#   RUN=$D2F/data/views_t2_i3_depth GEN=$D2F/data/wan_t2_i3 VIEWS="0 1 2 3 4 5 6 7 8 9" bash wan_batch.sh
#
# Adjust WAN_CMD if your earlier Wan command used other flags (size, offload, steps, seed).
set -u
RUN=${RUN:?finished run folder}; GEN=${GEN:?output folder}
WAN_REPO=${WAN_REPO:-$HOME/scratch/d2f/Wan2.2}
WAN_CKPT=${WAN_CKPT:-$WAN_REPO/Wan2.2-TI2V-5B}
SEED=${SEED:-42}
VIEWS=${VIEWS:-$(cd "$RUN" && ls -d view[0-9][0-9] | sed 's/view0*//; s/^$/0/' | tr '\n' ' ')}
mkdir -p "$GEN"
for V in $VIEWS; do
    N=$(printf %02d "$V"); IMG="$RUN/view$N/src/camera_rgb.png"
    [ -f "$IMG" ] || { echo "view $N: no first frame, skip"; continue; }
    [ -f "$GEN/view$N.mp4" ] && { echo "view $N: done"; continue; }
    P=${PROMPT:-$(python -c "import yaml;print(yaml.safe_load(open('$RUN/view$N/src/scene_data.yaml'))['instruction'])")}
    echo "[$(date +%H:%M:%S)] view $N: $P"
    ( cd "$WAN_REPO" && python generate.py --task ti2v-5B --size 1280*704 --ckpt_dir "$WAN_CKPT" \
        --offload_model True --convert_model_dtype --t5_cpu --base_seed "$SEED" \
        --image "$IMG" --prompt "$P" --save_file "$GEN/view$N.mp4" ) > "$GEN/view$N.log" 2>&1 \
        || { echo "  failed, see $GEN/view$N.log"; continue; }
    echo "$N	$SEED	$P" >> "$GEN/prompts.tsv"
done
ls "$GEN"/*.mp4 2>/dev/null | wc -l | xargs echo "videos in $GEN:"
