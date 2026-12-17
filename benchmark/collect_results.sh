#!/usr/bin/env bash
# Collect the small result files of every multi-view run into one zip for the report.
# Keeps summaries, logs and per-view JSON reports, plus a few overlay images; skips videos and tensors.
#
#   bash collect_results.sh                      # all runs under $D2F/data matching views_* and sp_*
#   bash collect_results.sh views_t2_i3_depth sp_t0_i0_auto   # only these runs
#   EXTRA="/path/to/wan_run"  bash collect_results.sh          # also an ad-hoc run folder (e.g. Wan videos)
set -u
D2F=${D2F:-$HOME/scratch/d2f/dream2flow/Dream2Flow}
DATA="$D2F/data"
STAMP=$(date +%m%d_%H%M)
DST="$HOME/report_results_$STAMP"
mkdir -p "$DST"

if [ $# -gt 0 ]; then RUNS=("$@"); else
    mapfile -t RUNS < <(cd "$DATA" && ls -d views_* sp_* 2>/dev/null)
fi
[ -n "${EXTRA:-}" ] && RUNS+=($EXTRA)

for R in "${RUNS[@]}"; do
    SRC="$R"; [ -d "$SRC" ] || SRC="$DATA/$R"
    [ -d "$SRC" ] || { echo "skip $R (not found)"; continue; }
    NAME=$(basename "$SRC")
    echo "== $NAME"
    ( cd "$SRC" && find . -maxdepth 4 -type f \( \
        -name 'summary.csv' -o -name 'summary.txt' -o -name 'views.json' -o -name 'run.log' \
        -o -name 'screen_views.log' -o -name '*.json' -o -name 'scene_data.yaml' \
        -o -name 'distractors.txt' -o -path '*/logs/*.log' \
        -o -name 'region_bbox*.png' -o -name 'region_mask*.png' -o -name 'object_mask.png' -o -name 'camera_rgb.png' -o -name 'dino_scan.*' -o -name 'flow_overlay*.png' \
        -o -name 'trajectory_compare*.png' -o -name 'depth_debug*.png' \) \
        -size -2M -print0 | tar --null -cf - -T - ) | ( mkdir -p "$DST/$NAME" && cd "$DST/$NAME" && tar -xf - )
    [ -f "$SRC/summary.txt" ] && head -1 "$SRC/summary.txt"
    # stills from every video in an ad-hoc folder (e.g. the Wan experiment): 6 frames each, 640 px wide
    if [ ! -f "$SRC/views.json" ]; then
        find "$SRC" -maxdepth 3 -name '*.mp4' -size -200M | while read -r M; do
            REL=${M#$SRC/}; FD="$DST/$NAME/frames/${REL%.mp4}"; mkdir -p "$FD"
            N=$(ffprobe -v error -count_packets -select_streams v:0 -show_entries stream=nb_read_packets -of csv=p=0 "$M" 2>/dev/null)
            [ -n "$N" ] && [ "$N" -gt 0 ] || continue
            for k in 0 1 2 3 4 5; do
                ffmpeg -nostdin -loglevel error -y -i "$M" -vf "select=eq(n\\,$(( (N - 1) * k / 5 ))),scale=640:-2" -frames:v 1 "$FD/f$k.png"
            done
        done
    fi
    # GroundingDINO reliability across the views of this run
    python "$(dirname "$0")/../detection/dino_report.py" "$SRC" > /dev/null 2>&1 && cp "$SRC"/dino_report.* "$DST/$NAME/" && sed -n 2p "$SRC/dino_report.txt"
done

# environment facts the report needs
{
  echo "date: $(date)"; echo "host: $(hostname)"
  nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null
  ( cd "$D2F" && git log -1 --oneline 2>/dev/null )
} > "$DST/env.txt"

cd "$HOME" && zip -qr "report_results_$STAMP.zip" "report_results_$STAMP"
echo
echo "-> $HOME/report_results_$STAMP.zip  ($(du -h "report_results_$STAMP.zip" | cut -f1))"
