# Dream2Flow × LIBERO

Dream2Flow ([code](https://github.com/KDharmarajanDev/Dream2Flow), [paper](https://arxiv.org/abs/2512.24766)) has no LIBERO support. This folder adds a bridge:

```
LIBERO task ──export_scene.py──▶ scene dir ──create_3d_flow──▶ object_flow_result.pt
   ▲          (720p RGB-D, calib,            (Veo video, SpaTrackerV2 depth,
   │           grasp, start joints)           GroundingDINO+SAM2, CoTracker)
   │                                                   │
   └──────────execute_plan.py◀──plan_and_visualize_flow┘
          (OSC replay in LIBERO,      trajectory_optimization_plan.pt
           release, task success)
```

Tested on LIBERO-Object task 0 (soup → basket) and LIBERO-Spatial task 0 (bowl → plate). Both use a synthetic flow (see step 6), and LIBERO reports success on both.

## Repository layout

```
core/        LIBERO <-> Dream2Flow bridge: scene export, plan execution, shared utilities
  libero_utils.py  export_scene.py  execute_plan.py  make_robot_mask.py
flow/        synthetic / edited object flows
  make_test_flow.py  truncate_flow.py  combine_flows.py  make_oracle_video.py
benchmark/   multi-view experiment runner and helpers
  run_views.sh  screen_views.py  wan_batch.sh  collect_results.sh
detection/   GroundingDINO + SAM2 checks
  detect_region.py  identify_object.py  test_prompts.py  dino_report.py  dino_scan.sh
analysis/    plots and diagnostics
  compare_trajectories.py  compare_flow.py  diagnose_plan.py  debug_depth.py  view_flow.py  view_masks.py
patches/     changes to Dream2Flow (apply with apply_patches.sh)
```

Set `BRIDGE` to this repository's root; scripts call each other as `$BRIDGE/<folder>/<script>`.
Run commands from the repository root, e.g. `python core/export_scene.py ...`.

## 1. Two environments

The two projects need conflicting dependency versions: LIBERO pins robosuite 1.4 and numpy<2, while Dream2Flow needs current torch, jax and sam2. Keep them in separate envs. They only exchange files.

**LIBERO env**
```bash
conda create -n libero python=3.10 -y && conda activate libero
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
pip install "robosuite==1.4.0" "mujoco==3.2.3" "bddl==1.0.1" "numpy<2" easydict cloudpickle \
    "gym==0.25.2" future matplotlib pyyaml pillow imageio imageio-ffmpeg h5py scipy termcolor numba torch
# compat mode: a plain `pip install -e` leaves `import libero` broken with recent setuptools
pip install -e LIBERO --no-deps --config-settings editable_mode=compat
echo N | python -c "import libero.libero"      # writes ~/.libero/config.yaml non-interactively
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl      # headless rendering (use osmesa if no EGL)
```

**Dream2Flow env**: follow the upstream README (conda env `dream2flow`, `pip install -e ".[planner]"`, CoTrackerV3 and SpaTrackerV2 into `deps/`, torch-cluster, HF data). Then apply the planner fix:
```bash
cd Dream2Flow && git apply /path/to/dream2flow-libero/patches/0001-planner-nan-grad.patch
```
> Without this patch the trajectory optimizer returns a plan that never moves. At t=0 every particle sits exactly on its target, the gradient of `jnp.linalg.norm` at 0 is NaN, and every solver step is rejected. The patch adds an epsilon. It's worth reporting upstream.

For video generation, put `GEMINI_API_KEY=...` in `Dream2Flow/.env` (Veo 3.1). GroundingDINO, SAM2, CoTracker and SpaTrackerV2 need a CUDA GPU.

## 2. Export a LIBERO scene (LIBERO env)
```bash
python core/export_scene.py --suite libero_object --task-id 0 --init-idx 0 \
    --out /path/to/Dream2Flow/data/libero_object_t0
```
What it does:
- Renders `agentview` at **1280×720**: RGB, metric depth and a ground-truth object mask. Dream2Flow resizes all depth to 1280×720 to match Veo's output, so LIBERO's native 128×128 won't work.
- Writes the camera intrinsics, plus extrinsics as camera→**robot base (`panda_link0`)** in OpenCV axes. The planner works in the URDF root frame, not the MuJoCo world frame.
- Sets `instruction` to the LIBERO language goal and `object_name` to a GroundingDINO prompt derived from the object (`alphabet_soup_1` → "alphabet soup"). Override with `--instruction` or `--object-prompt`, and pick a different object with `--object`.
- Runs a **scripted top-down grasp**. The planner assumes the object is already held rigidly at the start pose, as in the paper. The script tries the object's center and then rim points (for bowls and plates) at two yaws, and checks each with a 5 cm lift. It saves the post-grasp sim state and the 8 start joints (7 arm + finger) to `scene_data.yaml: robot_start_joints`.
  > Upstream's `plan_and_visualize_flow` never actually reads `initial_joints.txt`, because its built-in default always takes precedence. So the joints go in `scene_data.yaml`.
- Prints sanity checks: whether the unprojected mask lands on the object (expect about 1–2 cm), and whether the grasp passed.

## 3. Create the 3D flow (Dream2Flow env, GPU)
```bash
cd Dream2Flow
python -m dream2flow.scripts.create_3d_flow --scene-dir data/libero_object_t0 \
    --camera-name agentview --video-generation-method "veo 3" --depth-mode generate
```
Use `generate` depth mode: for a generated video there are no ground-truth depth frames. SpaTrackerV2 depth is scale-calibrated against the exact sim `initial_depth.pt`. Open `http://localhost:8080` and check that the flow follows the object.

## 4. Plan
```bash
python -m dream2flow.scripts.plan_and_visualize_flow --scene-dir data/libero_object_t0
```
Without a `trajectory_optimization_config.yaml` in the scene dir, the planner falls back to the dataclass defaults (50 timesteps), not the packaged YAML (100). Copy `dream2flow/configs/trajectory_optimizer_default.yaml` into the scene dir to change that.

## 5. Execute in LIBERO (LIBERO env)
```bash
python core/execute_plan.py --scene-dir /path/to/Dream2Flow/data/libero_object_t0 --video rollout.mp4
```
This restores the grasp state and has the grip site follow the plan **relative to its first waypoint**, using LIBERO's default OSC_POSE controller. The URDF TCP sits 7 mm and 90° of yaw away from robosuite's grip site, and that offset cancels out under relative motion. At the end the gripper opens and backs off (`--no-release` to skip). The script prints LIBERO's `check_success()` and writes `libero_rollout.json`.

## 6. Sanity checks without a GPU or video model
**Synthetic flow** (Dream2Flow env). This tests frames, planner and executor:
```bash
python flow/make_test_flow.py --scene-dir data/libero_object_t0 --target basket_1
python flow/make_test_flow.py --scene-dir data/libero_spatial_t0 --target plate_1 --above-target 0.06
```
**Oracle video from a LIBERO demo.** This tests the perception stack in `local file` + `playback` mode with real depth:
```bash
python LIBERO/benchmark_scripts/download_libero_datasets.py --datasets libero_object --use-huggingface
python core/export_scene.py --suite libero_object --task-id 0 --out .../libero_object_t0_demo \
    --demo-hdf5 LIBERO/libero/datasets/libero_object/<task>_demo.hdf5 --demo-idx 0
python -m dream2flow.scripts.create_3d_flow --scene-dir data/libero_object_t0_demo \
    --camera-name agentview --video-generation-method "local file" --depth-mode playback
```

## Limitations
- **Movable objects only.** Articulated fixtures (drawers, microwave and stove knobs) aren't grasped by the script. Pass `--no-grasp` and supply your own grasp state.
- **Veo isn't trained on LIBERO renders.** Expect object morphing or camera motion in some videos; the paper's top failure mode is the video itself. Generate a few videos and keep the good ones.
- **Per-object grasp tuning.** Some objects need `--grasp-depth`, `--grasp-offset dx,dy` or `--grasp-yaw`.
- **No RL rewards yet.** Dream2Flow's RL reward code isn't released (it's on their TODO list), so this bridge covers the trajectory-optimization path only.
- **torch ≥ 2.6.** These scripts load LIBERO init states with `weights_only=False`. LIBERO's own `get_task_init_states` still fails on new torch if you use it elsewhere.

## Debugging depth and tracking
Apply `patches/0003-save-depth-and-tracking-debug-outputs.patch` to Dream2Flow (always-fresh
`depth_frames.pt` / `tracks_2d.pt`, plus `tracks_visibility.pt` and `depth_calibration.json`).
For a LIBERO test video, record ground truth alongside it:
`python core/execute_plan.py --scene-dir $S --record-approach --video rgb.mp4 --video-size 1280x720 --save-gt`.
After `create_3d_flow`, run `python analysis/debug_depth.py --scene-dir $S` (Dream2Flow env) for
`depth_debug.mp4`, `depth_report.png` and `depth_report.json`. Works without ground truth too
(Wan videos): then it reports frame-0 depth error, background drift and rigidity residual.

## PnP flow variant (no video depth)
`patches/0004-pnp-flow-variant.patch` adds `dream2flow/flow/generators/pnp_flow_generator.py` and
`dream2flow/scripts/create_3d_flow_pnp.py`; the original pipeline is untouched. Same detection,
point selection and CoTracker tracking, but 3D comes from the first-frame depth plus a per-frame
rigid pose solved with PnP + RANSAC (as in Track2Act, ECCV 2024, and AVDC, ICLR 2024). Tracks that
stay RANSAC outliers for 3 frames are dropped; frames without a pose are interpolated or held.
`python -m dream2flow.scripts.create_3d_flow_pnp --scene-dir $S --camera-name agentview`
then plan as usual. Writes `pnp_report.json`; `debug_depth.py` detects PnP runs automatically.

### truncate_flow.py — cut a flow whose end is wrong in 3D
When the object goes into a container its lower part is hidden by the walls and the
3D lift (PnP or depth) can drift at the end while the 2D tracks look fine. Cut the flow
where the object is above the target, re-plan, and let execute_plan lower it:
```bash
python flow/truncate_flow.py --scene-dir $G --target basket_1          # table only
python flow/truncate_flow.py --scene-dir $G --target basket_1 --auto   # cut (full flow kept as *_full.pt)
python flow/truncate_flow.py --scene-dir $G --restore                  # undo
```

### PnP flow: ends automatically when the object gets occluded
`create_3d_flow_pnp` stops the flow at the first frame (of 3 in a row) where, after the object
was lifted >= 3 cm, either
- < 50% of all tracks still agree with the object pose (hidden points freeze/slide; catches the gripper), or
- < 40% of tracks are visible according to CoTracker, or
- >= 25% of the posed points are behind the frame-0 scene (e.g. a basket wall) or out of view.
The robot's frame-0 pixels (`robot_mask.png`, written by export_scene.py; for old scenes run
`make_robot_mask.py --scene-dir $G` in the libero env) are not treated as scene.
Result: `flow ENDED at video frame N` in the log, `ended_by_occlusion` + per-frame
`support_pct / visible_pct / occluded_pct` in pnp_report.json. Turn off with `--no-stop-on-occlusion`.
Then plan as usual and run `execute_plan.py --lower-before-release 0.25`.

### PnP flow: weak depth and the end of the video
Two more guards in `create_3d_flow_pnp` (both on by default):
- **Depth hold.** When few points stay visible over a small image area (object inside the basket:
  wall hides the bottom, fingers the top), PnP's distance along the camera ray becomes noise and the
  object slides toward/away from the camera while its 2D position stays right. Below a conditioning
  ratio of 0.4 (inlier spread x sqrt(inliers) vs frame 0) the distance is held and only the 2D
  direction is used (`depth_held` / `conditioning` per frame in pnp_report.json).
- **Stop when placed.** After the object was lifted and came down >= 3 cm from its peak, 4 frames with
  median track motion < 1.5 px end the flow (`--placed-still-px`, `--no-stop-when-placed`). The
  release and retreat of the gripper after that drag tracks along and add no object motion.
`pnp_report.json` summary: `ended_early` = {frame, reason, kind: placed | occlusion}.

### PnP flow: object mask through the video (SAM2)
The frame-0 object mask is propagated through the video with SAM2's video predictor (same
`facebook/sam2-hiera-large` weights). A track is used only while it lies on the object's mask, so
points hidden behind the basket wall or fingers (which CoTracker keeps "visible" and parks on the
edge) drop out of PnP. After the lift, when the share of tracks on the mask falls below 0.6x its value
right after the lift for 3 frames, the flow ends. Masks: `object_masks_video.npz`; per frame
`on_mask_pct` in pnp_report.json. `--no-video-mask`, `--mask-drop-ratio`.

### view_masks.py — what the PnP flow trusted, frame by frame
`python analysis/view_masks.py --scene-dir $G` -> `mask_check.mp4`: SAM2 object mask (green tint), used tracks
(green), dropped tracks (red), and per frame: % used, mask area, height, depth held, where the flow ended.

### PnP flow: cut where the occlusion starts
Once an occlusion is confirmed, the flow is cut back to where it started: from the detection frame it
walks back through the frames in which the triggering signal (share of tracks on the SAM2 mask, CoTracker
visibility, PnP agreement, or points behind the scene) kept falling. The flow keeps the frames before
that. Log: `occlusion starts at A, confirmed at B`; `pnp_report.json` summary `ended_early.onset_frame /
detected_frame`; `view_masks.py` marks both frames. `--cut-at-detection` cuts at B instead.
Caveat: if the gripper starts hiding the object during the carry, the cut lands before the target.
Occlusion signal added: visible object size = SAM2 mask area x camera distance^2, relative to its largest
value since the lift (`--mask-area-drop-ratio 0.8`, per frame `visible_size_pct`). Hidden points slide
onto the still-visible part of the object, so the share of tracks on the mask stays high; the area doesn't.
Hidden points are dropped for good: after each solved frame every point is placed where the rigid pose
puts it; 2 frames in a row off the SAM2 mask -> dropped (`alive_pct`, `--keep-hidden-points` to disable).
The flow now ends before the occlusion: start = first frame of the unbroken stretch (back from the
detection) where the visible size is below 95% of its peak; the flow keeps frames up to 3 frames before
that (`--occlusion-margin`).

### run_views.sh — the LIBERO ground-truth-video experiment over many camera views
`bash benchmark/run_views.sh` (in a GPU job) runs, per view: export -> rename in scene_data.yaml ("salad dressing"
-> "salad dressing bottle") -> synthetic lift/carry/lower + plan -> record rgb.mp4 + truth in LIBERO ->
PnP flow on that video -> check videos -> plan -> execute (--lower-before-release) -> compare.
Views are placed automatically on a half-sphere in front of the robot, looking at the object/basket.
Results: `$OUT/viewNN/{src,test,logs}`, `$OUT/summary.csv`, `$OUT/summary.txt`, `$OUT/run.log`.
Settings by environment variable: TASK, INIT, NVIEWS, VIEWS="0 3", SKIP_DONE=1, LOWER, FLOW_ARGS, OUT,
ENV_LIBERO, ENV_D2F, RENAME_FROM, RENAME_TO. Also runs with `sbatch run_views.sh`.

### Stop rule (current defaults)
Main rule: the flow ends when >= 50% of the points that were tracked right after the lift are no longer
usable (hidden, off the SAM2 mask, dropped as outliers) for 3 frames in a row (`--displaced-fraction`),
cut at that frame. Also still on: CoTracker visibility < 40%, PnP agreement < 50%, >= 25% of points
behind the scene, and "put down". Off by default (stricter, ended flows early): `--mask-area-drop-ratio`,
`--mask-drop-ratio`, `--cut-at-onset`, `--occlusion-margin`.

### patches/0005 — SpaTrackerV2 input fixes (original depth pipeline)
`spatracker_depth_extractor.py`: frames are converted from OpenCV's BGR to RGB before SpaTrackerV2 (its own
demo reads RGB), and the tracker's bundle adjustment gets the scene's true intrinsics from
`camera_calibration_info.json`, scaled to the model input (1280x720 -> 518x294), instead of VGGT4Track's
guess. Writes `spatracker_info.json` (colour order, predicted vs known fx/fy/cx/cy). Old behaviour for
A/B tests: `create_3d_flow ... --spatracker-bgr --spatracker-predicted-intrinsics`.

`run_views.sh` flow method: `METHOD=pnp` (default), `METHOD=depth` (SpaTrackerV2 video depth, RGB + known
intrinsics, patch 0005) or `METHOD=depth_old` (upstream input). Output folders get `_depth` / `_depth_old`.
The depth runs use the whole video (no stop rules); summary.csv adds 3D point error, object depth error,
depth error at the true pixel, track error and max lift (flow vs truth) from depth_report.json.

### Occlusion-free views (screen_views.py, used by run_views.sh)
run_views.sh first records one probe rollout of the task (`execute_plan.py --save-states`), then
`screen_views.py` re-renders those sim states from 35 candidate cameras (azimuth -45..45 deg in 15 deg steps,
elevation 35..75 deg, DIST=0.7 m) and measures, per frame, visible object pixels / pixels it would cover
with nothing in front (`HiResRenderer.object_visibility`). It keeps the NVIEWS views with the highest
worst-frame visibility during the carry (lift -> start of the final descent), requiring >= MIN_VISIBLE
(0.7) and the object never touching the image border. views.json / summary.csv carry `carry_visible_min`
and `placing_visible_min` (placing into the basket always hides part of the object).
Many views: widen the candidate grid, e.g. `NVIEWS=50 DIST=0.65,0.75 AZIMUTHS=-45,-37.5,...,45
ELEVATIONS=35,40,45,50,55,60` (156 candidates; all 50 picked kept >= 80% of the bottle visible while
carried for task 2 init 3). `SCREEN_ONLY=1` chooses the views and stops, so the views can then be split
over several jobs with `VIEWS="0 1 ..."` (each job writes its own view folders; summary covers all).

### combine_flows.py — hybrid flow (x, y from video depth, height from PnP)
Separate script: reads `object_flow_result_depth.pt` (create_3d_flow) and `object_flow_result_pnp.pt`
(create_3d_flow_pnp, `--output-path`) of the same video and writes `object_flow_result.pt`: PnP's rigid
points and stop frame, shifted per frame so the centroid's x, y motion follows the depth flow (median of
valid points, 5-frame median filter); z stays PnP's. `--mode xy_pnp_z_depth` swaps. With LIBERO truth it
prints/writes (combine_report.json) the centroid error of depth, PnP and hybrid, split into xy and z.
`METHOD=hybrid bash benchmark/run_views.sh` runs both flows + the combination per view.

### patches/0006 — depth calibration over the whole first frame
`VideoFlowGenerator` now calibrates SpaTrackerV2 depth with scale + shift fitted on every frame-0 pixel
with valid true and estimated depth (robot pixels left out when robot_mask.png exists; one robust refit
without the worst 10%), instead of scale-only on the object mask. Defaults `calibration_region="frame"`,
`calibration_fit="affine"`; env `D2F_CALIB_REGION=object D2F_CALIB_FIT=scale` gives upstream behaviour.
Log line `[calib] ...`; depth_calibration.json records region, fit, scale, shift, errors.

### LIBERO-Spatial
Works with the same scripts: `--suite libero_spatial`, target `plate_1`, object = first object of interest
(`akita_black_bowl_1`, rim grasp). The scene has two identical black bowls, so GroundingDINO cannot tell
which one the instruction means: run the flow with the true object mask (`GT_MASK=1` in run_views.sh,
or `D2F_GT_MASK=$T/object_mask.png` for a single scene). Task 0 init 0 round trip (synthetic flow -> plan ->
record) succeeds; 50 screened views keep 70-80% of the bowl visible while carried (the gripper covers the
rim, so MIN_VISIBLE=0.6).

## Moving a different object than the task names (e.g. the other bowl on LIBERO-Spatial)

`OBJECT=` in run_views.sh: empty = task object; a name (`akita_black_bowl_2`) = always move that one;
`auto` = per view, run GroundingDINO+SAM2 (`detect_region.py`), match its mask to a LIBERO object
(`identify_object.py --json`), and re-export the grasp for that object. LIBERO's own success only counts the
task's object, so execute_plan.py `--target-object plate_1` adds an "object on target" check (contact with the
target + resting on it); summaries use it as success whenever OBJECT is set.

## Report runs: generated videos and detection reliability

- `wan_batch.sh`: one Wan 2.2 TI2V-5B video per view of a finished run (first frame + task instruction).
- `run_views.sh` `VIDEO_DIR=<folder of viewNN.mp4>`: flow on those videos instead of the GT recording;
  `VIEWS_FROM=<earlier run>` reuses its camera views. Summary column `video` = generated | libero_gt.
- `dino_report.py <run>`: per-view IoU of GroundingDINO+SAM2's mask with the true object, objects picked,
  success with correct vs wrong detection.
- `collect_results.sh`: zips summaries, logs, per-view JSON, masks and dino reports of every run (no videos;
  for folders without views.json, e.g. a Wan experiment, it saves 6 stills from each video).
- `dino_scan.sh`: GroundingDINO + SAM2 alone on many LIBERO scenes (default camera) -> dino_scan.csv/txt.

## Views with little line-of-sight motion

`MAX_LOS=0.5` keeps only views where at most half of the object's horizontal carry runs along the camera's
line of sight (|cos| of the angle between motion and viewing direction); `LOS_EXTRA=2` adds the 2 visible views
with the most line-of-sight motion (expected depth failures). Widen AZIMUTHS / ELEVATIONS so enough views qualify.
views.json / summary.csv carry `los_share` and `view_group` (main | line_of_sight).
