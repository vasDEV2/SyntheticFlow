#!/usr/bin/env python
"""Pick camera views from which the object stays visible during the whole motion.

Takes the sim states of one recorded rollout (execute_plan.py --save-states), re-renders every few frames
from many candidate cameras, and measures for each frame how much of the object is visible:
    visible pixels / pixels it would cover with nothing in front of it (robot, basket, other objects).
A view passes when that share stays >= --min-visible in every checked frame of the CARRY (from the lift
until the object starts its final descent into the target; the grasp before and the placing after are
reported but not required: there the gripper / the basket walls always hide part of it) and the object
never touches the image border in any frame. The best passing views (highest worst-frame visibility) are
written to views.json in the format run_views.sh uses.

  python screen_views.py --scene-dir $P --states states.npy --target basket_1 --out views.json --keep 10
"""
import argparse, json
from pathlib import Path

import numpy as np

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "core"))
import libero_utils as U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--states", default="states.npy")
    ap.add_argument("--target", default="basket_1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=int, default=10)
    ap.add_argument("--min-visible", type=float, default=0.6,
                    help="lowest allowed share of the object visible in any checked frame")
    ap.add_argument("--dist", default="0.7", help="camera distance(s) from the look-at point (m), comma-separated")
    ap.add_argument("--azimuths", default="-45,-30,-15,0,15,30,45", help="deg from straight in front of the robot")
    ap.add_argument("--elevations", default="35,45,55,65,75", help="deg above the table")
    ap.add_argument("--stride", type=int, default=3, help="check every Nth recorded frame")
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--max-los", type=float, default=1.0,
                    help="keep views where the carry motion's share along the camera's line of sight "
                         "(|cos| of the angle between motion and viewing direction) is at most this; 1 = no limit")
    ap.add_argument("--los-extra", type=int, default=0,
                    help="also add this many views with the MOST line-of-sight motion (expected depth failures)")
    a = ap.parse_args()

    S = Path(a.scene_dir).expanduser()
    meta = json.loads((S / "libero_meta.json").read_text())
    states = np.load(S / a.states)
    env = U.make_env(U.get_task(meta["suite"], meta["task_id"]))
    U.set_state(env, states[0])
    w, h = map(int, a.size.lower().split("x"))
    rend = U.HiResRenderer(env, w, h)
    cam, obj = meta["camera"], meta["object"]

    # look-at point: between object and target (a bit toward the object), 10 cm above the object's base
    wTb = U.world_T_base(env)
    to_world = lambda p: (wTb @ np.r_[np.asarray(p, float), 1.0])[:3]
    objs = meta["objects_base_frame"]
    if a.target not in objs:
        raise SystemExit(f"target {a.target} not in {sorted(objs)}")
    o_w, t_w = to_world(objs[obj]), to_world(objs[a.target])
    center = 0.6 * o_w + 0.4 * t_w
    center[2] = o_w[2] + 0.10
    # "in front of the robot" = from the robot base toward the object, in the table plane
    fwd = o_w[:2] - wTb[:2, 3]
    base_az = np.degrees(np.arctan2(fwd[1], fwd[0]))

    frames = list(range(0, len(states), a.stride)) + ([len(states) - 1] if (len(states) - 1) % a.stride else [])
    # carry window from the object's height: lifted >= 3 cm, until the last frame within 3 cm of its peak
    body = U.object_root_body(env, obj)
    z, P = [], []
    for f in range(len(states)):
        U.set_state(env, states[f])
        P.append(env.sim.data.body_xpos[body].copy())
        z.append(float(env.sim.data.body_xpos[body][2]))
    P = np.array(P)
    z = np.array(z) - z[0]
    lifted = np.flatnonzero(z >= 0.03)
    if len(lifted) == 0:
        raise SystemExit("the object is never lifted in this recording")
    c0 = int(lifted[0])
    peak = float(z[c0:].max())
    c1 = int(c0 + np.flatnonzero(z[c0:] >= peak - 0.03)[-1])
    print(f"carry: frames {c0}-{c1} (lifted, before the final descent); grasp before, placing after")
    # horizontal carry from the start position to the end of the carry (above the target), world frame.
    # Depth errors scale with how much of this runs along the camera's line of sight.
    motion = P[c1] - P[0]
    motion[2] = 0.0
    print(f"carry motion (world, horizontal): {motion.round(3)}  ({100 * np.linalg.norm(motion):.1f} cm)")
    print(f"{len(states)} recorded frames, checking {len(frames)}; look-at {center.round(3)} (world); "
          f"{len(a.azimuths.split(','))} x {len(a.elevations.split(','))} x {len(a.dist.split(','))} candidate cameras "
          f"at {a.dist} m")

    results = []
    combos = [(d, el, az) for d in map(float, a.dist.split(",")) for el in map(float, a.elevations.split(","))
              for az in map(float, a.azimuths.split(","))]
    for dist, el, az in combos:
        if True:
            # camera on the far side of the objects from the robot, facing back toward it
            ang = np.radians(base_az + az)
            e = np.radians(el)
            pos = center + dist * np.array([np.cos(e) * np.cos(ang), np.cos(e) * np.sin(ang), np.sin(e)])
            vis, place, border, worst_f = [], [], False, None
            for f in frames:
                U.set_state(env, states[f])
                U.look_at_camera(env, cam, pos, center)
                v, full, b = rend.object_visibility(cam, obj)
                border |= b
                share = v / full if full > 0 else 0.0
                if c0 <= f <= c1:
                    if not vis or share < min(vis):
                        worst_f = f
                    vis.append(share)
                elif f > c1:
                    place.append(share)
            r = {"azimuth_deg": round(az, 1), "elevation_deg": round(el, 1), "distance_m": dist,
                 "pos": [round(float(x), 3) for x in pos], "lookat": [round(float(x), 3) for x in center],
                 "min_visible": round(float(min(vis)), 3), "mean_visible": round(float(np.mean(vis)), 3),
                 "worst_frame": int(worst_f), "placing_min_visible": round(float(min(place)), 3) if place else None,
                 "leaves_frame": bool(border)}
            view_dir = (center - pos) / np.linalg.norm(center - pos)
            r["los_share"] = round(float(abs(view_dir @ motion) / max(np.linalg.norm(motion), 1e-9)), 3)
            r["moves_away"] = bool(view_dir @ motion > 0)
            r["passes"] = r["min_visible"] >= a.min_visible and not border
            results.append(r)
            print(f"  az {az:+5.1f} el {el:4.1f} d {dist:.2f}: carry visible min {r['min_visible']:.2f} (frame {worst_f}) "
                  f"mean {r['mean_visible']:.2f}  placing min {r['placing_min_visible']}  los {r['los_share']:.2f}"
                  f"{'  LEAVES FRAME' if border else ''}  {'ok' if r['passes'] else '-'}")

    for r in results:
        r["los_ok"] = r["los_share"] <= a.max_los
    good = lambda r: r["passes"] and r["los_ok"]
    ok = sorted([r for r in results if good(r)], key=lambda r: -r["min_visible"])
    n_main = a.keep - a.los_extra
    if len(ok) < n_main:
        print(f"only {len(ok)} views pass (min visible >= {a.min_visible}, line-of-sight share <= {a.max_los}, "
              f"object in frame); filling up with the next best views that stay in frame")
        rest = sorted([r for r in results if not good(r) and not r["leaves_frame"]],
                      key=lambda r: (not r["los_ok"], -r["min_visible"]))
        ok += rest[: n_main - len(ok)]
    chosen = ok[:n_main]
    for r in chosen:
        r["group"] = "main"
    if a.los_extra:
        # visible views whose motion runs most along the line of sight: the expected depth failures
        extra = sorted([r for r in results if r not in chosen and not r["leaves_frame"]
                        and r["min_visible"] >= 0.8 * a.min_visible],
                       key=lambda r: (not r["passes"], -r["los_share"]))
        for r in extra[: a.los_extra]:
            r["group"] = "line_of_sight"
            chosen.append(r)
    views = [dict(view=i, **r) for i, r in enumerate(chosen)]
    out = Path(a.out)
    out.write_text(json.dumps({"object": obj, "target": a.target, "center_world": center.round(3).tolist(),
                               "carry_frames": [c0, c1],
                               "min_visible": a.min_visible, "max_los": a.max_los, "carry_motion_world": motion.round(3).tolist(),
                               "views": views, "all_candidates": results}, indent=2))
    print(f"\nchose {len(views)} views -> {out}")
    for v in views:
        print(f"  view {v['view']}: az {v['azimuth_deg']:+} el {v['elevation_deg']} d {v['distance_m']}  carry visible min {v['min_visible']:.2f}"
              f"  los {v['los_share']:.2f}{' (away)' if v['moves_away'] else ''}  [{v['group']}]"
              f"  {'' if v['passes'] else '(below threshold)'}")
    rend.close()
    env.close()


if __name__ == "__main__":
    main()
