# End-to-End RL Navigation Plan

## Current Goal

Build a heading-aware RL navigation stack and a macOS planning app that can create VEX-style waypoint routes, attach waypoint-relative actions, and export robot-consumable path samples.

The coordinate system is fixed to the RouteLab-style convention used in this repo:

- `+X` is right.
- `-X` is left.
- `+Y` is up.
- `-Y` is down.
- The playable field area is `144in x 144in`, from `-72..72` on both axes.

## RL Model Progression

1. **Point-to-point obstacle navigation**
   - Status: implemented.
   - The environment includes hard objects, soft objects, walls, collision penalties, soft contact penalties, and route hints.
   - Current `runs/replay/latest.pt` remains the promoted checkpoint.

2. **Balanced field coverage**
   - Status: implemented.
   - Training and eval can force balanced hard-goal route sampling so the model practices blocked detours around every goal, not just the center goal.
   - Training can also force starts and targets near every hard object, including match loaders, so field coverage is not dominated by the middle goal.

3. **Connected waypoint behavior**
   - Status: implemented.
   - Connected episodes keep the robot pose between segments and provide the next waypoint in the observation.

4. **Heading-aware targets**
   - Status: implemented in code, not yet promoted as a better checkpoint.
   - Targets can require final heading tolerance.
   - Heading error is part of the observation.
   - Success requires both position and heading when a heading is active.
   - Connected routes can train the current waypoint heading as the outgoing tangent toward the next waypoint, which is the preferred curriculum for smooth multi-waypoint driving.
   - Tangent-heading probability is tunable separately from random final-heading probability, so route linking can be trained hard without making every target an arbitrary spin-in-place finish.

5. **Next training gate**
   - Train from `runs/replay/latest.pt` with the `heading_waypoint_tune` profile: connected routes, obstacles, balanced hard-goal route sampling, balanced hard-object focus sampling, reverse/recovery samples, explicit target headings, and frequent tangent-heading waypoints.
   - If that profile regresses success, use `heading_bridge_tune` first. It is a gentler bridge from the current promoted model: fewer recovery starts, fewer blocked routes, lower heading probability, shorter connected routes, and tighter PPO updates.
   - If `heading_bridge_tune` preserves success but worsens action smoothness, use `heading_bridge_smooth_tune`, which lowers entropy and tightens PPO clipping further.
   - Use `gate_candidate.py` to compare `latest.pt` and any candidate on the same connected-heading obstacle suite.
   - Heading success is counted per reached segment, not just once at the final episode termination, so connected-route heading performance is visible.
   - `meta_reward_tune.py` can now search reward weights using the same connected tangent-heading and recovery-start settings, rather than tuning a simpler non-heading task.
   - Promote only if independent eval improves or preserves:
     - success rate,
     - hard collisions per segment,
     - soft contact penalty per segment,
     - heading success rate,
     - time ratio,
     - action smoothness.

## macOS App Prototype Progression

1. **Prototype shell**
   - Status: implemented in `macos/RouteLabPrototype`.
   - Supports field selection, field rotation, waypoint creation, waypoint heading editing, waypoint-relative actions, custom code snippets, and JSON export preview.

2. **Planner interactions**
   - Status: partially implemented.
   - Existing waypoints can be dragged on the canvas.
   - Heading handles can be dragged on the canvas.
   - Timeline actions can be deleted.
   - The app renders the same static hard/soft VEX field objects as the simulator.
   - Next:
     - add action reorder controls,
     - add waypoint reorder controls,
     - add route import/export files, not just export preview text.

3. **Training/eval integration**
   - Status: partially implemented.
   - The macOS app can save route JSON files.
   - Python replay and evaluation can load the route JSON with `--route-file`.
   - Python evaluation can write a JSON report with `--output-json`.
   - The macOS app can open that eval report and display success, heading, collision, soft penalty, time, and path-efficiency metrics next to the route.
   - Eval reports include sampled rollout positions, and the macOS app overlays that driven trace on the field.
   - Next:
     - compare the sampled rollout against the planned waypoint sequence numerically,
     - expose per-segment heading and collision diagnostics in the app.

4. **Robot export**
   - Status: first native JSON preview implemented.
   - Initial export stays richer than LemLib because LemLib v0.5 does not preserve target headings for tank-drive paths.
   - Keep the native JSON format with:
     - field metadata,
     - waypoints,
     - heading targets,
     - action timeline,
     - dense pure-pursuit-like samples.
   - Add adapters later for LemLib/Tarball or team-specific C++ snippets.

## Research Notes

PATH.JERRYIO is the most relevant public reference found so far. Its documented model includes a field canvas, path tree, x/y/heading controls, speed profile editing, path file formats, custom fields, and multi-path support. Its LemLib docs state that heading can be edited in the editor but is not included in the LemLib v0.5 tank-drive path output.

No reliable public Effects Robotics path export format was found in search results. Do not invent an Effects-specific format until a real source or sample file is available.

## Validation Commands

Compile and run environment tests:

```bash
source ~/skrl-env/bin/activate
TMPDIR=$PWD/.sim-cache TORCHINDUCTOR_CACHE_DIR=$PWD/.sim-cache/torchinductor \
  python -m py_compile env.py train_ppo.py eval.py replay.py replay_app.py meta_reward_tune.py test_field_objects.py
TMPDIR=$PWD/.sim-cache TORCHINDUCTOR_CACHE_DIR=$PWD/.sim-cache/torchinductor \
  python test_field_objects.py
```

Build the macOS prototype:

```bash
script/build_and_run.sh
```

Replay a saved app route:

```bash
source ~/skrl-env/bin/activate
TMPDIR=$PWD/.sim-cache TORCHINDUCTOR_CACHE_DIR=$PWD/.sim-cache/torchinductor \
  python replay.py --checkpoint runs/replay/latest.pt --route-file /path/to/route.json
```

Evaluate a saved app route:

```bash
source ~/skrl-env/bin/activate
TMPDIR=$PWD/.sim-cache TORCHINDUCTOR_CACHE_DIR=$PWD/.sim-cache/torchinductor \
  python eval.py --checkpoint runs/replay/latest.pt --route-file /path/to/route.json --episodes 8
```

Evaluate a saved app route and save a report for the app:

```bash
source ~/skrl-env/bin/activate
TMPDIR=$PWD/.sim-cache TORCHINDUCTOR_CACHE_DIR=$PWD/.sim-cache/torchinductor \
  python eval.py --checkpoint runs/replay/latest.pt --route-file /path/to/route.json --episodes 8 --output-json runs/replay/route_eval.json
```

Gate a trained candidate before promotion:

```bash
source ~/skrl-env/bin/activate
TMPDIR=$PWD/.sim-cache TORCHINDUCTOR_CACHE_DIR=$PWD/.sim-cache/torchinductor \
  python gate_candidate.py --baseline runs/replay/latest.pt --candidate runs/replay/heading_waypoint_candidate.pt --episodes 32
```

Headless candidate training example:

```bash
source ~/skrl-env/bin/activate
TMPDIR=$PWD/.sim-cache TORCHINDUCTOR_CACHE_DIR=$PWD/.sim-cache/torchinductor \
  python train_ppo.py --headless --profile heading_waypoint_tune --timesteps 100000 --seed 2026
```

Connected-heading reward sweep example:

```bash
source ~/skrl-env/bin/activate
TMPDIR=$PWD/.sim-cache TORCHINDUCTOR_CACHE_DIR=$PWD/.sim-cache/torchinductor \
  python meta_reward_tune.py --trials 8 --timesteps 250000 --eval-episodes 64 --balanced-eval-episodes 32 --connected-probability 0.80 --target-heading-probability 0.45 --connected-tangent-heading-probability 0.85 --recovery-start-probability 0.20
```
