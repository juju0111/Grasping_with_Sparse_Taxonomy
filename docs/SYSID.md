# System identification

Tools to make a robot's simulated joint actuation match the real one: record how the joints
follow commanded trajectories, then fit the servo and joint parameters of the MJCF so that a
simulation driven by the same commands reproduces the measured trajectories.

It is the step that produced the system-identified ROBOTIS FFW-SH5 assets used by the
[arm-in-loop environments](ARM.md), and it is written to be reused for other robots: everything
robot-specific lives in one YAML file.

| | |
|---|---|
| `grit/sysid/` | library: reduced model, episode loading, fit, diagnostics, MJCF write-back, excitation, recorder, replay controller |
| `scripts/sysid.py` | identify joint groups, or write a result into an MJCF |
| `scripts/sysid_collect_sim.py` | record excitation episodes on a simulated robot (hardware-free end-to-end check, template for a real collection loop) |
| `config/sysid/ffw_sh5.yaml` | robot description for identification (example: FFW-SH5) |
| `data/real_robot/sine/` | 102 sine-excitation episodes recorded on the real FFW-SH5 |

Requires MuJoCo 4.x with the `sysid` extra — `requirements.txt` installs `mujoco[sysid]`.

## What it looks like

Recorded robot motion replayed against the simulation before and after identification. In both
clips the translucent orange robot is the **measured** motion, the red robot (left half) is the
simulation with the original servo model and the blue robot (right half) the simulation with the
identified one, all driven by the same recorded commands. The plots below show, per joint,
command (grey), measurement (orange), original model (red, dashed) and identified model (blue).

**Left arm**, a held-out episode with two joints driven at once — tracking error
22.5 → 4.9 mrad and 31.9 → 4.1 mrad on the two joints:

<p align="center"><img src="media/sysid_compare_l.webp" width="760" alt="left arm: measured motion vs simulation before and after identification"/></p>

**Right hand**, a teleoperation recording — finger tracking error 210 → 48 mrad:

<p align="center"><img src="media/sysid_compare_hand_r.webp" width="760" alt="right hand: measured motion vs simulation before and after identification"/></p>

Full-resolution clips: [`media/sysid_compare_l.mp4`](media/sysid_compare_l.mp4),
[`media/sysid_compare_hand_r.mp4`](media/sysid_compare_hand_r.mp4). The on-screen labels are in
Korean; red header = original model, blue header = identified model, and the numbers are the
RMSE before → after. The clips come from an earlier identification run at the robot's nominal
kp, so the delays they show (63 ms, 55 ms) differ slightly from those of the shipped assets.

## What is identified

Per joint: **armature** (reflected rotor inertia), **frictionloss** (dry friction) and **kv**
(velocity gain). Per joint group: one **transport delay** between command and measured response.

- **kp is kept fixed.** In position-tracking data kp and kv are almost perfectly correlated, so
  fitting both is not identifiable. Fix kp at the value your simulator uses (`start` in the
  config) and identify the rest; the result is then valid for that kp.
- **Joint damping is folded into kv.** Both act as `-c·qdot` and cannot be separated from
  position data, so damping is set to 0 and kv carries the total viscous term.
- **Masses and link inertias are not changed.** They come from the MJCF.
- **The delay is not an MJCF quantity.** It is reported per group; reproduce it in simulation
  with a command buffer (`Training.ctrl_delay_*` in the RL environments).

The fit uses `mujoco.sysid`: the reduced model is rolled out on the recorded commands and a
bounded Levenberg–Marquardt solver minimises the difference between simulated and measured joint
positions, with a parallel finite-difference Jacobian.

## Quick start (FFW-SH5 data shipped in the repo)

```bash
# right arm: 23 training episodes, the 1.0 s-period sines held out for validation (~4 min)
python scripts/sysid.py -c ffw_sh5 --groups arm_r --val-period 1.0 --first-excited-only

# every group that has sine data, default split (every third episode held out)
python scripts/sysid.py -c ffw_sh5 --groups head,lift,arm_r,arm_l
```

Reference result for the first command (MuJoCo 4.1): delay 73.7 ms, tracking RMSE of the driven
joints on the held-out episodes 17.0 → 5.4 mrad.

Each run writes `output/sysid/<time>_<config>/`:

| file | content |
|---|---|
| `params.json` | per group: start and identified values, RMSE before/after, episode split |
| `diagnostics_<group>.json` | 95 % interval and identifiability flags per parameter, correlated pairs |
| `rmse.csv` | per-episode RMSE of the driven joints |
| `overlay_<group>/*.png` | command, measurement, simulation before and after, per episode |
| `model_<group>.xml` | the reduced identification model with the identified values |

### Reading the diagnostics

| flag | meaning | usual action |
|---|---|---|
| `at_bound` | the value sits on its search bound | widen the bound in the config, or `--freeze` the parameter |
| `ci_contains_start` | the data cannot tell the result from the start value | not excited enough — add data or freeze |
| `wide_ci` | 95 % interval wider than half the value | same |
| correlated pair (\|corr\| ≥ 0.8) | two parameters trade off against each other | the trajectory fit is still valid; do not over-interpret the individual values |

`--freeze <names>` keeps parameters at their start value, `--start-from <params.json>` warm-starts
from an earlier run (rescaled to the current kp), `--kinds armature,frictionloss,kv,kp` changes
what is identified.

### Recovery test

```bash
python scripts/sysid.py -c ffw_sh5 --groups arm_r --synthetic
```

replaces the measurements by a simulation with known parameters (driven by the recorded commands,
plus encoder noise) and prints the known values next to the identified ones. Use it to see which
parameters your excitation can actually resolve before trusting a fit on real data.

## Writing the result into an MJCF

```bash
python scripts/sysid.py -c ffw_sh5 --apply output/sysid/<run>/params.json \
    --apply-to asset/dextrous_hand/robotis_sh5/ffw_sh5_arm.xml \
    --apply-out output/sysid/<run>/ffw_sh5_arm_identified.xml
```

The source file is never modified. On the elements that carry the joint's name the tool sets
`armature`, `frictionloss`, `damping="0"` on `<joint>` and `kp`, `kv`, `forcerange` on the
`<position>` actuator (or `gainprm` / `biasprm` on an affine `<general>`); attributes on the
element override its default class. `--joint-prefix` handles assets whose joints carry a prefix,
several `params.json` can be given at once, and `--groups` restricts what is written. Joints that
are not in the file are skipped.

The arm + hand scenes of the RL environments are generated from the arm and hand MJCFs by
`scripts/build_sh5_arm_hand_xml.py`; regenerate them after changing those.

## End-to-end without hardware

```bash
python scripts/sysid_collect_sim.py -c ffw_sh5 --group arm_r --out output/sysid_episodes/arm_r_sim
python scripts/sysid.py -c ffw_sh5 --groups arm_r --data output/sysid_episodes/arm_r_sim \
    --kind sine_sim --val-period 1.0
```

The first command records sine episodes on a simulated robot with hidden parameters, a transport
delay and encoder noise, through the same excitation program, replay controller and recorder a
real collection uses. The second identifies them and prints the hidden values (`truth.json`)
next to the result.

## Using it for your own robot

1. **Describe the robot** in `config/sysid/<robot>.yaml` (copy `ffw_sh5.yaml`):
   - `model_xml` — any MJCF whose identified joints are driven by position servos (`<position>`
     or an affine `<general>`) with joint transmission.
   - `groups` — joints identified together with one shared delay. Split by motor type and by
     unit (rad vs m); groups whose dynamics do not interact can be identified independently.
     `drop_bodies` removes subtrees the group does not need (speed only).
   - `gravity_compensation: true` if the robot's controller cancels gravity; otherwise gravity
     stays in the model.
   - `start` — the kp to keep fixed and the values to start from, per joint. Without an entry the
     values of `model_xml` are used.
   - `bounds` — search range per parameter kind; the first regex matching the joint name wins.
2. **Record episodes.** Each episode is one npz plus a json side-car:

   | key | content |
   |---|---|
   | `joint_names` | names of the columns of every joint array |
   | `tick/t`, `tick/q_cmd` | command stream: time [s], commanded positions `(N, nj)` |
   | `tick/sent`, `tick/phase` | optional: command actually sent; replay phase code |
   | `robot/t`, `robot/q` | measurement stream: receive time, measured positions `(M, nj)` |
   | `robot/new` | optional: sample is a new measurement |

   The two streams keep their own clocks' sample times (same time base, different rates).
   `grit.sysid.recorder.EpisodeRecorder` writes this format; `grit.sysid.excitation.SineProgram`
   builds single- or multi-joint sine programs with a smooth envelope and checks range and peak
   speed; `grit.sysid.replay.ReplayController` plays a track with a slow approach to the start
   pose, a settle check, a per-joint rate limit and a leash that keeps the command from running
   ahead of the robot. `scripts/sysid_collect_sim.py` shows the loop; replace `SimRobot` by your
   robot interface (`read()`, `send()`, `wait()`).

   Logs in another format can be used directly through
   `grit.sysid.data.episode_from_arrays(name, t_cmd, u, t_meas, y)`, and long free-form
   recordings (teleoperation) through `load_segments`, which cuts them into pieces and can drop
   times with contact or self-collision — the identification model has no contacts.
3. **Excite what you want to identify.** Start each episode at rest. Use several frequencies
   per joint — friction shows at low speed, armature at high acceleration, the delay as a phase
   lag — keep poses collision-free, and hold out a frequency the fit never sees for validation.
4. **Identify, check, write back** as above: run the recovery test, look at the overlays and the
   diagnostics, then apply the result to your asset and set the command delay in your simulator.

## Notes on the FFW-SH5 data

- `data/real_robot/sine/` holds 102 episodes (one to three joints driven at once; lift, both
  arms, head) recorded with a 50 Hz command loop: 12–27 s sines with periods from 0.6 s up.
- The shipped assets (`ffw_sh5_sysid.xml` and the arm / hand MJCFs derived from it) come from an
  identification over all groups with the default episode split, so their values differ slightly
  from the single-group example above (e.g. right-arm joint-1 armature 6.41 vs 6.28). Both
  reproduce the measured trajectories to about 5 mrad.
- The hand groups (`hand_r`, `hand_l`) were identified from teleoperation recordings, which are
  not part of this repository; with such recordings in a folder, pass `--segments-dir`.
