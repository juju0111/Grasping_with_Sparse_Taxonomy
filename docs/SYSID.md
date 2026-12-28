# System identification

Tools to make a robot's simulated joint actuation match the real one: record how the joints
follow commanded trajectories, then fit the servo and joint parameters of the MJCF so that a
simulation driven by the same commands reproduces the measured trajectories.

It is the step that produced the system-identified ROBOTIS FFW-SH5 assets used by the
[arm-in-loop environments](ARM.md), and it is written to be reused for other robots: everything
robot-specific lives in one YAML file.

| | |
|---|---|
| `grit/sysid/` | library: reduced model, episode loading, fit, diagnostics, MJCF write-back, excitation, recorder, replay controller, collection loop |
| `scripts/sysid.py` | identify joint groups, or write a result into an MJCF |
| `scripts/sysid_collect.py` | record excitation episodes on your robot, through a small robot class you provide (`scripts/sysid_robot_example.py` is the template) |
| `scripts/sysid_collect_sim.py` | record excitation episodes on a simulated robot with hidden parameters (hardware-free end-to-end check) |
| `config/sysid/ffw_sh5.yaml` | robot description for identification (FFW-SH5, real data) |
| `config/sysid/allegro.yaml` | second, minimal robot description (Allegro hand, simulated data) — the one to copy for a new robot |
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

## How the FFW-SH5 data was collected

Every episode in `data/real_robot/sine/` is one sine test on the real robot:

1. **Presets.** A generator wrote a list of sine tests beforehand — which joints, around which
   centre, with which amplitude, period and phase — on four base poses (`home`, `fwd`, `abd`,
   `low`), and checked each in simulation for self-collision clearance and peak joint speed. The
   preset an episode came from is in its json (`opts.preset`).
2. **Approach.** From wherever the robot is, the command moves to the start pose by a smoothstep
   interpolation (peak joint speed 0.1 rad/s, at least 5 s). Interpolation time stops while the
   robot lags behind.
3. **Settle.** The start pose is held until the measurement is within 0.01 rad of it.
4. **Replay.** The sine is played: 0.2 s of hold, then the sine with a 1 s smooth fade-in and
   fade-out. Joints that are not excited are held at the base pose. Every tick the command passes
   a per-joint rate limit (2 rad/s, lift 0.05 m/s) and a leash (the command may lead the
   measurement by at most 0.4 rad).
5. **Record.** Two streams are stored with their own time stamps: `tick` (one row per command
   tick) and `robot` (one row per state message received). The episode ends as `done` or
   `aborted`; identification reads `done` episodes only.

The speeds and margins above are those of 92 of the 102 episodes; the other ten used a 1 rad/s
rate limit and a 0.2 rad leash. Each episode's json holds the values it was recorded with.

Numbers of the shipped set: 102 episodes; sine sections of 12–27 s; 14 periods from 0.6 s to
6 s; amplitudes from 3.5 mm (lift) to 0.39 rad; one joint excited in 57 episodes, two in 33,
three in 11, seven in 1; joints: lift, 2 head, 7 + 7 arm (no finger episodes). State messages
were recorded at 100 Hz (about 88 % of them carry a new measurement). The command loop was
set to 50 Hz; the measured median command period during replay is 19 ms over the set, between
16 and 63 ms for single episodes — which is why the fit uses the recorded command times, not a
nominal rate.

## Episode files

One episode = `<prefix>_<stamp>.npz` (time series) + `<prefix>_<stamp>.json` (settings and
outcome). `grit.sysid.recorder.EpisodeRecorder` writes both.

**npz.** Keys are `<stream>/<field>`; every joint array has one column per entry of
`joint_names`.

| key | content | needed |
|---|---|---|
| `joint_names` | names of the columns of every joint array | yes |
| `tick/t`, `tick/q_cmd` | command stream: time [s], commanded positions `(N, nj)` | yes |
| `robot/t`, `robot/q` | measurement stream: receive time [s], measured positions `(M, nj)` | yes |
| `tick/sent`, `tick/phase` | command was actually sent; phase code (index into `phase_codes`) | optional |
| `robot/new` | row is a new measurement (not a repeated state message) | optional |
| anything else | ignored by the fit (the FFW-SH5 files also hold `robot/stamp`, `robot/effort`, `robot/pressure`, `tick/q_real`, `tick/q_sim`, `tick/ctrl`, …) | no |

The two streams share one time base but not their sample times or rates.

**json.** The side-car of an episode recorded with `scripts/sysid_collect.py`:

```json
{
  "kind": "sine_real",
  "group": "index",
  "robot": "my_robot.py:MyRobot",
  "sine": {
    "duration": 12.0, "ramp_s": 1.0, "dt": 0.01, "wait_s": 0.2, "total": 12.4,
    "specs": [{"name": "rh_ffj1", "idx": 1, "center": 0.8, "amp": 0.15, "period": 1.0, "phase_deg": 0.0}],
    "hold": []
  },
  "opts": {"preset": {"name": "single_rh_ffj1"}, "vmax": 2.0, "approach_vmax": 0.1},
  "control_dt": 0.02, "settle_tol": 0.01, "leash": 0.4, "approach_min_s": 5.0,
  "phase_codes": ["idle", "approach", "settle", "replay", "done", "aborted"],
  "result": {"phase": "done", "msg": "done (rate-limited 0 ticks, leash 0, slow-joint wait 0.0 s)"},
  "stamp": "rh_ffj1_T1p00", "prefix": "episode_sine", "t_start": 0.0, "t_stop": 0.0,
  "streams": {"tick":  {"n": 386, "rate_hz": 50.0,  "fields": {"q_cmd": {"shape": [4], "dtype": "float64"}}},
              "robot": {"n": 772, "rate_hz": 100.0, "fields": {"q": {"shape": [4], "dtype": "float64"}}}}
}
```

| key | meaning | read by `scripts/sysid.py` |
|---|---|---|
| `kind` | what the episode is (`sine_real`, `sine_sim`, …); `--kind` / `data.kind` filters on it | yes |
| `sine.specs` | excited joints: name, column index, centre, amplitude, period [s], phase | yes — which joints an episode excites, `--val-period` |
| `result.phase` | `done` or `aborted` | yes — only `done` episodes are used |
| `opts.preset.name` | name of the test | yes |
| `sine.duration`, `ramp_s`, `wait_s`, `hold` | length, fade time, initial hold, joints held `[index, value]` | no |
| `control_dt`, `settle_tol`, `leash`, `approach_min_s`, `opts.*` | settings of the collection loop | no |
| `streams` | rows, mean rate and field shapes of each stream | no |
| `stamp`, `prefix`, `t_start`, `t_stop` | file identity and wall-clock times | no |

The FFW-SH5 files carry more record-keeping keys from the lab's collection tool, none of them
read here: `sim_check` (pre-flight simulation of the test), `rx_stats` (receive rate, duplicates,
latency), `sine_analysis` (gain, phase and delay of each excited joint, fitted right after
recording), connection settings, `mode_code`. Without a json the npz can still be used through
`grit.sysid.data.episode_from_arrays`.

## Try it on another robot

`config/sysid/allegro.yaml` describes a second robot (Allegro hand, one group per finger) in
about twenty lines. No hardware is needed for either route below.

**Whole pipeline in simulation** — hidden parameters, then recover them:

```bash
python scripts/sysid_collect_sim.py -c allegro --group index --out output/sysid_episodes/allegro_index
python scripts/sysid.py -c allegro --groups index --data output/sysid_episodes/allegro_index --val-period 1.0
```

This takes about a minute and brings the validation error from 10.1 to 0.2 mrad; kv and
armature come back within 1 % of the hidden values. (The hidden friction is zero for this hand,
so frictionloss is reported as poorly identified.)

**The real-robot collection path with a stand-in robot** — `scripts/sysid_collect.py` drives any
class with `read()`, `send()`, `wait()`; `scripts/sysid_robot_example.py` is such a class backed
by a MuJoCo model running in real time:

```bash
# print the plan: joints, periods, amplitudes, peak speeds — nothing moves
python scripts/sysid_collect.py -c allegro --group index \
    --robot scripts/sysid_robot_example.py:ExampleRobot --dry-run
# record one episode
python scripts/sysid_collect.py -c allegro --group index --out output/sysid_episodes/allegro_example \
    --robot scripts/sysid_robot_example.py:ExampleRobot --robot-arg config=allegro --robot-arg group=index \
    --joints rh_ffj1 --periods 1.0 --duration 6 --approach-min-s 1 --approach-vmax 1.0 --yes
```

## Using it for your own robot

1. **Describe the robot** in `config/sysid/<robot>.yaml` (copy `allegro.yaml`; `ffw_sh5.yaml` shows every option):
   - `model_xml` — any MJCF whose identified joints are driven by position servos (`<position>`
     or an affine `<general>`) with joint transmission.
   - `groups` — joints identified together with one shared delay. Split by motor type and by
     unit (rad vs m); groups whose dynamics do not interact can be identified independently.
     `drop_bodies` removes subtrees the group does not need (speed only).
   - `gravity_compensation: true` if the robot's controller cancels gravity; otherwise gravity
     stays in the model.
   - `start` — the kp to keep fixed and the values to start from, per joint. Without an entry the
     values of `model_xml` are used (as in `allegro.yaml`).
   - `bounds` — search range per parameter kind; the first regex matching the joint name wins.
   - `collect.home` — pose the excitation sines are centred on; `data` — where episodes are
     stored and read by default.
2. **Record episodes.** Each episode is one npz plus a json side-car:

   | key | content |
   |---|---|
   | `joint_names` | names of the columns of every joint array |
   | `tick/t`, `tick/q_cmd` | command stream: time [s], commanded positions `(N, nj)` |
   | `tick/sent`, `tick/phase` | optional: command actually sent; replay phase code |
   | `robot/t`, `robot/q` | measurement stream: receive time, measured positions `(M, nj)` |
   | `robot/new` | optional: sample is a new measurement |

   The full format, including the json, is in [Episode files](#episode-files). To record it:
   copy `scripts/sysid_robot_example.py`, put your robot's communication into its three methods
   (`read() -> (t, q)`, `send(q_cmd)`, `wait(dt)`), then

   ```bash
   python scripts/sysid_collect.py -c <robot> --group <group> --robot my_robot.py:MyRobot --dry-run
   python scripts/sysid_collect.py -c <robot> --group <group> --robot my_robot.py:MyRobot \
       --out data/sysid_episodes/<robot>_<group>
   ```

   `--dry-run` prints the planned tests without creating the robot. A real run asks before every
   episode (`--yes` turns that off), records one episode per joint and period (`--joints`,
   `--periods`, `--amp`, `--duration`), centres the sines on `collect.home` of the config — on
   the measured pose for joints without an entry — and applies the approach, settle, rate-limit
   and leash steps described above (`--approach-vmax`, `--approach-min-s`, `--vmax`, `--leash`).
   Start with one joint, a small `--amp` and a low `--vmax`, and keep the emergency stop at
   hand: the script checks joint range and speed, not collisions. Multi-joint or custom programs
   can be built with `grit.sysid.excitation.SineProgram` and passed to
   `grit.sysid.collect.run_episode`.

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
  arms, head): 12–27 s sines with periods from 0.6 s up. How they were recorded is described in
  [How the FFW-SH5 data was collected](#how-the-ffw-sh5-data-was-collected).
- The shipped assets (`ffw_sh5_sysid.xml` and the arm / hand MJCFs derived from it) come from an
  identification over all groups with the default episode split, so their values differ slightly
  from the single-group example above (e.g. right-arm joint-1 armature 6.41 vs 6.28). Both
  reproduce the measured trajectories to about 5 mrad.
- The hand groups (`hand_r`, `hand_l`) were identified from teleoperation recordings, which are
  not part of this repository; with such recordings in a folder, pass `--segments-dir`.
