# Arm in the loop

The released teachers control a free-floating wrist. This page covers the variant where the
hand is mounted on a robot arm and the wrist command has to pass through inverse kinematics
and position servos: a ROBOTIS SH5 hand on the 7-joint FFW arm, right or left.

```bash
python scripts/train.py   -c grasping_policy_teacher_arm                                   # right-arm teacher
python scripts/train.py   -c grasping_policy_teacher_arm --overrides 'hand_type_list=[left]' \
    'Training.arm_ik_null_qpos=[1.33,0.2618,0,-1.96,0,-0.93,0]'                            # left arm (mirrored nullspace target)
python scripts/distill.py -c distill_teacher_to_student_arm                                # → student
python scripts/evaluate.py --hand robotis_sh5 --env grasping_teacher --name-suffix _arm    # viewer
```

<p align="center"><img src="media/robotis_sh5_arm.webp" width="900" alt="SH5 hand on the FFW arm grasping and lifting six objects"/></p>

## How it works

The policy action is unchanged: `[Δxyz | Δrot6d | Δfinger]`. With `Training.arm_in_loop: true`

1. the orchestrator loads the hand config's `hand_arm_xml_path` (arm + hand MJCF) instead of
   `hand_xml_path`. The hand is welded to the arm flange; the mocap body is only a marker.
2. the action applier still writes the wrist target pose to the mocap body;
3. `ArmInLoopMixin` (`grit/training/arm_in_loop.py`) solves a batched IK
   (`grit/util/arm_ik.py`) for that pose and writes the 7 arm joint targets to `ctrl`;
4. the hand goes wherever the arm servos actually take it.

Arm actuators are recognised by the joint-name prefix `sh5_arm_`
(`hand_utils.ARM_JOINT_PREFIX`). Scenes without such actuators run exactly as before — every
hook is a no-op.

## Assets

| file (`asset/dextrous_hand/robotis_sh5/`) | what |
|---|---|
| `ffw_sh5_arm.xml`, `ffw_sh5_arm_left.xml` | 7-joint arm on the fixed robot base, system-identified joint parameters |
| `ffw_sh5_{rh,lh}_w_fore_arm_touch_contact_sysid.xml` | wrist-only hand with system-identified finger gains / armature / friction loss |
| `ffw_sh5_{rh,lh}_w_arm_touch_contact.xml` | arm + hand, **generated** by `scripts/build_sh5_arm_hand_xml.py` |
| `ffw_sh5_sysid.xml` | the full system-identified robot (reference; not used by training). Its header lists the identified transport delays |
| `asset/table/base_table_stiff.xml` | table with stiffer contact |

`ffw_sh5_rh_w_fore_arm_touch_contact.xml` (finger kp 30) is the model the bundled wrist-only
teacher was trained on and is left untouched. The arm + hand models are built from the
`_sysid` hands (finger kp 12).

Regenerate the arm + hand model, e.g. to move the robot base:

```bash
python scripts/build_sh5_arm_hand_xml.py --side right --base-pos 0.45 -0.25 0 --base-yaw-deg 180 --lift -0.25
```

The identified values come from the pipeline in [SYSID.md](SYSID.md); `scripts/sysid.py` re-runs it
on the recorded robot data in `data/real_robot/sine/` and can write a new result into these MJCFs.

## Config keys (`Training.*`)

All optional; the defaults leave the feature off.

| group | keys | purpose |
|---|---|---|
| scene | `arm_in_loop`, `table_offset`, `table_xml_path` | switch the scene; shift the table so the robot base stands beside it |
| IK | `arm_ik_mode` (`dls` \| `partial_step`), `arm_ik_iters`, `arm_ik_damping`, `arm_ik_nullspace_gain`, `arm_ik_null_qpos`, `arm_ik_limit_probe_deg`, `arm_qvel_max` | `dls` converges every tick; `partial_step` follows a fraction of the target per tick with a posture pull, like a streaming controller |
| control rate | `arm_ctrl_hz` | run target interpolation + IK several times inside one policy tick |
| gravity | `arm_gravcomp` (`false` \| `body` \| `actuator`), `arm_gravcomp_dr` | `actuator` adds the hand-weight torque as a servo feedforward, limited by the actuator force range |
| reset | `arm_home_qpos`, `arm_reset_bank`, `arm_bank_*`, `arm_reset_joint_noise` | start every episode from a reachable arm posture whose approach axis points at the object |
| randomisation | `arm_base_dr_xy`, `arm_base_dr_z`, `arm_base_dr_yaw_deg`, `ctrl_delay_arm_s`, `ctrl_delay_hand_s`, `ctrl_delay_dr_s`, `obj_perturb_*` | robot placement (fixed per world), command transport delay, pushes on the held object |
| observation | `arm_state_obs` (13), `act_hist_obs_k` (K × action), `wrist_hist_obs_k` (K × 9) | wrist tracking error + joint-limit proximity; action and wrist-pose history, which make the delayed system observable |
| action / reward | `wrist_action_ema`, `wrist_action_rate_w`, `pregrasp_open_*` | smooth wrist commands; open the hand before the grasp |

Handler key: `action_shaping.LIFT_Z_CAP_M` stops the lift once the object is that far above
its spawn height, so the lift stays inside the arm workspace.

The reset bank is built once at env creation (`arm_bank_samples` uniform joint samples → FK →
filters). 6 M samples take a few seconds on the GPU.

## Observation and warm start

The three obs blocks are appended at the end of the core observation, in front of the BPS
tail (`arm_state`, `act_hist`, `wrist_hist` in `obs_term_layout`). `load_from` therefore
works across the dimension change: `checkpoint.load_checkpoint` inserts zero input columns at
that position into the first actor / critic layers and the normaliser statistics, so the
loaded policy initially behaves exactly like its source.

`grasping_policy_teacher_arm.yaml` warm-starts from the bundled wrist-only SH5 teacher. Note
that this teacher was trained on the kp-30 hand, while the arm scene uses the kp-12
system-identified hand.

## Deploying a policy trained this way

Whatever sits between the policy and the robot has to reproduce the training-side processing:

* `wrist_action_ema`: the same first-order filter on the wrist Δ before it is applied.
* `act_hist`: push the action *after* the stage gating / filter, newest first.
* `wrist_hist`: past wrist poses expressed in the current wrist frame (Δp × 100, rot6d − I × 10).
* `arm_state`: tracking error from encoder FK vs. the commanded target (position × 10), and
  joint-limit proximity with a 0.5 rad window.
* `student_tip_contact_obs`: fingertip booleans = contact force above `student_tip_contact_thresh_n`.

## Status

No pretrained arm checkpoint is bundled. The port was validated by loading arm policies
trained with the original (pre-release) code base into this repository and evaluating them
with `scripts/eval_success.py` (30 training objects, deterministic):

| policy | original code, MuJoCo 3.17 | this repo, MuJoCo 3.17 | this repo, MuJoCo 4.1 (pinned) | this repo, MuJoCo 3.11 |
|---|---|---|---|---|
| right-arm teacher (lift \| strict) | 85.9 \| 84.6 (n = 2048) | 86.1 \| 84.2 (n = 2048) | 84.3 \| 82.8 (n = 2048) | 82.5 \| 81.0 (n = 2048) |
| left-arm teacher | 86.1 \| 84.5 (n = 1024) | 84.4 \| 83.0 (n = 1024) | 83.4 \| 81.5 (n = 1024) | 83.9 \| 82.3 (n = 1024) |
| right-arm teacher inside the student env | 84.5 \| 83.3 | 84.8 \| 83.4 (n = 1024) | 86.1 \| 84.5 (n = 1024) | — |
| right-arm student | 82.4 \| 80.3 | 82.5 \| 80.7 (n = 1024) | 83.2 \| 81.0 (n = 1024) | 80.3 \| 77.6 (n = 1024) |

With the same simulator version the numbers agree within sampling error (≈ ±1 % at n = 1024),
and per-term observation statistics, arm tracking error and IK residual match. Those
policies were trained on MuJoCo / MuJoCo Warp 3.17. On the pinned 4.1 they stay within about
2 points of that; on 3.11 they lose about 2–3 points — simulator-version effects, not code
differences.

Training an arm teacher from scratch with `grasping_policy_teacher_arm.yaml` has only been
smoke-tested (it runs, and the warm-started policy lifts from the first evaluation), not run
to convergence. The yaml is a single-stage transcription of a recipe that was originally
reached through several fine-tuning stages (randomisation ranges and Lagrangian targets were
tightened step by step; the final stage used table targets 0.002 / 0.0007 and `LAG_ETA`
0.15), so expect to iterate — e.g. start with smaller `arm_base_dr_*` / `ctrl_delay_dr_s` if
training stalls.

**Left arm:** the IK nullspace target is mirrored — also pass
`'Training.arm_ik_null_qpos=[1.33,0.2618,0,-1.96,0,-0.93,0]'`.

Not supported in the arm scene: the target ghost overlay of `evaluate.py`.
