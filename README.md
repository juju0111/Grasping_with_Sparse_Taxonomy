<div align="center">

# Grasping with Sparse Taxonomy

### GPU-parallel dexterous grasping RL with MuJoCo Warp — one env, many hands, teacher → deployable student

[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1-blue)](https://github.com/google-deepmind/mujoco)
[![MuJoCo Warp](https://img.shields.io/badge/MuJoCo%20Warp-4.1-blue)](https://github.com/google-deepmind/mujoco_warp)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10%20cu128-ee4c2c)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python-3.12-3776ab)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="docs/media/hero_palm_view.gif" width="900" alt="seven hands grasping and lifting objects"/>

*Deterministic rollouts of the bundled teacher policies — every tile is a different hand, grasp taxonomy and object.*

</div>

---

## :sparkles: Highlights

* **One task, two policies, three files.** [`grasping_core.py`](grit/training/rl_envs/grasping_core.py)
  holds the grasp-and-lift task (observation blocks, reward mixer, curriculum, re-grasp retry);
  [`grasping_teacher.py`](grit/training/rl_envs/grasping_teacher.py) adds the privileged critic
  and Lagrangian penalty constraints (`env_name: grasping_teacher`);
  [`grasping_student.py`](grit/training/rl_envs/grasping_student.py) swaps in the deployable
  partial-view / masked / history observation (`grasping_student`). One level of inheritance,
  Warp kernels grouped by topic in `grasping_kernels/`. See [docs/ENV.md](docs/ENV.md).
* **Thousands of worlds on one GPU.** MuJoCo Warp simulates 2048 hand + object worlds in
  parallel (~160 k physics steps/s on an RTX 5090); a teacher trains in ~4 h.
* **Six hands in the release, zero per-hand tuning.** Shadow, Allegro, Tesollo DG-5F, ROBOTIS
  SH5, Inspire RH56 and Wuji Hand 2 — same yaml, same reward weights. The WIRobotics Allex hand
  trained with the same recipe and appears in the videos, but its vendor meshes are
  evaluation-only and cannot be redistributed, so its asset, config and checkpoint are not
  included.
  [docs/HANDS.md](docs/HANDS.md) explains how a hand is registered.
* **Teacher → student distillation.** DAgger + hybrid RL turns the privileged teacher into a
  policy that needs no contact sensors, no episode clock and no object tracking after the
  grasp, with a learned re-grasp trigger. [docs/DISTILL.md](docs/DISTILL.md).
* **Interactive parallel-world viewer** with contact markers, ghost target hand and a
  body gizmo, plus headless success-rate and video tools. [docs/EVAL.md](docs/EVAL.md).
* **No private dependencies.** The few simulation helpers the research code took from a lab
  package are re-implemented in `grit/util/sim_core/` (plain `mujoco` + `glfw` + `numpy`).

## :rocket: Getting started

```bash
conda create -n grit_share python=3.12 -y && conda activate grit_share
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0
pip install -r requirements.txt            # mujoco 4.1 · mujoco-warp 4.1 · warp 1.18 · …
```

Full instructions (GPU/driver requirements, headless servers, common errors): [docs/INSTALL.md](docs/INSTALL.md).

```bash
# 1. watch a pretrained teacher in the viewer (16 parallel worlds, any hand below)
python scripts/evaluate.py --save-dir pretrained/tesollo_grasping_teacher --hand tesollo --env grasping_teacher --nworld 16

# 2. measure success on 1024 worlds
python scripts/eval_success.py --save-dir pretrained/tesollo_grasping_teacher --hand tesollo --env grasping_teacher --nworld 1024

# 3. train a teacher from scratch (~4 h, 150 M steps) and distil it into a blind student (~3 h)
python scripts/train.py   -c grasping_policy_teacher                                   # tesollo; --overrides 'using_hand_name_list=[shadow]'
python scripts/distill.py -c distill_teacher_to_student                                # from the bundled tesollo teacher
```

Any yaml key can be overridden on the command line (Hydra dot-list):
`--overrides 'using_hand_name_list=[shadow]' nworld=1024 handler.termination.MAX_EPISODE_STEPS=300`.

## :video_game: Demo

Per-hand rollouts (three worlds each, hand · grasp taxonomy · object burned into every tile,
green frame = success) live in the **[gallery](docs/GALLERY.md)**:

| | | |
|---|---|---|
| [Allex](docs/gallery/allex.md) (videos only) | [Shadow Hand](docs/gallery/shadow.md) | [Allegro](docs/gallery/allegro.md) |
| [Tesollo DG-5F](docs/gallery/tesollo.md) | [ROBOTIS SH5](docs/gallery/robotis_sh5.md) | [Inspire RH56](docs/gallery/inspire.md) |
| [Wuji Hand 2](docs/gallery/wuji_hand2.md) | | |

Each hand page lists its rollout video and one collapsible clip per grasp taxonomy (27
taxonomies); [docs/gallery/index.html](docs/gallery/index.html) is a two-drop-down picker
(hand × taxonomy) that plays the clip — open it locally or serve `docs/` with GitHub Pages.
Every clip is a successful world rendered under the evaluation protocol (full episode window,
no early-success reset): approach → the stage rule lifts the wrist target → the wrist is frozen
for the hold phase until the episode ends. Worlds that needed a re-grasp retry are only used
when no retry-free success exists for that hand and taxonomy.

### Same grasp taxonomy, every hand

The finger-pose target the policy imitates is drawn from a 30-class grasp taxonomy (27
classes are shared by all hands shown). Rows are hands, columns three precision taxonomies —
*prismatic 2 finger* (thumb + index pads along the object), *prismatic 3 finger* (thumb +
index + middle) and *tip pinch* (thumb and index fingertips only). **Each hand lifts its own
object, and that object is the same across its row**, so the only thing that changes along a
row is the commanded grasp taxonomy; each cell is a successful world, shot from the palm side
so the participating fingers face the camera:

<p align="center"><img src="docs/media/taxonomy_grid_palm_view_1.gif" width="100%"/></p>
<p align="center"><img src="docs/media/taxonomy_grid_palm_view_2.gif" width="100%"/></p>

All taxonomies of one hand in one video: `docs/media/taxonomy_<hand>.mp4`; every taxonomy
common to the seven hands: `docs/media/taxonomy_grid_full_{1,2,3}.mp4`; one clip per hand ×
taxonomy with a two-drop-down picker: [docs/gallery](docs/GALLERY.md). Regenerate any subset
with `scripts/make_taxonomy_grid.py` (see [docs/EVAL.md](docs/EVAL.md)).

### Hand on an arm

The same task with the hand mounted on a 7-DoF arm: the policy commands the wrist pose, a
batched IK turns it into arm joint targets, and the arm and hand run on **system-identified**
actuation (armature, friction, gains and command delay fitted to recordings of the real robot,
see [docs/SYSID.md](docs/SYSID.md)). Closed-loop simulation rollouts of an arm student policy on
the full ROBOTIS FFW-SH5 model at a lab table: twelve objects, each with a commanded grasp type
(top right of the tile). The clip shows successful episodes only; over all 72 rollouts of these
twelve objects (three grasp types, two positions each) the object was lifted in 64:

<p align="center"><img src="docs/media/robotis_sh5_arm_lab.webp" width="900" alt="SH5 hand on the FFW arm grasping and lifting twelve different objects"/></p>

Setup, configs and validation numbers: [docs/ARM.md](docs/ARM.md). No arm checkpoint is bundled,
and the scene and control loop used for this clip belong to the deployment stack, which is not
part of this repository; inside the repository, `scripts/render_rollout.py --no-palm-view`
renders rollouts of a policy trained with `grasping_policy_teacher_arm.yaml`'s recipe.

**It also runs on the real robot.** A grasping policy trained on the system-identified FFW-SH5
model drives the real arm and hand: the simulation on the left mirrors the robot's state while
the policy runs, the camera view on the right shows the robot grasping and lifting real objects
with different commanded grasp taxonomies.

<p align="center"><img src="docs/media/real_deploy_sim_real_sync.webp" width="900" alt="simulation and real robot side by side while the grasping policy runs on the real FFW-SH5"/></p>

Full-resolution clip: [`docs/media/real_deploy_sim_real_sync.mp4`](docs/media/real_deploy_sim_real_sync.mp4).
The robot interface and perception used for the deployment are not part of this repository.

**As a skill inside a larger system.** Because the policy only needs an object and a commanded
grasp taxonomy, it can serve as the grasp primitive of a contact-rich manipulation pipeline. In
the clip below it is called by a task-and-motion planner for a pick-and-place task on the real
robot: during the first 10 s of the clip (shown at 4x speed) the scene is deliberately disturbed to
create a failure case, after which the planner takes over, re-grasps with the policy and places the
fruits into the bowls.

<p align="center"><img src="docs/media/pick_and_place_failure_recovery.webp" width="900" alt="real FFW-SH5: pick-and-place with failure recovery, the grasping policy used as the grasp skill of a task-and-motion planner"/></p>

Same clip at 2x speed: [`docs/media/pick_and_place_failure_recovery.mp4`](docs/media/pick_and_place_failure_recovery.mp4).
The task-and-motion planner is a separate system and is not part of this repository.


## :trophy: Model zoo

All teachers: `grasping_teacher`, 30 training objects, 2048 worlds, 150 M control steps, the
`grasping_policy_teacher` recipe with only `using_hand_name_list` changed. No student
checkpoint is bundled — `scripts/distill.py -c distill_teacher_to_student` produces one from
any of these teachers in about three hours (see [docs/DISTILL.md](docs/DISTILL.md)).
Success = strict success on 1024 worlds over one full episode window (`scripts/eval_success.py`,
deterministic policy); lift = object held ≥ 5 cm above its spawn at the end.

| hand | actuators | success \| lift | checkpoint |
|---|---|---|---|
| Shadow Dexterous Hand | 18 | 92.8 % \| 97.0 % | `pretrained/shadow_grasping_teacher` |
| Wonik Allegro | 16 | 93.0 % \| 96.4 % | `pretrained/allegro_grasping_teacher` |
| Tesollo DG-5F | 20 | 88.8 % \| 92.5 % | `pretrained/tesollo_grasping_teacher` |
| Wuji Hand 2 | 20 | 70.7 % \| 83.6 % | `pretrained/wuji_hand2_grasping_teacher` |
| ROBOTIS FFW SH5 | 20 | 87.4 % \| 93.6 % | `pretrained/robotis_sh5_grasping_teacher` |
| Inspire RH56 | 6 | 83.5 % \| 90.1 % | `pretrained/inspire_grasping_teacher` |

Each checkpoint directory holds `config.yaml` (the fully resolved run config) and
`<hand>_<env>_<steps>.pt`; `evaluate.py` / `eval_success.py` / `distill.py` rebuild the exact
training env from it. Numbers: `scripts/eval_success.py`, 1024 worlds, deterministic policy,
one full episode window; *success* = strict (fingers on the taxonomy band and the object in
the lift band at the end), *lift* = object held ≥ 5 cm above its spawn.

## :book: Documentation

| | |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | environment, pinned versions, headless / Xvfb, troubleshooting |
| [docs/ENV.md](docs/ENV.md) | the task: episode phases, observation layout, action, reward terms, presets & flags |
| [docs/TRAIN.md](docs/TRAIN.md) | training loop, config inheritance, the knobs that matter, reading the logs |
| [docs/DISTILL.md](docs/DISTILL.md) | student observation constraints, DAgger + hybrid RL, re-grasp head |
| [docs/EVAL.md](docs/EVAL.md) | viewer keys, success evaluation, video rendering |
| [docs/GALLERY.md](docs/GALLERY.md) | per-hand rollouts, taxonomy clips, interactive picker |
| [docs/HANDS.md](docs/HANDS.md) | the six released hands and how to add one |
| [docs/ARM.md](docs/ARM.md) | hand mounted on a robot arm: IK in the loop, system-identified SH5 assets, arm teacher / student configs |
| [docs/SYSID.md](docs/SYSID.md) | system identification: fit joint armature / friction / gains / delay of an MJCF to recorded robot trajectories, write the result back into the asset |

## :file_folder: Repository layout

```
Grasping_with_Sparse_Taxonomy/
├── asset/            # hand MJCF + meshes (6 hands), floor / table, 83 tabletop objects
├── config/
│   ├── training/     # base.yaml → grasping_policy_async_best → …_w_ground_force → grasping_policy_teacher
│   │                 # distill_teacher_to_student.yaml · grit_<hand>.yaml (env-only)
│   ├── sysid/        # robot descriptions for system identification
│   └── <hand>/       # per-hand env config (asset path, wrist body, gains)
├── data/             # bps_basis_points.npz · real_robot/sine/ (FFW-SH5 excitation recordings)
├── docs/             # documentation + media
├── grit/
│   ├── util/         # scene builder (HandUtils), CPU parser, warp kernels (action / cond / partial view), viewer
│   │   ├── sim_core/ # self-contained MuJoCo parser / viewer / transforms / merge_mjcfs
│   │   └── hand_info/<hand>/  # finger / site tables + grasp taxonomy annotations
│   ├── model/        # policies (registry) + observation normaliser
│   ├── sysid/        # system identification (mujoco.sysid): reduced model, fit, MJCF write-back, recorder, replay
│   └── training/     # orchestrator (GPU scene), SubEnvHandler/BaseRLEnv, PPO, builders, checkpoint, evaluation
│       └── rl_envs/  # grasping_core.py · grasping_teacher.py · grasping_student.py · grasping_kernels/
├── pretrained/       # bundled checkpoints
└── scripts/          # train.py · distill.py · evaluate.py · eval_success.py · render_rollout.py · sysid.py · sysid_collect.py · sysid_collect_sim.py · …
```

## :bulb: How it works, briefly

Each world holds a mocap-driven floating hand and one object on a table. The policy outputs
a wrist Δpose and finger position targets at 25 Hz (8 physics substeps of 5 ms). The
observation is proprioception, the object pose relative to the wrist, a grasp-taxonomy
finger target, a 1024-point BPS shape descriptor and a stage clock; the critic also sees
privileged object state. Episodes run approach → scripted lift → hold, with an automatic
re-grasp retry after a drop and early termination on success. Rewards combine approach /
finger / mimic shaping, contact-quality bonuses (contact ratio, force closure, semantic
contact recall), lift + hold rewards and penalties whose weights are Lagrange multipliers
that rise while a constraint (self-collision, table contact, crushing force, …) is violated.
The student is trained on the same env with sensors masked and a frozen partial-view
shape descriptor. Full description: [docs/ENV.md](docs/ENV.md).

## :page_facing_up: Assets & license

Code: MIT (`LICENSE`). **The assets are not MIT.** Each hand MJCF is adapted from a public
vendor description and keeps that description's license, reproduced as a `LICENSE` file next
to the model — Shadow Hand (Apache-2.0), Allegro (BSD-2-Clause), Tesollo DG-5F (BSD-3-Clause),
ROBOTIS FFW SH5 (Apache-2.0), Wuji Hand 2 (MIT); the Inspire RH56 upstream terms are still
being confirmed. The WIRobotics Allex hand is deliberately **not** distributed: its STL meshes
are released for evaluation only and may not be redistributed. The full source/license table is in
[`asset/dextrous_hand/README.md`](asset/dextrous_hand/README.md). The tabletop objects are taken
from two public dexterous-grasping datasets and keep their original licenses:

* [**GraspXL**](https://github.com/zdchan/graspxl) (Zhang et al., ECCV 2024) — the object set
  prepared by its pipeline (`asset/object/new_training_set`); the 19 YCB objects in it are
  [CC BY 4.0](https://registry.opendata.aws/ycb-benchmarks/), the GraspXL processing is
  CC BY-NC 4.0.
* [**RobustDexGrasp**](https://github.com/zdchan/RobustDexGrasp) (Zhang et al., 2025) — its
  training objects (`asset/object/mixed_train`), released under CC BY-NC 4.0 and derived from
  [ShapeNet](https://shapenet.org/terms) and [PartNet-Mobility](https://sapien.ucsd.edu/about),
  whose terms restrict use to **non-commercial research**. Do not use this folder commercially.

## :pray: Acknowledgements

Thanks to the authors of [GraspXL](https://github.com/zdchan/graspxl) and
[RobustDexGrasp](https://github.com/zdchan/RobustDexGrasp) for releasing their object assets,
which this repository uses as its training and evaluation objects, and to the hand vendors
for their public robot descriptions. The simulator is [MuJoCo](https://github.com/google-deepmind/mujoco)
with [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).

## :mortar_board: Citation

If you use this code or the pretrained policies, please cite:

```bibtex
@inproceedings{park2026grit,
  title={Learning Dexterous Grasping from Sparse Taxonomy Guidance},
  author={Park, Juhan and Yoon, Taerim and Kim, Seungmin and Kim, Joong-Gil and Ye, Wontae and Park, Jeongeun and Chai, Yoonbyung and Cho, Geonwoo and Cho, Geunwoo and Kim, Dohyeong and Lee, Kyungjae and Kim, Yong-Jae and Choi, Sungjoon},
  booktitle={2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages={12544--12551},
  year={2026},
  organization={IEEE},
  doi={10.1109/IROS61738.2026.11776676}
}
```
