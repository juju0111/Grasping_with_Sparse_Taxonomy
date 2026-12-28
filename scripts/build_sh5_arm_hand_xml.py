"""Build the arm-in-loop MJCF: ROBOTIS FFW-SH5 arm (7 joints) + the SH5 hand, right or left.

The result (``asset/dextrous_hand/robotis_sh5/ffw_sh5_{rh,lh}_w_arm_touch_contact.xml``) is what
``Training.arm_in_loop: true`` loads instead of the wrist-only hand MJCF. It is generated from
two files in the same folder, so re-run this script after editing either of them:

  1. the wrist-only hand MJCF is the parent — by default the **system-identified** one
     (``ffw_sh5_{rh,lh}_w_fore_arm_touch_contact_sysid.xml``; pass ``--hand-xml`` for another) —
     and the arm model (``ffw_sh5_arm.xml`` / ``ffw_sh5_arm_left.xml``: one arm actuated with
     system-identified servo gains, the rest of the robot a fixed visual) is attached with the
     prefix ``sh5_``;
  2. the mocap↔hand weld is replaced by an **arm flange (sh5_arm_{r,l}_link7) ↔ hand
     (hx5_{r,l}_base)** weld with the real mounting geometry. The mocap body stays as a command
     marker only;
  3. the lift joint is removed and its height baked into ``arm_base_link`` (fixed per episode);
  4. contacts between the arm wrist cluster and the hand base / fore-arm dummy are excluded,
     and the fore-arm dummy box of the hand MJCF (same place as the real fore-arm) is made
     non-colliding and invisible (its body/site stay so the sensor layout is unchanged).

Every hand-side name (body / joint / actuator / sensor) is unchanged, so the hand pipeline runs
as is. The arm actuators are ``sh5_arm_{r,l}_joint{1..7}``, appended after the hand actuators.

usage:
  python scripts/build_sh5_arm_hand_xml.py [--side right|left] [--base-pos X Y Z]
                                           [--base-yaw-deg 180] [--lift -0.25] [--hand-xml FILE]

The default placement (right: base 0.45 -0.25 0, left: its y mirror) puts the object spawn area
~0.45 m in front of the shoulder, at the shoulder height of a 0.85 m table with lift 0 on the
real robot.
"""
import argparse
import math
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[1]
HAND_DIR = ROOT / "asset" / "dextrous_hand" / "robotis_sh5"
PREFIX = "sh5_"
# relpose = arm_{s}_link7 → hx5_{s}_base mounting geometry of the real robot (pos, quat wxyz)
SIDES = {
    "right": dict(s="r", arm_xml=HAND_DIR / "ffw_sh5_arm.xml",
                  src_hand=HAND_DIR / "ffw_sh5_rh_w_fore_arm_touch_contact_sysid.xml",
                  out=HAND_DIR / "ffw_sh5_rh_w_arm_touch_contact.xml",
                  relpose=[0.0, 0.0, -0.078, 0.0, 0.7071068, 0.7071068, 0.0], base_pos=[0.45, -0.25, 0.0]),
    "left": dict(s="l", arm_xml=HAND_DIR / "ffw_sh5_arm_left.xml",
                 src_hand=HAND_DIR / "ffw_sh5_lh_w_fore_arm_touch_contact_sysid.xml",
                 out=HAND_DIR / "ffw_sh5_lh_w_arm_touch_contact.xml",
                 relpose=[0.0, 0.0, -0.078, 0.0, -0.7071068, 0.7071068, 0.0], base_pos=[0.45, 0.25, 0.0]),
}


def build(base_pos=None, base_yaw_deg=180.0, lift=-0.25, out=None, verbose=True, side="right", hand_xml=None):
    S = SIDES[side]; s = S["s"]
    out = out or S["out"]
    base_pos = base_pos or S["base_pos"]
    HAND_BASE, FLANGE, FOREARM_DUMMY = f"hx5_{s}_base", PREFIX + f"arm_{s}_link7", f"sh5_{s}_arm_part"
    HAND_RELPOSE = S["relpose"]
    parent = mujoco.MjSpec.from_file(str(hand_xml or S["src_hand"]))
    child = mujoco.MjSpec.from_file(str(S["arm_xml"]))

    # (3) fixed lift: drop the joint/actuator, bake the height into the body pos
    for a in list(child.actuators):
        if a.name == "lift_joint":
            child.delete(a)
    child.delete(child.joint("lift_joint"))
    arm_base = child.body("arm_base_link")
    p = list(arm_base.pos); p[2] += float(lift); arm_base.pos = p

    # (1) attach
    yaw = math.radians(base_yaw_deg)
    fr = parent.worldbody.add_frame(
        name="sh5_robot_base_frame", pos=list(base_pos),
        quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    parent.attach(child, prefix=PREFIX, frame=fr)

    # (2) replace the mocap weld by the flange↔hand weld
    for e in list(parent.equalities):
        if e.type == mujoco.mjtEq.mjEQ_WELD and HAND_BASE in (e.name1, e.name2):
            parent.delete(e)
    w = parent.add_equality()
    w.name = "sh5_arm_hand_mount"
    w.type = mujoco.mjtEq.mjEQ_WELD
    w.objtype = mujoco.mjtObj.mjOBJ_BODY
    w.name1, w.name2 = FLANGE, HAND_BASE
    d = [0.0] * int(mujoco.mjNEQDATA)   # 12 from MuJoCo 3.17 on (11 up to 3.11)
    d[3:10] = HAND_RELPOSE              # relpose (pos, quat); anchor stays 0
    d[10] = 1.0                         # torquescale
    w.data = d
    w.solref = [0.004, 1.0]
    w.solimp = [0.99, 0.999, 0.001, 0.5, 2.0]

    # (4) contact excludes + silence the fore-arm dummy
    for a in (f"arm_{s}_link7", f"arm_{s}_link6", f"arm_{s}_link5"):
        for b in (HAND_BASE, FOREARM_DUMMY):
            ex = parent.add_exclude()
            ex.bodyname1, ex.bodyname2 = PREFIX + a, b
    for g in parent.body(FOREARM_DUMMY).geoms:
        g.contype, g.conaffinity = 0, 0
        g.rgba = [0, 0, 0, 0]

    m = parent.compile()
    Path(out).write_text(parent.to_xml())
    if verbose:
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
        print(f"[build] {out}")
        print(f"  nq={m.nq} nv={m.nv} nu={m.nu} nbody={m.nbody} ngeom={m.ngeom} neq={m.neq}")
        print("  arm actuators:", [n for n in names if f"arm_{s}_" in n])
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", choices=list(SIDES), default="right")
    ap.add_argument("--base-pos", type=float, nargs=3, default=None, help="default: per side (see SIDES)")
    ap.add_argument("--hand-xml", default=None, help="parent hand MJCF (default: the *_sysid.xml of that side)")
    ap.add_argument("--base-yaw-deg", type=float, default=180.0)
    ap.add_argument("--lift", type=float, default=-0.25)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build(a.base_pos, a.base_yaw_deg, a.lift, out=a.out, side=a.side, hand_xml=a.hand_xml)
