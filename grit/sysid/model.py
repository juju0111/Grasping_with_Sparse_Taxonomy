"""Lightweight identification model of one joint group.

The robot MJCF is read as it is and reduced to what the actuation dynamics of the group need:
  - only the group's joints stay; every other joint is deleted, so its body is welded to the
    parent and keeps contributing mass (a free-floating base becomes a fixed base)
  - all body inertias are written explicitly from the compiled full model, then geoms, sites and
    meshes are removed (the reduced model compiles in milliseconds)
  - optional gravity compensation on every body, for robots whose controller cancels gravity
  - contacts off (excitation poses are collision-free); joint limits and frictionloss stay
  - joint damping is folded into the actuator velocity gain: both act as -c·qdot and cannot be
    told apart from position data, so damping is set to 0 and kv = kv + damping
  - kv is written as an explicit value (a ``dampratio`` would follow kp around)
  - one ``jointpos`` sensor ``<joint>_pos`` per joint
"""
from __future__ import annotations

import os

import mujoco
import numpy as np

SERVO_KEYS = ('kp', 'kv', 'damping', 'armature', 'frictionloss', 'forcerange')


def build_spec(cfg, group, merge_damping=True):
    """→ (spec, info). ``info``: joints, actuators, nominal (start values per joint), timestep, …

    The welded pose of the deleted joints is qpos0. With gravity compensation and contacts off the
    inertia seen by the remaining joints does not depend on it for serial chains whose kept joints
    only carry their descendants (arms, head) or the total mass (a lift axis).
    """
    gc = cfg['groups'][group]
    joints = list(gc['joints'])
    spec = mujoco.MjSpec.from_file(os.path.abspath(cfg['model_xml']))
    if cfg.get('timestep'):
        spec.option.timestep = float(cfg['timestep'])
    full = spec.compile()

    inertial = {full.body(i).name: (float(full.body_mass[i]), full.body_ipos[i].copy(), full.body_iquat[i].copy(),
                                     full.body_inertia[i].copy()) for i in range(1, full.nbody)}
    act_of = {}
    for a in range(full.nu):
        if full.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            act_of[full.joint(int(full.actuator_trnid[a, 0])).name] = a
    nominal = {}
    for jn in joints:
        if jn not in act_of:
            raise KeyError('joint %r has no joint-transmission actuator in %s' % (jn, cfg['model_xml']))
        j, a = full.joint(jn), act_of[jn]
        fr = full.actuator_forcerange[a].tolist()
        nominal[jn] = dict(kp=float(full.actuator_gainprm[a, 0]), kv=float(-full.actuator_biasprm[a, 2]),
                           armature=float(j.armature[0]), damping=float(j.damping[0]),
                           frictionloss=float(j.frictionloss[0]),
                           forcerange=fr if fr[0] < fr[1] else None, actuator=full.actuator(a).name)
        st = (cfg.get('start') or {}).get(jn)
        if st:
            nominal[jn].update({k: (list(st[k]) if k == 'forcerange' else float(st[k])) for k in SERVO_KEYS if k in st})
            nominal[jn]['start_from_config'] = True

    body_names = {full.body(i).name for i in range(full.nbody)}
    keep_j = set(joints)
    # delete in the order actuators → joints → bodies
    for act in list(spec.actuators):
        if act.target not in keep_j:
            spec.delete(act)
    for ex in list(spec.excludes):
        spec.delete(ex)
    for eq in list(spec.equalities):
        spec.delete(eq)
    for tn in list(spec.tendons):
        spec.delete(tn)
    for sn in list(spec.sensors):
        spec.delete(sn)
    for jt in list(spec.joints):
        if jt.name not in keep_j:
            spec.delete(jt)
    for r in gc.get('drop_bodies') or []:
        if r in body_names:
            spec.delete(spec.body(r))      # body handles taken before this are invalid → re-list below

    for jn in joints:
        jt, nom = spec.joint(jn), nominal[jn]
        jt.armature = nom['armature']
        jt.frictionloss = nom['frictionloss']
        jt.damping[0] = nom['damping']
    for act in spec.actuators:
        nom = nominal[act.target]
        act.gainprm[0] = nom['kp']
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.biasprm[1] = -nom['kp']
        if nom['forcerange'] is not None:
            act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            act.forcerange = nom['forcerange']
    for b in list(spec.bodies):
        if b.name == 'world' or b.name not in inertial:
            continue
        mass, ipos, iquat, inertia = inertial[b.name]
        b.explicitinertial = True
        b.mass = max(mass, 1e-9)
        b.ipos = ipos
        b.iquat = iquat
        b.inertia = np.maximum(inertia, 1e-12)
        if cfg.get('gravity_compensation'):
            b.gravcomp = 1.0
    for g in list(spec.geoms):
        spec.delete(g)
    for s in list(spec.sites):
        spec.delete(s)
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    for x in list(spec.materials) + list(spec.textures):
        spec.delete(x)
    if not cfg.get('contacts'):
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    if merge_damping:
        for jn in joints:
            nominal[jn]['kv_actuator_only'] = nominal[jn]['kv']
            nominal[jn]['kv'] = nominal[jn]['kv'] + nominal[jn]['damping']
            nominal[jn]['damping'] = 0.0
            spec.joint(jn).damping[0] = 0.0
    for act in spec.actuators:
        act.biasprm[2] = -nominal[act.target]['kv']
    if not gc.get('joint_limits', True):
        # e.g. fingers that overshoot the modelled range on the real robot: a limit would stop the
        # simulated joint there and the mismatch would leak into the dynamic parameters
        for jn in joints:
            spec.joint(jn).limited = mujoco.mjtLimited.mjLIMITED_FALSE
    for jn in joints:
        spec.add_sensor(name=jn + '_pos', type=mujoco.mjtSensor.mjSENS_JOINTPOS,
                        objtype=mujoco.mjtObj.mjOBJ_JOINT, objname=jn)
    info = dict(group=group, joints=joints, actuators=[nominal[j]['actuator'] for j in joints], nominal=nominal,
                timestep=float(spec.option.timestep), integrator=int(full.opt.integrator),
                merge_damping=merge_damping, joint_limits=bool(gc.get('joint_limits', True)),
                unit=list(gc.get('unit') or ['', 1.0]))
    return spec, info


__all__ = ['build_spec', 'SERVO_KEYS']
