"""Write identified values back into an MJCF.

For every identified joint the function sets, on the elements that carry the joint's name,
  <joint name=J>                      armature, frictionloss, damping="0"
  <position joint=J>                  kp, kv (``dampratio`` removed), forcerange
  <general joint=J biastype=affine>   gainprm="kp", biasprm="0 -kp -kv", forcerange
Attributes set on the element override whatever its default class says, so the file's class
structure is left alone and joints that share a class can get different values. The source file
is never modified; the result is written to a new path. Joints or actuators that live in an
``<include>``d file are not reached — apply the function to that file instead.

The transport delay cannot be expressed in MJCF. It is recorded in the header comment; emulate it
with a command buffer in the control loop (``Training.ctrl_delay_*`` in the RL environments).
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET

from .fit import pname


def load_groups(params_files):
    """Several ``params.json`` → (groups, source file per group); later files win."""
    groups, src = {}, {}
    for f in params_files:
        for g, og in json.load(open(f))['groups'].items():
            groups[g], src[g] = og, f
    return groups, src


def joint_values(groups):
    """→ {joint: dict(kp, kv, armature, frictionloss, forcerange)} from identified groups."""
    out = {}
    for og in groups.values():
        for j in og['joints']:
            nom, idn = og['nominal'][j], og['identified']
            out[j] = dict(kp=idn.get(pname(j, 'kp'), nom['kp']), kv=idn.get(pname(j, 'kv'), nom['kv']),
                          armature=idn.get(pname(j, 'armature'), nom['armature']),
                          frictionloss=idn.get(pname(j, 'frictionloss'), nom['frictionloss']),
                          damping=idn.get(pname(j, 'damping'), nom.get('damping', 0.0)),
                          forcerange=nom.get('forcerange'))
    return out


def write_identified(src_xml, dst_xml, groups, joint_prefix='', note='', overwrite=False, strict=True):
    """Copy ``src_xml`` to ``dst_xml`` with the identified values of ``groups`` (``params.json`` groups).

    joint_prefix: prefix the joints carry in ``src_xml`` (e.g. ``sh5_`` when the identified name is
                  ``arm_r_joint1`` and the asset calls it ``sh5_arm_r_joint1``).
    strict:       raise when an identified joint is missing from the file (False: skip it).
    → list of joints that were written.
    """
    if os.path.abspath(src_xml) == os.path.abspath(dst_xml):
        raise ValueError('refusing to overwrite the source MJCF; give another output path')
    if os.path.exists(dst_xml) and not overwrite:
        raise FileExistsError('%s exists (pass overwrite=True)' % dst_xml)
    text = open(src_xml).read()
    k = text.find('<mujoco')
    head, body = text[:k], text[k:]
    root = ET.fromstring(body, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    joints = {e.get('name'): e for e in root.iter('joint') if e.get('name')}
    acts = {}
    for sec in root.iter('actuator'):
        for e in sec:
            if isinstance(e.tag, str) and e.get('joint'):
                acts[e.get('joint')] = e
    done, missing = [], []
    f = lambda v: '%.4g' % v  # noqa: E731
    for j, v in joint_values(groups).items():
        n = joint_prefix + j
        je, ae = joints.get(n), acts.get(n)
        if je is None or ae is None:
            missing.append(n)
            continue
        je.set('armature', f(v['armature'])); je.set('frictionloss', f(v['frictionloss'])); je.set('damping', f(v['damping']))
        if ae.tag == 'position':
            ae.set('kp', '%g' % v['kp']); ae.set('kv', f(v['kv']))
            ae.attrib.pop('dampratio', None)
        elif ae.tag == 'general':
            ae.set('biastype', 'affine')
            ae.set('gainprm', '%g' % v['kp']); ae.set('biasprm', '0 -%g -%s' % (v['kp'], f(v['kv'])))
        else:
            raise ValueError('actuator of %s is <%s>; only <position> and affine <general> are supported' % (n, ae.tag))
        if v['forcerange']:
            ae.set('forcerange', '%g %g' % tuple(v['forcerange']))
            ae.attrib.pop('forcelimited', None)
        done.append(n)
    if missing and strict:
        raise KeyError('not in %s (joint + actuator elements by name): %s' % (src_xml, ', '.join(missing)))
    rows = []
    for g, og in groups.items():
        if not any(joint_prefix + j in done for j in og['joints']):
            continue
        vr = og.get('val_rmse') or og.get('train_rmse') or {}
        rows.append('       %-8s delay %3.0f ms · %s RMSE %s -> %s %s' % (
            g, og['identified'].get('delay', float('nan')) * 1e3, 'validation' if og.get('val_rmse') else 'train',
            vr.get('start'), vr.get('identified'), vr.get('unit', '')))
    hdr = ('<!-- System-identified actuation written by grit.sysid.asset from %s.%s\n'
           '     - changed: joint armature / frictionloss / damping, actuator kp / kv / forcerange of %d joints\n'
           '     - not expressible in MJCF: command transport delay per group (use a command buffer)\n%s\n-->\n'
           % (os.path.basename(src_xml), (' ' + note) if note else '', len(done), '\n'.join(rows)))
    out = ET.tostring(root, encoding='unicode')
    out = re.sub(r' />', '/>', out)
    os.makedirs(os.path.dirname(os.path.abspath(dst_xml)), exist_ok=True)
    with open(dst_xml, 'w') as fh:
        fh.write(head + hdr + out + '\n')
    return done


__all__ = ['load_groups', 'joint_values', 'write_identified']
