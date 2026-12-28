"""Identification config: ``config/sysid/<robot>.yaml``.

    model_xml: asset/.../robot.xml        # kinematics + inertia (path relative to the repo root)
    gravity_compensation: true            # the real controller cancels gravity → gravcomp=1 on every body
    data: {dir: data/real_robot/sine, prefix: episode_sine, kind: sine_real}
    start:                                # optional servo values to start from (default: values in model_xml)
      <joint>: {kp: , kv: , armature: , frictionloss: , damping: , forcerange: [lo, hi]}
    bounds:                               # first regex that matches the joint name wins
      - {match: 'arm_._joint[12]', kp: [lo, hi], kv: [...], armature: [...], frictionloss: [...], damping: [...]}
    groups:
      <group>:
        joints: [...]                     # identified together, one shared delay
        drop_bodies: [...]                # optional subtrees removed from the model (speed only)
        unit: [mrad, 1000.0]              # report unit and scale from the model unit
        joint_limits: true                # keep joint limits in the identification model
        delay0: 0.07                      # initial transport delay [s]
"""
from __future__ import annotations

import os
import re

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_DIR = os.path.join(REPO, 'config', 'sysid')
KINDS = ('armature', 'frictionloss', 'kv')                       # identified by default (kp fixed)
ALL_KINDS = ('armature', 'frictionloss', 'kv', 'kp', 'damping')


def repo_path(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def load_config(name_or_path):
    """Config name (``ffw_sh5``) or yaml path → dict with defaults filled in."""
    path = name_or_path if os.path.exists(name_or_path) else os.path.join(CONFIG_DIR, name_or_path + '.yaml')
    if not os.path.exists(path):
        have = sorted(f[:-5] for f in os.listdir(CONFIG_DIR) if f.endswith('.yaml'))
        raise FileNotFoundError('no sysid config %r (available: %s)' % (name_or_path, ', '.join(have)))
    cfg = yaml.safe_load(open(path)) or {}
    cfg['name'] = os.path.splitext(os.path.basename(path))[0]
    cfg['model_xml'] = repo_path(cfg['model_xml'])
    cfg.setdefault('gravity_compensation', False)
    cfg.setdefault('contacts', False)
    cfg.setdefault('timestep', None)
    cfg.setdefault('start', {})
    cfg.setdefault('bounds', [])
    d = cfg.setdefault('data', {})
    d.setdefault('dir', 'data/sysid_episodes'); d.setdefault('prefix', 'episode'); d.setdefault('kind', None)
    d['dir'] = repo_path(d['dir'])
    for g, gc in cfg['groups'].items():
        gc.setdefault('drop_bodies', []); gc.setdefault('unit', ['', 1.0]); gc.setdefault('joint_limits', True)
        gc.setdefault('delay0', 0.07)
    return cfg


def bounds(cfg, joint, kind):
    """(lo, hi) of ``kind`` for ``joint`` — first ``bounds`` entry whose ``match`` regex fits the joint name."""
    for b in cfg['bounds']:
        if re.fullmatch(b['match'], joint) and kind in b:
            lo, hi = b[kind]
            return float(lo), float(hi)
    raise KeyError('config %s: no bounds for %s of joint %s' % (cfg.get('name'), kind, joint))


__all__ = ['REPO', 'KINDS', 'ALL_KINDS', 'load_config', 'bounds', 'repo_path']
