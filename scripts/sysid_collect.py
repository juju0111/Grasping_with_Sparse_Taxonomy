"""scripts/sysid_collect.py — record sine-excitation episodes on *your* robot.

    # 1. look at the plan (nothing moves)
    python scripts/sysid_collect.py -c <robot> --group <group> --robot my_robot.py:MyRobot --dry-run
    # 2. record (asks before every episode unless --yes)
    python scripts/sysid_collect.py -c <robot> --group <group> --robot my_robot.py:MyRobot \\
        --out data/sysid_episodes/<robot>_<group>
    # 3. identify
    python scripts/sysid.py -c <robot> --groups <group> --data data/sysid_episodes/<robot>_<group>

``--robot`` names a class with three methods (``scripts/sysid_robot_example.py`` is a template)::

    __init__(self, joints, **kwargs)   joints = the group's joint names; kwargs from --robot-arg key=value
    read()  -> (t, q)                  time [s] and measured positions of those joints
    send(q_cmd)                        command positions of those joints
    wait(dt)                           let dt seconds pass

One episode is recorded per joint and period: the other joints of the group are held at the home
pose (``collect.home`` in the config, the measured pose where it has no entry). Every episode
starts with a slow approach to its start pose and a settle check; a rate limit and a leash keep
the command from running ahead of the robot. The files have the format ``scripts/sysid.py``
reads (docs/SYSID.md).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from grit.sysid.collect import load_robot, run_episode, sine_plan  # noqa: E402
from grit.sysid.config import load_config  # noqa: E402
from grit.sysid.model import build_spec  # noqa: E402
from grit.sysid.recorder import EpisodeRecorder  # noqa: E402


def _value(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {'true': True, 'false': False}.get(v.lower(), v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('-c', '--config', required=True)
    ap.add_argument('--group', required=True)
    ap.add_argument('--robot', required=True, help="'module:Class' or 'file.py:Class' (read / send / wait)")
    ap.add_argument('--robot-arg', action='append', default=[], metavar='KEY=VALUE', help='keyword argument for the robot class (repeatable)')
    ap.add_argument('--out', default=None, help='episode folder (default: data.dir of the config)')
    ap.add_argument('--joints', default=None, help='comma-separated subset of the group to excite (default: all)')
    ap.add_argument('--periods', default='0.6,1.0,1.5', help='sine periods [s], one episode per joint and period')
    ap.add_argument('--amp', type=float, default=0.15, help='sine amplitude [model unit], reduced where range or speed require')
    ap.add_argument('--duration', type=float, default=12.0)
    ap.add_argument('--control-dt', type=float, default=0.02, help='command period [s]')
    ap.add_argument('--robot-dt', type=float, default=0.01, help='how often the measurement is sampled [s]')
    ap.add_argument('--vmax', type=float, default=2.0, help='joint speed limit during the sine [unit/s]')
    ap.add_argument('--approach-vmax', type=float, default=0.1, help='joint speed limit while moving to the start pose')
    ap.add_argument('--approach-min-s', type=float, default=5.0)
    ap.add_argument('--leash', type=float, default=0.4, help='the command may lead the measurement by at most this much')
    ap.add_argument('--kind', default='sine_real')
    ap.add_argument('--dry-run', action='store_true', help='print the plan and exit; the robot is not created')
    ap.add_argument('--yes', action='store_true', help='do not ask before each episode')
    a = ap.parse_args()

    cfg = load_config(a.config)
    spec, info = build_spec(cfg, a.group)
    J = info['joints']
    model = spec.compile()
    rngs = np.array([model.jnt_range[model.joint(j).id] for j in J])
    home_cfg = (cfg.get('collect') or {}).get('home') or {}
    only = a.joints.split(',') if a.joints else None
    periods = [float(x) for x in a.periods.split(',')]

    robot = None
    if a.dry_run:
        q_now = np.array([home_cfg.get(j, 0.5 * (lo + hi)) for j, (lo, hi) in zip(J, rngs)])
    else:
        robot = load_robot(a.robot, J, **dict((kv.split('=', 1)[0], _value(kv.split('=', 1)[1])) for kv in a.robot_arg))
        _, q_now = robot.read()
        q_now = np.asarray(q_now, float)
        if q_now.shape != (len(J),):
            sys.exit('robot.read() returned %s positions, the group has %d joints' % (q_now.shape, len(J)))
    home = np.array([home_cfg.get(j, q_now[k]) for k, j in enumerate(J)])

    plan = sine_plan(J, rngs, home, periods, a.amp, a.vmax, a.duration, only=only)
    print('group %s: %d joints, home %s' % (a.group, len(J), np.round(home, 3).tolist()))
    for j, T, prog, note in plan:
        print('  %-24s T %.2f s  %s' % (j, T, note if prog is not None else 'SKIPPED: ' + note))
    todo = [p for p in plan if p[2] is not None]
    print('%d episodes, about %.0f s each plus the approach' % (len(todo), a.duration + 0.2))
    if a.dry_run:
        return

    out = a.out or cfg['data']['dir']
    os.makedirs(out, exist_ok=True)
    rec = EpisodeRecorder(out, prefix=cfg['data']['prefix'], verbose=False)
    n_ok = 0
    for j, T, prog, note in todo:
        if not a.yes and input('run %s T=%.2f s? [Enter = yes, s = skip, q = quit] ' % (j, T)).strip().lower() in ('s', 'q'):
            continue
        stamp = '%s_T%s' % (j, ('%.2f' % T).replace('.', 'p'))
        path, rc = run_episode(robot, prog, J, rec, stamp,
                               dict(kind=a.kind, opts=dict(preset=dict(name='single_%s' % j), vmax=a.vmax,
                                                           approach_vmax=a.approach_vmax), group=a.group, robot=a.robot),
                               a.control_dt, a.robot_dt, a.vmax, a.approach_vmax, leash=a.leash,
                               approach_min_s=a.approach_min_s)
        n_ok += rc.phase == 'done'
        print('%-46s %s  %s' % (os.path.basename(path or '(not saved)'), rc.phase, rc.msg))
    print('\n%d of %d episodes done -> %s' % (n_ok, len(todo), out))
    if hasattr(robot, 'close'):
        robot.close()


if __name__ == '__main__':
    main()
