"""scripts/sysid_collect_sim.py — record sine-excitation episodes on a *simulated* robot.

    python scripts/sysid_collect_sim.py -c ffw_sh5 --group arm_r --out output/sysid_episodes/arm_r_sim
    python scripts/sysid.py -c ffw_sh5 --groups arm_r --data output/sysid_episodes/arm_r_sim \\
        --kind sine_sim --val-period 1.0

The "robot" is the group's reduced model with hidden servo parameters (drawn around the config's
start values), a command transport delay and encoder noise. Episodes are recorded through the
same pieces a real collection uses — ``SineProgram`` → ``ReplayController`` (approach, settle,
replay, rate limit, leash) → ``EpisodeRecorder`` — and land in the same file format, so the whole
pipeline can be exercised without hardware and the identification can be checked against the
hidden values (``truth.json`` in the output folder; ``scripts/sysid.py`` prints them next to its
result).

To collect on a real robot, keep the loop in :func:`run_episode` and replace :class:`SimRobot`
by an object with the same three methods: ``read() -> (t, q)``, ``send(q_cmd)``, ``wait(dt)``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque

import mujoco
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from grit.sysid import fit as F  # noqa: E402
from grit.sysid.config import load_config  # noqa: E402
from grit.sysid.excitation import SineProgram, SineSpec  # noqa: E402
from grit.sysid.model import build_spec  # noqa: E402
from grit.sysid.recorder import EpisodeRecorder  # noqa: E402
from grit.sysid.replay import PHASES, ReplayController  # noqa: E402


class SimRobot:
    """MuJoCo stand-in for the robot: position servos, a command transport delay, noisy encoders."""

    def __init__(self, model, joints, q0, delay=0.05, noise=2e-4, seed=0):
        self.m, self.d = model, mujoco.MjData(model)
        self.qadr = [model.jnt_qposadr[model.joint(j).id] for j in joints]
        self.d.qpos[self.qadr] = q0
        self.d.ctrl[:] = q0
        mujoco.mj_forward(self.m, self.d)
        self.n_delay = int(round(delay / model.opt.timestep))
        self.fifo = deque([np.asarray(q0, float).copy()] * (self.n_delay + 1), maxlen=self.n_delay + 1)
        self.cmd = np.asarray(q0, float).copy()
        self.noise, self.rng = noise, np.random.default_rng(seed)

    def read(self):
        """→ (time [s], measured joint positions)."""
        return float(self.d.time), self.d.qpos[self.qadr] + self.rng.normal(0, self.noise, len(self.qadr))

    def send(self, q_cmd):
        self.cmd = np.asarray(q_cmd, float).copy()

    def wait(self, dt):
        """Advance by ``dt``: the command sent last is held and reaches the servos ``delay`` later."""
        for _ in range(int(round(dt / self.m.opt.timestep))):
            self.fifo.append(self.cmd)
            self.d.ctrl[:] = self.fifo[0]
            mujoco.mj_step(self.m, self.d)


def run_episode(robot, prog, joints, rec, stamp, meta, control_dt, robot_dt, vmax, approach_vmax, leash=0.4):
    """One excitation episode: approach the start pose, settle, play the program, record both streams."""
    t_track, q_track = prog.track()
    nj = len(joints)
    rc = ReplayController(t_track, q_track, 0.0, prog.total, np.full(nj, vmax), np.full(nj, approach_vmax),
                          np.arange(nj), approach_min_s=1.0, settle_tol=0.01, leash=leash)
    rec.start(meta=dict(meta, sine=prog.to_meta(), control_dt=control_dt, phase_codes=list(PHASES)), stamp=stamp)
    t, q = robot.read()
    rc.start(q)
    n_sub = max(1, int(round(control_dt / robot_dt)))
    while rc.running:
        t, q = robot.read()
        target = rc.step(control_dt, q)
        t_ep = rc.trace[-1][4]
        rec.add('tick', t=t, q_cmd=target, sent=True, phase=PHASES.index(rc.phase), t_sig=t_ep, q_sim=q)
        robot.send(target)
        for _ in range(n_sub):                       # encoder packets arrive faster than the command tick
            tr, qr = robot.read()
            rec.add('robot', t=tr, q=qr, new=True)
            robot.wait(control_dt / n_sub)
    rec.update_meta(result=dict(phase=rc.phase, msg=rc.msg))
    return rec.save(joint_names=np.array(joints)), rc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('-c', '--config', required=True)
    ap.add_argument('--group', required=True)
    ap.add_argument('--out', required=True, help='episode folder to create')
    ap.add_argument('--periods', default='0.6,1.0,1.5', help='sine periods [s], one episode per joint and period')
    ap.add_argument('--amp', type=float, default=0.15, help='sine amplitude [model unit], reduced where range or speed require')
    ap.add_argument('--duration', type=float, default=10.0)
    ap.add_argument('--control-dt', type=float, default=0.02)
    ap.add_argument('--robot-dt', type=float, default=0.004, help='encoder sample period [s]')
    ap.add_argument('--delay', type=float, default=0.05, help='hidden command transport delay [s]')
    ap.add_argument('--noise', type=float, default=2e-4, help='encoder noise (std, model unit)')
    ap.add_argument('--vmax', type=float, default=2.0)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()

    cfg = load_config(a.config)
    spec, info = build_spec(cfg, a.group)
    J = info['joints']
    rng = np.random.default_rng(a.seed)
    truth = {}
    for j, act in zip(J, info['actuators']):                 # hidden parameters around the start values
        for kd in F.KINDS:
            lo, hi = F.bounds(cfg, j, kd)
            truth[F.pname(j, kd)] = float(np.clip(info['nominal'][j][kd] * rng.uniform(0.6, 1.6), lo, hi))
        jt = spec.joint(j)
        jt.armature = truth[F.pname(j, 'armature')]
        jt.frictionloss = truth[F.pname(j, 'frictionloss')]
    for act in spec.actuators:
        act.biasprm[2] = -truth[F.pname(act.target, 'kv')]
    truth['delay'] = a.delay
    model = spec.compile()

    rngs = np.array([model.jnt_range[model.joint(j).id] for j in J])
    home_cfg = (cfg.get('collect') or {}).get('home') or {}
    home = np.array([home_cfg.get(j, float(np.clip(0.0, lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo))))
                     for j, (lo, hi) in zip(J, rngs)])
    os.makedirs(a.out, exist_ok=True)
    json.dump(truth, open(os.path.join(a.out, 'truth.json'), 'w'), indent=1)
    rec = EpisodeRecorder(a.out, prefix='episode_sine', verbose=False)
    periods = [float(x) for x in a.periods.split(',')]
    n = 0
    for k, j in enumerate(J):
        lo, hi = rngs[k]
        for T in periods:
            amp = min(a.amp, 0.8 * a.vmax * T / (2 * np.pi), 0.9 * (min(home[k] - lo, hi - home[k]) - 0.05))
            if amp <= 0:
                print('skip %s: home pose too close to the joint range' % j)
                continue
            prog = SineProgram(home, [SineSpec(j, k, float(home[k]), float(amp), T)], a.duration, ramp_s=1.0, dt=0.01)
            bad = prog.validate(rngs, a.vmax)
            if bad:
                print('skip %s T=%.2f: %s' % (j, T, '; '.join(bad)))
                continue
            start = np.clip(home + rng.uniform(-0.05, 0.05, len(J)), rngs[:, 0] + 0.02, rngs[:, 1] - 0.02)
            robot = SimRobot(model, J, start, delay=a.delay, noise=a.noise, seed=a.seed + n)
            path, rc = run_episode(robot, prog, J, rec, 'sim_%s_T%s' % (j, ('%.2f' % T).replace('.', 'p')),
                                   dict(kind='sine_sim', opts=dict(preset=dict(name='single_%s' % j)), group=a.group),
                                   a.control_dt, a.robot_dt, a.vmax, 0.5 * a.vmax)
            n += 1
            print('%-46s %s  %s' % (os.path.basename(path or '(not saved)'), rc.phase, rc.msg))
    print('\n%d episodes -> %s   (hidden parameters: truth.json)' % (n, a.out))


if __name__ == '__main__':
    main()
