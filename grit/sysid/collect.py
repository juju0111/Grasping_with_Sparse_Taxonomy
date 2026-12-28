"""Collecting excitation episodes: the robot interface, the episode loop, the sine plan.

A robot is any object with three methods (see :class:`Robot`)::

    read()        -> (t, q)   time [s] and measured positions of the group's joints, in order
    send(q_cmd)               command positions for the same joints
    wait(dt)                  let ``dt`` seconds pass (sleep on hardware, step in simulation)

:func:`run_episode` drives it through ``SineProgram`` → ``ReplayController`` (approach, settle,
replay, rate limit, leash) → ``EpisodeRecorder``; :func:`sine_plan` builds one single-joint sine
program per joint and period. ``scripts/sysid_collect.py`` uses them with a robot class you
provide, ``scripts/sysid_collect_sim.py`` with :class:`SimRobot`.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
from collections import deque
from typing import Protocol

import mujoco
import numpy as np

from .excitation import SineProgram, SineSpec
from .replay import PHASES, ReplayController


class Robot(Protocol):
    """Interface a robot has to offer for collection. Joint order = the order given at construction."""

    def read(self): ...            # -> (t [s], q (nj,))
    def send(self, q_cmd): ...     # command positions (nj,)
    def wait(self, dt): ...        # let dt seconds pass


def load_robot(target, joints, **kwargs):
    """``'pkg.module:Class'`` or ``'path/to/file.py:Class'`` → ``Class(joints=[...], **kwargs)``."""
    where, _, cls = target.rpartition(':')
    if not where:
        raise ValueError("robot must be given as 'module:Class' or 'file.py:Class', got %r" % target)
    if where.endswith('.py') or os.path.sep in where:
        spec = importlib.util.spec_from_file_location('sysid_user_robot', where)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(where)
    return getattr(mod, cls)(joints=list(joints), **kwargs)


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


def run_episode(robot, prog, joints, rec, stamp, meta, control_dt, robot_dt, vmax, approach_vmax, leash=0.4,
                approach_min_s=1.0, settle_tol=0.01):
    """One excitation episode: approach the start pose, settle, play the program, record both streams."""
    t_track, q_track = prog.track()
    nj = len(joints)
    rc = ReplayController(t_track, q_track, 0.0, prog.total, np.full(nj, vmax), np.full(nj, approach_vmax),
                          np.arange(nj), approach_min_s=approach_min_s, settle_tol=settle_tol, leash=leash)
    rec.start(meta=dict(meta, sine=prog.to_meta(), control_dt=control_dt, phase_codes=list(PHASES),
                        settle_tol=settle_tol, leash=leash, approach_min_s=approach_min_s), stamp=stamp)
    t, q = robot.read()
    rc.start(q)
    n_sub = max(1, int(round(control_dt / robot_dt)))
    t_last = None
    while rc.running:
        t, q = robot.read()
        target = rc.step(control_dt, q)
        t_ep = rc.trace[-1][4]
        rec.add('tick', t=t, q_cmd=target, sent=True, phase=PHASES.index(rc.phase), t_sig=t_ep, q_sim=q)
        robot.send(target)
        for _ in range(n_sub):                       # encoder packets arrive faster than the command tick
            tr, qr = robot.read()
            rec.add('robot', t=tr, q=qr, new=bool(tr != t_last))    # a repeated time stamp = no new measurement
            t_last = tr
            robot.wait(control_dt / n_sub)
    rec.update_meta(result=dict(phase=rc.phase, msg=rc.msg))
    return rec.save(joint_names=np.array(joints)), rc


def sine_plan(joints, ranges, home, periods, amp, vmax, duration, ramp_s=1.0, margin=0.05, only=None):
    """One single-joint sine program per joint and period → list of (joint, period, SineProgram | None, note).

    The amplitude is ``amp`` reduced where the peak speed (80 % of ``vmax``) or the distance from
    ``home`` to the joint range requires. A program that cannot be built comes back as None with
    the reason in ``note``."""
    plan = []
    home = np.asarray(home, float)
    for k, j in enumerate(joints):
        if only and j not in only:
            continue
        lo, hi = ranges[k]
        for T in periods:
            a = min(amp, 0.8 * vmax * T / (2 * np.pi), 0.9 * (min(home[k] - lo, hi - home[k]) - margin))
            if a <= 0:
                plan.append((j, T, None, 'home pose too close to the joint range'))
                continue
            prog = SineProgram(home, [SineSpec(j, k, float(home[k]), float(a), T)], duration, ramp_s=ramp_s, dt=0.01)
            bad = prog.validate(ranges, vmax)
            plan.append((j, T, None, '; '.join(bad)) if bad else (j, T, prog, 'amp %.4f, peak speed %.3f' % (a, 2 * np.pi * a / T)))
    return plan


__all__ = ['Robot', 'load_robot', 'SimRobot', 'run_episode', 'sine_plan']
