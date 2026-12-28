"""replay.py — player for a recorded command trajectory (shared by sim rollout and real-robot replay, numpy only).

The same controller must produce the same targets for the sim and for the real robot, so that "what was checked in
sim = what the real robot will receive" holds. This class therefore knows nothing about the env or the transport:
at every control tick `step(dt, q_meas)` just returns the target (nj,) of that tick.

Phases:
  approach : current pose → first target by **smoothstep interpolation** — a slow, gentle move to the start.
             Time T = max(approach_min_s, 1.5 · max move / approach_vmax). The **peak speed of smoothstep is 1.5 times
             its mean**, so the factor 1.5 is needed for the 'peak' joint speed to stay below approach_vmax (without it
             the joint runs at 1.5 times the limit midway).
             If the robot falls behind the command by more than approach_lag, **interpolation time is frozen and the
             controller waits** (so the command does not run ahead alone and pull the robot) + a hard leash limit.
             No jump whatever the start pose.
  settle   : holds the first target and waits until the measurement is within tol (timeout → aborted).
             Replay does not start before arrival is confirmed.
  replay   : plays the commands at their recorded times. With sent_only=True only the **commands the real robot
             actually received (sent)** are replayed with hold (in IDLE sections the real robot kept the last
             command, so the meaning is the same).
             Every tick a **rate limiter** (per-joint speed limit) — no jump even when the command is discontinuous,
             e.g. at the seams of a cut edit.
             **leash** (measurement ± margin) — the command waits when the robot cannot keep up.
  done     : holds the last target.  aborted : holds the last target (the caller stops sending).

trace: (t_wall_rel, phase, target, q_meas) of every step — used afterwards for sim/real comparison plots.
"""
from __future__ import annotations

import numpy as np

PHASES = ('idle', 'approach', 'settle', 'replay', 'done', 'aborted')


def smoothstep(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def command_track(t_rel, q_cmd, sent=None, sent_only=True):
    """(time, command) to replay — with sent_only only the ticks that were sent. Falls back to everything when nothing was sent (+ warning flag)."""
    t_rel = np.asarray(t_rel, float)
    q_cmd = np.asarray(q_cmd, float)
    if sent_only and sent is not None:
        m = np.asarray(sent).astype(bool)
        if m.any():
            return t_rel[m], q_cmd[m], False
        return t_rel, q_cmd, True
    return t_rel, q_cmd, False


class ReplayController:
    def __init__(self, t_rel, q_cmd, a, b, vmax, approach_vmax, drive_idxs,
                 approach_min_s=2.0, settle_tol=0.02, settle_idxs=None, settle_timeout_s=5.0,
                 leash=0.2, leash_idxs=None, settle_hold_s=0.3, approach_lag=0.05,
                 approach_wait_timeout_s=8.0, lag_idxs=None, lag_tol=0.01, lag_timeout_s=15.0):
        """t_rel, q_cmd : replay track (result of command_track, sorted relative times)
        a, b          : replay section [s]
        vmax          : (nj,) per-joint replay speed limit [rad/s or m/s]
        approach_vmax : (nj,) per-joint approach speed limit (usually smaller than vmax)
        drive_idxs    : column indices of the joints to move (the rest hold the start pose)
        settle_idxs   : joints used for the arrival check (default drive_idxs)
        leash_idxs    : joints the leash applies to (default = settle_idxs; an empty list turns it off, same as leash<=0)
        approach_wait_timeout_s : abort when the accumulated waiting time exceeds this (robot not following)
        approach_lag  : during approach, interpolation time is frozen when |command - measurement| (leash_idxs) exceeds this [rad]
        lag_idxs      : joints to wait for separately during replay (e.g. a slow torso lift) — when |command - measurement| > lag_tol
                        replay time is frozen and the last command is held (so other joints do not run ahead while the slow
                        joint is still behind). Aborts when it fails to follow for more than lag_timeout_s in total. None = off"""
        self.t = np.asarray(t_rel, float)
        self.q = np.asarray(q_cmd, float)
        self.a, self.b = float(min(a, b)), float(max(a, b))
        self.vmax = np.asarray(vmax, float)
        self.approach_vmax = np.asarray(approach_vmax, float)
        self.drive = np.asarray(drive_idxs, int)
        self.settle_idxs = np.asarray(settle_idxs if settle_idxs is not None else drive_idxs, int)
        self.leash_idxs = np.asarray(leash_idxs if leash_idxs is not None else self.settle_idxs, int)
        self.approach_min_s = float(approach_min_s)
        self.settle_tol = float(settle_tol)
        self.settle_timeout_s = float(settle_timeout_s)
        self.settle_hold_s = float(settle_hold_s)
        self.leash = float(leash)
        self.approach_lag = float(approach_lag)
        self.approach_wait_timeout_s = float(approach_wait_timeout_s)
        self.lag_idxs = None if lag_idxs is None or len(lag_idxs) == 0 else np.asarray(lag_idxs, int)
        self.lag_tol, self.lag_timeout_s = float(lag_tol), float(lag_timeout_s)
        self.phase = 'idle'
        self.msg = ''
        self.trace = []
        self.paused = False

    # ── track queries ──
    def target_at(self, tau_abs):
        """Command at relative time tau_abs within the section (zero-order hold). The first command before the section."""
        i = np.searchsorted(self.t, tau_abs, side='right') - 1
        if i < 0:
            i = 0
        return self.q[min(i, len(self.q) - 1)]

    @property
    def q_first(self):
        return self.target_at(self.a)

    @property
    def length(self):
        return self.b - self.a

    def plan_approach(self, q_now):
        """Approach time [s] and maximum move — for a preview before running."""
        d = np.abs(self.q_first[self.drive] - np.asarray(q_now, float)[self.drive])
        T = max(self.approach_min_s,
                1.5 * float(np.max(d / np.maximum(self.approach_vmax[self.drive], 1e-6))) if len(d) else 0.0)
        return T, float(d.max()) if len(d) else 0.0

    def approach_peak_speed(self):
        """After start(): per-joint peak speed during approach [rad/s] (= 1.5 · move / T) — for preview and checks."""
        d = np.abs(self.q_first[self.drive] - self.q_start[self.drive])
        return 1.5 * d / max(self.T_approach, 1e-9)

    # ── execution ──
    def start(self, q_now):
        self.q_start = np.asarray(q_now, float).copy()
        self.q_out = self.q_start.copy()
        self.T_approach, self.max_move = self.plan_approach(q_now)
        self.phase = 'approach'
        self.t_phase = 0.0
        self.t_total = 0.0
        self.tau = 0.0
        self.settle_ok_s = 0.0
        self.trace = []
        self.n_rate_limited = 0
        self.n_leash = 0
        self.wait_s = 0.0          # time spent waiting for the robot during approach
        self.paused = False
        self.pause_s = 0.0         # accumulated time spent paused
        self.lag_wait_s = 0.0      # accumulated time spent waiting for lag_idxs during replay
        self.n_lag_wait = 0
        self.msg = 'approach %.1f s (max move %.3f)' % (self.T_approach, self.max_move)
        return self.T_approach

    def abort(self, why=''):
        if self.phase not in ('done', 'aborted', 'idle'):
            self.phase = 'aborted'
            self.paused = False
            self.msg = 'aborted: %s' % why

    def pause(self):
        """Pause — freezes progress time (interpolation · replay · settle · approach wait) and keeps issuing the last command.
        The command is ahead of the measurement by at most the leash, so the robot stops in place. running is unchanged (the command thread keeps sending)."""
        if self.running and not self.paused:
            self.paused = True
            self.msg = 'PAUSED (%s) - hold last command' % self.phase
            return True
        return False

    def resume(self):
        """Continue from where it stopped — the command continues from the last command (no jump)."""
        if self.running and self.paused:
            self.paused = False
            self.msg = 'resumed (%s)' % self.phase
            return True
        return False

    @property
    def running(self):
        return self.phase in ('approach', 'settle', 'replay')

    def progress(self):
        if self.phase == 'approach':
            return min(1.0, self.t_phase / max(self.T_approach, 1e-9))
        if self.phase == 'replay':
            return min(1.0, self.tau / max(self.length, 1e-9))
        return 1.0 if self.phase == 'done' else 0.0

    def step(self, dt, q_meas=None):
        """One control tick. → target of this tick (nj,). With q_meas None, settle/leash use the command itself (= always pass)."""
        dt = float(dt)
        self.t_total += dt
        qm = self.q_out if q_meas is None else np.asarray(q_meas, float)
        if self.paused and self.running:         # paused: time frozen · last command held (approach wait · settle timeout not counted either)
            self.pause_s += dt
            li = self.leash_idxs
            lag = float(np.abs(self.q_out[li] - qm[li]).max()) if (q_meas is not None and len(li)) else 0.0
            self.msg = 'PAUSED (%s) %.1f s - hold, |cmd-meas| %.3f' % (self.phase, self.pause_s, lag)
            t_ep = (self.a + min(self.tau, self.length)) if self.phase == 'replay' else np.nan
            self.trace.append((self.t_total, self.phase, self.q_out.copy(),   # phase code stays as in PHASES (paused = t_ep frozen)
                               None if q_meas is None else np.asarray(q_meas, float).copy(), t_ep))
            return self.q_out
        if self.phase == 'approach':
            li = self.leash_idxs
            lag = float(np.abs(self.q_out[li] - qm[li]).max()) if (q_meas is not None and len(li)) else 0.0
            if lag > self.approach_lag:          # robot fell behind → freeze interpolation time (so the command does not run ahead alone)
                self.wait_s += dt
                self.msg = 'approach WAIT robot (lag %.3f > %.3f)' % (lag, self.approach_lag)
                if self.wait_s > self.approach_wait_timeout_s:
                    self.abort('approach: robot not following (lag %.3f rad, waited %.1f s)' % (lag, self.wait_s))
                    return self.q_out
            else:
                self.t_phase += dt
                self.msg = 'approach %.1f / %.1f s' % (self.t_phase, self.T_approach)
            s = smoothstep(self.t_phase / max(self.T_approach, 1e-9))
            out = self.q_start.copy()
            out[self.drive] = self.q_start[self.drive] + s * (self.q_first[self.drive] - self.q_start[self.drive])
            if self.leash > 0 and q_meas is not None and len(li):   # hard limit
                out[li] = qm[li] + np.clip(out[li] - qm[li], -self.leash, self.leash)
            self.q_out = out
            if self.t_phase >= self.T_approach:
                self.phase, self.t_phase = 'settle', 0.0
                self.msg = 'settle (tol %.3f)' % self.settle_tol
        elif self.phase == 'settle':
            self.t_phase += dt
            self.q_out = self.q_start.copy()
            self.q_out[self.drive] = self.q_first[self.drive]
            err = float(np.abs(qm[self.settle_idxs] - self.q_first[self.settle_idxs]).max())
            self.settle_ok_s = self.settle_ok_s + dt if err < self.settle_tol else 0.0
            self.msg = 'settle err %.3f / tol %.3f' % (err, self.settle_tol)
            if self.settle_ok_s >= self.settle_hold_s:
                self.phase, self.t_phase, self.tau = 'replay', 0.0, 0.0
                self.msg = 'replay'
            elif self.t_phase > self.settle_timeout_s:
                self.abort('settle timeout (err %.3f > tol %.3f)' % (err, self.settle_tol))
        elif self.phase == 'replay' and self.lag_idxs is not None and q_meas is not None and \
                float(np.abs(self.q_out[self.lag_idxs] - qm[self.lag_idxs]).max()) > self.lag_tol:
            lag = float(np.abs(self.q_out[self.lag_idxs] - qm[self.lag_idxs]).max())   # slow joint cannot follow the command → freeze replay time · hold the command
            self.lag_wait_s += dt
            self.n_lag_wait += 1
            self.msg = 'replay WAIT slow joint (lag %.3f > %.3f, %.1f s)' % (lag, self.lag_tol, self.lag_wait_s)
            if self.lag_wait_s > self.lag_timeout_s:
                self.abort('replay: slow joint not following (lag %.3f, waited %.1f s)' % (lag, self.lag_wait_s))
        elif self.phase == 'replay':
            self.tau += dt
            tgt = self.q_out.copy()
            tgt[self.drive] = self.target_at(self.a + self.tau)[self.drive]
            # rate limiter — keeps the joint speed limit even at seams and discontinuities
            step_max = self.vmax * dt
            d = tgt - self.q_out
            lim = np.abs(d) > step_max + 1e-12
            if lim[self.drive].any():
                self.n_rate_limited += 1
            out = self.q_out + np.clip(d, -step_max, step_max)
            # leash — never more than the margin ahead of the measurement
            if self.leash > 0 and q_meas is not None and len(self.leash_idxs):
                li = self.leash_idxs
                dq = out[li] - qm[li]
                if (np.abs(dq) > self.leash).any():
                    self.n_leash += 1
                out[li] = qm[li] + np.clip(dq, -self.leash, self.leash)
            self.q_out = out
            if self.tau >= self.length:
                self.phase = 'done'
                self.msg = 'done (rate-limited %d ticks, leash %d, slow-joint wait %.1f s)' % (self.n_rate_limited, self.n_leash, self.lag_wait_s)
        t_ep = (self.a + min(self.tau, self.length)) if self.phase in ('replay', 'done') else np.nan
        self.trace.append((self.t_total, self.phase, self.q_out.copy(),
                           None if q_meas is None else np.asarray(q_meas, float).copy(), t_ep))
        return self.q_out

    def trace_arrays(self):
        """→ dict(t, phase, target (N, nj), meas (N, nj) | None, t_ep: episode-relative time of the replay section (NaN = approach/settle))."""
        if not self.trace:
            return None
        t = np.array([r[0] for r in self.trace])
        ph = np.array([r[1] for r in self.trace])
        tgt = np.stack([r[2] for r in self.trace])
        meas = None if self.trace[0][3] is None else np.stack([r[3] for r in self.trace])
        t_ep = np.array([r[4] for r in self.trace], float)
        return dict(t=t, phase=ph, target=tgt, meas=meas, t_ep=t_ep)


__all__ = ['ReplayController', 'command_track', 'smoothstep', 'PHASES']
