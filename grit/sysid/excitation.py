"""excitation.py — per-joint sine excitation program + frequency-response analysis (numpy only).

  SineSpec      : the sine of one joint (center, amplitude, period, phase)
  SineProgram   : sines of several joints + common duration and envelope → `track()` builds (t, q (N, nj)).
                  Feeding this track to replay.ReplayController applies the same approach, settle, rate limit,
                  leash and real-time dt as any other replay.
  validate()    : checks joint range (center ± amplitude + margin), peak speed (2πA/T ≤ vmax) and minimum period
  fit_response  : least-squares fit of command and encoder to sin/cos at that frequency → gain, phase lag (deg/ms)

Time layout: [wait wait_s] [sine duration] [wait wait_s] — during the waits the start pose (center) is held
(default 0.2 s).
Envelope: 0→1 over the first ramp_s of the sine section and 1→0 over the last ramp_s (smoothstep) → zero
velocity at the start and end of the sine.
With ramp_s = 0 it is a pure sine (velocity step at the start — the rate limiter caps it at vmax).
The start pose equals the center, so with 'center = current pose' the approach move is zero.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict

import numpy as np


def _smoothstep(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


@dataclass
class SineSpec:
    name: str
    idx: int              # column index in the joint vector
    center: float         # [rad] ([m] for slide joints)
    amp: float            # [rad] ([m] for slide joints)
    period: float         # [s]
    phase_deg: float = 0.0

    @property
    def peak_speed(self):
        """Peak speed in the steady part of the envelope [rad/s] = 2πA/T."""
        return 2 * np.pi * abs(self.amp) / max(self.period, 1e-9)


class SineProgram:
    def __init__(self, base, specs, duration, ramp_s=1.0, dt=0.01, wait_s=0.2, hold=None):
        """base: (nj,) pose held by the joints that are not selected (usually measured at start) / specs: [SineSpec]
        duration: length of the sine section [s] / wait_s: wait before and after the sine [s] (total = wait + duration + wait)
        hold: {column idx: value} — fixed pose written over base (a preset that also pins non-sine joints, for reproducibility).
              The approach moves to this pose as well. Where it overlaps a sine joint, the sine wins."""
        self.base = np.asarray(base, float).copy()
        self.hold = {int(k): float(v) for k, v in (hold or {}).items()}
        for k, v in self.hold.items():
            self.base[k] = v
        self.specs = list(specs)
        self.duration = float(duration)
        self.ramp_s = float(max(0.0, min(ramp_s, duration / 2)))
        self.dt = float(dt)
        self.wait_s = float(max(0.0, wait_s))

    @property
    def total(self):
        return self.wait_s + self.duration + self.wait_s

    @property
    def sine_window(self):
        """Sine section [t0, t1] (track time)."""
        return self.wait_s, self.wait_s + self.duration

    def envelope(self, tau):
        """Amplitude scale at sine-section time tau (0 ~ duration). 0 outside the section."""
        tau = np.asarray(tau, float)
        inside = (tau >= 0) & (tau <= self.duration)
        if self.ramp_s <= 0:
            return inside.astype(float)
        r = self.ramp_s
        return inside * _smoothstep(tau / r) * _smoothstep((self.duration - tau) / r)

    def track(self):
        """→ (t (N,), q (N, nj)) — uniform dt, 0 ~ total. Selected joints follow center + env·A·sin(ω·tau + φ), the rest stay at base."""
        t = np.arange(0.0, self.total + 1e-9, self.dt)
        tau = t - self.wait_s
        q = np.repeat(self.base[None], len(t), axis=0)
        e = self.envelope(tau)
        for s in self.specs:
            q[:, s.idx] = s.center + e * s.amp * np.sin(2 * np.pi * tau / s.period + np.deg2rad(s.phase_deg))
        return t, q

    def steady_window(self):
        """Section where the envelope is 1 (track time) — for frequency-response analysis."""
        return self.wait_s + self.ramp_s, self.wait_s + self.duration - self.ramp_s

    def start_pose(self):
        q = self.base.copy()
        for s in self.specs:
            q[s.idx] = s.center
        return q

    def validate(self, jrange, vmax, range_margin=0.05, min_period=0.5, units=None):
        """→ [problem strings]. Empty means it passed.
        vmax, range_margin: scalar or (nj,) per-joint values (e.g. m/s and m for slide joints).
        units: {column idx: 'm'} — unit used in messages ('rad' when missing)."""
        bad = []
        units = units or {}
        vmax_v = np.broadcast_to(np.asarray(vmax, float), (len(self.base),))
        margin_v = np.broadcast_to(np.asarray(range_margin, float), (len(self.base),))
        if not self.specs:
            bad.append('no joint selected')
        if self.duration <= 0 or self.duration < 2 * self.ramp_s:
            bad.append('sine duration (%.1f s) is shorter than ramp×2 (%.1f s)' % (self.duration, 2 * self.ramp_s))
        for s in self.specs:
            lo, hi = jrange[s.idx]
            u = units.get(s.idx, 'rad')
            vmax, range_margin = float(vmax_v[s.idx]), float(margin_v[s.idx])
            if s.period < min_period:
                bad.append('%s period %.2f s < minimum %.2f s' % (s.name, s.period, min_period))
            if s.amp <= 0:
                bad.append('%s amplitude is not positive' % s.name)
            if s.center - abs(s.amp) < lo + range_margin or s.center + abs(s.amp) > hi - range_margin:
                bad.append('%s out of range: center %.3f ± %.3f ⊄ [%.3f, %.3f] (margin %.2f)' % (
                    s.name, s.center, abs(s.amp), lo, hi, range_margin))
            if self.ramp_s <= 0 and abs(np.sin(np.deg2rad(s.phase_deg))) > 1e-3:
                bad.append('%s with ramp 0 only phase 0° or 180° is allowed (phase %.0f° is a %.3f %s position jump at the start)' % (
                    s.name, s.phase_deg, abs(s.amp * np.sin(np.deg2rad(s.phase_deg))), u))
            if s.peak_speed > vmax:
                bad.append('%s peak speed %.3f %s/s > vmax %.3f (lower the amplitude or raise the period)' % (s.name, s.peak_speed, u, vmax))
        return bad

    def to_meta(self):
        return dict(duration=self.duration, ramp_s=self.ramp_s, dt=self.dt, wait_s=self.wait_s, total=self.total,
                    specs=[asdict(s) for s in self.specs], hold=[[k, v] for k, v in sorted(self.hold.items())])

    def signature(self):
        """Whether the sim check and the real-robot run use the same program (base is compared separately with a start tolerance; the preset hold is included)."""
        return (round(self.duration, 4), round(self.ramp_s, 4), round(self.wait_s, 4),
                tuple((s.name, round(s.center, 4), round(s.amp, 4), round(s.period, 4), round(s.phase_deg, 2))
                      for s in self.specs),
                tuple((k, round(v, 4)) for k, v in sorted(self.hold.items())))


def fit_response(t, cmd, enc, period, steady=None):
    """Gain and phase of the sine component with the given period — least squares of cmd, enc onto [1, sin ωt, cos ωt].
    steady: (t0, t1) use only this section (excludes the envelope ramps). → dict(gain, phase_deg, delay_ms, amp_cmd, amp_enc, resid_rms)
    phase_deg > 0 = the encoder lags."""
    t, cmd, enc = np.asarray(t, float), np.asarray(cmd, float), np.asarray(enc, float)
    m = np.isfinite(t) & np.isfinite(cmd) & np.isfinite(enc)
    if steady is not None:
        m &= (t >= steady[0]) & (t <= steady[1])
    if m.sum() < 20:
        return None
    w = 2 * np.pi / period
    X = np.stack([np.ones(m.sum()), np.sin(w * t[m]), np.cos(w * t[m])], 1)
    cc, *_ = np.linalg.lstsq(X, cmd[m], rcond=None)
    ce, *_ = np.linalg.lstsq(X, enc[m], rcond=None)
    ac, ae = np.hypot(cc[1], cc[2]), np.hypot(ce[1], ce[2])
    if ac < 1e-6:
        return None
    # a sin + b cos = R sin(ωt + φ),  φ = atan2(b, a)
    pc, pe = np.arctan2(cc[2], cc[1]), np.arctan2(ce[2], ce[1])
    lag = np.rad2deg((pc - pe + np.pi) % (2 * np.pi) - np.pi)
    resid = enc[m] - X @ ce
    return dict(gain=float(ae / ac), phase_deg=float(lag), delay_ms=float(lag / 360.0 * period * 1e3),
                amp_cmd=float(ac), amp_enc=float(ae), resid_rms=float(np.sqrt(np.mean(resid ** 2))))


__all__ = ['SineSpec', 'SineProgram', 'fit_response', 'analyze_episode', 'print_episode_summary']


def encoder_timebase(R):
    """robot stream → (t [this PC's clock], q, info). With stamp: new measurements only + measurement time; without: receive time."""
    st = R.get('stamp')
    if st is not None and np.isfinite(st).any():
        m = np.isfinite(st)
        if 'new' in R:
            m &= R['new'].astype(bool)
        offset = float(np.min(R['t'][m] - st[m]))
        t = st[m] + offset
        o = np.argsort(t, kind='stable')
        return t[o], R['q'][m][o], dict(kind='stamp', offset=offset, n=int(m.sum()))
    return R['t'], R['q'], dict(kind='recv', offset=float('nan'), n=len(R['t']))


def analyze_episode(path):
    """Saved sine episode → per-joint frequency-response summary dict.
    Time axis = sine track time (t_sig). The encoder comes from the robot stream (measurement-time stamp) and is mapped
    through the tick stream's (wall↔t_sig) relation; without a robot stream (sim recording) the tick stream's q_sim is used."""
    from .recorder import EpisodeRecorder
    from .replay import PHASES
    ep = EpisodeRecorder.load(path)
    meta = ep['meta']
    sine = meta['sine']
    names = [str(n) for n in ep['extra']['joint_names']]
    K = ep['streams']['tick']
    ph = K['phase'].astype(int)
    m = np.isin(ph, [PHASES.index('replay'), PHASES.index('done')]) & np.isfinite(K['t_sig'])
    if m.sum() < 20:
        raise ValueError('almost no ticks in the sine section (was the run aborted?)')
    tw, ts = K['t'][m], K['t_sig'][m]
    o = np.argsort(ts, kind='stable'); tw, ts = tw[o], ts[o]
    cmd = K['q_cmd'][m][o]
    if meta.get('kind') != 'sine_sim' and 'robot' in ep['streams'] and len(ep['streams']['robot']['t']) > 10:
        te, qe, info = encoder_timebase(ep['streams']['robot'])
        te_s = np.interp(te, tw, ts, left=np.nan, right=np.nan)
        k = np.isfinite(te_s)
        enc = np.stack([np.interp(ts, te_s[k], qe[k][:, j]) for j in range(qe.shape[1])], 1)
        src = 'encoder (%s)' % info['kind']
    else:
        enc, src = K['q_sim'][m][o], 'q_sim'
    w = sine['wait_s']
    steady = (w + sine['ramp_s'], w + sine['duration'] - sine['ramp_s'])
    rows = []
    for sp in sine['specs']:
        j = names.index(sp['name'])
        r = fit_response(ts, cmd[:, j], enc[:, j], sp['period'], steady)
        rows.append(dict(joint=sp['name'], period=sp['period'], amp=sp['amp'], **(r or {})))
    return dict(file=os.path.basename(path), kind=meta.get('kind'), source=src, steady=list(steady),
                result=meta.get('result'), joints=rows), dict(t=ts, cmd=cmd, enc=enc, names=names)


def print_episode_summary(s):
    print('[sine analysis] %s (%s) · response = %s · steady section %.1f–%.1f s' % (s['file'], s['kind'], s['source'], *s['steady']))
    print('  %-16s %7s %7s | %6s %9s %9s %9s' % ('joint', 'T [s]', 'A', 'gain', 'phase°', 'delay ms', 'resid'))
    for r in s['joints']:
        if 'gain' not in r:
            print('  %-16s %7.2f %7.3f |   (no fit — steady section too short)' % (r['joint'], r['period'], r['amp']))
            continue
        print('  %-16s %7.2f %7.3f | %6.3f %9.1f %9.1f %9.4f' % (
            r['joint'], r['period'], r['amp'], r['gain'], r['phase_deg'], r['delay_ms'], r['resid_rms']))
