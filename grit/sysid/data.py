"""Recorded episodes → ``mujoco.sysid`` input.

Episode file (written by ``recorder.EpisodeRecorder``; plain npz, readable with numpy alone):
    joint_names           (nj,)   names of the columns of every q array
    tick/t, tick/q_cmd    command stream: time [s] and commanded joint positions (N, nj)
    tick/sent             optional bool, command actually sent this tick
    tick/phase            optional replay phase code (see ``replay.PHASES``)
    robot/t, robot/q      measurement stream: host receive time and measured positions (M, nj)
    robot/new             optional bool, sample is a new measurement (not a repeated packet)
  + ``<name>.json`` side-car with the metadata (``kind``, ``sine.specs``, ``result.phase``, …).

Commands: the robot holds a command until the next one (zero-order hold), while ``mujoco.sysid``
interpolates controls linearly — so every command is repeated once just before the next tick
(``ZOH_EPS`` earlier). Measurements: new samples only, at their receive time.
Window: from ``PRE_S`` before the replay starts (robot at rest) to its end; t = 0 at the window start.
Initial state: measured pose at the window start, velocity = slope of a line fit over ±``VEL_WIN_S``.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np

PHASE_REPLAY = 3
PRE_S = 0.3
ZOH_EPS = 1e-4
VEL_WIN_S = 0.06
EXCITED_MIN_RANGE = 0.05     # a joint counts as excited when its command spans at least this much


@dataclass
class Episode:
    name: str
    path: str
    excited: list              # joints (of the group) that were driven
    preset: str
    t_ctrl: np.ndarray         # command times, expanded to zero-order hold
    u: np.ndarray              # (Nc, nj)
    t_meas: np.ndarray
    y: np.ndarray              # (Nm, nj) measured joint positions
    q0: np.ndarray
    v0: np.ndarray
    period: float = float('nan')          # of the first excited joint, when the episode is a sine
    amp: float = float('nan')
    t_cmd_raw: np.ndarray = field(repr=False, default=None)
    u_raw: np.ndarray = field(repr=False, default=None)
    t0_abs: float = None       # absolute time of the window start (same clock as tick/t, robot/t)

    @property
    def joint(self):
        return self.excited[0] if self.excited else '?'


def list_episodes(data_dir, prefix='episode', kind=None, done_only=True):
    """Episode npz paths in ``data_dir``; ``kind`` filters on the side-car ``kind``, ``done_only`` on a
    finished replay (``result.phase == 'done'``, when the side-car records one)."""
    out = []
    for f in sorted(glob.glob(os.path.join(data_dir, prefix + '_*.npz'))):
        if '.' in os.path.basename(f)[:-4]:
            continue
        js = f[:-4] + '.json'
        j = json.load(open(js)) if os.path.exists(js) else {}
        if kind and j.get('kind') != kind:
            continue
        if done_only and 'result' in j and (j.get('result') or {}).get('phase') != 'done':
            continue
        out.append(f)
    return out


def excited_joints(path):
    """Side-car → (driven joint names, preset name) of a sine episode; ([], 'manual') without metadata."""
    js = path[:-4] + '.json'
    m = json.load(open(js)) if os.path.exists(js) else {}
    pr = ((m.get('opts') or {}).get('preset') or {})
    return [s['name'] for s in (m.get('sine') or {}).get('specs', [])], (pr.get('name') or 'manual')


def load_episode(path, joints, pre_s=PRE_S):
    """Episode file → :class:`Episode` restricted to ``joints`` (window: replay phase, or everything)."""
    z = np.load(path, allow_pickle=True)
    js = path[:-4] + '.json'
    meta = json.load(open(js)) if os.path.exists(js) else {}
    names = [str(n) for n in z['joint_names']]
    idx = [names.index(j) for j in joints]
    t = z['tick/t']
    if 'tick/phase' in z:
        rep = np.where(z['tick/phase'] == PHASE_REPLAY)[0]
        if len(rep) < 10:
            raise ValueError('no replay section in %s' % path)
        w = _window(z, idx, t[rep[0]] - pre_s, t[rep[-1]])
    else:
        w = _window(z, idx, t[0], t[-1])
    specs = [s for s in (meta.get('sine') or {}).get('specs') or [] if s.get('name') in joints]
    if specs:
        ex = [s['name'] for s in specs]
    else:
        rng = w['u_raw'].max(0) - w['u_raw'].min(0)
        ex = [joints[k] for k in np.where(rng >= EXCITED_MIN_RANGE)[0]]
    pr = ((meta.get('opts') or {}).get('preset') or {})
    name = os.path.basename(path)[:-4]
    for pre in ('episode_', 'sine_'):
        name = name[len(pre):] if name.startswith(pre) else name
    return Episode(name=name, path=path, excited=ex, preset=pr.get('name') or 'manual',
                   period=float(specs[0].get('period', np.nan)) if specs else float('nan'),
                   amp=float(specs[0].get('amp', np.nan)) if specs else float('nan'), **w)


def episode_from_arrays(name, t_cmd, u, t_meas, y, excited=None, joints=None, zoh=True):
    """Build an :class:`Episode` from your own logs: commands ``u`` (Nc, nj) at ``t_cmd`` and measured
    positions ``y`` (Nm, nj) at ``t_meas`` on the same clock. The robot should be at rest at the start."""
    z = {'tick/t': np.asarray(t_cmd, float), 'tick/q_cmd': np.asarray(u, float),
         'tick/sent': np.ones(len(t_cmd), bool), 'robot/t': np.asarray(t_meas, float),
         'robot/q': np.asarray(y, float), 'robot/new': np.ones(len(t_meas), bool)}
    nj = z['tick/q_cmd'].shape[1]
    w = _window(z, list(range(nj)), max(z['tick/t'][0], z['robot/t'][0]), min(z['tick/t'][-1], z['robot/t'][-1]), zoh=zoh)
    if excited is None:
        rng = w['u_raw'].max(0) - w['u_raw'].min(0)
        excited = [(joints[k] if joints else k) for k in np.where(rng >= EXCITED_MIN_RANGE)[0]]
    return Episode(name=name, path='', excited=list(excited), preset='arrays', **w)


def load_segments(path, joints, seg_max_s=20.0, seg_min_s=3.0, gap_s=0.15, min_range=EXCITED_MIN_RANGE,
                  send_mode=2, contact=None, contact_pad_s=0.1, skip_times=None):
    """Long free-form recording (e.g. teleoperation) → [Episode]: contiguous stretches of sent commands
    cut into pieces of at most ``seg_max_s``.

    - a gap of more than ``gap_s`` between sent commands splits the stretch
    - pieces in which no joint's command spans ``min_range`` are dropped (nothing moved)
    - ``contact``: (stream field, threshold, index) such as ``('robot/pressure', 30.0, 1)`` — times at
      which ``max(field[:, index]) > threshold`` are cut out with ±``contact_pad_s`` (the identification
      model has no contacts; a blocked finger would distort the dynamics)
    - ``skip_times``: further times to cut out the same way (e.g. :func:`selfcollision_times`)
    """
    z = np.load(path, allow_pickle=True)
    names = [str(n) for n in z['joint_names']]
    idx = [names.index(j) for j in joints]
    t = z['tick/t']
    ok = z['tick/sent'].astype(bool) if 'tick/sent' in z else np.ones(len(t), bool)
    if 'tick/mode' in z and send_mode is not None:
        ok &= z['tick/mode'] == send_mode
    hits = []
    if contact is not None and contact[0] in z:
        f, thr, k = contact
        pr = z[f][:, k].reshape(len(z['robot/t']), -1)
        hits.append(z['robot/t'][np.nanmax(pr, 1) > thr])
    if skip_times is not None and len(skip_times):
        hits.append(np.asarray(skip_times, float))
    for hit in hits:
        if len(hit):
            hit = np.sort(hit)
            j = np.searchsorted(hit, t)
            near = np.minimum(np.abs(t - hit[np.clip(j - 1, 0, len(hit) - 1)]), np.abs(t - hit[np.clip(j, 0, len(hit) - 1)]))
            ok &= near > contact_pad_s
    k = np.where(ok)[0]
    if len(k) < 2:
        return []
    runs = np.split(k, np.where(np.diff(t[k]) > gap_s)[0] + 1)
    base = os.path.basename(path)[:-4].replace('episode_', '')
    out = []
    for r_i, run in enumerate(runs):
        ta, tb = t[run[0]], t[run[-1]]
        n_seg = max(1, int(np.ceil((tb - ta) / seg_max_s)))
        edges = np.linspace(ta, tb, n_seg + 1)
        for s_i in range(n_seg):
            a, b = edges[s_i], edges[s_i + 1]
            if b - a < seg_min_s:
                continue
            u = z['tick/q_cmd'][(t >= a) & (t <= b)][:, idx]
            rng = u.max(0) - u.min(0)
            if rng.max() < min_range:
                continue
            try:
                w = _window(z, idx, a, b)
            except ValueError:
                continue
            out.append(Episode(name='%s_r%d_s%d' % (base, r_i, s_i), path=path,
                               excited=[joints[i] for i in np.where(rng >= min_range)[0]],
                               amp=float(rng.max() / 2), preset='segment', **w))
    return out


_SC = {}


def selfcollision_times(path, model_xml, body_prefixes, depth=0.002):
    """Times (robot/t clock) at which the measured pose, put into the full model ``model_xml``, has two
    bodies whose names start with one of ``body_prefixes`` penetrating by more than ``depth`` [m]."""
    import mujoco
    z = np.load(path, allow_pickle=True)
    if model_xml not in _SC:
        m = mujoco.MjModel.from_xml_path(os.path.abspath(model_xml))
        _SC[model_xml] = (m, mujoco.MjData(m), {m.joint(j).name: m.jnt_qposadr[j] for j in range(m.njnt)})
    m, d, adr = _SC[model_xml]
    hb = np.array([m.body(b).name.startswith(tuple(body_prefixes)) for b in range(m.nbody)])
    names = [str(n) for n in z['joint_names']]
    cols = [(i, adr[n]) for i, n in enumerate(names) if n in adr]
    new = z['robot/new'].astype(bool) if 'robot/new' in z else np.ones(len(z['robot/t']), bool)
    out = []
    for tt, q in zip(z['robot/t'][new], z['robot/q'][new]):
        for i, a in cols:
            d.qpos[a] = q[i]
        mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d)
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if hb[b1] and hb[b2] and c.dist < -depth:
                out.append(tt); break
    return np.sort(np.asarray(out))


def _window(z, idx, t0, t_end, zoh=True):
    """[t0, t_end] → signal fields of an Episode (t_ctrl, u, t_meas, y, q0, v0, t_cmd_raw, u_raw, t0_abs)."""
    t = z['tick/t']
    sent = z['tick/sent'].astype(bool) if 'tick/sent' in z else np.ones(len(t), bool)
    # commands: from the last one sent before t0
    sel = np.where(sent & (t <= t_end))[0]
    if not len(sel):
        raise ValueError('no command sent in the window')
    k0 = sel[np.searchsorted(t[sel], t0, side='right') - 1] if t[sel[0]] <= t0 else sel[0]
    sel = sel[sel >= k0]
    tc = t[sel] - t0
    uc = z['tick/q_cmd'][sel][:, idx]
    tc[0] = min(tc[0], 0.0)
    tz, uz = [], []
    for k in range(len(tc)):
        tz.append(tc[k]); uz.append(uc[k])
        if zoh and k + 1 < len(tc) and tc[k + 1] - tc[k] > 2 * ZOH_EPS:
            tz.append(tc[k + 1] - ZOH_EPS); uz.append(uc[k])
    tz, uz = np.asarray(tz), np.asarray(uz)
    if tz[0] > 0:
        raise ValueError('no command before t0')
    tz = tz - tz[0]                       # start at 0 (the sysid initial state is at time 0)
    shift = (t[sel[0]] - t0) if t[sel[0]] - t0 < 0 else 0.0   # commands start before t0 → shift measurements alike

    rt, rq = z['robot/t'], z['robot/q'][:, idx]
    new = z['robot/new'].astype(bool) if 'robot/new' in z else np.ones(len(rt), bool)
    m = new & (rt >= t0 - 0.2) & (rt <= t_end + 0.05)
    rt, rq = rt[m], rq[m]
    order = np.argsort(rt, kind='stable'); rt, rq = rt[order], rq[order]
    keep = np.concatenate([[True], np.diff(rt) > 1e-6]); rt, rq = rt[keep], rq[keep]
    if len(rt) < 10:
        raise ValueError('too few measurement samples')
    q0 = np.array([np.interp(t0, rt, rq[:, i]) for i in range(len(idx))])
    w = np.abs(rt - t0) <= VEL_WIN_S
    v0 = np.polyfit(rt[w] - t0, rq[w], 1)[0] if w.sum() >= 3 else np.zeros(len(idx))
    mm = (rt >= t0) & (rt <= t_end)
    tm = rt[mm] - t0 - shift
    ym = rq[mm]
    tm_ok = tm >= 0
    tm, ym = tm[tm_ok], ym[tm_ok]
    if len(tm) < 10:
        raise ValueError('too few measurement samples')
    return dict(t_ctrl=tz, u=uz, t_meas=tm, y=ym, q0=q0, v0=np.asarray(v0), t_cmd_raw=tc - tc[0], u_raw=uc,
                t0_abs=float(t0 + shift))


def to_model_sequences(spec, model, episodes, name='robot'):
    from mujoco import sysid
    names, s0s, ctrls, meass = [], [], [], []
    for ep in episodes:
        names.append(ep.name)
        s0s.append(sysid.create_initial_state(model, ep.q0, ep.v0))
        ctrls.append(sysid.TimeSeries.from_control_names(ep.t_ctrl, ep.u, model))
        meass.append(sysid.TimeSeries.from_names(ep.t_meas, ep.y, model))
    return sysid.ModelSequences(name, spec, names, s0s, ctrls, meass)


def split_train_val(episodes, val_period=None, val_every=3):
    """→ (train, val). ``val_period``: hold out the sine episodes of that period (a frequency the fit
    never saw). Otherwise every ``val_every``-th episode within each (preset family) is held out."""
    if val_period and val_period > 0:
        val = [e for e in episodes if abs(e.period - val_period) < 1e-6]
        return [e for e in episodes if e not in val], val
    by = {}
    for e in sorted(episodes, key=lambda e: e.name):
        by.setdefault(e.preset.split('_')[0], []).append(e)
    tr, va = [], []
    for es in by.values():
        for i, e in enumerate(es):
            (va if (val_every and len(es) >= 2 and i % val_every == 1) else tr).append(e)
    return tr, va


__all__ = ['Episode', 'list_episodes', 'excited_joints', 'load_episode', 'episode_from_arrays', 'load_segments',
           'selfcollision_times', 'to_model_sequences', 'split_train_val']
