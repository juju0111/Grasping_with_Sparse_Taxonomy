"""Parameters, identification and diagnostics.

Per joint: armature, frictionloss, kv (velocity gain — total viscous term, joint damping folded
in, see ``model.build_spec``), optionally kp. Per group: one transport delay (``mujoco.sysid``
SignalTransform on the ``*_pos`` sensors).

kp is fixed by default: kp and kv are almost perfectly correlated in position-tracking data, so
solving for both is not identifiable. Fix kp at the value your simulator uses and identify the rest.

Diagnostics follow the usual identifiability checks: value at a bound, 95 % interval that contains
the start value, interval wider than half the value, and parameter pairs with |corr| >= 0.8.
"""
from __future__ import annotations

import numpy as np
from mujoco import sysid

from .config import ALL_KINDS, KINDS, bounds

DELAY_BOUNDS = (0.0, 0.25)
WIDE_INTERVAL = 0.5


def pname(joint, kind):
    return '%s_%s' % (joint, kind)


def _mod(kind, joint, actuator):
    if kind == 'kp':
        return lambda s, p: sysid.apply_pgain(s, actuator, p.value[0])
    if kind == 'kv':
        return lambda s, p: sysid.apply_dgain(s, actuator, p.value[0])
    if kind == 'damping':
        def f(s, p):
            s.joint(joint).damping[0] = float(p.value[0])
        return f
    if kind in ('armature', 'frictionloss'):
        return lambda s, p: setattr(s.joint(joint), kind, float(p.value[0]))
    raise KeyError(kind)


def make_params(cfg, info, kinds=KINDS, delay=None, start=None, freeze=()):
    """→ ParameterDict. ``start``: {pname: value} (default: ``info['nominal']``). ``freeze``: names kept fixed.
    ``delay=None`` uses the group's ``delay0``; ``delay=False`` leaves the delay out."""
    P = sysid.ParameterDict()
    for j, act in zip(info['joints'], info['actuators']):
        nom = info['nominal'][j]
        for kd in kinds:
            lo, hi = bounds(cfg, j, kd)
            n = pname(j, kd)
            v0 = float(np.clip((start or {}).get(n, nom[kd]), lo, hi))
            P.add(sysid.Parameter(n, v0, lo, hi, frozen=n in freeze, modifier=_mod(kd, j, act)))
    if delay is not False:
        d0 = cfg['groups'][info['group']]['delay0'] if delay is None else delay
        P.add(sysid.Parameter('delay', float((start or {}).get('delay', d0)), *DELAY_BOUNDS, frozen='delay' in freeze))
    return P


def make_residual_fn(ms_list, P, n_threads=12):
    tr = sysid.SignalTransform(normalize=False)
    if 'delay' in P:
        tr.delay('*_pos', P['delay'])
    return sysid.build_residual_fn(models_sequences=ms_list, modify_residual=tr.apply, n_threads=n_threads)


def evaluate(P, rf, nj):
    """→ (residuals per episode, rmse[episode, joint] in model units)."""
    res, _, _ = rf(P.as_vector(), P)
    rm = np.array([np.sqrt(np.mean(np.asarray(r).reshape(-1, nj) ** 2, axis=0)) for r in res])
    return res, rm


def predict(P, rf):
    """→ per-episode predicted sensor TimeSeries."""
    _, pr, _ = rf(P.as_vector(), P, return_pred_all=True)
    return [p[0] for p in pr]


def optimize(P, rf, max_iters=60, verbose=False):
    """Bounded Levenberg–Marquardt (``mujoco.minimize``) with a parallel finite-difference Jacobian."""
    return sysid.optimize(P.move_off_bounds(), rf, optimizer='mujoco', max_iters=max_iters, verbose=verbose, x_scale='jac')


def excited_rmse(rm, episodes, joints):
    """Mean RMSE over the driven joints only (model units)."""
    v = [rm[i, joints.index(j)] for i, e in enumerate(episodes) for j in e.excited if j in joints]
    return float(np.mean(v)) if v else float('nan')


def diagnose(P0, P1, opt_result, res_list):
    names = [n for n, p in P1.items() if not p.frozen]
    r = [np.asarray(x).ravel() for x in res_list]
    J = np.asarray(opt_result.jac)
    out = {}
    try:
        cov, hw = sysid.calculate_intervals(r, J)[:2]
        hw = np.asarray(hw).ravel()
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        corr = cov / np.outer(sd, sd).clip(1e-300)
    except Exception as e:                       # noqa: BLE001
        hw = np.full(len(names), np.nan); corr = np.full((len(names),) * 2, np.nan)
        out['_error'] = str(e)
    for i, n in enumerate(names):
        p0, p1 = P0[n], P1[n]
        v, nom = float(p1.value[0]), float(p0.value[0])
        lo, hi = float(p1.min_value[0]), float(p1.max_value[0])
        flags = []
        if min(v - lo, hi - v) <= 1e-3 * (hi - lo):
            flags.append('at_bound')
        if np.isfinite(hw[i]) and abs(v - nom) <= hw[i]:
            flags.append('ci_contains_start')
        if np.isfinite(hw[i]) and hw[i] > WIDE_INTERVAL * max(abs(v), 1e-12):
            flags.append('wide_ci')
        out[n] = dict(start=nom, value=v, ci95=float(hw[i]) if np.isfinite(hw[i]) else None, flags=flags)
    pairs = []
    for i in range(len(names)):
        for k in range(i + 1, len(names)):
            if np.isfinite(corr[i, k]) and abs(corr[i, k]) >= 0.8:
                pairs.append((names[i], names[k], round(float(corr[i, k]), 3)))
    out['_corr_pairs'] = pairs
    return out


def warm_start(cfg, info, prev_groups):
    """Start values from an earlier result (``params.json`` groups) rescaled to this run's kp.
    To first order the same response needs kv, frictionloss and inertia proportional to kp, so the
    earlier values are multiplied by the kp ratio; the delay does not depend on kp. Starting near the
    physically equivalent solution keeps the fit out of the armature↔delay trade-off valley."""
    J = info['joints']
    og = next((g for g in prev_groups.values() if g['joints'] == J), None)
    if og is None:
        return None
    st = {'delay': og['identified']['delay']}
    for j in J:
        r = info['nominal'][j]['kp'] / og['nominal'][j]['kp']
        for kd in KINDS:
            if pname(j, kd) in og['identified']:
                lo, hi = bounds(cfg, j, kd)
                st[pname(j, kd)] = float(np.clip(og['identified'][pname(j, kd)] * r, lo, hi))
    return st


__all__ = ['KINDS', 'ALL_KINDS', 'pname', 'make_params', 'make_residual_fn', 'evaluate', 'predict', 'optimize',
           'excited_rmse', 'diagnose', 'warm_start']
