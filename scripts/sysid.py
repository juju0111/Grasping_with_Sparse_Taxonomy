"""scripts/sysid.py — identify joint actuation parameters from recorded trajectories.

    # identify one or more joint groups of the robot described by config/sysid/<robot>.yaml
    python scripts/sysid.py -c ffw_sh5 --groups arm_r --val-period 1.0
    python scripts/sysid.py -c ffw_sh5 --groups head,lift,arm_r,arm_l

    # recovery test: simulate the recorded commands with known parameters, identify, compare
    python scripts/sysid.py -c ffw_sh5 --groups arm_r --synthetic

    # write the result into an MJCF (the source file is not modified)
    python scripts/sysid.py -c ffw_sh5 --apply output/sysid/<run>/params.json \\
        --apply-to asset/dextrous_hand/robotis_sh5/ffw_sh5_sysid.xml --apply-out output/sysid/<run>/robot.xml

Method: per joint armature, frictionloss and kv (joint damping folded in), one transport delay per
group, kp fixed. ``mujoco.sysid`` rolls the reduced model out on the recorded commands and a
bounded Levenberg–Marquardt solver matches the measured joint trajectories. Groups are identified
separately: their dynamics are nearly independent, their units differ (rad vs m) and the delay
can differ per motor type.

Output (``output/sysid/<time>_<config>/``): params.json · diagnostics_<group>.json · rmse.csv ·
overlay_<group>/*.png · model_<group>.xml (reduced model with the identified values).
Needs MuJoCo 4.x with the sysid extra. See docs/SYSID.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.environ.setdefault('MPLBACKEND', 'Agg')

from grit.sysid import fit as F  # noqa: E402
from grit.sysid.asset import load_groups, write_identified  # noqa: E402
from grit.sysid.config import load_config, repo_path  # noqa: E402
from grit.sysid.data import (excited_joints, list_episodes, load_episode, load_segments,  # noqa: E402
                             selfcollision_times, split_train_val, to_model_sequences)
from grit.sysid.model import build_spec  # noqa: E402


def synthesize(cfg, spec, model, eps, info, kinds, noise=1e-3, seed=0):
    """Replace the measurements by a simulation with known ('true') parameters driven by the
    recorded commands, plus encoder noise. → (episodes, truth {pname: value})."""
    rng = np.random.default_rng(seed)
    truth = {}
    for j in info['joints']:
        for kd in kinds:
            lo, hi = F.bounds(cfg, j, kd)
            v = info['nominal'][j][kd] * rng.uniform(0.5, 1.6)
            truth[F.pname(j, kd)] = float(np.clip(v if v > 0 else rng.uniform(lo, lo + 0.1 * (hi - lo)), lo, hi))
    truth['delay'] = cfg['groups'][info['group']]['delay0'] + 0.01
    Pt = F.make_params(cfg, info, kinds=kinds, start=truth)
    rf = F.make_residual_fn([to_model_sequences(spec, model, eps)], Pt)
    out = []
    for e, p in zip(eps, F.predict(Pt, rf)):
        e2 = type(e)(**{**e.__dict__})
        e2.t_meas = np.asarray(p.times)
        e2.y = np.asarray(p.data) + rng.normal(0, noise, np.shape(p.data))
        out.append(e2)
    return out, truth


def plot(out_dir, eps, pr0, pr1, J, unit):
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    name_u, sc = unit
    for e, p0, p1 in zip(eps, pr0, pr1):
        ks = [J.index(j) for j in e.excited if j in J]
        if len(ks) > 6:                                   # many joints (a hand): the six with the widest command
            ks = sorted(sorted(ks, key=lambda k: -np.ptp(e.u_raw[:, k]))[:6])
        if not ks:
            continue
        fig, axs = plt.subplots(len(ks), 1, figsize=(11, 2.6 * len(ks) + 0.6), sharex=True, squeeze=False)
        for ax, k in zip(axs[:, 0], ks):
            ax.plot(e.t_cmd_raw, e.u_raw[:, k] * sc, color='0.65', lw=1, label='command')
            ax.plot(e.t_meas, e.y[:, k] * sc, 'k', lw=1.2, label='measured')
            ax.plot(p0.times, p0.data[:, k] * sc, 'r--', lw=1, label='sim (start)')
            ax.plot(p1.times, p1.data[:, k] * sc, 'b', lw=1, label='sim (identified)')
            ax.set_ylabel('%s [%s]' % (J[k], name_u))
            ax.grid(alpha=0.3)
        axs[0, 0].legend(loc='upper right', fontsize=8, ncol=4)
        axs[0, 0].set_title('%s  %s' % (e.name, e.preset))
        axs[-1, 0].set_xlabel('t [s]')
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, '%s.png' % e.name), dpi=80); plt.close(fig)


def group_episodes(cfg, g, a):
    """All episodes that drive at least one joint of the group (+ segments of free-form recordings)."""
    gc = cfg['groups'][g]
    J = gc['joints']
    d = cfg['data']
    eps = []
    for p in list_episodes(a.data or d['dir'], a.prefix or d['prefix'], a.kind if a.kind is not None else d['kind']):
        ex, _ = excited_joints(p)
        hit = (ex[0] in J) if (ex and a.first_excited_only) else (any(j in J for j in ex) if ex else True)
        if hit:
            e = load_episode(p, J)
            if e.excited:
                eps.append(e)
    sg = gc.get('segments')
    if sg and a.segments_dir:
        for f in list_episodes(a.segments_dir, sg.get('prefix', 'episode'), None, done_only=False):
            skip = None
            if sg.get('selfcollision_bodies') and not a.keep_selfcollision:
                skip = selfcollision_times(f, cfg['model_xml'], sg['selfcollision_bodies'], depth=0.005)
            ct = sg.get('contact')
            eps += load_segments(f, J, seg_max_s=a.seg_s, seg_min_s=1.5, contact=tuple(ct) if ct else None, skip_times=skip)
    return eps


def run_group(cfg, g, a, out):
    t_g = time.time()
    kinds = tuple(a.kinds.split(','))
    spec, info = build_spec(cfg, g)
    model = spec.compile()
    J, nj, u = info['joints'], len(info['joints']), info['unit']
    eps = group_episodes(cfg, g, a)
    if not eps:
        print('[%s] no episodes' % g)
        return None, []
    truth = None
    if a.synthetic:
        eps, truth = synthesize(cfg, spec, model, eps, info, kinds)
    else:                                             # simulated collection leaves its hidden values next to the episodes
        tf = os.path.join(a.data or cfg['data']['dir'], 'truth.json')
        truth = json.load(open(tf)) if os.path.exists(tf) else None
    tr, va = split_train_val(eps, a.val_period, a.val_every)
    print('\n== [%s] %s — train %d · val %d' % (g, ','.join(J), len(tr), len(va)), flush=True)

    P0 = F.make_params(cfg, info, kinds=kinds)        # reference for the report: start values
    st = None
    if a.start_from:
        st = F.warm_start(cfg, info, load_groups(a.start_from)[0])
        print('[%s] warm start from %s' % (g, a.start_from) if st else '[%s] no matching group in --start-from' % g)
    frz = [n for n in (a.freeze or []) if n in P0]
    ms_tr = to_model_sequences(spec, model, tr, 'train_' + g)
    rf = F.make_residual_fn([ms_tr], P0, n_threads=a.threads)
    _, rm0 = F.evaluate(P0, rf, nj)
    t = time.time()
    P1, opt = F.optimize(F.make_params(cfg, info, kinds=kinds, start=st, freeze=frz), rf, a.max_iters, a.verbose)
    t_opt = time.time() - t
    res1, rm1 = F.evaluate(P1, rf, nj)
    diag = F.diagnose(P0, P1, opt, res1)
    og = dict(joints=J, kinds=list(kinds), synthetic=bool(a.synthetic), warm_start=bool(st), frozen=frz,
              n_train=len(tr), n_val=len(va), opt_seconds=round(t_opt, 1), n_iter=int(getattr(opt, 'nit', -1) or -1),
              train_rmse=dict(unit=u[0], start=round(F.excited_rmse(rm0, tr, J) * u[1], 2),
                              identified=round(F.excited_rmse(rm1, tr, J) * u[1], 2)),
              nominal={j: {k: v for k, v in d.items() if k != 'actuator'} for j, d in info['nominal'].items()},
              start={n: float(p.value[0]) for n, p in P0.items()},
              identified={n: float(p.value[0]) for n, p in P1.items()},
              episodes=dict(train=[e.name for e in tr], val=[e.name for e in va]))
    if truth:
        og['truth'] = {n: truth[n] for n in P1.keys() if n in truth}

    def rows_of(split, E, rA, rB):
        out_rows = []
        for e, r0, r1 in zip(E, rA, rB):
            ks = [J.index(j) for j in e.excited if j in J]
            out_rows.append(dict(group=g, split=split, episode=e.name, preset=e.preset, excited='+'.join(J[k] for k in ks),
                                 period=e.period, unit=u[0], start=round(float(np.mean(r0[ks])) * u[1], 2),
                                 identified=round(float(np.mean(r1[ks])) * u[1], 2)))
        return out_rows

    rows = rows_of('train', tr, rm0, rm1)
    if not a.no_plots:
        plot(os.path.join(out, 'overlay_' + g), tr, F.predict(P0, rf), F.predict(P1, rf), J, u)
    if va:
        rfv = F.make_residual_fn([to_model_sequences(spec, model, va, 'val_' + g)], P0, n_threads=a.threads)
        _, rv0 = F.evaluate(P0, rfv, nj)
        _, rv1 = F.evaluate(P1, rfv, nj)
        og['val_rmse'] = dict(unit=u[0], start=round(F.excited_rmse(rv0, va, J) * u[1], 2),
                              identified=round(F.excited_rmse(rv1, va, J) * u[1], 2))
        rows += rows_of('val', va, rv0, rv1)
        if not a.no_plots:
            plot(os.path.join(out, 'overlay_' + g), va, F.predict(P0, rfv), F.predict(P1, rfv), J, u)
    json.dump(diag, open(os.path.join(out, 'diagnostics_%s.json' % g), 'w'), indent=1)
    from mujoco import sysid
    sysid.apply_param_modifiers(P1, spec)
    with open(os.path.join(out, 'model_%s.xml' % g), 'w') as f:
        f.write(spec.to_xml())

    print('[%s] fit %.0f s%s · train %.2f -> %.2f %s%s' % (
        g, t_opt, (' (%d iterations)' % og['n_iter']) if og['n_iter'] > 0 else '', og['train_rmse']['start'], og['train_rmse']['identified'], u[0],
        (' · val %.2f -> %.2f %s' % (og['val_rmse']['start'], og['val_rmse']['identified'], u[0])) if va else ''))
    print('%-30s %10s %10s %10s  %s' % ('parameter', 'start', 'identified', 'ci95', 'flags' + ('   (truth)' if truth else '')))
    for n in P1.keys():
        d = diag.get(n, {})
        print('%-30s %10.4g %10.4g %10s  %s%s' % (
            n, og['start'][n], og['identified'][n],
            ('%.3g' % d['ci95']) if d.get('ci95') is not None else ('frozen' if n in frz else '-'),
            ','.join(d.get('flags', [])), ('   %.4g' % truth[n]) if truth and n in truth else ''))
    if diag.get('_corr_pairs'):
        print('|corr| >= 0.8:', diag['_corr_pairs'][:12])
    flagged = [n for n, d in diag.items() if not n.startswith('_') and d['flags']]
    if flagged:
        print('poorly identified (consider --freeze): %s' % ' '.join(flagged))
    print('[%s] total %.0f s' % (g, time.time() - t_g), flush=True)
    return og, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('-c', '--config', required=True, help='name in config/sysid/ or a yaml path')
    ap.add_argument('--groups', default='', help='comma-separated joint groups (default: all groups of the config)')
    ap.add_argument('--data', default='', help='episode folder (default: data.dir of the config)')
    ap.add_argument('--prefix', default='', help='episode file prefix (default: data.prefix)')
    ap.add_argument('--kind', default=None, help="side-car 'kind' to keep (default: data.kind; '' = any)")
    ap.add_argument('--first-excited-only', action='store_true',
                    help='assign an episode to the group of its first driven joint only (default: to every group it drives)')
    ap.add_argument('--segments-dir', default='', help='folder of free-form recordings for groups with a `segments` entry')
    ap.add_argument('--seg-s', type=float, default=10.0, help='segment length [s] for free-form recordings')
    ap.add_argument('--keep-selfcollision', action='store_true', help='keep segments in which the measured pose self-collides')
    ap.add_argument('--val-period', type=float, default=0.0, help='hold out sine episodes of this period [s] for validation')
    ap.add_argument('--val-every', type=int, default=3, help='otherwise hold out every n-th episode per preset family (0 = none)')
    ap.add_argument('--kinds', default=','.join(F.KINDS), help='identified per joint: any of ' + ','.join(F.ALL_KINDS))
    ap.add_argument('--freeze', nargs='*', default=None, help='parameter names kept at their start value')
    ap.add_argument('--start-from', nargs='*', default=None, help='earlier params.json files to warm-start from')
    ap.add_argument('--synthetic', action='store_true', help='recovery test on simulated measurements')
    ap.add_argument('--max-iters', type=int, default=60)
    ap.add_argument('--threads', type=int, default=min(20, os.cpu_count() or 4))
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--out', default='')
    ap.add_argument('--apply', nargs='*', default=None, help='params.json files to write into an MJCF (skips the identification)')
    ap.add_argument('--apply-to', default='', help='source MJCF (default: model_xml of the config)')
    ap.add_argument('--apply-out', default='', help='output MJCF')
    ap.add_argument('--joint-prefix', default='', help='prefix of the joint names in --apply-to')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    cfg = load_config(a.config)

    if a.apply is not None:
        if not a.apply or not a.apply_out:
            ap.error('--apply needs params.json files and --apply-out')
        G, _ = load_groups(a.apply)
        if a.groups:
            G = {g: G[g] for g in a.groups.split(',')}
        src = repo_path(a.apply_to) if a.apply_to else cfg['model_xml']
        done = write_identified(src, a.apply_out, G, joint_prefix=a.joint_prefix, overwrite=a.overwrite, strict=False)
        print('wrote %d joints (%s) -> %s' % (len(done), ', '.join(G), a.apply_out))
        return

    t_all = time.time()
    out = a.out or os.path.join(PROJECT_ROOT, 'output', 'sysid',
                                time.strftime('%Y%m%d_%H%M%S') + '_' + cfg['name'] + ('_synthetic' if a.synthetic else ''))
    os.makedirs(out, exist_ok=True)
    groups = a.groups.split(',') if a.groups else list(cfg['groups'])
    summary = dict(config=cfg['name'], model_xml=os.path.relpath(cfg['model_xml'], PROJECT_ROOT), groups={})
    rows_all = []
    for g in groups:
        og, rows = run_group(cfg, g, a, out)
        if og is None:
            continue
        summary['groups'][g] = og
        rows_all += rows
        json.dump(summary, open(os.path.join(out, 'params.json'), 'w'), indent=1)
    if rows_all:
        with open(os.path.join(out, 'rmse.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows_all[0])); w.writeheader(); w.writerows(rows_all)
    print('\nresult: %s  (total %.0f s)' % (out, time.time() - t_all))


if __name__ == '__main__':
    main()
