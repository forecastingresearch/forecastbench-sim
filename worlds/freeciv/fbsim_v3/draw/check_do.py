#!/usr/bin/env python3
"""check_do.py BASE ARM [ARM ...] — check that every replay of each intervention run starts from its edit: at the fork
turn the treated civ has exactly the granted techs (count), gold and government on top of the base's state, and no
other civ differs. Also reports, per world, the share still in the forced government one turn later, with a WARN when
under half (the edit did not take: leave the stratum out of the draw, draw_intcond_v1.py --drop). Exits 1 on any
failure; warnings do not change the exit code."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runcfg
from intcond_v1 import load, parse_do


def check_world(b: dict, a: dict, do: list) -> tuple:
    """(failure lines, info lines) for one world's arm consol `a` against base consol `b`."""
    fails, info = [], []
    civs = a['civs']; m0 = {k: np.nan_to_num(v[:, 0]) for k, v in a['metrics'].items()}
    b0 = {k: np.nan_to_num(v[0, 0]) for k, v in b['metrics'].items()}
    for k, v in b['metrics'].items():
        if not np.allclose(np.nan_to_num(v[:, 0]), b0[k]): fails.append(f'base replays differ at the fork turn in {k}')
    want = {}  # (civ, metric) -> expected change
    gov = {}
    for kind, p, v in do:
        if kind == 'tech': want[p, 'techs_known'] = want.get((p, 'techs_known'), 0) + 1
        elif kind == 'gold_add': want[p, 'treasury'] = want.get((p, 'treasury'), 0) + int(v)
        elif kind == 'government': gov[p] = v
        else: fails.append(f'unknown spec kind {kind}')
    treated = {p for _, p, _ in do}
    n = len(a['tags'])
    for i, c in enumerate(civs):
        for k in m0:
            d = m0[k][:, i] - b0[k][i]
            if (c, k) in want:
                bad = int((~np.isclose(d, want[c, k])).sum())
                if bad: fails.append(f'civ {c} {k}: {bad}/{n} replays not +{want[c, k]} (median {np.median(d):+g})')
            elif not np.allclose(d, 0):
                bad = int((~np.isclose(d, 0)).sum())
                (info if c in treated else fails).append(f'civ {c} {k}: {bad}/{n} replays differ (median {np.median(d):+g})')
    for c, g in gov.items():
        i = civs.index(c); code = a['gov_vocab'][g]
        bad = int((a['government'][:, 0, i] != code).sum())
        if bad: fails.append(f'civ {c}: {bad}/{n} replays not in {g} at the fork turn')
        if a['turns'][1] == a['turns'][0] + 1:
            held = float(np.mean(a['government'][:, 1, i] == code))
            info.append(f"{'WARN ' if held < .5 else ''}civ {c}: {held:.0%} still in {g} at turn {a['turns'][1]}")
    if not do: info.append('no specs for this world')
    return fails, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('base'); ap.add_argument('arms', nargs='+')
    a = ap.parse_args()
    base = runcfg.load(a.base); bad = 0; warn = []
    for arm in a.arms:
        r = runcfg.load(arm); do_env = runcfg.parse_env(r.dir / 'run.env').get('FBSIM_DO', '')
        for fn in sorted(f for f in os.listdir(r.dir / 'consol_v4') if f.endswith('.pkl')):
            do = parse_do(do_env, fn[:-4])
            fails, info = check_world(load(base.dir / 'consol_v4' / fn), load(r.dir / 'consol_v4' / fn), do)
            print(f"{arm} {fn[:-4]}: {'FAIL' if fails else 'ok'} ({' '.join(':'.join(s) for s in do)})")
            for s in fails: print(f'  FAIL {s}')
            for s in info: print(f'  {s}')
            bad += bool(fails); warn += [f'{arm} {fn[:-4]}' for s in info if s.startswith('WARN')]
    print(f'{bad} world(s) failed')
    if warn: print(f"forced government mostly undone in: {', '.join(warn)}; leave them out with draw_intcond_v1.py --drop ARM:WORLD")
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
