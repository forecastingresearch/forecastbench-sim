#!/usr/bin/env python3
"""intcond_v1.py BASE ARM=RUN[+RUN...] ... [--out DIR] [--placebo-draws 200] [--seed 0] — compare intervention runs
(1_new_run.sh --base BASE --do ...) with their base run.

Stacks each arm's consol_v4 pickles onto the base's (tags "<arm>:<tag>"), builds one bank_v1 bank on the stack and
prints, per arm and horizon, |P(A | do X) - P(A)| over mid-range questions (0.05 < P(A) <= 0.95 on the base), for the
treated civs and for the others, under a base-vs-base placebo of the arm's size (at most half the base each, so an
arm as large as the base gets a half-vs-half placebo, noisier than the comparison itself). An arm's question is dropped when the
intervention makes it misresolve (excluded()). Writes OUT/deltas.jsonl, one line per (arm, question); default OUT:
the base run's intcond_v1/.
"""
import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runcfg


def load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def dump(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

MID = (0.05, 0.95)
STACKED = ('halfA', 'halfB', 'government', 'dstate', 'end_turn', 'truncated')
SAME = ('turns', 'civs', 'gov_vocab', 'state_vocab', 'tech_vector')


def parse_do(do: str, world: str) -> list:
    """FBSIM_DO specs applied to `world` (seed<N>) as (kind, player, value) triples; a SEED/ prefix limits a spec to
    that anchor."""
    out = []
    for s in do.split():
        if '/' in s:
            seed, s = s.split('/', 1)
            if f'seed{seed}' != world: continue
        out.append(tuple(s.split(':', 2)))
    return out


def stack(parts: list) -> dict:
    """[(arm, consol)] of one world, base first, stacked along the replay axis; tags become "<arm>:<tag>"."""
    base = parts[0][1]
    for name, d in parts:
        bad = [k for k in SAME if d.get(k) != base.get(k)]
        if bad: raise ValueError(f"{name}: {', '.join(bad)} differ from the base")
    c = dict(base)
    c['tags'] = [f'{n}:{t}' for n, d in parts for t in d['tags']]
    if len(set(c['tags'])) != len(c['tags']): raise ValueError('an arm repeats a replay tag')
    for k in STACKED: c[k] = np.concatenate([d[k] for _, d in parts])
    c['metrics'] = {k: np.concatenate([d['metrics'][k] for _, d in parts]) for k in base['metrics']}
    c['events'] = [e for _, d in parts for e in d['events']]
    return c


def fork_changes(base: dict, arm: dict) -> set:
    """{(civ, metric)} whose fork-turn value in some arm replay differs from the base's (shared by its replays)."""
    out = set()
    for k, v in arm['metrics'].items():
        b = np.nan_to_num(base['metrics'][k][0, 0]); a = np.nan_to_num(v[:, 0])
        out |= {(c, k) for i, c in enumerate(arm['civs']) if not np.allclose(a[:, i], b[i])}
    return out


def excluded(bins: list, granted: set, changed: set) -> np.ndarray:
    """Questions that misresolve under the arm: discovery of a granted (civ, tech) (a grant is no discovery event),
    and drawdowns from a fork-turn level the intervention changed (the report shows the level before it)."""
    return np.array([(q['family'] == 'EX_tech_discovered' and (q['subj'][0], q.get('tech')) in granted)
                     or (q['family'] == 'NB4_drawdown' and (q['subj'][0], q.get('metric')) in changed) for q in bins])


def stats(x: np.ndarray) -> dict:
    """median |Δ|, shares above 0.1 and 0.2, max; x already absolute."""
    if not len(x): return {'n': 0}
    return {'n': len(x), 'median': float(np.median(x)), 'gt10': float(np.mean(x > .1)), 'gt20': float(np.mean(x > .2)),
            'max': float(x.max())}


def cell(s: dict, n=True) -> str:
    if not s['n']: return '–'
    return f"{s['median']:.3f} / {s['gt10']:.1%} / {s['gt20']:.1%} / {s['max']:.2f}" + (f" (n={s['n']})" if n else '')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('base'); ap.add_argument('arms', nargs='+', metavar='ARM=RUN[+RUN...]')
    ap.add_argument('--out'); ap.add_argument('--placebo-draws', type=int, default=200); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    base = runcfg.load(a.base); out = Path(a.out) if a.out else base.dir / 'intcond_v1'
    arms = {}
    for spec in a.arms:
        name, runs = spec.split('=', 1); rs = [runcfg.load(r) for r in runs.split('+')]
        envs = [runcfg.parse_env(r.dir / 'run.env') for r in rs]
        if {e.get('FBSIM_BASE_RUN') for e in envs} != {a.base}: raise SystemExit(f'{name}: every run needs FBSIM_BASE_RUN={a.base}')
        if len({e.get('FBSIM_DO', '') for e in envs}) != 1: raise SystemExit(f'{name}: the runs have different FBSIM_DO')
        arms[name] = (rs, envs[0].get('FBSIM_DO', ''))
    if 'base' in arms: raise SystemExit('"base" is reserved')

    consol = out / 'consol'; bank = out / 'bank'; consol.mkdir(parents=True, exist_ok=True)
    worlds = sorted(f for f in os.listdir(base.dir / 'consol_v4') if f.endswith('.pkl'))
    changed = {}
    for fn in worlds:
        b = load(base.dir / 'consol_v4' / fn); parts = [('base', b)]
        for name, (rs, _) in arms.items():
            for r in rs:
                d = load(r.dir / 'consol_v4' / fn); parts.append((name, d))
                changed.setdefault((fn, name), set()).update(fork_changes(b, d))
        dump(stack(parts), consol / fn)
    subprocess.run([sys.executable, str(Path(__file__).with_name('bank_v1.py')), '--run', a.base, str(consol), str(bank),
                    '--binary-only'], check=True, stdout=subprocess.DEVNULL)

    rng = np.random.default_rng(a.seed); rows = []; HZ = base.horizons
    acc = {}  # (arm, who, horizon) -> |Δ| list
    for fn in worlds:
        c = load(consol / fn); bk = load(bank / fn)
        Y = bk['Y'].astype(float); bins = bk['bin']; arm_of = np.array([t.split(':', 1)[0] for t in c['tags']])
        bcols = np.where(arm_of == 'base')[0]; pA = Y[:, bcols].mean(1); mid = (pA > MID[0]) & (pA <= MID[1])
        T = np.array([q['T'] for q in bins])
        for name, (rs, do_env) in arms.items():
            do = parse_do(do_env, fn[:-4])
            treated = {p for _, p, _ in do}
            granted = {(p, c['tech_vector'][int(v)]) for k, p, v in do if k == 'tech'}
            drop = excluded(bins, granted, changed[fn, name])
            cols = np.where(arm_of == name)[0]; pD = Y[:, cols].mean(1); n = len(cols)
            pl = []
            for _ in range(a.placebo_draws):
                p = rng.permutation(bcols); m = min(n, len(bcols) // 2)
                pl.append(np.abs(Y[:, p[:m]].mean(1) - Y[:, p[m:2 * m]].mean(1)))
            pl = np.array(pl)
            who = np.array(['treated' if set(q['subj']) & treated else 'other' for q in bins])
            for k, q in enumerate(bins):
                rows.append({'world': fn[:-4], 'arm': name, 'family': q['family'], 'T': int(q['T']), 'text': q['text'],
                             'subj': q['subj'], 'who': who[k], 'p_a': float(pA[k]), 'p_a_do': float(pD[k]),
                             'n_base': len(bcols), 'n_arm': n, 'mid': bool(mid[k]), 'excluded': bool(drop[k])})
            for w in ('treated', 'other'):
                for h in HZ:
                    s = mid & ~drop & (who == w) & (T == h)
                    acc.setdefault((name, w, h), []).extend(np.abs(pD - pA)[s])
                    acc.setdefault((f'placebo:{name}', w, h), []).extend(pl[:, s].ravel())
            print(f"{fn[:-4]} {name}: {n} replays, {int(c['truncated'][cols].sum())} truncated; dropped {int((drop & mid).sum())} "
                  f"mid-range questions ({int(drop.sum())} in all)", file=sys.stderr)
    with open(out / 'deltas.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    print(f"cells: median |Δ| / share > 0.1 / share > 0.2 / max (n = questions; placebo: base vs base, {a.placebo_draws} draws)")
    for w in ('treated', 'other'):
        print(f"\n### {'treated civs' if w == 'treated' else 'other civs'}\n")
        print('| arm | ' + ' | '.join(f'T{h}' for h in HZ) + ' |'); print('|---|' + '---|' * len(HZ))
        for name in arms:
            for lab in (name, f'placebo:{name}'):
                print(f'| {lab} | ' + ' | '.join(cell(stats(np.array(acc[lab, w, h])), lab == name) for h in HZ) + ' |')
    print(f"\nwrote {out / 'deltas.jsonl'}", file=sys.stderr)


if __name__ == '__main__':
    main()
