#!/usr/bin/env python3
"""score_intcond_v1.py --run BASE [--label main] [--boot 2000] [--min-coverage 0.9] — score the
interventional-conditional answers (elicit_intcond_v1.py) against the draw (draw_intcond_v1.py).

Per (model, cell) answered at both turns, with q = P(A) and q_do = P(A | do X) over the replays, as score_v2.py
scores natural conditionals: excess_t2 = (p2 - q_do)^2 (headline), stay = (p1 - q_do)^2 (not updating),
gain = stay - excess_t2, move = p2 - p1 against target = q_do - q, excess_t1 = (p1 - q)^2.
Baselines per cell: true_pa = (q - q_do)^2 (the true P(A), ignoring X) and independence = (rate - q_do)^2, rate
being A's base rate in the other anchors (base run, same horizon; same template, else same family), as the paper's
FreeCiv natural-conditional baseline. A model's answer is its first parsed row per (arm, item).
Each cell records the provider of each turn's answer (a model may be served by another host for cells its usual one
rejected, e.g. Azure for OpenAI's prompt rejections). Models answering at least --min-coverage of the cells are "included"; "common" means are over the cells every
included model answered. Writes <run>/scores/LABEL/intcond/: score_cells.csv, score_models.csv, SCORES.md."""
import argparse
import collections
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runcfg

BIG = 0.05   # |target| at or above which the direction of the update is checked, as for natural conditionals
PARAMS = ('metric', 'kind', 'k', 'gov', 'tech', 'f', 'sel_q', 'wonder')   # sel_q, not the absolute threshold x


def answers(rows, providers=None):
    """(model, arm, item) -> the value of its first parsed row; `providers`, if given, gets the provider that served it."""
    out = {}
    for r in rows:
        k = (r['model'], r['arm'], r['item'])
        if r.get('value') is not None and k not in out:
            out[k] = float(r['value'])
            if providers is not None: providers[k] = r.get('provider') or ''
    return out


def score_cells(cells, ans, models, prov=None):
    """One record per (model, cell) with both turns answered; with `prov`, the provider of each turn's answer."""
    out = []
    for c in cells:
        q, qd = c['p_a'], c['p_a_do']
        for m in models:
            p1, p2 = ans.get((m, 't1ic', c['qid'])), ans.get((m, 't2ic', f"{c['qid']}|{c['arm']}"))
            if p1 is None or p2 is None: continue
            stay, ex = (p1 - qd) ** 2, (p2 - qd) ** 2
            out.append(dict(model=m, cell=c['cell_id'], arm=c['arm'], who=c['who'], world=c['world'], family=c['family'],
                            p1=p1, p2=p2, q=q, q_do=qd, excess_t2=ex, stay=stay, gain=stay - ex, move=p2 - p1,
                            target=qd - q, excess_t1=(p1 - q) ** 2,
                            provider_t1=(prov or {}).get((m, 't1ic', c['qid']), ''),
                            provider_t2=(prov or {}).get((m, 't2ic', f"{c['qid']}|{c['arm']}"), '')))
    return out


def base_rates(pool, cells):
    """Each cell's base rate of A: the mean base-run q of questions with A's template in the other anchors, else
    A's family there. `pool` holds every base-run question at the horizon (world, family, params, q)."""
    tmpl = lambda d: (d['family'],) + tuple(d.get(p) for p in PARAMS)
    out = []
    for c in cells:
        for key in (tmpl, lambda d: d['family']):
            qs = [p['q'] for p in pool if p['world'] != c['world'] and key(p) == key(c['_q'])]
            if qs: out.append(float(np.mean(qs))); break
        else: out.append(float('nan'))
    return np.array(out)


def boot(x, rng, B):
    x = np.asarray(x, float)
    if len(x) < 2: return float('nan'), float('nan')
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--run', required=True); ap.add_argument('--label', default='main')
    ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--min-coverage', type=float, default=0.9)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    R = runcfg.load(a.run); sets = R.dir / 'sets' / 'intcond_v1'
    cells = json.load(open(sets / 'intcond_400.json'))
    turn1 = {q['id']: q for q in json.load(open(sets / 'intcond_turn1.json'))}
    for c in cells: c['_q'] = turn1[c['qid']]
    res = R.dir / 'evals' / a.label / 'intcond' / 'results.jsonl'
    rows = [json.loads(line) for line in open(res)]
    prov = {}; ans = answers(rows, prov)
    models = sorted({m for m, _, _ in ans})
    sc = score_cells(cells, ans, models, prov)
    main_prov = {m: collections.Counter(v for (mm, _, _), v in prov.items() if mm == m).most_common(1)[0][0] for m in models}

    # baselines, per cell
    pool = []
    for f in sorted((R.dir / 'intcond_v1' / 'bank').glob('*.pkl')):
        bk = pickle.load(open(f, 'rb')); cs = pickle.load(open(R.dir / 'intcond_v1' / 'consol' / f.name, 'rb'))
        base = np.array([t.split(':', 1)[0] == 'base' for t in cs['tags']])
        qs = bk['Y'][:, base].mean(1)
        pool += [dict(q, q=float(qs[k])) for k, q in enumerate(bk['bin']) if q['T'] == R.horizons[0]]
    rate = base_rates(pool, cells)
    qd = np.array([c['p_a_do'] for c in cells]); qa = np.array([c['p_a'] for c in cells])
    base_cell = {c['cell_id']: dict(true_pa=(qa[i] - qd[i]) ** 2, independence=(rate[i] - qd[i]) ** 2) for i, c in enumerate(cells)}

    by_m = collections.defaultdict(list)
    for x in sc: by_m[x['model']].append(x)
    cov = {m: len(by_m[m]) / len(cells) for m in models}
    incl = [m for m in models if cov[m] >= a.min_coverage]
    common = set.intersection(*({x['cell'] for x in by_m[m]} for m in incl)) if incl else set()
    rng = np.random.default_rng(a.seed); out_rows = []
    for m in models:
        s = by_m[m]
        if not s:
            out_rows.append(dict(model=m, cells=0, coverage=0.0, included=False)); continue
        big = [x for x in s if abs(x['target']) >= BIG]; ex = [x['excess_t2'] for x in s]
        lo, hi = boot(ex, rng, a.boot)
        alt = sum(x['provider_t1'] != main_prov[m] or x['provider_t2'] != main_prov[m] for x in s)
        r = dict(model=m, cells=len(s), coverage=round(cov[m], 4), included=m in incl, provider=main_prov[m], cells_other_provider=alt,
                 excess_t2=float(np.mean(ex)), excess_t2_lo=lo, excess_t2_hi=hi,
                 stay=float(np.mean([x['stay'] for x in s])), gain=float(np.mean([x['gain'] for x in s])),
                 excess_t1=float(np.mean([x['excess_t1'] for x in s])),
                 direction_correct=float(np.mean([np.sign(x['move']) == np.sign(x['target']) for x in big])) if big else float('nan'),
                 n_big=len(big), move_target_slope=float(np.polyfit([x['target'] for x in s], [x['move'] for x in s], 1)[0]),
                 excess_t2_common=float(np.mean([x['excess_t2'] for x in s if x['cell'] in common])) if m in incl and common else float('nan'))
        for arm in ('gold', 'tech', 'mon'):
            for who in ('treated', 'other'):
                g = [x for x in s if x['arm'] == arm and x['who'] == who]
                r[f'excess_t2_{arm}_{who}'] = float(np.mean([x['excess_t2'] for x in g])) if g else float('nan')
                r[f'gain_{arm}_{who}'] = float(np.mean([x['gain'] for x in g])) if g else float('nan')
        out_rows.append(r)

    od = R.dir / 'scores' / a.label / 'intcond'; od.mkdir(parents=True, exist_ok=True)
    with open(od / 'score_cells.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sc[0]) + ['true_pa', 'independence']); w.writeheader()
        for x in sc: w.writerow(x | base_cell[x['cell']])
    keys = sorted({k for r in out_rows for k in r}, key=lambda k: (k != 'model', k))
    with open(od / 'score_models.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out_rows)

    B = {k: float(np.nanmean([base_cell[c['cell_id']][k] for c in cells])) for k in ('true_pa', 'independence')}
    Bc = {k: float(np.nanmean([base_cell[c][k] for c in common])) if common else float('nan') for k in B}
    f3 = lambda v: '' if v is None or v != v else f'{v:.4f}'
    md = [f'# FreeCiv intcond scores: run {a.run}, label {a.label}\n',
          f'{len(cells)} cells; {len(incl)} models with coverage >= {a.min_coverage:.0%}; {len(common)} cells answered by all of them.\n',
          'Baselines (all cells / common cells): '
          f"true P(A), ignoring X {f3(B['true_pa'])} / {f3(Bc['true_pa'])}; independence (base rate) "
          f"{f3(B['independence'])} / {f3(Bc['independence'])}.\n",
          'A model\'s provider is the one serving most of its answers; "other" counts cells with a turn served elsewhere '
          '(score_cells.csv has provider_t1/provider_t2 per cell).\n',
          '| model | provider (other) | cells | excess_t2 [95% CI] | common | stay | gain | dir. correct | slope | excess_t1 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for r in sorted(out_rows, key=lambda r: (not r.get('included'), r.get('excess_t2', 9))):
        if not r['cells']: md.append(f"| {r['model']} | | 0 | | | | | | | |"); continue
        md.append(f"| {r['model']}{'' if r['included'] else ' (partial)'} | {r['provider']} ({r['cells_other_provider']}) | {r['cells']} | {f3(r['excess_t2'])} [{f3(r['excess_t2_lo'])}, "
                  f"{f3(r['excess_t2_hi'])}] | {f3(r['excess_t2_common'])} | {f3(r['stay'])} | {f3(r['gain'])} | "
                  f"{r['direction_correct']:.0%} (n={r['n_big']}) | {r['move_target_slope']:.2f} | {f3(r['excess_t1'])} |")
    md += ['', '## Turn-2 excess Brier by arm and civ (included models, mean over models)', '',
           '| arm | edited civ | other civs |', '|---|---|---|']
    for arm in ('gold', 'tech', 'mon'):
        v = {w: np.nanmean([r[f'excess_t2_{arm}_{w}'] for r in out_rows if r.get('included')]) for w in ('treated', 'other')}
        md.append(f"| {arm} | {f3(v['treated'])} | {f3(v['other'])} |")
    (od / 'SCORES.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md)); print(f'\nwrote {od}', file=sys.stderr)


if __name__ == '__main__':
    main()
