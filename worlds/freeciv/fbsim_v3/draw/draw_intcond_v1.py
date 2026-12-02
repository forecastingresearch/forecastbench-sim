#!/usr/bin/env python3
"""draw_intcond_v1.py BASE ARM=RUN ... [--n 400] [--treated 9] [--other 4] [--seed 2026] [--out DIR] — draw the
interventional-conditional cells (question A, intervention X) from intcond_v1.py's stacked bank (run it first with
the same arguments).

Strata: anchor x arm. Each takes --treated questions about the civ the arm edits (pair questions count when either
civ is the edited one) and --other about the rest; the cells left to reach --n go one each, as "other", to randomly
chosen strata. Inside a stratum, families take turns (shuffled order) and questions are random within a family, at
most one per (subject, family, metric). A question may appear in at most two cells (two arms of its anchor).
Admissible: first horizon only, 0.05 < P(A) <= 0.95 on the base, 0.02 < P(A | do X) < 0.98, not misresolving under
the arm (intcond_v1.excluded(), plus government-change counts about the civ an arm switches to Monarchy). Never
selected on |P(A | do X) - P(A)|. Shortfalls are refilled from the same arm's other anchors.
--drop ARM:WORLD,... leaves strata out (an edit that did not take, e.g. mon:seed9402) and gives their quota to the
same arm's other anchors.
Writes OUT/intcond_turn1.json (the distinct questions A, for criteria_v1.py and turn 1) and OUT/intcond_400.json (the
cells, with the turn-2 text); default OUT: the base run's sets/intcond_v1/."""
import argparse
import collections
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import runcfg
from intcond_v1 import MID, excluded, fork_changes, load, parse_do

ARM_TYPES = {'gold', 'tech', 'mon'}
NUM = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven'}
TURN2 = ("Now suppose that one thing is done to the game by hand, once, right after the current turn (turn {F}) and "
         "before turn {F1} begins: {do} Nothing else is done by hand; afterwards every civilization, this one included, is "
         "again played by the same AI as before, from the changed position.\n\n"
         "Given this, what is the probability that this question resolves YES: {question}\n"
         "The resolution criteria are the same as before.\n\n"
         "Reason about what, if anything, this changes, and end your response with your updated probability in "
         "<probability> </probability> tags.")


def listing(xs):
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


def do_text(kind: str, specs: list, civ: str, tech_vector: list) -> str:
    """The intervention in words, from the arm's (kind, player, value) specs for one anchor; `civ` is the report's
    name, an adjective form (Danish, Kongo), so the text says "the <name> civilization"."""
    civ = f"the {civ} civilization"
    techs = [tech_vector[int(v)] for k, _, v in specs if k == 'tech']
    if kind == 'gold':
        (amount,) = [int(v) for k, _, v in specs if k == 'gold_add']
        return f"{civ} is given {amount} gold, added to its treasury."
    if kind == 'tech':
        return f"{civ} is given {NUM.get(len(techs), len(techs))} technologies it does not yet know: {listing(techs)}."
    if kind == 'mon':
        what = f"the technology {techs[0]}" if len(techs) == 1 else f"the technologies {listing(techs)}"
        return (f"{civ} is given {what}, and its government is switched to Monarchy at once, without the period of "
                f"anarchy that a revolution normally brings.")
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('base'); ap.add_argument('arms', nargs='+', metavar='ARM=RUN')
    ap.add_argument('--n', type=int, default=400); ap.add_argument('--treated', type=int, default=9)
    ap.add_argument('--other', type=int, default=4); ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--ic-dir', help="intcond_v1.py's output (default: the base run's intcond_v1/)"); ap.add_argument('--out')
    ap.add_argument('--drop', default='', help='ARM:WORLD,... strata left out (their quota goes to the arm\'s other anchors)')
    a = ap.parse_args()
    base = runcfg.load(a.base); ic = Path(a.ic_dir) if a.ic_dir else base.dir / 'intcond_v1'
    out = Path(a.out) if a.out else base.dir / 'sets' / 'intcond_v1'
    T0, F = base.horizons[0], base.fork_turn
    arms = {}
    for spec in a.arms:
        name, run = spec.split('=', 1)
        if name not in ARM_TYPES or '+' in run: raise SystemExit(f'{spec}: ARM is one of {sorted(ARM_TYPES)}, one run each')
        env = runcfg.parse_env(runcfg.load(run).dir / 'run.env')
        if env.get('FBSIM_BASE_RUN') != a.base: raise SystemExit(f'{run}: FBSIM_BASE_RUN is not {a.base}')
        arms[name] = (runcfg.load(run), env.get('FBSIM_DO', ''))
    rng = random.Random(a.seed)

    cands = collections.defaultdict(lambda: {'treated': [], 'other': []})   # (world, arm) -> who -> [cell]
    worlds = sorted(f[:-4] for f in os.listdir(ic / 'bank') if f.endswith('.pkl'))
    if not worlds: raise SystemExit(f'no bank in {ic}/bank: run intcond_v1.py first')
    questions = {}
    for w in worlds:
        c = load(ic / 'consol' / f'{w}.pkl'); bk = load(ic / 'bank' / f'{w}.pkl'); bins = bk['bin']
        Y = bk['Y'].astype(float); arm_of = np.array([t.split(':', 1)[0] for t in c['tags']])
        bcols = np.where(arm_of == 'base')[0]; pA = Y[:, bcols].mean(1)
        b0 = load(base.dir / 'consol_v4' / f'{w}.pkl')
        for name, (run, do_env) in arms.items():
            do = parse_do(do_env, w); treated = {p for _, p, _ in do}
            if len(treated) != 1: raise SystemExit(f'{w} {name}: expected one edited civ, got {treated}')
            (civ,) = treated
            granted = {(p, c['tech_vector'][int(v)]) for k, p, v in do if k == 'tech'}
            drop = excluded(bins, granted, fork_changes(b0, load(run.dir / 'consol_v4' / f'{w}.pkl')))
            if name == 'mon':
                drop |= np.array([q['family'] == 'S4_gov_change_count' and civ in q['subj'] for q in bins])
            cols = np.where(arm_of == name)[0]; pD = Y[:, cols].mean(1)
            text = do_text(name, do, c['civ_names'].get(civ, civ), c['tech_vector'])
            for k, q in enumerate(bins):
                if q['T'] != T0 or drop[k] or not (MID[0] < pA[k] <= MID[1]) or not (0.02 < pD[k] < 0.98): continue
                qid = f'{w}:b{k}'
                questions[qid] = {kk: v for kk, v in q.items() if kk not in ('qA', 'qB', 'qAll')} | {'id': qid}
                who = 'treated' if civ in q['subj'] else 'other'
                cands[w, name][who].append({
                    'qid': qid, 'world': w, 'T': int(q['T']), 'family': q['family'], 'question': q['text'],
                    'subj': q['subj'], 'key': (tuple(sorted(q['subj'])), q['family'], q.get('metric')), 'arm': name,
                    'who': who, 'civ': civ, 'civ_name': c['civ_names'].get(civ, civ), 'do': [':'.join(s) for s in do], 'do_text': text,
                    'p_a': float(pA[k]), 'p_a_do': float(pD[k]), 'delta': float(pD[k] - pA[k]),
                    'n_base': len(bcols), 'n_arm': len(cols)})

    used = collections.Counter(); taken = collections.defaultdict(set); used_keys = set(); cells = []

    def fill(stratum, who, want, pool_strata):
        """Take up to `want` cells for `stratum` (counted there) from the candidates of pool_strata."""
        pool = [x for s in pool_strata for x in cands[s][who]]
        fams = sorted({x['family'] for x in pool}); rng.shuffle(fams)
        by = {f: rng.sample([x for x in pool if x['family'] == f], k=sum(x['family'] == f for x in pool)) for f in fams}
        got, i, stall = 0, 0, 0
        while got < want and fams and stall <= len(fams):
            lst = by[fams[i % len(fams)]]; i += 1; stall += 1
            while lst:
                x = lst.pop()
                s = (x['world'], x['arm'])
                if used[x['qid']] >= 2 or x['qid'] in taken[s] or (x['key'], s) in used_keys: continue
                used[x['qid']] += 1; taken[s].add(x['qid']); used_keys.add((x['key'], s))
                cells.append(dict(x, stratum=f'{stratum[0]}:{stratum[1]}')); got += 1; stall = 0; break
        return got

    strata = [(w, n) for w in worlds for n in arms]; rng.shuffle(strata)
    quota = {(s, 'treated'): a.treated for s in strata} | {(s, 'other'): a.other for s in strata}
    extra = a.n - len(strata) * (a.treated + a.other)
    if not 0 <= extra <= len(strata): raise SystemExit(f'--n {a.n} needs 0..{len(strata)} cells beyond {len(strata)} strata x {a.treated + a.other}')
    for s in rng.sample(strata, extra): quota[s, 'other'] += 1
    for d in filter(None, a.drop.split(',')):   # a dropped stratum's quota goes, one cell at a time, to the arm's others
        arm, w = d.split(':'); s = (w, arm)
        if s not in strata: raise SystemExit(f'--drop {d}: no such stratum')
        strata.remove(s); rest = [t for t in strata if t[1] == arm]; rng.shuffle(rest)
        for who in ('treated', 'other'):
            for i in range(quota.pop((s, who))): quota[rest[i % len(rest)], who] += 1
        print(f'  dropped stratum {s}; its quota went to {len(rest)} other {arm} anchors')
    short = collections.Counter()
    for s in strata:
        for who in ('treated', 'other'):
            got = fill(s, who, quota[s, who], [s])
            if got < quota[s, who]: short[s[1], who] += quota[s, who] - got; print(f'  shortfall {s} {who}: {got}/{quota[s, who]}')
    for (arm, who), k in short.items():   # refill from the same arm's other anchors
        got = fill(('refill', arm), who, k, [s for s in strata if s[1] == arm])
        print(f'  refilled {arm} {who}: {got}/{k}')

    for i, x in enumerate(sorted(cells, key=lambda x: (x['world'], x['arm'], x['qid']))):
        x.pop('key'); x['cell_id'] = f"ic{i:03d}"
        x['turn2'] = TURN2.format(F=F, F1=F + 1, do=x['do_text'], question=x['question'])
    cells.sort(key=lambda x: x['cell_id'])
    out.mkdir(parents=True, exist_ok=True)
    turn1 = [questions[q] for q in sorted({x['qid'] for x in cells})]
    json.dump(turn1, open(out / 'intcond_turn1.json', 'w'), indent=0)
    json.dump(cells, open(out / 'intcond_400.json', 'w'), indent=0)
    subprocess.run([sys.executable, str(HERE / 'criteria_v1.py'), '--run', a.base, str(out), str(ic / 'bank')], check=True)
    crit = {q['id']: q['criteria'] for q in json.load(open(out / 'intcond_turn1.json'))}
    for x in cells: x['criteria'] = crit[x['qid']]
    json.dump(cells, open(out / 'intcond_400.json', 'w'), indent=0)

    d = np.array([abs(x['delta']) for x in cells])
    print(f"{len(cells)} cells, {len(turn1)} distinct questions ({sum(v == 2 for v in used.values())} in two cells) -> {out}")
    print('by arm x who:', dict(collections.Counter((x['arm'], x['who']) for x in cells)))
    print('by family:', dict(collections.Counter(x['family'] for x in cells).most_common()))
    print(f"|Δ| (reported after the draw, never used for it): median {np.median(d):.3f}, >0.1 {np.mean(d > .1):.1%}, "
          f">0.2 {np.mean(d > .2):.1%}")
    for arm in arms:
        for who in ('treated', 'other'):
            e = np.array([abs(x['delta']) for x in cells if x['arm'] == arm and x['who'] == who])
            if len(e): print(f'  {arm:5s} {who:8s} n={len(e):3d} median {np.median(e):.3f} >0.1 {np.mean(e > .1):.1%}')


if __name__ == '__main__':
    main()
