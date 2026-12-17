#!/usr/bin/env python3
"""assign_do.py BASE LO-HI OUT [--fork-turn 60] [--seed 0] [--tech-n 5] [--gold-turns 25] — per anchor of BASE, give
each intervention type (gold, tech, monarchy) its own civ, drawn (seeded) among the eligible ones, and write
OUT/assign.tsv (seed, type, player, specs), OUT/do_<type>.txt (the per-anchor FBSIM_DO for 1_new_run.sh --do) and
OUT/derive.log (derive_do.py's derivations)."""
import argparse
import glob
import itertools
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from runcfg import runs_root

TYPES = ('gold', 'tech', 'monarchy')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base'); ap.add_argument('seeds'); ap.add_argument('out')
    ap.add_argument('--fork-turn', type=int, default=60); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tech-n', type=int, default=5); ap.add_argument('--gold-turns', type=int, default=25)
    ap.add_argument('--players', type=int, default=5)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split('-'))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    raw = runs_root() / a.base / 'fleet_state/anchors_raw'
    args = {'gold': ['gold', '--turns', str(a.gold_turns)], 'tech': ['tech', '--n', str(a.tech_n)], 'monarchy': ['monarchy']}
    rng = random.Random(a.seed)
    rows, do = [], {t: [] for t in TYPES}
    with open(out / 'derive.log', 'w') as log:
        for s in range(lo, hi + 1):
            saves = glob.glob(str(raw / f'seed{s}/savegames/seed{s}_T{a.fork_turn}_*.sav.xz'))
            if len(saves) != 1:
                sys.exit(f'seed {s}: expected one turn-{a.fork_turn} save in {raw}, found {len(saves)}')
            specs = {}
            for t, p in itertools.product(TYPES, range(a.players)):
                cmd = [sys.executable, str(HERE / 'derive_do.py'), saves[0], str(p), *args[t]]
                if t == 'tech':
                    cmd += ['--seed', str(s)]
                r = subprocess.run(cmd, capture_output=True, text=True, check=False)
                log.write(f'## seed{s} p{p} {t} rc={r.returncode}\n{r.stderr}{r.stdout}\n')
                if r.returncode == 0:
                    specs[t, p] = r.stdout.split()
                elif r.returncode != 3:
                    sys.exit(f'derive_do failed on seed {s} p{p} {t}:\n{r.stderr}')
            perms = list(itertools.permutations(range(a.players), len(TYPES)))
            rng.shuffle(perms)
            pick = next((q for q in perms if all((t, p) in specs for t, p in zip(TYPES, q))), None)
            if pick is None:
                sys.exit(f'seed {s}: no assignment of distinct eligible civs to {TYPES}')
            for t, p in zip(TYPES, pick):
                rows.append(f'{s}\t{t}\t{p}\t{" ".join(specs[t, p])}')
                do[t] += [f'{s}/{x}' for x in specs[t, p]]
            print(f'seed{s}: ' + ', '.join(f'{t} p{p}' for t, p in zip(TYPES, pick)), file=sys.stderr)
    (out / 'assign.tsv').write_text('seed\ttype\tplayer\tspecs\n' + '\n'.join(rows) + '\n')
    for t in TYPES:
        (out / f'do_{t}.txt').write_text(' '.join(do[t]) + '\n')
    print(f'wrote {out}/assign.tsv, do_{{{",".join(TYPES)}}}.txt, derive.log')


if __name__ == '__main__':
    main()
