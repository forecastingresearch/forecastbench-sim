#!/usr/bin/env python3
"""derive_do.py SAVE PLAYER ARM [--turns 25] [--n 3] [--seed 1] — print the FBSIM_DO specs of one intervention arm,
derived from the fork-turn save (pass them to 1_new_run.sh --do). The derivation goes to stderr; record it in RUN.md.
ARM: gold (+TURNS turns of gross income = trade (the score's bnp) x tax rate), tech (N techs drawn one at a time from
those the player could research now, excluding its current target and government techs; each draw opens new ones),
monarchy (the missing prerequisites of Monarchy, Monarchy, then the government switch, without anarchy). Exits 3 if the
player is not eligible (fewer than N techs to draw; for monarchy, a government other than Despotism, which also rules out
Anarchy with a revolution pending)."""
import argparse, random, re, sys
from pathlib import Path
from freeciv_world.forking.savegame_modifier import SavegameModifier
from freeciv_world.world_reports.utils.savegame_parser import parse_city_production

ap = argparse.ArgumentParser()
ap.add_argument('save'); ap.add_argument('player', type=int); ap.add_argument('arm', choices=['gold', 'tech', 'monarchy'])
ap.add_argument('--turns', type=int, default=25); ap.add_argument('--n', type=int, default=3); ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
m = SavegameModifier(a.save); rules = m._classic_rules()
if rules is None:
    sys.exit('derive_do: only the classic ruleset is supported')
P = a.player; names = m.tech_names(); tid = {n: i for i, n in enumerate(names)}
known = m.known_techs(P); row = m.research_row(P)
sec = re.search(rf'^\[player{P}\]\n(.*?)(?=^\[)', m.content, re.M | re.S).group(1)
gov = re.search(r'^government_name="([^"]*)"', sec, re.M).group(1)
log = lambda s: print(f'derive_do: {s}', file=sys.stderr)
log(f'{Path(a.save).name} player {P}: turn {m.get_turn()}, {gov}, {len(known)} techs, researching {row["now_name"]}, gold {m.get_player_gold(P)}')
TECHS = rules['techs']; GOV_TECHS = {t for t in rules['governments'].values() if t}

if a.arm == 'gold':
    trade = parse_city_production(m.content)[P]['trade']; tax = int(re.search(r'^rates\.tax=(\d+)', sec, re.M).group(1))
    if trade is None: sys.exit(f'derive_do: the save has no trade (bnp) for player {P}')
    amount = round(a.turns * trade * tax / 100)
    log(f'gold: {a.turns} turns x trade {trade:.0f} x tax {tax}% = {amount}')
    specs = [f'gold_add:{P}:{amount}']
elif a.arm == 'tech':
    rng = random.Random(a.seed); have = set(known); drawn = []
    for _ in range(a.n):
        menu = sorted(t for t, reqs in TECHS.items() if t not in have and t != row['now_name'] and t not in GOV_TECHS
                      and all(r in have for r in reqs))
        if not menu:
            log(f'tech: not eligible, only {len(drawn)} techs could be drawn ({drawn})'); sys.exit(3)
        t = rng.choice(menu); drawn.append(t); have.add(t)
        log(f'tech: draw {len(drawn)} from {len(menu)} ({", ".join(menu)}) -> {t}')
    specs = [f'tech:{P}:{tid[t]}' for t in drawn]
else:
    if 'Monarchy' in known or gov == 'Monarchy':
        log('monarchy: not eligible, the player already knows Monarchy'); sys.exit(3)
    if gov != 'Despotism':   # Anarchy: a pending revolution would undo the switch; Republic etc.: the AI reverts
        log(f'monarchy: not eligible, government is {gov}, not Despotism'); sys.exit(3)
    order, seen = [], set()
    def need(t):
        for r in TECHS[t]:
            if r not in known and r not in seen: need(r)
        if t not in seen: seen.add(t); order.append(t)
    need('Monarchy')
    log(f'monarchy: grants {", ".join(order)}, then switches {gov} -> Monarchy')
    specs = [f'tech:{P}:{tid[t]}' for t in order] + [f'government:{P}:Monarchy']

# Check: the specs apply cleanly, in order, to this save.
chk = SavegameModifier(a.save)
for s in specs:
    k, p, v = s.split(':')
    {'gold_add': lambda: chk.add_player_gold(int(p), int(v)), 'tech': lambda: chk.grant_player_tech(int(p), int(v)),
     'government': lambda: chk.set_player_government(int(p), v)}[k]()
print(' '.join(specs))
