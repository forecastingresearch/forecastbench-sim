#!/usr/bin/env python3
"""sg_tables.py FORK_DIR [FORK_DIR ...] [--out-suffix _sgtables.json.gz] [--workers N]

Exact, observer-independent per-turn tables from the retained server savegames of a fork
(or anchor): for every turn and every player -> alive, government, gold, score, techs (ids),
cities [{id,name,size,x,y}], wonders (improvement genus GreatWonder per city), and pairwise
diplomacy states; plus events DERIVED from consecutive savegames:
  city_founded (new city id under owner), city_conquered (id changes owner), city_destroyed
  (id disappears), government_change, tech_discovered (set diff), wonder_completed (new wonder
  in any city), diplomacy_change (pair state change), player_died (alive True->False).
Writes <fork_dir>/<user>_sgtables.json.gz. Needs freeciv_world installed: the pod bundle's venv, or `uv run` here.
"""
import argparse
from multiprocessing import Pool
from freeciv_world.world_reports.sg_tables import process

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dirs', nargs='+'); ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    with Pool(a.workers) as pool:
        for d, msg in pool.imap_unordered(process, a.dirs): print(d, msg, flush=True)
