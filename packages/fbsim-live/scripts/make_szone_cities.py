#!/usr/bin/env -S uv run python3
"""Write fbsim_live/szone_cities.json, the SZONE cities a round may use, from their extracted .cty files.

Takes the cities of worlds/micropolis/configs/szone/unique-populated.txt, leaves out near copies of a built-in
city, and groups near copies of each other: two maps are near copies when at least half of the tiles built on in
either are the same in both (a group links its members through such pairs).

Usage:
    packages/fbsim-live/scripts/make_szone_cities.py CITY_DIR    # extract_szone_cities.py's OUT_DIR
"""

import argparse
import hashlib
import importlib.util
import json
from itertools import combinations
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
MICROPOLIS = REPO / "worlds/micropolis"
OUT = REPO / "packages/fbsim-live/fbsim_live/szone_cities.json"
NEAR_COPY = 0.5
FIRST_BUILT_TILE = 64  # lower tiles are terrain, rubble and the like


def _extractor():
    spec = importlib.util.spec_from_file_location("extract_szone_cities", MICROPOLIS / "scripts/extract_szone_cities.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tiles(save: bytes, ex) -> np.ndarray:
    """The map's tile numbers, without road traffic."""
    return np.frombuffer(ex.without_traffic(save[:ex.CITY_SIZE])[ex.HISTORY_SIZE:], ">u2") & 0x3FF


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    built = (a >= FIRST_BUILT_TILE) | (b >= FIRST_BUILT_TILE)
    return float((a[built] == b[built]).mean()) if built.any() else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("city_dir", type=Path)
    city_dir = ap.parse_args().city_dir
    ex = _extractor()
    files = (MICROPOLIS / "configs/szone/unique-populated.txt").read_text().split()
    saves = {f.removesuffix(".cty"): (city_dir / f).read_bytes() for f in files}
    maps = {n: tiles(s, ex) for n, s in saves.items()}
    builtin = {p.stem: tiles(p.read_bytes(), ex)
               for p in sorted((MICROPOLIS / "MicropolisCore/content/micropolis/cities").glob("*.cty"))}
    for n in list(maps):
        if like := [b for b, t in builtin.items() if similarity(maps[n], t) >= NEAR_COPY]:
            print(f"left out {n}: near copy of the built-in {', '.join(like)}")
            del maps[n]
    group = {n: n for n in maps}
    for a, b in combinations(sorted(maps), 2):
        if group[a] != group[b] and similarity(maps[a], maps[b]) >= NEAR_COPY:
            keep, drop = sorted((group[a], group[b]))
            group = {n: keep if g == drop else g for n, g in group.items()}
    rows = [f'  {json.dumps(n)}: {json.dumps({"sha256": hashlib.sha256(saves[n]).hexdigest(), "group": group[n]})}'
            for n in sorted(maps)]
    OUT.write_text("{\n" + ",\n".join(rows) + "\n}\n")
    print(f"wrote {len(maps)} cities in {len(set(group.values()))} groups to {OUT}")


if __name__ == "__main__":
    main()
