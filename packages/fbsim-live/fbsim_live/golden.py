"""Golden runs: a fixed small world per simulator through the real engine, against stored hashes (tests, deploy).

    python -m fbsim_live.golden micropolis
"""

import gzip
import hashlib
import sys
from types import SimpleNamespace

from fbsim_live.worlds import MicropolisWorld

MICROPOLIS_WORLD = {
    "world_id": "w_golden", "source": "micropolis", "snapshot_turn": 1200,
    "key": MicropolisWorld(city="kobe", disasters=True, game_level=1, trunk_seed=1918374651,
                           snapshot_turn=1200).world_definition(),
    "settings": {"horizons": [48, 96], "n_continuations": 5, "templates": "all", "interventions": [], "report": {}},
}

# sha256 of each output (gzipped files hashed after decompression, so the zlib build does not matter).
GOLDEN = {
    "micropolis": {
        "arms.jsonl": "c31853fd0c8d98e9a6022acd174c7342f4e7625de24f921bfcd9f1c9e5bb790b",
        "aux/continuation_series.jsonl.gz": "4e5ccbc24c136cfae7437f0a83a205b56912a53e2dbacb7dd54c110d90a81077",
        "aux/trunk_events.jsonl.gz": "6faf58f643404856bb7446df948b422cb96ef148b1c433e882a1fb36a0aff439",
        "aux/trunk_log.jsonl.gz": "5b316692321ac094d25e9efe76e3e803254e9213724841eaa8fbd5ebbbe78b71",
        "questions.jsonl": "6124f5519cc74176f0754e6c37c44068b5d4684d6bebf9c26ad3d07f5268726b",
        "resolutions.jsonl": "97ed2c6cfb1353aaa411fa801c7e50cf68e18ef1f1c1cb804a7c1da597f6dfab",
        "world_report.json": "fb1bced9271e3ca81a805af18e4296e030e1e98b8eecebbe40d18652f7692cf8",
    },
}


def _digests(files: dict[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(gzip.decompress(data) if name.endswith(".gz") else data).hexdigest()
            for name, data in sorted(files.items())}


def run_micropolis() -> dict[str, str]:
    from fbsim_live.jobs.gen_micropolis import build_world

    files, fields = build_world(SimpleNamespace(key=bytes(32)), MICROPOLIS_WORLD, workers=1, quality={})
    if fields["status"] != "done":
        raise AssertionError(f"golden world not done: {fields}")
    return _digests(files)


RUNS = {"micropolis": run_micropolis}


def check(simulator: str) -> None:
    """Raise AssertionError listing every output whose hash differs from GOLDEN."""
    got, want = RUNS[simulator](), GOLDEN[simulator]
    if got != want:
        lines = [f"  {k}: {want.get(k)} -> {got.get(k)}" for k in sorted(set(got) | set(want)) if got.get(k) != want.get(k)]
        raise AssertionError(f"{simulator} golden run differs (new hashes after the arrow):\n" + "\n".join(lines))


if __name__ == "__main__":
    for name in sys.argv[1:] or list(RUNS):
        check(name)
        print(f"{name}: golden run matches")
