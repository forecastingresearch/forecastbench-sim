"""Golden runs: a fixed small world per simulator through the real engine, against stored hashes (tests, deploy).

    python -m fbsim_live.golden micropolis
"""

import gzip
import hashlib
import sys
from types import SimpleNamespace

from fbsim_live.worlds import FreecivWorld, MicropolisWorld

MICROPOLIS_WORLD = {
    "world_id": "w_golden", "source": "micropolis", "snapshot_turn": 1200,
    "key": MicropolisWorld(city="kobe", disasters=True, game_level=1, trunk_seed=1918374651,
                           snapshot_turn=1200).world_definition(),
    "settings": {"horizons": [48, 96], "n_continuations": 5, "templates": "all", "interventions": [], "report": {}},
}

FREECIV_WORLD = {
    "world_id": "w_golden", "source": "freeciv", "snapshot_turn": 50,
    "key": FreecivWorld(n_players=3, barbarians=False, trunk_seed=1918374651, snapshot_turn=50).world_definition(),
    "settings": {"horizons": [20], "n_continuations": 2, "templates": "all", "interventions": [], "report": {}},
}
# Their trunks' histories are public (in this repository's hashes and any run of this module): no round may use them.
WORLDS = {"micropolis": MICROPOLIS_WORLD, "freeciv": FREECIV_WORLD}
# The FreeCiv outputs that do not hold wall-clock times (the savegames and the serializer data do).
FREECIV_HASHED = ("world_report.json", "aux/snapshot.json", "aux/trunk_sgtables.json.gz",
                  "aux/continuations/0000.jsonl.gz", "arms.jsonl", "questions.jsonl", "resolutions.jsonl")

# sha256 of each output (gzipped files hashed after decompression, so the zlib build does not matter).
GOLDEN = {
    "micropolis": {
        "arms.jsonl": "c31853fd0c8d98e9a6022acd174c7342f4e7625de24f921bfcd9f1c9e5bb790b",
        "aux/continuation_series.jsonl.gz": "4e5ccbc24c136cfae7437f0a83a205b56912a53e2dbacb7dd54c110d90a81077",
        "aux/trunk_events.jsonl.gz": "6faf58f643404856bb7446df948b422cb96ef148b1c433e882a1fb36a0aff439",
        "aux/trunk_log.jsonl.gz": "5b316692321ac094d25e9efe76e3e803254e9213724841eaa8fbd5ebbbe78b71",
        "questions.jsonl": "b3c0e8dbed5fe2367f38743bad59be04b299989822162a237a126b07c2a4b366",
        "resolutions.jsonl": "97ed2c6cfb1353aaa411fa801c7e50cf68e18ef1f1c1cb804a7c1da597f6dfab",
        "world_report.json": "fe509df91fc47d370b77d9cf9e1137ea8fc619ea58dfb6f36f7c207c3515b3c8",
    },
    "freeciv": {
        "arms.jsonl": "589d07c90844174d997cba49989d6fcff8ddcdb40aea08bd194d62ceb0367a97",
        "aux/continuations/0000.jsonl.gz": "05e9d7cc6fb34bc33af828ee2e9419cea541cd1d4495cedc7744461eba9ab765",
        "aux/snapshot.json": "86f18c28deb2c3a62a640c76dd3e7493251d2fda957c7218c35a370858eea167",
        "aux/trunk_sgtables.json.gz": "444f95c62d4008d6424d04b7711f4b24616ab8d6012bab84dad6730ebe6646cd",
        "questions.jsonl": "b62da1d026103b5880f53c690a0c2e89f6a0a891cec57e04ce3e32683488116e",
        "resolutions.jsonl": "068032f1009b10034c5755c255d544982b996bffa9f31868584da7a60f0ccec3",
        "world_report.json": "1b52e45c6cb5347617e696b2aaf17e31a731f8886a8d82a29b29800d73c4b47f",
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


def run_freeciv() -> dict[str, str]:
    """Needs the fbs-freeciv image's web stack (python -m fbsim_live.golden freeciv under its entrypoint)."""
    import gzip as gz
    import json
    import tempfile
    from pathlib import Path

    from fbsim_live.jobs.gen_freeciv import (
        build_batch,
        build_resolution,
        build_trunk,
        task_deadline,
    )

    w = FREECIV_WORLD
    with tempfile.TemporaryDirectory() as tmp:
        files, fields = build_trunk(w, {}, Path(tmp), bytes(32), task_deadline(3600))
        if fields["status"] != "done":
            raise AssertionError(f"golden trunk not done: {fields}")
        ruleset = json.loads(gz.decompress(files["aux/ruleset.json.gz"]))
        batch = build_batch(w, files["aux/trunk_saves.tar"], ruleset, range(2), 2, Path(tmp), bytes(32),
                            task_deadline(3600))
    rows = [json.loads(x) for x in gz.decompress(batch).splitlines()]
    bank, fields = build_resolution(w, json.loads(files["aux/snapshot.json"]), rows, bytes(32), {})
    if fields["status"] != "done" or fields["n_failed"]:
        raise AssertionError(f"golden world not done: {fields}; {[r.get('reason') for r in rows]}")
    out = {**files, "aux/continuations/0000.jsonl.gz": batch, **bank}
    return _digests({k: out[k] for k in FREECIV_HASHED})


RUNS = {"micropolis": run_micropolis, "freeciv": run_freeciv}


def golden_trunk_error(definition: dict) -> str | None:
    """Why a trunk or world definition may not be used because it is on a golden world's trunk, or None."""
    for name, w in WORLDS.items():
        trunk = {k: v for k, v in w["key"].items() if k not in ("kind", "version", "snapshot_turn")}
        if all(k in definition and definition[k] == v for k, v in trunk.items()):
            return f"trunk {trunk} is the {name} golden world's (fbsim_live/golden.py), whose history is public"
    return None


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
