"""What puts numeric questions' losses on one scale, and the value a missing numeric forecast is replaced with."""

import gzip
import json
import statistics
from collections.abc import Callable

from fbsim_live.jobs.list_worlds import bank_path
from fbsim_live.storage import Storage

# Micropolis: a metric's mean over the city's turns up to the snapshot, but at least this.
MICROPOLIS_FLOORS = {
    "cityPop": 10_000, "trafficAverage": 10, "pollutionAverage": 40, "crimeAverage": 40, "landValueAverage": 40,
}
# FreeCiv: one constant per metric, the median 5%-95% range of its value over many games' continuations (snapshot
# turn 60, turns 90 to 210), rounded to one significant figure.
FREECIV_SCALES = {"cities": 30, "score": 70, "techs": 9, "gold": 1000}


class ScaleError(RuntimeError):
    """A world's bank folder does not hold what a scale needs."""


def numeric_basis(storage: Storage, source: str, wid: str) -> Callable[[dict], tuple[float, float]]:
    """A function from one of the world's numeric questions to (scale, value at the snapshot)."""
    path = bank_path(wid, {"micropolis": "aux/trunk_log.jsonl.gz", "freeciv": "aux/snapshot.json"}[source])
    got = storage.read(path)
    if got is None:
        raise ScaleError(f"{path} is missing")
    if source == "micropolis":
        rows = [json.loads(line) for line in gzip.decompress(got[0]).splitlines()]

        def micropolis(q: dict) -> tuple[float, float]:
            metric = q["template_family"]
            if len(rows) != q["snapshot_turn"] + 1:
                raise ScaleError(f"{path} has {len(rows)} turns, not 0 to {q['snapshot_turn']}")
            return max(statistics.fmean(r[metric] for r in rows), MICROPOLIS_FLOORS[metric]), rows[-1][metric]

        return micropolis
    state = json.loads(got[0])

    def freeciv(q: dict) -> tuple[float, float]:
        from fbsim_live.jobs.gen_freeciv import civ_name

        metric, civ = q["params"]["metric"], q["params"]["civ"]
        (p,) = [p for p in state["alive"] if state["alive"][p] and civ_name(state, p) == civ]
        value = state[metric][p]
        return FREECIV_SCALES[metric], len(value) if metric == "techs" else value

    return freeciv
