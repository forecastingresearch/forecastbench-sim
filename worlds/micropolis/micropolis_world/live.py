"""Engine side of the live benchmark's gen-micropolis: one world's trunk and continuations, per continuation."""

import json
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import module_globals as g
from .binary_questions import (
    RunIndex,
    check_structural_constraints,
    messages_from_events,
    resolve_all,
)
from .city_sim import city_name_of, turn_of
from .ground_truth import PRODUCER, StreamError, _strip


class StructuralViolation(RuntimeError):
    """A question the city's map makes impossible resolved Yes: the resolver is wrong, so the world fails."""


@dataclass
class WorldRun:
    """A trunk and its continuations, in seed-list order; a failed continuation holds None everywhere."""

    trunk_log: list[dict]
    trunk_events: list[dict]
    game_level: int | None = None
    seeds: list[int] = field(default_factory=list)
    answers: dict[int, list[dict[str, bool]]] = field(default_factory=dict)  # horizon -> per continuation
    values: dict[int, dict[str, list]] = field(default_factory=dict)  # horizon -> metric -> per continuation
    series: list[dict[str, list] | None] = field(default_factory=list)  # per continuation: metric -> turns S+1..S+H
    failed: dict[int, str] = field(default_factory=dict)  # continuation index -> why it has no outcome


def producer_command(city: str, trunk_seed: int, disasters: bool, game_level: int, snapshot_turn: int,
                     horizon: int, seed_file: Path) -> list[str]:
    """run_continuations.js for a seed list; rows S+1..S+H are the window (S, S+H] (see ground_truth)."""
    return [*PRODUCER, "--city", city, "--seed", str(trunk_seed), "--game-level", str(game_level),
            "--branch-at", str(snapshot_turn + 1), "--horizon", str(horizon),
            "--branch-seed-file", str(seed_file), "--disasters" if disasters else "--no-disasters"]


def consume(lines: Iterable[bytes | str], city: str, disasters: bool, game_level: int, snapshot_turn: int,
            horizons: Sequence[int], seeds: Sequence[int], series_metrics: Sequence[str]) -> WorldRun:
    """Tally one producer's stream: every continuation's answers, metric values and per-turn series."""
    city = city_name_of(city)  # as the producer's header names it
    S, H = snapshot_turn, max(horizons)
    run: WorldRun | None = None
    header: dict | None = None
    trunk: RunIndex | None = None
    rows: list[dict] = []
    events: list[dict] = []
    trunk_rows: list[dict] = []
    trunk_events: list[dict] = []
    for raw in lines:
        rec = json.loads(raw)
        kind = rec["kind"]
        if kind == "stats":
            (trunk_rows if rec["seed"] is None else rows).append(_strip(rec))
        elif kind == "event":
            (trunk_events if rec["seed"] is None else events).append(_strip(rec))
        elif kind == "header":
            want = {"city": city, "disasters": disasters, "branchAt": S + 1, "trunkOutput": True,
                    "gameLevel": game_level, "nSeeds": len(seeds)}
            for k, v in want.items():
                if rec.get(k) != v:
                    raise StreamError(f"header {k}={rec.get(k)!r}, expected {v!r}")
            if rec["horizon"] < H:
                raise StreamError(f"producer horizon {rec['horizon']} < {H}")
            header = rec
        elif kind == "begin":
            if header is None:
                raise StreamError("run begins before the header")
            if rec["seed"] is None:
                trunk_rows, trunk_events = [], []
            else:
                if trunk is None:
                    raise StreamError("continuation before the trunk finished")
                rows, events = [], []
        elif kind == "end":
            if rec["seed"] is None:
                _check_turns(trunk_rows, 0, S, f"{city} trunk")
                trunk = RunIndex(trunk_rows, messages_from_events(trunk_events, f"{city} trunk"))
                run = WorldRun(trunk_log=trunk_rows, trunk_events=trunk_events, game_level=game_level,
                               answers={h: [] for h in horizons},
                               values={h: {m: [] for m in g.METRICS} for h in horizons})
                continue
            assert run is not None and trunk is not None
            i, seed, k = rec["index"], rec["seed"], len(run.seeds)
            if k >= len(seeds):
                raise StreamError(f"continuation {i} is one more than the {len(seeds)} seeds")
            if i != k or seed != seeds[k]:
                raise StreamError(f"continuation {i} has seed {seed}, expected #{k} = {seeds[k]}")
            try:
                answers, values, series = _tally(trunk, rows, events, city, S, header["horizon"], horizons,
                                                 series_metrics, f"{city} continuation {i}")
            except (StreamError, ValueError, KeyError, IndexError, TypeError) as e:
                run.failed[i] = f"{type(e).__name__}: {e}"
                answers = dict.fromkeys(horizons)
                values = {h: dict.fromkeys(g.METRICS) for h in horizons}
                series = None
            for h in horizons:
                run.answers[h].append(answers[h])
                for m in g.METRICS:
                    run.values[h][m].append(values[h][m])
            run.series.append(series)
            run.seeds.append(seed)
        else:
            raise StreamError(f"unknown line kind {kind!r}")
    if run is None:
        raise StreamError("stream ended before the trunk finished")
    if run.seeds != list(seeds):
        raise StreamError(f"stream ended after {len(run.seeds)} of {len(seeds)} continuations")
    return run


def _tally(trunk: RunIndex, rows: list[dict], events: list[dict], city: str, S: int, horizon: int,
           horizons: Sequence[int], series_metrics: Sequence[str], what: str) -> tuple[dict, dict, dict]:
    """One continuation's answers and metric values per horizon, and its series; raises if any is missing."""
    _check_turns(rows, S + 1, S + horizon, what)
    full = RunIndex(trunk.log_data + rows, trunk.msgs + messages_from_events(events, what))
    answers, values = {}, {}
    for h in horizons:
        answers[h] = resolve_all(full, S, S + h)
        try:
            check_structural_constraints(city, answers[h])
        except ValueError as e:
            raise StructuralViolation(f"{what}, horizon {h}: {e}") from None
        state = full.state_at(S + h)
        values[h] = {m: state[m] for m in g.METRICS}
        if any(v is None for v in (*answers[h].values(), *values[h].values())):
            raise ValueError(f"{what}: an outcome at horizon {h} is null")
    series = {m: [r[m] for r in rows[:max(horizons)]] for m in series_metrics}
    return answers, values, series


def _check_turns(rows: list[dict], first: int, last: int, what: str) -> None:
    turns = [turn_of(r) for r in rows]
    if turns != list(range(first, last + 1)):
        raise StreamError(f"{what}: expected turns {first}..{last}, got {len(turns)} rows")


def run_shard(city: str, trunk_seed: int, disasters: bool, game_level: int, snapshot_turn: int,
              horizons: Sequence[int], seeds: Sequence[int], series_metrics: Sequence[str]) -> WorldRun:
    """One producer over `seeds`, tallied as it streams."""
    with tempfile.TemporaryDirectory(prefix="fbs-micropolis-") as tmp:
        seed_file = Path(tmp) / "seeds.txt"
        seed_file.write_text("".join(f"{s}\n" for s in seeds))
        cmd = producer_command(city, trunk_seed, disasters, game_level, snapshot_turn, max(horizons), seed_file)
        with open(Path(tmp) / "stderr.txt", "w+b") as err:
            proc = subprocess.Popen(cmd, cwd=g.engine_app_path(continuations=True), stdout=subprocess.PIPE, stderr=err)
            assert proc.stdout is not None
            error: Exception | None = None
            try:
                result = consume(proc.stdout, city, disasters, game_level, snapshot_turn, horizons, seeds,
                                 series_metrics)
            except Exception as e:  # noqa: BLE001  (reported below with the producer's exit code and stderr)
                error = e
            finally:
                proc.stdout.close()
                code = proc.wait()
            if isinstance(error, StructuralViolation):
                raise error
            if code != 0 or error is not None:
                err.seek(0)
                what = "" if error is None else f"{type(error).__name__}: {error}; "
                raise RuntimeError(f"{' '.join(cmd)}: {what}exit code {code}, stderr:\n"
                                   f"{err.read().decode(errors='replace')[-2000:]}") from error
    return result


def run_world(city: str, trunk_seed: int, disasters: bool, game_level: int, snapshot_turn: int,
              horizons: Sequence[int], seeds: Sequence[int], series_metrics: Sequence[str],
              workers: int = 1) -> WorldRun:
    """Every continuation of one world, sharded over `workers` producers, merged in seed-list order.

    `city`: a builtin city, or an absolute path ending in .cty.
    """
    workers = max(1, min(workers, len(seeds)))
    size, extra = divmod(len(seeds), workers)
    chunks, lo = [], 0
    for k in range(workers):
        hi = lo + size + (k < extra)
        chunks.append(list(seeds[lo:hi]))
        lo = hi
    args = [(city, trunk_seed, disasters, game_level, snapshot_turn, list(horizons), c, list(series_metrics))
            for c in chunks]
    if workers == 1:
        shards = [run_shard(*args[0])]
    else:
        with ProcessPoolExecutor(workers) as ex:
            shards = list(ex.map(run_shard, *zip(*args)))
    merged = shards[0]
    for s in shards[1:]:
        if s.trunk_log != merged.trunk_log:
            raise StreamError(f"{city}: shards disagree on the trunk")
        merged.seeds += s.seeds
        merged.failed |= {k + len(merged.seeds) - len(s.seeds): v for k, v in s.failed.items()}
        merged.series += s.series
        for h in horizons:
            merged.answers[h] += s.answers[h]
            for m in g.METRICS:
                merged.values[h][m] += s.values[h][m]
    return merged

