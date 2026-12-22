"""Load and validate rounds/<D>/round.json into fully specified worlds."""

import datetime as dt
import json
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from fbsim_live.ids import DefinitionError, check_definition
from fbsim_live.szone_cities import near_copies
from fbsim_live.worlds import KEY_FIELDS, WORLD_MODELS

SCHEMA_VERSION = 1
ROLES = ("primary", "spare")
SETTINGS_FIELDS = ("horizons", "n_continuations", "templates", "interventions", "report")
# quality_filter fields per simulator: field -> required.
QUALITY_FILTERS = {
    "micropolis": {"max_failed_continuations_share": True},
    "freeciv": {"max_failed_continuations_share": True, "min_alive_civs_at_snapshot": False},
}
QUALITY_CHECKS = {
    "max_failed_continuations_share": (
        lambda v: isinstance(v, int | float) and not isinstance(v, bool) and 0 <= v <= 1, "a number from 0 to 1"),
    "min_alive_civs_at_snapshot": (lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1,
                                   "an integer of at least 1"),
}
SELECTION_FIELDS = ("n_questions", "q_bands", "band_shares", "exclude", "conditional")
QUESTION_TYPES = ("binary", "numeric")
BANDED = ("freeciv",)  # simulators whose binary questions are drawn by q band
# FreeCiv's default bands (lo < q <= hi) and shares: the old draw's 750 mid-range, 300 tails and 50 mirrors.
DEFAULT_Q_BANDS = {"freeciv": {"tail": [0.0, 0.05], "mid1": [0.05, 0.23], "mid2": [0.23, 0.41], "mid3": [0.41, 0.59],
                               "mid4": [0.59, 0.77], "mid5": [0.77, 0.95], "mirror": [0.95, 1.0]}}
DEFAULT_BAND_SHARES = {"freeciv": {"tail": 300, "mid1": 150, "mid2": 150, "mid3": 150, "mid4": 150, "mid5": 150,
                                   "mirror": 50}}


class RoundConfigError(ValueError):
    """round.json is malformed or inconsistent."""


@dataclass(frozen=True)
class WorldEntry:
    """One world of the round, with defaults filled in."""

    order: int
    role: str
    world: Any  # a model from worlds.WORLD_MODELS
    settings: dict

    @property
    def max_resolution_turn(self) -> int:
        return self.world.snapshot_turn + max(self.settings["horizons"])


@dataclass(frozen=True)
class QBand:
    """Binary questions with lo < q <= hi."""

    name: str
    lo: float
    hi: float
    share: float


@dataclass(frozen=True)
class Selection:
    """round.json's selection block, with defaults filled in."""

    n_questions: dict[str, dict[str, int]]  # simulator -> {"binary": n, "numeric": n}
    q_bands: dict[str, tuple[QBand, ...]]  # banded simulators only, ordered by q
    q_le: float  # exclude binary questions with q <= q_le or q >= q_ge
    q_ge: float

    def as_json(self) -> dict:
        return {"n_questions": self.n_questions,
                "q_bands": {s: {b.name: [b.lo, b.hi] for b in bands} for s, bands in self.q_bands.items()},
                "band_shares": {s: {b.name: b.share for b in bands} for s, bands in self.q_bands.items()},
                "exclude": {"q_le": self.q_le, "q_ge": self.q_ge}, "conditional": {"natural": 0, "interventional": 0}}


@dataclass(frozen=True)
class RoundConfig:
    round: str
    worlds: list[WorldEntry]
    seed: int
    selection: Selection


def _date(value: Any, field: str) -> str:
    try:
        if not isinstance(value, str) or dt.date.fromisoformat(value).isoformat() != value:
            raise ValueError
    except ValueError:
        raise RoundConfigError(f"{field} must be a YYYY-MM-DD date, got {value!r}") from None
    return value


def _check_settings(settings: dict, where: str) -> None:
    h = settings["horizons"]
    if not isinstance(h, list) or not h or not all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in h):
        raise RoundConfigError(f"{where}: horizons must be a non-empty list of positive integers, got {h!r}")
    if len(set(h)) != len(h):
        raise RoundConfigError(f"{where}: horizons has duplicates: {h!r}")
    n = settings["n_continuations"]
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise RoundConfigError(f"{where}: n_continuations must be a positive integer, got {n!r}")
    t = settings["templates"]
    if t != "all" and not (isinstance(t, list) and t and all(isinstance(x, str) for x in t)):
        raise RoundConfigError(f"{where}: templates must be \"all\" or a list of template ids, got {t!r}")
    if not isinstance(settings["interventions"], list):
        raise RoundConfigError(f"{where}: interventions must be a list")
    if settings["interventions"]:
        raise RoundConfigError(f"{where}: interventions are not supported yet (base arm only): use []")
    if not isinstance(settings["report"], dict):
        raise RoundConfigError(f"{where}: report must be an object")


def _world_entry(i: int, entry: Any, defaults: dict) -> WorldEntry:
    where = f"worlds[{i}]"
    if not isinstance(entry, dict):
        raise RoundConfigError(f"{where}: must be an object")
    sim = entry.get("simulator")
    if sim not in WORLD_MODELS:
        raise RoundConfigError(f"{where}: simulator {sim!r} is not supported yet (supported: {sorted(WORLD_MODELS)})")
    if sim not in defaults:
        raise RoundConfigError(f"{where}: no defaults for simulator {sim!r}")
    role = entry.get("role")
    if role not in ROLES:
        raise RoundConfigError(f"{where}: role must be one of {ROLES}, got {role!r}")
    if "trunk_seed" in defaults[sim]:
        raise RoundConfigError(f"defaults.{sim}: trunk_seed must be given per world, not as a default")

    merged = {**defaults[sim], **{k: v for k, v in entry.items() if k not in ("simulator", "role")}}
    key_fields, allowed = KEY_FIELDS[sim], set(KEY_FIELDS[sim]) | set(SETTINGS_FIELDS)
    unknown = sorted(set(merged) - allowed)
    if unknown:
        raise RoundConfigError(f"{where} ({sim}): unknown fields {unknown}")
    missing = sorted(allowed - set(merged))
    if missing:
        raise RoundConfigError(f"{where} ({sim}): missing fields {missing} (in the world or in defaults.{sim})")

    try:
        world = WORLD_MODELS[sim](**{f: merged[f] for f in key_fields})
        check_definition(world.world_definition())
    except (ValueError, DefinitionError) as e:
        raise RoundConfigError(f"{where} ({sim}): {e}") from None
    settings = {f: merged[f] for f in SETTINGS_FIELDS}
    _check_settings(settings, where)
    if min(settings["horizons"]) < world.min_horizon:
        raise RoundConfigError(f"{where}: {sim} horizons must be at least {world.min_horizon}, got {settings['horizons']}")
    try:
        world.check_settings(settings)
    except ValueError as e:
        raise RoundConfigError(f"{where} ({sim}): {e}") from None
    return WorldEntry(order=i, role=role, world=world, settings=settings)


def _check_quality_filter(qf: Any, simulators: set[str]) -> None:
    if not isinstance(qf, dict):
        raise RoundConfigError("quality_filter must be an object of per-simulator objects")
    if unknown := sorted(set(qf) - set(QUALITY_FILTERS)):
        raise RoundConfigError(f"quality_filter: unknown simulators {unknown}")
    for sim in sorted(simulators | set(qf)):
        fields, section = QUALITY_FILTERS.get(sim, {}), qf.get(sim)
        if section is None:
            if any(fields.values()):
                raise RoundConfigError(f"quality_filter.{sim} is missing (needs {sorted(fields)})")
            continue
        if not isinstance(section, dict):
            raise RoundConfigError(f"quality_filter.{sim} must be an object")
        if unknown := sorted(set(section) - set(fields)):
            raise RoundConfigError(f"quality_filter.{sim}: unknown fields {unknown} (known: {sorted(fields)})")
        if missing := sorted(f for f, required in fields.items() if required and f not in section):
            raise RoundConfigError(f"quality_filter.{sim}: missing fields {missing}")
        for f, v in section.items():
            ok, what = QUALITY_CHECKS[f]
            if not ok(v):
                raise RoundConfigError(f"quality_filter.{sim}.{f} must be {what}, got {v!r}")


def _is_count(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _q_bands(sim: str, bands: Any, shares: Any) -> tuple[QBand, ...]:
    where = f"selection.q_bands.{sim}"
    if not isinstance(bands, dict) or not bands:
        raise RoundConfigError(f"{where} must be a non-empty object of name: [lo, hi]")
    if not isinstance(shares, dict) or set(shares) != set(bands):
        raise RoundConfigError(f"selection.band_shares.{sim} must give a share for exactly the bands {sorted(bands)}")
    out = []
    for name, r in bands.items():
        if not (isinstance(r, list) and len(r) == 2 and all(_is_number(x) for x in r) and 0 <= r[0] < r[1] <= 1):
            raise RoundConfigError(f"{where}.{name} must be [lo, hi] with 0 <= lo < hi <= 1, got {r!r}")
        if not (_is_number(shares[name]) and shares[name] >= 0):
            raise RoundConfigError(f"selection.band_shares.{sim}.{name} must be a number >= 0, got {shares[name]!r}")
        out.append(QBand(name, r[0], r[1], shares[name]))
    out.sort(key=lambda b: b.lo)
    if out[0].lo != 0 or out[-1].hi != 1 or any(a.hi != b.lo for a, b in pairwise(out)):
        raise RoundConfigError(f"{where} must cover 0 to 1 without gaps or overlaps (each band is lo < q <= hi)")
    if not sum(b.share for b in out) > 0:
        raise RoundConfigError(f"selection.band_shares.{sim}: the shares add up to 0")
    return tuple(out)


def parse_selection(sel: Any, simulators: set[str]) -> Selection:
    """Validate round.json's selection block for a round with worlds of these simulators."""
    if not isinstance(sel, dict):
        raise RoundConfigError("selection must be an object")
    if unknown := sorted(set(sel) - set(SELECTION_FIELDS)):
        raise RoundConfigError(f"selection: unknown fields {unknown} (known: {list(SELECTION_FIELDS)})")
    nq = sel.get("n_questions")
    if not isinstance(nq, dict) or set(nq) != simulators:
        raise RoundConfigError(f"selection.n_questions must have exactly the round's simulators {sorted(simulators)}")
    for sim, counts in nq.items():
        if not (isinstance(counts, dict) and set(counts) == set(QUESTION_TYPES) and all(map(_is_count, counts.values()))):
            raise RoundConfigError(f"selection.n_questions.{sim} must be {{\"binary\": n, \"numeric\": n}} with integers"
                                   f" n >= 0, got {counts!r}")
    bands_in, shares_in = sel.get("q_bands", {}), sel.get("band_shares", {})
    if not isinstance(bands_in, dict) or not isinstance(shares_in, dict):
        raise RoundConfigError("selection.q_bands and selection.band_shares must be objects of per-simulator objects")
    if unknown := sorted((set(bands_in) | set(shares_in)) - set(BANDED)):
        raise RoundConfigError(f"selection: q bands are only for {list(BANDED)}, not {unknown}")
    q_bands = {}
    for sim in sorted(simulators & set(BANDED)):
        if (sim in bands_in) != (sim in shares_in):
            raise RoundConfigError(f"selection: give both q_bands.{sim} and band_shares.{sim}, or neither (defaults)")
        q_bands[sim] = _q_bands(sim, bands_in.get(sim, DEFAULT_Q_BANDS[sim]), shares_in.get(sim, DEFAULT_BAND_SHARES[sim]))
    ex = sel.get("exclude")
    if not (isinstance(ex, dict) and set(ex) == {"q_le", "q_ge"} and all(map(_is_number, ex.values()))
            and 0 <= ex["q_le"] < ex["q_ge"] <= 1):
        raise RoundConfigError(f"selection.exclude must be {{\"q_le\": a, \"q_ge\": b}} with 0 <= a < b <= 1, got {ex!r}")
    cond = sel.get("conditional")
    if cond != {"natural": 0, "interventional": 0}:
        raise RoundConfigError(f"selection.conditional must be {{\"natural\": 0, \"interventional\": 0}}: no conditional"
                               f" questions yet, got {cond!r}")
    return Selection(n_questions=nq, q_bands=q_bands, q_le=ex["q_le"], q_ge=ex["q_ge"])


def parse_round_config(raw: Any, round_label: str) -> RoundConfig:
    """Validate a parsed round.json for round D = round_label."""
    if not isinstance(raw, dict):
        raise RoundConfigError("round.json must be a JSON object")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise RoundConfigError(f"schema_version must be {SCHEMA_VERSION}, got {raw.get('schema_version')!r}")
    if _date(raw.get("round"), "round") != round_label:
        raise RoundConfigError(f"round is {raw.get('round')!r} but the file is under rounds/{round_label}/")
    _date(raw.get("forecast_due_date"), "forecast_due_date")
    if not isinstance(raw.get("seed"), int) or isinstance(raw.get("seed"), bool):
        raise RoundConfigError("seed (for the question draw) must be an integer")
    defaults = raw.get("defaults")
    if not isinstance(defaults, dict) or not all(isinstance(v, dict) for v in defaults.values()):
        raise RoundConfigError("defaults must be an object of per-simulator objects")
    worlds = raw.get("worlds")
    if not isinstance(worlds, list) or not worlds:
        raise RoundConfigError("worlds must be a non-empty list")

    entries = [_world_entry(i, w, defaults) for i, w in enumerate(worlds)]
    if not any(e.role == "primary" for e in entries):
        raise RoundConfigError("the round has no primary world")
    if copies := near_copies(e.world.city for e in entries if e.world.simulator == "micropolis"):
        raise RoundConfigError("a round may hold only one city of a group of near copies, spares included: "
                               + "; ".join(", ".join(g) for g in copies))
    simulators = {e.world.simulator for e in entries}
    _check_quality_filter(raw.get("quality_filter", {}), simulators)
    if "selection" not in raw:
        raise RoundConfigError("selection is missing: the rules for drawing the round's questions")
    selection = parse_selection(raw["selection"], simulators)
    return RoundConfig(round=round_label, worlds=entries, seed=raw["seed"], selection=selection)


def _parse_json(data: bytes) -> Any:
    try:
        return json.loads(data)
    except json.JSONDecodeError as e:
        raise RoundConfigError(f"round.json is not valid JSON: {e}") from None


def load_round_config(data: bytes, round_label: str) -> RoundConfig:
    return parse_round_config(_parse_json(data), round_label)


def round_label_of(data: bytes) -> str:
    """The round label D written in a round.json."""
    raw = _parse_json(data)
    if not isinstance(raw, dict):
        raise RoundConfigError("round.json must be a JSON object")
    return _date(raw.get("round"), "round")
