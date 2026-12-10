"""Load and validate rounds/<D>/round.json into fully specified worlds."""

import datetime as dt
import json
from dataclasses import dataclass
from typing import Any

from fbsim_live.ids import DefinitionError, check_definition
from fbsim_live.worlds import KEY_FIELDS, WORLD_MODELS

SCHEMA_VERSION = 1
ROLES = ("primary", "spare")
SETTINGS_FIELDS = ("horizons", "n_continuations", "templates", "interventions", "report")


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
class RoundConfig:
    round: str
    worlds: list[WorldEntry]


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
    return WorldEntry(order=i, role=role, world=world, settings=settings)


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
    return RoundConfig(round=round_label, worlds=entries)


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
