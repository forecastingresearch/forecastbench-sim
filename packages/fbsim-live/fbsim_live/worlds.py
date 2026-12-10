"""Typed world models: the only place world and trunk definitions are built."""

from dataclasses import dataclass
from typing import Any, ClassVar

DEFINITION_VERSION = 1

# Mirrors BUILTIN_CITIES in worlds/micropolis/MicropolisCore/apps/micropolis/cli/run_sim.js.
MICROPOLIS_CITIES = frozenset({
    "about", "badnews", "bluebird", "bruce", "deadwood", "finnigan", "freds", "haight", "happisle",
    "joffburg", "kamakura", "kobe", "kowloon", "kyoto", "linecity", "med_isle", "ndulls", "neatmap",
    "radial", "scenario_bern", "scenario_boston", "scenario_detroit", "scenario_dullsville",
    "scenario_hamburg", "scenario_rio_de_janeiro", "scenario_san_francisco", "scenario_tokyo", "senri",
    "southpac", "splats", "wetcity", "yokohama",
})
MICROPOLIS_GAME_LEVELS = (0, 1, 2)  # in the ids, but run_sim.js cannot set it yet (README, "Open point")
MICROPOLIS_MAX_SEED = 2**31 - 1


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class MicropolisWorld:
    """A Micropolis trunk plus its snapshot turn."""

    simulator: ClassVar[str] = "micropolis"
    time_unit: ClassVar[str] = "turn"
    trunk_fields: ClassVar[tuple[str, ...]] = ("city", "disasters", "game_level", "trunk_seed")

    city: str
    disasters: bool
    game_level: int
    trunk_seed: int
    snapshot_turn: int

    def __post_init__(self) -> None:
        if self.city not in MICROPOLIS_CITIES:
            raise ValueError(f"unknown Micropolis city {self.city!r}")
        if not isinstance(self.disasters, bool):
            raise ValueError(f"disasters must be true or false, got {self.disasters!r}")
        if self.game_level not in MICROPOLIS_GAME_LEVELS or not _is_int(self.game_level):
            raise ValueError(f"game_level must be one of {MICROPOLIS_GAME_LEVELS}, got {self.game_level!r}")
        if not _is_int(self.trunk_seed) or not 0 <= self.trunk_seed <= MICROPOLIS_MAX_SEED:
            raise ValueError(f"trunk_seed must be an integer in 0..{MICROPOLIS_MAX_SEED}, got {self.trunk_seed!r}")
        if not _is_int(self.snapshot_turn) or self.snapshot_turn <= 0:
            raise ValueError(f"snapshot_turn must be a positive integer, got {self.snapshot_turn!r}")

    def trunk_definition(self) -> dict:
        return {"kind": "trunk", "version": DEFINITION_VERSION, "simulator": self.simulator,
                **{f: getattr(self, f) for f in self.trunk_fields}}

    def world_definition(self) -> dict:
        return {**self.trunk_definition(), "kind": "world", "snapshot_turn": self.snapshot_turn}


WORLD_MODELS = {m.simulator: m for m in (MicropolisWorld,)}
KEY_FIELDS = {sim: (*m.trunk_fields, "snapshot_turn") for sim, m in WORLD_MODELS.items()}
