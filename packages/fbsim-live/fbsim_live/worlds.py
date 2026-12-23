"""Typed world models: the only place world and trunk definitions are built."""

from dataclasses import dataclass
from typing import Any, ClassVar

from fbsim_live.szone_cities import szone_cities

DEFINITION_VERSION = 1

# Mirrors BUILTIN_CITIES in worlds/micropolis/MicropolisCore/apps/micropolis/cli/run_sim.js.
MICROPOLIS_CITIES = frozenset({
    "about", "badnews", "bluebird", "bruce", "deadwood", "finnigan", "freds", "haight", "happisle",
    "joffburg", "kamakura", "kobe", "kowloon", "kyoto", "linecity", "med_isle", "ndulls", "neatmap",
    "radial", "scenario_bern", "scenario_boston", "scenario_detroit", "scenario_dullsville",
    "scenario_hamburg", "scenario_rio_de_janeiro", "scenario_san_francisco", "scenario_tokyo", "senri",
    "southpac", "splats", "wetcity", "yokohama",
})
MICROPOLIS_GAME_LEVELS = (0, 1, 2)  # easy, medium, hard: the engine's --game-level
MICROPOLIS_MAX_SEED = 2**31 - 1
MICROPOLIS_MIN_SNAPSHOT = 48  # one year: A24 compares with the yearly checkpoints up to the snapshot
FREECIV_MAX_SEED = 2**31 - 1  # the server's mapseed and gameseed maximum (`explain gameseed`)
FREECIV_MAX_PLAYERS = 8
FREECIV_MIN_SNAPSHOT = 50  # the serializer behind the report needs 50 turns
# gen-freeciv-resolve's template families (template id freeciv.<family>).
FREECIV_TEMPLATES = ("score", "cities", "techs", "gold", "alive", "cities_at_least", "cities_fewer", "techs_at_least",
                     "score_at_least", "knows_tech", "government", "war", "alliance", "wonder")
MIN_TRUNK_SEED = 10**6  # small seeds are guessable and look like ordinary numbers in reports
# gen-micropolis's templates: binary questions A1-A25 and the numeric metrics (totalFunds only without censor_funds;
# check_settings refuses it for now, as it has no scale).
MICROPOLIS_BINARY_TEMPLATES = tuple(f"A{i}" for i in range(1, 26))
MICROPOLIS_NUMERIC_TEMPLATES = ("cityPop", "totalFunds", "trafficAverage", "pollutionAverage", "crimeAverage",
                                "landValueAverage")
MICROPOLIS_REPORT_DEFAULTS = {"variant": "default", "history_freq": 24, "history_length": -1, "census": True,
                              "censor_funds": True, "effectiveness": False}


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class MicropolisWorld:
    """A Micropolis trunk plus its snapshot turn."""

    simulator: ClassVar[str] = "micropolis"
    time_unit: ClassVar[str] = "turn"
    trunk_fields: ClassVar[tuple[str, ...]] = ("city", "disasters", "game_level", "trunk_seed")
    min_horizon: ClassVar[int] = 48  # one year: yearly questions need a checkpoint in every window

    city: str  # a built-in city, or "szone/<name>" (szone_cities.json)
    disasters: bool
    game_level: int
    trunk_seed: int
    snapshot_turn: int

    def __post_init__(self) -> None:
        if not isinstance(self.city, str) or self.city not in MICROPOLIS_CITIES | szone_cities().keys():
            raise ValueError(f"unknown Micropolis city {self.city!r}")
        if not isinstance(self.disasters, bool):
            raise ValueError(f"disasters must be true or false, got {self.disasters!r}")
        if self.game_level not in MICROPOLIS_GAME_LEVELS or not _is_int(self.game_level):
            raise ValueError(f"game_level must be one of {MICROPOLIS_GAME_LEVELS}, got {self.game_level!r}")
        if not _is_int(self.trunk_seed) or not MIN_TRUNK_SEED <= self.trunk_seed <= MICROPOLIS_MAX_SEED:
            raise ValueError(f"trunk_seed must be an integer in {MIN_TRUNK_SEED}..{MICROPOLIS_MAX_SEED},"
                             f" got {self.trunk_seed!r}")
        if not _is_int(self.snapshot_turn) or self.snapshot_turn < MICROPOLIS_MIN_SNAPSHOT:
            raise ValueError(f"snapshot_turn must be an integer of at least {MICROPOLIS_MIN_SNAPSHOT},"
                             f" got {self.snapshot_turn!r}")

    def trunk_definition(self) -> dict:
        return {"kind": "trunk", "version": DEFINITION_VERSION, "simulator": self.simulator,
                **{f: getattr(self, f) for f in self.trunk_fields}}

    def world_definition(self) -> dict:
        return {**self.trunk_definition(), "kind": "world", "snapshot_turn": self.snapshot_turn}

    @staticmethod
    def check_settings(settings: dict) -> None:
        """Raise ValueError on report options or template ids gen-micropolis does not know."""
        report = settings["report"]
        if unknown := sorted(set(report) - set(MICROPOLIS_REPORT_DEFAULTS)):
            raise ValueError(f"report: unknown keys {unknown} (known: {sorted(MICROPOLIS_REPORT_DEFAULTS)})")
        r = {**MICROPOLIS_REPORT_DEFAULTS, **report}
        if r["variant"] != "default":
            raise ValueError(f"report.variant {r['variant']!r}: only \"default\" exists")
        if not _is_int(r["history_freq"]) or r["history_freq"] <= 0:
            raise ValueError(f"report.history_freq must be a positive integer, got {r['history_freq']!r}")
        if not _is_int(r["history_length"]) or not (r["history_length"] == -1 or r["history_length"] > 0):
            raise ValueError(f"report.history_length must be -1 (all) or a positive integer, got {r['history_length']!r}")
        if bad := [k for k in ("census", "censor_funds", "effectiveness") if not isinstance(r[k], bool)]:
            raise ValueError(f"report.{bad[0]} must be true or false, got {r[bad[0]]!r}")
        if settings["templates"] != "all":
            known = {f"micropolis.{t}" for t in MICROPOLIS_BINARY_TEMPLATES + MICROPOLIS_NUMERIC_TEMPLATES
                     if not (r["censor_funds"] and t == "totalFunds")}
            if unknown := sorted(set(settings["templates"]) - known):
                note = " (totalFunds is not asked with report.censor_funds)" if "micropolis.totalFunds" in unknown else ""
                raise ValueError(f"templates: unknown template ids {unknown}{note}")
        asks_funds = settings["templates"] == "all" or "micropolis.totalFunds" in settings["templates"]
        if asks_funds and not r["censor_funds"]:
            raise ValueError("report.censor_funds false asks totalFunds, which has no scale to score it with"
                             " (scales.py): list the templates without it")


@dataclass(frozen=True)
class FreecivWorld:
    """A FreeCiv trunk (all-AI game, classic ruleset, hard AI, default map) plus its snapshot turn."""

    simulator: ClassVar[str] = "freeciv"
    time_unit: ClassVar[str] = "turn"
    trunk_fields: ClassVar[tuple[str, ...]] = ("n_players", "barbarians", "trunk_seed")
    min_horizon: ClassVar[int] = 20  # continuations from one snapshot stayed identical for about 10 turns

    n_players: int
    barbarians: bool  # false: none for the whole game; true: the server's default (raids from about turn 60)
    trunk_seed: int  # mapseed and gameseed
    snapshot_turn: int

    def __post_init__(self) -> None:
        if not _is_int(self.n_players) or not 1 <= self.n_players <= FREECIV_MAX_PLAYERS:
            raise ValueError(f"n_players must be an integer in 1..{FREECIV_MAX_PLAYERS}, got {self.n_players!r}")
        if not isinstance(self.barbarians, bool):
            raise ValueError(f"barbarians must be true or false, got {self.barbarians!r}")
        if not _is_int(self.trunk_seed) or not MIN_TRUNK_SEED <= self.trunk_seed <= FREECIV_MAX_SEED:
            raise ValueError(f"trunk_seed must be an integer in {MIN_TRUNK_SEED}..{FREECIV_MAX_SEED},"
                             f" got {self.trunk_seed!r}")
        if not _is_int(self.snapshot_turn) or self.snapshot_turn < FREECIV_MIN_SNAPSHOT:
            raise ValueError(f"snapshot_turn must be an integer of at least {FREECIV_MIN_SNAPSHOT},"
                             f" got {self.snapshot_turn!r}")

    trunk_definition = MicropolisWorld.trunk_definition
    world_definition = MicropolisWorld.world_definition

    @staticmethod
    def check_settings(settings: dict) -> None:
        """Raise ValueError on report options or template ids gen-freeciv does not know."""
        if settings["report"]:
            raise ValueError(f"report: FreeCiv has no report options yet, got {settings['report']}")
        known = {f"freeciv.{t}" for t in FREECIV_TEMPLATES}
        if settings["templates"] != "all" and (unknown := sorted(set(settings["templates"]) - known)):
            raise ValueError(f"templates: unknown template ids {unknown}")


WORLD_MODELS = {m.simulator: m for m in (MicropolisWorld, FreecivWorld)}
KEY_FIELDS = {sim: (*m.trunk_fields, "snapshot_turn") for sim, m in WORLD_MODELS.items()}

# The question set's "sources" block: what forecasters read about each simulator.
SOURCES = {
    "micropolis": {
        "source_intro": (
            "Micropolis is the open-source release of the SimCity Classic city simulator. Each world is one city run"
            " by the simulator's engine. From the current turn on the city develops on its own: nobody builds,"
            " demolishes or changes settings, and disasters happen at random if the report says they are enabled."
            " Transport, police and fire funding is fixed at 100% throughout, independent of the treasury:"
            " infrastructure never decays and service effectiveness never falls."
            " A turn is one step of the engine's clock, and 48 turns make one game year. The world report describes"
            " the city at the end of the current turn and its history up to it. Each question asks about the city"
            " at or before its resolution turn. City classifications, in increasing order: Village (under 2,000 people), Town"
            " (2,000–10,000), City (10,000–50,000), Capital (50,000–100,000), Metropolis (100,000–500,000) and"
            " Megalopolis (over 500,000)."),
        "time_unit": "turn",
        "turns_per_year": 48,
    },
    "freeciv": {
        "source_intro": (
            "FreeCiv is an open-source turn-based strategy game in the style of Civilization. Each world is one game"
            " on the classic ruleset and a default random map, in which every civilization is played by the game's"
            " own AI at the hard level. The world report describes the game at the start of the current turn and its"
            " history up to it. A turn is one game turn. Each question asks about the game at or before its resolution turn."
            " In FreeCiv, civilizations that make first contact start at war. A cease-fire lasts 16 turns and then"
            " reverts to war unless the two sides agree to peace first; agreeing to peace starts an armistice, which"
            " becomes peace on its own after 16 turns."),
        "time_unit": "turn",
    },
}
