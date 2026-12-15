"""runcfg.py — one FreeCiv run's configuration, read from data/freeciv/pipeline/runs/<run>/run.env.

The run is named by `--run NAME` or FBSIM_RUN. `--paper` selects the paper's profile instead (PAPER: 5 players,
fork turn 60, horizons 90..210, no run folder), which is how the paper's results are extended to new models.
fleet/1_new_run.sh writes run.env; fleet/paths.sh sources the same file.
"""
import os
import sys
from dataclasses import dataclass
from pathlib import Path

PAPER = {"FBSIM_N_PLAYERS": "5", "FBSIM_BARBARIANS": "", "FBSIM_FORK_TURN": "60",
         "FBSIM_HORIZONS": "90,120,150,180,210", "FBSIM_RNG": "5001-6000", "FBSIM_NATCOND": "1", "FBSIM_SEEDS": ""}


def runs_root() -> Path:
    """FBSIM_FREECIV_RUNS, else <repo>/data/freeciv/pipeline/runs, located from this file as fleet/paths.sh does."""
    if os.environ.get("FBSIM_FREECIV_RUNS"):
        return Path(os.environ["FBSIM_FREECIV_RUNS"])
    return Path(__file__).resolve().parents[3] / "data" / "freeciv" / "pipeline" / "runs"


def parse_env(path) -> dict:
    """KEY=VALUE lines; blank lines, comments and surrounding quotes ignored."""
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip("\"'")
    return out


@dataclass(frozen=True)
class Run:
    name: str | None
    dir: Path | None
    n_players: int
    barbarians: str
    fork_turn: int
    horizons: tuple
    rng: str
    natcond: bool
    seeds: str

    @property
    def start(self):        # first turn played after the snapshot
        return self.fork_turn + 1

    @property
    def reveal_end(self):   # natural conditionals reveal turns start..reveal_end
        return self.horizons[0]

    @property
    def end_turn(self):     # replays are played to here
        return self.horizons[-1]

    @property
    def report_name(self):
        return f"turn_{self.fork_turn:03d}_report.txt"


def load(name=None, paper=False) -> Run:
    """A run by name (else FBSIM_RUN), or with paper=True the paper's profile; a run.env fills in over PAPER."""
    name = None if paper else (name or os.environ.get("FBSIM_RUN") or None)
    cfg, d = dict(PAPER), None
    if not name and not paper:
        raise SystemExit("name a run with --run NAME (or FBSIM_RUN), or pass --paper for the paper's profile")
    if name:
        d = runs_root() / name
        if not (d / "run.env").is_file():
            raise SystemExit(f"run {name!r}: no {d / 'run.env'} (create it with fleet/1_new_run.sh)")
        cfg.update(parse_env(d / "run.env"))
    return Run(name=name, dir=d, n_players=int(cfg["FBSIM_N_PLAYERS"]), barbarians=cfg["FBSIM_BARBARIANS"],
               fork_turn=int(cfg["FBSIM_FORK_TURN"]), horizons=tuple(int(h) for h in cfg["FBSIM_HORIZONS"].split(",")),
               rng=cfg["FBSIM_RNG"], natcond=cfg["FBSIM_NATCOND"] == "1", seeds=cfg["FBSIM_SEEDS"])


# ---- elicitation: the paper's prompt sentences, rewritten for a run's fork turn and civilization count
PAPER_BACKGROUND = "observed at turn 60. Five AI civilizations are competing."
PAPER_NO_NEWS = "No new information about turns 61 through 90 is available."
CIVS_LINES = {1: "One AI civilization is playing alone.", 2: "Two AI civilizations are competing.",
              3: "Three AI civilizations are competing.", 4: "Four AI civilizations are competing.",
              5: "Five AI civilizations are competing."}


def n_civs(run: Run) -> int:
    """FBSIM_FREECIV_N_CIVS if set, else the run's player count."""
    n = int(os.environ.get("FBSIM_FREECIV_N_CIVS") or run.n_players)
    if n not in CIVS_LINES:
        raise SystemExit(f"civilization count {n}: expected one of 1-5")
    return n


def background(text: str, run: Run) -> str:
    assert PAPER_BACKGROUND in text, "prompt lacks the paper's background sentence"
    return text.replace(PAPER_BACKGROUND, f"observed at turn {run.fork_turn}. {CIVS_LINES[n_civs(run)]}")


def no_news(text: str, run: Run) -> str:
    assert PAPER_NO_NEWS in text, "prompt lacks the paper's no-news sentence"
    return text.replace(PAPER_NO_NEWS, f"No new information about turns {run.start} through {run.reveal_end} is available.")


def eval_data(run: Run, default) -> Path:
    """Folder with sets/, reports/ and run/<models file>: FBSIM_FREECIV_DATA, else the run folder, else `default`."""
    return Path(os.environ.get("FBSIM_FREECIV_DATA") or run.dir or default)


# The paper's data archive (datasets/freeciv-source/worlds/freeciv/fbsim_v3) keeps the names of the tagged producer;
# a run folder uses the unversioned ones.
PAPER_DRAW = "draw_v1"
PAPER_MODELS = "models_v2.csv"


def _is_run_folder(run: Run, data) -> bool:
    return run.dir is not None and Path(data).resolve() == run.dir.resolve()


def sets_dir(run: Run, data) -> Path:
    """data/sets/<draw>: FBSIM_FREECIV_DRAW, else "draw" in a run folder, else the archive's draw_v1."""
    draw = os.environ.get("FBSIM_FREECIV_DRAW") or ("draw" if _is_run_folder(run, data) else PAPER_DRAW)
    return Path(data) / "sets" / draw


def models_file(run: Run, data) -> Path:
    """data/run/models.csv in a run folder, else the archive's models_v2.csv."""
    return Path(data) / "run" / ("models.csv" if _is_run_folder(run, data) else PAPER_MODELS)


def pop_run(argv=None) -> Run:
    """Remove `--run NAME` or `--paper` from argv (in place) and load that run (else FBSIM_RUN) or the paper's profile."""
    argv = sys.argv if argv is None else argv
    name, paper = None, "--paper" in argv
    if paper:
        argv.remove("--paper")
    if "--run" in argv:
        i = argv.index("--run")
        name = argv[i + 1]
        del argv[i:i + 2]
    if paper and name:
        raise SystemExit("--paper and --run exclude each other")
    return load(name, paper=paper)


def positional(run: Run, defaults, argv=None, usage=""):
    """The leading positional arguments, each missing one taken from `defaults` (paths inside the run folder)."""
    argv = sys.argv if argv is None else argv
    pos = []
    for a in argv[1:]:
        if a.startswith("--"):
            break
        pos.append(a)
    if len(pos) < len(defaults) and run.dir is None:
        raise SystemExit(f"usage: {usage or argv[0]} (or name a run with --run / FBSIM_RUN)")
    return pos[:len(defaults)] + [str(run.dir / d) for d in defaults[len(pos):]]
