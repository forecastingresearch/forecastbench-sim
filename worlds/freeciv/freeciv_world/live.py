"""Trunks and continuations for the fbs jobs, run inside the fbs-freeciv image next to its web stack."""

import gzip
import json
import lzma
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SERVER_SAVES = Path("/var/lib/tomcat10/webapps/data/savegames")  # in the freeciv-web container
TRUNK_USER = "trunk"
SERIES_VERSION = 1
# in a failed run's log: the stack, not the game, failed (docker shim, connections, a stalled server)
INFRA_SIGNS = ("docker shim:", "['docker',", "Connection refused", "ConnectionRefusedError", "is not on http",
               "No begin_turn packet", "ServerTimeoutException")


class FreecivRunError(RuntimeError):
    """A trunk or continuation did not run to the end."""


class FreecivInfraError(FreecivRunError):
    """The web stack or the time budget failed, not the game: worth a retry."""


def recordings_root() -> Path:
    from freeciv_world.configs.logging_config import logging_dir

    return Path(logging_dir) / "recordings"


def wait_for_stack(timeout_s: float = 300) -> float:
    """Wait until publite2's status page lists the game port the client uses; returns the seconds waited."""
    from freeciv_world.configs import fc_args, fc_web_args
    from freeciv_world.freeciv.utils.port_utils import PortStatusParser

    start = time.monotonic()
    try:
        PortStatusParser(f"http://{fc_args['host']}:{fc_web_args['port']}", "pubstatus").update(max(timeout_s, 0))
    except TimeoutError as e:
        raise FreecivInfraError(str(e)) from e
    return time.monotonic() - start


def stack_ok(timeout_s: float = 30) -> bool:
    try:
        wait_for_stack(timeout_s)
        return True
    except FreecivInfraError:
        return False


def turn_of(path: str | Path) -> int | None:
    m = re.search(r"_T(\d+)_", Path(path).name)
    return int(m.group(1)) if m else None


def saves_in(folder: Path, first: int = 0, last: int = 10**9) -> list[Path]:
    """One savegame per turn in folder with first <= turn <= last, by turn. Of several for a turn: the server's
    autosave if any (written at the turn's start), else the last by name (the client's names end in their time)."""
    by_turn: dict[int, list[Path]] = {}
    for p in folder.glob("*_T*.sav*"):
        if (t := turn_of(p)) is not None and first <= t <= last:
            by_turn.setdefault(t, []).append(p)
    return [max(ps, key=lambda p: ("_auto." in p.name, p.name)) for _, ps in sorted(by_turn.items())]


def prune_saves(folder: Path, first: int, last: int, log: Path) -> list[Path]:
    """Delete the savegames saves_in does not pick and those outside first..last; fail unless every turn is there."""
    keep = saves_in(folder, first, last)
    for p in set(folder.glob("*_T*.sav*")) - set(keep):
        p.unlink()
    if missing := sorted(set(range(first, last + 1)) - {turn_of(p) for p in keep}):
        raise FreecivRunError(f"no savegame for turns {missing[:10]}" + (" ..." if len(missing) > 10 else "")
                              + f"; the log ends:\n{log_tail(log)}")
    return keep


def log_tail(log: Path, n: int = 15) -> str:
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    return "\n".join(lines[-n:])


def _run(cmd: list[str], log: Path, timeout_s: float, env: dict | None = None) -> int:
    if timeout_s <= 0:
        return 124
    with open(log, "ab") as f:
        try:
            return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s,
                                  env={**os.environ, **(env or {})}).returncode
        except subprocess.TimeoutExpired:
            return 124


def _failed(what: str, rc: int, log: Path) -> FreecivRunError:
    """The error for a script that exited rc: FreecivInfraError when the stack or the time budget is to blame."""
    msg = f"{what} exited {rc}" + (" (timed out)" if rc == 124 else "") + f"; its log ends:\n{log_tail(log)}"
    text = log.read_text(errors="replace") if log.exists() else ""
    if rc == 124 or any(s in text for s in INFRA_SIGNS) or not stack_ok():
        return FreecivInfraError(msg)
    return FreecivRunError(msg)


def _collect_autosaves(user: str, dest: Path | None) -> None:
    """Move the server's own saves after our player's death into dest (None: delete them)."""
    for p in SERVER_SAVES.glob(f"{user}_T*_auto.sav*"):
        if dest is None:
            p.unlink(missing_ok=True)
        else:
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(p, dest / p.name)


def play_trunk(trunk_seed: int, n_players: int, barbarians: bool, snapshot_turn: int, log: Path,
               timeout_s: float = 3600) -> Path:
    """Play a fresh all-AI game to the snapshot turn (on past player 0's death); returns its recording folder,
    holding no file of a turn past the snapshot."""
    rec = recordings_root() / TRUNK_USER
    shutil.rmtree(rec, ignore_errors=True)
    _collect_autosaves(TRUNK_USER, None)
    cmd = [sys.executable, str(SCRIPTS / "run_world.py"), "--seed", str(trunk_seed), "--max_turns", str(snapshot_turn),
           "--num_ai_players", str(n_players), "--username", TRUNK_USER, "--play-after-defeat",
           *([] if barbarians else ["--barbarians", "DISABLED"])]
    rc = _run(cmd, log, timeout_s)
    _collect_autosaves(TRUNK_USER, None if rc else rec / "savegames")
    if rc:
        raise _failed("run_world.py", rc, log)
    for p in rec.glob("turn_*"):  # turn_<N>_step_<M>_{state,available_action}.json
        if (m := re.match(r"turn_(\d+)_", p.name)) and int(m.group(1)) > snapshot_turn:
            p.unlink()
    prune_saves(rec / "savegames", 1, snapshot_turn, log)
    return rec


def snapshot_files(rec: Path, n_players: int, snapshot_turn: int, log: Path, timeout_s: float = 1800) -> dict:
    """Serialize the trunk and render its report: {report, data, sgtables, ruleset}; nothing past the snapshot."""
    from freeciv_world.world_reports.sg_tables import tables_from_saves
    from freeciv_world.world_reports.snapshot_report import snapshot_report

    with tempfile.TemporaryDirectory() as tmp:
        rc = _run([sys.executable, str(SCRIPTS / "generate_data_batch.py"), "--input-dir", str(rec.parent),
                   "--output-dir", tmp, "--filter", rec.name, "--force", "--workers", "1"], log, timeout_s,
                  env={"FBSIM_REQUIRE_SAVEGAME_COVERAGE": "1"})
        data_path = Path(tmp) / f"{rec.name}_data.json"
        if rc or not data_path.exists():
            raise _failed(f"generate_data_batch.py (no {data_path.name})", rc, log)
        data = json.loads(data_path.read_text())
        sg = tables_from_saves([str(p) for p in saves_in(rec / "savegames", last=snapshot_turn)])
        ruleset = json.loads((rec / "ruleset.json").read_text())
        sav = saves_in(rec / "savegames", first=snapshot_turn, last=snapshot_turn)[0]
        txt = lzma.open(sav, "rt", errors="replace").read() if sav.suffix == ".xz" else _read_save(sav)
        _, body = snapshot_report(data, txt, sg, ruleset, n_players, snapshot_turn, rec, Path(tmp) / "report",
                                  rec.name)
    body = re.sub(r"^Game ID: .*\n", "", body, count=1, flags=re.M)
    return {"report": body, "data": data, "sgtables": sg, "ruleset": ruleset}


def _read_save(path: Path) -> str:
    from freeciv_world.world_reports.utils.savegame_parser import decompress_savegame_content

    return decompress_savegame_content(path.read_bytes(), str(path))


def run_continuation(trunk_rec: Path, snapshot_turn: int, end_turn: int, rng_seed: int, username: str, log: Path,
                     timeout_s: float = 3600) -> list[Path]:
    """Replay from the snapshot savegame with the game RNG set from rng_seed, to end_turn; returns its savegames,
    one per turn from the snapshot's. The game goes on after player 0's death (its client then only watches)."""
    out = recordings_root() / username
    shutil.rmtree(out, ignore_errors=True)
    _collect_autosaves(username, None)
    cmd = [sys.executable, str(SCRIPTS / "run_fork.py"), "--base-seed", "0", "--checkpoint-turn", str(snapshot_turn),
           "--end-turn", str(end_turn), "--modification", f"rng_seed:{rng_seed}", "--fork-name", username,
           "--username", username, "--recording-dir", str(trunk_rec), "--play-after-defeat"]
    rc = _run(cmd, log, timeout_s)
    _collect_autosaves(username, None if rc else out / "savegames")
    if rc:
        raise _failed("run_fork.py", rc, log)
    return prune_saves(out / "savegames", snapshot_turn, end_turn, log)


def compact_series(saves: list[Path], n_players: int, wonders: set[str]) -> dict:
    """Per-turn values of the main players (ids below n_players) from savegames, the first being the snapshot's:
    lists over the turns after it, plus first completions of great wonders and technology changes."""
    from freeciv_world.world_reports.sg_tables import tables_from_saves

    sg = tables_from_saves([str(p) for p in saves])
    turns = sg["turns"]
    tv = sg["static"]["technology_vector"]
    players = [str(p) for p in range(n_players)]

    def techs(tb, p):
        return {tv[int(i)] for i in tb["techs"].get(p, []) if str(i).isdigit() and 0 < int(i) < len(tv)}

    def built(tb):
        return {(w, p) for p, d in (tb.get("imps") or {}).items() for ws in d.values() for w in ws if w in wonders}

    first, tables = turns[0], [sg["tables"][str(t)] for t in turns]
    out = {"version": SERIES_VERSION, "first_turn": first + 1, "last_turn": turns[-1],
           **{k: {p: [] for p in players} for k in ("alive", "score", "gold", "cities", "techs", "gov")},
           "dipl": {f"{a}-{b}": [] for i, a in enumerate(players) for b in players[i + 1:]},
           "tech_events": [], "wonders": {}}
    if turns != list(range(first, turns[-1] + 1)):
        raise FreecivRunError(f"savegame turns are not consecutive: {turns[:5]}...")
    seen = {w for w, _ in built(tables[0])}
    for t, prev, tb in zip(turns[1:], tables, tables[1:]):
        for p in players:
            alive = bool(tb["alive"].get(p))
            out["alive"][p].append(alive)
            out["score"][p].append((tb["scores"].get(p) or 0) if alive else 0)
            out["gold"][p].append(tb["gold"].get(p, 0) if alive else 0)
            out["cities"][p].append(len(tb["cities"].get(p) or []))
            known = techs(tb, p)
            out["techs"][p].append(len(known))
            out["gov"][p].append(tb["gov"].get(p) if alive else None)
            out["tech_events"] += [[t, p, x, 1] for x in sorted(known - techs(prev, p))]
            out["tech_events"] += [[t, p, x, 0] for x in sorted(techs(prev, p) - known)]
        for pair in out["dipl"]:
            a, b = pair.split("-")
            out["dipl"][pair].append((tb["dipl"].get(a) or {}).get(b))
        for w, p in sorted(built(tb)):
            if w not in seen:
                seen.add(w)
                out["wonders"][w] = [t, p]
    return out


def snapshot_state(sg: dict, snapshot_turn: int, n_players: int, wonders: set[str]) -> dict:
    """The main players' state at the snapshot, from the trunk's savegame tables: what candidate questions use."""
    tb = sg["tables"][str(snapshot_turn)]
    tv = sg["static"]["technology_vector"]
    players = [str(p) for p in range(n_players)]
    return {
        "turn": snapshot_turn,
        "nations": {p: tb["nations"].get(p) for p in players},
        "alive": {p: bool(tb["alive"].get(p)) for p in players},
        "score": {p: tb["scores"].get(p) or 0 for p in players},
        "gold": {p: tb["gold"].get(p, 0) for p in players},
        "cities": {p: len(tb["cities"].get(p) or []) for p in players},
        "techs": {p: sorted(tv[int(i)] for i in tb["techs"].get(p, []) if str(i).isdigit() and 0 < int(i) < len(tv))
                  for p in players},
        "gov": {p: tb["gov"].get(p) for p in players},
        "dipl": {f"{a}-{b}": (tb["dipl"].get(a) or {}).get(b) for i, a in enumerate(players) for b in players[i + 1:]},
        "wonders_left": sorted(wonders - {w for d in (tb.get("imps") or {}).values() for ws in d.values() for w in ws}),
        "all_techs": sorted(x for x in tv[1:] if x),
    }


def great_wonders(ruleset: dict) -> set[str]:
    return {v["name"] for v in ruleset["improvements"].values() if v.get("genus") == 0}


def gz_json(obj) -> bytes:
    return gzip.compress(json.dumps(obj, separators=(",", ":")).encode(), mtime=0)


def tar_saves(saves: list[Path]) -> bytes:
    """The savegames as an uncompressed tar (they are compressed already), with fixed metadata."""
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for p in saves:
            info = tarfile.TarInfo(p.name)
            info.size, info.mtime, info.mode = p.stat().st_size, 0, 0o644
            with open(p, "rb") as f:
                tar.addfile(info, f)
    return buf.getvalue()


def untar_saves(data: bytes, dest: Path) -> list[Path]:
    import io
    import tarfile

    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data")
    return sorted(dest.glob("*_T*.sav*"), key=turn_of)

