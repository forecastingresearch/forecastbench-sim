"""gen-freeciv-{trunks,continuations,resolve}: a round's FreeCiv worlds, in three jobs run in turn (see the README).

Each stage skips what is already complete and redoes what is not.
"""

import gzip
import hashlib
import json
import math
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fbsim_live.context import JobContext, ResourceMeter, dumps, now
from fbsim_live.ids import entity_id
from fbsim_live.jobs.gen_micropolis import (
    QUANTILE_LEVELS,
    SEED_DERIVATION,
    _jsonl,
    _read_json,
    continuation_seeds,
    seeds_in_text,
    summary,
)
from fbsim_live.jobs.list_worlds import (
    bank_path,
    round_config_path,
    world_ids_path,
    world_params_path,
)
from fbsim_live.registry import job
from fbsim_live.storage import ANY
from fbsim_live.worlds import FREECIV_TEMPLATES

SOURCE = "freeciv"
DEFINITION_VERSION = 1
TEMPLATE_VERSION = 1
RENDERER_VERSION = 3  # 2: "Current turn" first, TECHS KNOWN, no trade or food, labels with units; 3: trade from bnp
TRUNK_FILES = ("aux/trunk_saves.tar", "aux/trunk_data.json.gz", "aux/trunk_sgtables.json.gz", "aux/ruleset.json.gz",
               "aux/snapshot.json", "world_report.json")
BANK_FILES = ("arms.jsonl", "questions.jsonl", "resolutions.jsonl")
CITIES_STEPS = (1, 2, 4, 8)
TECHS_STEPS = (5, 10, 20, 40)
SCORE_FACTORS = (1.25, 1.5, 2.0)
GOVERNMENTS = ("Anarchy", "Despotism", "Monarchy", "Communism", "Republic", "Democracy")  # the classic ruleset's
NUMERIC = {  # metric: (unit, question, what it resolves to)
    "score": ("points", "What will the {civ} civilization's score be at turn {T}?", "the {civ} civilization's score"),
    "cities": ("cities", "How many cities will the {civ} civilization have at turn {T}?",
               "the number of cities the {civ} civilization has"),
    "techs": ("technologies", "How many technologies will the {civ} civilization know at turn {T}?",
              "the number of technologies the {civ} civilization knows"),
    "gold": ("gold", "How much gold will the {civ} civilization have in its treasury at turn {T}?",
             "the gold in the {civ} civilization's treasury"),
}
DIPL_NOW = {  # a pair's state at the snapshot, as the question text says it
    "War": "They are at war", "Cease-fire": "They are in a cease-fire", "Armistice": "They are in an armistice",
    "Peace": "They are at peace", "Alliance": "They are allied", "Team": "They are on the same team",
    "Never met": "They have never met", "No contact": "They have never met", "No Contact": "They have never met",
}
TEMPLATE_IDS = tuple(f"{SOURCE}.{name}" for name in FREECIV_TEMPLATES)
TRUNK_TIMEOUT_S, CONTINUATIONS_TIMEOUT_S = 3600, 7200  # the Cloud Run task timeouts
OUTPUT_MARGIN_S = 300  # of a task's time, kept to write what finished
STACK_WAIT_S = 300  # at most, for the web stack
SERIALIZE_S = 600  # of a trunk's time, kept for its report
REPLAY_TIMEOUT_S = 3600  # at most, for one continuation
MIN_REPLAY_S = 600  # a continuation starts only with this much of its task's time left


def task_deadline(timeout_s: float) -> float:
    """time.monotonic() by which a task started now must have its outputs written."""
    return time.monotonic() + timeout_s - OUTPUT_MARGIN_S


def time_left(deadline: float) -> float:
    return deadline - time.monotonic()


class GenFreecivError(RuntimeError):
    """A world cannot be generated as configured."""


def trunk_marker(wid: str) -> str:
    return bank_path(wid, "aux/trunk.json")


def resolve_marker(wid: str) -> str:
    return bank_path(wid, "aux/resolve.json")


def batch_path(wid: str, batch: int) -> str:
    return bank_path(wid, f"aux/continuations/{batch:04d}.jsonl.gz")


def batch_record_path(wid: str, batch: int) -> str:
    """The batch's run record (finished, resources), next to its file."""
    return bank_path(wid, f"aux/continuations/{batch:04d}.json")


def freeciv_worlds(ctx: JobContext, d: str) -> list[dict]:
    """world_params of the round's FreeCiv worlds, in world_ids.jsonl order."""
    got = ctx.private.read(world_ids_path(d))
    if got is None:
        raise GenFreecivError(f"{ctx.private.root}/{world_ids_path(d)} does not exist: run list-worlds first")
    out = []
    for wid in (json.loads(line) for line in got[0].decode().splitlines() if line.strip()):
        params = _read_json(ctx, world_params_path(wid))
        if params is None:
            raise GenFreecivError(f"{world_params_path(wid)} is missing")
        if params["source"] == SOURCE:
            out.append(params)
    return out


def round_quality(ctx: JobContext, d: str) -> tuple[dict, str]:
    got = ctx.private.read(round_config_path(d))
    if got is None:
        raise GenFreecivError(f"{ctx.private.root}/{round_config_path(d)} does not exist")
    return json.loads(got[0]).get("quality_filter", {}).get(SOURCE, {}), hashlib.sha256(got[0]).hexdigest()


def stage_status(ctx: JobContext, wid: str) -> str | None:
    """done / rejected from manifest.json, else "resolve failed" from aux/resolve.json, else from aux/trunk.json
    "trunk" (complete) or "failed", else None."""
    m = _read_json(ctx, bank_path(wid, "manifest.json"))
    if m:
        return m.get("status")
    t = _read_json(ctx, trunk_marker(wid)) or {}
    st = {"done": "trunk", "failed": "failed"}.get(t.get("status"))
    if st == "trunk" and (_read_json(ctx, resolve_marker(wid)) or {}).get("status") == "failed":
        return "resolve failed"
    return st


def check_settings(settings: dict) -> None:
    if settings["interventions"]:
        raise GenFreecivError("interventions are not supported yet: base arm only")
    if settings["report"]:
        raise GenFreecivError(f"settings.report: FreeCiv has no report options yet, got {settings['report']}")


# ---------------------------------------------------------------- trunks


def check_no_future(data: dict, snapshot_turn: int) -> None:
    """Nothing in the report's data is past the snapshot turn."""
    late = [f"time_series.{k}" for k, ser in (data.get("time_series") or {}).items() if isinstance(ser, dict)
            and any(str(t).isdigit() and int(t) > snapshot_turn for t in ser)]
    late += [k for k in ("snapshots", "territory_snapshots") if any(
        str(t).isdigit() and int(t) > snapshot_turn for t in (data.get(k) or {}))]
    late += ["events"] * any(e.get("turn", 0) > snapshot_turn for e in data.get("events", []))
    if late:
        raise GenFreecivError(f"the report data holds turns past the snapshot in {late}")


def build_trunk(params: dict, quality: dict, workdir: Path, id_key: bytes, deadline: float
                ) -> tuple[dict[str, bytes], dict]:
    """Play the trunk and render its report by deadline; returns its files and the trunk status fields."""
    from freeciv_world import live

    key, S = params["key"], params["snapshot_turn"]
    check_settings(params["settings"])
    log = workdir / "trunk.log"
    live.wait_for_stack(min(STACK_WAIT_S, time_left(deadline)))
    rec = live.play_trunk(key["trunk_seed"], key["n_players"], key["barbarians"], S, log,
                          timeout_s=time_left(deadline) - SERIALIZE_S)
    snap = live.snapshot_files(rec, key["n_players"], S, log, timeout_s=time_left(deadline))
    check_no_future(snap["data"], S)
    wonders = live.great_wonders(snap["ruleset"])
    state = live.snapshot_state(snap["sgtables"], S, key["n_players"], wonders)
    seeds = continuation_seeds(id_key, key, "base", params["settings"]["n_continuations"])
    if leaked := seeds_in_text(snap["report"], [key["trunk_seed"], *seeds]):
        raise GenFreecivError(f"the world report contains a seed ({leaked[0]})")
    files = {
        "aux/trunk_saves.tar": live.tar_saves(live.saves_in(rec / "savegames", last=S)),
        "aux/trunk_data.json.gz": live.gz_json(snap["data"]),
        "aux/trunk_sgtables.json.gz": live.gz_json(snap["sgtables"]),
        "aux/ruleset.json.gz": live.gz_json(snap["ruleset"]),
        "aux/snapshot.json": dumps(state),
        "world_report.json": dumps({"world_id": params["world_id"], "source": SOURCE, "snapshot_turn": S,
                                    "variant": "default", "renderer_version": RENDERER_VERSION,
                                    "format": "text/plain", "text": snap["report"]}),
    }
    alive = sum(state["alive"].values())
    need = quality.get("min_alive_civs_at_snapshot")
    if need is not None and alive < need:
        return files, {"status": "rejected", "failure": f"{alive} civilizations alive at turn {S} (min {need})"}
    return files, {"status": "done", "failure": None, "alive_civs": alive}


def _reason(e: Exception) -> str:
    return str(e) if isinstance(e, GenFreecivError) else f"{type(e).__name__}: {e}"


def gen_trunk(ctx: JobContext, params: dict, d: str, config_sha256: str, quality: dict, deadline: float) -> str:
    wid = params["world_id"]
    if (st := stage_status(ctx, wid)) is not None and st != "failed":
        print(f"{wid}: {f'already {st}' if st in ('done', 'rejected') else 'trunk done'}, skipped")
        return st
    meter = ResourceMeter()
    manifest = ctx.manifest(round=d, world_id=wid, stage="trunks", config=round_config_path(d),
                            config_sha256=config_sha256)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            files, fields = build_trunk(params, quality, Path(tmp), ctx.key, deadline)
        for name, data in files.items():
            ctx.private.write(bank_path(wid, name), data, expect=ANY)
        manifest.update(fields, outputs=list(files))
    except Exception as e:  # noqa: BLE001  (recorded; the job then exits nonzero)
        manifest.update(status="failed", failure=_reason(e), outputs=[])
    manifest["finished"], manifest["resources"] = now(), meter.usage()
    if manifest["status"] == "rejected":  # final: the world's manifest, so later stages skip it
        ctx.private.write(bank_path(wid, "manifest.json"), dumps(manifest), expect=ANY)
        print(f"{wid}: rejected, {manifest['failure']}")
    else:  # done, or failed until a rerun overwrites it
        ctx.private.write(trunk_marker(wid), dumps(manifest), expect=ANY)
        if manifest["status"] == "failed":
            ctx.log_failure(f"world {wid} trunk", manifest["failure"])
        else:
            print(f"{wid}: trunk done, {manifest['alive_civs']} civilizations alive")
    return manifest["status"]


# ---------------------------------------------------------------- continuations


def batches(params: dict, batch_size: int) -> list[range]:
    n = params["settings"]["n_continuations"]
    return [range(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]


def batch_tasks(worlds: list[dict], batch_size: int) -> list[tuple[dict, int, range]]:
    """(world, batch number, continuation indices) for every batch of every world, in a fixed order."""
    return [(w, b, r) for w in worlds for b, r in enumerate(batches(w, batch_size))]


class RetryBatch(GenFreecivError):
    """A continuation of the batch hit an infrastructure error or did not run: the batch is not written."""


def build_batch(params: dict, trunk_saves_tar: bytes, ruleset: dict, indices: range, lanes: int,
                workdir: Path, id_key: bytes, deadline: float) -> bytes:
    """Run continuations indices of a world by deadline; returns the batch file (one line per continuation)."""
    from freeciv_world import live

    key, S = params["key"], params["snapshot_turn"]
    end = S + max(params["settings"]["horizons"])
    seeds = continuation_seeds(id_key, key, "base", params["settings"]["n_continuations"])
    wonders = live.great_wonders(ruleset)
    rec = live.recordings_root() / live.TRUNK_USER
    shutil.rmtree(rec, ignore_errors=True)
    live.untar_saves(trunk_saves_tar, rec / "savegames")
    live.wait_for_stack(min(STACK_WAIT_S, time_left(deadline)))

    def one(i: int) -> dict:
        user = f"cont{i}"  # freeciv-proxy wants 3-31 characters, [a-z][a-z0-9]*
        log = workdir / f"{user}.log"
        row = {"index": i, "seed": seeds[i]}
        if (left := time_left(deadline)) < MIN_REPLAY_S:
            return row | {"status": "retry", "reason": f"not started: {left:.0f} s of the task left"}
        try:
            saves = live.run_continuation(rec, S, end, seeds[i], user, log, timeout_s=min(REPLAY_TIMEOUT_S, left))
            return row | {"status": "ok", "series": live.compact_series(saves, key["n_players"], wonders)}
        except live.FreecivInfraError as e:
            return row | {"status": "retry", "reason": f"{type(e).__name__}: {e}"}
        except Exception as e:  # noqa: BLE001  (a failed continuation is recorded, not fatal)
            tail = log.read_text(errors="replace").splitlines()[-5:] if log.exists() else []
            return row | {"status": "failed", "reason": f"{type(e).__name__}: {e}", "log_tail": tail}
        finally:
            shutil.rmtree(live.recordings_root() / user, ignore_errors=True)
            shutil.rmtree(live.SERVER_SAVES / user, ignore_errors=True)
            for p in live.SERVER_SAVES.glob(f"{user}_T*_auto.sav*"):
                p.unlink(missing_ok=True)

    with ThreadPoolExecutor(lanes) as pool:
        rows = list(pool.map(one, indices))
    if retry := [r for r in rows if r["status"] == "retry"]:
        raise RetryBatch(f"{len(retry)} of {len(rows)} continuations to redo, the batch is not written; continuation"
                         f" {retry[0]['index']}: {retry[0]['reason']}")
    return gzip.compress(_jsonl(rows), mtime=0)


def gen_batch(ctx: JobContext, params: dict, b: int, indices: range, lanes: int, deadline: float) -> bool:
    """Run one batch unless it exists or the world is not at the continuation stage; returns False on error."""
    wid = params["world_id"]
    st = stage_status(ctx, wid)
    if st in ("done", "rejected"):
        print(f"{wid} batch {b}: world already {st}, skipped")
        return True
    if st not in ("trunk", "resolve failed"):
        ctx.log_failure(f"world {wid} batch {b}", f"{'trunk failed' if st else 'no trunk'}: run gen-freeciv-trunks")
        return False
    if ctx.private.read(batch_path(wid, b)) is not None:
        print(f"{wid} batch {b}: exists, skipped")
        return True
    meter = ResourceMeter()
    try:
        saves = ctx.private.read(bank_path(wid, "aux/trunk_saves.tar"))[0]
        ruleset = json.loads(gzip.decompress(ctx.private.read(bank_path(wid, "aux/ruleset.json.gz"))[0]))
        with tempfile.TemporaryDirectory() as tmp:
            data = build_batch(params, saves, ruleset, indices, lanes, Path(tmp), ctx.key, deadline)
        ctx.private.write(batch_path(wid, b), data, expect=ANY)
        ctx.private.write(batch_record_path(wid, b), dumps({
            "world_id": wid, "batch": b, "continuations": [indices.start, indices.stop], "lanes": lanes,
            "commit": ctx.commit, "finished": now(), "resources": meter.usage()}), expect=ANY)
        rows = [json.loads(x) for x in gzip.decompress(data).splitlines()]
        print(f"{wid} batch {b}: {sum(r['status'] == 'ok' for r in rows)} of {len(rows)} continuations ok")
        return True
    except Exception as e:  # noqa: BLE001
        ctx.log_failure(f"world {wid} batch {b}", f"{type(e).__name__}: {e}")
        return False


# ---------------------------------------------------------------- resolve


def civ_name(state: dict, p: str) -> str:
    return state["nations"][p] or f"Player {p}"


def candidates(state: dict, templates) -> list[dict]:
    """Candidate questions from the snapshot state alone: {template_id, family, type, params, text, criteria,
    resolve(series, T) -> outcome, metric (numeric)}. Texts hold {T}; criteria hold {T} and {S}."""
    if templates != "all" and (unknown := sorted(set(templates) - set(TEMPLATE_IDS))):
        raise GenFreecivError(f"settings.templates: unknown template ids {unknown}")
    S = state["turn"]
    out, seen = [], set()

    def add(name, qtype, params, text, criteria, resolve, metric=None):
        tid, pkey = f"{SOURCE}.{name}", json.dumps(params, sort_keys=True)
        assert tid in TEMPLATE_IDS, tid
        if (tid, pkey) in seen:  # thresholds that coincide for small values
            return
        seen.add((tid, pkey))
        out.append({"template_id": tid, "family": name, "type": qtype, "params": params,
                    "text": text, "criteria": criteria, "resolve": resolve, "metric": metric})

    alive_at = lambda s, p, T: s["alive"][p][T - s["first_turn"]]
    value_at = lambda s, m, p, T: s[m][p][T - s["first_turn"]] if alive_at(s, p, T) else 0
    src = "according to the game's savegame at the start of turn {T}"
    players = [p for p in sorted(state["alive"], key=int) if state["alive"][p]]
    for p in players:
        civ = civ_name(state, p)
        cp = {"civ": civ}
        for m, (_, text, what) in NUMERIC.items():
            add(m, "numeric", {**cp, "metric": m}, text.format(civ=civ, T="{T}"),
                f"Resolves to {what.format(civ=civ)} {src}; 0 if it no longer exists.",
                lambda s, T, p=p, m=m: value_at(s, m, p, T), metric=m)
        add("alive", "binary", cp, f"Will the {civ} civilization still exist at turn {{T}}?",
            f"Resolves Yes if the {civ} civilization is alive {src}; otherwise No.",
            lambda s, T, p=p: int(alive_at(s, p, T)))
        cur = state["cities"][p]
        for k in CITIES_STEPS:
            n = cur + k
            add("cities_at_least", "binary", {**cp, "threshold": n},
                f"Will the {civ} civilization have at least {n} cities at turn {{T}}? (It has {cur} at turn {S}.)",
                f"Resolves Yes if the {civ} civilization has {n} or more cities {src}; otherwise No.",
                lambda s, T, p=p, n=n: int(value_at(s, "cities", p, T) >= n))
        if cur > 0:
            add("cities_fewer", "binary", {**cp, "threshold": cur},
                f"Will the {civ} civilization have fewer than {cur} cities at turn {{T}}?"
                f" (It has {cur} at turn {S}.)",
                f"Resolves Yes if the {civ} civilization has fewer than {cur} cities {src}, or no longer exists;"
                " otherwise No.",
                lambda s, T, p=p, n=cur: int(value_at(s, "cities", p, T) < n))
        cur = len(state["techs"][p])
        for k in TECHS_STEPS:
            n = cur + k
            add("techs_at_least", "binary", {**cp, "threshold": n},
                f"Will the {civ} civilization know at least {n} technologies at turn {{T}}?"
                f" (It knows {cur} at turn {S}.)",
                f"Resolves Yes if the {civ} civilization is alive and knows {n} or more technologies {src};"
                " otherwise No.",
                lambda s, T, p=p, n=n: int(value_at(s, "techs", p, T) >= n))
        cur = state["score"][p]
        for f in SCORE_FACTORS:
            n = max(cur + 1, math.ceil(cur * f))
            add("score_at_least", "binary", {**cp, "threshold": n},
                f"Will the {civ} civilization's score be at least {n} at turn {{T}}? (It is {cur} at turn {S}.)",
                f"Resolves Yes if the {civ} civilization is alive with a score of {n} or more {src}; otherwise No.",
                lambda s, T, p=p, n=n: int(value_at(s, "score", p, T) >= n))
        known = set(state["techs"][p])
        for tech in state["all_techs"]:
            if tech not in known:
                add("knows_tech", "binary", {**cp, "tech": tech},
                    f"Will the {civ} civilization know {tech} at turn {{T}}?",
                    f"Resolves Yes if the {civ} civilization is alive and knows {tech} {src}; otherwise No.",
                    lambda s, T, p=p, tech=tech, known=frozenset(known): int(
                        alive_at(s, p, T) and knows(s, p, tech, T, known)))
        for g in GOVERNMENTS:
            add("government", "binary", {**cp, "government": g},
                f"Will the {civ} civilization's government be {g} at turn {{T}}?"
                f" (It is {state['gov'][p]} at turn {S}.)",
                f"Resolves Yes if the {civ} civilization is alive and its government is {g} {src}; otherwise No.",
                lambda s, T, p=p, g=g: int(alive_at(s, p, T) and s["gov"][p][T - s["first_turn"]] == g))
    for i, a in enumerate(players):
        for b in players[i + 1:]:
            A, B, pair = civ_name(state, a), civ_name(state, b), f"{a}-{b}"
            now = state["dipl"][pair]
            now = DIPL_NOW.get(now, f"Their state is {str(now).lower()}") + f" at turn {S}"
            for st, word in (("War", "at war"), ("Alliance", "allied")):
                add("war" if st == "War" else "alliance", "binary", {"civ": A, "other": B},
                    f"Will the {A} and {B} civilizations be {word} at turn {{T}}? ({now}.)",
                    f"Resolves Yes if both civilizations are alive and their diplomatic state is {st} {src};"
                    " otherwise No.",
                    lambda s, T, a=a, b=b, pair=pair, st=st: int(
                        alive_at(s, a, T) and alive_at(s, b, T) and s["dipl"][pair][T - s["first_turn"]] == st))
    for w in sorted(state["wonders_left"]):
        add("wonder", "binary", {"wonder": w},
            f"Will any civilization complete the wonder {w} between turn {S} and turn {{T}}?",
            f"Resolves Yes if the wonder {w} stands in some city in the savegame at the start of any turn from {S + 1} to"
            " {T}; otherwise No.",
            lambda s, T, w=w: int(w in s["wonders"] and s["wonders"][w][0] <= T))
    return out if templates == "all" else [c for c in out if c["template_id"] in set(templates)]


def knows(series: dict, p: str, tech: str, T: int, known_at_snapshot: frozenset) -> bool:
    have = tech in known_at_snapshot
    for t, q, x, gained in series["tech_events"]:
        if t <= T and q == p and x == tech:
            have = bool(gained)
    return have



def read_batches(ctx: JobContext, params: dict, batch_size: int) -> list[dict] | None:
    """Every continuation row of a world in index order, or None while a batch is missing."""
    rows = []
    for b in range(len(batches(params, batch_size))):
        got = ctx.private.read(batch_path(params["world_id"], b))
        if got is None:
            return None
        rows += [json.loads(x) for x in gzip.decompress(got[0]).splitlines()]
    return sorted(rows, key=lambda r: r["index"])


def build_resolution(params: dict, state: dict, rows: list[dict], key: bytes, quality: dict
                     ) -> tuple[dict[str, bytes], dict]:
    wid, S, settings = params["world_id"], params["snapshot_turn"], params["settings"]
    n, horizons = settings["n_continuations"], sorted(settings["horizons"])
    if [r["index"] for r in rows] != list(range(n)):
        raise GenFreecivError(f"the batches hold continuations {[r['index'] for r in rows][:5]}..., not 0..{n - 1}")
    ok = [r for r in rows if r["status"] == "ok"]
    failed = [r for r in rows if r["status"] != "ok"]
    arm_id = entity_id("a_", {"kind": "arm", "version": DEFINITION_VERSION, "world_id": wid, "intervention": None}, key)
    arm = {"arm_id": arm_id, "world_id": wid, "snapshot_turn": S, "intervention": None, "n": len(ok),
           "seeds": {"derivation": SEED_DERIVATION, "first": 0, "count": n}, "n_failed": len(failed),
           "failed": [{"index": r["index"], "seed": r["seed"], "reason": r["reason"]} for r in failed], "notes": []}
    if not ok:
        return {"arms.jsonl": _jsonl([arm])}, {"status": "rejected", "n_questions": 0, "n_continuations": 0,
                                               "n_failed": n, "failure": f"all {n} continuations failed"}
    used = [r["index"] for r in ok] if failed else None
    questions, resolutions = [], []
    for h in horizons:
        T = S + h
        for c in candidates(state, settings["templates"]):
            qkey = {"kind": "question", "version": DEFINITION_VERSION, "world_id": wid, "template_id": c["template_id"],
                    "template_version": TEMPLATE_VERSION, "params": c["params"], "horizon": h, "condition": None}
            gkey = {k: v for k, v in qkey.items() if k != "horizon"} | {"kind": "question_group"}
            qid = entity_id("q_", qkey, key)
            binary = c["type"] == "binary"
            questions.append({
                "id": qid, "group_id": entity_id("g_", gkey, key), "key": qkey, "source": SOURCE,
                "question_type": c["type"], "template_id": c["template_id"], "template_family": c["family"],
                "template_version": TEMPLATE_VERSION, "params": c["params"], "world_id": wid, "arm_id": arm_id,
                "snapshot_turn": S, "horizon": h, "resolution_turn": T,
                "question": c["text"].replace("{T}", str(T)),
                "resolution_criteria": c["criteria"].replace("{T}", str(T)), "condition": None,
                "numeric": None if binary else {"value_type": "int", "unit": NUMERIC[c["metric"]][0],
                                                "quantile_levels": list(QUANTILE_LEVELS), "lower_bound": 0,
                                                "upper_bound": None}})
            outcomes = [c["resolve"](r["series"], T) for r in ok]
            resolutions.append({
                "id": qid, "source": SOURCE, "resolution_turn": T, "arm_id": arm_id, "n": len(outcomes),
                "continuations": used, "outcomes": outcomes,
                "q": sum(outcomes) / len(outcomes) if binary else None,
                "summary": None if binary else summary(outcomes)})
    files = {"arms.jsonl": _jsonl([arm]), "questions.jsonl": _jsonl(questions),
             "resolutions.jsonl": _jsonl(resolutions)}
    status, failure = "done", None
    max_failed = quality.get("max_failed_continuations_share")
    if max_failed is not None and len(failed) / n > max_failed:
        status, failure = "rejected", f"{len(failed)} of {n} continuations failed (max share {max_failed})"
    return files, {"status": status, "failure": failure, "n_questions": len(questions),
                   "n_continuations": len(ok), "n_failed": len(failed)}


def gen_resolve(ctx: JobContext, params: dict, d: str, config_sha256: str, quality: dict, batch_size: int) -> str:
    wid = params["world_id"]
    st = stage_status(ctx, wid)
    if st not in ("trunk", "resolve failed"):
        print(f"{wid}: {st or 'no trunk yet'}, skipped")
        return st or "missing"
    meter = ResourceMeter()
    manifest = ctx.manifest(round=d, world_id=wid, stage="resolve", config=round_config_path(d),
                            config_sha256=config_sha256, trunk=_read_json(ctx, trunk_marker(wid)))
    rows = read_batches(ctx, params, batch_size)
    if rows is None:
        ctx.log_failure(f"world {wid}", "a continuation batch is missing: run gen-freeciv-continuations")
        return "missing"
    try:
        state = _read_json(ctx, bank_path(wid, "aux/snapshot.json"))
        files, fields = build_resolution(params, state, rows, ctx.key, quality)
        for name, data in files.items():
            ctx.private.write(bank_path(wid, name), data, expect=ANY)
        trunk_outputs = list(TRUNK_FILES) + [f"aux/continuations/{b:04d}.jsonl.gz"
                                             for b in range(len(batches(params, batch_size)))]
        manifest.update(fields, outputs=trunk_outputs + list(files))
    except Exception as e:  # noqa: BLE001
        manifest.update(status="failed", failure=_reason(e), outputs=[])
    manifest["finished"], manifest["resources"] = now(), meter.usage()
    if manifest["status"] == "failed":  # aux/resolve.json only, so a rerun redoes it
        ctx.private.write(resolve_marker(wid), dumps(manifest), expect=ANY)
        ctx.log_failure(f"world {wid} resolve", manifest["failure"])
    else:  # manifest.json last; it wins over a failed resolve's marker
        ctx.private.write(bank_path(wid, "manifest.json"), dumps(manifest), expect=ANY)
        print(f"{wid}: {manifest['status']}, {manifest.get('n_questions')} questions")
    return manifest["status"]


# ---------------------------------------------------------------- jobs

DEFAULT_BATCH = 8


def _round_arg(p) -> None:
    p.add_argument("--round", required=True, metavar="D", help="round label (YYYY-MM-DD)")


def _batch_args(p) -> None:
    _round_arg(p)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH,
                   help="continuations per task (default: %(default)s); the same value for continuations and resolve")


def _cont_args(p) -> None:
    _batch_args(p)
    p.add_argument("--lanes", type=int, default=4, help="continuations run at once in a task (default: %(default)s)")


def _world_tasks(ctx: JobContext, args) -> int:
    return len(freeciv_worlds(ctx, args.round))


def _batch_tasks(ctx: JobContext, args) -> int:
    return len(batch_tasks(freeciv_worlds(ctx, args.round), args.batch_size))


@job("gen-freeciv-trunks", help="play the round's FreeCiv trunks to their snapshot and render the reports",
     args=_round_arg, image="freeciv", cpu="4", memory="8Gi", timeout=f"{TRUNK_TIMEOUT_S}s", max_retries=1,
     bank_job=True, tasks=_world_tasks)
def gen_freeciv_trunks_job(ctx: JobContext, args) -> None:
    deadline = task_deadline(TRUNK_TIMEOUT_S)
    quality, sha = round_quality(ctx, args.round)
    worlds = freeciv_worlds(ctx, args.round)
    failed = [w["world_id"] for w in worlds[ctx.task_index::ctx.task_count]
              if gen_trunk(ctx, w, args.round, sha, quality, deadline) == "failed"]
    if failed:
        raise GenFreecivError(f"{len(failed)} trunk(s) failed: {', '.join(failed)} (see their aux/trunk.json)")


@job("gen-freeciv-continuations", help="run the continuations of the round's FreeCiv worlds, a batch per task",
     args=_cont_args, image="freeciv", cpu="4", memory="8Gi", timeout=f"{CONTINUATIONS_TIMEOUT_S}s", max_retries=1,
     bank_job=True, tasks=_batch_tasks)
def gen_freeciv_continuations_job(ctx: JobContext, args) -> None:
    deadline = task_deadline(CONTINUATIONS_TIMEOUT_S)
    tasks = batch_tasks(freeciv_worlds(ctx, args.round), args.batch_size)
    bad = [f"{w['world_id']}/{b}" for w, b, r in tasks[ctx.task_index::ctx.task_count]
           if not gen_batch(ctx, w, b, r, args.lanes, deadline)]
    if bad:
        raise GenFreecivError(f"{len(bad)} batch(es) failed: {', '.join(bad)}")


@job("gen-freeciv-resolve", help="write the questions and resolutions of the round's FreeCiv worlds",
     args=_batch_args, image="freeciv", cpu="1", memory="2Gi", timeout="1800s", max_retries=1, bank_job=True,
     tasks=_world_tasks)
def gen_freeciv_resolve_job(ctx: JobContext, args) -> None:
    quality, sha = round_quality(ctx, args.round)
    worlds = freeciv_worlds(ctx, args.round)
    bad = [w["world_id"] for w in worlds[ctx.task_index::ctx.task_count]
           if gen_resolve(ctx, w, args.round, sha, quality, args.batch_size) in ("failed", "missing")]
    if bad:
        raise GenFreecivError(f"{len(bad)} world(s) not resolved: {', '.join(bad)}")
