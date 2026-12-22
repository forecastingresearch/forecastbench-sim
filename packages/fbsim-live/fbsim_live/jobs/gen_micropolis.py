"""gen-micropolis: simulate each Micropolis world of a round into its bank folder.

One task per world. A folder whose manifest says done or rejected is skipped; a failed or unfinished one is
redone from scratch. The manifest is written last.
"""

import gzip
import hashlib
import hmac
import json
import os
import re
from collections.abc import Iterable, Sequence
from itertools import count

from fbsim_live.context import JobContext, ResourceMeter, dumps, now
from fbsim_live.ids import canonical_json, entity_id
from fbsim_live.jobs.list_worlds import (
    bank_path,
    round_config_path,
    world_ids_path,
    world_params_path,
)
from fbsim_live.registry import job
from fbsim_live.storage import ANY
from fbsim_live.worlds import (
    MICROPOLIS_REPORT_DEFAULTS,
    MIN_TRUNK_SEED,
    MicropolisWorld,
)

JOB = "gen-micropolis"
SOURCE = "micropolis"
DEFINITION_VERSION = 1
TEMPLATE_VERSION = 1
RENDERER_VERSION = 3  # 2: no City line; 3: "Current turn" first, sentence-case labels, no roadTotal
QUANTILE_LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
SEED_DERIVATION = ("seed i of an arm: the first 4 bytes of the 32-byte digest"
                   " HMAC-SHA256(K, canonical_json([world_key, arm, i, attempt])), read as a big-endian unsigned"
                   " integer with the top bit cleared (31 bits). K is the secret id key; world_key is the world's"
                   " definition (world_params.json \"key\": simulator, trunk fields including the trunk seed,"
                   " snapshot turn); canonical_json is the one entity ids use; attempt is 0, or the first one giving"
                   " a seed not already used in the arm")
# Binary templates about the state at turn T (compared with now where the question says so), not events in S+1..T.
STATE_TEMPLATES = frozenset({"A7", "A8", "A10", "A12", "A13", "A14", "A15", "A16", "A25"})
CHECKPOINT_TEMPLATES = frozenset({"A9", "A24"})  # read at the yearly checkpoints in S+1..T
OUTPUTS = ("arms.jsonl", "world_report.json", "questions.jsonl", "resolutions.jsonl",
           "aux/trunk_log.jsonl.gz", "aux/trunk_events.jsonl.gz", "aux/continuation_series.jsonl.gz")


class GenMicropolisError(RuntimeError):
    """A world cannot be generated as configured."""


def continuation_seeds(key: bytes, world_key: dict, arm: str, n: int) -> list[int]:
    """n distinct engine seeds (31 bits) for an arm of the world world_key, keyed with K; see SEED_DERIVATION."""
    seen: set[int] = set()
    out = []
    for i in range(n):
        for attempt in count():
            digest = hmac.new(key, canonical_json([world_key, arm, i, attempt]), hashlib.sha256).digest()
            seed = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
            if seed not in seen:
                break
        seen.add(seed)
        out.append(seed)
    return out


def seeds_in_text(text: str, seeds: Iterable[int]) -> list[int]:
    """Seeds of at least MIN_TRUNK_SEED that appear in text as a whole number, plain or with thousands commas.

    Shorter seeds are skipped: they cannot be told apart from ordinary numbers in a report."""
    found = []
    for s in sorted(set(seeds)):
        if s >= MIN_TRUNK_SEED and any(re.search(rf"(?<![\d,]){re.escape(form)}(?!\d|,\d)", text)
                                       for form in (str(s), f"{s:,}")):
            found.append(s)
    return found


def _jsonl(rows: Sequence[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def _read_json(ctx: JobContext, path: str) -> dict | None:
    got = ctx.private.read(path)
    return None if got is None else json.loads(got[0])


def micropolis_worlds(ctx: JobContext, d: str) -> list[dict]:
    """world_params of the round's Micropolis worlds, in world_ids.jsonl order."""
    got = ctx.private.read(world_ids_path(d))
    if got is None:
        raise GenMicropolisError(f"{ctx.private.root}/{world_ids_path(d)} does not exist: run list-worlds first")
    out = []
    for wid in (json.loads(line) for line in got[0].decode().splitlines() if line.strip()):
        params = _read_json(ctx, world_params_path(wid))
        if params is None:
            raise GenMicropolisError(f"{world_params_path(wid)} is missing")
        if params["source"] == SOURCE:
            out.append(params)
    return out


def check_settings(settings: dict) -> None:
    """The round config's checks (list-worlds ran them), again before simulating."""
    if settings["interventions"]:
        raise GenMicropolisError("interventions are not supported yet: base arm only")
    try:
        MicropolisWorld.check_settings(settings)
    except ValueError as e:
        raise GenMicropolisError(f"settings.{e}") from None


def numeric_block(metric: str) -> dict:
    return {"value_type": "int", "unit": "residents" if metric == "cityPop" else None,
            "quantile_levels": list(QUANTILE_LEVELS), "lower_bound": 0, "upper_bound": None}


def candidate_templates(templates, censor_funds: bool) -> list[dict]:
    """Binary and numeric templates asked of every world: {template_id, family, type, qid or metric, text}."""
    from micropolis_world.binary_questions import QUESTIONS
    from micropolis_world.natcond import FAMILY
    from micropolis_world.templates import asked_templates

    out = [{"template_id": f"{SOURCE}.{q.qid}", "family": FAMILY[q.qid], "type": "binary", "qid": q.qid,
            "text": q.text} for q in QUESTIONS]
    out += [{"template_id": f"{SOURCE}.{t.signal_name}", "family": t.signal_name, "type": "numeric",
             "metric": t.signal_name, "text": t.question_template} for t in asked_templates(censor_funds)]
    if templates != "all":
        known = {t["template_id"] for t in out}
        if unknown := sorted(set(templates) - known):
            raise GenMicropolisError(f"settings.templates: unknown template ids {unknown}")
        out = [t for t in out if t["template_id"] in set(templates)]
    return out


def question_text(t: dict, resolution_turn: int) -> str:
    return (t["text"].replace("{HORIZON}", str(resolution_turn)) if t["type"] == "binary"
            else t["text"].format(resolution_turn=resolution_turn))


def resolution_criteria(t: dict, snapshot_turn: int, resolution_turn: int) -> str:
    if t["type"] == "binary" and t["qid"] in STATE_TEMPLATES:
        return (f"Resolves Yes if this holds for the city's state at the end of turn {resolution_turn}, as recorded"
                f" by the Micropolis engine, compared where the question says so with its state at turn"
                f" {snapshot_turn} (the current turn); otherwise No.")
    if t["type"] == "binary" and t["qid"] in CHECKPOINT_TEMPLATES:
        return (f"Resolves Yes if this holds at a yearly checkpoint (a turn that is a multiple of 48) from turn"
                f" {snapshot_turn + 1} to {resolution_turn}, inclusive, as recorded by the Micropolis engine;"
                " otherwise No.")
    if t["type"] == "binary":
        return (f"Resolves Yes if this happens in the simulation's turns {snapshot_turn + 1} to {resolution_turn}, "
                "inclusive, as recorded by the Micropolis engine; otherwise No.")
    return f"Resolves to the value the Micropolis engine reports at the end of turn {resolution_turn}."


def summary(values: list[float]) -> dict:
    import numpy as np

    return {"mean": float(np.mean(values)),
            "quantiles": {str(q): float(np.quantile(values, q)) for q in QUANTILE_LEVELS}}


def build_world(ctx: JobContext, params: dict, workers: int, quality: dict) -> tuple[dict[str, bytes], dict]:
    """Simulate one world; returns its files and manifest fields (status, failure, counts)."""
    from micropolis_world.live import run_world
    from micropolis_world.report import render_world_report

    key, settings, wid = params["key"], params["settings"], params["world_id"]
    S, horizons, n = params["snapshot_turn"], sorted(settings["horizons"]), settings["n_continuations"]
    check_settings(settings)
    report = {**MICROPOLIS_REPORT_DEFAULTS, **settings["report"]}
    templates = candidate_templates(settings["templates"], report["censor_funds"])
    numeric_metrics = [t["metric"] for t in templates if t["type"] == "numeric"]

    arm_id = entity_id("a_", {"kind": "arm", "version": DEFINITION_VERSION, "world_id": wid, "intervention": None},
                       ctx.key)
    seeds = continuation_seeds(ctx.key, key, "base", n)
    run = run_world(key["city"], key["trunk_seed"], key["disasters"], key["game_level"], S, horizons, seeds,
                    numeric_metrics, workers=workers)

    text = render_world_report(
        run.trunk_log, run.trunk_events, None, key["disasters"], S, report["history_freq"],
        history_length=report["history_length"], report_effectiveness=report["effectiveness"],
        censor_city_funds=report["censor_funds"], report_census=report["census"])
    if leaked := seeds_in_text(text, [key["trunk_seed"], *seeds]):
        raise GenMicropolisError(f"the world report contains a seed ({leaked[0]})")

    ok = [i for i in range(len(run.seeds)) if i not in run.failed]
    if not ok:  # nothing to resolve from: a failure to retry, not a world to reject
        raise GenMicropolisError(f"all {n} continuations failed, e.g. {next(iter(run.failed.values()))}")
    used = ok if run.failed else None  # the continuations behind every outcome list; None: all of them
    questions, resolutions = [], []
    for h in horizons:
        T = S + h
        for t in templates:
            qkey = {"kind": "question", "version": DEFINITION_VERSION, "world_id": wid, "template_id": t["template_id"],
                    "template_version": TEMPLATE_VERSION, "params": {}, "horizon": h, "condition": None}
            gkey = {k: v for k, v in qkey.items() if k != "horizon"} | {"kind": "question_group"}
            qid = entity_id("q_", qkey, ctx.key)
            binary = t["type"] == "binary"
            questions.append({
                "id": qid, "group_id": entity_id("g_", gkey, ctx.key), "key": qkey, "source": SOURCE,
                "question_type": "binary" if binary else "numeric", "template_id": t["template_id"],
                "template_family": t["family"], "template_version": TEMPLATE_VERSION, "params": {},
                "world_id": wid, "arm_id": arm_id, "snapshot_turn": S, "horizon": h, "resolution_turn": T,
                "question": question_text(t, T), "resolution_criteria": resolution_criteria(t, S, T),
                "condition": None, "numeric": None if binary else numeric_block(t["metric"])})
            outcomes = ([int(run.answers[h][i][t["qid"]]) for i in ok] if binary
                        else [run.values[h][t["metric"]][i] for i in ok])
            resolutions.append({
                "id": qid, "source": SOURCE, "resolution_turn": T, "arm_id": arm_id, "n": len(outcomes),
                "continuations": used, "outcomes": outcomes,
                "q": sum(outcomes) / len(outcomes) if binary else None,
                "summary": None if binary else summary(outcomes)})

    n_failed = len(run.failed)
    arm = {"arm_id": arm_id, "world_id": wid, "snapshot_turn": S, "intervention": None, "n": len(ok),
           "seeds": {"derivation": SEED_DERIVATION, "first": 0, "count": n}, "n_failed": n_failed,
           "failed": [{"index": i, "seed": run.seeds[i], "reason": r} for i, r in sorted(run.failed.items())],
           "notes": []}
    files = {
        "arms.jsonl": _jsonl([arm]),
        "world_report.json": dumps({"world_id": wid, "source": SOURCE, "snapshot_turn": S, "variant": report["variant"],
                                    "renderer_version": RENDERER_VERSION, "format": "text/plain", "text": text}),
        "questions.jsonl": _jsonl(questions),
        "resolutions.jsonl": _jsonl(resolutions),
        "aux/trunk_log.jsonl.gz": gzip.compress(_jsonl(run.trunk_log), mtime=0),
        "aux/trunk_events.jsonl.gz": gzip.compress(_jsonl(run.trunk_events), mtime=0),
        "aux/continuation_series.jsonl.gz": gzip.compress(_jsonl(
            [{"index": i, "seed": s, "first_turn": S + 1, **series}
             for i, (s, series) in enumerate(zip(run.seeds, run.series, strict=True)) if series is not None]),
            mtime=0),
    }
    status, failure = "done", None
    max_failed = quality.get("max_failed_continuations_share")
    if max_failed is not None and n_failed / n > max_failed:
        status, failure = "rejected", f"{n_failed} of {n} continuations failed (max share {max_failed})"
    return files, {"status": status, "failure": failure, "n_questions": len(questions),
                   "n_continuations": len(ok), "n_failed": n_failed, "game_level": run.game_level}


def gen_world(ctx: JobContext, params: dict, d: str, config_sha256: str, workers: int, quality: dict) -> dict:
    """Generate one world unless it is done or rejected; any error gives a failed manifest, not a missing one."""
    from micropolis_world.continuous_eval import engine_commit_note

    wid = params["world_id"]
    old = _read_json(ctx, bank_path(wid, "manifest.json"))
    if old and old.get("status") in ("done", "rejected"):
        print(f"{wid}: already {old['status']}, skipped")
        return old
    meter = ResourceMeter()
    manifest = ctx.manifest(round=d, world_id=wid, engine_version=None,
                            config=round_config_path(d), config_sha256=config_sha256)
    try:
        manifest["engine_version"] = engine_commit_note()  # raises without the engine installed
        files, fields = build_world(ctx, params, workers, quality)
        for name, data in files.items():
            ctx.private.write(bank_path(wid, name), data, expect=ANY)
        manifest.update(fields, outputs=list(files))
    except Exception as e:  # noqa: BLE001  (recorded in the manifest; the job then exits nonzero)
        reason = str(e) if isinstance(e, GenMicropolisError) else f"{type(e).__name__}: {e}"
        manifest.update(status="failed", failure=reason, outputs=[])
    manifest["finished"] = now()
    manifest["resources"] = meter.usage()
    ctx.private.write(bank_path(wid, "manifest.json"), dumps(manifest), expect=ANY)
    if manifest["status"] == "failed":
        ctx.log_failure(f"world {wid} ({params['key']['city']})", manifest["failure"])
    else:
        print(f"{wid} ({params['key']['city']}): {manifest['status']}, {manifest.get('n_questions')} questions")
    return manifest


def _args(p) -> None:
    p.add_argument("--round", required=True, metavar="D", help="round label (YYYY-MM-DD)")
    p.add_argument("--workers", type=int, default=None,
                   help="engine processes per world (default: the CPUs available to this process)")


def _tasks(ctx: JobContext, args) -> int:
    return len(micropolis_worlds(ctx, args.round))


def _cpus() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


@job(JOB, help="simulate the round's Micropolis worlds into their bank folders", args=_args, image="micropolis",
     # Sized from 3 worlds x 1,000 continuations x 4 horizons on dev: 50-82 s per world, peak 1.3 GiB.
     cpu="4", memory="2Gi", timeout="900s", max_retries=1, bank_job=True, tasks=_tasks)
def gen_micropolis_job(ctx: JobContext, args) -> None:
    d = args.round
    got = ctx.private.read(round_config_path(d))
    if got is None:
        raise GenMicropolisError(f"{ctx.private.root}/{round_config_path(d)} does not exist")
    quality = json.loads(got[0]).get("quality_filter", {}).get(SOURCE, {})
    worlds = micropolis_worlds(ctx, d)
    config_sha256, workers = hashlib.sha256(got[0]).hexdigest(), args.workers or _cpus()
    failed = [params["world_id"] for params in worlds[ctx.task_index::ctx.task_count]
              if gen_world(ctx, params, d, config_sha256, workers, quality)["status"] == "failed"]
    if failed:
        raise GenMicropolisError(f"{len(failed)} world(s) failed: {', '.join(failed)} (see their manifest.json)")
