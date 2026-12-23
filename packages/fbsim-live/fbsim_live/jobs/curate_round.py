"""curate-round: draw a round's questions from its worlds' bank folders and stage the question set (see the README)."""

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction

from fbsim_live.context import JobContext, ResourceMeter, dumps, now
from fbsim_live.ids import canonical_json
from fbsim_live.jobs import gen_freeciv
from fbsim_live.jobs.gen_micropolis import _jsonl
from fbsim_live.jobs.list_worlds import (
    bank_path,
    round_config_path,
    world_ids_path,
    world_params_path,
)
from fbsim_live.jobs.list_worlds import manifest_path as list_worlds_manifest_path
from fbsim_live.registry import job
from fbsim_live.roundcfg import BANDED, QBand, RoundConfig, Selection, load_round_config
from fbsim_live.scales import ScaleError, numeric_basis
from fbsim_live.storage import ABSENT, ANY, Conflict, Storage
from fbsim_live.worlds import SOURCES

JOB = "curate-round"
FINAL = ("done", "rejected", "failed")
DRAW_SEED_DERIVATION = ("each simulator's draw uses Python's random.Random seeded with the first 8 bytes, read as a"
                        " big-endian unsigned integer, of sha256(canonical_json([\"curate-round\", seed, simulator])),"
                        " seed being round.json's; candidates are sorted by id before any shuffle")
SUBJECT_PARAMS = ("civ", "other")  # the civilizations a FreeCiv question is about
# Fields copied from a bank question line into the public question set; nothing else is.
PUBLIC_FIELDS = ("id", "group_id", "source", "question_type", "question", "resolution_criteria", "background",
                 "world_id", "snapshot_turn", "horizon", "resolution_turn", "template_id", "condition", "numeric")


class CurateRoundError(RuntimeError):
    """The round cannot be curated (yet)."""


def manifest_path(d: str) -> str:
    return f"rounds/{d}/manifests/{JOB}.json"


def selection_path(d: str) -> str:
    return f"rounds/{d}/selection.jsonl"


def resolution_set_path(d: str) -> str:
    return f"rounds/{d}/resolutions_{d}.json"


def question_set_name(d: str) -> str:
    return f"questions_{d}_fbs.json"


def question_set_path(d: str) -> str:
    return f"rounds/{d}/{question_set_name(d)}"


def used_data_path(wid: str) -> str:
    return bank_path(wid, "used_data.json")


def _read_json(storage: Storage, path: str):
    got = storage.read(path)
    return None if got is None else json.loads(got[0])


def _read_jsonl(storage: Storage, path: str) -> list[dict]:
    got = storage.read(path)
    if got is None:
        raise CurateRoundError(f"{path} is missing")
    return [json.loads(line) for line in got[0].decode().splitlines() if line.strip()]


def draw_rng(seed: int, simulator: str) -> random.Random:
    """See DRAW_SEED_DERIVATION."""
    digest = hashlib.sha256(canonical_json(["curate-round", seed, simulator])).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


# ---------------------------------------------------------------- worlds


def world_rows(ctx: JobContext, d: str) -> list[dict]:
    """The round's worlds in round.json order: world_params plus the bank manifest's status (None without one;
    "failed" for a FreeCiv world whose trunk or resolve marker says failed)."""
    storage = ctx.private
    got = storage.read(world_ids_path(d))
    if got is None:
        raise CurateRoundError(f"{storage.root}/{world_ids_path(d)} does not exist: run list-worlds first")
    rows = []
    for wid in (json.loads(line) for line in got[0].decode().splitlines() if line.strip()):
        params = _read_json(storage, world_params_path(wid))
        if params is None:
            raise CurateRoundError(f"{world_params_path(wid)} is missing")
        status = (_read_json(storage, bank_path(wid, "manifest.json")) or {}).get("status")
        if status is None and params["source"] == gen_freeciv.SOURCE and gen_freeciv.stage_status(ctx, wid) in (
                "failed", "resolve failed"):
            status = "failed"  # a stage rerun overwrites the marker, so a fixable world can be fixed first
        rows.append({**params, "status": status})
    return sorted(rows, key=lambda r: r["order"])


def choose_worlds(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """The primaries in order, each failed or rejected one replaced by the next done spare of its simulator.

    Looks only at status. Returns (chosen worlds, replacements)."""
    if unfinished := [r for r in rows if r["status"] not in FINAL]:
        lines = [f"  {r['world_id']} ({r['source']} {r['role']}): {r['status'] or 'no manifest.json'}"
                 for r in unfinished]
        raise CurateRoundError(f"{len(unfinished)} world(s) of the round are not finished (done, rejected or failed);"
                               " run their generators first:\n" + "\n".join(lines))
    spares = defaultdict(list)
    for r in rows:
        if r["role"] == "spare":
            spares[r["source"]].append(r)
    chosen, replaced, short = [], [], Counter()
    for r in rows:
        if r["role"] != "primary":
            continue
        if r["status"] == "done":
            chosen.append(r)
            continue
        queue = spares[r["source"]]
        while queue and queue[0]["status"] != "done":  # a broken spare cannot replace anything
            queue.pop(0)
        if not queue:
            short[r["source"]] += 1
            continue
        s = queue.pop(0)
        chosen.append(s)
        replaced.append({"primary": r["world_id"], "status": r["status"], "spare": s["world_id"]})
    if short:
        need = Counter(r["source"] for r in rows if r["role"] == "primary")
        raise CurateRoundError("too few usable worlds after using the spares; a round is never curated smaller: "
                               + ", ".join(f"{sim} has {need[sim] - n} of {need[sim]}" for sim, n in sorted(short.items())))
    return chosen, replaced


# ---------------------------------------------------------------- pool


@dataclass
class Candidate:
    """A pool question and, after the draw, its record in selection.jsonl."""

    question: dict  # the bank's questions.jsonl line
    q: float | None
    stratum: list = field(default_factory=list)
    cell: list | None = None
    subject: list | None = None
    N: int = 0
    k: int = 0
    k_expected: Fraction = Fraction(0)
    S: int | None = None
    m: int | None = None
    pi: Fraction = Fraction(0)
    selected: bool = False

    @property
    def id(self) -> str:
        return self.question["id"]


def subject_of(question: dict) -> list:
    """The civilizations a question is about (empty for Micropolis and world-level FreeCiv questions)."""
    return sorted(v for k, v in question["params"].items() if k in SUBJECT_PARAMS)


def world_pool(storage: Storage, wid: str, sel: Selection) -> tuple[list[Candidate], Counter]:
    """A world's candidates after the exclusion rules, and how many each rule dropped."""
    res = {r["id"]: r for r in _read_jsonl(storage, bank_path(wid, "resolutions.jsonl"))}
    out, dropped = [], Counter()
    for q in _read_jsonl(storage, bank_path(wid, "questions.jsonl")):
        r = res[q["id"]]
        if q["condition"] is not None:
            dropped["conditional"] += 1
        elif q["question_type"] == "binary" and not sel.q_le < r["q"] < sel.q_ge:
            dropped["binary q excluded"] += 1
        elif q["question_type"] == "numeric" and len(set(r["outcomes"])) <= 1:
            dropped["numeric all equal"] += 1
        else:
            out.append(Candidate(question=q, q=r["q"]))
    return out, dropped


# ---------------------------------------------------------------- draw


def split_by_shares(n: int, bands: tuple[QBand, ...]) -> dict[str, int]:
    """n split in proportion to the band shares, largest remainders first (ties: lower band first)."""
    total = sum(Fraction(b.share) for b in bands)
    exact = {b.name: n * Fraction(b.share) / total for b in bands}
    out = {name: math.floor(x) for name, x in exact.items()}
    order = sorted(bands, key=lambda b: (-(exact[b.name] - out[b.name]), b.lo))
    for b in order[:n - sum(out.values())]:
        out[b.name] += 1
    return out


def water_fill(caps: dict, n: int) -> dict:
    """Expected count per cell: an even share of n, a cell never above its cap, the rest to the larger cells."""
    out, left, rest = {}, len(caps), Fraction(n)
    for cell, cap in sorted(caps.items(), key=lambda kv: (kv[1], kv[0])):
        share = rest / left
        if cap <= share:
            out[cell], rest, left = Fraction(cap), rest - cap, left - 1
        else:
            out[cell] = share
    return out


def srs(cands: list[Candidate], n: int, rng: random.Random, stratum: list) -> str | None:
    """A simple random sample of n: inclusion probability n/N. Returns a warning if the pool is short."""
    cands = sorted(cands, key=lambda c: c.id)
    k = min(n, len(cands))
    order = list(range(len(cands)))
    rng.shuffle(order)
    for c in cands:  # never reached with an empty pool
        c.stratum, c.N, c.k, c.k_expected, c.pi = stratum, len(cands), k, Fraction(k), Fraction(k, len(cands))
    for i in order[:k]:
        cands[i].selected = True
    return f"{'/'.join(stratum)}: {len(cands)} candidates for {n}, all taken" if len(cands) < n else None


def two_stage(cands: list[Candidate], n: int, rng: random.Random, stratum: list) -> list[str]:
    """Cells (world, family, horizon) share n evenly up to their number of subjects; in a cell a simple random
    sample of k of its S subjects, then one of the subject's m questions: inclusion probability E[k]/S/m.

    The cells left below their share each get floor(share), and a simple random sample of them one more, so
    E[k] is the share exactly. Returns warnings."""
    cells: dict[tuple, dict[tuple, list[Candidate]]] = defaultdict(lambda: defaultdict(list))
    for c in sorted(cands, key=lambda c: c.id):
        q = c.question
        cells[(q["world_id"], q["template_family"], q["horizon"])][tuple(subject_of(q))].append(c)
    caps = {cell: len(subjects) for cell, subjects in cells.items()}
    name, warnings = "/".join(stratum), []
    if sum(caps.values()) <= n:
        expected = {cell: Fraction(cap) for cell, cap in caps.items()}
        if sum(caps.values()) < n:
            total = sum(caps.values())
            warnings.append(f"{name}: {total} subjects for {n}: all {total} subjects taken (one question each)")
    else:
        expected = water_fill(caps, n)
        share = max(expected.values())
        if whole := sum(1 for cell, cap in caps.items() if cap < share):
            warnings.append(f"{name}: {whole} of {len(caps)} cells have fewer subjects than their share"
                            f" ({float(share):.3g}): all their subjects taken (one question each)")
    realized = {cell: math.floor(e) for cell, e in expected.items()}
    partial = sorted(cell for cell, e in expected.items() if e != realized[cell])
    for cell in rng.sample(partial, int(sum(expected.values()) - sum(realized.values()))):
        realized[cell] += 1
    for cell in sorted(cells):
        subjects = cells[cell]
        keys = sorted(subjects)
        n_cell = sum(len(v) for v in subjects.values())
        for key in keys:
            for c in subjects[key]:
                c.stratum, c.cell, c.subject = stratum, list(cell), list(key)
                c.N, c.k, c.k_expected, c.S, c.m = n_cell, realized[cell], expected[cell], len(keys), len(subjects[key])
                c.pi = expected[cell] / c.S / c.m
        rng.shuffle(keys)
        for key in keys[:realized[cell]]:
            subjects[key][rng.randrange(len(subjects[key]))].selected = True
    return warnings


def band_of(q: float, bands: tuple[QBand, ...]) -> QBand:
    return next(b for b in bands if b.lo < q <= b.hi)


def draw(pool: list[Candidate], cfg: RoundConfig) -> tuple[list[str], dict]:
    """Draw every simulator's questions in place; returns warnings and per-stratum counts."""
    sel, warnings, counts = cfg.selection, [], {}
    by_sim = defaultdict(list)
    for c in pool:
        by_sim[c.question["source"]].append(c)
    for sim in sorted(sel.n_questions):
        rng, n = draw_rng(cfg.seed, sim), sel.n_questions[sim]
        binary = [c for c in by_sim[sim] if c.question["question_type"] == "binary"]
        numeric = [c for c in by_sim[sim] if c.question["question_type"] == "numeric"]
        if sim in BANDED:
            bands = sel.q_bands[sim]
            targets = split_by_shares(n["binary"], bands)
            groups = [([sim, b.name], [c for c in binary if band_of(c.q, bands) is b], targets[b.name]) for b in bands]
            groups.append(([sim, "numeric"], numeric, n["numeric"]))
            for stratum, cands, target in groups:
                warnings += two_stage(cands, target, rng, stratum)
                counts["/".join(stratum)] = {"target": target, "pool": len(cands),
                                             "selected": sum(c.selected for c in cands)}
        else:
            for qtype, cands in (("binary", binary), ("numeric", numeric)):
                if w := srs(cands, n[qtype], rng, [sim, qtype]):
                    warnings.append(w)
                counts[f"{sim}/{qtype}"] = {"target": n[qtype], "pool": len(cands),
                                            "selected": sum(c.selected for c in cands)}
    return warnings, counts


# ---------------------------------------------------------------- outputs


def selection_line(c: Candidate, d: str) -> dict:
    q = c.question
    return {"id": c.id, "round": d, "world_id": q["world_id"], "source": q["source"],
            "question_type": q["question_type"], "template_id": q["template_id"],
            "template_family": q["template_family"], "horizon": q["horizon"], "stratum": c.stratum, "cell": c.cell,
            "subject": c.subject, "q": c.q, "N": c.N, "k": c.k, "k_expected": float(c.k_expected), "S": c.S,
            "m": c.m, "selected": c.selected, "inclusion_prob": float(c.pi)}


def resolution_entry(c: Candidate, r: dict, basis) -> dict:
    """basis: the world's scales.numeric_basis."""
    q = c.question
    binary = q["question_type"] == "binary"
    entry = {"id": c.id, "group_id": q["group_id"], "source": q["source"], "resolved_to": r["q"] if binary else None,
             "resolved": True, "question_type": q["question_type"], "template_id": q["template_id"],
             "template_family": q["template_family"], "world_id": q["world_id"], "arm_id": q["arm_id"],
             "horizon": q["horizon"], "resolution_turn": q["resolution_turn"], "condition_type": None,
             "stratum": c.stratum, "inclusion_prob": float(c.pi)}
    if not binary:
        scale, value = basis(q)
        entry |= {"quantile_levels": q["numeric"]["quantile_levels"], "scale": scale, "snapshot_value": value,
                  "summary": r["summary"]}
    return entry | {"n": r["n"], "continuations": r["continuations"], "outcomes": r["outcomes"]}


def public_question(q: dict) -> dict:
    """A question set line: the allowlisted fields only."""
    return {f: "N/A" if f == "background" else q[f] for f in PUBLIC_FIELDS}


def question_set(cfg_raw: dict, d: str, selected: list[Candidate], reports: dict[str, dict]) -> dict:
    sources = sorted({c.question["source"] for c in selected})
    return {"round": d, "forecast_due_date": cfg_raw["forecast_due_date"], "question_set": question_set_name(d),
            "sources": {s: SOURCES[s] for s in sources},
            "world_reports": [{"world_id": wid, "source": r["source"], "snapshot_turn": r["snapshot_turn"],
                               "text": r["text"]} for wid, r in sorted(reports.items())],
            "questions": [public_question(c.question) for c in selected]}


def write_once(storage: Storage, path: str, data: bytes) -> None:
    """Create path; on a rerun it may already hold exactly data."""
    try:
        storage.write(path, data, expect=ABSENT)
    except Conflict:
        got = storage.read(path)
        if got is None or got[0] != data:
            raise CurateRoundError(f"{path} already exists with different contents") from None


def claim(storage: Storage, wid: str, d: str, created: str) -> None:
    """Create bank/<wid>/used_data.json for round D; the same round's claim is accepted."""
    try:
        storage.write(used_data_path(wid), dumps({"world_id": wid, "round": d, "created": created}), expect=ABSENT)
    except Conflict:
        held = _read_json(storage, used_data_path(wid)) or {}
        if held.get("round") != d:
            raise CurateRoundError(f"world {wid} is already used by round {held.get('round')!r}") from None


# ---------------------------------------------------------------- job


def _args(p) -> None:
    p.add_argument("--round", required=True, metavar="D", help="round label (YYYY-MM-DD)")


def print_summary(root: str, d: str, m: dict | None) -> None:
    """The draw's result from a curate-round manifest: counts per stratum and warnings."""
    if m is None:
        print(f"{root}: round {d} has no {JOB} manifest")
        return
    if m["status"] != "done":
        print(f"{root}: {JOB} of round {d} is {m['status']}" + (f": {m['failure']}" if m.get("failure") else ""))
        return
    print(f"{root}: curated round {d}: {m['n_selected']} questions from {len(m['worlds'])} worlds")
    for s, c in m["counts"].items():
        print(f"  {s}: {c['selected']} of {c['pool']} (target {c['target']})")
    for w in m["warnings"]:
        print(f"  warning: {w}")


def _after_wait(ctx: JobContext, args) -> None:
    print_summary(ctx.private.root, args.round, _read_json(ctx.private, manifest_path(args.round)))


@job(JOB, help="draw the round's questions from its worlds and stage the question and resolution sets", args=_args,
     memory="1Gi", timeout="1800s", after_wait=_after_wait)
def curate_round_job(ctx: JobContext, args) -> None:
    was_done = (_read_json(ctx.private, manifest_path(args.round)) or {}).get("status") == "done"
    m = curate_round(ctx, args.round)
    if was_done:
        print(f"{ctx.private.root}: round {args.round} was curated by the run of {m['started']}; nothing written")
        return
    print_summary(ctx.private.root, args.round, m)


def curate_round(ctx: JobContext, d: str) -> dict:
    """Run curate-round for round D; returns the manifest (the earlier one if already done)."""
    storage, meter = ctx.private, ResourceMeter()
    got = storage.read(round_config_path(d))
    if got is None:
        raise CurateRoundError(f"{storage.root}/{round_config_path(d)} does not exist")
    config_sha256 = hashlib.sha256(got[0]).hexdigest()
    lw = _read_json(storage, list_worlds_manifest_path(d))
    if not lw or lw.get("status") != "done":
        raise CurateRoundError(f"list-worlds has not finished for round {d}: run it first")
    if lw.get("config_sha256") != config_sha256:
        raise CurateRoundError(f"round.json changed after list-worlds ran (sha256 {lw.get('config_sha256')}); "
                               "a round's config must not change once its worlds are listed")
    old = storage.read(manifest_path(d))
    old_m = json.loads(old[0]) if old else None
    if old_m and old_m.get("config_sha256") != config_sha256:
        raise CurateRoundError(f"round.json changed after {JOB} started (sha256 {old_m.get('config_sha256')})")
    if old_m and old_m.get("status") == "done":
        return old_m

    cfg = load_round_config(got[0], d)
    chosen, replaced = choose_worlds(world_rows(ctx, d))
    pool, dropped = [], Counter()
    for w in chosen:
        cands, drop = world_pool(storage, w["world_id"], cfg.selection)
        pool += cands
        dropped.update({f"{w['source']}/{k}": n for k, n in drop.items()})
    warnings, counts = draw(pool, cfg)
    selected = sorted((c for c in pool if c.selected), key=lambda c: c.id)
    for w in chosen:  # every claim is checked before anything is written
        held = _read_json(storage, used_data_path(w["world_id"]))
        if held and held.get("round") != d:
            raise CurateRoundError(f"world {w['world_id']} is already used by round {held.get('round')!r};"
                                   " nothing was written")

    outputs = [used_data_path(w["world_id"]) for w in chosen] + [
        selection_path(d), resolution_set_path(d), question_set_path(d)]
    manifest = ctx.manifest(
        round=d, config=round_config_path(d), config_sha256=config_sha256, finished=None, status="running",
        failure=None, draw_seed_derivation=DRAW_SEED_DERIVATION, selection=cfg.selection.as_json(),
        worlds=[w["world_id"] for w in chosen], replaced=replaced, excluded=dict(sorted(dropped.items())),
        counts=counts, n_selected=len(selected), warnings=warnings, outputs=outputs, resources=None)
    try:
        storage.write(manifest_path(d), dumps(manifest), expect=old[1] if old else ABSENT)
    except Conflict:
        raise CurateRoundError(f"{manifest_path(d)} changed meanwhile: is another {JOB} running for round {d}?") from None
    try:
        for w in chosen:
            claim(storage, w["world_id"], d, ctx.started)
        pool.sort(key=lambda c: c.id)
        write_once(storage, selection_path(d), _jsonl([selection_line(c, d) for c in pool]))
        by_world = defaultdict(list)
        for c in selected:
            by_world[c.question["world_id"]].append(c)
        entries, reports = {}, {}
        for wid, cs in by_world.items():
            res = {r["id"]: r for r in _read_jsonl(storage, bank_path(wid, "resolutions.jsonl"))}
            basis = numeric_basis(storage, cs[0].question["source"], wid)
            entries |= {c.id: resolution_entry(c, res[c.id], basis) for c in cs}
            reports[wid] = _read_json(storage, bank_path(wid, "world_report.json"))
        cfg_raw = json.loads(got[0])
        write_once(storage, resolution_set_path(d), dumps({
            "round": d, "forecast_due_date": cfg_raw["forecast_due_date"], "question_set": question_set_name(d),
            "resolutions": [entries[c.id] for c in selected]}))
        write_once(storage, question_set_path(d), dumps(question_set(cfg_raw, d, selected, reports)))
    except (CurateRoundError, ScaleError, Conflict) as e:
        manifest.update(status="failed", failure=str(e), finished=now(), resources=meter.usage())
        storage.write(manifest_path(d), dumps(manifest), expect=ANY)
        raise CurateRoundError(f"{e}\nsome files may have been written; fix the cause and rerun") from e
    manifest.update(status="done", finished=now(), resources=meter.usage())
    storage.write(manifest_path(d), dumps(manifest), expect=ANY)
    return manifest
