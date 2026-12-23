"""publish-questions: check a round's staged question set, write its review page, and publish it once approved."""

import datetime as dt
import hashlib
import json
import math
import re
import shlex
import subprocess
from collections import Counter
from dataclasses import dataclass

from fbsim_live.admin import confirm
from fbsim_live.context import JobContext, dumps, now
from fbsim_live.golden import golden_trunk_error
from fbsim_live.jobs.curate_round import (
    PUBLIC_FIELDS,
    question_set_name,
    question_set_path,
    resolution_set_path,
    selection_path,
    used_data_path,
)
from fbsim_live.jobs.curate_round import manifest_path as curate_manifest_path
from fbsim_live.jobs.gen_micropolis import continuation_seeds
from fbsim_live.jobs.list_worlds import (
    bank_path,
    ledger_path,
    round_config_path,
    world_params_path,
)
from fbsim_live.jobs.list_worlds import manifest_path as list_worlds_manifest_path
from fbsim_live.paper_trunks import paper_trunk_error
from fbsim_live.registry import job
from fbsim_live.storage import ABSENT, ANY, Conflict, Storage
from fbsim_live.worlds import MIN_TRUNK_SEED, SOURCES

JOB = "publish-questions"
WAITING = "waiting for approval"
TOP_FIELDS = ("round", "forecast_due_date", "question_set", "sources", "world_reports", "questions")
REPORT_FIELDS = ("world_id", "source", "snapshot_turn", "text")
NUMERIC_FIELDS = ("value_type", "unit", "quantile_levels", "lower_bound", "upper_bound")
# Keys that hold private data wherever they appear in a bank or round file; none may appear in the public file.
PRIVATE_KEYS = ("key", "arm_id", "trunk_id", "q", "outcomes", "inclusion_prob", "seed", "seeds", "trunk_seed",
                "params", "stratum", "resolved_to", "summary", "selected", "continuations")
OPS = {"==": lambda v, t: v == t, "<=": lambda v, t: v <= t, ">=": lambda v, t: v >= t}
TOLERANCE = 1e-9
WORLD_ID = re.compile(r"w_[a-z0-9]+")


class PublishQuestionsError(RuntimeError):
    """The round cannot be checked or published (yet)."""


def manifest_path(d: str) -> str:
    return f"rounds/{d}/manifests/{JOB}.json"


def checks_path(d: str) -> str:
    return f"rounds/{d}/checks.json"


def details_path(d: str, name: str) -> str:
    return f"rounds/{d}/checks/{name}.jsonl"


def review_path(d: str, name: str = "index.html") -> str:
    return f"rounds/{d}/review/{name}"


def approval_path(d: str) -> str:
    return f"rounds/{d}/approval.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_today() -> str:
    return dt.datetime.now(dt.UTC).date().isoformat()


def _read_json(storage: Storage, path: str):
    got = storage.read(path)
    return None if got is None else json.loads(got[0])


def _read_jsonl(storage: Storage, path: str) -> list[dict] | None:
    got = storage.read(path)
    return None if got is None else [json.loads(x) for x in got[0].decode().splitlines() if x.strip()]


# ---------------------------------------------------------------- inputs


@dataclass
class RoundData:
    """Everything the checks read: the round's private files and its used worlds' bank files."""

    d: str
    cfg: dict
    config_sha256: str
    staged: bytes
    qset: dict | None  # None if the staged file does not parse
    selection: list[dict]
    resolution_set: dict
    worlds: list[dict]  # per used world: world_id, params, manifest, arms (bank files; None if missing)

    @property
    def staged_sha256(self) -> str:
        return sha256(self.staged)


def load_round(storage: Storage, d: str) -> RoundData:
    """Read the round's files; a curate-round that is not done, or a changed round.json, stops here."""
    got = storage.read(round_config_path(d))
    if got is None:
        raise PublishQuestionsError(f"{storage.root}/{round_config_path(d)} does not exist")
    config_sha256 = sha256(got[0])
    for job_name, path in (("list-worlds", list_worlds_manifest_path(d)), ("curate-round", curate_manifest_path(d))):
        m = _read_json(storage, path)
        if not m or m.get("status") != "done":
            raise PublishQuestionsError(f"{job_name} has not finished for round {d}: run it first")
        if m.get("config_sha256") != config_sha256:
            raise PublishQuestionsError(f"round.json changed after {job_name} ran (sha256 {m.get('config_sha256')});"
                                        " a round's config must not change once its worlds are listed")
    curated = _read_json(storage, curate_manifest_path(d))
    staged = storage.read(question_set_path(d))
    selection = _read_jsonl(storage, selection_path(d))
    resolution_set = _read_json(storage, resolution_set_path(d))
    if staged is None or selection is None or resolution_set is None:
        raise PublishQuestionsError(f"curate-round's outputs for round {d} are incomplete: rerun it")
    try:
        qset = json.loads(staged[0])
    except (json.JSONDecodeError, UnicodeDecodeError):
        qset = None
    worlds = []
    for wid in curated["worlds"]:
        worlds.append({"world_id": wid, "params": _read_json(storage, world_params_path(wid)),
                       "manifest": _read_json(storage, bank_path(wid, "manifest.json")),
                       "arms": _read_jsonl(storage, bank_path(wid, "arms.jsonl")) or []})
    return RoundData(d=d, cfg=json.loads(got[0]), config_sha256=config_sha256, staged=staged[0], qset=qset,
                     selection=selection, resolution_set=resolution_set, worlds=worlds)


# ---------------------------------------------------------------- checks


def check(name: str, group: str, value, op: str, threshold, rows: list[dict]) -> tuple[dict, list[dict]]:
    """A checks.json entry (details is filled in when written) and its failing rows."""
    return ({"name": name, "group": group, "blocking": True, "value": value, "op": op, "threshold": threshold,
             "passed": OPS[op](value, threshold), "details": None}, rows)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _objects(qset, field: str) -> list[dict]:
    """The objects in a list field of a parsed question set; [] if it is not a list."""
    items = qset.get(field) if isinstance(qset, dict) else None
    return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []


def _sources(qset) -> dict:
    s = qset.get("sources") if isinstance(qset, dict) else None
    return s if isinstance(s, dict) else {}


def _question_problems(q: dict) -> list[str]:
    """Missing allowlisted fields and invalid values of a public question line."""
    out = [f"missing {f}" for f in PUBLIC_FIELDS if f not in q]
    if out:
        return out
    for f, prefix in (("id", "q_"), ("group_id", "g_"), ("world_id", "w_")):
        if not (isinstance(q[f], str) and q[f].startswith(prefix)):
            out.append(f"{f} is not a {prefix}... id")
    if q["source"] not in SOURCES:
        out.append(f"unknown source {q['source']!r}")
    elif not (isinstance(q["template_id"], str) and q["template_id"].startswith(f"{q['source']}.")):
        out.append(f"template_id {q['template_id']!r} is not one of {q['source']}'s")
    if q["question_type"] not in ("binary", "numeric"):
        out.append(f"question_type {q['question_type']!r}")
    for f in ("question", "resolution_criteria", "background"):
        if not (isinstance(q[f], str) and q[f].strip()):
            out.append(f"{f} is not a non-empty string")
    if not all(_is_int(q[f]) for f in ("snapshot_turn", "horizon", "resolution_turn")):
        out.append("snapshot_turn, horizon and resolution_turn must be integers")
    elif q["horizon"] <= 0 or q["resolution_turn"] != q["snapshot_turn"] + q["horizon"]:
        out.append("resolution_turn is not snapshot_turn + horizon (horizon > 0)")
    if q["condition"] is not None:
        out.append("condition is not null (no conditional questions are drawn yet)")
    num = q["numeric"]
    if q["question_type"] == "binary" and num is not None:
        out.append("a binary question has a numeric block")
    if q["question_type"] == "numeric":
        if not isinstance(num, dict) or any(f not in num for f in NUMERIC_FIELDS):
            out.append(f"numeric must be an object with {list(NUMERIC_FIELDS)}")
        else:
            lv = num["quantile_levels"]
            if not (isinstance(lv, list) and lv and all(isinstance(x, int | float) and 0 < x < 1 for x in lv)
                    and lv == sorted(set(lv))):
                out.append("numeric.quantile_levels must be increasing numbers in (0, 1)")
    return out


def schema_checks(data: RoundData) -> list:
    qs, cfg, d = data.qset, data.cfg, data.d
    valid, matches, dups, reports = [], [], [], []
    if not isinstance(qs, dict):
        valid.append({"problem": "the staged question set is not a JSON object"})
        return [check("schema.valid", "schema", len(valid), "==", 0, valid)]
    types = {"round": str, "forecast_due_date": str, "question_set": str, "sources": dict, "world_reports": list,
             "questions": list}
    valid += [{"problem": f"top-level {f} is missing or not a {t.__name__}"} for f, t in types.items()
              if not isinstance(qs.get(f), t)]
    for s, block in _sources(qs).items():
        if s not in SOURCES or not isinstance(block, dict) or any(f not in block for f in SOURCES[s]):
            valid.append({"source": s, "problem": "unknown source or missing fields in its sources block"})
    questions, rlist = _objects(qs, "questions"), _objects(qs, "world_reports")
    if isinstance(qs.get("questions"), list) and len(questions) != len(qs["questions"]):
        valid.append({"problem": "a question line is not an object"})
    if isinstance(qs.get("world_reports"), list) and len(rlist) != len(qs["world_reports"]):
        valid.append({"problem": "a world report is not an object"})
    for q in questions:
        valid += [{"id": q.get("id"), "problem": p} for p in _question_problems(q)]
        if q.get("source") in SOURCES and q["source"] not in _sources(qs):
            valid.append({"id": q.get("id"), "problem": f"source {q['source']!r} has no sources block"})
    for r in rlist:
        if any(f not in r for f in REPORT_FIELDS) or not (isinstance(r["text"], str) and r["text"].strip()):
            valid.append({"world_id": r.get("world_id"), "problem": f"a world report needs {list(REPORT_FIELDS)}"
                                                                    " and a non-empty text"})
    want = {"round": d, "forecast_due_date": cfg.get("forecast_due_date"), "question_set": question_set_name(d)}
    matches += [{"field": f, "value": qs.get(f), "expected": v} for f, v in want.items() if qs.get(f) != v]
    for kind, values in (("question id", [q.get("id") for q in questions]),
                         ("world report", [r.get("world_id") for r in rlist])):
        dups += [{"kind": kind, "id": i, "count": n} for i, n in Counter(values).items() if n > 1]
    by_report = {r.get("world_id"): r for r in rlist}
    used = {w["world_id"]: w for w in data.worlds}
    for q in questions:
        r = by_report.get(q.get("world_id"))
        if r is None:
            reports.append({"id": q.get("id"), "world_id": q.get("world_id"), "problem": "no world report"})
        elif q.get("snapshot_turn") != r.get("snapshot_turn") or q.get("source") != r.get("source"):
            reports.append({"id": q.get("id"), "world_id": q.get("world_id"),
                            "problem": "snapshot_turn or source differs from its world report"})
        if q.get("world_id") not in used:
            reports.append({"id": q.get("id"), "world_id": q.get("world_id"), "problem": "not a world of the round"})
    asked = {q.get("world_id") for q in questions}
    reports += [{"world_id": w, "problem": "a world report with no question"} for w in by_report if w not in asked]
    return [check("schema.valid", "schema", len(valid), "==", 0, valid),
            check("schema.matches_round", "schema", len(matches), "==", 0, matches),
            check("schema.ids_unique", "schema", len(dups), "==", 0, dups),
            check("schema.world_reports", "schema", len(reports), "==", 0, reports)]


def simulation_checks(data: RoundData) -> list:
    out, not_done = [], []
    shares: dict[str, list[tuple[float, str]]] = {}
    for w in data.worlds:
        status = (w["manifest"] or {}).get("status")
        if status != "done":
            not_done.append({"world_id": w["world_id"], "status": status})
        ok = sum(a.get("n", 0) for a in w["arms"])
        failed = sum(a.get("n_failed", 0) for a in w["arms"])
        source = (w["params"] or {}).get("source")
        shares.setdefault(source, []).append((failed / (ok + failed) if ok + failed else 1.0, w["world_id"]))
    out.append(check("health.worlds_done", "simulation", len(not_done), "==", 0, not_done))
    for source in sorted(s for s in shares if s):
        limit = data.cfg.get("quality_filter", {}).get(source, {}).get("max_failed_continuations_share")
        worst = max(s for s, _ in shares[source])
        rows = [{"world_id": wid, "failed_share": s, "max": limit} for s, wid in shares[source]
                if limit is None or s > limit]
        out.append(check(f"health.failed_continuations_share_max.{source}", "simulation", worst, "<=",
                         1.0 if limit is None else limit, rows))
    return out


def quantile(values: list[float], level: float) -> float:
    """numpy's default (linear) quantile, as gen-* computes summaries."""
    xs = sorted(values)
    pos = (len(xs) - 1) * level
    lo = math.floor(pos)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (pos - lo)


def _close(a, b) -> bool:
    return isinstance(a, int | float) and math.isclose(a, b, rel_tol=TOLERANCE, abs_tol=TOLERANCE)


def resolution_checks(data: RoundData) -> list:
    entries = data.resolution_set.get("resolutions") or []
    qids = [q.get("id") for q in _objects(data.qset, "questions")]
    rids = [e.get("id") for e in entries]
    sids = [r["id"] for r in data.selection if r.get("selected")]
    match = []
    for name, ids in (("resolution set", rids), ("selection.jsonl", sids)):
        have, want = Counter(ids), Counter(qids)
        match += [{"id": i, "in": name, "count": have[i], "in_question_set": want[i]}
                  for i in sorted(set(have) | set(want), key=str) if have[i] != want[i]]
    outcomes, binary, numeric, scales = [], [], [], []
    for e in entries:
        out, n = e.get("outcomes"), e.get("n")
        if not isinstance(out, list) or len(out) != n or not n or any(x is None for x in out):
            outcomes.append({"id": e.get("id"), "n": n, "problem": "outcomes missing, of length other than n,"
                                                                   " or with nulls"})
            continue
        if e.get("question_type") == "binary":
            q = e.get("resolved_to")
            if any(x not in (0, 1) for x in out):
                binary.append({"id": e["id"], "problem": "an outcome is not 0 or 1"})
            elif not _close(q, sum(out) / n):
                binary.append({"id": e["id"], "resolved_to": q, "mean": sum(out) / n, "problem": "q is not the mean"})
            elif q in (0, 1):
                binary.append({"id": e["id"], "resolved_to": q, "problem": "q is 0 or 1"})
        else:
            s, levels = e.get("summary") or {}, e.get("quantile_levels") or []
            qs = s.get("quantiles") or {}
            bad = not _close(s.get("mean"), sum(out) / n) or set(qs) != {str(x) for x in levels} or not all(
                _close(qs[str(x)], quantile(out, x)) for x in levels)
            if bad:
                numeric.append({"id": e["id"], "summary": s, "problem": "the summary does not match the outcomes"})
            scale, value = e.get("scale"), e.get("snapshot_value")
            if not isinstance(scale, (int, float)) or scale <= 0 or not isinstance(value, (int, float)):
                scales.append({"id": e["id"], "scale": scale, "snapshot_value": value})
    return [check("resolution.ids_match", "resolution", len(match), "==", 0, match),
            check("resolution.outcomes_complete", "resolution", len(outcomes), "==", 0, outcomes),
            check("resolution.binary_q", "resolution", len(binary), "==", 0, binary),
            check("resolution.numeric_summary", "resolution", len(numeric), "==", 0, numeric),
            check("resolution.numeric_scale", "resolution", len(scales), "==", 0, scales)]


RUN = re.compile(r"[\d,]+")
PLAIN = re.compile(r"\d+(?!\d|,\d)")
GROUPED = re.compile(r"\d{1,3}(?:,\d{3})+(?!\d|,\d)")


def numbers_in_text(text: str) -> set[int]:
    """Every whole number in text, plain or with thousands commas: the matches of gen_micropolis.seeds_in_text."""
    out = set()
    for m in RUN.finditer(text):
        for pattern in (PLAIN, GROUPED):
            if g := pattern.match(m.group()):
                out.add(int(g.group().replace(",", "")))
    return out


def _walk(obj, path: str = "$"):
    """(path, key) of every dict key in a JSON value."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")


def leakage_checks(data: RoundData, key: bytes) -> list:
    text = data.staged.decode("utf-8", errors="replace")
    numbers = numbers_in_text(text)
    seeds = []
    draw_seed = data.cfg.get("seed")
    if _is_int(draw_seed) and draw_seed >= MIN_TRUNK_SEED and draw_seed in numbers:
        seeds.append({"world_id": None, "kind": "round.json draw seed"})
    private_values = []
    for w in data.worlds:
        p = w["params"] or {}
        wkey = p.get("key") or {}
        n = (p.get("settings") or {}).get("n_continuations", 0)
        candidates = [("trunk seed", wkey.get("trunk_seed"))]
        if wkey and n:
            candidates += [("continuation seed", s) for s in continuation_seeds(key, wkey, "base", n)]
        for kind, s in candidates:
            if _is_int(s) and s >= MIN_TRUNK_SEED and s in numbers:
                seeds.append({"world_id": w["world_id"], "kind": kind})
        for a in w["arms"]:
            private_values.append(("arm_id", a.get("arm_id"), w["world_id"]))
        private_values.append(("trunk_id", p.get("trunk_id"), w["world_id"]))
    qs = data.qset if isinstance(data.qset, dict) else None
    extra, private = [], []
    if qs is None:
        extra.append({"problem": "the staged question set does not parse"})
        private.append({"problem": "the staged question set does not parse"})
    else:
        extra += [{"where": "$", "field": f} for f in qs if f not in TOP_FIELDS]
        for s, block in _sources(qs).items():
            if isinstance(block, dict):
                extra += [{"where": f"sources.{s}", "field": f} for f in block if f not in SOURCES.get(s, {})]
        for r in _objects(qs, "world_reports"):
            extra += [{"where": f"world_reports[{r.get('world_id')}]", "field": f} for f in r if f not in REPORT_FIELDS]
        for q in _objects(qs, "questions"):
            extra += [{"where": f"questions[{q.get('id')}]", "field": f} for f in q if f not in PUBLIC_FIELDS]
            if isinstance(q.get("numeric"), dict):
                extra += [{"where": f"questions[{q.get('id')}].numeric", "field": f} for f in q["numeric"]
                          if f not in NUMERIC_FIELDS]
        private += [{"where": where, "field": k} for where, k in _walk(qs) if k in PRIVATE_KEYS]
    private += [{"world_id": wid, "kind": kind} for kind, v, wid in private_values if isinstance(v, str) and v in text]
    return [check("leak.seed_values_in_public_files", "leakage", len(seeds), "==", 0, seeds),
            check("leak.fields_outside_allowlist", "leakage", len(extra), "==", 0, extra),
            check("leak.private_fields", "leakage", len(private), "==", 0, private)]


def public_question_sets(public: Storage) -> dict[str, str]:
    """Round label -> path of every question set in the public bucket."""
    out = {}
    for path in public.list("rounds"):
        parts = path.split("/")
        if len(parts) == 3 and parts[2] == question_set_name(parts[1]):
            out[parts[1]] = path
    return out


def reuse_checks(ctx: JobContext, data: RoundData, today: str | None = None) -> list:
    """The checks whose answer can change with time and with other rounds: rerun when publishing."""
    today = today or utc_today()
    private, d = ctx.private, data.d
    published = public_question_sets(ctx.public)
    questions = _objects(data.qset, "questions")
    mine = {("world_id", q.get("world_id")) for q in questions} | {("id", q.get("id")) for q in questions}
    mine |= {("world_id", r.get("world_id")) for r in _objects(data.qset, "world_reports")}
    earlier = []
    for r, path in sorted(published.items()):
        if r == d:
            continue
        other = json.loads(ctx.public.read(path)[0])
        theirs = ({("world_id", q.get("world_id")) for q in _objects(other, "questions")}
                  | {("id", q.get("id")) for q in _objects(other, "questions")}
                  | {("world_id", x.get("world_id")) for x in _objects(other, "world_reports")})
        earlier += [{"kind": k, "id": v, "round": r} for k, v in sorted(mine & theirs)]

    trunks, paper, used = [], [], []
    due_dates: dict[str, str | None] = {}
    for w in data.worlds:
        p, wid = w["params"] or {}, w["world_id"]
        if err := paper_trunk_error(p.get("key") or {}) or golden_trunk_error(p.get("key") or {}):
            paper.append({"world_id": wid, "problem": err})
        ledger = _read_json(private, ledger_path(p.get("trunk_id"))) if p.get("trunk_id") else None
        if ledger is None:
            trunks.append({"world_id": wid, "problem": "no trunk ledger"})
            continue
        for u in ledger["uses"]:
            if u["world_id"] == wid:
                continue
            row = {"world_id": wid, "other_world_id": u["world_id"], "other_round": u["round"],
                   "other_snapshot_turn": u["snapshot_turn"], "snapshot_turn": p.get("snapshot_turn")}
            if u["round"] == d:
                trunks.append(row | {"problem": "two worlds of this round share a trunk"})
            elif u["snapshot_turn"] < p.get("snapshot_turn", 0):
                if u["round"] not in due_dates:
                    due_dates[u["round"]] = (_read_json(private, round_config_path(u["round"])) or {}).get(
                        "forecast_due_date")
                due = due_dates[u["round"]]
                if due is None or not due < today:
                    trunks.append(row | {"problem": f"the earlier round is still open (forecast_due_date {due},"
                                                    f" today {today})"})
            elif u["round"] in published:
                trunks.append(row | {"problem": "a round with a later snapshot on this trunk is already published"})
    chosen = [w["world_id"] for w in data.worlds]
    for wid in chosen + sorted({str(q.get("world_id")) for q in questions} - set(chosen)):
        held = _read_json(private, used_data_path(wid)) if WORLD_ID.fullmatch(wid) else None
        if (held or {}).get("round") != d:
            used.append({"world_id": wid, "used_data": held})
    return [check("reuse.ids_in_earlier_question_sets", "reuse", len(earlier), "==", 0, earlier),
            check("reuse.trunks_in_open_rounds", "reuse", len(trunks), "==", 0, trunks),
            check("reuse.paper_trunks", "reuse", len(paper), "==", 0, paper),
            check("reuse.used_data", "reuse", len(used), "==", 0, used)]


def run_checks(ctx: JobContext, data: RoundData, today: str | None = None) -> list:
    return (schema_checks(data) + simulation_checks(data) + resolution_checks(data) + leakage_checks(data, ctx.key)
            + reuse_checks(ctx, data, today))


def checks_document(d: str, results: list, staged_sha256: str) -> dict:
    checks = [c for c, _ in results]
    return {"round": d, "created": now(), "question_set_sha256": staged_sha256,
            "all_blocking_passed": all(c["passed"] for c in checks if c["blocking"]), "checks": checks}


def summary_lines(doc: dict) -> list[str]:
    """The checks, blocking failures first."""
    checks = doc["checks"]
    failed = [c for c in checks if not c["passed"]]
    order = sorted(failed, key=lambda c: not c["blocking"])
    lines = [f"checks: {len(checks) - len(failed)} of {len(checks)} passed; "
             + ("all blocking checks passed" if doc["all_blocking_passed"]
                else f"{sum(c['blocking'] for c in failed)} blocking check(s) FAILED")]
    for c in order:
        lines.append(f"  {'FAILED' if c['blocking'] else 'warning'} {c['name']}: {c['value']} (needs {c['op']}"
                     f" {c['threshold']})" + (f"; details in {c['details']}" if c["details"] else ""))
    return lines


def review_location(storage: Storage, d: str) -> str:
    """Where to open the review page, or how to fetch it from a bucket."""
    where = f"{storage.root}/{review_path(d, '')}".rstrip("/")
    if not where.startswith("gs://"):
        return f"{where}/index.html"
    local = f"fbs-review-{d}"  # copying the folder's contents: cp into a missing folder fails
    return f"mkdir -p {local} && gcloud storage cp -r {shlex.quote(where + '/*')} {local}/ && open {local}/index.html"


# ---------------------------------------------------------------- approval


def approval_problem(approval: dict | None, checks: bytes | None, staged: bytes, d: str) -> str | None:
    """Why an approval does not cover the current checks and staged question set, or None."""
    if approval is None:
        return "no approval.json"
    if checks is None:
        return "no checks.json"
    if approval.get("round") != d:
        return f"approval.json is for round {approval.get('round')!r}"
    if approval.get("checks_sha256") != sha256(checks):
        return "checks.json changed since the approval"
    if approval.get("staged_question_set_sha256") != sha256(staged):
        return "the staged question set changed since the approval"
    return None


def git_user_name() -> str | None:
    try:
        name = subprocess.run(["git", "config", "user.name"], capture_output=True, text=True, check=False).stdout
    except OSError:
        return None
    return name.strip() or None


def approve(ctx: JobContext, d: str, by: str | None, note: str, yes: bool, yes_prod: bool) -> dict:
    """Write rounds/<D>/approval.json for the current checks.json and staged question set."""
    storage = ctx.private
    checks, staged = storage.read(checks_path(d)), storage.read(question_set_path(d))
    if checks is None or staged is None:
        raise PublishQuestionsError(f"round {d} has no {'checks.json' if staged else 'staged question set'}:"
                                    f" run {JOB} first")
    doc = json.loads(checks[0])
    if doc.get("question_set_sha256") != sha256(staged[0]):
        raise PublishQuestionsError(f"the staged question set changed after the checks: rerun {JOB}")
    if ctx.public.read(question_set_path(d)) is not None:
        raise PublishQuestionsError(f"round {d} is already published")
    print("\n".join(summary_lines(doc)))
    print(f"review page: {review_location(storage, d)}")
    if not doc["all_blocking_passed"]:
        raise PublishQuestionsError("a blocking check failed; an approval cannot override it, so none was written")
    approved_by = by or git_user_name()
    if not approved_by:
        raise PublishQuestionsError("no name to record: pass --by NAME or set git config user.name")
    old = storage.read(approval_path(d))
    prod = ctx.env.name == "prod"
    confirm(f"Approve round {d} of {'PROD' if prod else ctx.env.name} ({storage.root}) for publication as"
            f" {approved_by}{' (replacing the earlier approval)' if old else ''}?", "prod" if prod else "approve",
            yes_prod if prod else yes, "--yes-prod" if prod else "--yes")
    approval = {"round": d, "approved_by": approved_by, "approved_at": now(), "checks_sha256": sha256(checks[0]),
                "staged_question_set_sha256": sha256(staged[0]), "note": note}
    try:
        storage.write(approval_path(d), dumps(approval), expect=old[1] if old else ABSENT)
    except Conflict:
        raise PublishQuestionsError(f"{approval_path(d)} changed meanwhile; nothing was written") from None
    return approval


# ---------------------------------------------------------------- job


def write_checks(ctx: JobContext, data: RoundData, results: list) -> dict:
    """checks.json and the details of failing checks; returns the document."""
    for c, rows in results:
        if rows and not c["passed"]:
            c["details"] = details_path(data.d, c["name"])
            ctx.private.write(c["details"], "".join(json.dumps(r, default=str) + "\n" for r in rows).encode(),
                              expect=ANY)
    doc = checks_document(data.d, results, data.staged_sha256)
    ctx.private.write(checks_path(data.d), dumps(doc), expect=ANY)
    return doc


def publish(ctx: JobContext, data: RoundData) -> str:
    """Copy the staged question set to the public bucket, create-only; a copy already there must be identical."""
    path = question_set_path(data.d)
    try:
        ctx.public.write(path, data.staged, expect=ABSENT)
    except Conflict:
        got = ctx.public.read(path)
        if got is None or got[0] != data.staged:
            raise PublishQuestionsError(f"{ctx.public.root}/{path} already exists with different contents") from None
    return path


def late_warning(storage: Storage, path: str, d: str) -> str | None:
    """A warning if the forecast_due_date in the JSON file at path is before today (UTC)."""
    due, today = (_read_json(storage, path) or {}).get("forecast_due_date"), utc_today()
    if not due or due >= today:
        return None
    return f"the forecast due date of round {d}, {due}, has passed (today is {today}, UTC)"


def _args(p) -> None:
    p.add_argument("--round", required=True, metavar="D", help="round label (YYYY-MM-DD)")
    p.add_argument("--late", action="store_true", help="do not ask for confirmation after the forecast due date")


@job(JOB, help="check the round's staged question set and write its review page; once approved, publish it",
     args=_args, memory="2Gi", timeout="1800s",
     late=lambda ctx, args: late_warning(ctx.private, round_config_path(args.round), args.round))
def publish_questions_job(ctx: JobContext, args) -> None:
    d = args.round
    was_done = (_read_json(ctx.private, manifest_path(d)) or {}).get("status") == "done"
    m = publish_questions(ctx, d)
    if was_done:
        print(f"round {d} was published by the run of {m['started']}; nothing written")
    elif m["status"] == "done":
        print(f"published {ctx.public.root}/{question_set_path(d)} (approved by {m['approval']['approved_by']})")
    else:
        print("\n".join(m["summary"]))
        print(f"review page: {review_location(ctx.private, d)}")
        if m.get("approval_problem") not in (None, "no approval.json"):
            print(f"the earlier approval no longer applies: {m['approval_problem']}")
        print(f"{WAITING}: read checks.json and the review page, then run"
              f" `fbs --env {ctx.env.name} approve --round {d}` and this job again")


def publish_questions(ctx: JobContext, d: str, today: str | None = None) -> dict:
    """Pass 1 (no valid approval): checks and review page. Pass 2: publish. Returns the manifest."""
    storage = ctx.private
    data = load_round(storage, d)
    old = storage.read(manifest_path(d))
    old_m = json.loads(old[0]) if old else None
    if old_m and old_m.get("config_sha256") != data.config_sha256:
        raise PublishQuestionsError(f"round.json changed after {JOB} started (sha256 {old_m.get('config_sha256')})")
    if old_m and old_m.get("status") == "done":
        return old_m
    approval = _read_json(storage, approval_path(d))
    checks = storage.read(checks_path(d))
    problem = approval_problem(approval, checks and checks[0], data.staged, d)
    manifest = ctx.manifest(round=d, config=round_config_path(d), config_sha256=data.config_sha256,
                            question_set=question_set_path(d), question_set_sha256=data.staged_sha256,
                            finished=None, status="running", failure=None, outputs=[])
    try:
        storage.write(manifest_path(d), dumps(manifest), expect=old[1] if old else ABSENT)
    except Conflict:
        raise PublishQuestionsError(f"{manifest_path(d)} changed meanwhile: is another {JOB} running?") from None
    try:
        if problem is None:
            manifest.update(stage="publish", approval=approval, checks_sha256=sha256(checks[0]))
            doc = json.loads(checks[0])
            if not doc.get("all_blocking_passed"):
                raise PublishQuestionsError("checks.json has failed blocking checks; an approval cannot override"
                                            f" them (fix the cause, delete {approval_path(d)} and rerun)")
            rerun = [c for c, _ in reuse_checks(ctx, data, today)]
            manifest["reuse_at_publish"] = rerun
            if failed := [c["name"] for c in rerun if not c["passed"]]:
                raise PublishQuestionsError(f"reuse checks fail now: {', '.join(failed)}; nothing was published"
                                            " (rerun when they pass)")
            manifest["outputs"] = [publish(ctx, data)]
            manifest.update(status="done")
        else:
            from fbsim_live.review import review_files

            results = run_checks(ctx, data, today)
            doc = write_checks(ctx, data, results)
            files = review_files(ctx, data, doc)
            for name, blob in files.items():
                storage.write(review_path(d, name), blob, expect=ANY)
            manifest.update(stage="checks", status=WAITING, approval_problem=problem,
                            checks_sha256=sha256(storage.read(checks_path(d))[0]),
                            all_blocking_passed=doc["all_blocking_passed"], summary=summary_lines(doc),
                            outputs=[checks_path(d), review_path(d)] + sorted(
                                c["details"] for c in doc["checks"] if c["details"]))
    except (PublishQuestionsError, Conflict) as e:
        manifest.update(status="failed", failure=str(e), finished=now())
        storage.write(manifest_path(d), dumps(manifest), expect=ANY)
        raise PublishQuestionsError(str(e)) from e
    manifest["finished"] = now()
    storage.write(manifest_path(d), dumps(manifest), expect=ANY)
    return manifest
