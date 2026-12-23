"""score: score every forecast set of a round against its resolution set (see the README)."""

import json
from collections import defaultdict

from fbsim_benchmark.scoring.freeciv import EPS, bits
from fbsim_benchmark.scoring.micropolis import PERCENTILE_LEVELS, crps_distribution, crps_floor

from fbsim_live.context import JobContext, ResourceMeter, dumps, now
from fbsim_live.jobs.curate_round import question_set_path, resolution_set_path
from fbsim_live.jobs.gen_micropolis import _jsonl
from fbsim_live.jobs.list_worlds import round_config_path
from fbsim_live.jobs.publish_questions import sha256
from fbsim_live.registry import job
from fbsim_live.storage import ANY

JOB = "score"
TAIL_MAX_Q = 0.05  # binary questions with q at most this count by excess bits, the others by excess Brier
IMPUTED_PROBABILITY = 0.5
MAX_IMPUTED_SHARE = 0.05  # over all questions, and over each question type
MAX_SIZE = 1e15  # a larger number is not a forecast
LEVELS = list(PERCENTILE_LEVELS.values())
METRICS = ("excess_brier", "excess_bits", "excess_ncrps")
COPIED = ("id", "group_id", "source", "horizon", "question_type", "template_id", "template_family", "world_id",
          "condition_type", "stratum", "inclusion_prob")


class ScoreError(RuntimeError):
    """The round cannot be scored."""


class BadForecastSet(ValueError):
    """A forecast set that cannot be read as one for this round."""


def scores_path(d: str) -> str:
    return f"rounds/{d}/scores_{d}.jsonl"


def manifest_path(d: str) -> str:
    return f"rounds/{d}/manifests/{JOB}.json"


# ---------------------------------------------------------------- inputs


def read_round(ctx: JobContext, d: str) -> tuple[dict, dict[str, dict], str]:
    """The published question set, the resolutions by question id, and the resolution set's sha256."""
    got, res = ctx.public.read(question_set_path(d)), ctx.private.read(resolution_set_path(d))
    if got is None:
        raise ScoreError(f"round {d} is not published: {ctx.public.root}/{question_set_path(d)} does not exist")
    if res is None:
        raise ScoreError(f"{ctx.private.root}/{resolution_set_path(d)} does not exist")
    qset, resolutions = json.loads(got[0]), {r["id"]: r for r in json.loads(res[0])["resolutions"]}
    if {q["id"] for q in qset["questions"]} != set(resolutions):
        raise ScoreError(f"round {d}: the published question set and the resolution set hold different questions")
    for r in resolutions.values():
        if r["question_type"] != "numeric":
            continue
        if r["quantile_levels"] != LEVELS:
            raise ScoreError(f"{r['id']} asks for quantiles {r['quantile_levels']}, not {LEVELS}")
        if not r.get("scale"):
            raise ScoreError(f"{r['id']} has no scale: the round was curated before curate-round stored them")
    return qset, resolutions, sha256(res[0])


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and -MAX_SIZE <= x <= MAX_SIZE  # false for nan


def usable(entry: dict, question_type: str):
    """The forecast of one entry, or None if it is not one (it then counts as missing)."""
    if question_type == "binary":
        p = entry.get("forecast")
        return p if _number(p) and 0 <= p <= 1 else None
    xs = entry.get("quantiles")
    if not isinstance(xs, list) or len(xs) != len(LEVELS) or not all(map(_number, xs)) or xs != sorted(xs):
        return None
    return xs


def read_forecasts(data: bytes, qset: dict, resolutions: dict[str, dict]) -> tuple[dict, dict]:
    """A forecast set's own fields, and its usable forecasts by question id."""
    try:
        fset = json.loads(data)
    except ValueError as e:
        raise BadForecastSet(f"not JSON: {e}") from None
    if not isinstance(fset, dict) or not isinstance(fset.get("forecasts"), list):
        raise BadForecastSet("no list of forecasts")
    if fset.get("question_set") != qset["question_set"]:
        raise BadForecastSet(f"for question set {fset.get('question_set')!r}")
    if missing := [k for k in ("organization", "model") if not isinstance(fset.get(k), str)]:
        raise BadForecastSet(f"no {' or '.join(missing)}")
    out, seen = {}, set()
    for f in fset["forecasts"]:
        qid = f.get("id") if isinstance(f, dict) else None
        if not isinstance(qid, str) or qid not in resolutions:
            raise BadForecastSet(f"a forecast for {qid!r}, which the round does not ask")
        if qid in seen:
            raise BadForecastSet(f"two forecasts for {qid}")
        seen.add(qid)
        if (value := usable(f, resolutions[qid]["question_type"])) is not None:
            out[qid] = value
    return {k: v for k, v in fset.items() if k != "forecasts"}, out


# ---------------------------------------------------------------- scores


def q_band(q: float) -> str:
    return "tail" if q <= TAIL_MAX_Q else "mid" if q <= 0.95 else "high"


def score_question(r: dict, forecast, floor: float | None) -> dict:
    """One question's scores; `metric` names the one that counts. `floor`: crps_floor of a numeric one's outcomes."""
    if r["question_type"] == "binary":
        q = r["resolved_to"]
        excess, band = (forecast - q) ** 2, q_band(q)
        return {"forecast": forecast, "q": q, "n": r["n"], "q_band": band, "brier": excess + q * (1 - q),
                "excess_brier": excess, "excess_bits": bits(forecast, q)[1],
                "metric": "excess_bits" if band == "tail" else "excess_brier"}
    crps = crps_distribution(forecast, r["outcomes"])
    return {"quantiles": forecast, "n": r["n"], "crps": crps, "excess_crps": crps - floor, "scale": r["scale"],
            "excess_ncrps": (crps - floor) / r["scale"], "metric": "excess_ncrps"}


def impute(r: dict):
    """A missing answer: 0.5, or every quantile at the value the quantity had at the snapshot."""
    return IMPUTED_PROBABILITY if r["question_type"] == "binary" else [r["snapshot_value"]] * len(LEVELS)


def too_many_imputed(imputed: set[str], resolutions: dict[str, dict]) -> str | None:
    """Why a forecast set is left out of the round, if it is."""
    for what in ("all", "binary", "numeric"):
        ids = [i for i, r in resolutions.items() if what in ("all", r["question_type"])]
        n = len(imputed.intersection(ids))
        if n > MAX_IMPUTED_SHARE * len(ids):
            return f"{n} of {len(ids)} {'' if what == 'all' else what + ' '}questions have no usable forecast"
    return None


def summarize(lines: list[dict]) -> dict:
    """{simulator: {metric: {mean, n}}}, each mean over the questions it counts for, weighted by 1/inclusion_prob."""
    groups = defaultdict(list)
    for x in lines:
        groups[x["source"], x["metric"]].append((x[x["metric"]], 1 / x["inclusion_prob"]))
    out: dict = defaultdict(dict)
    for (source, metric), xs in sorted(groups.items()):
        out[source][metric] = {"mean": sum(s * w for s, w in xs) / sum(w for _, w in xs), "n": len(xs)}
    return dict(out)


def score_round(ctx: JobContext, d: str) -> dict:
    """Score every forecast set of round D and write the scores file and the manifest; returns the manifest."""
    meter, manifest = ResourceMeter(), ctx.manifest(round=d, failure=None)
    try:
        manifest.update(status="done", **_score_round(ctx, d))
    except Exception as e:
        manifest.update(status="failed", failure=str(e) or type(e).__name__, finished=now(), resources=meter.usage())
        if ctx.private.read(round_config_path(d)) is not None:  # not for a mistyped round
            ctx.private.write(manifest_path(d), dumps(manifest), expect=ANY)
        raise
    manifest.update(finished=now(), resources=meter.usage())
    ctx.private.write(manifest_path(d), dumps(manifest), expect=ANY)
    return manifest


def _score_round(ctx: JobContext, d: str) -> dict:
    """Write the scores file; returns the manifest's own fields."""
    qset, resolutions, res_sha256 = read_round(ctx, d)
    paths = [p for p in sorted(ctx.private.list(f"forecasts/{d}")) if p.endswith(".json")]
    if not paths:
        raise ScoreError(f"round {d} has no forecast sets")
    floors = {i: crps_floor(r["outcomes"]) for i, r in resolutions.items() if r["question_type"] == "numeric"}
    lines, sets = [], []
    for path in paths:
        name, data = path.rsplit("/", 1)[1], ctx.private.read(path)[0]
        row = {"forecast_set": name, "sha256": sha256(data)}
        sets.append(row)
        try:
            meta, forecasts = read_forecasts(data, qset, resolutions)
        except BadForecastSet as e:
            row.update(status="rejected", reason=str(e))
            continue
        imputed = set(resolutions) - set(forecasts)
        who = {"organization": meta["organization"], "model": meta["model"],
               "model_organization": meta.get("model_organization"), "model_run_key": meta.get("model_run_key"),
               "leaderboard_eligible": meta.get("leaderboard_eligible", True)}
        row.update(who, n_imputed=len(imputed))
        if reason := too_many_imputed(imputed, resolutions):
            row.update(status="left out", reason=reason)
            continue
        mine = [{"forecast_set": name, **who, **{k: r[k] for k in COPIED}, "imputed": i in imputed,
                 **score_question(r, impute(r) if i in imputed else forecasts[i], floors.get(i))}
                for i, r in sorted(resolutions.items())]
        row.update(status="scored", reason=None, scores=summarize(mine))
        lines += mine
    ctx.private.write(scores_path(d), _jsonl(lines), expect=ANY)
    return {"resolution_set": resolution_set_path(d), "resolution_set_sha256": res_sha256,
            "rules": {"tail_max_q": TAIL_MAX_Q, "bits_clip": EPS, "imputed_probability": IMPUTED_PROBABILITY,
                      "max_imputed_share": MAX_IMPUTED_SHARE},
            "forecast_sets": sets, "outputs": [scores_path(d)]}


# ---------------------------------------------------------------- job


def print_summary(m: dict) -> None:
    """Each model's mean scores per simulator (lower is better), and the forecast sets without scores."""
    if m["status"] != "done":
        print(f"{JOB} of round {m['round']} is {m['status']}: {m['failure']}")
        return
    sets = m["forecast_sets"]
    scored = [s for s in sets if s["status"] == "scored"]
    print(f"round {m['round']}: {len(scored)} of {len(sets)} forecast sets scored; excess scores, 0 is perfect")
    for source in sorted({src for s in scored for src in s["scores"]}):
        for metric in METRICS:
            rows = [(s["scores"][source][metric], s) for s in scored if metric in s["scores"].get(source, {})]
            if rows:
                print(f"  {source} {metric} ({rows[0][0]['n']} questions)")
            for x, s in sorted(rows, key=lambda r: r[0]["mean"]):
                note = f"  ({s['n_imputed']} answers imputed)" if s["n_imputed"] else ""
                print(f"    {x['mean']:.4f}  {s['model_run_key'] or s['organization'] + ' ' + s['model']}{note}")
    for s in sets:
        if s["status"] != "scored":
            print(f"  {s['forecast_set']} {s['status']}: {s['reason']}")


def _args(p) -> None:
    p.add_argument("--round", required=True, metavar="D", help="round label (YYYY-MM-DD)")


def _after_wait(ctx: JobContext, args) -> None:
    got = ctx.private.read(manifest_path(args.round))
    if got is None:
        print(f"{ctx.private.root}: round {args.round} has no {JOB} manifest")
    else:
        print_summary(json.loads(got[0]))


@job(JOB, help="score the round's forecast sets against its resolutions", args=_args, memory="1Gi", timeout="1800s",
     after_wait=_after_wait)
def score_job(ctx: JobContext, args) -> None:
    print_summary(score_round(ctx, args.round))
