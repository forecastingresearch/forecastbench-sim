"""score on a small hand-made round in local folders."""

import json
import math

import pytest
from fbsim_live import cli
from fbsim_live.context import JobContext
from fbsim_live.envs import load_env_config
from fbsim_live.jobs import score as sc
from fbsim_live.storage import LocalStorage

D = "2027-02-14"
NAME = f"questions_{D}_fbs.json"


def binary(i, q, pi=1.0, source="freeciv"):
    n = 100
    return {"id": i, "question_type": "binary", "source": source, "resolved_to": q, "inclusion_prob": pi, "n": n,
            "outcomes": [1] * round(q * n) + [0] * (n - round(q * n))}


def numeric(i, outcomes, scale, value, source="micropolis"):
    return {"id": i, "question_type": "numeric", "source": source, "resolved_to": None, "inclusion_prob": 0.5,
            "n": len(outcomes), "outcomes": outcomes, "quantile_levels": sc.LEVELS, "scale": scale,
            "snapshot_value": value}


BINARY = [binary("q_mid", 0.4), binary("q_mid2", 0.5, pi=0.25), binary("q_tail", 0.05), binary("q_high", 0.97)]
# enough others, all alike, that one missing answer is under 5%
FILL = [binary(f"q_fill{i:02d}", 0.5, source="micropolis") for i in range(20)]
NUMERIC = [numeric(f"q_num{i:02d}", list(range(1, 101)), 10, 7) for i in range(21)]
RESOLUTIONS = BINARY + FILL + NUMERIC


def good():
    """The true probability, or the outcomes' own quantiles, for every question."""
    return {r["id"]: r["resolved_to"] if r["question_type"] == "binary" else [10, 25, 50, 75, 90] for r in RESOLUTIONS}


@pytest.fixture
def ctx(tmp_path):
    rest = {"group_id": "g", "horizon": 1, "template_id": "t", "template_family": "t", "world_id": "w",
            "condition_type": None, "stratum": ["s"]}
    c = JobContext(job=sc.JOB, env=load_env_config("local"), commit="abc", dirty=False,
                   buckets={b: LocalStorage(tmp_path / f"fbs-{b}") for b in ("private", "public")})
    put(c.public, sc.question_set_path(D), {"question_set": NAME, "questions": [{"id": r["id"]} for r in RESOLUTIONS]})
    put(c.private, sc.resolution_set_path(D), {"resolutions": [{**rest, **r} for r in RESOLUTIONS]})
    return c


def put(storage, path, obj):
    storage.write(path, json.dumps(obj).encode(), expect="any")


def forecast(ctx, name, answers, **changes):
    fs = [{"id": i, "forecast": None, "quantiles": v} if isinstance(v, list) else {"id": i, "forecast": v}
          for i, v in answers.items()]
    put(ctx.private, f"forecasts/{D}/{D}.Org.{name}.json",
        {"organization": "Org", "model": name, "model_run_key": name, "question_set": NAME, "forecasts": fs} | changes)


def run(ctx):
    m = sc.score_round(ctx, D)
    lines = [json.loads(x) for x in ctx.private.read(sc.scores_path(D))[0].splitlines()]
    return {s["forecast_set"].split(".")[2]: s for s in m["forecast_sets"]}, lines


def test_the_truth_scores_zero(ctx):
    forecast(ctx, "good", good())
    sets, lines = run(ctx)
    assert len(lines) == len(RESOLUTIONS) and not any(x["imputed"] for x in lines)
    assert all(abs(x[x["metric"]]) < 1e-12 for x in lines)
    assert {s: {k: v["n"] for k, v in ms.items()} for s, ms in sets["good"]["scores"].items()} == {
        "freeciv": {"excess_brier": 3, "excess_bits": 1}, "micropolis": {"excess_brier": 20, "excess_ncrps": 21}}


def test_formulas_and_weights(ctx):
    forecast(ctx, "m", good() | {"q_mid": 0.6, "q_mid2": 0.9, "q_tail": 0.0, "q_high": 0.87, "q_num00": [50] * 5})
    sets, lines = run(ctx)
    by = {x["id"]: x for x in lines}
    assert by["q_mid"]["excess_brier"] == pytest.approx(0.04) and by["q_mid"]["brier"] == pytest.approx(0.04 + 0.24)
    assert [by[i]["q_band"] for i in ("q_mid", "q_tail", "q_high")] == ["mid", "tail", "high"]
    # a forecast of 0 is clipped to 0.001 for the bits
    kl = 0.05 * math.log2(0.05 / 0.001) + 0.95 * math.log2(0.95 / 0.999)
    assert by["q_tail"]["metric"] == "excess_bits" and by["q_tail"]["excess_bits"] == pytest.approx(kl)
    # q above 0.95 counts with the mid-range; weights 1, 4 and 1
    assert sets["m"]["scores"]["freeciv"]["excess_brier"]["mean"] == pytest.approx((0.04 + 4 * 0.16 + 0.01) / 6)
    # numeric: 2/5 of the summed pinball losses, minus the best possible, over the scale
    pin = lambda x, t: sum(max(t * (y - x), (t - 1) * (y - x)) for y in range(1, 101)) / 100
    want = 0.4 * sum(pin(50, t) - pin(x, t) for x, t in zip([10, 25, 50, 75, 90], sc.LEVELS)) / 10
    assert by["q_num00"]["excess_ncrps"] == pytest.approx(want) and want > 0


def test_missing_answers_are_imputed(ctx):
    answers = good()
    del answers["q_mid"]
    answers["q_num00"] = [5, 4, 6, 7, 8]  # decreasing: not a forecast
    forecast(ctx, "m", answers)
    sets, lines = run(ctx)
    by = {x["id"]: x for x in lines}
    assert sets["m"]["n_imputed"] == 2 and {x["id"] for x in lines if x["imputed"]} == {"q_mid", "q_num00"}
    assert by["q_mid"]["forecast"] == 0.5 and by["q_num00"]["quantiles"] == [7] * 5


def test_too_many_missing_leaves_the_model_out(ctx, capsys):
    answers = good()
    for i in ("q_num00", "q_num01"):  # 2 of 45 in all, but 2 of 21 numeric
        del answers[i]
    forecast(ctx, "m", answers)
    forecast(ctx, "good", good())
    sets, lines = run(ctx)
    assert sets["m"]["status"] == "left out" and sets["m"]["reason"] == "2 of 21 numeric questions have no usable forecast"
    assert {x["model"] for x in lines} == {"good"}


@pytest.mark.parametrize("changes, reason", [
    ({"question_set": "other.json"}, "for question set"), ({"model": None}, "no model"), ({"forecasts": 3}, "no list"),
    ({"forecasts": [{"id": "q_other", "forecast": 0.5}]}, "does not ask"),
    ({"forecasts": [{"id": "q_mid", "forecast": 0.5}] * 2}, "two forecasts"),
])
def test_bad_forecast_sets_are_rejected_and_the_others_scored(ctx, changes, reason):
    forecast(ctx, "bad", good(), **changes)
    forecast(ctx, "good", good())
    sets, _ = run(ctx)
    assert sets["bad"]["status"] == "rejected" and reason in sets["bad"]["reason"]
    assert sets["good"]["status"] == "scored"


@pytest.mark.parametrize("value", [None, True, "0.5", 1.2, -0.1, math.nan, 10**400])
def test_unusable_probabilities(value):
    assert sc.usable({"forecast": value}, "binary") is None


def test_huge_quantiles_are_unusable():
    assert sc.usable({"quantiles": [1, 2, 3, 4, 1e308]}, "numeric") is None
    assert sc.usable({"quantiles": [-1e6, 0, 3, 4, 1e9]}, "numeric") == [-1e6, 0, 3, 4, 1e9]


def test_a_failed_rerun_replaces_the_manifest(ctx, capsys):
    put(ctx.private, f"rounds/{D}/round.json", {})
    forecast(ctx, "good", good())
    sc.score_round(ctx, D)
    scores = ctx.private.read(sc.scores_path(D))[0]
    put(ctx.public, sc.question_set_path(D), {"question_set": NAME, "questions": []})
    with pytest.raises(sc.ScoreError):
        sc.score_round(ctx, D)
    m = json.loads(ctx.private.read(sc.manifest_path(D))[0])
    assert m["status"] == "failed" and "different questions" in m["failure"]
    sc.print_summary(m)
    assert "is failed: round" in capsys.readouterr().out and ctx.private.read(sc.scores_path(D))[0] == scores


def test_a_mistyped_round_leaves_no_file(ctx):
    with pytest.raises(sc.ScoreError):
        sc.score_round(ctx, "2027-06-06")
    assert ctx.private.read(sc.manifest_path("2027-06-06")) is None


def test_what_cannot_be_scored(ctx, tmp_path):
    with pytest.raises(sc.ScoreError, match="no forecast sets"):
        sc.score_round(ctx, D)
    res = json.loads(ctx.private.read(sc.resolution_set_path(D))[0])
    del res["resolutions"][-1]["scale"]
    put(ctx.private, sc.resolution_set_path(D), res)
    with pytest.raises(sc.ScoreError, match="has no scale"):
        sc.score_round(ctx, D)
    del res["resolutions"][-1]
    put(ctx.private, sc.resolution_set_path(D), res)
    with pytest.raises(sc.ScoreError, match="different questions"):
        sc.score_round(ctx, D)
    with pytest.raises(sc.ScoreError, match="not published"):
        sc.score_round(ctx, "2027-06-06")


def test_cli(ctx, tmp_path, capsys):
    forecast(ctx, "good", good())
    forecast(ctx, "half", {i: 0.5 if not isinstance(v, list) else v for i, v in good().items()})
    cli.main(["--env", "local", "--local-root", str(tmp_path), "score", "--round", D])
    first = ctx.private.read(sc.scores_path(D))[0]
    out = capsys.readouterr().out
    assert "2 of 2 forecast sets scored" in out and out.index("good") < out.index("half")
    cli.main(["--env", "local", "--local-root", str(tmp_path), "score", "--round", D])
    assert ctx.private.read(sc.scores_path(D))[0] == first
