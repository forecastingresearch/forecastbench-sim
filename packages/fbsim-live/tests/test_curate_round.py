"""curate-round against a synthetic bank in a local folder."""

import copy
import gzip
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction

import pytest
from fbsim_live.context import JobContext
from fbsim_live.envs import load_env_config
from fbsim_live.jobs import curate_round as cr
from fbsim_live.jobs.list_worlds import list_worlds
from fbsim_live.roundcfg import RoundConfigError, parse_round_config
from fbsim_live.storage import LocalStorage

K = bytes(range(32))
D, D2 = "2027-02-14", "2027-06-06"
N_CONT = 100
SELECTION = {"n_questions": {"micropolis": {"binary": 10, "numeric": 3}, "freeciv": {"binary": 30, "numeric": 4}},
             "exclude": {"q_le": 0.0, "q_ge": 1.0}, "conditional": {"natural": 0, "interventional": 0}}
MP = {"simulator": "micropolis", "disasters": True, "game_level": 0}
FC = {"simulator": "freeciv", "n_players": 4, "barbarians": False}
CONFIG = {
    "schema_version": 1, "round": D, "forecast_due_date": "2027-02-20", "seed": 5520918374465530921,
    "defaults": {
        "micropolis": {"snapshot_turn": 96, "horizons": [48, 96], "n_continuations": N_CONT, "templates": "all",
                       "interventions": [], "report": {}},
        "freeciv": {"snapshot_turn": 60, "horizons": [20, 40], "n_continuations": N_CONT, "templates": "all",
                    "interventions": [], "report": {}}},
    "quality_filter": {"micropolis": {"max_failed_continuations_share": 0.02},
                       "freeciv": {"max_failed_continuations_share": 0.02}},
    "worlds": [  # primaries M0, M1, F0, F1; spares F2, M2, M3
        {**MP, "role": "primary", "city": "kobe", "trunk_seed": 1_100_001},
        {**MP, "role": "primary", "city": "kyoto", "trunk_seed": 1_100_002},
        {**FC, "role": "primary", "trunk_seed": 1_200_001},
        {**FC, "role": "primary", "trunk_seed": 1_200_002},
        {**FC, "role": "spare", "trunk_seed": 1_200_003},
        {**MP, "role": "spare", "city": "haight", "trunk_seed": 1_100_003},
        {**MP, "role": "spare", "city": "bluebird", "trunk_seed": 1_100_004},
    ],
    "selection": SELECTION,
}
SEEDS = [1_100_001, 1_100_002, 1_200_001, 1_200_002, 1_200_003, 1_100_003, 1_100_004, 5520918374465530921]
BAND_J = [(1, 5), (6, 23), (24, 41), (42, 59), (60, 77), (78, 95), (96, 99)]  # q = j / 100 in each default band


def _q_outcomes(rng: random.Random) -> list[int]:
    j = rng.choice([0, 100]) if rng.random() < 0.05 else rng.randint(*rng.choice(BAND_J))
    return [1] * j + [0] * (N_CONT - j)


def _binary_templates(source: str) -> list[tuple[str, dict]]:
    """(family, params) of a world's binary candidates."""
    if source == "micropolis":
        return [(f"fam{i}", {}) for i in range(8)]
    civs = ["Danish", "Zulu", "Inca", "Maya"]
    out = [("alive", {"civ": c}) for c in civs]
    out += [("cities_at_least", {"civ": c, "threshold": t}) for c in civs for t in range(2, 7)]
    out += [("knows_tech", {"civ": c, "tech": t}) for c in civs for t in ("Alphabet", "Bronze", "Pottery")]
    out += [("war", {"civ": a, "other": b}) for i, a in enumerate(civs) for b in civs[i + 1:]]
    out += [("wonder", {"wonder": w}) for w in ("Colossus", "Pyramids", "Oracle")]
    return out


def fake_world(storage: LocalStorage, wid: str, status: str = "done") -> None:
    """A bank folder like a generator's: manifest, report, questions and resolutions."""
    p = json.loads(storage.read(f"bank/{wid}/world_params.json")[0])
    src, S, rng = p["source"], p["snapshot_turn"], random.Random(wid)
    qs, rs = [], []
    numeric = ([("cityPop", {}), ("crimeAverage", {})] if src == "micropolis" else
               [("score", {"civ": c, "metric": "score"}) for c in ("Danish", "Zulu", "Inca", "Maya")])
    for h in p["settings"]["horizons"]:
        for qtype, temps in (("binary", _binary_templates(src)), ("numeric", numeric)):
            for fam, params in temps:
                qid = f"q_{wid[2:]}{len(qs):04d}"
                q = {"id": qid, "group_id": f"g_{fam}", "key": {"world_id": wid, "seed": 1}, "source": src,
                     "question_type": qtype, "template_id": f"{src}.{fam}", "template_family": fam,
                     "template_version": 1, "params": params, "world_id": wid, "arm_id": "a_secret",
                     "snapshot_turn": S, "horizon": h, "resolution_turn": S + h, "question": f"{fam} {params}?",
                     "resolution_criteria": "...", "condition": None,
                     "numeric": None if qtype == "binary" else {"quantile_levels": [0.1, 0.5, 0.9]}}
                if qtype == "binary":
                    out = _q_outcomes(rng)
                elif fam == "crimeAverage":  # degenerate: every continuation the same
                    out = [7] * N_CONT
                else:
                    out = [rng.randint(0, 1000) for _ in range(N_CONT)]
                qs.append(q)
                rs.append({"id": qid, "source": src, "resolution_turn": S + h, "arm_id": "a_secret", "n": N_CONT,
                           "continuations": None, "outcomes": out,
                           "q": sum(out) / N_CONT if qtype == "binary" else None,
                           "summary": None if qtype == "binary" else {"mean": 1.0}})
    rows = lambda xs: "".join(json.dumps(x) + "\n" for x in xs).encode()
    storage.write(f"bank/{wid}/questions.jsonl", rows(qs), expect="any")
    storage.write(f"bank/{wid}/resolutions.jsonl", rows(rs), expect="any")
    storage.write(f"bank/{wid}/world_report.json", json.dumps(
        {"world_id": wid, "source": src, "snapshot_turn": S, "text": f"report of {wid}"}).encode(), expect="any")
    if src == "micropolis":
        log = [{"cityPop": 20_000 + t, "crimeAverage": 7} for t in range(S + 1)]
        storage.write(f"bank/{wid}/aux/trunk_log.jsonl.gz", gzip.compress(rows(log)), expect="any")
    else:
        civs = dict(enumerate(("Danish", "Zulu", "Inca", "Maya")))
        storage.write(f"bank/{wid}/aux/snapshot.json", json.dumps(
            {"turn": S, "nations": civs, "alive": dict.fromkeys(civs, True),
             "score": {p: 30 + p for p in civs}}).encode(), expect="any")
    storage.write(f"bank/{wid}/manifest.json", json.dumps({"status": status}).encode(), expect="any")


def setup(tmp_path, cfg=CONFIG, statuses=None, d=D):
    """A listed round with a synthetic bank; statuses maps world index to status (None: no manifest)."""
    (tmp_path / "rounds" / d).mkdir(parents=True, exist_ok=True)
    (tmp_path / "rounds" / d / "round.json").write_text(json.dumps(cfg))
    ctx = JobContext(job="curate-round", env=load_env_config("local"), commit="abc123", dirty=False, _key=K,
                     buckets={"private": LocalStorage(tmp_path), "public": LocalStorage(tmp_path / "unused")})
    list_worlds(ctx, d)
    for i, wid in enumerate(world_ids(tmp_path, d)):
        st = (statuses or {}).get(i, "done")
        if st is not None:
            fake_world(ctx.private, wid, st)
    return ctx


def world_ids(tmp_path, d=D) -> list[str]:
    return [json.loads(x) for x in (tmp_path / "rounds" / d / "world_ids.jsonl").read_text().splitlines()]


def selection(tmp_path, d=D) -> list[dict]:
    return [json.loads(x) for x in (tmp_path / "rounds" / d / "selection.jsonl").read_text().splitlines()]


def snapshot(tmp_path) -> dict:
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}


def test_happy_path_counts_and_files(tmp_path):
    ctx = setup(tmp_path)
    m = cr.curate_round(ctx, D)
    ids = world_ids(tmp_path)
    assert m["status"] == "done" and m["worlds"] == ids[:4] and m["replaced"] == []
    assert m["excluded"]["micropolis/numeric all equal"] == 4  # crimeAverage, 2 worlds x 2 horizons
    sel = selection(tmp_path)
    got = Counter(tuple(r["stratum"]) for r in sel if r["selected"])
    assert got[("micropolis", "binary")] == 10 and got[("micropolis", "numeric")] == 3
    assert sum(n for s, n in got.items() if s[0] == "freeciv" and s[1] != "numeric") == 30
    assert got[("freeciv", "numeric")] == 4
    for s, c in m["counts"].items():
        assert c["selected"] == min(c["target"], c["selected"]) and c["selected"] <= c["pool"]
        if not any(w.startswith(s + ":") for w in m["warnings"]):
            assert c["selected"] == c["target"]
    assert all(0 < r["q"] < 1 for r in sel if r["question_type"] == "binary")
    for wid in ids[:4]:
        assert json.loads((tmp_path / "bank" / wid / "used_data.json").read_text())["round"] == D
    assert not any((tmp_path / "bank" / wid / "used_data.json").exists() for wid in ids[4:])

    res = json.loads((tmp_path / "rounds" / D / f"resolutions_{D}.json").read_text())
    chosen = {r["id"]: r for r in sel if r["selected"]}
    assert [r["id"] for r in res["resolutions"]] == sorted(chosen)
    assert res["question_set"] == f"questions_{D}_fbs.json" and res["forecast_due_date"] == "2027-02-20"
    for r in res["resolutions"]:
        s = chosen[r["id"]]
        assert r["stratum"] == s["stratum"] and r["inclusion_prob"] == s["inclusion_prob"]
        assert len(r["outcomes"]) == r["n"] == N_CONT and r["arm_id"] == "a_secret"
        assert r["resolved_to"] == (s["q"] if r["question_type"] == "binary" else None)
        assert ("summary" in r) == (r["question_type"] == "numeric")

    qset = json.loads((tmp_path / "rounds" / D / f"questions_{D}_fbs.json").read_text())
    assert [q["id"] for q in qset["questions"]] == sorted(chosen)
    assert set(qset["sources"]) == {"micropolis", "freeciv"} and qset["sources"]["micropolis"]["turns_per_year"] == 48
    assert {r["world_id"] for r in qset["world_reports"]} == {q["world_id"] for q in qset["questions"]}
    assert {"wall_s", "cpu_s", "max_process_rss_mib", "container_peak_mib"} == set(m["resources"])


def test_inclusion_probabilities_are_consistent(tmp_path):
    cr.curate_round(setup(tmp_path), D)
    sel = selection(tmp_path)
    strata, cells = defaultdict(list), defaultdict(list)
    for r in sel:
        strata[tuple(r["stratum"])].append(r)
        cells[(tuple(r["stratum"]), tuple(r["cell"] or ()))].append(r)
    for (stratum, _), rows in cells.items():
        k_exp, k = rows[0]["k_expected"], rows[0]["k"]
        assert sum(r["inclusion_prob"] for r in rows) == pytest.approx(k_exp)
        assert sum(r["selected"] for r in rows) == k and k in (int(k_exp), -int(-k_exp // 1))
        if stratum[0] == "micropolis":
            assert all(r["inclusion_prob"] == pytest.approx(r["k"] / r["N"]) and r["N"] == len(rows) for r in rows)
        else:
            assert {r["S"] for r in rows} == {len({tuple(r["subject"]) for r in rows})} and rows[0]["N"] == len(rows)
            by_subject = Counter(tuple(r["subject"]) for r in rows)
            for r in rows:
                assert r["m"] == by_subject[tuple(r["subject"])]
                assert r["inclusion_prob"] == pytest.approx(r["k_expected"] / r["S"] / r["m"])
            assert max(Counter(tuple(r["subject"]) for r in rows if r["selected"]).values(), default=0) <= 1
    m = json.loads((tmp_path / "rounds" / D / "manifests" / "curate-round.json").read_text())
    for stratum, rows in strata.items():
        c = m["counts"]["/".join(stratum)]
        assert sum(r["inclusion_prob"] for r in rows) == pytest.approx(min(c["target"], c["selected"]))


def test_two_stage_probabilities_are_exact():
    """Monte Carlo: selection frequencies match the recorded inclusion probabilities."""
    def pool():
        cs = []
        for w, fam, h, subjects in (("w_a", "war", 20, 3), ("w_a", "alive", 20, 1), ("w_b", "war", 20, 5),
                                    ("w_b", "wonder", 40, 1)):
            for s in range(subjects):
                for i in range(s + 1):  # subject s has s + 1 questions
                    q = {"id": f"q_{w}{fam}{h}{s}{i}", "world_id": w, "template_family": fam, "horizon": h,
                         "params": {"civ": f"c{s}"}}
                    cs.append(cr.Candidate(question=q, q=0.5))
        return cs

    trials, hits = 4000, Counter()
    for t in range(trials):
        cs = pool()
        cr.two_stage(cs, 4, random.Random(t), ["freeciv", "mid1"])
        hits.update(c.id for c in cs if c.selected)
        assert sum(c.selected for c in cs) == 4
    pis = {c.id: c.pi for c in cs}
    assert sum(pis.values()) == 4
    for qid, pi in pis.items():
        assert hits[qid] / trials == pytest.approx(float(pi), abs=0.03)
    assert pis["q_w_aalive2000"] == 1  # a one-subject cell below its share: its subject is always taken


def test_short_cells_and_strata_warn_that_every_subject_is_taken():
    def pool(subjects):
        return [cr.Candidate(question={"id": f"q_{w}{s}{i}", "world_id": w, "template_family": "war", "horizon": 20,
                                       "params": {"civ": f"c{s}"}}, q=0.5)
                for w, n in subjects for s in range(n) for i in range(2)]

    (w,) = cr.two_stage(pool([("w_a", 1), ("w_b", 1), ("w_c", 5)]), 4, random.Random(0), ["freeciv", "mid1"])
    assert w == "freeciv/mid1: 2 of 3 cells have fewer subjects than their share (2): all their subjects taken" \
                " (one question each)"
    (w,) = cr.two_stage(pool([("w_a", 2)]), 4, random.Random(0), ["freeciv", "mid1"])
    assert w == "freeciv/mid1: 2 subjects for 4: all 2 subjects taken (one question each)"


def test_water_fill_and_band_split():
    assert cr.water_fill({"a": 1, "b": 5, "c": 5}, 7) == {"a": 1, "b": 3, "c": 3}
    assert cr.water_fill({"a": 1, "b": 5, "c": 5}, 6) == {"a": 1, "b": Fraction(5, 2), "c": Fraction(5, 2)}
    from fbsim_live.roundcfg import parse_selection

    bands = parse_selection(SELECTION, {"micropolis", "freeciv"}).q_bands["freeciv"]
    assert cr.split_by_shares(1100, bands) == {"tail": 300, "mid1": 150, "mid2": 150, "mid3": 150, "mid4": 150,
                                               "mid5": 150, "mirror": 50}
    assert cr.split_by_shares(30, bands) == {"tail": 8, "mid1": 4, "mid2": 4, "mid3": 4, "mid4": 4, "mid5": 4,
                                             "mirror": 2}


def test_determinism(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    cr.curate_round(setup(a), D)
    cr.curate_round(setup(b), D)
    for name in ("selection.jsonl", f"resolutions_{D}.json", f"questions_{D}_fbs.json"):
        assert (a / "rounds" / D / name).read_bytes() == (b / "rounds" / D / name).read_bytes()
    cr.curate_round(setup(c, dict(CONFIG, seed=CONFIG["seed"] + 1)), D)
    assert [r["selected"] for r in selection(a)] != [r["selected"] for r in selection(c)]


def test_spares_in_order_and_same_simulator(tmp_path):
    # M1 rejected: F2 (freeciv) is skipped, M2 failed is skipped, M3 replaces it; F0 failed: F2 replaces it.
    ctx = setup(tmp_path, statuses={1: "rejected", 2: "failed", 5: "failed"})
    m = cr.curate_round(ctx, D)
    ids = world_ids(tmp_path)
    assert m["worlds"] == [ids[0], ids[6], ids[4], ids[3]]
    assert m["replaced"] == [{"primary": ids[1], "status": "rejected", "spare": ids[6]},
                             {"primary": ids[2], "status": "failed", "spare": ids[4]}]


@pytest.mark.parametrize("markers, failed", [
    ({"trunk": "failed"}, True), ({"trunk": "done", "resolve": "failed"}, True), ({"trunk": "done"}, False),
])
def test_freeciv_stage_markers(tmp_path, markers, failed):
    # FreeCiv primary 2 has no manifest.json: a failed stage marker makes it failed, so spare 4 replaces it.
    ctx = setup(tmp_path, statuses={2: None})
    ids = world_ids(tmp_path)
    for stage, status in markers.items():
        ctx.private.write(f"bank/{ids[2]}/aux/{stage}.json", json.dumps({"status": status}).encode(), expect="any")
    if failed:
        m = cr.curate_round(ctx, D)
        assert m["replaced"] == [{"primary": ids[2], "status": "failed", "spare": ids[4]}]
    else:
        with pytest.raises(cr.CurateRoundError, match="1 world"):
            cr.curate_round(ctx, D)


def test_short_round_stops(tmp_path):
    ctx = setup(tmp_path, statuses={0: "failed", 1: "rejected", 5: "failed"})
    with pytest.raises(cr.CurateRoundError, match="micropolis has 1 of 2"):
        cr.curate_round(ctx, D)
    assert not (tmp_path / "rounds" / D / "manifests" / "curate-round.json").exists()


def test_unfinished_worlds_stop(tmp_path):
    ctx = setup(tmp_path, statuses={3: None, 6: "running"})
    before = snapshot(tmp_path)
    ids = world_ids(tmp_path)
    with pytest.raises(cr.CurateRoundError, match="2 world") as e:
        cr.curate_round(ctx, D)
    assert ids[3] in str(e.value) and ids[6] in str(e.value) and ids[0] not in str(e.value)
    assert snapshot(tmp_path) == before


def test_list_worlds_must_be_done(tmp_path):
    ctx = setup(tmp_path)
    (tmp_path / "rounds" / D / "manifests" / "list-worlds.json").unlink()
    with pytest.raises(cr.CurateRoundError, match="list-worlds has not finished"):
        cr.curate_round(ctx, D)


def test_claim_by_another_round_stops(tmp_path):
    ctx = setup(tmp_path)
    wid = world_ids(tmp_path)[3]
    (tmp_path / "bank" / wid / "used_data.json").write_text(json.dumps({"world_id": wid, "round": D2}))
    before = snapshot(tmp_path)
    with pytest.raises(cr.CurateRoundError, match=f"{wid} is already used by round '{D2}'"):
        cr.curate_round(ctx, D)
    assert snapshot(tmp_path) == before


def test_rerun_after_a_failure_accepts_its_own_claims(tmp_path, monkeypatch):
    ctx = setup(tmp_path)
    real = cr.write_once

    def fail(storage, path, data):
        raise cr.CurateRoundError("simulated")

    monkeypatch.setattr(cr, "write_once", fail)
    with pytest.raises(cr.CurateRoundError, match="simulated"):
        cr.curate_round(ctx, D)
    m = json.loads((tmp_path / "rounds" / D / "manifests" / "curate-round.json").read_text())
    assert m["status"] == "failed" and (tmp_path / "bank" / world_ids(tmp_path)[0] / "used_data.json").exists()
    monkeypatch.setattr(cr, "write_once", real)
    assert cr.curate_round(ctx, D)["status"] == "done"


def test_staged_question_set_holds_only_allowlisted_fields(tmp_path):
    cr.curate_round(setup(tmp_path), D)
    text = (tmp_path / "rounds" / D / f"questions_{D}_fbs.json").read_text()
    qset = json.loads(text)
    assert set(qset) == {"round", "forecast_due_date", "question_set", "sources", "world_reports", "questions"}
    assert all(list(q) == list(cr.PUBLIC_FIELDS) for q in qset["questions"])
    assert all(q["background"] == "N/A" for q in qset["questions"])
    for bad in ('"key"', '"arm_id"', '"q"', '"outcomes"', '"inclusion_prob"', '"params"', '"stratum"', "a_secret"):
        assert bad not in text
    assert not any(str(s) in text for s in SEEDS)


def test_rerun_after_done_writes_nothing(tmp_path):
    ctx = setup(tmp_path)
    first = cr.curate_round(ctx, D)
    before = snapshot(tmp_path)
    later = JobContext(job="curate-round", env=ctx.env, commit="def456", dirty=False, _key=K, buckets=ctx.buckets,
                       started="2099-01-01T00:00:00+00:00")
    assert cr.curate_round(later, D) == first
    assert snapshot(tmp_path) == before


def test_changed_round_json_is_refused(tmp_path):
    ctx = setup(tmp_path)
    changed = copy.deepcopy(CONFIG)
    changed["seed"] += 1
    (tmp_path / "rounds" / D / "round.json").write_text(json.dumps(changed))
    with pytest.raises(cr.CurateRoundError, match="round.json changed after list-worlds"):
        cr.curate_round(ctx, D)
    assert not (tmp_path / "rounds" / D / "manifests" / "curate-round.json").exists()


def test_cli_runs_the_job(tmp_path, capsys):
    from fbsim_live import cli

    setup(tmp_path / "fbs-private")
    cli.main(["--env", "local", "--local-root", str(tmp_path), "curate-round", "--round", D])
    assert "curated round" in capsys.readouterr().out
    cli.main(["--env", "local", "--local-root", str(tmp_path), "curate-round", "--round", D])
    assert "nothing written" in capsys.readouterr().out


def test_cloud_wait_prints_the_draw(tmp_path, monkeypatch, capsys):
    import argparse

    from fbsim_live import runners
    from fbsim_live.envs import Env
    from fbsim_live.registry import load_jobs
    from google.cloud import run_v2

    ctx = setup(tmp_path)
    m = cr.curate_round(ctx, D)

    class Operation:
        metadata = type("M", (), {"name": "projects/p/locations/r/jobs/j/executions/e1"})()

        def result(self, timeout=None):
            return run_v2.Execution(name="executions/e1", succeeded_count=1)

    monkeypatch.setattr(run_v2, "JobsClient", lambda: type("C", (), {"run_job": lambda self, request: Operation()})())
    monkeypatch.setattr(runners, "make_context", lambda *a, **k: ctx)  # dev storage would need credentials
    dev = Env(name="dev", kind="gcp", buckets={"private": "p", "public": "q"}, project="proj", region="us-central1")
    runners.submit(load_jobs()["curate-round"], dev, argparse.Namespace(round=D), ["--round", D], "unused",
                   wait=True, dry_run=False)
    out = capsys.readouterr().out
    assert "executions/e1: 1 succeeded" in out and f"curated round {D}: {m['n_selected']} questions" in out
    for s, c in m["counts"].items():
        assert f"  {s}: {c['selected']} of {c['pool']} (target {c['target']})" in out

    failed = {**m, "status": "failed", "failure": "world w_x is already used"}
    (tmp_path / "rounds" / D / "manifests" / "curate-round.json").write_text(json.dumps(failed))
    runners.submit(load_jobs()["curate-round"], dev, argparse.Namespace(round=D), ["--round", D], "unused",
                   wait=True, dry_run=False)
    assert f"curate-round of round {D} is failed: world w_x is already used" in capsys.readouterr().out


@pytest.mark.parametrize("change, match", [
    (lambda s: s.pop("n_questions"), "exactly the round's simulators"),
    (lambda s: s["n_questions"].pop("freeciv"), "exactly the round's simulators"),
    (lambda s: s["n_questions"].update(micropolis=200), "binary"),
    (lambda s: s["n_questions"]["freeciv"].update(binary=-1), "integers"),
    (lambda s: s.update(max_per_world=50), "unknown fields"),
    (lambda s: s.update(q_bands={"micropolis": {"all": [0, 1]}}, band_shares={"micropolis": {"all": 1}}),
     "only for"),
    (lambda s: s.update(q_bands={"freeciv": {"low": [0, 0.5], "high": [0.5, 1]}}), "both"),
    (lambda s: s.update(q_bands={"freeciv": {"low": [0, 0.5], "high": [0.6, 1]}},
                        band_shares={"freeciv": {"low": 1, "high": 1}}), "without gaps"),
    (lambda s: s.update(q_bands={"freeciv": {"low": [0, 0.5], "high": [0.5, 1]}},
                        band_shares={"freeciv": {"low": 1}}), "exactly the bands"),
    (lambda s: s.update(exclude={"q_le": 0.5, "q_ge": 0.5}), "exclude"),
    (lambda s: s.update(conditional={"natural": 10, "interventional": 0}), "no conditional"),
    (lambda s: s.clear(), "n_questions"),
])
def test_bad_selection_is_refused(change, match):
    cfg = copy.deepcopy(CONFIG)
    parse_round_config(cfg, D)
    change(cfg["selection"])
    with pytest.raises(RoundConfigError, match=match):
        parse_round_config(cfg, D)
    del cfg["selection"]
    with pytest.raises(RoundConfigError, match="selection is missing"):
        parse_round_config(cfg, D)


def test_custom_bands():
    cfg = copy.deepcopy(CONFIG)
    cfg["selection"] |= {"q_bands": {"freeciv": {"high": [0.5, 1], "low": [0, 0.5]}},
                         "band_shares": {"freeciv": {"low": 3, "high": 1}}}
    bands = parse_round_config(cfg, D).selection.q_bands["freeciv"]
    assert [(b.name, b.lo, b.hi, b.share) for b in bands] == [("low", 0, 0.5, 3), ("high", 0.5, 1, 1)]
