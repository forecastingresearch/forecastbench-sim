"""gen-micropolis helpers that need no engine."""

import json

import pytest

pytest.importorskip("micropolis_world")

from fbsim_live.jobs import gen_micropolis as gm


K = b"k" * 32
WORLD = {"kind": "world", "version": 1, "simulator": "micropolis", "city": "kobe", "disasters": True,
         "game_level": 1, "trunk_seed": 1918374651, "snapshot_turn": 1200}


def test_seeds_are_distinct_31_bit_stable_and_keyed():
    import hashlib
    import hmac

    from fbsim_live.ids import canonical_json

    a = gm.continuation_seeds(K, WORLD, "base", 2000)
    assert a == gm.continuation_seeds(K, WORLD, "base", 2000)
    assert len(set(a)) == 2000 and all(0 <= s < 2**31 for s in a)
    assert a[:10] == gm.continuation_seeds(K, WORLD, "base", 10)
    assert a[0] == int.from_bytes(hmac.new(K, canonical_json([WORLD, "base", 0, 0]), hashlib.sha256).digest()[:4],
                                  "big") & 0x7FFFFFFF
    for other in ({"snapshot_turn": 1201}, {"city": "kyoto"}, {"game_level": 0}, {"disasters": False}):
        assert a != gm.continuation_seeds(K, WORLD | other, "base", 2000), other
    assert a != gm.continuation_seeds(b"j" * 32, WORLD, "base", 2000)


def test_check_settings():
    ok = {"templates": "all", "interventions": [], "report": {}}
    gm.check_settings(ok)
    for bad, match in (({"report": {"history": 3}}, "unknown keys"), ({"report": {"variant": "snapshot"}}, "variant"),
                       ({"templates": ["micropolis.B3"]}, "unknown template"),
                       ({"interventions": [{"x": 1}]}, "not supported")):
        with pytest.raises(gm.GenMicropolisError, match=match):
            gm.check_settings(ok | bad)


def test_round_config_knows_every_template():
    from fbsim_live import worlds

    for censor in (True, False):
        ids = [t["template_id"].removeprefix("micropolis.") for t in gm.candidate_templates("all", censor)]
        assert sorted(ids) == sorted(t for t in worlds.MICROPOLIS_BINARY_TEMPLATES + worlds.MICROPOLIS_NUMERIC_TEMPLATES
                                     if not (censor and t == "totalFunds"))
    gm.check_settings({"templates": [f"micropolis.{t}" for t in ids if t != "totalFunds"], "interventions": [],
                       "report": {"censor_funds": False}})


def test_binary_criteria_state_their_own_condition():
    from micropolis_world.binary_questions import QUESTIONS

    text = {q.qid: q.text for q in QUESTIONS}
    assert set(gm.EVENT_CRITERIA) | set(gm.STATE_CRITERIA) == set(text)
    assert not set(gm.EVENT_CRITERIA) & set(gm.STATE_CRITERIA)
    for qid, q in text.items():
        c = gm.resolution_criteria({"type": "binary", "qid": qid}, 1200, 1344)
        assert "this" not in c.split() and c.endswith("otherwise No.") and "{" not in c
        if qid in gm.EVENT_CRITERIA:
            assert "between the current turn and turn {HORIZON}" in q and "in turns 1201 to 1344, inclusive" in c
        elif "yearly checkpoint" in q:
            assert "(turns 1248, 1296 and 1344)" in c
        else:
            assert "at turn {HORIZON}" in q and "end of turn 1344" in c
    a24 = gm.resolution_criteria({"type": "binary", "qid": "A24"}, 96, 192)
    assert "(turns 144 and 192)" in a24 and "after turn 0 (turns 48 and 96)" in a24
    assert '"Major earthquake reported!" at least twice' in gm.resolution_criteria(
        {"type": "binary", "qid": "A18"}, 96, 192)


def test_numeric_criteria_name_the_metric():
    c = gm.resolution_criteria({"type": "numeric", "metric": "trafficAverage"}, 96, 192)
    assert c == "Resolves to the average traffic at the end of turn 192, as recorded by the Micropolis engine."


def test_candidate_templates():
    all_t = gm.candidate_templates("all", censor_funds=True)
    ids = [t["template_id"] for t in all_t]
    assert len(ids) == len(set(ids)) == 25 + 5
    assert "micropolis.A25" in ids and "micropolis.totalFunds" not in ids
    assert "micropolis.totalFunds" in {t["template_id"] for t in gm.candidate_templates("all", censor_funds=False)}
    assert [t["template_id"] for t in gm.candidate_templates(["micropolis.A3"], True)] == ["micropolis.A3"]
    with pytest.raises(gm.GenMicropolisError, match="unknown template"):
        gm.candidate_templates(["micropolis.B3"], True)


def test_question_text_fills_the_turn():
    t = {"type": "numeric", "text": "What will the population be at turn {resolution_turn}?"}
    assert gm.question_text(t, 1344) == "What will the population be at turn 1344?"
    b = next(t for t in gm.candidate_templates("all", True) if t["type"] == "binary")
    assert "{" not in gm.question_text(b, 1344)


def _fake_run(seeds, failed):
    from micropolis_world import module_globals as g
    from micropolis_world.binary_questions import QUESTION_IDS
    from micropolis_world.live import WorldRun

    run = WorldRun(trunk_log=[{"tick": 0}], trunk_events=[], game_level=0, seeds=list(seeds))
    for h in (10, 20):
        run.answers[h] = [None if i in failed else {q: i % 2 == 0 for q in QUESTION_IDS} for i in range(len(seeds))]
        run.values[h] = {m: [None if i in failed else i for i in range(len(seeds))] for m in g.METRICS}
    run.series = [None if i in failed else {} for i in range(len(seeds))]
    run.failed = {i: "ValueError: boom" for i in failed}
    return run


def test_the_world_report_does_not_name_the_city(monkeypatch):
    import micropolis_world.live
    import micropolis_world.report
    from fbsim_live.context import JobContext

    calls = []
    monkeypatch.setattr(micropolis_world.live, "run_world", lambda *a, **k: _fake_run(a[6], set()))
    monkeypatch.setattr(micropolis_world.report, "render_world_report", lambda *a, **k: calls.append(a) or "report")
    ctx = JobContext.__new__(JobContext)
    object.__setattr__(ctx, "key", K)
    params = {"world_id": "w_x", "snapshot_turn": 100,
              "key": {"city": "kobe", "disasters": True, "game_level": 0, "trunk_seed": 5},
              "settings": {"horizons": [10, 20], "n_continuations": 4, "templates": ["micropolis.A1"],
                           "interventions": [], "report": {}}}
    gm.build_world(ctx, params, 1, {"max_failed_continuations_share": 0.3})
    assert calls[0][2] is None  # city_name: the renderer leaves out the City line


@pytest.mark.parametrize(("failed", "status"), [(set(), "done"), ({1}, "done"), ({1, 2}, "rejected"),
                                                ({0, 1, 2, 3}, "failed")])
def test_failed_continuations_are_counted_one_by_one(monkeypatch, failed, status):
    import micropolis_world.live
    import micropolis_world.report
    from fbsim_live.context import JobContext

    monkeypatch.setattr(micropolis_world.live, "run_world", lambda *a, **k: _fake_run(a[6], failed))
    monkeypatch.setattr(micropolis_world.report, "render_world_report", lambda *a, **k: "report")
    ctx = JobContext.__new__(JobContext)
    object.__setattr__(ctx, "key", K)
    params = {"world_id": "w_x", "snapshot_turn": 100,
              "key": {"city": "kobe", "disasters": True, "game_level": 0, "trunk_seed": 5},
              "settings": {"horizons": [10, 20], "n_continuations": 4, "templates": ["micropolis.A1",
                           "micropolis.cityPop"], "interventions": [], "report": {}}}
    if status == "failed":  # nothing to resolve from: the world fails (and is retried), it is not rejected
        with pytest.raises(gm.GenMicropolisError, match="all 4 continuations failed"):
            gm.build_world(ctx, params, 1, {"max_failed_continuations_share": 0.3})
        return
    files, fields = gm.build_world(ctx, params, 1, {"max_failed_continuations_share": 0.3})
    assert fields["status"] == status and fields["n_failed"] == len(failed)
    ok = [i for i in range(4) if i not in failed]
    res = [json.loads(line) for line in files["resolutions.jsonl"].decode().splitlines()]
    pop = next(r for r in res if r["summary"])
    assert pop["n"] == len(ok) and pop["outcomes"] == ok
    assert pop["continuations"] == (ok if failed else None)
    arm = json.loads(files["arms.jsonl"])
    assert arm["n"] == len(ok) and [f["index"] for f in arm["failed"]] == sorted(failed)


def test_seeds_in_text_matches_whole_numbers_only():
    text = "Population 31918374651 on 2027-01-01; funds 1,918,374,651 (that is, the seed); seed 771023485."
    assert gm.seeds_in_text(text, [1918374651, 771023485, 42, 31918]) == [771023485, 1918374651]
    assert gm.seeds_in_text("x19183746510", [1918374651]) == []
    assert gm.seeds_in_text("year 42", [42]) == []  # below MIN_TRUNK_SEED: not checked


def test_a_world_that_raises_gets_a_failed_manifest(tmp_path, monkeypatch, capsys):
    import micropolis_world.continuous_eval as ce
    from fbsim_live.context import JobContext
    from fbsim_live.envs import load_env_config
    from fbsim_live.storage import LocalStorage

    def boom(*a, **k):
        raise ValueError("engine fell over")

    monkeypatch.setattr(ce, "engine_commit_note", lambda: "stub")  # the real one needs the engine installed
    monkeypatch.setattr(gm, "build_world", boom)
    ctx = JobContext(job=gm.JOB, env=load_env_config("local"), commit="abc", dirty=False, _key=b"k" * 32,
                     buckets={"private": LocalStorage(tmp_path), "public": LocalStorage(tmp_path / "pub")})
    params = {"world_id": "w_x", "key": {"city": "kobe"}}
    m = gm.gen_world(ctx, params, "2027-01-01", "sha", 1, {})
    assert m["status"] == "failed" and m["failure"] == "ValueError: engine fell over" and m["outputs"] == []
    assert json.loads((tmp_path / "bank/w_x/manifest.json").read_text())["resources"]["wall_s"] >= 0
    assert ("FBS_FAILED_FINAL job=gen-micropolis env=local task=0/1 attempt=1/1 world w_x (kobe): ValueError"
            in capsys.readouterr().err)


def test_a_missing_engine_gives_a_failed_manifest(tmp_path, monkeypatch, capsys):
    import micropolis_world.continuous_eval as ce
    from fbsim_live.context import JobContext
    from fbsim_live.envs import load_env_config
    from fbsim_live.storage import LocalStorage

    def missing():
        raise RuntimeError("Engine dependencies not installed")

    monkeypatch.setattr(ce, "engine_commit_note", missing)
    ctx = JobContext(job=gm.JOB, env=load_env_config("local"), commit="abc", dirty=False, _key=K,
                     buckets={"private": LocalStorage(tmp_path), "public": LocalStorage(tmp_path / "pub")})
    m = gm.gen_world(ctx, {"world_id": "w_x", "key": {"city": "kobe"}}, "2027-01-01", "sha", 1, {})
    assert m["status"] == "failed" and m["failure"] == "RuntimeError: Engine dependencies not installed"
    assert m["engine_version"] is None and (tmp_path / "bank/w_x/manifest.json").is_file()
    assert "FBS_FAILED_FINAL" in capsys.readouterr().err


def _stream(S, H, seeds, extra=0):
    """A producer stream: a trunk to turn S, then len(seeds) + extra continuations of H turns."""
    from micropolis_world import module_globals as g

    def row(t, seed):
        return {"kind": "stats", "seed": seed, "tick": t * g.TICKS_PER_TURN, "cityClass": 1,
                "census": {"rubble": 0, "fire": 0, "road": 10}, **dict.fromkeys(g.METRICS, 1)}

    lines = [{"kind": "header", "city": "kobe", "disasters": True, "branchAt": S + 1, "trunkOutput": True,
              "gameLevel": 0, "nSeeds": len(seeds), "horizon": H},
             {"kind": "begin", "seed": None}, *(row(t, None) for t in range(S + 1)), {"kind": "end", "seed": None}]
    for i, s in enumerate([*seeds, *range(1, extra + 1)]):
        lines += [{"kind": "begin", "seed": s}, *(row(t, s) for t in range(S + 1, S + H + 1)),
                  {"kind": "end", "seed": s, "index": i}]
    return [json.dumps(x) for x in lines]


def test_consume_tallies_a_stream():
    from micropolis_world.live import consume

    run = consume(_stream(48, 48, [7, 8]), "kobe", True, 0, 48, [48], [7, 8], ["cityPop"])
    assert run.seeds == [7, 8] and not run.failed and run.values[48]["cityPop"] == [1, 1]


def test_consume_refuses_more_continuations_than_seeds():
    from micropolis_world.ground_truth import StreamError
    from micropolis_world.live import consume

    with pytest.raises(StreamError, match="one more than the 2 seeds"):
        consume(_stream(48, 48, [7, 8], extra=1), "kobe", True, 0, 48, [48], [7, 8], [])


def test_a_structural_violation_fails_the_world(monkeypatch):
    from micropolis_world import live

    def violated(city, answers):
        raise ValueError(f"{city}: structurally impossible question(s) resolved Yes: A17")

    monkeypatch.setattr(live, "check_structural_constraints", violated)
    with pytest.raises(live.StructuralViolation, match="kobe continuation 0, horizon 48: kobe: .* A17"):
        live.consume(_stream(48, 48, [7]), "kobe", True, 0, 48, [48], [7], [])


def test_a_bad_stream_reports_the_producers_exit_code_and_stderr(monkeypatch, tmp_path):
    from micropolis_world import live

    monkeypatch.setattr(live, "producer_command", lambda *a: ["sh", "-c", "echo '{\"kind\": '; echo boom >&2; exit 3"])
    monkeypatch.setattr(live.g, "engine_app_path", lambda **k: tmp_path)
    with pytest.raises(RuntimeError, match=r"JSONDecodeError: .*exit code 3, stderr:\nboom"):
        live.run_shard("kobe", 1918374651, True, 0, 48, [48], [7], [])
