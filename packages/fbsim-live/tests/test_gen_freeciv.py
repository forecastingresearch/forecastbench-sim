"""gen-freeciv-*: world model, candidates from the snapshot, resolution from continuation series, stage states."""

import gzip
import json
import time

import pytest
from fbsim_live.context import JobContext
from fbsim_live.envs import load_env_config
from fbsim_live.ids import check_definition
from fbsim_live.jobs import gen_freeciv as gf
from fbsim_live.jobs.gen_freeciv import batch_tasks, build_resolution, candidates
from fbsim_live.storage import ANY, LocalStorage
from fbsim_live.worlds import FreecivWorld

KEY = bytes(32)
S = 50


def test_world_model():
    w = FreecivWorld(n_players=5, barbarians=True, trunk_seed=1_234_567, snapshot_turn=60)
    check_definition(w.world_definition())
    assert w.trunk_definition() == {"kind": "trunk", "version": 1, "simulator": "freeciv", "n_players": 5,
                                    "barbarians": True, "trunk_seed": 1_234_567}
    for bad in ({"trunk_seed": 999_999}, {"trunk_seed": 2**31}, {"snapshot_turn": 49}, {"n_players": 0},
                {"n_players": 9}, {"barbarians": "default"}):
        with pytest.raises(ValueError):
            FreecivWorld(**{"n_players": 5, "barbarians": True, "trunk_seed": 1_234_567, "snapshot_turn": 60, **bad})


def state() -> dict:
    return {"turn": S, "nations": {"0": "Danish", "1": "Zulu"}, "alive": {"0": True, "1": True},
            "score": {"0": 40, "1": 30}, "gold": {"0": 100, "1": 50}, "cities": {"0": 3, "1": 0},
            "techs": {"0": ["Alphabet"], "1": []}, "gov": {"0": "Despotism", "1": "Anarchy"},
            "dipl": {"0-1": "War"}, "wonders_left": ["Colossus"], "all_techs": ["Alphabet", "Bronze Working"]}


def series(alive1=True, cities0=(3, 4, 5), war=True, tech_turn=52, wonder=None) -> dict:
    n = len(cities0)
    return {"version": 1, "first_turn": S + 1, "last_turn": S + n,
            "alive": {"0": [True] * n, "1": [True] * (n - 1) + [alive1]},
            "score": {"0": [41] * n, "1": [31] * n}, "gold": {"0": [100] * n, "1": [50] * n},
            "cities": {"0": list(cities0), "1": [1] * n}, "techs": {"0": [1, 2, 2], "1": [0] * n},
            "gov": {"0": ["Despotism"] * n, "1": ["Anarchy"] * (n - 1) + ["Monarchy"]},
            "dipl": {"0-1": ["War"] * (n - 1) + ["War" if war else "Peace"]},
            "tech_events": [[tech_turn, "0", "Bronze Working", 1]], "wonders": wonder or {}}


def params(n=3, horizons=(3,)) -> dict:
    return {"world_id": "w_test", "snapshot_turn": S,
            "key": {"n_players": 2, "barbarians": False, "trunk_seed": 1_234_567},
            "settings": {"horizons": list(horizons), "n_continuations": n, "templates": "all", "interventions": [],
                         "report": {}}}


def test_candidates_come_from_the_snapshot():
    cs = candidates(state(), "all")
    fams = {c["family"] for c in cs}
    assert fams == {"score", "cities", "techs", "gold", "alive", "cities_at_least", "cities_fewer", "techs_at_least",
                    "score_at_least", "knows_tech", "government", "war", "alliance", "wonder"}
    assert not any(c["family"] == "cities_fewer" and c["params"]["civ"] == "Zulu" for c in cs)  # no cities to lose
    assert {c["params"]["tech"] for c in cs if c["family"] == "knows_tech" and c["params"]["civ"] == "Danish"} == {
        "Bronze Working"}
    for c in cs:
        json.dumps(c["params"])
        assert all(isinstance(v, (str, int)) and not isinstance(v, bool) for v in c["params"].values())
    with pytest.raises(Exception, match="unknown template ids"):
        candidates(state(), ["freeciv.nope"])


def resolved(rows, **kw):
    files, fields = build_resolution(params(**kw), state(), rows, KEY, {"max_failed_continuations_share": 0.4})
    qs = [json.loads(x) for x in files["questions.jsonl"].splitlines()]
    rs = {r["id"]: r for r in map(json.loads, files["resolutions.jsonl"].splitlines())}
    return {(q["template_family"], json.dumps(q["params"], sort_keys=True)): rs[q["id"]] for q in qs}, qs, fields


def test_round_config_knows_every_template_family():
    from fbsim_live.worlds import FREECIV_TEMPLATES

    assert {c["family"] for c in candidates(state(), "all")} == set(FREECIV_TEMPLATES)


def test_resolution_from_series():
    rows = [{"index": 0, "seed": 1, "status": "ok", "series": series()},
            {"index": 1, "seed": 2, "status": "ok", "series": series(alive1=False, cities0=(3, 2, 2), war=False,
                                                                       tech_turn=54, wonder={"Colossus": [53, "1"]})},
            {"index": 2, "seed": 3, "status": "failed", "reason": "boom"}]
    got, qs, fields = resolved(rows)
    assert fields["status"] == "done" and fields["n_failed"] == 1 and fields["n_continuations"] == 2

    def out(fam, **p):
        return got[(fam, json.dumps(p, sort_keys=True))]

    assert out("alive", civ="Zulu")["outcomes"] == [1, 0]
    assert out("alive", civ="Zulu")["continuations"] == [0, 1]
    assert out("cities", civ="Danish", metric="cities")["outcomes"] == [5, 2]
    assert out("cities", civ="Zulu", metric="cities")["outcomes"] == [1, 0]  # 0 once it no longer exists
    assert out("cities_at_least", civ="Danish", threshold=5)["outcomes"] == [1, 0]
    assert out("cities_fewer", civ="Danish", threshold=3)["outcomes"] == [0, 1]
    assert out("knows_tech", civ="Danish", tech="Bronze Working")["outcomes"] == [1, 0]  # learned at 52 / 54
    assert out("war", civ="Danish", other="Zulu")["outcomes"] == [1, 0]
    assert out("government", civ="Zulu", government="Monarchy")["outcomes"] == [1, 0]  # dead: No
    assert out("wonder", wonder="Colossus")["outcomes"] == [0, 1]
    assert out("wonder", wonder="Colossus")["q"] == 0.5
    assert all("{T}" not in q["question"] + q["resolution_criteria"] for q in qs)
    assert len({q["id"] for q in qs}) == len(qs)


def test_too_many_failed_continuations_reject_the_world():
    rows = [{"index": 0, "seed": 1, "status": "ok", "series": series()}] + [
        {"index": i, "seed": i, "status": "failed", "reason": "x"} for i in (1, 2)]
    _, _, fields = resolved(rows)
    assert fields["status"] == "rejected" and "2 of 3" in fields["failure"]


def test_batch_tasks_cover_every_continuation_once():
    worlds = [params(n=10) | {"world_id": "a"}, params(n=3) | {"world_id": "b"}]
    tasks = batch_tasks(worlds, 4)
    assert [(w["world_id"], b, list(r)) for w, b, r in tasks] == [
        ("a", 0, [0, 1, 2, 3]), ("a", 1, [4, 5, 6, 7]), ("a", 2, [8, 9]), ("b", 0, [0, 1, 2])]


def test_small_scores_give_distinct_questions():
    st = state() | {"score": {"0": 0, "1": 2}}
    cs = candidates(st, "all")
    keys = [(c["template_id"], json.dumps(c["params"], sort_keys=True)) for c in cs]
    assert len(keys) == len(set(keys))
    thresholds = {civ: sorted(c["params"]["threshold"] for c in cs
                              if c["family"] == "score_at_least" and c["params"]["civ"] == civ)
                  for civ in ("Danish", "Zulu")}
    assert thresholds == {"Danish": [1], "Zulu": [3, 4]}
    files, _ = build_resolution(params(), st, [{"index": i, "seed": i, "status": "ok", "series": series()}
                                               for i in range(3)], KEY, {})
    ids = [json.loads(x)["id"] for x in files["questions.jsonl"].splitlines()]
    assert len(ids) == len(set(ids))


def test_templates_are_checked_against_every_template():
    assert {c["template_id"] for c in candidates(state(), "all")} == set(gf.TEMPLATE_IDS)
    st = state() | {"wonders_left": []}
    assert candidates(st, ["freeciv.wonder"]) == []  # a known template with no candidate in this world
    assert {c["family"] for c in candidates(st, ["freeciv.wonder", "freeciv.war"])} == {"war"}


def test_question_texts_say_the_current_state_and_criteria_what_they_resolve_to():
    cands = candidates(state(), "all")
    q = next(c for c in cands if c["family"] == "war")
    assert f"(They are at war at turn {S}.)" in q["text"]
    never = state()
    never["dipl"] = {pair: "Never met" for pair in never["dipl"]}
    q = next(c for c in candidates(never, "all") if c["family"] == "war")
    assert f"(They have never met at turn {S}.)" in q["text"]
    q = next(c for c in cands if c["family"] == "cities")
    assert q["criteria"].startswith(f"Resolves to the number of cities the {q['params']['civ']} civilization has ")
    if wonder := next((c for c in cands if c["family"] == "wonder"), None):
        assert f"complete the wonder {wonder['params']['wonder']} between" in wonder["text"]


def make_ctx(tmp_path) -> JobContext:
    return JobContext(job="gen-freeciv-trunks", env=load_env_config("local"), commit="abc", dirty=False,
                      _key=b"k" * 32,
                      buckets={"private": LocalStorage(tmp_path), "public": LocalStorage(tmp_path / "pub")})


def test_a_failed_trunk_is_redone(tmp_path, monkeypatch, capsys):
    from fbsim_live.status import round_status

    ctx, p, d = make_ctx(tmp_path), params(), "2027-01-01"
    ctx.private.write(f"rounds/{d}/world_ids.jsonl", b'"w_test"\n', expect=ANY)

    def boom(*a):
        raise RuntimeError("stack fell over")

    monkeypatch.setattr(gf, "build_trunk", boom)
    assert gf.gen_trunk(ctx, p, d, "sha", {}, gf.task_deadline(3600)) == "failed"
    assert "FBS_FAILED_FINAL job=gen-freeciv-trunks env=local task=0/1 attempt=1/1 world w_test trunk: RuntimeError: stack fell over" in (
        capsys.readouterr().err)
    assert gf.stage_status(ctx, "w_test") == "failed" and not (tmp_path / "bank/w_test/manifest.json").exists()
    assert [(r["status"], r["failure"]) for r in round_status(ctx, d)] == [("failed", "RuntimeError: stack fell over")]

    done = {"status": "done", "failure": None, "alive_civs": 2}
    monkeypatch.setattr(gf, "build_trunk", lambda *a: ({"aux/snapshot.json": b"{}"}, done))
    assert gf.gen_trunk(ctx, p, d, "sha", {}, gf.task_deadline(3600)) == "done"
    assert gf.stage_status(ctx, "w_test") == "trunk"
    assert [r["status"] for r in round_status(ctx, d)] == ["trunk done"]
    gf.gen_trunk(ctx, p, d, "sha", {}, gf.task_deadline(3600))
    assert "w_test: trunk done, skipped" in capsys.readouterr().out


def test_a_failed_resolve_is_recorded_and_redone(tmp_path, monkeypatch, capsys):
    from fbsim_live.status import round_status

    ctx, p, d = make_ctx(tmp_path), params(n=2), "2027-01-01"
    ctx.private.write(f"rounds/{d}/world_ids.jsonl", b'"w_test"\n', expect=ANY)
    ctx.private.write("bank/w_test/aux/trunk.json", b'{"status": "done"}', expect=ANY)
    ctx.private.write(gf.batch_path("w_test", 0), gzip.compress(b"".join(
        json.dumps({"index": i, "seed": i, "status": "ok", "series": series()}).encode() + b"\n" for i in range(2))),
        expect=ANY)
    ctx.private.write("bank/w_test/aux/snapshot.json", b"{}", expect=ANY)  # not a state: resolve fails
    assert gf.gen_resolve(ctx, p, d, "sha", {}, 8) == "failed"
    marker = json.loads(ctx.private.read(gf.resolve_marker("w_test"))[0])
    assert marker["status"] == "failed" and marker["finished"] and "resources" in marker and marker["failure"]
    assert "world w_test resolve: " in capsys.readouterr().err
    assert gf.stage_status(ctx, "w_test") == "resolve failed"
    assert [(r["status"], r["failure"]) for r in round_status(ctx, d)] == [("resolve failed", marker["failure"])]

    ctx.private.write("bank/w_test/aux/snapshot.json", json.dumps(state()).encode(), expect=ANY)
    assert gf.gen_resolve(ctx, p, d, "sha", {}, 8) == "done"  # the rerun redoes it; manifest.json wins
    assert gf.stage_status(ctx, "w_test") == "done" and [r["status"] for r in round_status(ctx, d)] == ["done"]


def fake_live(monkeypatch, tmp_path, error_of):
    """freeciv_world.live without a stack: continuation i raises error_of(i) unless it is None."""
    pytest.importorskip("freeciv_world")
    from freeciv_world import live

    monkeypatch.setattr(live, "recordings_root", lambda: tmp_path / "rec")
    monkeypatch.setattr(live, "SERVER_SAVES", tmp_path / "server")
    monkeypatch.setattr(live, "untar_saves", lambda data, dest: [])
    monkeypatch.setattr(live, "wait_for_stack", lambda timeout_s=300: 0.0)
    monkeypatch.setattr(live, "compact_series", lambda saves, n, w: series())

    def run(rec, S, end, seed, user, log, timeout_s):
        if (err := error_of(live, int(user.removeprefix("cont")))) is not None:
            raise err
        return []

    monkeypatch.setattr(live, "run_continuation", run)


@pytest.mark.parametrize("cause", ["infra", "out of time"])
def test_a_batch_to_redo_is_not_written(tmp_path, monkeypatch, cause):
    fake_live(monkeypatch, tmp_path, lambda live, i: live.FreecivInfraError("port gone") if i == 1 else None)
    deadline = gf.task_deadline(3600) if cause == "infra" else time.monotonic()
    with pytest.raises(gf.RetryBatch, match=r"(1|3) of 3 continuations to redo, the batch is not written"):
        gf.build_batch(params(), b"", {"improvements": {}}, range(3), 2, tmp_path, bytes(32), deadline)
    ctx = make_ctx(tmp_path)
    ctx.private.write("bank/w_test/aux/trunk.json", b'{"status": "done"}', expect=ANY)
    ctx.private.write("bank/w_test/aux/trunk_saves.tar", b"", expect=ANY)
    ctx.private.write("bank/w_test/aux/ruleset.json.gz", gzip.compress(b'{"improvements": {}}'), expect=ANY)
    assert not gf.gen_batch(ctx, params(), 0, range(3), 2, deadline)
    assert ctx.private.read(gf.batch_path("w_test", 0)) is None


def test_a_failure_in_the_game_is_recorded_in_the_batch(tmp_path, monkeypatch):
    fake_live(monkeypatch, tmp_path, lambda live, i: live.FreecivRunError("no savegame") if i == 1 else None)
    data = gf.build_batch(params(), b"", {"improvements": {}}, range(3), 2, tmp_path, bytes(32), gf.task_deadline(3600))
    rows = [json.loads(x) for x in gzip.decompress(data).splitlines()]
    assert [r["status"] for r in rows] == ["ok", "failed", "ok"]
    assert rows[1]["reason"] == "FreecivRunError: no savegame"


def test_a_written_batch_records_its_resources(tmp_path, monkeypatch):
    fake_live(monkeypatch, tmp_path, lambda live, i: None)
    ctx = make_ctx(tmp_path)
    ctx.private.write("bank/w_test/aux/trunk.json", b'{"status": "done"}', expect=ANY)
    ctx.private.write("bank/w_test/aux/trunk_saves.tar", b"", expect=ANY)
    ctx.private.write("bank/w_test/aux/ruleset.json.gz", gzip.compress(b'{"improvements": {}}'), expect=ANY)
    assert gf.gen_batch(ctx, params(), 0, range(3), 2, gf.task_deadline(3600))
    rec = json.loads(ctx.private.read(gf.batch_record_path("w_test", 0))[0])
    assert rec["continuations"] == [0, 3] and rec["finished"] and {"wall_s", "cpu_s"} <= set(rec["resources"])
    assert len(gf.read_batches(ctx, params(), 3)) == 3  # resolve reads the batch file alone


def test_round_config_checks_freeciv_template_ids():
    from fbsim_live.roundcfg import RoundConfigError, parse_round_config

    def config(templates):
        return {"schema_version": 1, "round": "2027-02-14", "forecast_due_date": "2027-02-14", "seed": 1,
                "defaults": {"freeciv": {"snapshot_turn": 60, "horizons": [20], "n_continuations": 4,
                                         "templates": templates, "interventions": [], "report": {}}},
                "quality_filter": {"freeciv": {"max_failed_continuations_share": 0.1}},
                "worlds": [{"simulator": "freeciv", "role": "primary", "n_players": 5, "barbarians": True,
                            "trunk_seed": 1_234_567}],
                "selection": {"n_questions": {"freeciv": {"binary": 10, "numeric": 2}}, "exclude": {"q_le": 0.0, "q_ge": 1.0}, "conditional": {"natural": 0, "interventional": 0}}}

    parse_round_config(config(["freeciv.wonder"]), "2027-02-14")
    with pytest.raises(RoundConfigError, match=r"unknown template ids \['freeciv.nope'\]"):
        parse_round_config(config(["freeciv.wonder", "freeciv.nope"]), "2027-02-14")
