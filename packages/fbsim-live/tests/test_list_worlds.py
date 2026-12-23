"""list-worlds end to end against a local folder."""

import copy
import json

import pytest
from fbsim_live import worlds
from fbsim_live.context import JobContext
from fbsim_live.envs import load_env_config
from fbsim_live.jobs.list_worlds import (
    ListWorldsError,
    compute_ids,
    list_worlds,
    record_in_ledger,
    upload_round_config,
)
from fbsim_live.roundcfg import RoundConfigError, parse_round_config
from fbsim_live.storage import Conflict, LocalStorage

K = bytes(range(32))
D1, D2 = "2027-02-14", "2027-06-06"

CONFIG = {
    "schema_version": 1,
    "round": D1,
    "forecast_due_date": D1,
    "seed": 5520918374465530921,
    "defaults": {"micropolis": {
        "snapshot_turn": 1200, "horizons": [144, 240, 336, 480], "n_continuations": 1000, "templates": "all",
        "interventions": [], "report": {"variant": "default", "history_freq": 24, "census": True, "censor_funds": True},
    }},
    "quality_filter": {"micropolis": {"max_failed_continuations_share": 0.02}},
    "worlds": [
        {"simulator": "micropolis", "role": "primary", "city": "kobe", "disasters": True, "game_level": 1, "trunk_seed": 1606243817},
        {"simulator": "micropolis", "role": "primary", "city": "kyoto", "disasters": True, "game_level": 0, "trunk_seed": 771023485},
        {"simulator": "micropolis", "role": "spare", "city": "haight", "disasters": True, "game_level": 2, "trunk_seed": 1301947265, "snapshot_turn": 1440},
    ],
    "selection": {"n_questions": {"micropolis": {"binary": 10, "numeric": 2}}, "exclude": {"q_le": 0.0, "q_ge": 1.0}, "conditional": {"natural": 0, "interventional": 0}},
}


def setup(tmp_path, cfg, d=D1):
    """A context whose private bucket is tmp_path, holding cfg as round D's round.json."""
    (tmp_path / "rounds" / d).mkdir(parents=True, exist_ok=True)
    (tmp_path / "rounds" / d / "round.json").write_text(json.dumps(cfg))
    return JobContext(job="list-worlds", env=load_env_config("local"), commit="abc123", dirty=False, _key=K,
                      buckets={"private": LocalStorage(tmp_path), "public": LocalStorage(tmp_path / "unused")})


def run(ctx, d=D1):
    return list_worlds(ctx, d)


def read(tmp_path, path):
    return json.loads((tmp_path / path).read_text())


def round2(**world0):
    """Round D2 reusing kobe's trunk with world0's overrides."""
    cfg = copy.deepcopy(CONFIG)
    cfg["round"] = cfg["forecast_due_date"] = D2
    cfg["worlds"] = [dict(cfg["worlds"][0], **world0)]
    return cfg


def test_happy_path(tmp_path):
    s = setup(tmp_path, CONFIG)
    m = run(s)
    assert m["status"] == "done" and m["counts"] == {"micropolis/primary": 2, "micropolis/spare": 1}
    ids = [json.loads(line) for line in (tmp_path / "rounds" / D1 / "world_ids.jsonl").read_text().splitlines()]
    assert len(ids) == 3 and all(i.startswith("w_") for i in ids)
    p = read(tmp_path, f"bank/{ids[2]}/world_params.json")
    assert p["role"] == "spare" and p["order"] == 2 and p["snapshot_turn"] == 1440 and p["key"]["snapshot_turn"] == 1440
    assert p["key"]["trunk_seed"] == 1301947265 and "trunk_seed" not in p["settings"]
    ledger = read(tmp_path, f"trunks/{p['trunk_id']}.json")
    assert ledger["key"]["kind"] == "trunk" and "snapshot_turn" not in ledger["key"]
    assert ledger["uses"][0]["max_resolution_turn"] == 1440 + 480
    assert read(tmp_path, f"rounds/{D1}/manifests/list-worlds.json")["config_sha256"]


def test_rerun_after_done_writes_nothing(tmp_path):
    s = setup(tmp_path, CONFIG)
    first = run(s)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*.json*")}
    later = JobContext(job="list-worlds", env=s.env, commit="def456", dirty=False, _key=K, buckets=s.buckets,
                       started="2099-01-01T00:00:00+00:00")
    assert run(later) == first
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*.json*")}


def _fail_on_second_write_once(monkeypatch, exc):
    import fbsim_live.jobs.list_worlds as lw

    real, calls = lw.write_once, []

    def fail_on_second(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise exc
        return real(*a, **k)

    monkeypatch.setattr(lw, "write_once", fail_on_second)
    return lambda: monkeypatch.setattr(lw, "write_once", real)


def test_rerun_after_a_handled_failure(tmp_path, monkeypatch):
    s = setup(tmp_path, CONFIG)
    restore = _fail_on_second_write_once(monkeypatch, Conflict("simulated conflict"))
    with pytest.raises(ListWorldsError):
        run(s)
    assert read(tmp_path, f"rounds/{D1}/manifests/list-worlds.json")["status"] == "failed"
    restore()
    assert run(s)["status"] == "done"


def test_crash_mid_run_freezes_the_config(tmp_path, monkeypatch):
    s = setup(tmp_path, CONFIG)
    restore = _fail_on_second_write_once(monkeypatch, OSError("simulated crash"))
    with pytest.raises(OSError):
        run(s)
    m = read(tmp_path, f"rounds/{D1}/manifests/list-worlds.json")
    assert m["status"] == "running" and m["config_sha256"]
    assert (tmp_path / "trunks").exists()  # some files were written
    restore()
    changed = copy.deepcopy(CONFIG)
    changed["worlds"][0]["trunk_seed"] = 5_000_005
    with pytest.raises(ListWorldsError, match="already started"):
        upload_round_config(s.private, D1, json.dumps(changed).encode(), K)
    setup(tmp_path, changed)  # replaced behind fbs's back
    with pytest.raises(ListWorldsError, match="must not change"):
        run(s)
    setup(tmp_path, CONFIG)
    assert run(s)["status"] == "done"  # the same config resumes


def test_ledger_uses_freeze_the_config_without_a_manifest(tmp_path):
    s = setup(tmp_path, CONFIG)
    run(s)
    (tmp_path / "rounds" / D1 / "manifests" / "list-worlds.json").unlink()
    changed = json.dumps(dict(CONFIG, seed=1)).encode()
    with pytest.raises(ListWorldsError, match="already record worlds of round"):
        upload_round_config(s.private, D1, changed, K)


def test_config_change_after_listing(tmp_path):
    s = setup(tmp_path, CONFIG)
    run(s)
    cfg = copy.deepcopy(CONFIG)
    cfg["worlds"][0]["trunk_seed"] = 5
    setup(tmp_path, cfg)
    with pytest.raises(ListWorldsError, match="must not change"):
        run(s)


def test_same_trunk_in_one_round(tmp_path):
    cfg = copy.deepcopy(CONFIG)
    cfg["worlds"][2] = dict(cfg["worlds"][0], role="spare", snapshot_turn=2400)
    s = setup(tmp_path, cfg)
    with pytest.raises(ListWorldsError, match=r"worlds \[0, 2\] share a trunk"):
        run(s)
    assert not (tmp_path / "bank").exists() and not (tmp_path / "trunks").exists()


@pytest.mark.parametrize("snapshot", [1201, 1500, 1680])
def test_trunk_reuse_too_early(tmp_path, snapshot):
    s = setup(tmp_path, CONFIG)
    run(s)
    setup(tmp_path, round2(snapshot_turn=snapshot), D2)
    with pytest.raises(ListWorldsError, match="is not after turn 1680"):
        run(s, D2)
    assert not (tmp_path / "rounds" / D2 / "world_ids.jsonl").exists()


def test_trunk_reuse_allowed_after_last_resolution(tmp_path):
    s = setup(tmp_path, CONFIG)
    run(s)
    setup(tmp_path, round2(snapshot_turn=1681), D2)
    run(s, D2)
    p = read(tmp_path, f"bank/{json.loads((tmp_path / 'rounds' / D2 / 'world_ids.jsonl').read_text())}/world_params.json")
    uses = read(tmp_path, f"trunks/{p['trunk_id']}.json")["uses"]
    assert [(u["round"], u["snapshot_turn"], u["max_resolution_turn"]) for u in uses] == [(D1, 1200, 1680), (D2, 1681, 2161)]
    # and a third use must come after the second
    cfg3 = round2(snapshot_turn=2000)
    cfg3["round"] = cfg3["forecast_due_date"] = "2027-09-01"
    setup(tmp_path, cfg3, "2027-09-01")
    with pytest.raises(ListWorldsError, match="is not after turn 2161"):
        run(s, "2027-09-01")


def test_same_world_in_another_round(tmp_path):
    s = setup(tmp_path, CONFIG)
    run(s)
    setup(tmp_path, round2(), D2)
    with pytest.raises(ListWorldsError, match="already listed for round 2027-02-14"):
        run(s, D2)


def test_concurrent_ledger_update(tmp_path):
    s = setup(tmp_path, CONFIG)
    s = s.private
    it = compute_ids(parse_round_config(CONFIG, D1), K)[0]
    real_read = s.read

    def racing_read(path):
        got = real_read(path)
        if path.startswith("trunks/") and got is None:
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).write_text('{"uses": []}')  # another run created it meanwhile
        return got

    s.read = racing_read
    with pytest.raises(Conflict):
        record_in_ledger(s, it, D1, "now")


@pytest.mark.parametrize("change, match", [
    (lambda c: c["worlds"][0].update(city="atlantis"), "unknown Micropolis city"),
    (lambda c: c["worlds"][0].update(trunk_seed=2**31), "trunk_seed"),
    (lambda c: c["worlds"][0].update(trunk_seed=999_999), "trunk_seed"),
    (lambda c: c["worlds"][0].update(colour="red"), "unknown fields"),
    (lambda c: c["worlds"][0].pop("game_level"), "missing fields"),
    (lambda c: c["worlds"][0].update(simulator="starsim"), "not supported yet"),
    (lambda c: c["worlds"][0].update(simulator="freeciv"), "no defaults for simulator"),
    (lambda c: c["worlds"][0].update(role="backup"), "role"),
    (lambda c: c["worlds"][0].update(horizons=[]), "horizons"),
    (lambda c: c["worlds"][0].update(horizons=[24, 48]), "at least 48"),
    (lambda c: c["worlds"][0].update(snapshot_turn=47), "snapshot_turn must be an integer of at least 48"),
    (lambda c: c["defaults"]["micropolis"].update(trunk_seed=1), "per world"),
    (lambda c: c.update(round="2027-02-15"), "rounds/2027-02-14"),
    (lambda c: [w.update(role="spare") for w in c["worlds"]], "no primary"),
    (lambda c: c["worlds"][0].update(interventions=[{"kind": "fire"}]), "interventions are not supported"),
    (lambda c: c["worlds"][0].update(report={"history": 3}), r"report: unknown keys \['history'\]"),
    (lambda c: c["worlds"][0].update(report={"variant": "snapshot"}), "variant"),
    (lambda c: c["worlds"][0].update(report={"history_freq": 0}), "history_freq"),
    (lambda c: c["worlds"][0].update(report={"history_length": 0}), "history_length"),
    (lambda c: c["worlds"][0].update(report={"census": 1}), "census must be true or false"),
    (lambda c: c["worlds"][0].update(templates=["micropolis.B3"]), r"unknown template ids \['micropolis.B3'\]"),
    (lambda c: c["worlds"][0].update(templates=["micropolis.totalFunds"]), "not asked with report.censor_funds"),
    (lambda c: c["worlds"][0].update(report={"censor_funds": False}), "totalFunds, which has no scale"),
    (lambda c: c["worlds"][0].update(templates=["micropolis.totalFunds"], report={"censor_funds": False}),
     "totalFunds, which has no scale"),
    (lambda c: c.pop("quality_filter"), "quality_filter.micropolis is missing"),
    (lambda c: c.update(quality_filter=[]), "quality_filter must be an object"),
    (lambda c: c["quality_filter"].update(starsim={}), "unknown simulators"),
    (lambda c: c["quality_filter"].update(micropolis={}), "missing fields"),
    (lambda c: c["quality_filter"]["micropolis"].update(max_failed_share=0.1), "unknown fields"),
    (lambda c: c["quality_filter"]["micropolis"].update(max_failed_continuations_share=True), "from 0 to 1"),
    (lambda c: c["quality_filter"]["micropolis"].update(max_failed_continuations_share=1.5), "from 0 to 1"),
    (lambda c: c["quality_filter"]["micropolis"].update(max_failed_continuations_share="0.1"), "from 0 to 1"),
])
def test_bad_configs(change, match):
    cfg = copy.deepcopy(CONFIG)
    change(cfg)
    with pytest.raises(RoundConfigError, match=match):
        parse_round_config(cfg, D1)


def test_good_settings_and_quality_filters():
    cfg = copy.deepcopy(CONFIG)
    cfg["worlds"][0].update(templates=["micropolis.A25", "micropolis.cityPop"], report={"censor_funds": False})
    cfg["quality_filter"]["micropolis"]["max_failed_continuations_share"] = 0
    assert parse_round_config(cfg, D1).worlds[0].settings["templates"] == ["micropolis.A25", "micropolis.cityPop"]


def test_micropolis_cities_match_the_engine():
    import re

    from fbsim_core.local import REPO_ROOT

    run_sim = REPO_ROOT / "worlds/micropolis/MicropolisCore/apps/micropolis/cli/run_sim.js"
    if not run_sim.is_file():
        pytest.skip(f"{run_sim} is absent")
    block = re.search(r"const BUILTIN_CITIES = \[(.*?)\]", run_sim.read_text(), re.DOTALL)
    assert block, f"no BUILTIN_CITIES list in {run_sim}"
    assert set(re.findall(r"'([^']+)'", block.group(1))) == worlds.MICROPOLIS_CITIES


def test_upload_round_config(tmp_path):
    storage = LocalStorage(tmp_path)
    data = json.dumps(CONFIG).encode()
    assert upload_round_config(storage, D1, data, K).startswith("uploaded")
    assert upload_round_config(storage, D1, data, K).endswith("is already this file")
    changed = json.dumps(dict(CONFIG, seed=1)).encode()
    assert upload_round_config(storage, D1, changed, K).startswith("replaced")  # allowed before list-worlds ran
    with pytest.raises(RoundConfigError, match="round is"):
        upload_round_config(storage, D2, data, K)
    ctx = setup(tmp_path, json.loads(changed))
    run(ctx)
    with pytest.raises(ListWorldsError, match="already started"):
        upload_round_config(storage, D1, data, K)


KYOTO_42 = {"city": "kyoto", "disasters": True, "game_level": 0, "trunk_seed": 42}  # a paper trunk


def test_list_worlds_rejects_a_paper_trunk(tmp_path, monkeypatch):
    monkeypatch.setattr(worlds, "MIN_TRUNK_SEED", 1)  # the explicit list must hold without the seed threshold
    cfg = copy.deepcopy(CONFIG)
    cfg["worlds"][1].update(KYOTO_42, snapshot_turn=2400)
    with pytest.raises(ListWorldsError, match=r"worlds\[1\] .*published paper used"):
        run(setup(tmp_path, cfg))
    assert not (tmp_path / "bank").exists() and not (tmp_path / "trunks").exists()


def test_list_worlds_allows_a_near_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(worlds, "MIN_TRUNK_SEED", 1)
    cfg = copy.deepcopy(CONFIG)
    cfg["worlds"][1].update(KYOTO_42, trunk_seed=43)
    assert run(setup(tmp_path, cfg))["status"] == "done"


@pytest.mark.parametrize("simulator", ["micropolis", "freeciv"])
def test_list_worlds_rejects_a_golden_trunk(tmp_path, simulator):
    from fbsim_live import golden

    w = golden.WORLDS[simulator]
    trunk = {k: v for k, v in w["key"].items() if k not in ("kind", "version", "snapshot_turn")}
    cfg = copy.deepcopy(CONFIG)
    cfg["defaults"]["freeciv"] = dict(cfg["defaults"]["micropolis"], snapshot_turn=60, horizons=[20], report={})
    cfg["quality_filter"]["freeciv"] = {"max_failed_continuations_share": 0.02}
    if simulator == "freeciv":
        cfg["selection"]["n_questions"]["freeciv"] = {"binary": 10, "numeric": 2}
    cfg["worlds"][1] ={"role": "primary", **trunk, "snapshot_turn": w["snapshot_turn"] + 500}
    with pytest.raises(ListWorldsError, match=rf"worlds\[1\] .*{simulator} golden world"):
        run(setup(tmp_path, cfg))
    assert not (tmp_path / "bank").exists()
    cfg["worlds"][1]["trunk_seed"] += 1
    assert run(setup(tmp_path, cfg))["status"] == "done"


FREECIV_CONFIG = {**CONFIG, "defaults": {"freeciv": {"snapshot_turn": 60, "horizons": [20], "n_continuations": 10,
                                                     "templates": "all", "interventions": [], "report": {}}},
                  "quality_filter": {"freeciv": {"max_failed_continuations_share": 0.1,
                                                 "min_alive_civs_at_snapshot": 3}},
                  "worlds": [{"simulator": "freeciv", "role": "primary", "n_players": 5, "barbarians": True,
                              "trunk_seed": 2_000_001}],
                  "selection": {"n_questions": {"freeciv": {"binary": 10, "numeric": 2}}, "exclude": {"q_le": 0.0, "q_ge": 1.0}, "conditional": {"natural": 0, "interventional": 0}}}


@pytest.mark.parametrize("change, match", [
    (lambda c: c["worlds"][0].update(report={"variant": "default"}), "no report options"),
    (lambda c: c["worlds"][0].update(templates=["freeciv.colonies"]), "unknown template ids"),
    (lambda c: c["worlds"][0].update(interventions=[{"gold": 100}]), "interventions are not supported"),
    (lambda c: c["quality_filter"]["freeciv"].pop("max_failed_continuations_share"), "missing fields"),
    (lambda c: c["quality_filter"]["freeciv"].update(min_alive_civs_at_snapshot=0), "at least 1"),
    (lambda c: c["quality_filter"]["freeciv"].update(min_alive_civs_at_snapshot=2.0), "at least 1"),
    (lambda c: c["quality_filter"]["freeciv"].update(min_alive_civs=2), "unknown fields"),
    (lambda c: c["quality_filter"].update(micropolis={"max_failed_continuations_share": 2}), "from 0 to 1"),
])
def test_bad_freeciv_configs(change, match):
    cfg = copy.deepcopy(FREECIV_CONFIG)
    parse_round_config(cfg, D1)
    change(cfg)
    with pytest.raises(RoundConfigError, match=match):
        parse_round_config(cfg, D1)


def test_freeciv_min_alive_is_optional():
    cfg = copy.deepcopy(FREECIV_CONFIG)
    del cfg["quality_filter"]["freeciv"]["min_alive_civs_at_snapshot"]
    cfg["worlds"][0]["templates"] = ["freeciv.wonder", "freeciv.gold"]
    parse_round_config(cfg, D1)
