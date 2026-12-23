"""SZONE cities: the list, upload-cities, the round rules and the engine run on a city file."""

import copy
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from fbsim_core.local import REPO_ROOT
from fbsim_live import cli, szone_cities, worlds
from fbsim_live.context import JobContext
from fbsim_live.envs import load_env_config
from fbsim_live.jobs.list_worlds import ListWorldsError, list_worlds
from fbsim_live.roundcfg import RoundConfigError, parse_round_config
from fbsim_live.storage import LocalStorage
from fbsim_live.szone_cities import CityFileError

K, D = bytes(range(32)), "2027-02-14"
FILES = {"one": b"1" * 10, "two": b"2" * 10, "other": b"3" * 10}


def _world(city, seed, role="primary"):
    return {"simulator": "micropolis", "role": role, "city": city, "disasters": True, "game_level": 0, "trunk_seed": seed}


def _config(*cities):
    return {
        "schema_version": 1, "round": D, "forecast_due_date": D, "seed": 1,
        "defaults": {"micropolis": {"snapshot_turn": 1200, "horizons": [144], "n_continuations": 10, "templates": "all",
                                    "interventions": [], "report": {}}},
        "quality_filter": {"micropolis": {"max_failed_continuations_share": 0.02}},
        "worlds": [_world(c, 1606243817 + i, "spare" if i else "primary") for i, c in enumerate(cities)],
        "selection": {"n_questions": {"micropolis": {"binary": 1, "numeric": 1}}, "exclude": {"q_le": 0.0, "q_ge": 1.0},
                      "conditional": {"natural": 0, "interventional": 0}},
    }


@pytest.fixture
def small(monkeypatch, tmp_path):
    """Three listed cities, one and two being near copies, and a folder with their files."""
    listed = {f"szone/{n}": {"sha256": hashlib.sha256(b).hexdigest(), "group": "other" if n == "other" else "one"}
              for n, b in FILES.items()}
    monkeypatch.setattr(szone_cities, "szone_cities", lambda: listed)
    monkeypatch.setattr(worlds, "szone_cities", lambda: listed)
    folder = tmp_path / "files"
    folder.mkdir()
    for n, b in FILES.items():
        (folder / f"{n}.cty").write_bytes(b)
    return folder


def test_the_list_matches_the_repository():
    cities = szone_cities.szone_cities()
    names = {c.removeprefix("szone/") for c in cities}
    assert not names & worlds.MICROPOLIS_CITIES  # the engine refuses a file named like a built-in city
    assert all(c["group"] in names and len(c["sha256"]) == 64 for c in cities.values())
    assert len({c["sha256"] for c in cities.values()}) == len(cities)
    listed = REPO_ROOT / "worlds/micropolis/configs/szone/unique-populated.txt"
    if listed.is_file():
        assert {f.removesuffix(".cty") for f in listed.read_text().split()} - names == {"tokyo", "yuckyvil"}


def test_world_accepts_only_listed_cities():
    args = {"disasters": True, "game_level": 0, "trunk_seed": 1606243817, "snapshot_turn": 1200}
    assert worlds.MicropolisWorld(city="szone/cairo", **args).world_definition()["city"] == "szone/cairo"
    for city in ("cairo", "szone/tokyo", "szone/kobe", "szone/../cairo", ["kobe"]):
        with pytest.raises(ValueError, match="unknown Micropolis city"):
            worlds.MicropolisWorld(city=city, **args)


def test_a_round_holds_one_city_of_a_group(small):
    parse_round_config(_config("szone/one", "szone/other", "kobe"), D)
    parse_round_config(_config("szone/one", "szone/one"), D)  # the same city with another seed, as for built-in ones
    with pytest.raises(RoundConfigError, match="near copies.*szone/one, szone/two"):
        parse_round_config(_config("szone/one", "kobe", "szone/two"), D)


def test_upload_cities(small, tmp_path, capsys):
    root = tmp_path / "root"
    argv = ["--env", "local", "--local-root", str(root)]
    cli.main([*argv, "--dry-run", "upload-cities", str(small)])
    assert "3 to upload" in capsys.readouterr().out and not root.exists()
    cli.main([*argv, "upload-cities", str(small)])
    assert "uploaded 3" in capsys.readouterr().out
    assert (root / "fbs-private/cities/szone/one.cty").read_bytes() == FILES["one"]
    (root / "fbs-private/cities/szone/two.cty").write_bytes(b"broken")
    cli.main([*argv, "upload-cities", str(small)])
    assert "2 of 3 city files already there, 1 to upload" in capsys.readouterr().out
    (small / "one.cty").write_bytes(b"x")
    (small / "two.cty").unlink()
    with pytest.raises(SystemExit, match=r"one.cty \(different contents\), two.cty \(missing\)"):
        cli.main([*argv, "upload-cities", str(small)])


def test_list_worlds_needs_the_city_files(small, tmp_path):
    storage = LocalStorage(tmp_path / "private")
    storage.write(f"rounds/{D}/round.json", json.dumps(_config("szone/one", "kobe")).encode(), "any")
    ctx = JobContext(job="list-worlds", env=load_env_config("local"), buckets={"private": storage}, commit="c",
                     dirty=False, _key=K)
    with pytest.raises(ListWorldsError, match="nothing was written.*(?s:.*)run fbs upload-cities"):
        list_worlds(ctx, D)
    assert storage.list("bank") == []
    storage.write("cities/szone/one.cty", b"wrong", "any")
    with pytest.raises(ListWorldsError, match="is not the file"):
        list_worlds(ctx, D)
    storage.write("cities/szone/one.cty", FILES["one"], "any")
    assert list_worlds(ctx, D)["status"] == "done"


def test_engine_city(small, tmp_path):
    ctx = SimpleNamespace(private=LocalStorage(tmp_path / "private"))
    with szone_cities.engine_city(ctx, "kobe") as city:
        assert city == "kobe"
    with pytest.raises(CityFileError, match="upload-cities"), szone_cities.engine_city(ctx, "szone/one"):
        pass
    ctx.private.write("cities/szone/one.cty", FILES["one"], "any")
    with szone_cities.engine_city(ctx, "szone/one") as city:
        assert city.endswith("/one.cty") and Path(city).read_bytes() == FILES["one"]


def test_a_city_file_runs_as_the_built_in_city(monkeypatch, tmp_path):
    """The golden world with kobe's file under another name gives the golden world's outcomes and report."""
    pytest.importorskip("micropolis_world")
    from fbsim_live import golden
    from fbsim_live.jobs import gen_micropolis
    from micropolis_world.module_globals import engine_app_path

    try:
        engine_app_path(continuations=True)
    except RuntimeError as e:
        pytest.skip(f"the Micropolis engine is not installed: {e}")
    if shutil.which("node") is None:
        pytest.skip("the Micropolis engine needs Node")
    data = (REPO_ROOT / "worlds/micropolis/MicropolisCore/content/micropolis/cities/kobe.cty").read_bytes()
    monkeypatch.setattr(szone_cities, "szone_cities",
                        lambda: {"szone/kobefile": {"sha256": hashlib.sha256(data).hexdigest(), "group": "kobefile"}})
    # The same seeds as the built-in golden world's: they are derived from the definition, which names the city.
    seeds = gen_micropolis.continuation_seeds
    monkeypatch.setattr(gen_micropolis, "continuation_seeds",
                        lambda key, d, arm, n: seeds(key, {**d, "city": "kobe"}, arm, n))
    storage = LocalStorage(tmp_path)
    storage.write("cities/szone/kobefile.cty", data, "any")
    world = copy.deepcopy(golden.MICROPOLIS_WORLD)
    world["key"]["city"] = "szone/kobefile"
    files, fields = gen_micropolis.build_world(SimpleNamespace(key=bytes(32), private=storage), world, workers=2, quality={})
    assert fields["status"] == "done"
    got = golden._digests(files)
    for name in ("world_report.json", "resolutions.jsonl", "aux/continuation_series.jsonl.gz"):
        assert got[name] == golden.GOLDEN["micropolis"][name], name

