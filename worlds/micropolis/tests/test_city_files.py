"""A city given as a path ending in .cty (run_sim.py --cities)."""

import importlib.util
from pathlib import Path

import pytest

from micropolis_world import module_globals as g
from micropolis_world.city_sim import CitySimulation, city_name_of, is_city_file
from micropolis_world.config import Config, ConfigError, scenarios_from


def test_names():
    assert is_city_file("a/b/cairo.cty") and is_city_file("CAIRO.CTY")
    assert not is_city_file("kobe") and not is_city_file("cty")
    assert city_name_of("a/b/cairo.cty") == "cairo"
    assert city_name_of("a/b/CAIRO.CTY") == "CAIRO"
    assert city_name_of("kobe") == "kobe"


def test_config_accepts_files_only_when_asked():
    cfg = Config({"cities": ["kobe", "x/cairo.cty"], "disasters": [True]}, Path("t.json5"))
    with pytest.raises(ConfigError, match="x/cairo.cty"):
        scenarios_from(cfg)
    assert scenarios_from(cfg, allow_city_files=True) == [("kobe", True), ("x/cairo.cty", True)]
    with pytest.raises(ConfigError, match="cairo"):
        scenarios_from(cfg, ["cairo"], allow_city_files=True)


def test_city_file_run(monkeypatch, tmp_path):
    # The autouse guard blocks CitySimulation.run; exercise a fresh copy of the module instead.
    src = Path(__file__).parents[1] / "micropolis_world/city_sim.py"
    spec = importlib.util.spec_from_file_location("micropolis_world._city_file_test", src)
    cs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cs)
    monkeypatch.setattr(g, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(g, "engine_app_path", lambda **_: tmp_path)
    monkeypatch.chdir(tmp_path)

    sim = CitySimulation("cities/cairo.cty", 7, disasters=True)
    assert sim.city_name == "cairo" and sim.describe()["name"] == "cairo"
    assert sim.get_data_file_path("log") == tmp_path / "runs/cairo/log-seed7-disasters.jsonl"

    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return cs.subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(cs.subprocess, "run", fake_run)
    cs.CitySimulation("cities/cairo.cty", 7, True).run(nturns=10)
    cs.CitySimulation("kobe", 7, True).run(nturns=10)
    city_args = [c[c.index("--city") + 1] for c in calls]
    assert city_args == [str(tmp_path.resolve() / "cities/cairo.cty"), "kobe"]
