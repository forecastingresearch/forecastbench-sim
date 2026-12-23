"""The scale and snapshot value stored with numeric questions."""

import gzip
import json

import pytest
from fbsim_live.scales import FREECIV_SCALES, ScaleError, numeric_basis
from fbsim_live.storage import LocalStorage


def test_micropolis_scale_is_the_history_mean_with_a_floor(tmp_path):
    s = LocalStorage(tmp_path)
    log = [{"cityPop": p, "crimeAverage": 1} for p in (0, 30_000, 60_000)]
    s.write("bank/w/aux/trunk_log.jsonl.gz", gzip.compress("".join(json.dumps(r) + "\n" for r in log).encode()), "any")
    basis = numeric_basis(s, "micropolis", "w")
    assert basis({"template_family": "cityPop", "snapshot_turn": 2}) == (30_000, 60_000)
    assert basis({"template_family": "crimeAverage", "snapshot_turn": 2}) == (40, 1)
    with pytest.raises(ScaleError, match="3 turns"):
        basis({"template_family": "cityPop", "snapshot_turn": 5})


def test_freeciv_scale_and_snapshot_value(tmp_path):
    s = LocalStorage(tmp_path)
    state = {"nations": {"0": "Zulu", "1": None}, "alive": {"0": True, "1": True}, "gold": {"0": 5, "1": 80},
             "techs": {"0": ["Alphabet", "Bronze"], "1": []}}
    s.write("bank/w/aux/snapshot.json", json.dumps(state).encode(), "any")
    basis = numeric_basis(s, "freeciv", "w")
    assert basis({"params": {"civ": "Zulu", "metric": "techs"}}) == (FREECIV_SCALES["techs"], 2)
    assert basis({"params": {"civ": "Player 1", "metric": "gold"}}) == (1000, 80)
    with pytest.raises(ScaleError, match="missing"):
        numeric_basis(s, "freeciv", "w_other")


def test_every_numeric_metric_has_a_scale():
    from fbsim_live.jobs.gen_freeciv import NUMERIC

    assert set(FREECIV_SCALES) == set(NUMERIC)
