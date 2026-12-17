"""The list of the paper's trunks and the match against it."""

import json

import pytest
from fbsim_live.paper_trunks import (
    PAPER_TRUNKS_FILE,
    PaperTrunksError,
    paper_trunk_error,
    paper_trunks,
    parse_paper_trunks,
)

KYOTO_42 = {"city": "kyoto", "disasters": True, "game_level": 0, "trunk_seed": 42}


def test_list_loads():
    entries = paper_trunks()
    by_sim = {}
    for e in entries:
        by_sim.setdefault(e["trunk"]["simulator"], []).append(e["trunk"])
    assert len(by_sim["micropolis"]) == 15 and {t["trunk_seed"] for t in by_sim["micropolis"]} == {42}
    assert len(by_sim["freeciv"]) == 18 and len(by_sim["starsim"]) == 4


def test_list_must_match_world_fields():
    raw = json.loads(PAPER_TRUNKS_FILE.read_text())
    del raw["trunks"][0]["trunk"]["game_level"]
    with pytest.raises(PaperTrunksError, match="do not match the micropolis trunk fields"):
        parse_paper_trunks(raw)


@pytest.mark.parametrize("change, blocked", [
    ({}, True),
    ({"trunk_seed": 43}, False),
    ({"game_level": 1}, False),
    ({"disasters": False}, False),
    ({"city": "kobe"}, True),
    ({"city": "happisle"}, False),  # happisle's paper trunk is at game level 1
])
def test_match(change, blocked):
    d = {"kind": "world", "version": 1, "simulator": "micropolis", **KYOTO_42, "snapshot_turn": 1200, **change}
    assert (paper_trunk_error(d) is not None) == blocked

