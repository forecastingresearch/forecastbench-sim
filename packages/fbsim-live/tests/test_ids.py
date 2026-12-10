"""Ids: canonical form, golden values, rejected definitions."""

import pytest
from fbsim_live.ids import DefinitionError, canonical_json, entity_id
from fbsim_live.worlds import MicropolisWorld

K = bytes(range(32))
KOBE = MicropolisWorld(city="kobe", disasters=True, game_level=1, trunk_seed=1918374651, snapshot_turn=1200)


def test_golden_ids():
    # Changing these means every bank folder gets a new id: bump the definition version instead.
    assert entity_id("w_", KOBE.world_definition(), K) == "w_rxh5hkhqpg5lrull"
    assert entity_id("t_", KOBE.trunk_definition(), K) == "t_qx2e74sxtjhwx3f3"
    q = {"kind": "question", "version": 1, "big": 2**63 - 1, "s": "naïve", "n": None, "l": [True, 1, "x"]}
    assert entity_id("q_", q, K) == "q_jwn3dbuemuwyat3f"


def test_definitions():
    assert KOBE.world_definition() == {"kind": "world", "version": 1, "simulator": "micropolis", "city": "kobe",
                                       "disasters": True, "game_level": 1, "trunk_seed": 1918374651,
                                       "snapshot_turn": 1200}
    assert KOBE.trunk_definition() == {k: v for k, v in KOBE.world_definition().items() if k != "snapshot_turn"} | {
        "kind": "trunk"}


def test_canonical_json_is_order_independent():
    assert canonical_json({"b": 1, "a": [1, "é"]}) == canonical_json({"a": [1, "é"], "b": 1}) == '{"a":[1,"é"],"b":1}'.encode()


def test_id_format():
    i = entity_id("w_", KOBE.world_definition(), K)
    assert len(i) == 18 and set(i[2:]) <= set("abcdefghijklmnopqrstuvwxyz234567")
    assert entity_id("w_", KOBE.world_definition(), bytes(32)) != i


@pytest.mark.parametrize("bad", [
    {"kind": "x", "version": 1, "beta": 0.3},
    {"kind": "x", "version": 1, 1: "a"},
    {"kind": "x", "version": 1, "s": "naïve"},  # NFD
    {"kind": "x", "version": 1, "t": (1, 2)},
    {"version": 1},
])
def test_rejected_definitions(bad):
    with pytest.raises(DefinitionError):
        entity_id("x_", bad, K)


def test_key_length():
    with pytest.raises(ValueError):
        entity_id("w_", KOBE.world_definition(), b"short")
