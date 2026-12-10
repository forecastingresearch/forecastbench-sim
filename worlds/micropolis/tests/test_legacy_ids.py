"""Old binary question ids (B1-B9) in stored files read back as A17-A25."""

from micropolis_world import legacy_ids
from micropolis_world.binary_questions import QUESTION_IDS


def test_mapping():
    assert QUESTION_IDS == [f"A{i}" for i in range(1, 26)]
    assert legacy_ids.qid("B1") == "A17" and legacy_ids.qid("B9") == "A25" and legacy_ids.qid("A3") == "A3"


def test_question_ids_and_items():
    assert legacy_ids.question_id("kobe_disasters_seed42_T960_H144_B3") == "kobe_disasters_seed42_T960_H144_A19"
    assert (legacy_ids.question_id("haight_disasters_seed42_T960_H240_A1|haight_disasters_seed42_T960_H144_B8")
            == "haight_disasters_seed42_T960_H240_A1|haight_disasters_seed42_T960_H144_A24")
    assert legacy_ids.question_id("kobe_disasters_seed42_T960_H144_A16") == "kobe_disasters_seed42_T960_H144_A16"


def test_records():
    line = {"horizon": 144, "counts": {"A1": 3, "B2": 1}, "yes_idx": {"B2": [7]}, "values": {"cityPop": [1]}}
    assert legacy_ids.record(line) == {"horizon": 144, "counts": {"A1": 3, "A18": 1}, "yes_idx": {"A18": [7]},
                                       "values": {"cityPop": [1]}}
    cell = {"cell_id": 3, "qid_a": "B4", "qid_b": "A1", "question_id_a": "x_T960_H240_B4", "item": "x_T960_H240_B4|y"}
    assert legacy_ids.record(cell) == {"cell_id": 3, "qid_a": "A20", "qid_b": "A1",
                                       "question_id_a": "x_T960_H240_A20", "item": "x_T960_H240_A20|y"}


def test_draw_order_is_the_old_one():
    assert sorted(["A2", "A17", "A16"], key=legacy_ids.sort_key) == ["A16", "A2", "A17"]  # A16 < A2 < B1
