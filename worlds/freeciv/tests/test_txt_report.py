"""The world report text: integers, known techs, header."""

import json

from freeciv_world.world_reports.snapshot_report import known_techs
from freeciv_world.world_reports.txt_report import _fmt, generate_txt_report


def test_whole_floats_print_as_integers():
    assert [_fmt(22.0), _fmt(2.5), _fmt(7), _fmt("NA")] == ["22", "2.5", "7", "NA"]


def test_known_techs_from_the_savegame_tables_skip_the_placeholder():
    sg = {"static": {"technology_vector": ["None", "Alphabet", "Masonry", "Bronze Working"]},
          "tables": {"60": {"techs": {"0": ["0", "3", "1"], "1": []}}}}
    assert known_techs(sg, 60, 2) == {"0": ["Alphabet", "Bronze Working"], "1": []}


def test_report_header_and_sections(tmp_path):
    ts = {"science": {"60": {"0": 60}}, "shield_production": {"60": {"0": 40.0}}, "trade_production": {"60": {"0": 17}},
          "territory_size": {"60": {"0": 191}}, "scores": {"60": {"0": 37}}}
    data = {"metadata": {"turn": 60, "turns_analyzed": [1, 60], "map_size": [78, 52],
                         "known_techs": {"0": ["Masonry", "Alphabet"]}},
            "civilizations": {"0": {"name": "Helvetian"}}, "time_series": ts, "events": []}
    js = tmp_path / "d.json"
    js.write_text(json.dumps(data))
    (tmp_path / "rec").mkdir()
    path, _ = generate_txt_report(js, tmp_path / "rec", tmp_path / "out", 60, 5, 0)
    text = path.read_text()
    assert text.startswith("Current turn: 60\n")
    assert "WORLD REPORT TXT" not in text and "Turns analyzed" not in text and "derived from recordings" not in text
    assert "TECHS KNOWN (TURN 60)\n0 Helvetian: Alphabet, Masonry\n" in text
    assert "Territory (tiles)" in text and "Science rate (%)" in text and "Shield surplus" in text
    assert "Trade" in text and "TRADE (sampled every 5 turns)\n" in text and "0 Helvetian: NA, 17" in text
    assert "Food" not in text and "FOOD" not in text and "40.0" not in text
    assert "WONDERS BUILT" in text and "TERRITORY SIZE IN TILES" in text and "SCIENCE RATE IN PERCENT" in text
