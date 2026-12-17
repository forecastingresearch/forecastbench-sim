"""parse_city_production: shields from the city table only, trade from the score's bnp."""

from freeciv_world.world_reports.txt_report import _fmt
from freeciv_world.world_reports.utils.savegame_parser import parse_city_production

SAVE = '''[player0]
name="A"
ncities=2
c={"y","x","id","size","name","last_turns_shield_surplus"
3,4,101,5,"Rome, Old",7
8,9,102,2,"Ostia",3
}
nunits=1
u={"id","x","y","hp","veteran","homecity","type_by_name"
11,12,13,10,0,101,"Warriors"
}

[score0]
bnp=23
mfg=10
total=40

[player1]
name="B"
ncities=0
nunits=1
u={"id","x","y","hp","veteran","homecity","type_by_name"
21,22,23,10,0,0,"Settlers"
}

[score1]
bnp=0
mfg=0
'''


def test_units_do_not_count_and_trade_is_bnp():
    assert parse_city_production(SAVE) == {0: {"shields": 10, "trade": 23}, 1: {"shields": 0, "trade": 0}}


def test_missing_trade_is_none_not_zero():
    assert parse_city_production(SAVE.replace("bnp=0\n", ""))[1] == {"shields": 0, "trade": None}
    assert _fmt(None) == "NA" and _fmt(0) == "0" and _fmt(22.0) == "22"
