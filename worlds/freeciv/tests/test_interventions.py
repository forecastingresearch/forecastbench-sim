"""Tests for the fork-turn interventions: SavegameModifier edits and fbsim_v3/fleet/derive_do.py, on a synthetic save."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from freeciv_world.forking.savegame_modifier import SavegameModifier

HERE = Path(__file__).resolve().parent
RULES = json.loads((HERE.parent / 'freeciv_world' / 'forking' / 'classic_ruleset.json').read_text())
NAMES = ['A_NONE'] + sorted(RULES['techs'])
TID = {n: i for i, n in enumerate(NAMES)}
KNOWN = ['Alphabet', 'Bronze Working', 'Ceremonial Burial', 'Warrior Code', 'Masonry', 'Pottery']


def done(known):
    return ''.join('1' if n == 'A_NONE' or n in known else '0' for n in NAMES)


def write_save(path, known=KNOWN, now='Code of Laws', gov='Despotism', gold=200):
    """A minimal classic-ruleset save: player 4 and its [research] row (bulbs 30, researching `now`)."""
    vec = ','.join(f'"{n}"' for n in NAMES)
    path.write_text(f'''[savefile]
rulesetdir="classic"
technology_vector={vec}

[game]
turn=60

[player4]
name="Danes"
government_name="{gov}"
gold={gold}
rates.tax=40

[research]
r={{"number","goal_name","techs","futuretech","bulbs_before","saved_name","bulbs","now_name","free_bulbs","done"
4,"Monarchy",{len(known)},0,0,"",30,"{now}",0,"{done(known)}"
}}
count=1
''')
    return path


def test_grant_sets_bit_and_count(tmp_path):
    m = SavegameModifier(str(write_save(tmp_path / 'g.sav')))
    m.grant_player_tech(4, TID['Currency'])
    assert 'Currency' in m.known_techs(4)
    assert int(m.research_row(4)['techs']) == len(KNOWN) + 1
    assert m.research_row(4)['now_name'] == 'Code of Laws'


def test_grant_research_target_keeps_bulbs(tmp_path):
    m = SavegameModifier(str(write_save(tmp_path / 'g.sav')))
    m.grant_player_tech(4, TID['Code of Laws'])
    row = m.research_row(4)
    assert row['now_name'] == 'A_UNSET' and row['free_bulbs'] == row['bulbs'] == '30'


def test_grant_needs_prerequisites(tmp_path):
    m = SavegameModifier(str(write_save(tmp_path / 'g.sav')))
    with pytest.raises(ValueError, match='lacks'):
        m.grant_player_tech(4, TID['Monarchy'])


def test_government_needs_its_tech(tmp_path):
    m = SavegameModifier(str(write_save(tmp_path / 'g.sav')))
    with pytest.raises(ValueError, match='lacks'):
        m.set_player_government(4, 'Monarchy')
    with pytest.raises(ValueError, match='no government'):
        m.set_player_government(4, 'Tribal')
    m.grant_player_tech(4, TID['Code of Laws'])
    m.grant_player_tech(4, TID['Monarchy'])
    m.set_player_government(4, 'Monarchy')
    assert 'government_name="Monarchy"' in m.content


def test_add_gold(tmp_path):
    m = SavegameModifier(str(write_save(tmp_path / 'g.sav')))
    m.add_player_gold(4, 460)
    assert m.get_player_gold(4) == 660


def derive(save, *args):
    return subprocess.run([sys.executable, str(HERE.parent / 'fbsim_v3' / 'fleet' / 'derive_do.py'), str(save), '4', *args],
                          capture_output=True, text=True, check=False)


def test_derive_monarchy(tmp_path):
    r = derive(write_save(tmp_path / 'g.sav'), 'monarchy')
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [f"tech:4:{TID['Code of Laws']}", f"tech:4:{TID['Monarchy']}", 'government:4:Monarchy']


def test_derive_monarchy_ineligible(tmp_path):
    r = derive(write_save(tmp_path / 'g.sav', known=KNOWN + ['Code of Laws', 'Monarchy'], now='Currency'), 'monarchy')
    assert r.returncode == 3


def test_derive_tech_draws_researchable_techs(tmp_path):
    r = derive(write_save(tmp_path / 'g.sav'), 'tech', '--n', '3', '--seed', '1')
    assert r.returncode == 0, r.stderr
    drawn = [NAMES[int(s.split(':')[2])] for s in r.stdout.split()]
    gov_techs = {t for t in RULES['governments'].values() if t}
    assert len(set(drawn)) == 3 and 'Code of Laws' not in drawn and not set(drawn) & gov_techs
    have = set(KNOWN)
    for t in drawn:                      # each draw is researchable once the earlier ones are known
        assert all(p in have for p in RULES['techs'][t]); have.add(t)


def test_derive_tech_ineligible_when_menu_runs_dry(tmp_path):
    assert derive(write_save(tmp_path / 'g.sav'), 'tech', '--n', '500').returncode == 3
