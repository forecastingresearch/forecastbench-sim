"""Tests for fbsim_v3/draw/draw_intcond_v1.py: the intervention texts of turn 2."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fbsim_v3' / 'draw'))
import draw_intcond_v1 as d

TV = ['A_NONE', 'Alphabet', 'Writing', 'Ceremonial Burial', 'Monarchy', 'Currency']


def test_gold_text():
    assert d.do_text('gold', [('gold_add', '4', '270')], 'Danish', TV) == 'the Danish civilization is given 270 gold, added to its treasury.'


def test_tech_text_names_every_tech():
    t = d.do_text('tech', [('tech', '4', '1'), ('tech', '4', '2'), ('tech', '4', '5')], 'Danish', TV)
    assert t == 'the Danish civilization is given three technologies it does not yet know: Alphabet, Writing and Currency.'


@pytest.mark.parametrize('specs,what', [
    ([('tech', '2', '4'), ('government', '2', 'Monarchy')], 'the technology Monarchy'),
    ([('tech', '2', '3'), ('tech', '2', '4'), ('government', '2', 'Monarchy')], 'the technologies Ceremonial Burial and Monarchy'),
])
def test_monarchy_text(specs, what):
    t = d.do_text('mon', specs, 'Venda', TV)
    assert t.startswith(f'the Venda civilization is given {what}, and its government is switched to Monarchy at once')


def test_turn2_states_fork_window_and_civ():
    t = d.TURN2.format(F=60, F1=61, do='the Danish civilization is given 270 gold, added to its treasury.', question='Q?')
    assert 'right after the current turn (turn 60) and before turn 61 begins' in t and 'this one included' in t
    assert t.rstrip().endswith('<probability> </probability> tags.')
