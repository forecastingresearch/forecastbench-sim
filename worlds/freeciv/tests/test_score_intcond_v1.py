"""Tests for fbsim_v3/run/score_intcond_v1.py: per-cell scores and first-parsed answers."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fbsim_v3' / 'run'))
import score_intcond_v1 as s

CELL = dict(cell_id='ic000', qid='w:b1', arm='tech', who='treated', world='w', family='F', p_a=0.2, p_a_do=0.5)


def test_answers_take_first_parsed_row():
    rows = [dict(model='m', arm='t1ic', item='w:b1', value=None), dict(model='m', arm='t1ic', item='w:b1', value=0.3),
            dict(model='m', arm='t1ic', item='w:b1', value=0.9)]
    assert s.answers(rows) == {('m', 't1ic', 'w:b1'): 0.3}


def test_cell_scores():
    ans = {('m', 't1ic', 'w:b1'): 0.2, ('m', 't2ic', 'w:b1|tech'): 0.4}
    (r,) = s.score_cells([CELL], ans, ['m'])
    assert r['excess_t2'] == pytest.approx(0.01) and r['stay'] == pytest.approx(0.09)
    assert r['gain'] == pytest.approx(0.08) and r['move'] == pytest.approx(0.2) and r['target'] == pytest.approx(0.3)
    assert r['excess_t1'] == pytest.approx(0.0)


def test_cell_needs_both_turns():
    assert s.score_cells([CELL], {('m', 't1ic', 'w:b1'): 0.2}, ['m']) == []


def test_providers_recorded_per_turn():
    rows = [dict(model='m', arm='t1ic', item='w:b1', value=0.2, provider='OpenAI'),
            dict(model='m', arm='t2ic', item='w:b1|tech', value=None, provider='OpenAI'),
            dict(model='m', arm='t2ic', item='w:b1|tech', value=0.4, provider='Azure')]
    prov = {}
    (r,) = s.score_cells([CELL], s.answers(rows, prov), ['m'], prov)
    assert (r['provider_t1'], r['provider_t2']) == ('OpenAI', 'Azure')
