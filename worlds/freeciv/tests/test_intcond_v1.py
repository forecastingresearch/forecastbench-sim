"""Tests for fbsim_v3/draw/intcond_v1.py: stacking arms onto a base and the per-arm exclusions."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fbsim_v3' / 'draw'))
import intcond_v1 as ic


def consol(tags, treasury_t0=100.0, n_turns=3, civs=('0', '4')):
    """Minimal consol_v4 world: one metric, fork-turn treasury of civ '4' set to treasury_t0."""
    n = len(tags)
    tr = np.full((n, n_turns, len(civs)), 50.0)
    tr[:, 0, -1] = treasury_t0
    return {'turns': list(range(60, 60 + n_turns)), 'civs': list(civs), 'gov_vocab': {'Despotism': 1},
            'state_vocab': {}, 'tech_vector': ['A_NONE', 'Alphabet', 'Writing'], 'tags': list(tags),
            'halfA': np.zeros(n, bool), 'halfB': np.zeros(n, bool), 'government': np.ones((n, n_turns, len(civs))),
            'dstate': np.zeros((n, n_turns, 1)), 'end_turn': np.full(n, 62), 'truncated': np.zeros(n, bool),
            'metrics': {'treasury': tr}, 'events': [[] for _ in tags]}


def test_parse_do():
    assert ic.parse_do('tech:4:38 gold_add:4:460 government:4:Monarchy', 'seed9401') == [
        ('tech', '4', '38'), ('gold_add', '4', '460'), ('government', '4', 'Monarchy')]
    assert ic.parse_do('', 'seed9401') == []
    do = '9405/tech:2:12 9406/tech:3:20 9406/gold_add:3:100 gold_add:0:5'
    assert ic.parse_do(do, 'seed9406') == [('tech', '3', '20'), ('gold_add', '3', '100'), ('gold_add', '0', '5')]
    assert ic.parse_do(do, 'seed9407') == [('gold_add', '0', '5')]


def test_stack_prefixes_tags_and_concatenates():
    c = ic.stack([('base', consol(['rng1', 'rng2'])), ('gold', consol(['rng3'], 560.0)), ('gold', consol(['rng4'], 560.0))])
    assert c['tags'] == ['base:rng1', 'base:rng2', 'gold:rng3', 'gold:rng4']
    assert c['metrics']['treasury'].shape == (4, 3, 2) and len(c['events']) == 4 and c['truncated'].shape == (4,)


def test_stack_refuses_mismatch_and_repeated_tags():
    other = consol(['rng3']); other['turns'] = [61, 62, 63]
    with pytest.raises(ValueError, match='turns'):
        ic.stack([('base', consol(['rng1'])), ('x', other)])
    with pytest.raises(ValueError, match='repeats'):
        ic.stack([('base', consol(['rng1'])), ('x', consol(['rng3'])), ('x', consol(['rng3']))])


def test_fork_changes():
    base = consol(['rng1', 'rng2'])
    assert ic.fork_changes(base, consol(['rng3'], 560.0)) == {('4', 'treasury')}
    assert ic.fork_changes(base, consol(['rng3'])) == set()


def test_excluded():
    bins = [
        {'family': 'EX_tech_discovered', 'subj': ['4'], 'tech': 'Writing'},
        {'family': 'EX_tech_discovered', 'subj': ['0'], 'tech': 'Writing'},
        {'family': 'EX_tech_discovered', 'subj': ['4'], 'tech': 'Alphabet'},
        {'family': 'NB4_drawdown', 'subj': ['4'], 'metric': 'treasury'},
        {'family': 'NB4_drawdown', 'subj': ['4'], 'metric': 'population'},
        {'family': 'NB1_value_threshold', 'subj': ['4'], 'metric': 'treasury'},
    ]
    got = ic.excluded(bins, granted={('4', 'Writing')}, changed={('4', 'treasury')})
    assert got.tolist() == [True, False, False, True, False, False]


def test_stats():
    s = ic.stats(np.array([0.05, 0.15, 0.25, 0.0]))
    assert s['n'] == 4 and s['gt10'] == 0.5 and s['gt20'] == 0.25 and s['max'] == 0.25
    assert ic.stats(np.array([])) == {'n': 0}
