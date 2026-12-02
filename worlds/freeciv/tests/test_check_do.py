"""Tests for fbsim_v3/draw/check_do.py: the fork-turn edit check."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fbsim_v3' / 'draw'))
import check_do

GOV = {'Despotism': 1, 'Monarchy': 3}


def consol(n=4, techs=(10, 12), gold=(50, 80), gov=(1, 1), gov_t1=None):
    """Two civs ('0', '4'), two turns (60, 61); fork-turn techs, gold and government per civ."""
    tk = np.zeros((n, 2, 2)); tr = np.zeros((n, 2, 2)); g = np.ones((n, 2, 2))
    tk[:, 0] = techs; tr[:, 0] = gold; g[:, 0] = gov; g[:, 1] = gov if gov_t1 is None else gov_t1
    return {'turns': [60, 61], 'civs': ['0', '4'], 'gov_vocab': GOV, 'tags': [f'rng{i}' for i in range(n)],
            'government': g, 'metrics': {'techs_known': tk, 'treasury': tr}}


def test_clean_edits_pass():
    b = consol()
    f, _ = check_do.check_world(b, consol(gold=(50, 330)), [('gold_add', '4', '250')])
    assert f == []
    f, info = check_do.check_world(b, consol(techs=(10, 14), gov=(1, 3)),
                                   [('tech', '4', '53'), ('tech', '4', '10'), ('government', '4', 'Monarchy')])
    assert f == [] and any('100% still in Monarchy' in s for s in info)
    assert check_do.check_world(b, consol(), [])[0] == []


def test_wrong_or_missing_edits_fail():
    b = consol()
    assert check_do.check_world(b, consol(), [('gold_add', '4', '250')])[0]                       # not applied
    assert check_do.check_world(b, consol(techs=(10, 13)), [('tech', '4', '1'), ('tech', '4', '2')])[0]  # one tech short
    assert check_do.check_world(b, consol(techs=(10, 13)), [('tech', '4', '1'), ('government', '4', 'Monarchy')])[0]
    assert check_do.check_world(b, consol(gold=(60, 330)), [('gold_add', '4', '250')])[0]           # other civ changed


def test_treated_side_effects_are_info():
    a = consol(techs=(10, 13), gold=(50, 90))  # a tech grant that also moved the treated civ's gold
    f, info = check_do.check_world(consol(), a, [('tech', '4', '1')])
    assert f == [] and any('treasury' in s for s in info)
