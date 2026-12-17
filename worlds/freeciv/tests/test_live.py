"""freeciv_world.live and the play-after-defeat decision, on real savegames (turns 60-62 of a 5-player game)."""
import urllib.error
from pathlib import Path

import pytest
from freeciv_world import live
from freeciv_world.world_reports.sg_tables import tables_from_saves

SAVES = sorted((Path(__file__).resolve().parent / 'fixtures' / 'saves').glob('*.sav.xz'), key=live.turn_of)
STATES = {"Never met", "War", "Cease-fire", "Armistice", "Peace", "Alliance", "Team"}


def test_tables_have_string_keys_throughout():
    sg = tables_from_saves([str(p) for p in SAVES])
    assert sg['turns'] == [60, 61, 62]
    tb = sg['tables']['60']
    assert all(isinstance(q, str) for d in tb['dipl'].values() for q in d)
    assert all(isinstance(c, str) for d in tb['imps'].values() for c in d)


def test_diplomacy_states_are_read():
    sg = tables_from_saves([str(p) for p in SAVES])
    state = live.snapshot_state(sg, 60, 5, {'Colossus', 'Pyramids'})
    assert len(state['dipl']) == 10 and set(state['dipl'].values()) <= STATES
    assert 'War' in state['dipl'].values()
    series = live.compact_series(SAVES, 5, {'Colossus', 'Pyramids'})
    assert series['first_turn'] == 61 and series['last_turn'] == 62
    assert all(len(v) == 2 and set(v) <= STATES for v in series['dipl'].values())
    assert 'War' in {s for v in series['dipl'].values() for s in v}


def test_saves_in_picks_one_save_per_turn(tmp_path):
    for name in ('u_T3_2026-01-01-10_00.sav.xz', 'u_T3_2026-01-01-10_05.sav.xz', 'u_T4_2026-01-01-10_06.sav.xz',
                 'u_T4_auto.sav.xz', 'u_T5_2026-01-01-10_07.sav.zst'):
        (tmp_path / name).write_bytes(b'')
    assert [p.name for p in live.saves_in(tmp_path)] == [
        'u_T3_2026-01-01-10_05.sav.xz', 'u_T4_auto.sav.xz', 'u_T5_2026-01-01-10_07.sav.zst']
    assert [p.name for p in live.prune_saves(tmp_path, 3, 4, tmp_path / 'log')] == [
        'u_T3_2026-01-01-10_05.sav.xz', 'u_T4_auto.sav.xz']
    assert sorted(p.name for p in tmp_path.iterdir()) == ['u_T3_2026-01-01-10_05.sav.xz', 'u_T4_auto.sav.xz']
    with pytest.raises(live.FreecivRunError, match=r'no savegame for turns \[2, 5\]'):
        live.prune_saves(tmp_path, 2, 5, tmp_path / 'log')


def test_failures_of_the_stack_are_infra(tmp_path, monkeypatch):
    log = tmp_path / 'log'
    log.write_text("Error: Command '['docker', 'cp', 'a', 'b']' returned non-zero exit status 1.\n")
    monkeypatch.setattr(live, 'stack_ok', lambda: True)
    assert isinstance(live._failed('run_fork.py', 1, log), live.FreecivInfraError)
    log.write_text('Error: something in the game\n')
    assert type(live._failed('run_fork.py', 1, log)) is live.FreecivRunError
    assert isinstance(live._failed('run_fork.py', 124, log), live.FreecivInfraError)
    monkeypatch.setattr(live, 'stack_ok', lambda: False)
    assert isinstance(live._failed('run_fork.py', 1, log), live.FreecivInfraError)


def test_status_page_errors_are_retried(monkeypatch):
    from freeciv_world.configs import fc_web_args
    from freeciv_world.freeciv.utils import port_utils

    calls = []

    def urlopen(url, timeout):
        calls.append(timeout)
        if len(calls) < 3:
            raise urllib.error.URLError(ConnectionRefusedError(111, 'Connection refused'))
        raise TimeoutError('timed out')

    monkeypatch.setattr(port_utils.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(port_utils.time, 'sleep', lambda s: None)
    parser = port_utils.PortStatusParser('http://localhost:80', 'pubstatus')
    with pytest.raises(TimeoutError, match=f"port {fc_web_args['client_port']} is not on"):
        parser.update(timeout_s=0.05)
    assert len(calls) >= 3 and set(calls) == {10}


def test_dead_at_turn_start():
    from freeciv_world.freeciv.civ_controller import dead_at_turn_start

    assert dead_at_turn_start(True, False, {'is_alive': False})
    assert not dead_at_turn_start(True, True, {'is_alive': False})  # handed over already
    assert not dead_at_turn_start(False, False, {'is_alive': False})  # the paper's runs
    assert not dead_at_turn_start(True, False, {'is_alive': True})
    assert not dead_at_turn_start(True, False, None)  # no player info yet


TREATY_SAVE = '''[player0]
name="Alice"
username="Alice"
[player1]
name="Bob"
[treaty0]
plr0="Alice"
plr1="Bob"
clauses={"type","from","value"
"Embassy","Alice",0
"Embassy","Bob",0
}
'''


def test_treaties_are_renamed_only_on_request(tmp_path):
    from freeciv_world.forking.savegame_modifier import SavegameModifier

    (tmp_path / 'a.sav').write_text(TREATY_SAVE)
    paper = SavegameModifier(str(tmp_path / 'a.sav'))
    paper.set_player_name(0, 'cont1')
    assert paper.content == TREATY_SAVE.replace('name="Alice"', 'name="cont1"', 2)  # the paper's forks: as before
    live_ = SavegameModifier(str(tmp_path / 'a.sav'))
    live_.set_player_name(0, 'cont1', rename_treaties=True)
    assert live_.content == TREATY_SAVE.replace('Alice', 'cont1')
