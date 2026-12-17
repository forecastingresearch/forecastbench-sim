#!/usr/bin/env python3
"""regen_reports.py STATE_DIR OUT_DIR SEED [SEED ...] — regenerate the fork-turn (F) world reports from the anchors
(savegame truth). Reads STATE_DIR/anchors_raw/seed<N>/seed<N>_data.json.gz, stamps metadata.map_size from the T<F>
savegame settings, renders with the patched freeciv_world renderer (no territory maps), writes
OUT_DIR/seed<N>/turn_<FFF>_report.txt (+ the data json used). F is the run's fork turn (60 in the paper).
regen_reports.py --run NAME (or FBSIM_RUN, no positional arguments): the run's fleet_state/, reports/ and the seeds
in fleet_state/anchors/."""
import gzip, json, lzma, re, shutil, sys, glob
from pathlib import Path
from freeciv_world.world_reports.snapshot_report import snapshot_report
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import runcfg
RUN = runcfg.pop_run(); FORK = RUN.fork_turn
if len(sys.argv) > 1:
    BASE, OUT, SEEDS = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
elif RUN.dir:
    BASE, OUT = RUN.dir / 'fleet_state', RUN.dir / 'reports'
    SEEDS = sorted(p.name[4:] for p in (BASE / 'anchors').glob('seed*'))
else:
    sys.exit('usage: regen_reports.py STATE_DIR OUT_DIR SEED [SEED ...] (or --run NAME)')
for seed in SEEDS:
    src = BASE / f'anchors_raw/seed{seed}'
    d = json.load(gzip.open(src / f'seed{seed}_data.json.gz', 'rt'))
    st = src / 'settings.txt'   # written by anchor_one.sh; the paper's anchors have none (5 players)
    NP = int(re.search(r'^players=(\d+)', st.read_text(), re.M).group(1)) if st.exists() else 5
    sav = sorted(glob.glob(str(src / f'savegames/seed{seed}_T{FORK}_*.sav.xz')))[0]
    txt = lzma.open(sav, 'rt', errors='replace').read()
    sgp = src / f'seed{seed}_sgtables.json.gz'
    sg = json.load(gzip.open(sgp, 'rt')) if sgp.exists() else None
    rs = BASE / 'ruleset.json'
    ruleset = json.load(open(rs if rs.exists() else src / 'ruleset.json')) if sg is not None else None
    if rs.exists() and not (src / 'ruleset.json').exists(): shutil.copy(rs, src / 'ruleset.json')
    if not glob.glob(str(src / 'turn_*_state.json')) and (src / 'recording_states.tar.gz').exists():   # as anchor_one.sh publishes them
        import tarfile; tarfile.open(src / 'recording_states.tar.gz').extractall(src, filter='data')
    snapshot_report(d, txt, sg, ruleset, NP, FORK, src, OUT / f'seed{seed}', f'seed{seed}')
