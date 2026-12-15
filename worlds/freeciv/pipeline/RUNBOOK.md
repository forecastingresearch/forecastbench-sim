# FreeCiv runbook: one eval run, end to end

A run is done with nine numbered scripts in `worlds/freeciv/pipeline/fleet/`, one per step. Code paths are relative
to `worlds/freeciv/pipeline/` unless they start with `data/` or `credentials/`, the repository-root symlinks to the
local data and credentials folders (`scripts/setup_worktree.sh`).

## 1. Runs

A **run** is one configuration: player count, barbarians, fork (snapshot) turn, horizons, rng range, anchor seeds,
natural conditionals, and the pod machines and network volume it uses. Each run has one folder, which holds everything
about it:

```
data/freeciv/pipeline/
  volume.txt                     default network volume for new runs (ID, data center)
  runs/<run>/                    also reachable as fleet/runs/<run>/
    run.env                      the configuration and creation commit (1_new_run.sh writes it; shipped to every pod)
    shell.sh                     source it for manual commands: exports FBSIM_RUN and FBSIM_FREECIV_RUNS, sets R, S, K, P (the pipeline code), REPO
    RUN.md                       optional hand-written notes (keep rule, costs, problems)
    fleet_state/                 pods.tsv ledger, archive_pods.txt, queue/, anchors_raw/, anchors/, ANCHORS.txt,
                                 anchor_qc.txt, bundle/, bringup and launch logs
    raw/                         pulled from /vol/freeciv/<run>/ on the archive volume
    archive_counts.txt  corpus_qc.txt  consol/  consol_SUMMARY.json
    bank/
    sets/draw/                question sets with criteria and continuous_norm_constants.json
    reports/seed<N>/turn_<FFF>_report.txt
    run/models.csv            model panel (+ models.source.txt)
    evals/<label>/               results.jsonl, calls.jsonl, spend_session.json, PREFLIGHT.md (+ natcond/)
    scores/<label>/              score_items.csv, score_summary.csv, SCORES.md
```

Within a run, pods are named `fciv-<run>-<name>`, workers archive to `/vol/freeciv/<run>/<pod name>/`, and every
script reads the fork turn, horizons, player count, barbarians and natcond flag from `run.env`. Runs never see each
other's pods, queues or archive folders.

Existing runs, all with 1 player and the fork at turn 60:
- `p1_t60_pilot` (October 27, 2026: anchors 9101–9104 × 100 replays). It predates run folders, so its archive folders
  are `/vol/freeciv/fciv-{anchors,w01}/`, not under `/vol/freeciv/p1_t60_pilot/`.
- `p1_pilot2` (October 28, 2026: anchors 9201–9203 × 10 replays), a smoke test of steps 1–6.
- `p1_t60` (October 29–30, 2026: anchors 9301–9308 × 1,000 replays), steps 1–9; its `RUN.md` has the details.

## 2. Keys

| what | where |
|---|---|
| `RUNPOD_API_KEY`, `OPENROUTER_API_KEY` | `credentials/.env` (or exported) |
| pod ssh key | `credentials/freeciv/runpod_key{,.pub}`; override with `FBSIM_SSH_KEY` |
| archive ssh key | `credentials/freeciv/archive_key{,.pub}` |

## 3. Steps

Run every step from `fleet/`:

```bash
cd worlds/freeciv/pipeline/fleet          # from the repository root
```

Every script takes the run name as its first argument and selects the run itself, so nothing needs to be exported. It
prints what it is doing with timestamps. The long steps (2, 4, 5) wait and report progress. All steps can be stopped
with Ctrl-C and rerun: they reuse the pods, bringups, queue and finished work they find. Before deleting a pod or
sending paid API calls, a script asks y/N.

### Step 1: create the run

```bash
./1_new_run.sh p2_t60 --players 2 --barbarians DISABLED --seeds 9201-9240
./1_new_run.sh p5_t120 --fork-turn 120 --seeds 9301-9330          # horizons default to 150,180,210,240,270
```

| option | default |
|---|---|
| `--seeds LO-HI` | required: the anchor seeds this run may use; must not overlap another run's |
| `--players`, `--barbarians` | 5, server default |
| `--fork-turn`, `--horizons` | 60, fork + 30, +60 … +150 |
| `--replays N` or `--rng LO-HI` | 1,000 replays per anchor (rng 5001-6000); `--replays N` means rng 5001-(5000+N). Later steps take the count from the corpus; the bank and natural-conditional thresholds are a tenth of it |
| `--natcond` | 1 with two or more players, else 0 |
| `--flavor`, `--vcpu`, `--cloud` | `cpu3c`, 32, `SECURE` (anchor and worker pods) |
| `--arch-flavor`, `--arch-vcpu` | `cpu3c`, 8 (archive pod) |
| `--volume`, `--volume-dc` | from `data/freeciv/pipeline/volume.txt` |
| `--force` | create the run even if the checkout is dirty |

It refuses a checkout with uncommitted or untracked changes unless you pass `--force`. Pods get the working tree, and
`run.env` records the commit, so a clean tree makes that record true. With `--force`, `run.env` notes the changes.
Leave the tree unchanged until the last pod is brought up (step 4).

Writes `runs/<run>/run.env`, `shell.sh` and an empty `fleet_state/`.

### Step 2: play the anchors

```bash
./2_anchors.sh p2_t60                 # every seed in FBSIM_SEEDS; or name some: ./2_anchors.sh p2_t60 9201 9202
```

1. Creates (or reuses) the pod `fciv-<run>-anchors` and brings it up. The bundle is built from your working tree;
   `run.env` goes to `/workspace/fleet/run.env`.
2. Plays the anchors, as many at once as the pod has civservers (the bringup log reports the count). Each game runs to
   fork turn + 1. Prints `done / running / failed / waiting` every minute and starts the next seeds as slots free up.
3. When none is left, pulls `/workspace/out/anchors/` to `fleet_state/anchors_raw/`. Each `seed<N>/` there has the data
   file, sgtables, every save, `settings.txt`, the ruleset, recording states and gate reports.
4. Runs the anchor QC (per-civ table at the fork turn, health flags) and saves it in `fleet_state/anchor_qc.txt`.

Failed anchors are listed with where their logs are. The anchor pod stays up, so you can play more seeds by rerunning
with them. Then choose which anchors to keep, and write the rule into `RUN.md` before looking at any replays.

### Step 3: keep anchors

```bash
./3_keep_anchors.sh p2_t60 9201 9202 9204 …
```

Checks each seed: a pulled data file, a fork-turn save, and a `settings.txt` that matches `run.env`. It then puts the
fork-turn saves in `fleet_state/anchors/`, which every later step uses as the anchor list, and removes seeds not named.
The choice is logged in `fleet_state/ANCHORS.txt`. Finally it asks to delete the anchor pod; step 4 refuses to start
while that pod is live. Refused once the replay queue exists.

### Step 4: start the fleet

```bash
./4_start_fleet.sh p2_t60 25 [--deadman 48] [--max-retries 5]
```

1. Archive pod `fciv-<run>-arch` on the run's network volume. Prepares it (archive key, `/vol/freeciv/<run>/`) and
   copies `anchors_raw/` there, where `finalize.sh` later finds the ruleset.
2. Workers `fciv-<run>-w01` … `wNN`. Each deletes itself after `--deadman` hours whatever its state (default 48), so
   choose that above the expected run time.
3. Deals the queue: kept anchors × `FBSIM_RNG`, in proportion to vCPUs, into `fleet_state/queue/<pod>/todo/`.
4. Brings the workers up in parallel (logs: `fleet_state/bringup_<pod>.log`). A worker whose ssh does not answer within
   6 minutes (a bad host) is deleted and replaced, up to three pods, and its share of the queue moves to the new pod.
5. Launches the lanes (3/4 of the vCPUs per worker). Each worker syncs `/workspace/out/` to its archive folder every
   5 minutes. Prints the fleet status at the end. A launch that ends without lanes prints an `ERROR:` line, keeps its
   log as `fleet_state/failed_launch_<pod>_<time>.log` and is retried, up to `--max-retries` times per worker
   (default 5); past that the script stops. Raise `--max-retries` to retry again, since the earlier failures still count.

To replace an anchor after the fleet is gone (`switch_anchor.sh` needs live workers): move its folder from
`fleet_state/anchors/` to `fleet_state/anchors_dropped/`, copy the spare's fork-turn save from `anchors_raw/` into
`anchors/seed<NEW>/savegames/`, move `fleet_state/queue/` aside, and start a top-up fleet with
`./4_start_fleet.sh RUN N --anchors NEW --name wb` (workers `fciv-<run>-wb01..`, so their archive folders stay apart
from the first fleet's). Then steps 5 and 6 as usual; consolidation takes only the kept anchors.

### Step 5: wait, finish, delete

```bash
./5_finish.sh p2_t60 [--interval 300]
```

Every interval it prints the fleet status and runs `finish_all.sh`, so each worker is finished (exact savegame tables,
final sync) as soon as its queue is empty and deleted once the archive holds all its forks and tables; the rest keep
running. Lanes try each task three times, the third with a 90-minute timeout, and stop a replay whose game has gone 10
minutes without saving a turn (`stall_watch.sh`; the game client hangs when the server rejects one of its commands).
At the end it lists the tasks that failed every attempt (`fleet_state/failed_tasks.txt`); each leaves its anchor one
replay short. To keep a worker up (say, to rerun something on it by hand), add its pod ID to `fleet_state/keep.txt`.

### Step 6: pull the corpus

```bash
./6_pull_corpus.sh p2_t60
```

Runs `finalize.sh`:
1. per-anchor counts on the archive, into `archive_counts.txt`;
2. pulls `/vol/freeciv/<run>/` into `raw/`: anchors, queues, logs, data files, tables, `TRUNCATED` markers, and fork
   saves at the fork turn, fork + 1, each horizon and end + 1;
3. corpus QC into `corpus_qc.txt`;
4. consolidation into `consol/` and `consol_SUMMARY.json`.

Then it prints replays per anchor and asks to delete the archive pod. The volume keeps its copy.

### Step 7: question sets and reports

```bash
./7_make_sets.sh p2_t60 --models-csv PATH/TO/models.csv
```

Runs `bank.py`, `draw.py`, `criteria.py`, `norm_constants.py` and `regen_reports.py` on the run, and copies
the model panel to `run/models.csv`, recording where it came from in `run/models.source.txt`. Refuses to redraw
once `evals/` has results. Read every report in `reports/` before eliciting.

Two draw rules differ from the paper's for a run, so that the mid-range bank spreads evenly over q. The bank's cells
(q band × horizon) take one question each in turn instead of filling one after another. With one player, a question
subject may recur once per q band, because each game has only one civilization to ask about. On `p1_t60` this took
the bank from 276 questions, mostly at low q, to 676.

### Step 8: elicit

```bash
./8_elicit.sh p2_t60 main [--models "Name A,Name B"] [other elicit.py options]
```

1. A dry run prints the call counts and writes the example prompts to `evals/<label>/PREFLIGHT.md`.
2. Asks before sending anything to OpenRouter.
3. Then elicits the bank, tails, mirrors and continuous sets into `evals/<label>/`. With natcond, it also elicits the
   unbatched natural conditionals into `evals/<label>/natcond/`.

`--models` defaults to every model in the panel. Rerunning with the same label resumes: answered calls aren't sent again.

### Step 9: score

```bash
./9_score.sh p2_t60 main
```

Scores every `results.jsonl` under `evals/<label>/` into `scores/<label>/` and prints the headline tables. An answer
that could not be parsed is left out of the scores (the paper scored a binary one as 0.5); the parse column gives the
share answered. Before scoring, check `evals/<label>/calls.jsonl` for calls that failed outright, such as a dropped
stream with no text: rerunning step 8 with the same label resends only those.

### Intervention runs

An intervention run replays a base run's anchors with one edit made at the fork turn in every replay. Derive the
edit from the fork-turn save, create the run from the base, then run steps 4–6 as usual:

```bash
SAVE=runs/p5_t60/fleet_state/anchors/seed9401/savegames/seed9401_T60_*.sav.xz
uv run python derive_do.py $SAVE 4 monarchy              # gold | tech | monarchy; exit 3 = player not eligible
./1_new_run.sh p5_t60_do_mon --base p5_t60 --seeds 9401-9401 --rng 5001-5100 --do "tech:4:53 government:4:Monarchy"
```

Without `--do` the run repeats the base replays exactly, which checks determinism. `--unkept` also takes seeds the base
played but did not keep, as long as they have a fork-turn save.

For many anchors, `assign_do.py` gives each anchor's gold, tech and Monarchy edits to three different eligible civs
(seeded draw) and writes per-anchor specs (`SEED/SPEC`), one file per type, so that one run per type covers every
anchor:

```bash
./1_new_run.sh p5_t60_ic --base p5_t120 --fork-turn 60 --seeds 9401-9410 --unkept --horizons 90   # the baseline
uv run python assign_do.py p5_t60_ic 9401-9410 runs/p5_t60_ic/assign --seed 20261106   # assign.tsv, do_<type>.txt
./1_new_run.sh p5_t60_ic_tech --base p5_t60_ic --seeds 9401-9410 --do "$(cat runs/p5_t60_ic/assign/do_tech.txt)"
```

The arms take the baseline run as their base (not the run it came from), which `check_do.py` and `intcond.py`
compare them with.

After step 6, check from `draw/` that every replay starts from its edit, then compare the arms with the base:

```bash
uv run python check_do.py p5_t60 p5_t60_do_gold2 p5_t60_do_mon2     # exit 1 if any world's fork turn is off
uv run python intcond.py p5_t60 gold=p5_t60_do_gold+p5_t60_do_gold2 mon=p5_t60_do_mon
```

It stacks each arm (`+` joins runs of the same edit) onto the base and builds one bank on the stack. It prints
|P(A | do X) − P(A)| per arm and horizon, for the edited civs and the others, next to a base-vs-base placebo of the
same size. It writes `intcond/deltas.jsonl` in the base run. Some questions misresolve under an arm, and the
comparison drops them for that arm only:

- discovery questions about a granted tech, because a grant is not a discovery event;
- drawdowns from a fork-turn level the edit changed, such as the treasury after a gold grant. The report shows the
  level before the edit.

A forced government switch is not logged as a government change, so it doesn't count toward the government-change
questions. The intcond draw drops those questions for the civ an arm switches to Monarchy.

#### Interventional-conditional questions

With one run per arm type (`gold`, `tech`, `mon`), each editing one civ per anchor, run `intcond.py` and then
draw the cells from its stacked bank, from `draw/`:

```bash
uv run python intcond.py p5_t60_ic gold=p5_t60_ic_gold tech=p5_t60_ic_tech mon=p5_t60_ic_mon
uv run python draw_intcond.py p5_t60_ic gold=p5_t60_ic_gold tech=p5_t60_ic_tech mon=p5_t60_ic_mon
uv run python regen_reports.py --run p5_t60_ic        # the fork-turn reports turn 1 shows
```

The draw writes `sets/intcond/intcond_400.json` (cells) and `intcond_turn1.json` (questions, with criteria) in the
base run. It stratifies by anchor × arm, 9 questions about the edited civ and 4 about the others in each, plus 10
extra "other" cells, families taking turns. A question appears in at most two cells. Admissible: the first horizon,
0.05 < P(A) ≤ 0.95, 0.02 < P(A | do X) < 0.98, and not misresolving under the arm. Effect sizes are printed after the
draw and never used for it.

Before drawing, read `check_do.py`'s "still in <government> at turn F+1" lines: an edit that did not take (a forced
government undone a turn later) makes that stratum meaningless. Leave such strata out with `--drop ARM:WORLD,...`
(e.g. `--drop mon:seed9402,mon:seed9408`); their quota goes to the same arm's other anchors.

Then elicit from `run/`. Turn 1 asks A alone with the single-question texts of `elicit_natcond.py`; turn 2 adds
the intervention and asks A again:

```bash
uv run python elicit_intcond.py --run p5_t60_ic --dry-run     # call counts, PREFLIGHT_intcond.md
uv run python elicit_intcond.py --run p5_t60_ic               # rows in evals/main/intcond/results.jsonl
```

The panel is `run/models.csv` in the base run. Rerunning resumes. `--only-items FILE` (a JSON list of turn-1 qids
and turn-2 `qid|arm` items) sends only those, e.g. to finish calls a stopped process cut off without resending
others.

A provider may reject some prompts outright (OpenAI's reasoning models return `400 Invalid prompt: your prompt was
flagged…` for harmless prompts; resending the same prompt to the same provider usually fails again). To ask the
rejected cells through another host of the same model, copy the model's row from `run/models.csv` into a new
file with `endpoint` set to that host (e.g. `azure`) and `ignore` cleared, and rerun with `--models-file` that file:
only the cells without a parsed answer are sent. Every row records the `provider` that served it.

Score from `run/`:

```bash
uv run python score_intcond.py --run p5_t60_ic     # scores/main/intcond/: score_cells.csv, score_models.csv, SCORES.md
```

Per (model, cell) answered at both turns: `excess_t2 = (p2 − P(A|do X))²` (headline), `stay = (p1 − P(A|do X))²`,
`gain = stay − excess_t2`, `move = p2 − p1` against `target = P(A|do X) − P(A)`, and `excess_t1 = (p1 − P(A))²`, as for
natural conditionals; baselines are the true P(A) ignoring X and A's base rate in the other anchors. Models answering
fewer than `--min-coverage` (0.9) of the cells are marked partial; "common" means use the cells every included model
answered. Each cell records the provider of each turn's answer.

## 4. Manual commands

For anything the steps don't cover, source the run's shell file from `fleet/` (`$FBSIM_FREECIV_RUNS/<run>/shell.sh`
when that variable names another runs folder). It exports `FBSIM_RUN` and `FBSIM_FREECIV_RUNS` and sets `R`
(the run folder), `S` (`$R/fleet_state`), `K` (ssh keys), `P` (the pipeline code) and `REPO`:

```bash
source runs/p2_t60/shell.sh
./status.sh                 # one line per live pod and totals
./rebalance.sh              # even out uneven queues
./requeue_slice.sh POD      # deal a dead worker's remaining tasks to the others
./switch_anchor.sh OLD NEW  # replace an anchor mid-run
./rp.sh list | ./rp.sh ssh POD [CMD] | ./rp.sh delete POD
```

The Python scripts accept `--run <run>` (or use `FBSIM_RUN`) and default every folder to the run's. With `--paper` instead they
use the paper's profile and rules (5 players, turn 60, horizons 90..210, the paper's bank draw, unparsed binary
answers scored as 0.5) and take explicit folders. Their outputs then match the code before run folders byte for byte
(checked October 28 and 30, 2026).

## 5. Before the first T120 run

- **Not yet run on real T120 games.** The T120 code path has only been checked on the pilot corpus shifted
  by 60 turns: sets, criteria and prompts match the T60 ones with every turn moved by 60. Run a small smoke first, for
  example a run with 1 anchor and `--rng 5001-5020`: anchors to 121, forks 120 → 270, saves at 120/121/150/…/270/271.
- **Barbarian line.** For default barbarians at a fork after turn 60, the reports no longer say "none exist", because
  raids begin around turn 60. Read the T120 reports' header closely.
- **Time per replay.** Measure it in that smoke. Each replay still plays 150 turns, but later turns are likely slower.
- **Step scripts on RunPod.** All nine steps ran for the T60 one-player run `p1_t60` (8 anchors × 1,000 replays,
  16 workers, October 29–30, 2026), after a smoke test of steps 1–6 with `p1_pilot2`. Step 7 needs enough replays per
  anchor: with 10, no question can reach the tails (q ≤ 5%) or mirrors sets, and `draw.py` fails.
