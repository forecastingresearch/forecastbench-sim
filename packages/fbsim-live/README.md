# fbsim-live

Jobs for the ForecastBench-Sim live benchmark: a pipeline that generates simulated worlds, publishes rounds
of forecasting questions about them, and later resolves and scores submitted forecasts. Each job is a command
of one CLI, `fbs`, and runs either on the local machine or as a Cloud Run job, on local folders or on Google
Cloud Storage buckets.

## Running a job

```sh
uv run fbs --env local list-worlds --round 2027-02-14               # here, on data/fbsim-live
uv run fbs --env dev list-worlds --round 2027-02-14                 # here, on the dev buckets
uv run fbs --env dev --cloud list-worlds --round 2027-02-14         # on Cloud Run, same arguments
uv run fbs --env dev --cloud --dry-run list-worlds --round 2027-02-14   # print the Cloud Run request
```

`list-worlds` takes either `--round D`, for a round config already uploaded, or `--config FILE`, which first uploads
a local round config to `rounds/<D>/round.json` (after checking it), D being its `round` field. An existing
different config is replaced only if `list-worlds` has not started for that round yet: its manifest is written,
as `running`, before anything else, so from then on (even after a crash) `--config` and `list-worlds` refuse a
changed config, and a rerun with the same config resumes. `--config` does not work with `--cloud`.

- `--env local|dev|prod` picks the storage environment, described in `fbsim_live/envs.toml`. Jobs use the logical
  buckets `private` and `public`; `local` mirrors them as `<local-root>/fbs-private/...` and `.../fbs-public/...`
  (`--local-root`, default `data/fbsim-live`).
- `--cloud` starts the Cloud Run job `fbs-<env>-<job>` with the same arguments, on the image its last `deploy`
  set (a run never names an image). It first prints that image. If it is not your checkout's commit, or the
  checkout has uncommitted changes, prod refuses and dev warns and asks y/N. Cloud Run cannot use `local`.
- Writing to prod from a laptop (a run here, or starting a Cloud Run job) shows what will be written and asks you
  to type `prod`. Without a terminal it is refused unless `--yes-prod` is given; the manifest records which one
  (`prod_confirmed`; a Cloud Run execution gets it in `FBS_PROD_CONFIRMED`). A prod run here also needs a clean
  checkout whose commit is on `origin/main` (fetched first): prod runs only code that is merged.
- K comes from `FBSIM_LIVE_LOCAL_ID_KEY` (64 hex characters, in `credentials/.env`) for `local`, and from
  version 1 of the environment's Secret Manager secret otherwise (`id_key_secret` must end in `/versions/1`).
- Every command refuses to run while dev and prod, both filled in, share a bucket or the id key secret.

The real dev and prod names (project, buckets, secret, service account, image repository) are not in the
repository. Copy the `[dev]` and `[prod]` sections of `fbsim_live/envs.toml` to `credentials/fbsim-live/envs.toml`
(or to the file named by `FBS_ENVS_FILE`) and fill them in; that file overrides the committed one key by key.

## Cloud setup: images, deploy, alerts and cleanup

These commands run here and need `gcloud`, logged in with rights on the project.

```sh
uv run fbs --env dev deploy                    # build what this commit lacks, then deploy every job
uv run fbs --env dev deploy list-worlds        # only these jobs (and their images)
uv run fbs --env dev --dry-run deploy          # print the builds and deploys, change nothing
uv run fbs --env dev cleanup-images            # delete every image version not tagged prod-*
uv run fbs --env dev clear-buckets             # delete every object in the dev buckets
uv run fbs --env dev setup-alerts              # email alert_email (envs.toml) when a dev job fails
uv run fbs --env dev status --round D          # round D's worlds, and its LLM forecasts' progress
uv run fbs --env dev upload-cities DIR         # put the SZONE city files in the private bucket
uv run fbs --env dev approve --round D         # approve the checked question set (see publish-questions)
```

- **Images.** Each job names an image (`base`, `llm` or a simulator's); `fbsim_live/admin.py` maps it to a
  Dockerfile in `docker/` and the repository paths its build needs. Images are tagged with the commit:
  `<image_repo>/fbs-<image>:<commit>`.
- **`deploy`** needs a clean checkout; for prod also a commit on `origin/main` and, as for prod runs, a typed
  `prod` (`--yes-prod` without a terminal; `--dry-run` asks nothing). For each image the selected jobs use, it
  builds `fbs-<image>:<commit>` with Cloud Build unless it exists, from `git archive` of the commit, so nothing
  uncommitted or untracked (data, credentials) reaches an image. Then it creates or updates the Cloud Run jobs
  `fbs-<env>-<job>` on that image. Deploying again at the same commit only redeploys. An image with a check in
  `admin.IMAGES` runs it inside the new image before pushing it: the micropolis image runs the golden world of
  `fbsim_live/golden.py` and compares every output with stored hashes, so an engine or platform change that
  alters results stops the build. Jobs that are safe to rerun set `max_retries` (Cloud Run retries a failed
  task).
- **No bucket names or secrets in images.** An image records only its own path (`FBS_IMAGE`, which names the
  project's image repository) and commit. `deploy` gives each Cloud Run job its environment's resolved
  `envs.toml` section in the `FBS_ENVS_JSON` variable, so changing the private `envs.toml` needs a redeploy, not
  a rebuild.
- **Prod tags.** `fbs --env prod deploy` tags each image it deploys `prod-<commit>` before deploying the jobs.
  Images tagged `prod-*` are the ones prod can run or has run, and `cleanup-images` keeps them.
- **`cleanup-images`** deletes every other `fbs-*` image version in the environment's image repository (dev and
  prod share it), after you type `delete` (`--yes` in scripts). A dev job whose image was deleted fails until it
  is deployed again; `deploy` then rebuilds the image.
- **Failures.** A job logs each failure as one line starting with `FBS_FAILED` (job, task, attempt, what failed
  and why), or `FBS_FAILED_FINAL` on a task's last attempt (`CLOUD_RUN_TASK_ATTEMPT` equals the job's
  `max_retries`); a Cloud Run task that raises logs one too. `setup-alerts` creates an email notification channel
  and a log-based alert policy, `fbs-<env> job failures`, that emails on `FBS_FAILED_FINAL` lines, so a failure
  that a retry may fix sends nothing, and on tasks that die without one (Cloud Run errors such as out of memory
  or timeout, which it reports on every attempt, or an exit code other than 0 and 1); at most one email per 5
  minutes. Rerunning it updates the policy. `fbs --cloud --wait` on a job that
  writes bank folders ends with the round's worlds that are not `done`, and `status` lists them any time,
  from any checkout (it only reads, so prod needs no merged commit). On `curate-round` it ends with the draw's
  result from the job's manifest, as a run here prints it (a job's `after_wait` in the registry).
- **`clear-buckets`** deletes every object in the `private` and `public` buckets of `local` or `dev` (only those
  under the prefix, for a `bucket/prefix` entry) after you type the environment's name (`--yes` in scripts).
  It refuses every other environment. For each GCS bucket it prints how long the bucket's soft-delete policy keeps
  deleted objects restorable, and warns if soft delete is off. It deletes the city files too: run `upload-cities`
  again.
- **`upload-cities DIR`** puts the SZONE cities a Micropolis world may name as `szone/<name>` at
  `cities/szone/<name>.cty` in the `private` bucket (the saves come from a 1990s CD-ROM with no clear license, so
  they are not in this repository). `DIR` is the output of `worlds/micropolis/scripts/extract_szone_cities.py`. It
  checks every file against `fbsim_live/szone_cities.json`, skips the ones already there, and asks you to type
  `upload` (`--yes`), or `prod` for prod (`--yes-prod`); `--dry-run` only counts.

## Adding a job

Write a function `(ctx: JobContext, args)` in `fbsim_live/jobs/`, decorate it with `@job(name, help=..., args=...)`
(plus `image`, `cpu`, `memory`, `timeout`, `tasks` for a fan-out, `local_files`, the names of the arguments
that take a local file path, which `--cloud` then refuses, and `late`, a warning to confirm before the job starts,
which needs a `--late` argument to skip the question), and import its module in
`fbsim_live/jobs/__init__.py`. It reads and writes only through `ctx.private` and `ctx.public`. A new image
needs a Dockerfile in `docker/` and an entry in `admin.IMAGES`.

## Jobs

- **list-worlds** expands `rounds/<D>/round.json` into `rounds/<D>/world_ids.jsonl`, one
  `bank/<world_id>/world_params.json` per world and the trunk ledgers `trunks/<trunk_id>.json`, then writes
  `rounds/<D>/manifests/list-worlds.json`. It checks everything before writing: the round config
  (with each simulator's `report` options, template ids and `quality_filter`, an empty `interventions`, and the
  `selection` block that `curate-round` will use), one world per trunk in the round (spares included), and that a
  reused trunk's snapshot turn is after every earlier world's `snapshot_turn + max(horizons)`. It also rejects any
  world on a trunk the published paper used: those are
  listed, with where each comes from, in `fbsim_live/paper_trunks.json` (Micropolis, FreeCiv and Starsim; the
  check applies to each simulator once `fbs` supports it, and the list refuses to load if its fields differ from
  that simulator's trunk fields). `paper_trunk_error` is the check, which `publish-questions` reuses. It
  rejects the golden worlds' trunks too (`fbsim_live/golden.py`), whose histories are public. Rerunning is safe (after a done run it writes nothing); it refuses to run if `round.json` changed since any earlier run, crashed, failed or
  successful run. Micropolis and FreeCiv worlds are supported so far. Trunk seeds must be at least 1,000,000 (smaller
  ones are guessable, and the report check could not tell them from ordinary numbers), Micropolis horizons and
  snapshot turns at least 48 turns (one year: yearly questions need a checkpoint before and after the snapshot),
  FreeCiv horizons at least 20 turns (continuations from one snapshot stayed identical for about 10 turns in a
  test) and FreeCiv snapshot turns at least 50 (the report needs 50 turns of history).
  A Micropolis world's `city` is a built-in city or `szone/<name>`, one of the 173 in `fbsim_live/szone_cities.json`
  (written by `scripts/make_szone_cities.py`; near copies of a built-in city are left out). The file also groups near
  copies of each other: a round may hold only one city of a group, spares included. `list-worlds` refuses a round
  whose city files are not in the private bucket (`upload-cities`), and `gen-micropolis` checks each file's sha256.

- **gen-micropolis** simulates each Micropolis world of a round into its bank folder: the trunk up to the snapshot
  turn, then `n_continuations` continuations from it with seeds derived from the world's definition and keyed with
  the secret id key, so a trunk seed recovered from a report does not give them away (`SEED_DERIVATION`; base arm
  only so far).
  It writes `arms.jsonl`, `world_report.json`, `questions.jsonl` (every binary template and numeric metric at every
  horizon), `resolutions.jsonl` (each question's outcome in every continuation, with `q` or a quantile summary),
  `aux/` (the trunk log and events, and each continuation's per-turn series of the numeric metrics, gzipped), and
  last `manifest.json`. A continuation with no outcome counts as failed and is left out of every outcome list
  (`arms.jsonl` lists it); the world is `rejected` when the failed share exceeds the round's
  `quality_filter.micropolis.max_failed_continuations_share`. Any other error (an engine crash, a seed in the
  report, every continuation failing, a question the city's map makes impossible resolving Yes) writes a `failed` manifest with the reason, logs an `FBS_FAILED` line and makes the task
  exit nonzero; Cloud Run retries it once. Each manifest records the world's wall and CPU time and peak memory
  (`resources`). A world already `done` or `rejected` is skipped; a failed or unfinished one is redone. On
  Cloud Run it runs one task per world; `--workers` sets the engine processes per world (default: all CPUs). It
  needs the `micropolis` extra (`uv run --extra micropolis fbs ...`) and the engine installed (see
  `worlds/micropolis/README.md`).

- **gen-freeciv-trunks**, **gen-freeciv-continuations** and **gen-freeciv-resolve** generate the round's FreeCiv
  worlds (`n_players`, `barbarians`, `trunk_seed`; classic ruleset, AI at hard, default map), in that order; each
  skips what is complete and redoes what is not. They run in the `freeciv` image (the freeciv-web container, whose
  entrypoint starts the FreeCiv servers before `fbs`).
  - *trunks* (one task per world) plays the trunk to the snapshot turn exactly, renders the world report from
    nothing later and checks it for seeds, and writes `world_report.json` and `aux/` (the savegames to the
    snapshot, the report data, the savegame tables and `snapshot.json`, the state questions are drawn from), then
    `aux/trunk.json`. If player 0 dies first, the server plays on to the snapshot turn. A world with fewer than
    `quality_filter.freeciv.min_alive_civs_at_snapshot` civilizations alive is `rejected` here (in its manifest); a
    failed trunk writes only `aux/trunk.json` with status `failed`, so a rerun redoes it.
  - *continuations* (one task per `--batch-size` continuations of a world; `--lanes` run at once) replays from the
    snapshot savegame with seeds derived from the world, to `snapshot_turn + max(horizons)`, and writes
    `aux/continuations/<batch>.jsonl.gz`: per continuation, each main civilization's per-turn alive, score, gold,
    cities, technologies, government and pairwise diplomacy, its technology changes and the first completion of
    each great wonder; next to it, `<batch>.json` records when the batch finished and its wall and CPU time and
    peak memory (`resources`). When player 0 (the civilization the client watches) is dead, the server plays on to the end
    turn. A continuation that fails in the game is recorded with its reason, not fatal; when one hits an
    infrastructure error (the web stack, a timeout) or the task runs out of time before starting it, the batch is
    not written and the task exits nonzero, so a retry or rerun redoes it. Step timeouts come from the task's.
  - *resolve* (one task per world) builds the candidate questions from `snapshot.json` alone (per civilization:
    the numeric metrics, survival, cities, technologies and score thresholds a step above the snapshot value,
    every technology not yet known and every government; per pair: war and alliance; every great wonder not yet
    built), resolves them in every continuation that ran, applies `max_failed_continuations_share` and writes
    `arms.jsonl`, `questions.jsonl`, `resolutions.jsonl` and last `manifest.json`. A failed resolve writes only
    `aux/resolve.json` with status `failed` (`fbs status`: "resolve failed"), so a rerun redoes it. It needs the
    same `--batch-size` as the continuations.

- **curate-round** (one task, base image) draws the round's questions from its worlds' bank folders. It needs a
  done `list-worlds` with the same `round.json` (a changed config is refused) and a final `manifest.json`
  (`done`, `rejected` or `failed`) in every world of the round; otherwise it stops and lists the unfinished
  worlds. A FreeCiv world without one whose `aux/trunk.json` or `aux/resolve.json` says `failed` counts as failed:
  generation is over by then, and a rerun of that stage overwrites the marker, so fix such a world first if it
  can be fixed. Rerunning after a done run writes nothing; a failed or interrupted run can be rerun.
  1. *Worlds.* The primaries in `round.json` order, each failed or rejected one replaced by the next done spare
     of the same simulator, in list order. It looks only at status, never at simulated content. Too few usable
     worlds stop it: a round is never curated smaller.
  2. *Pool.* Every candidate question of those worlds, minus binary ones with `q <= exclude.q_le` or
     `q >= exclude.q_ge` (q of exactly 0 or 1), numeric ones whose value is the same in every continuation (the
     numeric analogue), and conditional ones (none are drawn yet).
  3. *Draw.* Per simulator, with `random.Random` seeded from round.json's `seed` and the simulator
     (`DRAW_SEED_DERIVATION`); candidates are sorted by id first, so a draw is reproducible. Each question's
     inclusion probability π is computed exactly at draw time.
     - Micropolis: a simple random sample of `n_questions.micropolis.binary` binary and `.numeric` numeric
       questions; π = n/N.
     - FreeCiv: the binary count is split over the q bands (`selection.q_bands.freeciv`, each `lo < q <= hi`;
       default: `tail` 0–0.05, five mid-range bands from 0.05 to 0.95, `mirror` 0.95–1) in proportion to
       `band_shares` (default 300 / 150 each / 50), largest remainders first. Each band, and the numeric
       questions, are split into cells (world, template family, horizon); a cell's subjects are its questions'
       civilizations (`params.civ` and `params.other`; none for world-level questions). The band's count is
       shared evenly by its cells, a cell never getting more than its number of subjects S and the rest going to
       the larger cells; when the even share is not a whole number, each of those cells gets its floor and a simple
       random sample of them one more. In a cell, a simple random sample of k of its S subjects, then one of each
       chosen subject's m questions uniformly: π = E[k]/(S·m), so π summed over a cell is E[k].
     - When a stratum has too few candidates, or a cell fewer subjects than its share, all of them are taken
       (for FreeCiv, every subject, one question each), with a warning in the manifest; no worlds are added.
  4. *Outputs*, all created only if absent (a rerun accepts identical files): `bank/<world_id>/used_data.json`
     for every chosen world first (a claim held by another round stops the job; the same round's is accepted),
     then `rounds/<D>/selection.jsonl` (every pool candidate, selected or not, with its stratum, cell, subject,
     `N`, `k`, `k_expected`, `S`, `m` and `inclusion_prob`), `rounds/<D>/resolutions_<D>.json` (each selected
     question's outcomes from the bank, its stratum and π, and for numeric questions the scale and the value at
     the snapshot that `score` uses, from `scales.py`) and the staged question set
     `rounds/<D>/questions_<D>_fbs.json`. That file is built from an allowlist of question fields
     (`curate_round.PUBLIC_FIELDS`), holds each world report once, and a `sources` block from `worlds.SOURCES`.
     `rounds/<D>/manifests/curate-round.json` records the chosen worlds, replacements, exclusions, counts per
     stratum, warnings, and wall time, CPU time and peak memory (`resources`).

- **publish-questions** (one task, base image) checks the staged question set, has a person approve it, and
  publishes it. It needs done `list-worlds` and `curate-round` runs with the same `round.json`, and runs in two
  passes, so in practice twice per round:
  1. *Checks*, while there is no valid `rounds/<D>/approval.json`: it writes `rounds/<D>/checks.json` (each
     check's value, threshold and result; a failing check lists its rows in `rounds/<D>/checks/<name>.jsonl`;
     the file also records the staged set's sha256) and the review page `rounds/<D>/review/` (below), prints the
     failed blocking checks and where the page is, and stops; its manifest says `waiting for approval`. A rerun
     rewrites both, so an approval given before it no longer applies.
  2. *Publish*, once `fbs --env <env> approve --round D` has written an approval: only if the approval's
     `checks_sha256` and `staged_question_set_sha256` match the current files, `checks.json` has
     `all_blocking_passed`, and the `reuse` checks still pass when run again now (they depend on the date and
     on other rounds; this rerun is recorded in the manifest, not in `checks.json`). It then copies the staged
     `questions_<D>_fbs.json` byte for byte to the public bucket's `rounds/<D>/`, create-only. A rerun after
     that writes nothing. An approval that no longer matches is ignored and the job does pass 1 again; an
     approval never overrides a failed blocking check (delete `approval.json` to recheck after fixing one).

  If the round's `forecast_due_date` is before today (UTC), it first warns and asks y/n where the command is typed,
  also with `--cloud`; `--late` skips the question.

  The checks, all blocking (`fbsim_live/jobs/publish_questions.py`):
  - `schema.valid` (the file parses; every top-level field, question field, numeric block and world report is
    there with a valid type; no conditions yet), `schema.matches_round` (`round`, `forecast_due_date` and the
    `question_set` name match `round.json`), `schema.ids_unique`, `schema.world_reports` (each question's world
    has a report with its snapshot turn and is a world of the round, each report has a question);
  - `health.worlds_done` (every used world's manifest is `done`) and
    `health.failed_continuations_share_max.<simulator>` (the largest failed share in `arms.jsonl`, against the
    round's `quality_filter`);
  - `resolution.ids_match` (the question set, the resolution set and the selected rows of `selection.jsonl`
    hold the same ids, once each), `resolution.outcomes_complete` (n outcomes, no nulls), `resolution.binary_q`
    (outcomes 0 or 1, q their mean, never 0 or 1), `resolution.numeric_summary` (mean and quantiles recomputed),
    `resolution.numeric_scale` (a positive scale and a snapshot value);
  - `leak.seed_values_in_public_files` (no trunk or continuation seed of a used world, nor the draw seed, as a
    whole number, as the generators' report check), `leak.fields_outside_allowlist`, `leak.private_fields` (no
    `key`, `arm_id`, `q`, `outcomes`, `inclusion_prob`, `seed`, `params`, ... at any depth, and no arm or trunk
    id);
  - `reuse.ids_in_earlier_question_sets` (no world or question id of the set in another round's public question
    set), `reuse.trunks_in_open_rounds` (per the trunk ledger: a round with an earlier snapshot on a used trunk has
    its `forecast_due_date` before today, UTC, and none with a later one is published), `reuse.paper_trunks`
    (`paper_trunk_error`, and the golden worlds'), `reuse.used_data` (each used world's `used_data.json` names
    this round).

  Not built yet: `similarity.lookup_excess_brier_mid`, which needs earlier rounds and a lookup baseline.

  The review page, `rounds/<D>/review/index.html` with PNGs next to it and no JavaScript, shows the checks; per
  source, the q of the selected binary questions by template family against the selected q of earlier rounds
  in the environment (their `selection.jsonl`); and per used world the trunk's per-turn series up to the
  snapshot (Micropolis from `aux/trunk_log.jsonl.gz`, FreeCiv from `aux/trunk_sgtables.json.gz`), a fan chart
  (quantiles over the horizons of the question's group, from the bank's outcomes) for every metric a selected
  numeric question uses, ten seeded-random selected questions with q (or the median) and the world report.
  Locally the job prints the page's path; for dev and prod it prints a command that fetches it into
  `fbs-review-<D>/` with `gcloud storage cp` and opens it.

- **approve** (`fbs --env <env> approve --round D [--note TEXT] [--by NAME]`) is a person's command: it runs
  here, never on Cloud Run. It prints the checks and where the review page is, refuses if a blocking check
  failed, the staged set changed since the checks or the round is published, and asks you to type `approve`
  (`--yes` in scripts; in prod type `prod`, or `--yes-prod`). It writes `rounds/<D>/approval.json` with both
  sha256s, `approved_by` from `--by` or `git config user.name`, replacing an earlier approval with a
  conditional write (prod's object versioning keeps the old one).

- **forecast-llm** (`--round D --models RUN [RUN ...]`, image `llm`) asks LLMs a round's published question set and
  stores their forecast sets, with the prompts, parser and runner of `packages/fbsim-llm` (its README has the
  details). Models are fri-utils model runs, by `model_run_key` or slug.
  - One task per provider, so the cap on concurrent calls to a provider holds over all its models
    (`--max-concurrent openai=10` changes one).
  - Per model it writes, in the private bucket, the forecast set `forecasts/<D>/<D>.ForecastBench.<model_run_key>.json`
    and, in `forecasts/transcripts/<D>/`, every call (`.llm-calls.jsonl`) and a manifest (`.manifest.json`); per
    provider, a log of HTTP statuses and retries (`.run.log`). They are updated every 30 seconds during the run, and
    `fbs --env <env> status --round D` shows the progress.
  - A rerun, or Cloud Run's retry, starts from the saved calls and asks only what has no answer. Forecast sets are
    rebuilt from the saved replies each time, so a rerun also applies a changed parser. If some question
    still has no answer, the job fails and the manifest says `incomplete`; the forecast set holds the others.
  - Two runs for the same model at once: the second to save stops.
  - After the round's `forecast_due_date` it warns and asks y/n before starting, as `publish-questions` does; `--late`
    skips the question.
  - API keys come from the Secret Manager of the environment's `project`, under fri-utils' names
    (`API_KEY_ANTHROPIC`, ...). For `local`, set `project` in the `[local]` section of the private `envs.toml`, or
    `GOOGLE_CLOUD_PROJECT`. `--keys-file FILE` reads them from that `.env` file only, and does not work with `--cloud`.

- **score** (`--round D`, base image) scores every forecast set in `forecasts/<D>/` against the round's resolution
  set, with the paper's scores. All are excess scores: 0 for a forecaster who knows the true distribution of the
  outcomes, higher is worse. f is the forecast, q the share of continuations that resolved YES.
  - Binary, q > 0.05: the excess Brier score, (f − q)².
  - Binary, q ≤ 0.05 (tail): the excess cross-entropy, KL(q ‖ f) in bits, with f clipped to 0.001–0.999.
  - Numeric: the excess nCRPS, that is the CRPS of the five quantiles over all the outcomes, minus the CRPS of the
    outcomes' own quantiles, over the question's scale. The scale is, for Micropolis, the metric's mean over the
    city's turns up to the snapshot (with a floor per metric) and, for FreeCiv, a constant per metric
    (`fbsim_live/scales.py`).
  - The three are never combined. The job prints each model's mean of each, per simulator, weighted by
    1/`inclusion_prob`.
  - A question without a usable forecast (none, a probability outside 0–1, quantiles that decrease or are beyond
    ±1e15) is imputed:
    0.5, or all five quantiles at the value the quantity had at the snapshot. A forecast set with more than 5% of
    all its questions, or of its binary or numeric ones, imputed is left out of the round.
  - A file that is not a forecast set of this round (another question set, unknown or repeated question ids) is
    rejected; the others are still scored.
  - It writes `rounds/<D>/scores_<D>.jsonl`, a line per scored forecast set and question (`metric` names the score
    that counts), and `rounds/<D>/manifests/score.json`, with the means and each forecast set's status (`scored`,
    `left out`, `rejected`) and reason. A rerun scores everything again and replaces both; one that fails replaces
    only the manifest.

## Tests

```sh
uv run pytest -q packages/fbsim-live
```

`tests/test_golden.py` runs the golden worlds through the real engines; it is skipped where an engine cannot run
(for Micropolis: no Node, or no `pnpm install` in `MicropolisCore`). The FreeCiv golden run needs the image's
web stack, so it runs only in `deploy`'s check
(`/usr/local/bin/freeciv-entrypoint python -m fbsim_live.golden freeciv`). After a deliberate change to the engine
or to a generator's outputs, update the hashes in `fbsim_live/golden.py` from the error message.
