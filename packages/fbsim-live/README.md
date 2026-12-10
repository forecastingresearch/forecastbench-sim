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
- `--cloud` starts the Cloud Run job `fbs-<env>-<job>` with the same arguments. Cloud Run cannot use `local`.
- Writing to prod from a laptop (a run here, or starting a Cloud Run job) shows what will be written and asks you
  to type `prod`. Without a terminal it is refused unless `--yes-prod` is given; the manifest records which one
  (`prod_confirmed`; a Cloud Run execution gets it in `FBS_PROD_CONFIRMED`). A prod run here also needs a clean
  checkout whose commit is on `origin/main` (fetched first): prod runs only code that is merged.
- K comes from `FBSIM_LIVE_LOCAL_ID_KEY` (64 hex characters, in `credentials/.env`) for `local`, and from
  version 1 of the environment's Secret Manager secret otherwise (`id_key_secret` must end in `/versions/1`).
- Every command refuses to run while dev and prod, both filled in, share a bucket or the id key secret.
- `fbs --env <env> --dry-run deploy` prints the `gcloud run jobs deploy` commands for every registered job.

The real dev and prod names (project, buckets, secret, service account, image repository) are not in the
repository. Copy the `[dev]` and `[prod]` sections of `fbsim_live/envs.toml` to `credentials/fbsim-live/envs.toml`
(or to the file named by `FBS_ENVS_FILE`) and fill them in; that file overrides the committed one key by key.

## Adding a job

Write a function `(ctx: JobContext, args)` in `fbsim_live/jobs/`, decorate it with `@job(name, help=..., args=...)`
(plus `image`, `cpu`, `memory`, `timeout`, `tasks` for a fan-out, and `local_files`, the names of the arguments
that take a local file path, which `--cloud` then refuses), and import its module in
`fbsim_live/jobs/__init__.py`. It reads and writes only through `ctx.private` and `ctx.public`.

## Jobs

- **list-worlds** expands `rounds/<D>/round.json` into `rounds/<D>/world_ids.jsonl`, one
  `bank/<world_id>/world_params.json` per world and the trunk ledgers `trunks/<trunk_id>.json`, then writes
  `rounds/<D>/manifests/list-worlds.json`. It checks everything before writing: the round config, one world per
  trunk in the round (spares included), and that a reused trunk's snapshot turn is after every earlier world's
  `snapshot_turn + max(horizons)`. Rerunning is safe (after a done run it writes nothing); it refuses to run if
  `round.json` changed since any earlier run, crashed, failed or successful run. Only Micropolis worlds are
  supported so far.

**Open point: `game_level`.** It is part of every Micropolis world and trunk id, but `run_sim.js` cannot set the
starting difficulty yet, so two worlds differing only in `game_level` would be the same simulation under different
trunk ids, which the trunk checks cannot see. `gen-micropolis` must make the simulator honor `game_level` before
any real round.

## Tests

```sh
uv run pytest -q packages/fbsim-live
```
