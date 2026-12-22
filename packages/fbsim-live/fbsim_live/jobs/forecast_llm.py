"""forecast-llm: ask LLMs a round's published question set, one task per provider, and store their forecast sets."""

import json
import logging
import sys
import tempfile
import time
from pathlib import Path

from fbsim_live.context import JobContext, ResourceMeter, dumps, now
from fbsim_live.jobs.curate_round import question_set_path
from fbsim_live.jobs.publish_questions import late_warning, sha256
from fbsim_live.registry import job
from fbsim_live.storage import ABSENT, ANY, Conflict, Storage

JOB = "forecast-llm"
ORGANIZATION = "ForecastBench"
SYNC_S = 30  # seconds between copies of the replies to the bucket: the most a killed task loses


class ForecastLlmError(RuntimeError):
    """The round cannot be forecast, or some questions have no answer."""


def forecast_set_path(d: str, model_run_key: str) -> str:
    return f"forecasts/{d}/{d}.{ORGANIZATION}.{model_run_key}.json"


def transcripts_dir(d: str) -> str:
    return f"forecasts/transcripts/{d}"


def transcript_path(d: str, model_run_key: str) -> str:
    return f"{transcripts_dir(d)}/{d}.{ORGANIZATION}.{model_run_key}.llm-calls.jsonl"


def manifest_path(d: str, model_run_key: str) -> str:
    return f"{transcripts_dir(d)}/{d}.{ORGANIZATION}.{model_run_key}.manifest.json"


def log_path(d: str, provider: str) -> str:
    return f"{transcripts_dir(d)}/{d}.{ORGANIZATION}.{provider}.run.log"


class Mirror:
    """A local file that only grows, copied to one object. Another writer of that object raises Conflict."""

    def __init__(self, storage: Storage, path: str, local: Path):
        self.storage, self.path, self.local = storage, path, local
        got = storage.read(path)
        self.synced = self.sent = got[0] if got else None  # sent: the last copy tried, which may have arrived
        if got:
            local.write_bytes(got[0])

    def sync(self) -> None:
        data = self.local.read_bytes() if self.local.exists() else b""
        if data == (self.synced or b""):
            return
        got = self.storage.read(self.path)
        if (got[0] if got else None) not in (self.synced, self.sent):
            raise Conflict(f"{self.path} changed meanwhile: is another {JOB} running?")
        self.sent = data
        try:
            self.storage.write(self.path, data, expect=got[1] if got else ABSENT)
        except Conflict:  # also raised when a write whose response was lost is retried
            got = self.storage.read(self.path)
            if got is None or got[0] != data:
                raise
        self.synced = data


def provider_groups(args) -> list[list]:
    """The chosen model runs by provider: a provider's calls all come from one task, so its limit holds."""
    from fbsim_llm.client import select_model_runs

    groups: dict[str, list] = {}
    for run in select_model_runs(args.models, args.allow_tools):
        groups.setdefault(run.provider.key_name, []).append(run)
    return [groups[p] for p in sorted(groups)]


def forecast_provider(ctx: JobContext, d: str, runs: list, max_concurrent: dict, keys_file: str | None) -> list[str]:
    """Ask one provider's models whatever they have not answered yet; returns a problem per incomplete model."""
    from fbsim_llm import client, replies, runner
    from fbsim_llm.prompts import VARIANT

    got = ctx.public.read(question_set_path(d))
    if got is None:
        raise ForecastLlmError(f"round {d} is not published: {ctx.public.root}/{question_set_path(d)} does not exist")
    question_set, provider, meter = json.loads(got[0]), runs[0].provider.key_name, ResourceMeter()
    same = {"question_set_sha256": sha256(got[0]), "forecast_variant_key": VARIANT}
    n_questions = sum(q["condition"] is None for q in question_set["questions"])
    manifests = {}
    for r in runs:
        key = r.model_run_key
        old = ctx.private.read(manifest_path(d, key))
        old = json.loads(old[0]) if old else None
        if old and any(old[k] != v for k, v in same.items()):
            raise ForecastLlmError(f"{manifest_path(d, key)} is for another question set or prompt design")
        manifests[key] = (old, ctx.manifest(
            round=d, provider=provider, model_run_key=key, options=r.options, question_set=question_set_path(d), **same,
            n_questions=n_questions, n_answered=0, n_calls=0, updated=None, finished=None, status="running",
            failure=None, outputs=[]))

    with tempfile.TemporaryDirectory(prefix="fbs-forecast-") as tmp:
        log_file = Path(tmp) / "run.log"
        mirrors = [Mirror(ctx.private, transcript_path(d, r.model_run_key), replies.transcript_path(tmp, r))
                   for r in runs] + [Mirror(ctx.private, log_path(d, provider), log_file)]
        run = runner.Run(question_set, runs, tmp, max_concurrent)
        asked = {r.model_run_key for r, _ in run.todo}
        if run.todo:
            client.load_keys(runs, keys_file, ctx.env.project)
        conflict: list[Conflict] = []

        def save() -> None:
            for m in mirrors:
                m.sync()
            for key in asked:
                write_manifest(key)

        def write_manifest(key: str, **fields) -> None:
            t, m = run.transcripts[key], manifests[key][1]
            m.update(n_answered=len(t.answers), n_calls=t.n_calls, updated=now(), **fields)
            ctx.private.write(manifest_path(d, key), dumps(m), expect=ANY)

        last = time.monotonic()

        def tick() -> None:
            """Copy the replies now and then. A failed copy must not stop calls already paid for."""
            nonlocal last
            if conflict or time.monotonic() - last < SYNC_S:
                return
            last = time.monotonic()
            try:
                save()
            except Conflict as e:
                conflict.append(e)
                run.stop.set()
            except Exception as e:  # noqa: BLE001  (tried again at the next tick, and once more at the end)
                print(f"could not copy the replies: {type(e).__name__}: {e}", file=sys.stderr, flush=True)

        print(f"{provider}: {len(runs)} models, {len(run.prompts)} prompts each, {len(run.todo)} to send in all")
        if run.todo:
            save()
            handler = runner.log_to(log_file)
            try:
                runner.watch(run, run.start(), tick=tick)
            finally:
                logging.getLogger().removeHandler(handler)
                handler.close()
                if not conflict:
                    for m in mirrors:
                        m.sync()
        if conflict:
            raise conflict[0]

        problems, rows = [], run.progress.snapshot()
        for r in runs:
            key, answers = r.model_run_key, run.transcripts[r.model_run_key].answers
            outputs = [m.path for m in mirrors if m.path in (transcript_path(d, key), log_path(d, provider)) and m.synced]
            changed = False
            if answers:
                path, data = forecast_set_path(d, key), dumps(replies.forecast_set(question_set, r, answers))
                outputs.insert(0, path)
                old = ctx.private.read(path)
                changed = old is None or old[0] != data
                if changed:
                    ctx.private.write(path, data, expect=ANY)
            failure = None
            if missing := rows[key]["unanswered"]:
                failure = f"{missing} of {n_questions} questions have no answer"
                if rows[key]["last_error"]:
                    failure += f"; last error: {rows[key]['last_error'][:500]}"
                problems.append(f"{key}: {failure}")
            old_manifest = manifests[key][0]
            if key in asked or changed or not old_manifest or old_manifest["status"] != "done":
                write_manifest(key, status="incomplete" if failure else "done", failure=failure, outputs=outputs,
                               finished=now(), resources=meter.usage())
            print(f"{key}: {failure or 'all questions answered'}")
    return problems


def _args(p) -> None:
    p.add_argument("--round", required=True, metavar="D", help="round label (YYYY-MM-DD)")
    p.add_argument("--models", nargs="+", required=True, metavar="RUN", help="fri-utils model_run_key or slug")
    p.add_argument("--max-concurrent", nargs="+", default=[], metavar="PROVIDER=N",
                   help="most calls at a time for a provider (defaults: fbsim_llm.runner.MAX_CONCURRENT)")
    p.add_argument("--allow-tools", action="store_true", help="accept model runs with tools such as web search")
    p.add_argument("--keys-file", metavar="FILE",
                   help="read the API keys from this .env file only (default: Secret Manager)")
    p.add_argument("--late", action="store_true", help="do not ask for confirmation after the forecast due date")


def _tasks(ctx: JobContext, args) -> int:
    return len(provider_groups(args))


def _after_wait(ctx: JobContext, args) -> None:
    from fbsim_live.status import print_forecast_status

    print_forecast_status(ctx, args.round)


@job(JOB, help="ask LLMs the round's published questions and store their forecast sets", args=_args, image="llm",
     memory="2Gi", timeout="86400s", max_retries=1, tasks=_tasks, local_files=("keys_file",), after_wait=_after_wait,
     late=lambda ctx, args: late_warning(ctx.public, question_set_path(args.round), args.round))
def forecast_llm_job(ctx: JobContext, args) -> None:
    from argparse import ArgumentTypeError

    from fbsim_llm.runner import provider_limit

    try:
        limits = dict(provider_limit(x) for x in args.max_concurrent)
    except ArgumentTypeError as e:
        raise ForecastLlmError(f"--max-concurrent: {e}") from None
    problems = []
    for runs in provider_groups(args)[ctx.task_index::ctx.task_count]:
        problems += forecast_provider(ctx, args.round, runs, limits, args.keys_file)
    if problems:
        raise ForecastLlmError("; ".join(problems) + " (a rerun asks only what is missing)")
