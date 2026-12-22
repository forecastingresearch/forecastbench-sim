"""Ask models every question of a question set, several prompts at a time.

    uv run python -m fbsim_llm.runner QUESTION_SET.json --models RUN [RUN ...] --out DIR

DIR gets one `<model_run_key>.llm-calls.jsonl` per model, with a line for every call as soon as it ends, and at the
end one `<model_run_key>.forecasts.json`.
Running the same command again sends only the questions that still have no answer.
"""

import argparse
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from fbsim_llm import client
from fbsim_llm.prompts import build_prompts, subset_prompt
from fbsim_llm.replies import Transcript, check_out_dir, transcript_path, write_forecasts

# Most calls in flight per provider, shared by all its models (ForecastBench's limits).
MAX_CONCURRENT = {
    "openai": 50, "anthropic": 20, "google": 50, "xai": 50, "moonshot_ai": 12, "meta": 10, "zai": 5, "deepseek": 4,
}
MAX_ASKS = 3  # calls per prompt in one run of the command: the prompt, then only its missing questions


class Progress:
    """Prompt counts per model, safe to read while the run is going."""

    def __init__(self):
        self.lock = threading.Lock()
        self.start = time.monotonic()
        self.rows = {}

    def add_model(self, key, total, done, unanswered):
        self.rows[key] = {
            "prompts": total, "done": done, "at_start": done, "running": 0, "incomplete": 0,
            "unanswered": unanswered, "last_error": None,
        }

    def update(self, key, **changes):
        with self.lock:
            for name, change in changes.items():
                if name == "last_error":
                    self.rows[key][name] = change
                else:
                    self.rows[key][name] += change

    def snapshot(self):
        """{model run key: counts, with `left` and `eta_seconds` (None until a prompt ends)}."""
        elapsed = time.monotonic() - self.start
        with self.lock:
            rows = {key: dict(row) for key, row in self.rows.items()}
        for row in rows.values():
            ended = row["done"] - row.pop("at_start") + row["incomplete"]
            row["left"] = row["prompts"] - row["done"] - row["incomplete"]
            row["eta_seconds"] = round(elapsed / ended * row["left"]) if ended else None
        return rows

    def lines(self):
        rows = self.snapshot()
        width = max((len(k) for k in rows), default=0)
        out = []
        for key, r in rows.items():
            line = f"{key:<{width}}  {r['done']}/{r['prompts']} prompts done, {r['running']} running"
            if r["incomplete"]:
                line += f", {r['incomplete']} incomplete"
            if r["left"] and r["eta_seconds"] is not None:
                line += f", about {duration(r['eta_seconds'])} left"
            out.append(line)
        return out


def duration(seconds):
    if seconds < 60:
        return f"{seconds}s"
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"


class Run:
    """All prompts of a question set for some model runs, sent through one thread pool per provider."""

    def __init__(self, question_set, runs, out, max_concurrent=None, ask=None):
        self.question_set = question_set
        self.runs = runs
        self.limits = {**MAX_CONCURRENT, **(max_concurrent or {})}
        self.ask = ask or client.ask
        self.stop = threading.Event()
        self.prompts, self.skipped = build_prompts(question_set)
        entries = [e for _, _, e in self.prompts]
        self.transcripts = {
            r.model_run_key: Transcript(transcript_path(out, r), r.model_run_key, entries) for r in runs
        }
        self.progress = Progress()
        self.todo = []
        for run in runs:
            t = self.transcripts[run.model_run_key]
            missing = {e["file"]: len(t.missing(e)) for _, _, e in self.prompts}
            done = sum(n == 0 for n in missing.values())
            self.progress.add_model(run.model_run_key, len(self.prompts), done, sum(missing.values()))
        for _, _, entry in self.prompts:  # by prompt, so that a provider's models advance together
            self.todo += [(run, entry) for run in runs if self.transcripts[run.model_run_key].missing(entry)]

    def start(self):
        """Send everything; return the futures."""
        self.pools = {}
        futures = []
        for run, entry in self.todo:
            name = run.provider.key_name
            if name not in self.pools:
                self.pools[name] = ThreadPoolExecutor(max_workers=self.limits[name], thread_name_prefix=name)
            futures.append(self.pools[name].submit(self._forecast, run, entry))
        for pool in self.pools.values():
            pool.shutdown(wait=False)  # accept no more; what is queued still runs
        return futures

    def _forecast(self, run, entry):
        """Ask one prompt, then again for the answers its reply left out."""
        if self.stop.is_set():
            return
        key, transcript = run.model_run_key, self.transcripts[run.model_run_key]
        self.progress.update(key, running=1)
        missing = transcript.missing(entry)
        try:
            for _ in range(MAX_ASKS):
                text, asked = subset_prompt(self.question_set, entry, missing)
                reply = self.ask(run, text)
                answers = transcript.record(asked, text, reply)
                self.progress.update(key, unanswered=-len(answers))
                if reply.error:
                    self.progress.update(key, last_error=reply.error)
                missing = transcript.missing(entry)
                if reply.error or not missing or self.stop.is_set():
                    break
        finally:
            self.progress.update(key, running=-1, **({"incomplete": 1} if missing else {"done": 1}))


def log_to(path):
    """Append library messages to a file: every HTTP status, and fri-utils' retries with their cause.

    Returns the handler, to remove from the root logger.
    """
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(threadName)s %(name)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    return handler


def watch(run, futures, out=None, every=None, tick=None):
    """Print progress, and call `tick`, until the futures end.

    The first Ctrl-C lets running calls finish, the second quits.
    """
    out = out or sys.stdout
    live = out.isatty()
    every = every or (1 if live else 30)
    shown = 0

    def show():
        nonlocal shown
        lines = run.progress.lines()
        if live and shown:
            out.write(f"\x1b[{shown}F\x1b[J")
        out.write("\n".join(lines) + "\n")
        out.flush()
        shown = len(lines)

    pending = set(futures)
    while pending:
        try:
            pending = wait(pending, timeout=every).not_done
            show()
            if tick:
                tick()
        except KeyboardInterrupt:
            if run.stop.is_set():
                os._exit(130)
            run.stop.set()
            shown = 0
            print("Stopping: waiting for the calls already sent. Ctrl-C again quits now and loses them.", file=out)
    for f in futures:
        f.result()  # raises if our own code failed


def provider_limit(text):
    name, _, n = text.partition("=")
    if name not in MAX_CONCURRENT or not n.isdigit() or int(n) < 1:
        raise argparse.ArgumentTypeError(f"use PROVIDER=N, with a provider among {', '.join(MAX_CONCURRENT)}")
    return name, int(n)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ask models every question of a ForecastBench-Sim question set.")
    parser.add_argument("question_set", help="questions_<date>_fbs.json")
    parser.add_argument("--models", nargs="+", required=True, metavar="RUN", help="fri-utils model_run_key or slug")
    parser.add_argument("--out", required=True, help="directory for the replies; reuse it to resume")
    parser.add_argument("--project", help="Google Cloud project with the API keys (default $GOOGLE_CLOUD_PROJECT)")
    parser.add_argument("--keys-file", help="read the API keys from this .env file, not from Secret Manager")
    parser.add_argument("--max-concurrent", nargs="+", type=provider_limit, default=[], metavar="PROVIDER=N",
                        help="most calls at a time for a provider")
    parser.add_argument("--allow-tools", action="store_true", help="accept model runs with tools such as web search")
    parser.add_argument("--dry-run", action="store_true", help="show what would be sent, and send nothing")
    args = parser.parse_args(argv)
    try:
        return forecast(args)
    except client.ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def forecast(args):
    runs = client.select_model_runs(args.models, args.allow_tools)
    data = Path(args.question_set).read_bytes()
    question_set = json.loads(data)
    if args.dry_run:
        prompts, skipped = build_prompts(question_set)
        chars = sum(len(text) for _, text, _ in prompts)
        n = sum(len(e["question_ids"]) for _, _, e in prompts)
        print(f"{len(prompts)} prompts, {n} questions, {chars} characters per model; skipped {skipped} conditional")
        for r in runs:
            print(f"{r.model_run_key} ({r.provider.name}): {json.dumps(r.options)}")
        return 0
    lock = check_out_dir(args.out, data)  # held until the process ends
    log_to(Path(args.out) / "run.log")
    run = Run(question_set, runs, args.out, dict(args.max_concurrent))
    if run.todo:
        client.load_keys(runs, args.keys_file, args.project)
    print(f"{len(run.prompts)} prompts per model, {len(run.todo)} to send in all")
    watch(run, run.start())
    for r in runs:
        write_forecasts(args.out, question_set, r, run.transcripts[r.model_run_key].answers)
    lock.close()
    rows = run.progress.snapshot()
    for key, row in rows.items():
        line = f"{key}: {row['unanswered']} questions without an answer"
        print(line + (f"; last error: {row['last_error'][:500]}" if row["last_error"] else ""))
    return 1 if any(row["unanswered"] for row in rows.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
