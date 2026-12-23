"""Saved model replies: the calls made to a model, and the forecast file built from them.

    uv run python -m fbsim_llm.replies QUESTION_SET.json DIR

reads the replies the runner saved in DIR again and rewrites each `<model_run_key>.forecasts.json`. It calls no model.
"""

import argparse
import fcntl
import hashlib
import json
import sys
import threading
from pathlib import Path

from utils.llm.model_runs import MODEL_RUNS

from fbsim_llm.client import ConfigError
from fbsim_llm.prompts import VARIANT, build_prompts, parse_reply

ORGANIZATION = "ForecastBench"


def transcript_path(out, model_run):
    return Path(out) / f"{model_run.filename_safe_name}.llm-calls.jsonl"


class Transcript:
    """The calls made to one model, in a JSONL file that is read back to resume."""

    def __init__(self, path, model_run_key, entries):
        self.path = Path(path)
        self.model_run_key = model_run_key
        self.entries = {e["file"]: e for e in entries}
        self.lock = threading.Lock()
        self.answers = {}
        self.attempts = {}  # prompt file -> calls so far
        self.n_calls = 0
        if self.path.exists():
            self._load()

    def _load(self):
        data = self.path.read_bytes()
        whole = data[: data.rfind(b"\n") + 1]
        if whole != data:  # the last write was cut short
            with open(self.path, "r+b") as f:
                f.truncate(len(whole))
        for line in whole.split(b"\n")[:-1]:  # not str.splitlines, which also splits at U+2028 inside a reply
            self._add(json.loads(line))

    def _add(self, call):
        self.n_calls += 1
        self.attempts[call["prompt_file"]] = self.attempts.get(call["prompt_file"], 0) + 1
        self.answers.update(self.parse(call["prompt_file"], call["question_ids"], call["response"]))

    def parse(self, prompt_file, question_ids, response):
        """Answers are always read from the reply itself, so a better parser also improves saved replies."""
        entry = {**self.entries[prompt_file], "question_ids": question_ids}
        return parse_reply(response, entry) if response else {}

    def missing(self, entry):
        with self.lock:
            return [i for i in entry["question_ids"] if i not in self.answers]

    def record(self, entry, prompt, reply):
        """Append one call; return its answers."""
        answers = self.parse(entry["file"], entry["question_ids"], reply.text)
        if entry["question_type"] == "binary":
            parsed = [{"id": i, "forecast": v} for i, v in answers.items()]
        else:
            parsed = [{"id": i, "forecast": None, "quantiles": v} for i, v in answers.items()]
        with self.lock:
            call = {
                "call_id": f"c_{self.n_calls + 1:06d}",
                "model_run_key": self.model_run_key,
                "forecast_variant_key": VARIANT,
                "prompt_file": entry["file"],
                "question_ids": entry["question_ids"],
                "messages": [{"role": "user", "content": prompt}],
                "response": reply.text,
                "parsed": parsed,
                "usage": reply.usage,
                "started": reply.started,
                "finished": reply.finished,
                "attempt": self.attempts.get(entry["file"], 0) + 1,
                "error": reply.error,
            }
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(call, ensure_ascii=False) + "\n")
            self._add(call)
        return answers


def check_out_dir(out, question_set_bytes):
    """Lock DIR for this process and make sure it belongs to this question set and prompt design."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / "run.json", "a+", encoding="utf-8")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise ConfigError(f"another run is using {out}") from None
    wanted = {"question_set_sha256": hashlib.sha256(question_set_bytes).hexdigest(), "forecast_variant_key": VARIANT}
    f.seek(0)
    text = f.read()
    if not text:
        f.write(json.dumps(wanted, indent=2) + "\n")
        f.flush()
    elif json.loads(text) != wanted:
        raise ConfigError(f"{out} holds replies for another question set or prompt design")
    return f


def forecast_set(question_set, model_run, answers):
    """The forecast file of one model; questions without an answer are left out."""
    metadata = model_run.model.models_dev_metadata
    forecasts = []
    for q in question_set["questions"]:
        if q["id"] not in answers:
            continue
        line = {"id": q["id"], "source": q["source"], "forecast": None}
        if q["question_type"] == "binary":
            line["forecast"] = answers[q["id"]]
        else:
            line["quantiles"] = answers[q["id"]]
        forecasts.append({**line, "reasoning": None})
    return {
        "organization": ORGANIZATION,
        "model": metadata.name if metadata else model_run.model_key,
        "model_organization": model_run.lab.name,
        "question_set": question_set["question_set"],
        "forecast_due_date": question_set["forecast_due_date"],
        "leaderboard_eligible": True,
        "model_run_key": model_run.model_run_key,
        "forecast_variant_key": VARIANT,
        "forecasts": forecasts,
    }


def write_forecasts(out, question_set, model_run, answers):
    path = Path(out) / f"{model_run.filename_safe_name}.forecasts.json"
    text = json.dumps(forecast_set(question_set, model_run, answers), indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild the forecast files from saved replies.")
    parser.add_argument("question_set", help="questions_<date>_fbs.json")
    parser.add_argument("replies", help="the runner's --out directory")
    args = parser.parse_args(argv)
    data = Path(args.question_set).read_bytes()
    question_set = json.loads(data)
    try:
        if not (Path(args.replies) / "run.json").is_file():
            raise ConfigError(f"{args.replies} holds no saved replies")
        lock = check_out_dir(args.replies, data)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    prompts, _ = build_prompts(question_set)
    entries = [e for _, _, e in prompts]
    total = sum(len(e["question_ids"]) for e in entries)
    for model_run in MODEL_RUNS:
        path = transcript_path(args.replies, model_run)
        if path.exists():
            answers = Transcript(path, model_run.model_run_key, entries).answers
            written = write_forecasts(args.replies, question_set, model_run, answers)
            print(f"{model_run.model_run_key}: {len(answers)} of {total} questions answered, {written}")
    lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
