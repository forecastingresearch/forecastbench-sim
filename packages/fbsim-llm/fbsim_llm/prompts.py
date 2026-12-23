"""Turn a ForecastBench-Sim question set into LLM prompts, and parse the answers.

Standard library only, so it also runs as a standalone script:

    python prompts.py QUESTION_SET.json --out DIR [--per-prompt N] [--overwrite]

Each prompt covers questions about one world report and of one type (binary or numeric). DIR gets one
`<world_id>.<type>.<NN>.txt` per prompt and an `index.jsonl` line per prompt, whose `question_ids` list the
questions in prompt order: the answer line `Qn` belongs to the n-th id. `parse_reply(reply, index_line)` reads a
model's answer block back into {question_id: probability} or {question_id: [quantiles]}.
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

VARIANT = "fbs-batch50-v1"  # names the prompt design in forecast files and transcripts
DEFAULT_PER_PROMPT = {"binary": 50, "numeric": 20}
TAGS = {"binary": "PROBABILITIES", "numeric": "PERCENTILES"}

PERSONA = "You are an expert superforecaster, familiar with the work of Tetlock and others."
TASK = {
    "binary": (
        "Make a prediction of the probability that each question below resolves YES. You MUST give a probability "
        "between 0 and 1 for every question UNDER ALL CIRCUMSTANCES. If for some reason you can't answer, pick the "
        "base rate, but return a number between 0 and 1."
    ),
    "numeric": (
        "Forecast the value each question below asks for, as percentiles of your forecast distribution. You MUST "
        "give percentiles for every question UNDER ALL CIRCUMSTANCES. If for some reason you can't answer, give "
        "reasonable estimates, but always return numbers."
    ),
}
PROVENANCE = (
    "The questions are about a computer simulation, not the real world. The simulation is random. From the current "
    "{unit} it is run forward many times, each run with different random draws, and every question is resolved "
    "separately in each run. "
)
ONE_RUN = {
    "binary": "Give your probability that the question resolves Yes in one such run, picked at random.",
    "numeric": "Give percentiles of the value in one such run, picked at random.",
}
SCORING = {
    "binary": (
        "Forecasts are scored with a proper scoring rule: probabilities that match your true uncertainty score best, "
        "and overconfidence in either direction scores worse."
    ),
    "numeric": (
        "Forecasts are scored with a proper scoring rule for quantiles: percentiles that are too narrow and "
        "percentiles that are too wide both score worse than percentiles that match your true uncertainty."
    ),
}


# ---------------------------------------------------------------- building prompts


def build_prompts(question_set, per_prompt=None):
    """Return (prompts, n_skipped): prompts are (file name, text, index line), in a fixed order."""
    reports = {r["world_id"]: r for r in question_set["world_reports"]}
    groups = defaultdict(list)
    skipped = 0
    for q in question_set["questions"]:
        if q.get("condition") is not None:
            skipped += 1
            continue
        groups[q["world_id"], q["question_type"], tuple(levels(q))].append(q)
    prompts = []
    numbers = Counter()
    for (world_id, qtype, _), questions in sorted(groups.items()):
        report = reports[world_id]
        source = question_set["sources"][report["source"]]
        cap = per_prompt or DEFAULT_PER_PROMPT[qtype]
        for chunk in split_evenly(sorted(questions, key=order_key), cap):
            numbers[world_id, qtype] += 1
            name = f"{world_id}.{qtype}.{numbers[world_id, qtype]:02d}.txt"
            entry = {
                "file": name,
                "world_id": world_id,
                "source": report["source"],
                "question_type": qtype,
                "question_ids": [q["id"] for q in chunk],
            }
            if qtype == "numeric":
                entry["quantile_levels"] = levels(chunk[0])
            prompts.append((name, prompt_text(source, report, qtype, chunk), entry))
    return prompts, skipped


def subset_prompt(question_set, entry, question_ids):
    """Return (text, index line) of a prompt that asks only some of an entry's questions."""
    wanted = set(question_ids)
    by_id = {q["id"]: q for q in question_set["questions"] if q["id"] in wanted}
    ids = [i for i in entry["question_ids"] if i in wanted]
    report = next(r for r in question_set["world_reports"] if r["world_id"] == entry["world_id"])
    source = question_set["sources"][entry["source"]]
    text = prompt_text(source, report, entry["question_type"], [by_id[i] for i in ids])
    return text, {**entry, "question_ids": ids}


def levels(question):
    return question["numeric"]["quantile_levels"] if question["numeric"] else []


def order_key(q):
    """Binary: horizon, then id. Numeric: template, then horizon, then id."""
    if q["question_type"] == "binary":
        return (q["horizon"], q["id"])
    return (q["template_id"], q["horizon"], q["id"])


def split_evenly(items, cap):
    """Cut items into ceil(len/cap) consecutive chunks whose sizes differ by at most one."""
    n = math.ceil(len(items) / cap)
    base, extra = divmod(len(items), n)
    chunks, start = [], 0
    for i in range(n):
        stop = start + base + (i < extra)
        chunks.append(items[start:stop])
        start = stop
    return chunks


def prompt_text(source, report, qtype, questions):
    intro = [
        f"{PERSONA} {TASK[qtype]}",
        PROVENANCE.format(unit=source["time_unit"]) + ONE_RUN[qtype],
        source["source_intro"],
        SCORING[qtype],
    ]
    listed = "\n\n".join(question_text(i, q) for i, q in enumerate(questions, 1))
    parts = intro + ["## World report\n" + report["text"].strip(), "## Questions\n" + listed]
    parts.append(binary_instructions(len(questions)) if qtype == "binary" else numeric_instructions(questions))
    return "\n\n".join(parts) + "\n"


def question_text(n, q):
    lines = [f"{n}. {q['question']}", f"   Resolution criteria: {q['resolution_criteria']}"]
    if q.get("background") and q["background"] != "N/A":
        lines.append(f"   Background: {q['background']}")
    if q["numeric"]:
        lines.append(f"   {answer_format(q['numeric'])}")
    return "\n".join(lines)


def answer_format(numeric):
    """E.g. 'Answer in cities (whole number, at least 0).'"""
    details = ["whole number" if numeric["value_type"] == "int" else "number"]
    lo, hi = numeric.get("lower_bound"), numeric.get("upper_bound")
    if lo is not None and hi is not None:
        details.append(f"from {number(lo)} to {number(hi)}")
    elif lo is not None:
        details.append(f"at least {number(lo)}")
    elif hi is not None:
        details.append(f"at most {number(hi)}")
    if numeric.get("unit"):
        return f"Answer in {numeric['unit']} ({', '.join(details)})."
    return f"Answer as a {', '.join(details)}."


def number(x):
    return str(int(x)) if float(x).is_integer() else str(x)


def plural(n):
    return f"{n} question" if n == 1 else f"{n} questions"


def binary_instructions(n):
    return f"""Avoid responding with exactly 0 or 1, unless you are ABSOLUTELY SURE that the event is impossible or certain.

You may reason first, but you MUST end your response with your probabilities in this exact format:
<<<PROBABILITIES>>>
Q1: 0.65
Q2: 0.03
<<<END>>>

Provide one such line for each of the {plural(n)}, in order, replacing the example values with your probability that the question resolves YES, as a decimal between 0 and 1."""


def quantile_name(level):
    return f"p{level * 100:g}"


def numeric_instructions(questions):
    names = [quantile_name(x) for x in levels(questions[0])]
    examples = "\n".join(
        f"Q{k}: " + ", ".join(f"{name}={scale * (i + 1)}" for i, name in enumerate(names))
        for k, scale in ((1, 5), (2, 100))
    )
    meaning = "A value pN=x means you estimate an N% chance that the value is at or below x."
    whole = all(q["numeric"]["value_type"] == "int" for q in questions)
    order = f"In every line the values must be non-decreasing: {' ≤ '.join(names)}."
    if whole:
        order += " Every value must be a whole number."
    return f"""You may reason first, but you MUST end your response with your percentiles in this exact format:
<<<PERCENTILES>>>
{examples}
<<<END>>>

Provide one such line for each of the {plural(len(questions))}, in order, replacing the example values with your actual percentile estimates. {meaning} {order}"""


# ---------------------------------------------------------------- parsing replies

# Harmless variations are accepted (bold, bullets, "p10: 5"). A number that is not plainly one value, such as "1/3",
# "1 in 20", "0.6-0.7", "1 000" or "45k", is rejected: a missing answer can be asked again, a misread one goes
# unnoticed.
LINE = re.compile(r"\s*(?:[-•]\s*)?Q(\d+)\s*[:.=]\s*(.*)", re.IGNORECASE)
NOT_ONE_VALUE = (
    r"(?![\w/]|[.,]\d|\s*[-–—]\s*\.?\d|\s+\.?\d|\s*(?:to|or|k|thousand|million|billion|out\s+of|in\s+\d+)\b)"
)
PROBABILITY = re.compile(r"[~≈]?\s*((?:\d+(?:\.\d+)?|\.\d+)(?:e-?\d+)?)(?:\s*(%)|" + NOT_ONE_VALUE + ")", re.IGNORECASE)
QUANTILE = re.compile(
    r"(?<![A-Za-z])(p[\d.]*\d)\s*[=:]\s*[~≈]?\s*"
    r"(-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?)(?!\s*%)" + NOT_ONE_VALUE,
    re.IGNORECASE,
)


def parse_reply(reply, entry):
    """Read the last answer block that holds answers; missing or invalid answers are left out."""
    tag = f"<<<{TAGS[entry['question_type']]}>>>"
    for block in reversed(reply.split(tag)[1:]):
        answers = parse_block(block.split("<<<END>>>")[0], entry)
        if answers:
            return answers
    return {}


def parse_block(block, entry):
    ids = entry["question_ids"]
    answers = {}
    for line in re.sub(r"[*`]", "", block).splitlines():
        m = LINE.match(line)
        if not m or not 1 <= int(m[1]) <= len(ids):
            continue
        if entry["question_type"] == "binary":
            value = parse_probability(m[2])
        else:
            value = parse_quantiles(m[2], entry["quantile_levels"])
        if value is not None:
            answers[ids[int(m[1]) - 1]] = value
    return answers


def parse_probability(text):
    m = PROBABILITY.match(text)
    if not m:
        return None
    value = float(m[1]) / (100 if m[2] else 1)
    return value if 0 <= value <= 1 else None


def parse_quantiles(text, quantile_levels):
    found = {name.lower(): float(value.replace(",", "")) for name, value in QUANTILE.findall(text)}
    names = [quantile_name(x) for x in quantile_levels]
    if any(name not in found for name in names):
        return None
    values = [found[name] for name in names]
    return values if all(a <= b for a, b in zip(values, values[1:])) else None


# ---------------------------------------------------------------- command line


def write_prompts(prompts, out, overwrite=False):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise SystemExit(f"{out} is not empty; pass --overwrite to replace its prompts")
        for old in [*out.glob("*.txt"), out / "index.jsonl"]:
            old.unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    files = [(name, text) for name, text, _ in prompts]
    files.append(("index.jsonl", "".join(json.dumps(entry) + "\n" for _, _, entry in prompts)))
    for name, text in files:
        with open(out / name, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)


def summary(prompts, skipped):
    counts = Counter((e["source"], e["question_type"]) for _, _, e in prompts)
    questions = Counter()
    for _, _, e in prompts:
        questions[e["source"], e["question_type"]] += len(e["question_ids"])
    lines = [f"{s} {t}: {n} prompts, {questions[s, t]} questions" for (s, t), n in sorted(counts.items())]
    if prompts:
        name, text, _ = max(prompts, key=lambda p: len(p[1]))
        lines.append(f"largest prompt: {name} ({len(text)} characters)")
    lines.append(f"skipped {skipped} conditional questions (not supported yet)")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build LLM prompts from a ForecastBench-Sim question set.")
    parser.add_argument("question_set", help="questions_<date>_fbs.json")
    parser.add_argument("--out", required=True, help="output directory, which must be empty")
    parser.add_argument(
        "--per-prompt", type=int, help="most questions per prompt (default 50 binary, 20 numeric)"
    )
    parser.add_argument("--overwrite", action="store_true", help="replace the prompts in a non-empty --out")
    args = parser.parse_args(argv)
    if args.per_prompt is not None and args.per_prompt < 1:
        parser.error("--per-prompt must be at least 1")
    question_set = json.loads(Path(args.question_set).read_text(encoding="utf-8"))
    prompts, skipped = build_prompts(question_set, args.per_prompt)
    write_prompts(prompts, args.out, args.overwrite)
    print(summary(prompts, skipped))
    print(f"wrote {len(prompts)} prompts and index.jsonl to {args.out}")


if __name__ == "__main__":
    main()
