"""Tests for the prompt builder and the answer parser."""

import ast
import json
import subprocess
import sys

import pytest

from fbsim_llm import prompts
from fbsim_llm.prompts import build_prompts, parse_reply, split_evenly, write_prompts

LEVELS = [0.1, 0.25, 0.5, 0.75, 0.9]


def question(qid, world, qtype, horizon, template="t.A", condition=None, levels=LEVELS):
    numeric = None
    if qtype == "numeric":
        numeric = {"value_type": "int", "unit": "cities", "quantile_levels": levels, "lower_bound": 0,
                   "upper_bound": None}
    return {
        "id": qid, "group_id": "g_" + qid, "source": "sim", "question_type": qtype,
        "question": f"Question {qid}?", "resolution_criteria": f"Criteria {qid}.", "background": "N/A",
        "world_id": world, "snapshot_turn": 10, "horizon": horizon, "resolution_turn": 10 + horizon,
        "template_id": template, "condition": condition, "numeric": numeric,
    }


def question_set(questions):
    return {
        "round": "2027-01-01",
        "sources": {"sim": {"source_intro": "Sim is a test simulator.", "time_unit": "turn"}},
        "world_reports": [
            {"world_id": w, "source": "sim", "snapshot_turn": 10, "text": f"Report of {w}."} for w in ("w_a", "w_b")
        ],
        "questions": questions,
    }


@pytest.fixture
def qset():
    qs = [question(f"q_b{i:02d}", "w_a", "binary", horizon=(i % 3 + 1) * 10) for i in range(12)]
    qs += [question(f"q_n{i:02d}", "w_a", "numeric", horizon=(i % 2 + 1) * 10, template=f"t.N{i % 3}")
           for i in range(6)]
    qs += [question("q_c00", "w_b", "binary", 10)]
    qs += [question("q_x00", "w_b", "binary", 10, condition={"type": "natural"})]
    return question_set(qs)


def test_split_evenly():
    sizes = [len(c) for c in split_evenly(list(range(20)), 12)]
    assert sizes == [10, 10]
    assert [len(c) for c in split_evenly(list(range(11)), 5)] == [4, 4, 3]
    assert [len(c) for c in split_evenly(list(range(3)), 50)] == [3]


def test_grouping_and_split(qset):
    built, skipped = build_prompts(qset, per_prompt=5)
    entries = [e for _, _, e in built]
    assert [e["file"] for e in entries] == [
        "w_a.binary.01.txt", "w_a.binary.02.txt", "w_a.binary.03.txt",
        "w_a.numeric.01.txt", "w_a.numeric.02.txt", "w_b.binary.01.txt",
    ]
    assert [len(e["question_ids"]) for e in entries] == [4, 4, 4, 3, 3, 1]
    assert skipped == 1
    for _, text, e in built:
        assert all(q.startswith("q_" + e["question_type"][0]) or q == "q_c00" for q in e["question_ids"])
    assert entries[3]["quantile_levels"] == LEVELS and "quantile_levels" not in entries[0]


def test_default_caps():
    qs = [question(f"q_b{i:03d}", "w_a", "binary", 10) for i in range(51)]
    qs += [question(f"q_n{i:03d}", "w_a", "numeric", 10) for i in range(21)]
    built, _ = build_prompts(question_set(qs))
    assert [len(e["question_ids"]) for _, _, e in built] == [26, 25, 11, 10]


def test_ordering(qset):
    built, _ = build_prompts(qset, per_prompt=100)
    binary, numeric = built[0][2], built[1][2]
    by_id = {q["id"]: q for q in qset["questions"]}
    assert [by_id[i]["horizon"] for i in binary["question_ids"]] == sorted(
        by_id[i]["horizon"] for i in binary["question_ids"])
    keys = [(by_id[i]["template_id"], by_id[i]["horizon"], i) for i in numeric["question_ids"]]
    assert keys == sorted(keys)
    assert binary["question_ids"][:4] == ["q_b00", "q_b03", "q_b06", "q_b09"]


def test_prompt_layout(qset):
    built, _ = build_prompts(qset, per_prompt=100)
    text = built[0][1]
    assert text.startswith("You are an expert superforecaster, familiar with the work of Tetlock and others.")
    assert text.index("Sim is a test simulator.") < text.index("## World report\nReport of w_a.")
    assert text.index("## World report") < text.index("## Questions\n1. Question q_b00?\n   Resolution criteria:")
    assert "Background" not in text and "proper scoring rule" in text and "Brier" not in text
    assert "resolves Yes in one such run, picked at random." in text
    assert text.rstrip().endswith("as a decimal between 0 and 1.")
    assert "<<<PROBABILITIES>>>\nQ1: 0.65\nQ2: 0.03\n<<<END>>>" in text


def test_numeric_block_uses_levels():
    qs = [question("q_n1", "w_a", "numeric", 10, levels=[0.05, 0.5, 0.95])]
    built, _ = build_prompts(question_set(qs))
    text = built[0][1]
    assert "Q1: p5=5, p50=10, p95=15" in text and "p10" not in text
    assert "Answer in cities (whole number, at least 0)." in text
    assert "p5 ≤ p50 ≤ p95" in text
    assert built[0][2]["quantile_levels"] == [0.05, 0.5, 0.95]


def test_conditional_skipped(qset):
    built, skipped = build_prompts(qset)
    assert skipped == 1
    assert all("q_x00" not in e["question_ids"] for _, _, e in built)


def test_deterministic(qset, tmp_path):
    shuffled = dict(qset, questions=list(reversed(qset["questions"])))
    write_prompts(build_prompts(qset)[0], tmp_path / "a")
    write_prompts(build_prompts(shuffled)[0], tmp_path / "b")
    files = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert files == sorted(p.name for p in (tmp_path / "b").iterdir())
    for name in files:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_overwrite(qset, tmp_path):
    out = tmp_path / "out"
    write_prompts(build_prompts(qset, per_prompt=5)[0], out)
    with pytest.raises(SystemExit):
        write_prompts(build_prompts(qset)[0], out)
    write_prompts(build_prompts(qset)[0], out, overwrite=True)
    assert len(list(out.glob("*.txt"))) == 3


def test_parse_binary():
    entry = {"question_type": "binary", "question_ids": ["a", "b", "c", "d"]}
    reply = "Thinking.\n<<<PROBABILITIES>>>\nQ1: 0.65\nQ2: 65%\nQ3: 1.5\nQ9: 0.2\n<<<END>>>"
    assert parse_reply(reply, entry) == {"a": 0.65, "b": 0.65}
    assert parse_reply("no block\nQ1: 0.5", entry) == {}
    assert parse_reply("<<<PROBABILITIES>>>\nQ1: maybe\nQ4: -0.1\nQ2: 0\n<<<END>>>", entry) == {"b": 0.0}


def test_parse_last_block_wins():
    entry = {"question_type": "binary", "question_ids": ["a", "b"]}
    reply = ("Format:\n<<<PROBABILITIES>>>\nQ1: 0.65\nQ2: 0.03\n<<<END>>>\nNow my answer:\n"
             "<<<PROBABILITIES>>>\nQ2: 0.4\nQ1: 0.1\n<<<END>>>")
    assert parse_reply(reply, entry) == {"a": 0.1, "b": 0.4}


def test_parse_numeric():
    entry = {"question_type": "numeric", "question_ids": ["a", "b", "c", "d"], "quantile_levels": LEVELS}
    reply = ("<<<PERCENTILES>>>\n"
             "Q1: p10=5, p25=10, p50=15, p75=20, p90=25\n"
             "Q2: p10=81,000, p25=90,500, p50=98000, p75=104000, p90=112000\n"
             "Q3: p10=5, p25=4, p50=15, p75=20, p90=25\n"
             "Q4: p10=5, p25=10, p50=15\n"
             "<<<END>>>")
    assert parse_reply(reply, entry) == {"a": [5, 10, 15, 20, 25], "b": [81000, 90500, 98000, 104000, 112000]}
    assert parse_reply(reply.replace("PERCENTILES", "PROBABILITIES"), entry) == {}


def test_round_trip(qset, tmp_path):
    built, _ = build_prompts(qset, per_prompt=5)
    write_prompts(built, tmp_path)
    found = {}
    for line in (tmp_path / "index.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry["question_type"] == "binary":
            body = [f"Q{n}: 0.{n}" for n in range(1, len(entry["question_ids"]) + 1)]
            reply = "\n".join(["Reasoning.", "<<<PROBABILITIES>>>", *body, "<<<END>>>"])
        else:
            body = [f"Q{n}: p10={n}, p25={n + 1}, p50={n + 2}, p75={n + 3}, p90={n + 4}"
                    for n in range(1, len(entry["question_ids"]) + 1)]
            reply = "\n".join(["<<<PERCENTILES>>>", *body, "<<<END>>>"])
        found.update(parse_reply(reply, entry))
    wanted = {q["id"] for q in qset["questions"] if q["condition"] is None}
    assert set(found) == wanted
    assert found["q_b00"] == 0.1


def test_standalone_script_uses_stdlib_only(qset, tmp_path):
    tree = ast.parse(open(prompts.__file__).read())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imported <= sys.stdlib_module_names
    path = tmp_path / "qset.json"
    path.write_text(json.dumps(qset))
    run = subprocess.run([sys.executable, "-I", prompts.__file__, str(path), "--out", str(tmp_path / "out")],
                         capture_output=True, text=True, check=True)
    assert "sim binary: 2 prompts, 13 questions" in run.stdout
    assert "skipped 1 conditional" in run.stdout


BINARY = {"question_type": "binary", "question_ids": ["a"]}
NUMERIC = {"question_type": "numeric", "question_ids": ["a"], "quantile_levels": [0.1, 0.5, 0.9]}


@pytest.mark.parametrize("line, value", [
    ("Q1: 0.65", 0.65), ("**Q1**: 0.65", 0.65), ("**Q1:** **0.65**", 0.65), ("- Q1: 0.65", 0.65), ("`Q1: .65`", 0.65),
    ("Q1. 0.65", 0.65), ("Q1 = 0.65", 0.65), ("Q1: 65%", 0.65), ("Q1: 65 %", 0.65), ("Q1: ~0.65", 0.65),
    ("Q1: 0.65.", 0.65), ("Q1: 0.65 (likely)", 0.65), ("Q1: 0.65 - likely", 0.65), ("Q1: 1e-3", 0.001), ("Q1: 1", 1),
    ("Q1: 1 in 20", None), ("Q1: 1 out of 20", None), ("Q1: 0.3 0.7", None), ("Q1: 0.3 in my view", 0.3),
    ("Q1: 1/3", None), ("Q1: 0.6-0.7", None), ("Q1: 0.6 – 0.7", None), ("Q1: 0.6 to 0.7", None), ("Q1: 0,65", None),
    ("Q1: <0.01", None), ("Q1: 1.5", None), ("Q1: 65", None), ("Q1: -0.1", None), ("Q1: N/A", None), ("Q2: 0.5", None),
])
def test_binary_answer_styles(line, value):
    answers = parse_reply(f"<<<PROBABILITIES>>>\n{line}\n<<<END>>>", BINARY)
    assert answers == ({} if value is None else {"a": pytest.approx(value)})


@pytest.mark.parametrize("text, values", [
    ("p10=1, p50=2, p90=3", [1, 2, 3]), ("p10=1,p50=2,p90=3", [1, 2, 3]), ("p10=1 p50=2 p90=3", [1, 2, 3]),
    ("P10 = 1; P50 = 2; P90 = 3", [1, 2, 3]), ("p10: 1, p50: 2, p90: 3", [1, 2, 3]),
    ("p10=**1**, p50=2, p90=3.", [1, 2, 3]), ("p10=1,000, p50=2,000.5, p90=30000", [1000, 2000.5, 30000]),
    ("p10=1.2e5, p50=1.3e5, p90=1.4e+5", [120000, 130000, 140000]), ("p10=-5, p50=.5, p90=~3", [-5, 0.5, 3]),
    ("p10=1 000, p50=2 000, p90=3 000", None), ("p10=5 p50=6 p90=7", [5, 6, 7]),
    ("p10=45k, p50=50k, p90=60k", None), ("p10=1.2 million, p50=1.3 million, p90=1.4 million", None),
    ("p10=1-2, p50=3, p90=4", None), ("p10=1, p50=2", None), ("p10=3, p50=2, p90=4", None), ("p10=1,5, p50=2, p90=3", None),
])
def test_numeric_answer_styles(text, values):
    answers = parse_reply(f"<<<PERCENTILES>>>\nQ1: {text}\n<<<END>>>", NUMERIC)
    assert answers == ({} if values is None else {"a": values})


def test_block_choice():
    block = "<<<PROBABILITIES>>>\nQ1: {}\n<<<END>>>\n"
    assert parse_reply(block.format(0.1) + block.format(0.2), BINARY) == {"a": 0.2}
    assert parse_reply("<<<PROBABILITIES>>>\nQ1: 0.3", BINARY) == {"a": 0.3}  # no end marker
    assert parse_reply(block.format(0.4) + "I used the <<<PROBABILITIES>>> format.", BINARY) == {"a": 0.4}
    assert parse_reply("Q1: 0.5", BINARY) == {}
