"""Tests for the model runner, with fake models; no API calls."""

import io
import json
import logging
import re
import threading
import time
from types import SimpleNamespace

import pytest
from utils.llm import model_registry, model_runs

from fbsim_llm import client, replies, runner
from fbsim_llm.client import ConfigError, Reply, ask, load_keys, select_model_runs
from fbsim_llm.replies import Transcript, check_out_dir, transcript_path
from fbsim_llm.runner import Run, watch

LEVELS = [0.1, 0.5, 0.9]
NO_TOOLS, OTHER = "claude-haiku-4-5-20251001-run-variant-02", "gpt-5.4-nano-2026-03-17-run-variant-01"


def question(qid, world, qtype="binary"):
    numeric = {"value_type": "int", "unit": "", "quantile_levels": LEVELS, "lower_bound": 0, "upper_bound": None}
    return {
        "id": qid, "source": "sim", "question_type": qtype, "question": f"Question {qid}?",
        "resolution_criteria": "Criteria.", "background": "N/A", "world_id": world, "horizon": 10,
        "template_id": "t", "condition": None, "numeric": numeric if qtype == "numeric" else None,
    }


@pytest.fixture
def qset():
    worlds = [f"w_{i}" for i in range(6)]
    return {
        "sources": {"sim": {"source_intro": "Sim.", "time_unit": "turn"}},
        "world_reports": [{"world_id": w, "source": "sim", "text": f"Report {w}."} for w in worlds],
        "questions": [question(f"q_{w}_{i}", w) for w in worlds for i in range(3)]
        + [question("q_num", "w_0", "numeric")],
    }


def fake_run(key="m", provider="openai"):
    return SimpleNamespace(model_run_key=key, filename_safe_name=key, provider=SimpleNamespace(key_name=provider))


def reply(text=None, error=None):
    return Reply(text=text, error=error, started="s", finished="f")


def full_reply(prompt, skip=()):
    ids = re.findall(r"^(\d+)\. Question", prompt, re.MULTILINE)
    if "<<<PERCENTILES>>>" in prompt:
        return reply("<<<PERCENTILES>>>\n" + "\n".join(f"Q{i}: p10=1, p50=2, p90=3" for i in ids) + "\n<<<END>>>")
    return reply("<<<PROBABILITIES>>>\n" + "\n".join(f"Q{i}: 0.{i}" for i in ids if i not in skip) + "\n<<<END>>>")


def finish(run):
    out = io.StringIO()
    watch(run, run.start(), out, every=0.05)
    return out.getvalue()


def calls(tmp_path, key="m"):
    return [json.loads(x) for x in (tmp_path / f"{key}.llm-calls.jsonl").read_text().splitlines()]


def test_all_answered_then_nothing_to_send(qset, tmp_path):
    run = Run(qset, [fake_run()], tmp_path, ask=lambda r, p: full_reply(p))
    assert "7/7 prompts done" in finish(run)
    answers = run.transcripts["m"].answers
    assert set(answers) == {q["id"] for q in qset["questions"]}
    assert answers["q_w_0_1"] == 0.2 and answers["q_num"] == [1, 2, 3]
    again = Run(qset, [fake_run()], tmp_path, ask=None)
    assert again.todo == [] and again.transcripts["m"].answers == answers


def test_asks_again_only_for_missing_answers(qset, tmp_path):
    seen = []

    def partial(run, prompt):
        seen.append(prompt)
        return full_reply(prompt, skip=("2",) if "3. Question" in prompt else ())

    qset["questions"] = qset["questions"][:3]
    run = Run(qset, [fake_run()], tmp_path, ask=partial)
    finish(run)
    assert len(seen) == 2 and "1. Question q_w_0_1?" in seen[1] and "2. Question" not in seen[1]
    assert run.transcripts["m"].answers == {"q_w_0_0": 0.1, "q_w_0_2": 0.3, "q_w_0_1": 0.1}
    assert [(c["attempt"], c["question_ids"]) for c in calls(tmp_path)][1] == (2, ["q_w_0_1"])


def test_gives_up_on_useless_replies(qset, tmp_path):
    run = Run(qset, [fake_run()], tmp_path, ask=lambda r, p: reply("I cannot say."))
    finish(run)
    row = run.progress.snapshot()["m"]
    assert (row["incomplete"], row["unanswered"], row["running"], row["left"]) == (7, 19, 0, 0)
    assert len(calls(tmp_path)) == 7 * runner.MAX_ASKS


def test_failed_call_is_kept_and_sent_again_next_time(qset, tmp_path):
    def flaky(run, prompt):
        return reply(error="RuntimeError: down") if "Report w_3" in prompt else full_reply(prompt)

    run = Run(qset, [fake_run()], tmp_path, ask=flaky)
    finish(run)
    assert run.progress.snapshot()["m"]["last_error"] == "RuntimeError: down"
    assert sum(c["error"] is not None for c in calls(tmp_path)) == 1  # not asked again in the same run
    again = Run(qset, [fake_run()], tmp_path, ask=lambda r, p: full_reply(p))
    assert [e["world_id"] for _, e in again.todo] == ["w_3"]
    finish(again)
    assert again.progress.snapshot()["m"]["unanswered"] == 0


def test_cut_last_line_is_dropped(qset, tmp_path):
    finish(Run(qset, [fake_run()], tmp_path, ask=lambda r, p: full_reply(p)))
    path = tmp_path / "m.llm-calls.jsonl"
    path.write_bytes(path.read_bytes()[:-20])
    entries = [e for _, _, e in runner.build_prompts(qset)[0]]
    assert Transcript(path, "m", entries).n_calls == 6
    again = Run(qset, [fake_run()], tmp_path, ask=lambda r, p: full_reply(p))
    assert len(again.todo) == 1
    finish(again)
    assert len(calls(tmp_path)) == 7


def test_replies_with_unicode_line_separators_are_read_back(tmp_path):
    entry = {"file": "w.binary.01.txt", "question_type": "binary", "question_ids": ["a"]}
    text = "one\u2028two\u2029three\x85four\n<<<PROBABILITIES>>>\nQ1: 0.4\n<<<END>>>"
    Transcript(tmp_path / "t.jsonl", "m", [entry]).record(entry, "prompt", reply(text))
    again = Transcript(tmp_path / "t.jsonl", "m", [entry])
    assert (again.n_calls, again.answers) == (1, {"a": 0.4})


def test_limit_is_per_provider_and_shared_by_its_models(qset, tmp_path):
    lock, now, most = threading.Lock(), {}, {}

    def slow(run, prompt):
        name = run.provider.key_name
        with lock:
            now[name] = now.get(name, 0) + 1
            most[name] = max(most.get(name, 0), now[name])
        time.sleep(0.05)
        with lock:
            now[name] -= 1
        return full_reply(prompt)

    runs = [fake_run("a1", "anthropic"), fake_run("a2", "anthropic"), fake_run("o", "openai")]
    finish(Run(qset, runs, tmp_path, {"anthropic": 2, "openai": 3}, ask=slow))
    assert most == {"anthropic": 2, "openai": 3}


def test_stop_sends_nothing_more(qset, tmp_path):
    def stopping(r, prompt):
        run.stop.set()
        return full_reply(prompt)

    run = Run(qset, [fake_run()], tmp_path, {"openai": 1}, ask=stopping)
    finish(run)
    assert len(calls(tmp_path)) == 1


def test_our_own_errors_are_raised(qset, tmp_path):
    with pytest.raises(ZeroDivisionError):
        finish(Run(qset, [fake_run()], tmp_path, ask=lambda r, p: 1 / 0))


def test_out_dir_belongs_to_one_question_set_and_process(tmp_path):
    lock = check_out_dir(tmp_path, b"a")
    with pytest.raises(ConfigError, match="another run"):
        check_out_dir(tmp_path, b"a")
    lock.close()
    check_out_dir(tmp_path, b"a").close()
    with pytest.raises(ConfigError, match="another question set"):
        check_out_dir(tmp_path, b"b")


def test_ask_returns_errors():
    def fail(prompt):
        raise RuntimeError("stop_reason='max_tokens'")

    assert ask(SimpleNamespace(get_response=lambda p: p.upper()), "hi").text == "HI"
    failed = ask(SimpleNamespace(get_response=fail), "hi")
    assert failed.text is None and failed.error == "RuntimeError: stop_reason='max_tokens'"


def test_select_model_runs():
    slug = model_runs.MODEL_RUNS_BY_KEY[NO_TOOLS].slug
    assert [r.model_run_key for r in select_model_runs([NO_TOOLS, slug, OTHER])] == [NO_TOOLS, OTHER]
    web = next(r for r in model_runs.ACTIVE_MODEL_RUNS if r.options.get("tools")).model_run_key
    retired = next(r for r in model_runs.MODEL_RUNS if not r.model.active).model_run_key
    for name, message in ((web, "web search"), (retired, "retired"), ("nope", "no model run")):
        with pytest.raises(ConfigError, match=message):
            select_model_runs([name])
    assert select_model_runs([web], allow_tools=True)


def test_every_active_provider_has_a_key_name_and_a_limit():
    names = {r.provider.key_name for r in model_runs.ACTIVE_MODEL_RUNS}
    assert names <= set(client.KEY_NAMES) and set(client.KEY_NAMES) == set(runner.MAX_CONCURRENT)


@pytest.fixture
def configured(monkeypatch):
    got = {}
    monkeypatch.setattr(model_registry, "configure_api_keys", lambda **keys: got.update(keys))
    return got


def test_keys_file_is_the_only_source_when_given(tmp_path, monkeypatch, configured):
    monkeypatch.setenv("OPENAI_API_KEY", "from-environment")
    monkeypatch.setattr(client, "get_secret", lambda name: pytest.fail("read Secret Manager"))
    runs = select_model_runs([NO_TOOLS, OTHER])
    path = tmp_path / "keys.env"
    path.write_text("export ANTHROPIC_API_KEY=a\n")
    with pytest.raises(ConfigError, match="does not set OPENAI_API_KEY"):
        load_keys(runs, path)
    path.write_text("export ANTHROPIC_API_KEY=a\nOPENAI_API_KEY=o\n")
    load_keys(runs, path)
    assert configured == {"anthropic": "a", "openai": "o"}


def test_secrets_are_read_only_for_the_models_used(monkeypatch, configured):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    runs = select_model_runs([NO_TOOLS])
    with pytest.raises(ConfigError, match="project"):
        load_keys(runs)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    monkeypatch.setattr(client, "get_secret", {"API_KEY_ANTHROPIC": "k\n"}.__getitem__)
    load_keys(runs)
    assert configured == {"anthropic": "k"}


def test_retries_are_logged(tmp_path, monkeypatch):
    from utils.llm import utils as fri

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", list(root.handlers))
    monkeypatch.setattr(root, "level", root.level)
    monkeypatch.setattr(fri.time, "sleep", lambda seconds: None)
    runner.log_to(tmp_path / "run.log")
    outcomes = iter([fri.TransientProviderError("busy"), "ok"])

    def call():
        result = next(outcomes)
        if isinstance(result, Exception):
            raise result
        return result

    assert fri.get_response_with_retry(call, 30, "Failed.") == "ok"
    assert "TransientProviderError: busy" in (tmp_path / "run.log").read_text()


def test_forecast_files_are_rebuilt_from_the_replies(qset, tmp_path, capsys):
    qset.update(question_set="questions_2027-01-01_fbs.json", forecast_due_date="2027-01-01")
    source = tmp_path / "questions.json"
    source.write_text(json.dumps(qset))
    out = tmp_path / "out"
    check_out_dir(out, source.read_bytes()).close()
    model_run = select_model_runs([NO_TOOLS])[0]
    finish(Run(qset, [model_run], out, ask=lambda r, p: full_reply(p, skip=("3",))))
    path = transcript_path(out, model_run)
    saved = [{**json.loads(x), "parsed": []} for x in path.read_text().splitlines()]  # as an older parser left them
    path.write_text("".join(json.dumps(c) + "\n" for c in saved))
    assert replies.main([str(source), str(out)]) == 0
    assert "19 of 19 questions answered" in capsys.readouterr().out
    result = json.loads((out / f"{model_run.filename_safe_name}.forecasts.json").read_text())
    assert (result["model"], result["model_organization"]) == (model_run.model.models_dev_metadata.name, "Anthropic")
    assert result["question_set"] == "questions_2027-01-01_fbs.json"
    lines = {f["id"]: f for f in result["forecasts"]}
    assert lines["q_w_0_1"] == {"id": "q_w_0_1", "source": "sim", "forecast": 0.2, "reasoning": None}
    assert lines["q_num"] == {"id": "q_num", "source": "sim", "forecast": None, "quantiles": [1, 2, 3],
                              "reasoning": None}
    assert replies.main([str(source), str(tmp_path / "nothing")]) == 2
