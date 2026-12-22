"""forecast-llm on local folders with fake models; no API calls."""

import json
import re

import pytest
from fbsim_live import cli
from fbsim_live.context import JobContext
from fbsim_live.envs import Env
from fbsim_live.jobs import forecast_llm as fl
from fbsim_live.jobs import publish_questions as pq
from fbsim_live.storage import Conflict, LocalStorage

client = pytest.importorskip("fbsim_llm.client")

D = "2027-02-14"
HAIKU, NANO, MINI = ("claude-haiku-4-5-20251001-run-variant-02", "gpt-5.4-nano-2026-03-17-run-variant-01",
                     "gpt-5.4-mini-2026-03-17-run-variant-01")


def question(i, qtype="binary"):
    numeric = {"value_type": "int", "unit": None, "quantile_levels": [0.1, 0.5, 0.9], "lower_bound": 0,
               "upper_bound": None}
    return {"id": f"q_{i}", "source": "micropolis", "question_type": qtype, "question": f"Q {i}?", "horizon": 10,
            "resolution_criteria": "C.", "background": "N/A", "world_id": "w_a" if i < 3 else "w_b",
            "template_id": "t", "condition": None, "numeric": numeric if qtype == "numeric" else None}


@pytest.fixture
def root(tmp_path, monkeypatch):
    qset = {"round": D, "forecast_due_date": D, "question_set": f"questions_{D}_fbs.json",
            "sources": {"micropolis": {"source_intro": "Sim.", "time_unit": "turn"}},
            "world_reports": [{"world_id": w, "source": "micropolis", "text": f"Report {w}."} for w in ("w_a", "w_b")],
            "questions": [question(i) for i in range(5)] + [question(5, "numeric")]}
    LocalStorage(tmp_path / "fbs-public").write(f"rounds/{D}/questions_{D}_fbs.json", json.dumps(qset).encode(), "absent")
    monkeypatch.setattr(client, "load_keys", lambda *a: None)
    monkeypatch.setattr(pq, "utc_today", lambda: D)  # due today: not late
    return tmp_path


def answer(prompt):
    ids = re.findall(r"^(\d+)\. Q ", prompt, re.MULTILINE)
    tag, value = ("PERCENTILES", "p10=1, p50=2, p90=3") if "<<<PERCENTILES>>>" in prompt else ("PROBABILITIES", "0.25")
    return reply(f"<<<{tag}>>>\n" + "\n".join(f"Q{i}: {value}" for i in ids) + "\n<<<END>>>")


def reply(text=None, error=None):
    return client.Reply(text=text, error=error, started="s", finished="f")


def fake_models(monkeypatch, behave=lambda run, prompt: answer(prompt)):
    asked = []

    def ask(run, prompt):
        asked.append((run.model_run_key, prompt))
        return behave(run, prompt)

    monkeypatch.setattr(client, "ask", ask)
    return asked


def run_job(root, *models, extra=()):
    cli.main(["--env", "local", "--local-root", str(root), "forecast-llm", "--round", D, "--models", *models, *extra])


def private(root, path):
    p = root / "fbs-private" / path
    return p.read_text() if p.exists() else None


def manifest(root, key):
    return json.loads(private(root, fl.manifest_path(D, key)))


def test_forecast_sets_and_rerun(root, monkeypatch, capsys):
    asked = fake_models(monkeypatch)
    run_job(root, HAIKU, NANO, MINI)
    assert len(asked) == 9  # 3 prompts per model
    forecast = json.loads(private(root, f"forecasts/{D}/{D}.ForecastBench.{NANO}.json"))
    assert forecast["model_run_key"] == NANO and forecast["model_organization"] == "OpenAI"
    assert forecast["question_set"] == f"questions_{D}_fbs.json" and len(forecast["forecasts"]) == 6
    assert forecast["forecasts"][5]["quantiles"] == [1, 2, 3]
    assert len(list((root / "fbs-private" / "forecasts" / D).iterdir())) == 3  # only forecast sets, for score
    m = manifest(root, NANO)
    assert (m["status"], m["n_answered"], m["n_questions"], m["n_calls"], m["options"]) == ("done", 6, 6, 3, {})
    assert (m["task_count"], m["provider"]) == (2, "openai")  # one task per provider
    assert len(private(root, fl.transcript_path(D, NANO)).splitlines()) == 3
    before = {p: p.read_bytes() for p in (root / "fbs-private").rglob("*") if p.is_file()}
    run_job(root, HAIKU, NANO, MINI)
    assert len(asked) == 9
    assert before == {p: p.read_bytes() for p in (root / "fbs-private").rglob("*") if p.is_file()}
    capsys.readouterr()


def test_failed_calls_are_asked_again_by_a_rerun(root, monkeypatch, capsys):
    fake_models(monkeypatch, lambda run, prompt: reply(error="PermissionDeniedError: no access")
                if run.model_run_key == NANO or "Report w_b" in prompt else answer(prompt))
    with pytest.raises(SystemExit, match="1 of 2 tasks failed|2 of 2 tasks failed"):
        run_job(root, HAIKU, NANO)
    m = manifest(root, HAIKU)
    assert m["status"] == "incomplete" and m["n_answered"] == 3 and "no access" in m["failure"]
    assert len(json.loads(private(root, fl.forecast_set_path(D, HAIKU)))["forecasts"]) == 3
    assert private(root, fl.forecast_set_path(D, NANO)) is None  # no answer at all: no forecast set
    asked = fake_models(monkeypatch)
    run_job(root, HAIKU, NANO)
    assert sorted(k for k, _ in asked) == [HAIKU] * 2 + [NANO] * 3
    assert manifest(root, HAIKU)["status"] == "done" and manifest(root, HAIKU)["failure"] is None
    capsys.readouterr()


def make_ctx(root):
    env = Env(name="local", kind="local", buckets={"private": "fbs-private", "public": "fbs-public"})
    return JobContext(job=fl.JOB, env=env, commit="abc", dirty=False, buckets={
        "private": LocalStorage(root / "fbs-private"), "public": LocalStorage(root / "fbs-public")})


def test_replies_are_saved_during_the_run(root, monkeypatch, capsys):
    """What a killed task leaves in the bucket is enough to resume."""
    from fbsim_llm import runner

    monkeypatch.setattr(fl, "SYNC_S", 0)
    watch, seen = runner.watch, []

    def spy(run, futures, tick):
        for f in futures:
            f.result()
        tick()
        seen.append((private(root, fl.transcript_path(D, HAIKU)), manifest(root, HAIKU)))
        raise MemoryError  # the task dies here

    fake_models(monkeypatch)
    monkeypatch.setattr(runner, "watch", spy)
    runs = client.select_model_runs([HAIKU])
    with pytest.raises(MemoryError):
        fl.forecast_provider(make_ctx(root), D, runs, {}, None)
    text, m = seen[0]
    assert len(text.splitlines()) == 3 and (m["status"], m["n_answered"]) == ("running", 6)
    monkeypatch.setattr(runner, "watch", watch)
    asked = fake_models(monkeypatch)
    assert fl.forecast_provider(make_ctx(root), D, runs, {}, None) == []
    assert asked == [] and manifest(root, HAIKU)["status"] == "done"
    capsys.readouterr()


def test_two_runs_at_once_stop_instead_of_overwriting(root, monkeypatch, capsys):
    other = b'{"another": "run"}\n'

    def meanwhile(run, prompt):
        LocalStorage(root / "fbs-private").write(fl.transcript_path(D, HAIKU), other, "any")
        return answer(prompt)

    fake_models(monkeypatch, meanwhile)
    with pytest.raises(Conflict, match="another forecast-llm"):
        fl.forecast_provider(make_ctx(root), D, client.select_model_runs([HAIKU]), {}, None)
    assert private(root, fl.transcript_path(D, HAIKU)).encode() == other
    capsys.readouterr()


def test_a_failed_copy_does_not_stop_the_run(root, monkeypatch, capsys):
    from fbsim_llm import runner

    monkeypatch.setattr(fl, "SYNC_S", 0)
    fake_models(monkeypatch)
    real, broken = LocalStorage.write, []

    def flaky(self, path, data, expect):
        if broken and path.endswith(".jsonl"):
            broken.clear()
            raise OSError("network")
        real(self, path, data, expect)

    def spy(run, futures, tick):
        for f in futures:
            f.result()
        broken.append(True)
        tick()

    monkeypatch.setattr(LocalStorage, "write", flaky)
    monkeypatch.setattr(runner, "watch", spy)
    assert fl.forecast_provider(make_ctx(root), D, client.select_model_runs([HAIKU]), {}, None) == []
    assert "could not copy the replies: OSError: network" in capsys.readouterr().err
    assert len(private(root, fl.transcript_path(D, HAIKU)).splitlines()) == 3


@pytest.mark.parametrize("error", [OSError, Conflict])  # Conflict: the client retried a write that had arrived
def test_a_copy_whose_response_was_lost_is_not_another_writer(tmp_path, monkeypatch, error):
    storage, local = LocalStorage(tmp_path / "bucket"), tmp_path / "x.jsonl"
    mirror = fl.Mirror(storage, "x.jsonl", local)
    local.write_bytes(b"1\n")
    write = storage.write

    def write_then_fail(path, data, expect):
        write(path, data, expect)
        raise error("response lost")

    with monkeypatch.context() as m:
        m.setattr(storage, "write", write_then_fail)
        if error is Conflict:
            mirror.sync()
        else:
            with pytest.raises(OSError):
                mirror.sync()
    local.write_bytes(b"1\n2\n")
    mirror.sync()
    assert storage.read("x.jsonl")[0] == b"1\n2\n"
    storage.write("x.jsonl", b"other\n", storage.read("x.jsonl")[1])
    local.write_bytes(b"1\n2\n3\n")
    with pytest.raises(Conflict, match="another forecast-llm"):
        mirror.sync()


def test_after_the_due_date_a_person_must_confirm(root, monkeypatch, capsys):
    asked = fake_models(monkeypatch)
    monkeypatch.setattr(pq, "utc_today", lambda: "2027-02-15")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit, match="--late"):
        run_job(root, HAIKU)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    with pytest.raises(SystemExit, match="nothing was run"):
        run_job(root, HAIKU)
    assert not asked and f"due date of round {D}, {D}, has passed" in capsys.readouterr().err
    monkeypatch.setattr("builtins.input", lambda _: "y")
    run_job(root, HAIKU)
    assert manifest(root, HAIKU)["status"] == "done"
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("asked"))
    run_job(root, HAIKU, extra=["--late"])
    assert "has passed" in capsys.readouterr().err  # still warned


def test_a_cloud_task_does_not_ask_about_the_due_date(root, monkeypatch):
    fake_models(monkeypatch)
    monkeypatch.setattr(pq, "utc_today", lambda: "2027-02-15")
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("asked"))
    monkeypatch.setattr(cli, "in_cloud_run", lambda: True)
    monkeypatch.setattr(cli, "check_allowed", lambda env, cloud: None)  # refuses local storage on Cloud Run
    run_job(root, HAIKU)
    assert manifest(root, HAIKU)["status"] == "done"


def test_refusals(root, monkeypatch, capsys):
    fake_models(monkeypatch)
    with pytest.raises(SystemExit, match="no model run 'nope'"):
        run_job(root, "nope")
    with pytest.raises(SystemExit, match="--max-concurrent"):
        run_job(root, HAIKU, extra=["--max-concurrent", "openai=0"])
    dev = {"project": "p", "id_key_secret": "projects/p/secrets/k/versions/1", "service_account": "s", "image_repo": "r",
           "buckets": {"private": "a", "public": "b"}}
    monkeypatch.setenv("FBS_ENVS_JSON", json.dumps({"dev": dev}))
    with pytest.raises(SystemExit, match="--keys-file names a local file"):
        cli.main(["--env", "dev", "--cloud", "forecast-llm", "--round", D, "--models", HAIKU, "--keys-file", "k"])
    run_job(root, HAIKU)
    path = root / "fbs-public" / "rounds" / D / f"questions_{D}_fbs.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="another question set"):
        run_job(root, HAIKU)
    path.unlink()
    with pytest.raises(SystemExit, match="not published"):
        run_job(root, HAIKU)
    capsys.readouterr()


def test_status_shows_forecasts(root, monkeypatch, capsys):
    from fbsim_live.status import print_forecast_status

    assert print_forecast_status(make_ctx(root), D) == [] and capsys.readouterr().out == ""
    fake_models(monkeypatch, lambda run, p: answer(p) if run.model_run_key == HAIKU else reply(error="down"))
    with pytest.raises(SystemExit):
        run_job(root, HAIKU, NANO)
    capsys.readouterr()
    print_forecast_status(make_ctx(root), D)
    out = capsys.readouterr().out
    assert f"{HAIKU}  done: 6/6 questions answered" in out and f"{NANO}  incomplete: 0/6 questions answered" in out
    print_forecast_status(make_ctx(root), D, problems_only=True)
    assert HAIKU not in capsys.readouterr().out
