"""Environments, runners and the fbs CLI."""

import json
from typing import ClassVar

import pytest
from fbsim_live import cli, context
from fbsim_live.envs import Env, EnvError, check_allowed, load_env_config
from fbsim_live.registry import Job, load_jobs
from fbsim_live.runners import cloud_request, run_here

D = "2027-02-14"
DEV = Env(name="dev", kind="gcp", buckets={"private": "p", "public": "q"}, project="proj", region="us-central1",
          id_key_secret="s", service_account="sa", image_repo="repo")
CONFIG = {
    "schema_version": 1, "round": D, "forecast_due_date": D, "seed": 1,
    "defaults": {"micropolis": {"snapshot_turn": 1200, "horizons": [144], "n_continuations": 10, "templates": "all",
                                "interventions": [], "report": {}}},
    "quality_filter": {"micropolis": {"max_failed_continuations_share": 0.02}},
    "worlds": [{"simulator": "micropolis", "role": "primary", "city": "kobe", "disasters": True, "game_level": 1,
                "trunk_seed": 7_000_007}],
    "selection": {"n_questions": {"micropolis": {"binary": 10, "numeric": 2}}, "exclude": {"q_le": 0.0, "q_ge": 1.0},
                  "conditional": {"natural": 0, "interventional": 0}},
}


def test_envs(tmp_path):
    none = tmp_path / "none.toml"
    local = load_env_config("local", private=none)
    assert local.is_local and local.buckets == {"private": "fbs-private", "public": "fbs-public"}
    with pytest.raises(EnvError, match="not set up yet"):  # the committed file holds no real dev values
        load_env_config("dev", private=none)
    with pytest.raises(EnvError, match="unknown environment"):
        load_env_config("staging", private=none)


def test_private_envs_file_overrides(tmp_path, monkeypatch):
    private = tmp_path / "envs.toml"
    private.write_text('[dev]\nproject = "p"\nbuckets = { private = "a", public = "b" }\n'
                       'id_key_secret = "projects/p/secrets/k/versions/1"\nservice_account = "sa"\nimage_repo = "r"\n')
    dev = load_env_config("dev", private=private)
    assert (dev.kind, dev.project, dev.region, dev.buckets["private"]) == ("gcp", "p", "us-central1", "a")
    monkeypatch.setenv("FBS_ENVS_FILE", str(private))
    assert load_env_config("dev").project == "p"
    with pytest.raises(EnvError, match="not set up yet"):
        load_env_config("prod")


@pytest.mark.parametrize("env, cloud, ok", [
    ("local", False, True), ("local", True, False),
    ("dev", False, True), ("dev", True, True),
    ("prod", False, True), ("prod", True, True),
])
def test_where_each_env_may_run(env, cloud, ok):
    e = Env(name=env, kind="local" if env == "local" else "gcp", buckets={})
    if ok:
        check_allowed(e, cloud)
    else:
        with pytest.raises(EnvError):
            check_allowed(e, cloud)


def test_cloud_request_is_the_local_command_line():
    job = load_jobs()["list-worlds"]
    req = cloud_request(job, DEV, ["--round", D], 1)
    assert req == {"name": "projects/proj/locations/us-central1/jobs/fbs-dev-list-worlds",
                   "overrides": {"containerOverrides": [{"args": ["--env", "dev", "list-worlds", "--round", D]}],
                                 "taskCount": 1}}


def test_cli_dry_run_submit(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_env_config", lambda name: DEV)
    monkeypatch.setattr(cli.admin, "deployed_image", lambda job, env: None)
    cli.main(["--env", "dev", "--cloud", "--dry-run", "list-worlds", "--round", D])
    out = json.loads(capsys.readouterr().out)
    assert out["overrides"]["containerOverrides"][0]["args"] == ["--env", "dev", "list-worlds", "--round", D]


def test_cli_refuses_cloud_with_local_storage():
    with pytest.raises(SystemExit, match="cannot use local storage"):
        cli.main(["--env", "local", "--cloud", "list-worlds", "--round", D])


def test_cli_local_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FBSIM_LIVE_LOCAL_ID_KEY", "ab" * 32)
    (tmp_path / "fbs-private" / "rounds" / D).mkdir(parents=True)
    (tmp_path / "fbs-private" / "rounds" / D / "round.json").write_text(json.dumps(CONFIG))
    cli.main(["--env", "local", "--local-root", str(tmp_path), "list-worlds", "--round", D])
    assert "listed 1 worlds" in capsys.readouterr().out
    assert len((tmp_path / "fbs-private" / "rounds" / D / "world_ids.jsonl").read_text().splitlines()) == 1
    manifest = json.loads((tmp_path / "fbs-private" / "rounds" / D / "manifests" / "list-worlds.json").read_text())
    assert manifest["env"] == "local" and manifest["status"] == "done"


def _fanout_job(calls):
    return Job(name="fan", func=lambda ctx, a: calls.append((ctx.task_index, ctx.task_count)), help="",
               add_args=lambda p: None, tasks=lambda ctx, a: 3)


def test_local_runner_runs_every_task(tmp_path):
    calls = []
    run_here(_fanout_job(calls), load_env_config("local"), None, tmp_path)
    assert calls == [(0, 3), (1, 3), (2, 3)]


def test_cloud_task_runs_only_its_index(tmp_path, monkeypatch):
    for k, v in {"CLOUD_RUN_JOB": "fbs-dev-fan", "CLOUD_RUN_TASK_INDEX": "1", "CLOUD_RUN_TASK_COUNT": "3"}.items():
        monkeypatch.setenv(k, v)
    calls = []
    run_here(_fanout_job(calls), load_env_config("local"), None, tmp_path)
    assert calls == [(1, 3)]


@pytest.fixture
def prod_local(tmp_path, monkeypatch):
    """A prod environment backed by a local folder, holding one round config, with code checks stubbed."""
    prod = Env(name="prod", kind="local", buckets={"private": "fbs-private", "public": "fbs-public"},
               id_key_var="FBSIM_LIVE_LOCAL_ID_KEY")
    monkeypatch.setattr(cli, "load_env_config", lambda name: prod)
    monkeypatch.setattr(context, "check_prod_code", lambda: ("abc123", False))
    monkeypatch.setattr(cli, "check_prod_code", lambda: ("abc123", False))
    monkeypatch.setenv("FBSIM_LIVE_LOCAL_ID_KEY", "ab" * 32)
    (tmp_path / "fbs-private" / "rounds" / D).mkdir(parents=True)
    (tmp_path / "fbs-private" / "rounds" / D / "round.json").write_text(json.dumps(CONFIG))
    return ["--env", "prod", "--local-root", str(tmp_path)], tmp_path / "fbs-private" / "rounds" / D


def _tty(monkeypatch, answer):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: answer)


def test_prod_needs_typed_confirmation(prod_local, monkeypatch):
    flags, rd = prod_local
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit, match="--yes-prod"):
        cli.main([*flags, "list-worlds", "--round", D])
    _tty(monkeypatch, "y")
    with pytest.raises(SystemExit, match="not confirmed"):
        cli.main([*flags, "list-worlds", "--round", D])
    assert not (rd / "world_ids.jsonl").exists()
    _tty(monkeypatch, "prod")
    cli.main([*flags, "list-worlds", "--round", D])
    assert json.loads((rd / "manifests" / "list-worlds.json").read_text())["prod_confirmed"] == "prompt"


def test_prod_status_needs_no_merged_commit(prod_local, monkeypatch, capsys):
    flags, _ = prod_local
    cli.main([*flags, "--yes-prod", "list-worlds", "--round", D])

    def refuse():
        raise EnvError("prod runs need a clean checkout")
    monkeypatch.setattr(context, "check_prod_code", refuse)
    monkeypatch.setattr(context, "code_version", lambda: ("abc123", True))
    cli.main([*flags, "status", "--round", D])
    assert "1 worlds: 1 not generated" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="clean checkout"):  # jobs are still checked
        cli.main([*flags, "--yes-prod", "list-worlds", "--round", D])


def test_prod_yes_flag_is_recorded(prod_local, monkeypatch):
    flags, rd = prod_local
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    cli.main([*flags, "--yes-prod", "list-worlds", "--round", D])
    assert json.loads((rd / "manifests" / "list-worlds.json").read_text())["prod_confirmed"] == "--yes-prod"


@pytest.mark.parametrize("status, remote, error", [
    ("", "origin/main", None), (" M x.py", "origin/main", "clean checkout"), ("", "", "on origin/main"),
])
def test_prod_code_must_be_clean_and_on_main(monkeypatch, status, remote, error):
    answers, calls = {"rev-parse": "abc123", "status": status, "fetch": "", "branch": remote}, []
    monkeypatch.setattr(context, "_git", lambda *a: calls.append(a) or answers[a[0]])
    monkeypatch.delenv(context.IMAGE_COMMIT_VAR, raising=False)
    if error is None:
        assert context.check_prod_code() == ("abc123", False)
    else:
        with pytest.raises(EnvError, match=error):
            context.check_prod_code()
    if not status:  # fetched first, and only origin/main counts
        assert ("fetch", "--quiet", "origin", "main") in calls
        assert calls[-1] == ("branch", "-r", "--contains", "HEAD", "--list", "origin/main")


def test_cli_local_run_with_config_upload(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FBSIM_LIVE_LOCAL_ID_KEY", "ab" * 32)
    cfg = tmp_path / "my-round.json"
    cfg.write_text(json.dumps(CONFIG))
    cli.main(["--env", "local", "--local-root", str(tmp_path / "root"), "list-worlds", "--config", str(cfg)])
    out = capsys.readouterr().out
    assert f"uploaded rounds/{D}/round.json" in out and "listed 1 worlds" in out
    assert (tmp_path / "root" / "fbs-private" / "rounds" / D / "round.json").read_bytes() == cfg.read_bytes()


def test_cli_round_and_config_are_exclusive(capsys):
    for extra in ([], ["--round", D, "--config", "x.json"]):
        with pytest.raises(SystemExit):
            cli.main(["--env", "local", "list-worlds", *extra])
    assert "--round" in capsys.readouterr().err


def test_cli_refuses_local_file_with_cloud(monkeypatch):
    monkeypatch.setattr(cli, "load_env_config", lambda name: DEV)
    with pytest.raises(SystemExit, match="--config names a local file"):
        cli.main(["--env", "dev", "--cloud", "--dry-run", "list-worlds", "--config", "x.json"])


@pytest.mark.parametrize("flag", ["--dry-run", "--wait"])
def test_cli_refuses_cloud_only_flags_on_local_runs(tmp_path, flag):
    with pytest.raises(SystemExit, match=f"{flag} only works with --cloud"):
        cli.main(["--env", "local", "--local-root", str(tmp_path), flag, "list-worlds", "--round", D])
    assert not any(tmp_path.iterdir())


def _private_envs(tmp_path):
    gcp = 'kind = "gcp"\nproject = "p"\nservice_account = "sa"\nimage_repo = "r"\n'
    private = tmp_path / "envs.toml"
    private.write_text(f'[dev]\n{gcp}buckets = {{ private = "dp", public = "dq" }}\n'
                       'id_key_secret = "projects/p/secrets/dev-k/versions/1"\n'
                       f'[prod]\n{gcp}buckets = {{ private = "pp", public = "pq" }}\n'
                       'id_key_secret = "projects/p/secrets/prod-k/versions/1"\n')
    return private


def test_id_key_secret_must_be_version_1(tmp_path):
    assert load_env_config("dev", private=_private_envs(tmp_path)).id_key_secret.endswith("/versions/1")
    for bad in ("projects/p/secrets/dev-k/versions/latest", "projects/p/secrets/dev-k"):
        private = _private_envs(tmp_path)
        private.write_text(private.read_text().replace("projects/p/secrets/dev-k/versions/1", bad))
        with pytest.raises(EnvError, match="must name version 1"):
            load_env_config("dev", private=private)


@pytest.mark.parametrize("old, new, what", [
    ('public = "dq"', 'public = "pp"', "buckets 'pp' and 'pp'"),
    ('private = "dp"', 'private = "pq/dev"', "buckets 'pq/dev' and 'pq'"),
    ("secrets/dev-k/versions/1", "secrets/prod-k/versions/1", "id key secret"),
])
def test_dev_and_prod_must_be_kept_apart(tmp_path, old, new, what):
    private = _private_envs(tmp_path)
    load_env_config("local", private=private)
    private.write_text(private.read_text().replace(old, new, 1))
    for name in ("local", "dev", "prod"):  # every command refuses, whatever its environment
        with pytest.raises(EnvError, match=f"kept apart.*{what}"):
            load_env_config(name, private=private)


def test_context_repr_hides_the_key():
    key = bytes.fromhex("ab" * 32)
    ctx = context.JobContext(job="j", env=DEV, buckets={}, commit="c", dirty=False, _key=key)
    assert repr(key)[2:-1] not in repr(ctx) and " _key=" not in repr(ctx) and ctx.key == key


def test_job_args_are_split_by_argparse(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_env_config", lambda name: DEV)
    monkeypatch.setattr(cli.admin, "deployed_image", lambda job, env: None)
    cli.main(["--env", "list-worlds", "--cloud", "--dry-run", "list-worlds", "--round", D])  # an option value = job
    out = json.loads(capsys.readouterr().out)
    assert out["overrides"]["containerOverrides"][0]["args"] == ["--env", "dev", "list-worlds", "--round", D]
    assert cli.job_args_of(["--local-root", "list-worlds", "--env", "local", "list-worlds", "--round", D]) == \
        ["--round", D]


@pytest.mark.parametrize("error, message", [
    ("auth", "fbs list-worlds: no credentials"), ("api", "fbs list-worlds: 403 denied"), ("eof", "stopped"),
])
def test_cli_cloud_and_prompt_errors_are_one_line(monkeypatch, error, message):
    from google.api_core.exceptions import Forbidden
    from google.auth.exceptions import DefaultCredentialsError

    def fail(name):
        raise {"auth": DefaultCredentialsError("no credentials"), "api": Forbidden("denied"), "eof": EOFError()}[error]
    monkeypatch.setattr(cli, "load_env_config", fail)
    with pytest.raises(SystemExit, match=message):
        cli.main(["--env", "dev", "list-worlds", "--round", D])


class FakeOperation:
    def __init__(self, execution=None, error=None):
        self.metadata = type("M", (), {"name": "projects/proj/locations/us-central1/jobs/j/executions/e1"})()
        self.execution, self.error, self.timeouts = execution, error, []

    def result(self, timeout="default"):
        self.timeouts.append(timeout)
        if self.error:
            raise self.error
        return self.execution


class FakeJobsClient:
    """Stands in for run_v2.JobsClient: records run_job requests and returns `operation`."""

    requests: ClassVar[list] = []
    operation = FakeOperation()

    def run_job(self, request):
        FakeJobsClient.requests.append(request)
        return FakeJobsClient.operation


@pytest.fixture
def cloud_run(monkeypatch):
    from google.cloud import run_v2

    FakeJobsClient.requests, FakeJobsClient.operation = [], FakeOperation()
    monkeypatch.setattr(run_v2, "JobsClient", FakeJobsClient)
    monkeypatch.setattr(cli.admin, "check_deployed_code", lambda job, env, dry_run: "repo/fbs-base:abc123")
    return FakeJobsClient


def test_prod_cloud_run_records_the_confirmation(cloud_run, prod_local, monkeypatch, tmp_path):
    flags, rd = prod_local
    prod_gcp = Env(name="prod", kind="gcp", buckets={"private": "fbs-private", "public": "fbs-public"},
                   project="proj", region="us-central1")
    monkeypatch.setattr(cli, "load_env_config", lambda name: prod_gcp)
    _tty(monkeypatch, "prod")
    cli.main(["--env", "prod", "--cloud", "list-worlds", "--round", D])
    (req,) = cloud_run.requests
    (override,) = req.overrides.container_overrides
    assert [(e.name, e.value) for e in override.env] == [("FBS_PROD_CONFIRMED", "prompt")]
    # the Cloud Run task: same command line, with the override in its environment
    for k, v in {"CLOUD_RUN_JOB": "fbs-prod-list-worlds", "CLOUD_RUN_TASK_INDEX": "0", "CLOUD_RUN_TASK_COUNT": "1",
                 "FBS_PROD_CONFIRMED": "prompt"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(cli, "load_env_config", lambda name: Env(
        name="prod", kind="local", buckets=prod_gcp.buckets, id_key_var="FBSIM_LIVE_LOCAL_ID_KEY"))
    monkeypatch.setattr(cli, "check_allowed", lambda env, cloud: None)  # storage stays local in the test
    cli.main([*flags, *list(override.args)[2:]])
    assert json.loads((rd / "manifests" / "list-worlds.json").read_text())["prod_confirmed"] == "prompt"


def test_dev_cloud_run_sets_no_confirmation(cloud_run, monkeypatch):
    monkeypatch.setattr(cli, "load_env_config", lambda name: DEV)
    cli.main(["--env", "dev", "--cloud", "list-worlds", "--round", D])
    assert not cloud_run.requests[0].overrides.container_overrides[0].env


def _execution(**counts):
    from google.cloud import run_v2

    return run_v2.Execution(name="executions/e1", **counts)


@pytest.mark.parametrize("result, error", [
    (_execution(succeeded_count=1), None),
    (_execution(succeeded_count=1, failed_count=2), "2 tasks failed"),
    (_execution(succeeded_count=2, cancelled_count=1), "1 tasks were cancelled"),
])
def test_cloud_wait_reports_failed_and_cancelled_tasks(cloud_run, monkeypatch, capsys, result, error):
    monkeypatch.setattr(cli, "load_env_config", lambda name: DEV)
    cloud_run.operation = FakeOperation(execution=result)
    argv = ["--env", "dev", "--cloud", "--wait", "list-worlds", "--round", D]
    if error is None:
        cli.main(argv)
    else:
        with pytest.raises(SystemExit, match=f"fbs list-worlds: list-worlds: {error}"):
            cli.main(argv)
    assert cloud_run.operation.timeouts == [None]  # waits as long as the execution runs
    assert "cancelled" in capsys.readouterr().out


def test_cloud_wait_on_a_failed_execution_prints_its_counts(cloud_run, monkeypatch, capsys):
    from google.api_core.exceptions import Aborted
    from google.cloud import run_v2

    class FakeExecutionsClient:
        def get_execution(self, name):
            return _execution(succeeded_count=1, failed_count=1, cancelled_count=1)

    monkeypatch.setattr(run_v2, "ExecutionsClient", FakeExecutionsClient)
    monkeypatch.setattr(cli, "load_env_config", lambda name: DEV)
    cloud_run.operation = FakeOperation(error=Aborted("Task j-abc failed"))
    with pytest.raises(SystemExit, match=r"1 tasks failed; 1 tasks were cancelled \(the execution failed: Task j"):
        cli.main(["--env", "dev", "--cloud", "--wait", "list-worlds", "--round", D])
    assert "1 succeeded, 1 failed, 1 cancelled" in capsys.readouterr().out


@pytest.mark.parametrize("lost", ["timeout", "retry"])
def test_cloud_wait_polls_the_execution_when_the_operation_is_lost(cloud_run, monkeypatch, capsys, lost):
    import argparse
    from concurrent.futures import TimeoutError as FutureTimeout

    from fbsim_live import runners, status
    from google.api_core.exceptions import RetryError, ServiceUnavailable
    from google.cloud import run_v2

    done = _execution(succeeded_count=4, completion_time={"seconds": 1})
    polls = [_execution(), ServiceUnavailable("blip"), done]

    class FakeExecutionsClient:
        def get_execution(self, name):
            got = polls.pop(0)
            if isinstance(got, Exception):
                raise got
            return got

    monkeypatch.setattr(run_v2, "ExecutionsClient", FakeExecutionsClient)
    monkeypatch.setattr(runners, "POLL_S", 0)
    rounds = []
    monkeypatch.setattr(status, "print_round_status", lambda ctx, d, problems_only: rounds.append(d))
    monkeypatch.setattr(runners, "make_context", lambda *a, **k: None)  # dev storage would need credentials
    cloud_run.operation = FakeOperation(error=FutureTimeout(
        "Operation did not complete within the designated timeout of None seconds.") if lost == "timeout"
        else RetryError("Deadline exceeded while polling", None))
    job = Job(name="gen", func=lambda ctx, a: None, help="", add_args=lambda p: None, bank_job=True)
    runners.submit(job, DEV, argparse.Namespace(round=D), ["--round", D], "unused", wait=True, dry_run=False)
    assert not polls and rounds == [D]  # polled through a not-finished execution and a failed poll
    assert "executions/e1: 4 succeeded, 0 failed, 0 cancelled" in capsys.readouterr().out


def test_code_version_without_git_is_a_clean_error(monkeypatch):
    def no_git(*args):
        raise FileNotFoundError("git")
    monkeypatch.setattr(context, "_git", no_git)
    monkeypatch.delenv(context.IMAGE_COMMIT_VAR, raising=False)
    with pytest.raises(EnvError, match="cannot tell the code version"):
        context.code_version()


def test_local_runner_keeps_going_after_a_failed_task(tmp_path, capsys):
    calls = []

    def func(ctx, a):
        calls.append(ctx.task_index)
        if ctx.task_index == 1:
            raise RuntimeError("boom")

    job = Job(name="fan", func=func, help="", add_args=lambda p: None, tasks=lambda ctx, a: 3)
    with pytest.raises(EnvError, match="1 of 3 tasks failed"):
        run_here(job, load_env_config("local"), None, tmp_path)
    err = capsys.readouterr().err
    assert calls == [0, 1, 2] and "task 1/3 failed: boom" in err and 'raise RuntimeError("boom")' in err


@pytest.mark.parametrize(("attempt", "marker"), [("0", "FBS_FAILED "), ("1", "FBS_FAILED_FINAL ")])
def test_a_cloud_task_that_raises_logs_a_failure_line(tmp_path, monkeypatch, capsys, attempt, marker):
    for k, v in {"CLOUD_RUN_JOB": "fbs-dev-fan", "CLOUD_RUN_TASK_INDEX": "0", "CLOUD_RUN_TASK_COUNT": "1",
                 "CLOUD_RUN_TASK_ATTEMPT": attempt}.items():
        monkeypatch.setenv(k, v)

    def func(ctx, a):
        raise RuntimeError("boom")

    job = Job(name="fan", func=func, help="", add_args=lambda p: None, max_retries=1)
    with pytest.raises(RuntimeError, match="boom"):
        run_here(job, load_env_config("local"), None, tmp_path)
    assert f"{marker}job=fan env=local task=0/1 attempt={int(attempt) + 1}/2 task: RuntimeError: boom" in \
        capsys.readouterr().err


def test_status_lists_the_round_and_failures(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FBSIM_LIVE_LOCAL_ID_KEY", "ab" * 32)
    private = tmp_path / "fbs-private"
    (private / "rounds" / D).mkdir(parents=True)
    (private / "rounds" / D / "round.json").write_text(json.dumps(CONFIG))
    cli.main(["--env", "local", "--local-root", str(tmp_path), "list-worlds", "--round", D])
    capsys.readouterr()
    cli.main(["--env", "local", "--local-root", str(tmp_path), "status", "--round", D])
    assert "1 worlds: 1 not generated" in capsys.readouterr().out
    wid = json.loads((private / "rounds" / D / "world_ids.jsonl").read_text())
    (private / "bank" / wid / "manifest.json").write_text(json.dumps({"status": "failed", "failure": "boom"}))
    cli.main(["--env", "local", "--local-root", str(tmp_path), "status", "--round", D, "--problems"])
    assert f"{wid}  micropolis primary failed: boom" in capsys.readouterr().out
