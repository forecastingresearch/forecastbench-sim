"""deploy (with prod image tags), cleanup-images and clear-buckets, with gcloud replaced by a recorder."""

import contextlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fbsim_live import admin, cli
from fbsim_live.envs import Env, EnvError, load_env_config
from fbsim_live.registry import load_jobs

DEV = Env(name="dev", kind="gcp", buckets={"private": "p", "public": "q"}, project="proj", region="us-central1",
          id_key_secret="projects/proj/secrets/k/versions/1", service_account="sa", image_repo="reg/proj/fbs")
PROD = Env(name="prod", kind="gcp", buckets={"private": "pp", "public": "pq"}, project="proj", region="us-central1",
           id_key_secret="projects/proj/secrets/k2/versions/1", service_account="sa2", image_repo="reg/proj/fbs")
MISSING = 'ERROR: MANIFEST_UNKNOWN: Failed to fetch "abc123"'  # gcloud describing a tag that does not exist
GCLOUD_595_MISSING = """ERROR: (gcloud.artifacts.docker.images.describe) Image not found.

A valid container image can be referenced by tag or digest, has the format of
  LOCATION-docker.pkg.dev/PROJECT-ID/REPOSITORY-ID/IMAGE:tag
  LOCATION-docker.pkg.dev/PROJECT-ID/REPOSITORY-ID/IMAGE@sha256:digest
"""  # gcloud 595.0.0, the same missing tag: help text below the error


class FakeGcloud:
    """Records gcloud calls; `existing` image refs describe successfully, `images` is the repository listing."""

    def __init__(self, existing=(), images=()):
        self.calls, self.existing, self.images, self.env_vars = [], set(existing), list(images), []

    def __call__(self, *args, check=True):
        self.calls.append(list(args))
        if args[:4] == ("artifacts", "docker", "images", "describe"):
            ok = args[4] in self.existing
            return subprocess.CompletedProcess(args, 0 if ok else 1, "", "" if ok else MISSING)
        if args[:3] == ("run", "jobs", "deploy"):  # the file is temporary: read it while it exists
            path = next(a for a in args if a.startswith("--env-vars-file=")).split("=", 1)[1]
            self.env_vars.append(json.loads(Path(path).read_text()))
        if args[:4] == ("artifacts", "docker", "images", "list"):
            return subprocess.CompletedProcess(args, 0, json.dumps(self.images), "")
        return subprocess.CompletedProcess(args, 0, "", "")

    def named(self, *prefix):
        return [c for c in self.calls if tuple(c[:len(prefix)]) == prefix]


@pytest.fixture
def gc(monkeypatch):
    fake = FakeGcloud()
    monkeypatch.setattr(admin, "gcloud", fake)
    monkeypatch.setattr(admin, "code_version", lambda: ("abc123", False))
    monkeypatch.setattr(admin, "_call", lambda cmd: 0)
    return fake


def test_deploy_builds_missing_image_then_deploys(gc, capsys, tmp_path, monkeypatch):
    admin.deploy(load_jobs(), DEV, ["list-worlds"], dry_run=False)
    out = capsys.readouterr().out
    assert "reg/proj/fbs/fbs-base:abc123: building" in out
    assert len(gc.named("builds", "submit")) == 1
    (dep,) = gc.named("run", "jobs", "deploy")
    assert dep[3] == "fbs-dev-list-worlds" and "--image=reg/proj/fbs/fbs-base:abc123" in dep
    (env_vars,) = gc.env_vars
    assert list(env_vars) == ["FBS_ENVS_JSON"]
    monkeypatch.setenv("FBS_ENVS_JSON", env_vars["FBS_ENVS_JSON"])  # what the Cloud Run job loads
    assert load_env_config("dev", private=tmp_path / "none.toml") == DEV


def test_deploy_skips_existing_image(gc, capsys):
    gc.existing.add("reg/proj/fbs/fbs-base:abc123")
    admin.deploy(load_jobs(), DEV, ["list-worlds"], dry_run=False)
    assert "already built" in capsys.readouterr().out
    assert not gc.named("builds") and len(gc.named("run", "jobs", "deploy")) == 1


def test_deploy_dry_run_changes_nothing(gc, capsys):
    admin.deploy(load_jobs(), DEV, ["list-worlds"], dry_run=True)
    out = capsys.readouterr().out
    assert "would build" in out and "would run: gcloud run jobs deploy fbs-dev-list-worlds" in out
    assert '"FBS_COMMIT=abc123"' in out and '{"FBS_ENVS_JSON":' in out  # the temporary files, shown
    assert [c[:4] for c in gc.calls] == [["artifacts", "docker", "images", "describe"]]


def test_deploy_build_config(tmp_path):
    cmds, config = admin.build_commands(DEV, "base", "abc123", tmp_path)
    assert cmds[0][-7:] == ["abc123", "--", "pyproject.toml", "uv.lock", "packages/fbsim-core",
                             "packages/fbsim-benchmark", "packages/fbsim-live"]
    args = config["steps"][0]["args"]
    assert args[args.index("-f") + 1] == "packages/fbsim-live/docker/base.Dockerfile"
    assert "FBS_COMMIT=abc123" in args and config["images"] == ["reg/proj/fbs/fbs-base:abc123"]
    assert config["timeout"] == "3600s"


def test_deploy_refusals(gc, monkeypatch):
    with pytest.raises(EnvError, match="cloud environment"):
        admin.deploy(load_jobs(), load_env_config("local"), [], dry_run=True)
    with pytest.raises(EnvError, match="unknown job"):
        admin.deploy(load_jobs(), DEV, ["nope"], dry_run=True)
    monkeypatch.setattr(admin, "code_version", lambda: ("abc123", True))
    with pytest.raises(EnvError, match="clean checkout"):
        admin.deploy(load_jobs(), DEV, ["list-worlds"], dry_run=True)


def test_deployed_jobs_read_their_env_from_the_job(monkeypatch, tmp_path):
    monkeypatch.setenv("FBS_ENVS_JSON", json.dumps({"dev": admin.env_section(DEV)}))
    assert load_env_config("dev", private=tmp_path / "none.toml") == DEV


@pytest.mark.parametrize("stderr, missing", [
    (MISSING, True),
    ("ERROR: (gcloud.artifacts.docker.images.describe) Image 'reg/proj/fbs/fbs-base:abc123' not found", True),
    (GCLOUD_595_MISSING, True),
    ('ERROR: NOT_FOUND: Repository "fbs" not found', False),
    ("ERROR: PERMISSION_DENIED: Permission denied on resource (or it may not exist)", False),
    ("ERROR: There was a problem refreshing your current auth tokens: not found", False),
])
def test_image_exists_tells_a_missing_image_from_errors(monkeypatch, stderr, missing):
    monkeypatch.setattr(admin, "gcloud", lambda *a, check=True: subprocess.CompletedProcess(a, 1, "", stderr))
    if missing:
        assert admin.image_exists("reg/proj/fbs/fbs-base:abc123") is False
    else:
        with pytest.raises(EnvError, match="cannot tell"):
            admin.image_exists("reg/proj/fbs/fbs-base:abc123")


def test_prod_deploy_needs_typed_confirmation(gc, monkeypatch):
    monkeypatch.setattr(admin, "check_prod_code", lambda: ("abc123", False))
    gc.existing.add("reg/proj/fbs/fbs-base:abc123")
    admin.deploy(load_jobs(), PROD, [], dry_run=True)  # a dry run asks nothing
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(EnvError, match="--yes-prod"):
        admin.deploy(load_jobs(), PROD, [], dry_run=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    with pytest.raises(EnvError, match="not confirmed"):
        admin.deploy(load_jobs(), PROD, [], dry_run=False)
    assert not gc.named("run") and not gc.named("artifacts", "docker", "tags")
    monkeypatch.setattr("builtins.input", lambda prompt: "prod")
    admin.deploy(load_jobs(), PROD, ["list-worlds"], dry_run=False)
    assert gc.named("run", "jobs", "deploy")


def test_cli_prod_deploy_passes_yes_prod(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "load_env_config", lambda name: PROD)
    monkeypatch.setattr(cli.admin, "deploy", lambda jobs, env, names, dry_run, yes_prod: seen.append(yes_prod))
    cli.main(["--env", "prod", "--yes-prod", "deploy"])
    assert seen == [True]


def test_prod_deploy_tags_the_image_before_deploying(gc, monkeypatch):
    monkeypatch.setattr(admin, "check_prod_code", lambda: ("abc123", False))
    gc.existing.add("reg/proj/fbs/fbs-base:abc123")
    admin.deploy(load_jobs(), PROD, [], dry_run=False, yes_prod=True)
    tag = ["artifacts", "docker", "tags", "add", "reg/proj/fbs/fbs-base:abc123", "reg/proj/fbs/fbs-base:prod-abc123"]
    assert tag in gc.calls and gc.calls.index(tag) < gc.calls.index(gc.named("run", "jobs", "deploy")[0])


def test_dev_deploy_does_not_tag(gc):
    admin.deploy(load_jobs(), DEV, ["list-worlds"], dry_run=False)
    assert not gc.named("artifacts", "docker", "tags")


IMAGES = [
    {"package": "reg/proj/fbs/fbs-base", "version": "sha256:" + "a" * 64, "tags": ["abc123", "prod-abc123"]},
    {"package": "reg/proj/fbs/fbs-base", "version": "sha256:" + "b" * 64, "tags": "def456"},
    {"package": "reg/proj/fbs/fbs-base", "version": "sha256:" + "c" * 64, "tags": []},
    {"package": "reg/proj/fbs/other", "version": "sha256:" + "d" * 64, "tags": []},
]


def test_cleanup_keeps_prod_tagged_images(gc):
    gc.images = IMAGES
    admin.cleanup_images(DEV, dry_run=False, yes=True)
    deleted = [c[4] for c in gc.named("artifacts", "docker", "images", "delete")]
    assert deleted == ["reg/proj/fbs/fbs-base@sha256:" + "b" * 64, "reg/proj/fbs/fbs-base@sha256:" + "c" * 64]


def test_cleanup_dry_run_and_confirmation(gc, monkeypatch):
    gc.images = IMAGES
    admin.cleanup_images(DEV, dry_run=True, yes=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    with pytest.raises(EnvError, match="not confirmed"):
        admin.cleanup_images(DEV, dry_run=False, yes=False)
    assert not gc.named("artifacts", "docker", "images", "delete")


def test_clear_buckets_local(tmp_path, monkeypatch, capsys):
    (tmp_path / "fbs-private" / "rounds").mkdir(parents=True)
    (tmp_path / "fbs-private" / "rounds" / "x.json").write_text("{}")
    local = load_env_config("local")
    admin.clear_buckets(local, tmp_path, dry_run=True, yes=False)
    assert "1 objects" in capsys.readouterr().out and (tmp_path / "fbs-private").exists()
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "local")
    admin.clear_buckets(local, tmp_path, dry_run=False, yes=False)
    assert not (tmp_path / "fbs-private").exists()


def test_clear_buckets_local_errors_surface(tmp_path, monkeypatch, capsys):
    (tmp_path / "fbs-private").mkdir()
    (tmp_path / "fbs-private" / "x.json").write_text("{}")

    def fail(path):
        raise PermissionError(f"cannot remove {path}")
    monkeypatch.setattr(admin.shutil, "rmtree", fail)
    with pytest.raises(PermissionError):
        admin.clear_buckets(load_env_config("local"), tmp_path, dry_run=False, yes=True)
    assert "cleared" not in capsys.readouterr().out


class FakeStorageClient:
    """google.cloud.storage.Client over buckets of fake blobs, with each bucket's soft-delete retention."""

    def __init__(self, retention):
        self.retention, self.deleted = retention, []
        self.objects = {b: [f"{b}/o{i}" for i in range(2)] for b in retention}

    def list_blobs(self, bucket, prefix=None):
        return [SimpleNamespace(delete=lambda n=n: self.deleted.append(n)) for n in self.objects[bucket]
                if n.removeprefix(f"{bucket}/").startswith(prefix or "")]

    def get_bucket(self, bucket):
        return SimpleNamespace(soft_delete_policy=SimpleNamespace(retention_duration_seconds=self.retention[bucket]))

    def batch(self):
        return contextlib.nullcontext()


def test_clear_buckets_dev_reports_each_buckets_soft_delete(monkeypatch, capsys):
    from google.cloud import storage

    fake = FakeStorageClient({"p": 7 * 86400, "q": None})
    monkeypatch.setattr(storage, "Client", lambda project: fake)
    admin.clear_buckets(DEV, ".", dry_run=True, yes=False)
    out = capsys.readouterr().out
    assert "gs://p: 2 objects; deleted objects stay restorable for 7 days" in out
    assert "gs://q: 2 objects; WARNING: soft delete is off" in out
    admin.clear_buckets(DEV, ".", dry_run=False, yes=True)
    assert len(fake.deleted) == 4 and "cleared dev" in capsys.readouterr().out


def test_clear_buckets_stays_under_a_prefix(monkeypatch, capsys):
    from google.cloud import storage

    fake = FakeStorageClient({"p": 7 * 86400, "q": 7 * 86400})
    fake.objects["p"] = ["p/dev/o0", "p/dev2/o1", "p/o2"]
    monkeypatch.setattr(storage, "Client", lambda project: fake)
    admin.clear_buckets(replace(DEV, buckets={"private": "p/dev", "public": "q"}), ".", dry_run=False, yes=True)
    assert "gs://p/dev: 1 objects; deleted objects stay" in capsys.readouterr().out
    assert fake.deleted == ["p/dev/o0", "q/o0", "q/o1"]


def test_clear_buckets_never_on_prod():
    with pytest.raises(EnvError, match="never on 'prod'"):
        admin.clear_buckets(PROD, ".", dry_run=True, yes=True)


def test_cli_admin_commands_refuse_cloud(monkeypatch):
    monkeypatch.setattr(cli, "load_env_config", lambda name: DEV)
    with pytest.raises(SystemExit, match="runs here"):
        cli.main(["--env", "dev", "--cloud", "deploy"])


@pytest.fixture
def deployed(monkeypatch):
    """The deployed image (settable) and a clean checkout at abc123."""
    state = {"image": "reg/proj/fbs/fbs-base:abc123"}
    monkeypatch.setattr(admin, "deployed_image", lambda job, env: state["image"])
    monkeypatch.setattr(admin, "code_version", lambda: ("abc123", False))
    return state


def _answer(monkeypatch, answer):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked") if answer is None else answer)


def test_cloud_run_names_the_deployed_image(deployed, monkeypatch, capsys):
    _answer(monkeypatch, None)
    job = load_jobs()["list-worlds"]
    assert admin.check_deployed_code(job, DEV, dry_run=False) == "reg/proj/fbs/fbs-base:abc123"
    assert admin.check_deployed_code(job, PROD, dry_run=False) == "reg/proj/fbs/fbs-base:abc123"
    assert "fbs-dev-list-worlds runs reg/proj/fbs/fbs-base:abc123" in capsys.readouterr().err


@pytest.mark.parametrize("image, dirty", [("reg/proj/fbs/fbs-base:old999", False),
                                          ("reg/proj/fbs/fbs-base:abc123", True)])
def test_dev_asks_when_deployed_code_differs(deployed, monkeypatch, capsys, image, dirty):
    deployed["image"] = image
    monkeypatch.setattr(admin, "code_version", lambda: ("abc123", dirty))
    job = load_jobs()["list-worlds"]
    _answer(monkeypatch, "n")
    with pytest.raises(EnvError, match="not run"):
        admin.check_deployed_code(job, DEV, dry_run=False)
    assert "warning:" in capsys.readouterr().err
    _answer(monkeypatch, "y")
    assert admin.check_deployed_code(job, DEV, dry_run=False) == image
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(EnvError, match="run from a terminal"):
        admin.check_deployed_code(job, DEV, dry_run=False)


def test_prod_refuses_when_deployed_code_differs(deployed, monkeypatch):
    deployed["image"] = "reg/proj/fbs/fbs-base:old999"
    _answer(monkeypatch, None)
    with pytest.raises(EnvError, match="runs commit old999"):
        admin.check_deployed_code(load_jobs()["list-worlds"], PROD, dry_run=False)
    admin.check_deployed_code(load_jobs()["list-worlds"], PROD, dry_run=True)  # dry run: warning only


def test_cloud_run_of_undeployed_job(deployed, capsys):
    deployed["image"] = None
    with pytest.raises(EnvError, match="not deployed"):
        admin.check_deployed_code(load_jobs()["list-worlds"], DEV, dry_run=False)
    assert admin.check_deployed_code(load_jobs()["list-worlds"], DEV, dry_run=True) == "(not deployed)"


def test_gen_micropolis_is_retried_once_and_the_alert_matches_its_failure_line():
    from pathlib import Path

    from fbsim_live.context import FINAL_FAILURE_MARKER

    jobs = load_jobs()
    cmd = admin.deploy_command(jobs["gen-micropolis"], DEV, "abc", Path("e.json"))
    assert "--max-retries=1" in cmd
    assert "--max-retries=0" in admin.deploy_command(jobs["list-worlds"], DEV, "abc", Path("e.json"))
    f = admin.alert_filter(DEV)
    assert 'job_name=~"^fbs-dev-"' in f and f'textPayload:"{FINAL_FAILURE_MARKER}"' in f
    assert 'textPayload:"FBS_FAILED"' not in f and "severity>=WARNING" not in f  # not on attempts a retry follows
    assert 'NOT textPayload:"exit(1)"' in f  # Python's exits come with a failure line
    assert admin.alert_policy(DEV, "ch")["notificationChannels"] == ["ch"]


def test_setup_alerts_follows_pages(monkeypatch, capsys):
    from fbsim_live import admin
    from fbsim_live.envs import Env

    monkeypatch.setattr(admin, "_gcp", lambda env, what: None)
    pages = {
        "notificationChannels": [{"notificationChannels": [{"name": "c1", "type": "email", "labels": {}}],
                                  "nextPageToken": "t/1"},
                                 {"notificationChannels": [{"name": "c2", "type": "email",
                                                            "labels": {"email_address": "a@b.c"}}]}],
        "alertPolicies": [{"alertPolicies": [{"name": "p1", "displayName": "other"}], "nextPageToken": "t2"},
                          {"alertPolicies": [{"name": "p2", "displayName": "fbs-dev job failures"}]}],
    }
    calls = []

    def api(method, url, body=None):
        calls.append((method, url))
        if method == "GET":
            field = url.split("?")[0].rsplit("/", 1)[-1]
            return pages[field][1 if "pageToken=" in url else 0]
        return {"name": "new"}

    monkeypatch.setattr(admin, "_api", api)
    admin.setup_alerts(Env(name="dev", kind="gcp", buckets={}, project="proj"), "a@b.c", dry_run=False)
    assert any(u.endswith("notificationChannels?pageToken=t%2F1") for _, u in calls)
    assert ("PATCH", f"{admin.MONITORING}/p2") in calls and not any(m == "POST" for m, _ in calls)
    out = capsys.readouterr().out
    assert "email channel exists: c2" in out and "updated alert policy p2" in out


def test_setup_alerts_needs_an_address(monkeypatch):
    import pytest
    from fbsim_live import admin
    from fbsim_live.envs import Env, EnvError

    monkeypatch.setattr(admin, "_gcp", lambda env, what: None)
    env = Env(name="dev", kind="gcp", buckets={"private": "p", "public": "q"}, project="proj")
    with pytest.raises(EnvError, match="alert_email"):
        admin.setup_alerts(env, None, dry_run=True)


@pytest.mark.parametrize("image", sorted(admin.IMAGES))
def test_builds_get_every_path_their_dockerfile_copies(image):
    spec = admin.IMAGES[image]
    lines = (admin.REPO_ROOT / spec.dockerfile).read_text().splitlines()
    copied = [p for line in lines if line.startswith("COPY ") and "--from" not in line for p in line.split()[1:-1]]
    assert copied and all(any(p == s or p.startswith(s + "/") for s in spec.paths) for p in copied)
