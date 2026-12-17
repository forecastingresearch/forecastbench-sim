"""JobContext: everything a job gets, the same whether it runs locally or on Cloud Run."""

import datetime as dt
import json
import os
import resource
import subprocess
import sys
import time
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from fbsim_core.local import REPO_ROOT, load_env

from fbsim_live.envs import Env, EnvError
from fbsim_live.ids import KEY_BYTES
from fbsim_live.storage import Storage, open_bucket

# Baked into images at build time; absent when running from a checkout.
IMAGE_COMMIT_VAR, IMAGE_VAR = "FBS_COMMIT", "FBS_IMAGE"
# Start every failure line a job logs; the failure alert (`fbs setup-alerts`) matches only the final attempt's.
FAILURE_MARKER = "FBS_FAILED"
FINAL_FAILURE_MARKER = "FBS_FAILED_FINAL"  # no Cloud Run retry follows


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def dumps(obj: object) -> bytes:
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


class ResourceMeter:
    """Wall and CPU time since it was made, and peak memory over the process's and container's lifetime."""

    def __init__(self) -> None:
        self.wall, self.cpu = time.monotonic(), self._cpu()

    @staticmethod
    def _cpu() -> float:
        return sum(getattr(resource.getrusage(w), f) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
                   for f in ("ru_utime", "ru_stime"))

    @staticmethod
    def _container_peak() -> int | None:
        """The container's peak memory (cgroup v2, then v1): what Cloud Run's memory limit applies to."""
        for f in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
            try:
                return int(Path(f).read_text())
            except (OSError, ValueError):
                continue
        return None

    def usage(self) -> dict:
        unit = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
        rss = max(resource.getrusage(w).ru_maxrss for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)) * unit
        peak = self._container_peak()
        return {"wall_s": round(time.monotonic() - self.wall, 1), "cpu_s": round(self._cpu() - self.cpu, 1),
                "max_process_rss_mib": round(rss / 2**20), "container_peak_mib": None if peak is None else round(peak / 2**20)}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout.strip()


def code_version() -> tuple[str, bool]:
    """(commit, dirty) of the image, else of the checkout."""
    if IMAGE_COMMIT_VAR in os.environ:
        return os.environ[IMAGE_COMMIT_VAR], False  # deploy builds images from clean commits only
    try:
        return _git("rev-parse", "--short=12", "HEAD"), bool(_git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        raise EnvError(f"cannot tell the code version: no git checkout at {REPO_ROOT} and no {IMAGE_COMMIT_VAR}"
                       " (set in images)") from None


PROD_BRANCH = "main"  # prod runs from a checkout only at commits on origin/<PROD_BRANCH>


def check_prod_code() -> tuple[str, bool]:
    """Prod runs from a checkout need a clean commit that is on origin/main; an image was checked at deploy."""
    commit, dirty = code_version()
    if IMAGE_COMMIT_VAR in os.environ:
        return commit, dirty
    if dirty:
        raise EnvError("prod runs need a clean checkout: commit your changes")
    try:
        _git("fetch", "--quiet", "origin", PROD_BRANCH)
    except (OSError, subprocess.CalledProcessError) as e:
        raise EnvError(f"cannot fetch origin/{PROD_BRANCH} to check that {commit} is on it: "
                       f"{getattr(e, 'stderr', '') or e}".strip()) from None
    if not _git("branch", "-r", "--contains", "HEAD", "--list", f"origin/{PROD_BRANCH}"):
        raise EnvError(f"prod runs need a commit that is on origin/{PROD_BRANCH}: {commit} is not (merge it first)")
    return commit, dirty


def _parse_key(text: str, source: str) -> bytes:
    try:
        key = bytes.fromhex(text.strip())
    except ValueError:
        raise EnvError(f"{source}: id key must be {2 * KEY_BYTES} hex characters") from None
    if len(key) != KEY_BYTES:
        raise EnvError(f"{source}: id key must be {KEY_BYTES} bytes, got {len(key)}")
    return key


def load_id_key(env: Env) -> bytes:
    """K: a test key from credentials/.env for local storage, else the environment's Secret Manager secret."""
    if env.is_local:
        load_env()
        if not os.environ.get(env.id_key_var or ""):
            raise EnvError(f"--env {env.name} needs {env.id_key_var} (64 hex characters) in credentials/.env")
        return _parse_key(os.environ[env.id_key_var], env.id_key_var)
    from google.cloud import secretmanager

    payload = secretmanager.SecretManagerServiceClient().access_secret_version(name=env.id_key_secret).payload.data
    return _parse_key(payload.decode("ascii"), env.id_key_secret)


@dataclass
class JobContext:
    job: str
    env: Env
    buckets: dict[str, Storage]
    commit: str
    dirty: bool
    task_index: int = 0
    task_count: int = 1
    started: str = field(default_factory=now)
    prod_confirmed: str | None = None  # "prompt" or "--yes-prod" for prod runs started by a person
    attempt: int = 0  # Cloud Run's CLOUD_RUN_TASK_ATTEMPT
    max_retries: int = 0  # the job's; attempt == max_retries is the last one
    _key: bytes | None = field(default=None, repr=False)

    @property
    def private(self) -> Storage:
        return self.buckets["private"]

    @property
    def public(self) -> Storage:
        return self.buckets["public"]

    @cached_property
    def key(self) -> bytes:
        return self._key if self._key is not None else load_id_key(self.env)

    def log_failure(self, subject: str, reason: str) -> None:
        """One line per failure on stderr (Cloud Logging keeps it), starting with FINAL_FAILURE_MARKER on the last
        attempt, else FAILURE_MARKER."""
        marker = FINAL_FAILURE_MARKER if self.attempt >= self.max_retries else FAILURE_MARKER
        print(f"{marker} job={self.job} env={self.env.name} task={self.task_index}/{self.task_count}"
              f" attempt={self.attempt + 1}/{self.max_retries + 1} {subject}: {reason}", file=sys.stderr, flush=True)

    def manifest(self, **fields) -> dict:
        """manifest.json fields common to every job, plus the job's own."""
        return {"job": self.job, "env": self.env.name, "task_index": self.task_index, "task_count": self.task_count,
                "commit": self.commit, "dirty": self.dirty, "image": os.environ.get(IMAGE_VAR),
                "started": self.started, "prod_confirmed": self.prod_confirmed, **fields}


def make_context(job: str, env: Env, local_root: str | Path, task_index: int = 0, task_count: int = 1,
                 key: bytes | None = None, prod_confirmed: str | None = None, attempt: int = 0,
                 max_retries: int = 0, read_only: bool = False) -> JobContext:
    """read_only: the caller writes nothing, so prod may be read from any checkout."""
    commit, dirty = check_prod_code() if env.name == "prod" and not read_only else code_version()
    buckets = {b: open_bucket(env, b, local_root) for b in env.buckets}
    return JobContext(job=job, env=env, buckets=buckets, commit=commit, dirty=dirty, task_index=task_index,
                      task_count=task_count, prod_confirmed=prod_confirmed, attempt=attempt, max_retries=max_retries,
                      _key=key)
