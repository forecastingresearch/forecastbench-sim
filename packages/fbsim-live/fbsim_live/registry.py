"""The job registry: each job declared once, with what both runners need."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass

from fbsim_live.context import JobContext


@dataclass(frozen=True)
class Job:
    name: str
    func: Callable[[JobContext, argparse.Namespace], None]
    help: str
    add_args: Callable[[argparse.ArgumentParser], None]
    image: str = "base"  # one image per simulator, plus "base" for light jobs
    cpu: str = "1"
    memory: str = "512Mi"
    timeout: str = "600s"
    max_retries: int = 0  # Cloud Run retries of a failed task; only for jobs that are safe to rerun
    bank_job: bool = False  # writes bank folders: `--wait` then lists the round's worlds that are not done
    tasks: Callable[[JobContext, argparse.Namespace], int] | None = None  # fan-out; None means one task
    local_files: tuple[str, ...] = ()  # arguments naming local files: not allowed with --cloud
    after_wait: Callable[[JobContext, argparse.Namespace], None] | None = None  # prints a summary after --cloud --wait
    late: Callable[[JobContext, argparse.Namespace], str | None] | None = None  # a warning to confirm before starting

    def cloud_job_name(self, env_name: str) -> str:
        return f"fbs-{env_name}-{self.name}"


JOBS: dict[str, Job] = {}


def job(name: str, *, help: str, args: Callable[[argparse.ArgumentParser], None] = lambda p: None, **resources):
    """Register the decorated function(ctx, args) as job `name`."""

    def register(func):
        if name in JOBS:
            raise ValueError(f"job {name!r} registered twice")
        JOBS[name] = Job(name=name, func=func, help=help, add_args=args, **resources)
        return func

    return register


def load_jobs() -> dict[str, Job]:
    import fbsim_live.jobs  # noqa: F401  (registers every job)

    return JOBS
