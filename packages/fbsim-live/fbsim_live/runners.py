"""Run a job here, or submit it to Cloud Run as {env, job, args}."""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

from fbsim_live.context import make_context
from fbsim_live.envs import Env, EnvError, in_cloud_run
from fbsim_live.registry import Job

PROD_CONFIRMED_VAR = "FBS_PROD_CONFIRMED"  # set on a Cloud Run execution started by a confirmed prod run
POLL_S, MAX_POLL_ERRORS = 30, 10  # waiting on an execution directly: seconds between polls, failed polls in a row


def task_count(job: Job, env: Env, args: argparse.Namespace, local_root: str | Path) -> int:
    if job.tasks is None:
        return 1
    n = job.tasks(make_context(job.name, env, local_root), args)
    if n < 1:
        raise EnvError(f"{job.name}: no tasks to run")
    return n


def run_here(job: Job, env: Env, args: argparse.Namespace, local_root: str | Path,
             prod_confirmed: str | None = None) -> None:
    """In a Cloud Run task, run that task; elsewhere, run every task in turn."""
    if in_cloud_run():
        index, count = int(os.environ["CLOUD_RUN_TASK_INDEX"]), int(os.environ["CLOUD_RUN_TASK_COUNT"])
        ctx = make_context(job.name, env, local_root, index, count,
                           prod_confirmed=os.environ.get(PROD_CONFIRMED_VAR) or None,
                           attempt=int(os.environ.get("CLOUD_RUN_TASK_ATTEMPT", "0")), max_retries=job.max_retries)
        try:
            job.func(ctx, args)
        except Exception as e:  # a failure line, which tells the alert whether a retry follows
            ctx.log_failure("task", f"{type(e).__name__}: {e}")
            raise
        return
    count = task_count(job, env, args, local_root)
    if count == 1:
        job.func(make_context(job.name, env, local_root, 0, 1, prod_confirmed=prod_confirmed), args)
        return
    failed = []
    for index in range(count):  # as on Cloud Run, a failed task does not stop the others
        try:
            job.func(make_context(job.name, env, local_root, index, count, prod_confirmed=prod_confirmed), args)
        except Exception as e:  # noqa: BLE001
            print(f"task {index}/{count} failed: {e}\n{traceback.format_exc()}", file=sys.stderr)
            failed.append(index)
    if failed:
        raise EnvError(f"{job.name}: {len(failed)} of {count} tasks failed")


def cloud_request(job: Job, env: Env, job_argv: list[str], tasks: int, prod_confirmed: str | None = None) -> dict:
    """The Cloud Run execution: the local command line minus --cloud, with its task count."""
    container = {"args": ["--env", env.name, job.name, *job_argv]}
    if prod_confirmed:
        container["env"] = [{"name": PROD_CONFIRMED_VAR, "value": prod_confirmed}]
    return {
        "name": f"projects/{env.project}/locations/{env.region}/jobs/{job.cloud_job_name(env.name)}",
        "overrides": {"containerOverrides": [container], "taskCount": tasks},
    }


def wait_execution(name: str):
    """Poll the execution until it has a completion time; a few failed polls in a row are tolerated."""
    from google.api_core.exceptions import GoogleAPICallError, RetryError
    from google.cloud import run_v2

    client, errors = run_v2.ExecutionsClient(), 0
    while True:
        try:
            execution = client.get_execution(name=name)
            errors = 0
            if "completion_time" in execution:
                return execution
        except (GoogleAPICallError, RetryError) as e:
            errors += 1
            if errors >= MAX_POLL_ERRORS:
                raise EnvError(f"cannot read {name}: {e}") from None
        time.sleep(POLL_S)


def submit(job: Job, env: Env, args: argparse.Namespace, job_argv: list[str], local_root: str | Path,
           wait: bool, dry_run: bool, prod_confirmed: str | None = None) -> dict:
    request = cloud_request(job, env, job_argv, task_count(job, env, args, local_root), prod_confirmed)
    if dry_run:
        print(json.dumps(request, indent=2))
        return request
    from google.cloud import run_v2

    o = request["overrides"]
    c = o["containerOverrides"][0]
    op = run_v2.JobsClient().run_job(request=run_v2.RunJobRequest(
        name=request["name"],
        overrides=run_v2.RunJobRequest.Overrides(
            container_overrides=[run_v2.RunJobRequest.Overrides.ContainerOverride(
                args=c["args"], env=[run_v2.EnvVar(**e) for e in c.get("env", [])])],
            task_count=o["taskCount"])))
    print(f"submitted {request['name']} ({o['taskCount']} tasks): {op.metadata.name}")
    if wait:
        from concurrent.futures import TimeoutError as FutureTimeout

        from google.api_core.exceptions import GoogleAPICallError, RetryError

        try:
            execution, error = op.result(timeout=None), None  # the default gives up after 900 s
        except GoogleAPICallError as e:  # a failed execution resolves the operation with an error
            execution, error = None, f"the execution failed: {e.message}"
        except (FutureTimeout, RetryError) as e:  # how google-api-core reports a failed poll of the operation
            print(f"lost the operation ({type(e).__name__}: {e}); polling the execution", file=sys.stderr)
            execution, error = wait_execution(op.metadata.name), None
        if execution is None:
            from google.cloud import run_v2

            try:  # the execution's own counts, for the summary
                execution = run_v2.ExecutionsClient().get_execution(name=op.metadata.name)
            except GoogleAPICallError:
                pass
        if execution is not None:
            print(f"{execution.name}: {execution.succeeded_count} succeeded, {execution.failed_count} failed, "
                  f"{execution.cancelled_count} cancelled")
            if bad := [f"{n} tasks {what}" for n, what in ((execution.failed_count, "failed"),
                                                           (execution.cancelled_count, "were cancelled")) if n]:
                error = "; ".join(bad) + (f" ({error})" if error else "")
        if job.after_wait is not None:  # e.g. the job's manifest, which a failed run also writes
            job.after_wait(make_context(job.name, env, local_root, read_only=True), args)
        if job.bank_job and getattr(args, "round", None):
            from fbsim_live.status import print_round_status

            print_round_status(make_context(job.name, env, local_root, read_only=True), args.round, problems_only=True)
        if error:
            raise EnvError(f"{job.name}: {error}")
    return request

