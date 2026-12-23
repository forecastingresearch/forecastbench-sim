"""fbs: run a live-benchmark job here, or on Cloud Run with --cloud.

  fbs --env local list-worlds --round 2027-02-14
  fbs --env dev --cloud list-worlds --round 2027-02-14
  fbs --env dev deploy                  # build missing images, then (re)deploy the Cloud Run jobs
  fbs --env dev status --round 2027-02-14
  fbs --env dev approve --round 2027-02-14   # after reading publish-questions' checks and review page

Writing to prod from here asks you to type "prod" first (or pass --yes-prod in scripts).
"""

import argparse
import shlex
import sys

from fbsim_live import admin
from fbsim_live.context import check_prod_code
from fbsim_live.envs import (
    DEFAULT_LOCAL_ROOT,
    Env,
    EnvError,
    check_allowed,
    in_cloud_run,
    load_env_config,
)
from fbsim_live.registry import Job, load_jobs
from fbsim_live.runners import run_here, submit

ADMIN_COMMANDS = ("deploy", "cleanup-images", "clear-buckets", "status", "setup-alerts", "approve", "upload-cities")


def _global_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--env", required=True, help="storage environment: local, dev or prod (see envs.toml)")
    ap.add_argument("--cloud", action="store_true", help="run on Cloud Run instead of here")
    ap.add_argument("--wait", action="store_true", help="with --cloud: wait for the execution to finish")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --cloud or an admin command: print what would be done, change nothing")
    ap.add_argument("--yes-prod", action="store_true",
                    help="with --env prod: skip the typed confirmation (for scripts; recorded in the manifest)")
    ap.add_argument("--local-root", default=str(DEFAULT_LOCAL_ROOT),
                    help="with --env local: folder holding the mirrored buckets (default: %(default)s)")


def job_args_of(argv: list[str]) -> list[str]:
    """The arguments after the job name, split where argparse splits them."""
    ap = argparse.ArgumentParser(add_help=False)
    _global_args(ap)
    ap.add_argument("command")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    return ap.parse_args(argv).rest


def _cloud_errors() -> tuple[type[BaseException], ...]:
    """Google client errors worth a one-line message rather than a traceback."""
    try:
        from google.api_core.exceptions import GoogleAPICallError
        from google.auth.exceptions import GoogleAuthError
    except ImportError:
        return ()
    return GoogleAPICallError, GoogleAuthError


def build_parser(jobs) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fbs", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _global_args(ap)
    sub = ap.add_subparsers(dest="command", required=True, metavar="JOB")
    for j in jobs.values():
        j.add_args(sub.add_parser(j.name, help=j.help))
    p = sub.add_parser("deploy", help="build the images missing for this commit, then deploy the Cloud Run jobs")
    p.add_argument("jobs", nargs="*", metavar="JOB", help="jobs to deploy (default: all)")
    p = sub.add_parser("cleanup-images", help="delete every image version not tagged prod-*")
    p.add_argument("--yes", action="store_true", help="skip the typed confirmation")
    p = sub.add_parser("clear-buckets", help="delete every object in the buckets (local and dev only)")
    p.add_argument("--yes", action="store_true", help="skip the typed confirmation")
    p = sub.add_parser("status", help="show a round's worlds, and its LLM forecasts' progress")
    p.add_argument("--round", required=True, metavar="D", help="round label (YYYY-MM-DD)")
    p.add_argument("--problems", action="store_true", help="only the worlds and models that are not done")
    p = sub.add_parser("setup-alerts", help="email an address whenever a job logs a failure or a task dies")
    p.add_argument("--email", help="where the alerts go (default: the environment's alert_email)")
    p = sub.add_parser("upload-cities", help="put the SZONE city files (szone_cities.json) in the private bucket")
    p.add_argument("city_dir", metavar="DIR", help="folder of .cty files written by extract_szone_cities.py")
    p.add_argument("--yes", action="store_true", help="skip the typed confirmation (not prod: use --yes-prod)")
    p = sub.add_parser("approve", help="approve a round's checked question set for publish-questions to publish")
    p.add_argument("--round", required=True, metavar="D", help="round label (YYYY-MM-DD)")
    p.add_argument("--note", default="", help="a note recorded in approval.json")
    p.add_argument("--by", help="who approves (default: git config user.name)")
    p.add_argument("--yes", action="store_true", help="skip the typed confirmation (not prod: use --yes-prod)")
    return ap


def confirm_prod(env: Env, job: Job, job_argv: list[str], image: str | None, yes: bool) -> str:
    """Show what a person is about to write to prod and have them type "prod"; returns how it was confirmed."""
    if yes:
        return "--yes-prod"
    if not sys.stdin.isatty():
        raise EnvError("writing to prod needs a typed confirmation: run from a terminal, or pass --yes-prod")
    cloud = image is not None
    code = image if cloud else check_prod_code()[0]
    buckets = ", ".join(f"gs://{b}" for b in env.buckets.values())
    print(f"About to write to PROD ({buckets})\n"
          f"  job: {job.name}   args: {shlex.join(job_argv) or '(none)'}\n"
          f"  runs: {'on Cloud Run' if cloud else 'here'}   code: {code}", file=sys.stderr)
    if input('Type "prod" to continue: ').strip() != "prod":
        raise EnvError("not confirmed; nothing was written")
    return "prompt"


def confirm_late(warning: str, yes: bool) -> None:
    """Show a job's warning and ask y/n; `yes` (--late) only shows it."""
    print(f"WARNING: {warning}", file=sys.stderr)
    if yes:
        return
    if not sys.stdin.isatty():
        raise EnvError("this needs a confirmation: run from a terminal, or pass --late")
    if input("Continue anyway? [y/n] ").strip().lower() not in ("y", "yes"):
        raise EnvError("not confirmed; nothing was run")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    jobs = load_jobs()
    args = build_parser(jobs).parse_args(argv)
    try:
        env = load_env_config(args.env)
        if args.command in ADMIN_COMMANDS:
            if args.cloud or args.wait:
                raise EnvError(f"{args.command} runs here: --cloud and --wait do not apply")
            if args.command == "deploy":
                admin.deploy(jobs, env, args.jobs, args.dry_run, args.yes_prod)
            elif args.command == "cleanup-images":
                admin.cleanup_images(env, args.dry_run, args.yes)
            elif args.command == "status":
                from fbsim_live.context import make_context
                from fbsim_live.status import print_forecast_status, print_round_status

                ctx = make_context("status", env, args.local_root, read_only=True)
                print_round_status(ctx, args.round, args.problems)
                print_forecast_status(ctx, args.round, args.problems)
            elif args.command == "approve":
                from fbsim_live.context import make_context
                from fbsim_live.jobs.publish_questions import approval_path, approve

                if in_cloud_run():
                    raise EnvError("approve is a person's command; it never runs on Cloud Run")
                ctx = make_context("approve", env, args.local_root, read_only=True)
                approve(ctx, args.round, args.by, args.note, args.yes, args.yes_prod)
                print(f"wrote {ctx.private.root}/{approval_path(args.round)}; now run publish-questions again")
            elif args.command == "upload-cities":
                admin.upload_cities(env, args.local_root, args.city_dir, args.dry_run, args.yes, args.yes_prod)
            elif args.command == "setup-alerts":
                admin.setup_alerts(env, args.email or env.extra.get("alert_email"), args.dry_run)
            else:
                admin.clear_buckets(env, args.local_root, args.dry_run, args.yes)
            return
        job = jobs[args.command]
        if not args.cloud and (ignored := [f for f in ("--dry-run", "--wait") if getattr(args, f[2:].replace("-", "_"))]):
            raise EnvError(f"{' and '.join(ignored)} only work{'s' if len(ignored) == 1 else ''} with --cloud;"
                           " nothing was run")
        check_allowed(env, cloud=args.cloud or in_cloud_run())
        job_argv = job_args_of(argv)
        if args.cloud and (local := [f"--{a.replace('_', '-')}" for a in job.local_files if getattr(args, a, None)]):
            raise EnvError(f"{', '.join(local)} names a local file, which Cloud Run cannot read: run without --cloud")
        image = admin.check_deployed_code(job, env, args.dry_run) if args.cloud else None
        if job.late is not None and not in_cloud_run():  # a Cloud Run task was confirmed when it was submitted
            from fbsim_live.context import make_context

            if warning := job.late(make_context(job.name, env, args.local_root, read_only=True), args):
                confirm_late(warning, args.late or args.dry_run)
        confirmed = None
        if env.name == "prod" and not in_cloud_run() and not (args.cloud and args.dry_run):
            confirmed = confirm_prod(env, job, job_argv, image, args.yes_prod)
        if args.cloud:
            submit(job, env, args, job_argv, args.local_root, wait=args.wait, dry_run=args.dry_run,
                   prod_confirmed=confirmed)
        else:
            run_here(job, env, args, args.local_root, prod_confirmed=confirmed)
    except (EOFError, KeyboardInterrupt):  # at a prompt, or a run stopped by hand
        sys.exit(f"\nfbs {args.command}: stopped")
    except (RuntimeError, ValueError, OSError, *_cloud_errors()) as e:  # job, setup and cloud errors, no traceback
        sys.exit(f"fbs {args.command}: {e}")


if __name__ == "__main__":
    main()
