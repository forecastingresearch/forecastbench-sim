"""The state of a round's worlds and LLM forecasts, from their manifests."""

import json

from fbsim_live.context import JobContext
from fbsim_live.envs import EnvError
from fbsim_live.jobs.forecast_llm import transcripts_dir
from fbsim_live.jobs.list_worlds import bank_path, world_ids_path, world_params_path


def round_status(ctx: JobContext, d: str) -> list[dict]:
    """One row per world of the round, in world_ids.jsonl order; status "not generated" without a manifest
    (FreeCiv between its stages: a failed aux/resolve.json, "resolve failed", else its aux/trunk.json, "trunk done"
    or "failed")."""
    got = ctx.private.read(world_ids_path(d))
    if got is None:
        raise EnvError(f"{ctx.private.root}/{world_ids_path(d)} does not exist: run list-worlds first")
    rows = []
    for wid in (json.loads(line) for line in got[0].decode().splitlines() if line.strip()):
        params = ctx.private.read(world_params_path(wid))
        params = json.loads(params[0]) if params else {}
        manifest = ctx.private.read(bank_path(wid, "manifest.json"))
        manifest = json.loads(manifest[0]) if manifest else {}
        if not manifest and (res := ctx.private.read(bank_path(wid, "aux/resolve.json"))) is not None:
            manifest = json.loads(res[0])  # FreeCiv: a failed gen-freeciv-resolve
            manifest["status"] = "resolve failed" if manifest.get("status") == "failed" else manifest.get("status")
        if not manifest and (trunk := ctx.private.read(bank_path(wid, "aux/trunk.json"))) is not None:
            manifest = json.loads(trunk[0])  # FreeCiv: between gen-freeciv-trunks and gen-freeciv-resolve
            manifest["status"] = "trunk done" if manifest.get("status") == "done" else manifest.get("status")
        rows.append({"world_id": wid, "source": params.get("source"), "role": params.get("role"),
                     "status": manifest.get("status") or "not generated", "failure": manifest.get("failure"),
                     "finished": manifest.get("finished")})
    return rows


def print_round_status(ctx: JobContext, d: str, problems_only: bool = False) -> list[dict]:
    """Print the round's worlds (with problems_only, those not done); returns every row."""
    rows = round_status(ctx, d)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"round {d}: {len(rows)} worlds: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    for r in rows:
        if problems_only and r["status"] == "done":
            continue
        line = f"  {r['world_id']}  {r['source'] or '?':<10} {r['role'] or '?':<7} {r['status']}"
        print(line + (f": {r['failure']}" if r["failure"] else ""))
    return rows


def print_forecast_status(ctx: JobContext, d: str, problems_only: bool = False) -> list[dict]:
    """Print each model's forecast-llm progress (with problems_only, those not done); returns every manifest."""
    paths = [p for p in ctx.private.list(transcripts_dir(d)) if p.endswith(".manifest.json")]
    rows = [json.loads(got[0]) for p in paths if (got := ctx.private.read(p)) is not None]
    if rows:
        print(f"round {d}: LLM forecasts of {len(rows)} models")
    for m in rows:
        if problems_only and m["status"] == "done":
            continue
        line = f"  {m['model_run_key']}  {m['status']}: {m['n_answered']}/{m['n_questions']} questions answered"
        if m["status"] == "running":
            line += f" at {m['updated']}"
        print(line + (f"; {m['failure']}" if m["failure"] else ""))
    return rows
