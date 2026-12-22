"""list-worlds: expand rounds/<D>/round.json into world_ids.jsonl, bank/<world_id>/world_params.json
and the trunk ledger trunks/<trunk_id>.json."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass

from fbsim_live.context import JobContext, dumps, now
from fbsim_live.golden import golden_trunk_error
from fbsim_live.ids import entity_id
from fbsim_live.paper_trunks import paper_trunk_error
from fbsim_live.registry import job
from fbsim_live.roundcfg import (
    RoundConfig,
    RoundConfigError,
    WorldEntry,
    load_round_config,
    round_label_of,
)
from fbsim_live.storage import ABSENT, ANY, Conflict, Storage
from fbsim_live.szone_cities import PREFIX, CityFileError, read_city

JOB = "list-worlds"


class ListWorldsError(RuntimeError):
    """The round cannot be listed; nothing (more) was written."""


def round_config_path(d: str) -> str:
    return f"rounds/{d}/round.json"


def world_ids_path(d: str) -> str:
    return f"rounds/{d}/world_ids.jsonl"


def manifest_path(d: str) -> str:
    return f"rounds/{d}/manifests/{JOB}.json"


def bank_path(world_id: str, name: str) -> str:
    return f"bank/{world_id}/{name}"


def world_params_path(world_id: str) -> str:
    return bank_path(world_id, "world_params.json")


def ledger_path(trunk_id: str) -> str:
    return f"trunks/{trunk_id}.json"


@dataclass(frozen=True)
class Listed:
    entry: WorldEntry
    world_id: str
    trunk_id: str


def world_params(item: Listed, d: str, created: str) -> dict:
    w = item.entry.world
    return {
        "world_id": item.world_id,
        "trunk_id": item.trunk_id,
        "key": w.world_definition(),
        "source": w.simulator,
        "round": d,
        "role": item.entry.role,
        "order": item.entry.order,
        "time_unit": w.time_unit,
        "snapshot_turn": w.snapshot_turn,
        "settings": item.entry.settings,
        "created": created,
    }


def ledger_use(item: Listed, d: str, created: str) -> dict:
    return {
        "world_id": item.world_id,
        "round": d,
        "role": item.entry.role,
        "snapshot_turn": item.entry.world.snapshot_turn,
        "max_resolution_turn": item.entry.max_resolution_turn,
        "created": created,
    }


def _without_created(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "created"}


def check_ledger(ledger: dict | None, item: Listed, d: str) -> tuple[bool, str | None]:
    """(already recorded by an earlier run of this round, error)."""
    if ledger is None:
        return False, None
    want = _without_created(ledger_use(item, d, ""))
    snap = item.entry.world.snapshot_turn
    present = False
    for u in ledger["uses"]:
        if u["world_id"] == item.world_id:
            if u["round"] != d:
                return False, f"world {item.world_id} was already listed for round {u['round']}; a world is used in one round only"
            if _without_created(u) != want:
                return False, f"world {item.world_id} is already in the trunk ledger with different details: {u}"
            present = True
        elif u["round"] == d:
            return False, (f"trunk {item.trunk_id} already has world {u['world_id']} in round {d}; "
                           "a round may hold only one world per trunk")
        elif snap <= u["max_resolution_turn"]:
            return False, (f"snapshot turn {snap} is not after turn {u['max_resolution_turn']}, the last resolution "
                           f"turn of world {u['world_id']} (round {u['round']}) on the same trunk")
    return present, None


def _read_json(storage: Storage, path: str) -> tuple[dict, object] | None:
    got = storage.read(path)
    return None if got is None else (json.loads(got[0]), got[1])


def compute_ids(cfg: RoundConfig, key: bytes) -> list[Listed]:
    items = [Listed(e, entity_id("w_", e.world.world_definition(), key), entity_id("t_", e.world.trunk_definition(), key))
             for e in cfg.worlds]
    by_trunk = defaultdict(list)
    for it in items:
        by_trunk[it.trunk_id].append(it.entry.order)
    dups = {t: orders for t, orders in by_trunk.items() if len(orders) > 1}
    if dups:
        lines = [f"  worlds {orders} share a trunk (they differ at most in snapshot turn)" for orders in dups.values()]
        raise ListWorldsError("a round may hold only one world per trunk, spares included:\n" + "\n".join(lines))
    return items


def preflight(storage: Storage, items: list[Listed], d: str) -> None:
    """Check every world against the paper's and the golden worlds' trunks, the bank, the trunk ledgers and the stored
    city files before writing anything."""
    errors = []
    for it in items:
        where = f"worlds[{it.entry.order}] ({it.world_id})"
        trunk = it.entry.world.trunk_definition()
        if err := paper_trunk_error(trunk) or golden_trunk_error(trunk):
            errors.append(f"{where}: {err}")
        existing = _read_json(storage, world_params_path(it.world_id))
        if existing is not None and _without_created(existing[0]) != _without_created(world_params(it, d, "")):
            errors.append(f"{where}: {world_params_path(it.world_id)} already exists"
                          f" (round {existing[0].get('round')!r}) with different contents")
        ledger = _read_json(storage, ledger_path(it.trunk_id))
        _, err = check_ledger(ledger and ledger[0], it, d)
        if err:
            errors.append(f"{where}: {err}")
        if (city := trunk.get("city", "")).startswith(PREFIX):
            try:
                read_city(storage, city)
            except CityFileError as e:
                errors.append(f"{where}: {e}")
    if errors:
        raise ListWorldsError("nothing was written:\n" + "\n".join(f"  {e}" for e in errors))


def record_in_ledger(storage: Storage, it: Listed, d: str, created: str) -> None:
    """Append the world's use to its trunk ledger with a generation precondition."""
    got = _read_json(storage, ledger_path(it.trunk_id))
    ledger, token = got if got else ({"trunk_id": it.trunk_id, "key": it.entry.world.trunk_definition(), "uses": []}, ABSENT)
    present, err = check_ledger(ledger if got else None, it, d)
    if err:
        raise ListWorldsError(f"{ledger_path(it.trunk_id)} changed during the run: {err}")
    if present:
        return
    ledger["uses"].append(ledger_use(it, d, created))
    storage.write(ledger_path(it.trunk_id), dumps(ledger), expect=token)


def write_once(storage: Storage, path: str, data: bytes, same) -> None:
    """Create path; if it exists, require same(existing_bytes)."""
    try:
        storage.write(path, data, expect=ABSENT)
    except Conflict:
        got = storage.read(path)
        if got is None or not same(got[0]):
            raise ListWorldsError(f"{path} already exists with different contents") from None


def _ledgers_using_round(storage: Storage, data: bytes, d: str, key: bytes) -> list[str]:
    """Trunk ledgers of the worlds of config `data` that record a use in round D."""
    try:
        items = compute_ids(load_round_config(data, d), key)
    except (RoundConfigError, ListWorldsError):  # never listable, so never listed
        return []
    used = []
    for it in items:
        ledger = _read_json(storage, ledger_path(it.trunk_id))
        if ledger and any(u["round"] == d for u in ledger[0]["uses"]):
            used.append(ledger_path(it.trunk_id))
    return used


def upload_round_config(storage: Storage, d: str, data: bytes, key: bytes) -> str:
    """Put a local round.json at rounds/<D>/round.json; it may replace an earlier one only before list-worlds started."""
    load_round_config(data, d)  # never upload an invalid config
    path = round_config_path(d)
    got = storage.read(path)
    if got is not None and got[0] == data:
        return f"{path} is already this file"
    if got is not None and storage.read(manifest_path(d)) is not None:
        raise ListWorldsError(f"{path} already exists with different contents and {JOB} has already started for "
                              f"round {d}; a round's config must not change once its worlds are being listed")
    if got is not None and (used := _ledgers_using_round(storage, got[0], d, key)):
        raise ListWorldsError(f"{path} already exists with different contents and {', '.join(used)} already record"
                              f" worlds of round {d}; a round's config must not change once its worlds are being listed")
    storage.write(path, data, expect=ABSENT if got is None else got[1])
    return f"{'replaced' if got else 'uploaded'} {path}"


def _args(p) -> None:
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--round", metavar="D", help="round label, e.g. 2027-02-14, whose round.json is already uploaded")
    g.add_argument("--config", metavar="FILE",
                   help="local round.json to upload to rounds/<D>/round.json first, D being its \"round\" field"
                        " (not with --cloud)")


@job(JOB, help="expand rounds/<D>/round.json into the round's bank folders and trunk ledgers", args=_args,
     local_files=("config",))
def list_worlds_job(ctx: JobContext, args) -> None:
    d = args.round
    if args.config:
        with open(args.config, "rb") as f:
            data = f.read()
        d = round_label_of(data)
        print(f"{ctx.private.root}: {upload_round_config(ctx.private, d, data, ctx.key)}")
    m = list_worlds(ctx, d)
    counts = ", ".join(f"{n} {k}" for k, n in m["counts"].items())
    done = "listed" if m["started"] == ctx.started else f"already listed by the run of {m['started']}; nothing written:"
    print(f"{ctx.private.root}: {done} {sum(m['counts'].values())} worlds for round {d} ({counts})")


def list_worlds(ctx: JobContext, d: str) -> dict:
    """Run list-worlds for round D in the private bucket; returns the manifest (the earlier one if already done)."""
    storage, started = ctx.private, ctx.started
    got = storage.read(round_config_path(d))
    if got is None:
        raise ListWorldsError(f"{storage.root}/{round_config_path(d)} does not exist")
    config_sha256 = hashlib.sha256(got[0]).hexdigest()
    old = _read_json(storage, manifest_path(d))
    if old and old[0].get("config_sha256") != config_sha256:
        raise ListWorldsError(f"round.json changed after {JOB} started (sha256 {old[0].get('config_sha256')}); "
                              "a round's config must not change once its worlds are being listed")
    if old and old[0].get("status") == "done":
        return old[0]

    cfg = load_round_config(got[0], d)
    items = compute_ids(cfg, ctx.key)
    preflight(storage, items, d)

    manifest = ctx.manifest(
        round=d, config=round_config_path(d), config_sha256=config_sha256,
        finished=None, status="running", failure=None,
        outputs=[world_ids_path(d)] + [world_params_path(it.world_id) for it in items]
                + sorted({ledger_path(it.trunk_id) for it in items}),
        counts={f"{s}/{r}": n for (s, r), n in
                sorted(Counter((it.entry.world.simulator, it.entry.role) for it in items).items())})
    try:  # before the first write: from here on round.json may not change, even if this run dies
        storage.write(manifest_path(d), dumps(manifest), expect=old[1] if old else ABSENT)
    except Conflict:
        raise ListWorldsError(f"{manifest_path(d)} changed meanwhile: is another {JOB} running for round {d}?") from None
    try:
        for it in items:
            record_in_ledger(storage, it, d, started)
            params = world_params(it, d, started)
            write_once(storage, world_params_path(it.world_id), dumps(params),
                       lambda b, p=params: _without_created(json.loads(b)) == _without_created(p))
        ids = "".join(json.dumps(it.world_id) + "\n" for it in items).encode()
        write_once(storage, world_ids_path(d), ids, lambda b: b == ids)
    except (ListWorldsError, Conflict) as e:
        manifest.update(status="failed", failure=str(e), finished=now())
        storage.write(manifest_path(d), dumps(manifest), expect=ANY)
        raise ListWorldsError(f"{e}\nsome files may have been written; fix the cause and rerun"
                              " (round.json may no longer change)") from e
    manifest.update(status="done", finished=now())
    storage.write(manifest_path(d), dumps(manifest), expect=ANY)
    return manifest
