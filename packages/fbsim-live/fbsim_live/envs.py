"""Storage environments (local, dev, prod) from envs.toml, and the rules on where each may be used."""

import json
import os
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fbsim_core.local import CREDENTIALS_DIR, data_dir

ENVS_FILE = Path(__file__).with_name("envs.toml")
PRIVATE_ENVS_VAR = "FBS_ENVS_FILE"  # optional; default below
PRIVATE_ENVS_FILE = CREDENTIALS_DIR / "fbsim-live" / "envs.toml"
ENVS_JSON_VAR = "FBS_ENVS_JSON"  # {env: section}, set on Cloud Run jobs by deploy: images hold no bucket names or secrets
BUCKETS = ("private", "public")
ID_KEY_VERSION = "/versions/1"  # K is read from this version only: a new version must never change ids
DEFAULT_LOCAL_ROOT = data_dir("fbsim-live")


class EnvError(RuntimeError):
    """An environment is unknown, not set up, or not allowed here."""


@dataclass(frozen=True)
class Env:
    name: str
    kind: str  # "local" or "gcp"
    buckets: dict[str, str]
    id_key_var: str | None = None
    project: str | None = None
    region: str | None = None
    id_key_secret: str | None = None
    service_account: str | None = None
    image_repo: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def is_local(self) -> bool:
        return self.kind == "local"


def in_cloud_run() -> bool:
    return "CLOUD_RUN_JOB" in os.environ


def private_envs_file() -> Path:
    return Path(os.environ.get(PRIVATE_ENVS_VAR) or PRIVATE_ENVS_FILE)


def _todo(raw: dict) -> list[str]:
    todo = sorted(k for k, v in raw.items() if isinstance(v, str) and "TODO" in v)
    return todo + sorted(f"buckets.{k}" for k, v in raw.get("buckets", {}).items() if "TODO" in v)


def _same_place(a: str, b: str) -> bool:
    a, b = a.strip("/"), b.strip("/")
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def check_dev_prod_apart(all_envs: dict) -> None:
    """Once dev and prod are both filled in, they must share no bucket and no id key secret."""
    dev, prod = all_envs.get("dev"), all_envs.get("prod")
    if not dev or not prod or _todo(dev) or _todo(prod):
        return
    shared = [f"buckets {a!r} and {b!r}" for a in dev.get("buckets", {}).values()
              for b in prod.get("buckets", {}).values() if _same_place(a, b)]
    dev_secret, prod_secret = (str(e.get("id_key_secret") or "").partition("/versions/")[0] for e in (dev, prod))
    if dev_secret and dev_secret == prod_secret:
        shared.append(f"id key secret {dev_secret!r}")
    if shared:
        raise EnvError(f"dev and prod must be kept apart, but they share {', '.join(shared)}: fix envs.toml")


def load_env_config(name: str, path: Path = ENVS_FILE, private: Path | None = None) -> Env:
    """Environment `name` from envs.toml, overridden key by key by the private file (real names, not in git)."""
    private = private_envs_file() if private is None else private
    with open(path, "rb") as f:
        all_envs = tomllib.load(f)
    overrides = []
    if private.is_file():
        with open(private, "rb") as f:
            overrides.append(tomllib.load(f))
    if os.environ.get(ENVS_JSON_VAR):
        overrides.append(json.loads(os.environ[ENVS_JSON_VAR]))
    for override in overrides:
        for env_name, values in override.items():
            all_envs[env_name] = {**all_envs.get(env_name, {}), **values}
    if name not in all_envs:
        raise EnvError(f"unknown environment {name!r} (known: {', '.join(all_envs)})")
    check_dev_prod_apart(all_envs)
    raw = dict(all_envs[name])
    todo = _todo(raw)
    if todo:
        raise EnvError(f"environment {name!r} is not set up yet: fill in {', '.join(todo)} in {private}"
                       f" (see {path})")
    if raw.get("kind") not in ("local", "gcp"):
        raise EnvError(f"environment {name!r}: kind must be local or gcp")
    if sorted(raw.get("buckets", {})) != sorted(BUCKETS):
        raise EnvError(f"environment {name!r}: buckets must name exactly {BUCKETS}")
    if raw["kind"] == "gcp" and not str(raw.get("id_key_secret", "")).endswith(ID_KEY_VERSION):
        raise EnvError(f"environment {name!r}: id_key_secret must name version 1 of the secret"
                       f" (.../secrets/<name>{ID_KEY_VERSION}), never latest: K must never change,"
                       f" got {raw.get('id_key_secret')!r}")
    known = set(Env.__dataclass_fields__) - {"name", "extra"}
    return Env(name=name, **{k: v for k, v in raw.items() if k in known},
               extra={k: v for k, v in raw.items() if k not in known})


def env_section(env: Env) -> dict:
    """The envs.toml section that loads back as `env`."""
    raw = {k: v for k, v in asdict(env).items() if k not in ("name", "extra") and v is not None}
    return {**raw, **env.extra}


def check_allowed(env: Env, cloud: bool) -> None:
    """Cloud Run cannot use local storage."""
    if cloud and env.is_local:
        raise EnvError("a Cloud Run job cannot use local storage; use --env dev or --env prod")
