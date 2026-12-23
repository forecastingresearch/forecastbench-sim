"""Call a model through fri-utils: pick model runs, load API keys, send one prompt.

A model run fixes the model and all its options. Nothing here sets or changes an option.
"""

import os
from dataclasses import dataclass
from datetime import datetime, timezone

from dotenv import dotenv_values
from utils.gcp.secret_manager import get_secret
from utils.helpers import constants
from utils.llm import model_registry, model_runs

# fri-utils provider key name -> (Secret Manager secret, variable in a keys file)
KEY_NAMES = {
    "openai": (constants.OPENAI_API_KEY_SECRET_NAME, "OPENAI_API_KEY"),
    "anthropic": (constants.ANTHROPIC_API_KEY_SECRET_NAME, "ANTHROPIC_API_KEY"),
    "google": (constants.GOOGLE_GEMINI_API_KEY_SECRET_NAME, "GEMINI_API_KEY"),
    "meta": (constants.META_API_KEY_SECRET_NAME, "META_API_KEY"),
    "moonshot_ai": (constants.MOONSHOT_AI_API_KEY_SECRET_NAME, "MOONSHOT_API_KEY"),
    "xai": (constants.XAI_API_KEY_SECRET_NAME, "XAI_API_KEY"),
    "zai": (constants.ZAI_API_KEY_SECRET_NAME, "ZAI_API_KEY"),
    "deepseek": (constants.DEEPSEEK_API_KEY_SECRET_NAME, "DEEPSEEK_API_KEY"),
}


class ConfigError(RuntimeError):
    """A model run or API key that cannot be used."""


@dataclass(frozen=True)
class Reply:
    """The outcome of one call: `text`, or `error` when the call failed."""

    text: str | None
    error: str | None
    started: str
    finished: str
    usage: dict | None = None  # token counts, once fri-utils returns them


def ask(model_run, prompt):
    """Send one prompt. fri-utils retries temporary failures; any other failure is returned as an error."""
    started = now()
    text = error = None
    try:
        text = model_run.get_response(prompt)
    except Exception as exc:  # one failed call must not stop the others
        error = f"{type(exc).__name__}: {exc}"
    return Reply(text=text, error=error, started=started, finished=now())


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def select_model_runs(names, allow_tools=False):
    """Find active model runs by model_run_key or slug, in order and without repeats."""
    selected = {}
    for name in names:
        run = model_runs.MODEL_RUNS_BY_KEY.get(name) or model_runs.MODEL_RUNS_BY_SLUG.get(name)
        if run is None:
            raise ConfigError(f"fri-utils has no model run {name!r}")
        if not run.model.active:
            raise ConfigError(f"model run {run.model_run_key} is retired")
        if run.options.get("tools") and not allow_tools:
            raise ConfigError(f"model run {run.model_run_key} uses tools such as web search")
        selected[run.model_run_key] = run
    return list(selected.values())


def load_keys(runs, keys_file=None, project=None):
    """Give fri-utils the API keys the runs need: from keys_file if given, else from Secret Manager."""
    providers = sorted({run.provider.key_name for run in runs})
    unknown = [p for p in providers if p not in KEY_NAMES]
    if unknown:
        raise ConfigError(f"no API key name known for {', '.join(unknown)}")
    if keys_file is not None:
        if not os.path.isfile(keys_file):
            raise ConfigError(f"keys file {keys_file} not found")
        values = dotenv_values(keys_file, interpolate=False)
        keys = {p: values.get(KEY_NAMES[p][1]) for p in providers}
        missing = [KEY_NAMES[p][1] for p in providers if not keys[p]]
        if missing:
            raise ConfigError(f"{keys_file} does not set {', '.join(missing)}")
    else:
        if project:
            os.environ[constants.GOOGLE_CLOUD_PROJECT_ENV_VAR] = project  # where fri-utils looks for it
        if not os.environ.get(constants.GOOGLE_CLOUD_PROJECT_ENV_VAR):
            raise ConfigError("no Google Cloud project to read the API keys from")
        keys = {p: read_secret(KEY_NAMES[p][0]) for p in providers}
    model_registry.configure_api_keys(**keys)


def read_secret(name):
    try:
        value = get_secret(name).strip()
    except Exception as exc:
        raise ConfigError(f"cannot read secret {name}: {type(exc).__name__}: {exc}") from exc
    if not value:
        raise ConfigError(f"secret {name} is empty")
    return value
