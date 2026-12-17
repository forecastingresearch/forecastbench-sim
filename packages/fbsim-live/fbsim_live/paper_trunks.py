"""The paper's trunks (paper_trunks.json): public with their results, so no round may use them."""

import json
from functools import cache
from pathlib import Path

from fbsim_live.worlds import WORLD_MODELS

PAPER_TRUNKS_FILE = Path(__file__).with_name("paper_trunks.json")


class PaperTrunksError(ValueError):
    """paper_trunks.json is malformed or out of step with worlds.py."""


def _key(trunk: dict) -> str:
    return json.dumps(trunk, sort_keys=True)


def parse_paper_trunks(raw: dict) -> list[dict]:
    """Validate the file's contents; returns its entries ({"source", "trunk"})."""
    if raw.get("schema_version") != 1:
        raise PaperTrunksError(f"schema_version must be 1, got {raw.get('schema_version')!r}")
    sources, seen = raw.get("sources", {}), set()
    for i, e in enumerate(raw.get("trunks", [])):
        t = e.get("trunk", {})
        if e.get("source") not in sources:
            raise PaperTrunksError(f"trunks[{i}]: source {e.get('source')!r} is not in sources")
        if not isinstance(t.get("simulator"), str):
            raise PaperTrunksError(f"trunks[{i}]: no simulator")
        model = WORLD_MODELS.get(t["simulator"])
        if model and set(t) != {"simulator", *model.trunk_fields}:
            raise PaperTrunksError(f"trunks[{i}]: fields {sorted(t)} do not match the {model.simulator} trunk fields"
                                   f" {list(model.trunk_fields)}; update the list with the world type")
        if _key(t) in seen:
            raise PaperTrunksError(f"trunks[{i}] is listed twice")
        seen.add(_key(t))
    return raw["trunks"]


@cache
def paper_trunks() -> list[dict]:
    return parse_paper_trunks(json.loads(PAPER_TRUNKS_FILE.read_text()))


def paper_trunk_error(definition: dict) -> str | None:
    """Why a trunk or world definition may not be used (it has all of a paper trunk's fields and values), or None."""
    for e in paper_trunks():
        if all(k in definition and definition[k] == v for k, v in e["trunk"].items()):
            return (f"trunk {e['trunk']} is one the published paper used (source {e['source']!r} in"
                    f" {PAPER_TRUNKS_FILE.name}); its results are public, so no round may use it")
    return None
