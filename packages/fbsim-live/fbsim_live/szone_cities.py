"""The SimCity Classic cities from the SZONE CD-ROM: named "szone/<name>", files in the private bucket.

szone_cities.json (scripts/make_szone_cities.py) gives each city's sha256 and its group of near copies.
"""

import hashlib
import json
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from fbsim_live.storage import ANY, Storage

if TYPE_CHECKING:
    from fbsim_live.context import JobContext

PREFIX = "szone/"
CITIES_FILE = Path(__file__).with_name("szone_cities.json")


class CityFileError(RuntimeError):
    """A city's file is missing or is not the listed one."""


@cache
def szone_cities() -> dict[str, dict]:
    """{"szone/<name>": {"sha256", "group"}}."""
    return {PREFIX + n: c for n, c in json.loads(CITIES_FILE.read_text()).items()}


def city_path(city: str) -> str:
    """Where a city's file is in the private bucket."""
    return f"cities/{city}.cty"


def read_city(storage: Storage, city: str) -> bytes:
    """The city's file, checked against the list."""
    got = storage.read(city_path(city))
    if got is None:
        raise CityFileError(f"{storage.root}/{city_path(city)} does not exist: run fbs upload-cities")
    if hashlib.sha256(got[0]).hexdigest() != szone_cities()[city]["sha256"]:
        raise CityFileError(f"{storage.root}/{city_path(city)} is not the file {CITIES_FILE.name} lists")
    return got[0]


@contextmanager
def engine_city(ctx: "JobContext", city: str) -> Iterator[str]:
    """What the engine's --city takes: a built-in name as it is, or a temporary copy of the city's file."""
    if not city.startswith(PREFIX):
        yield city
        return
    with TemporaryDirectory(prefix="fbs-city-") as tmp:
        path = Path(tmp) / f"{city.removeprefix(PREFIX)}.cty"
        path.write_bytes(read_city(ctx.private, city))
        yield str(path)


def near_copies(cities: Iterable[str]) -> list[list[str]]:
    """Groups of near copies with more than one of these cities (the same city twice is not a near copy)."""
    groups: dict[str, list[str]] = {}
    for c in sorted(set(cities) & set(szone_cities())):
        groups.setdefault(szone_cities()[c]["group"], []).append(c)
    return [g for g in groups.values() if len(g) > 1]


def read_city_dir(folder: str | Path) -> dict[str, bytes]:
    """Every listed city's file from a local folder of <name>.cty; raises unless all are there and match."""
    out, bad = {}, []
    for city, c in szone_cities().items():
        p = Path(folder) / f"{city.removeprefix(PREFIX)}.cty"
        data = p.read_bytes() if p.is_file() else None
        if data is None or hashlib.sha256(data).hexdigest() != c["sha256"]:
            bad.append(f"{p.name} ({'missing' if data is None else 'different contents'})")
        else:
            out[city] = data
    if bad:
        raise CityFileError(f"{folder}: {len(bad)} of {len(szone_cities())} city files are not the listed ones: "
                            + ", ".join(bad[:5]) + (", ..." if len(bad) > 5 else ""))
    return out


def to_upload(storage: Storage, files: dict[str, bytes]) -> list[str]:
    """The cities whose stored file is absent or different."""
    have = set(storage.list("cities/szone"))
    return [c for c, data in files.items()
            if city_path(c) not in have or (storage.read(city_path(c)) or (None,))[0] != data]


def upload(storage: Storage, files: dict[str, bytes], cities: Iterable[str]) -> None:
    for c in cities:
        storage.write(city_path(c), files[c], expect=ANY)
