"""extract_szone_cities.py: city names and the unique-populated rule."""

import importlib.util
import struct
from pathlib import Path

src = Path(__file__).parents[1] / "scripts/extract_szone_cities.py"
spec = importlib.util.spec_from_file_location("extract_szone_cities", src)
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def city(census=(0, 0, 0), tiles=()):
    words = [0] * (ex.CITY_SIZE // 2)
    words[1442:1445] = census
    for i, tile in tiles:
        words[ex.HISTORY_SIZE // 2 + i] = tile
    return struct.pack(f">{len(words)}h", *words)


def test_city_name():
    assert ex.city_name("CAIRO") == "cairo"
    assert ex.city_name("CITY#1") == "city_1"
    assert ex.city_name("ALRIGHT!") == "alright_"
    assert ex.city_name("HAWAII-1") == "hawaii-1"


def test_unique_populated():
    road, light, heavy = 0x0042, 0x0852, 0x0892  # road, light and heavy traffic on it
    cities = {
        "b.cty": city((5, 0, 0), [(10, road)]),
        "a.cty": city((5, 0, 0), [(10, heavy)]),  # b with traffic
        "c.cty": city((0, 0, 1), [(10, light), (11, road)]),
        "d.cty": city((0, 0, 0), [(10, road)]),  # no people
        "e.cty": city((-3, 0, 0)),
    }
    assert ex.has_population(cities["e.cty"]) and not ex.has_population(cities["d.cty"])
    assert ex.unique_populated(cities) == ["a.cty", "c.cty", "e.cty"]
