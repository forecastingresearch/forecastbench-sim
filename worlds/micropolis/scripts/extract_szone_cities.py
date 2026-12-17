#!/usr/bin/env -S uv run python3
"""Extract the SimCity Classic cities on the SZONE CD-ROM (https://archive.org/details/SZONE/) as Micropolis .cty files.

The CD's CTY/*.CT_ files are SZDD-compressed (MS-DOS COMPRESS/EXPAND.EXE); each expands to a
128-byte MacBinary header plus the 27,120-byte save that run_sim.js/run_continuations.js
--city loads, named in lower case (CAIRO.CT_ -> cairo.cty). Reads the ISO with bsdtar
(macOS; libarchive-tools on Linux).
Characters outside [a-z0-9_-] in a name become "_" (CITY#1.CT_ -> city_1.cty).

--list-unique-populated FILE writes the names of the cities with people (nonzero residential,
commercial or industrial census in the save) that are not a repeat of an alphabetically earlier
file name (the same save once traffic on roads is ignored).

Usage:
    scripts/extract_szone_cities.py SZONE.iso OUT_DIR
    scripts/extract_szone_cities.py SZONE.iso OUT_DIR --list-unique-populated unique-populated.txt
"""

import argparse
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

CITY_SIZE = 27120  # MicropolisCore fileio.cpp loadFileData: history + map
MACBINARY_HEADER = 128
HISTORY_SIZE = 3120  # six 240-word histories, then the 120-word misc history
CENSUS = slice(2880 + 4, 2880 + 10)  # misc history words 2-4: resPop, comPop, indPop
ANIMBIT = 0x0800
ROADBASE = 64  # roads are tiles 64-79
TRAFFIC_END = 208  # tiles 80-207 are those roads with light or heavy traffic


def expand_szdd(data):
    """Decompress an SZDD (MS COMPRESS, mode A) file."""
    if data[:8] != b"SZDD\x88\xf0\x27\x33" or data[8:9] != b"A":
        raise ValueError("not an SZDD file")
    size = struct.unpack("<I", data[10:14])[0]
    window, pos, out, i = bytearray(b" " * 4096), 4096 - 16, bytearray(), 14
    while i < len(data):
        control = data[i]
        i += 1
        for bit in range(8):
            if i >= len(data):
                break
            if control & (1 << bit):
                offset, length = None, 1
            else:
                if i + 1 >= len(data):
                    break
                lo, hi = data[i], data[i + 1]
                i += 2
                offset, length = lo | ((hi & 0xF0) << 4), (hi & 0x0F) + 3
            # A match may overlap the bytes it writes, so it is copied one byte at a time.
            for k in range(length):
                if offset is None:
                    c = data[i]
                    i += 1
                else:
                    c = window[(offset + k) & 4095]
                out.append(c)
                window[pos] = c
                pos = (pos + 1) & 4095
    if len(out) != size:
        raise ValueError(f"expanded to {len(out)} bytes, header says {size}")
    return bytes(out)


def city_bytes(data):
    """The bare save from an expanded file, without its MacBinary header."""
    if len(data) == CITY_SIZE:
        return data
    fork = (
        struct.unpack(">I", data[83:87])[0] if len(data) >= MACBINARY_HEADER else None
    )
    if data[:1] != b"\0" or data[65:69] != b"CITY" or fork != CITY_SIZE:
        raise ValueError("not a MacBinary-wrapped SimCity save")
    return data[MACBINARY_HEADER : MACBINARY_HEADER + CITY_SIZE]


def city_name(stem):
    """The .cty name for a CD file name: lower case, other characters as "_"."""
    return re.sub(r"[^a-z0-9_-]", "_", stem.lower())


def has_population(city):
    """Whether the save's census counts any residential, commercial or industrial population."""
    return any(struct.unpack(">3h", city[CENSUS]))


def without_traffic(city):
    """The save with every road's traffic animation reset to the bare road."""
    words = list(struct.unpack(f">{len(city) // 2}H", city))
    for i in range(HISTORY_SIZE // 2, len(words)):
        tile = words[i] & 0x3FF
        if ROADBASE + 16 <= tile < TRAFFIC_END:
            road = ROADBASE + (tile - ROADBASE) % 16
            words[i] = (words[i] & ~0x3FF & ~ANIMBIT) | road
    return struct.pack(f">{len(words)}H", *words)


def unique_populated(cities):
    """Sorted file names of the populated cities in {file name: save}, a repeat kept under its first."""
    seen, names = set(), []
    for name in sorted(cities):
        key = without_traffic(cities[name])
        if has_population(cities[name]) and key not in seen:
            seen.add(key)
            names.append(name)
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("iso", type=Path, help="the SZONE CD-ROM image")
    ap.add_argument(
        "out_dir",
        type=Path,
        help="where to write <name>.cty (the CD's file name, lower-cased)",
    )
    ap.add_argument(
        "--list-unique-populated",
        type=Path,
        metavar="FILE",
        help="also write the distinct populated cities' file names to FILE",
    )
    args = ap.parse_args()
    if shutil.which("bsdtar") is None:
        sys.exit("bsdtar not found (macOS has it; on Linux install libarchive-tools)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["bsdtar", "-xf", str(args.iso), "-C", tmp, "CTY"], check=True)
        sources = sorted((Path(tmp) / "CTY").glob("*.CT_"))
        if not sources:
            sys.exit(f"no CTY/*.CT_ files in {args.iso}")
        names = {}
        for src in sources:
            name = city_name(src.stem)
            if name in names:
                sys.exit(f"{src.name} and {names[name].name} are both {name}.cty")
            names[name] = src
        failed, cities = 0, {}
        for name, src in names.items():
            try:
                city = city_bytes(expand_szdd(src.read_bytes()))
            except ValueError as e:
                print(f"{src.name}: {e}", file=sys.stderr)
                failed += 1
                continue
            (args.out_dir / f"{name}.cty").write_bytes(city)
            cities[f"{name}.cty"] = city
    if args.list_unique_populated:
        args.list_unique_populated.write_text(
            "".join(f"{name}\n" for name in unique_populated(cities))
        )
    print(
        f"wrote {len(sources) - failed} cities to {args.out_dir}"
        + (f"; {failed} failed" if failed else "")
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
