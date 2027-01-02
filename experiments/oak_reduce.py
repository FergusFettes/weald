"""Reduce oak_edge, oak_directed or oak_replay stdout files, one complete arm per file."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

from weald.run.boxes import HASH

NAMES = (HASH, "1cf1b502", "c9e2930c")  # today's preset, before birch's measured leaf (oak_directed, oak_jays, oak_advancing), and before oak's new count (oak_edge, oak_replay, oak_wind)
STOCK = ("stems", "ba", "oak_stems")
FLOW = ("felled", "oak_recruits", "ash_recruits", "oak_seed")


def _read_arm(path):
    groups, name = defaultdict(dict), None
    with path.open() as stream:
        reader = csv.DictReader(stream)
        kinds = reader.fieldnames[reader.fieldnames.index("pine"):]
        for row in reader:
            key = row["wood"], row["arm"], int(row["seed"])
            location = int(row["year"]), int(row["column"])
            name = name or row["hash"]
            if name not in NAMES or row["hash"] != name or location in groups[key]:
                raise ValueError((path, key, location))
            groups[key][location] = {k: float(row[k]) for k in (*STOCK, *FLOW, *kinds)}
    if len({key[:2] for key in groups}) != 1 or {key[2] for key in groups} != {1, 2, 3}:
        raise ValueError(f"Expected three paired seeds in {path}")
    return name, groups, kinds


def summaries(path):
    _, groups, kinds = _read_arm(path)
    yield from _summarize(path, groups, kinds)


def _summarize(path, groups, kinds):
    last_year = max(year for rows in groups.values() for year, _ in rows)
    for (wood, arm, seed), rows in groups.items():
        columns = range(2, 8) if wood == "edge" else [0]
        stops = (300, 600)
        if wood == "edge":
            stops = (100, 300, 600) if last_year > 100 else (100,)
        expected = {(y, c) for y in range(50, stops[-1] + 1, 50) for c in columns}
        if rows.keys() != expected:
            raise ValueError(f"Incomplete or unexpected grid in {path}")
        for year in stops:
            last = [rows[year, c] for c in columns]
            n = len(last)
            stocks = {k: sum(r[k] for r in last) / n for k in STOCK}
            flows = {k: sum(r[k] for (y, _), r in rows.items() if y <= year) / n for k in FLOW}
            total = sum(r["ba"] for r in last)
            shares = {k: sum(r[k] * r["ba"] for r in last) / total if total else 0 for k in kinds}
            values = {k: round(v, 4) for k, v in (stocks | flows | shares).items()}
            yield dict(wood=wood, arm=arm, seed=seed, year=year, **values)


def write(paths, stream):
    rows, preset = [], None
    for path in paths:
        name, groups, kinds = _read_arm(path)
        if preset is not None and name != preset:
            raise ValueError(f"Mixed oak presets in {path}: expected {preset}, got {name}")
        preset = name
        rows.extend(_summarize(path, groups, kinds))
    # The full wood supplies the kind order. A wood without beech has zero beech.
    fields = ["wood", "arm", "seed", "year", "stems", "ba", "felled", "oak_stems", *FLOW[1:]]
    fields.extend(k for k in max(rows, key=len) if k not in fields)
    out = csv.DictWriter(stream, fields, restval=0.0, lineterminator="\n")
    out.writeheader()
    out.writerows(sorted(rows, key=lambda r: (r["wood"], r["arm"], r["seed"], r["year"])))


if __name__ == "__main__":
    write(map(Path, sys.argv[1:]), sys.stdout)
