"""Replay the integrated Stage 14 against the frozen prototype's decision logs."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "build"), str(ROOT / "python")]
from bgsage import DirectCubefulAnalyzer


def reference(level):
    if level.endswith("ply"):
        with sqlite3.connect((HERE / "local/full/decisions.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
            return {k: json.loads(record)["pick"] for k, record in db.execute(
                "select k, record from scores where tag='scoutE' and level=?", (level,))}
    path = HERE / "local/aws/2c2a13174026f955" / f"scoutE-{level}.json"
    return {r["key"]: r["pick"] for r in json.loads(path.read_text())}


def check(level, rows, limit):
    expected = reference(level)
    assert len(expected) == len(rows) == 16889
    player = DirectCubefulAnalyzer(model="stage14", eval_level=level, parallel_threads=1, seed=42)

    def play(row):
        b, v, o = (row[key] for key in ("board", "cube_value", "cube_owner"))
        if row["kind"] == "checker":
            picked = player.choose_move(b, *row["dice"], v, o)
        else:
            cube = player.cube_action(b, v, o)
            picked = dict(should_double=cube.should_double, should_take=cube.should_take)
        if picked != expected[row["key"]]:
            return row["key"], expected[row["key"]], picked

    sample = sorted(rows, key=lambda r: r["key"])[:limit]
    with ThreadPoolExecutor(8) as pool:
        misses = list(filter(None, pool.map(play, sample)))
    print(level, len(sample), "differences", len(misses), misses[:3], flush=True)
    return len(misses)


if __name__ == "__main__":
    with gzip.open(ROOT / "data/money_benchmark/benchmark.json.gz") as f:
        rows = json.load(f)["decisions"]
    limits = dict.fromkeys(["1ply", "2ply", "3ply"])
    limits.update({"4ply": 200, "truncated1": 80, "truncated2": 24, "truncated3": 24})
    sys.exit(bool(sum(check(level, rows, limits[level]) for level in (sys.argv[1:] or limits))))
