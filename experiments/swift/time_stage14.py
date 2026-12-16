"""Paired decision timings for the registered models using one native build."""
import gzip
import json
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "build"), str(ROOT / "python")]
import bgbot_cpp
from bgsage import DirectCubefulAnalyzer

# Same workloads as timing.py, excluding full rollouts.
WORK = {
    "1ply": (6500, 975, 1), "2ply": (1150, 172, 1), "3ply": (140, 21, 1),
    "4ply": (35, 5, 12), "truncated1": (45, 7, 12),
    "truncated2": (12, 2, 12), "truncated3": (6, 1, 12),
}


def measure(model, level, threads, checker, cube):
    player = DirectCubefulAnalyzer(model=model, eval_level=level, parallel_threads=threads, seed=42)
    assert player.engine.is_stage14() == (model == "stage14")
    results = {}
    for name, group, fn in [("checker", checker, player.choose_move), ("cube", cube, player.cube_action)]:
        warm, *cases = group
        fn(*warm)
        start = time.perf_counter()
        for args in cases:
            fn(*args)
        results[name] = time.perf_counter() - start
    return results


def run():
    with gzip.open(ROOT / "data/money_benchmark/benchmark.json.gz") as f:
        rows = json.load(f)["decisions"]
    games = {}
    for row in rows:
        games.setdefault(row["seed"], []).append(row)
    order = np.random.default_rng(84037).permutation(len(games))
    groups = list(games.values())
    all_rows = [r for i in order for r in groups[i]]
    data = {"stage13": {}, "stage14": {}}
    print(bgbot_cpp.__file__, "VNNI", DirectCubefulAnalyzer().engine.uses_avx_vnni)
    for level, (nc, nd, threads) in WORK.items():
        rng = np.random.default_rng(320181)
        def sample(kind, count):
            ids = [i for i, row in enumerate(all_rows) if row["kind"] == kind]
            return [(r["board"], *(r["dice"] or []), r["cube_value"], r["cube_owner"])
                    for r in (all_rows[i] for i in rng.choice(ids, count + 1, replace=False))]
        checker, cube = sample("checker", nc), sample("cube", nd)
        for i in range(4):
            for model in list(data)[::1 if i % 2 == 0 else -1]:
                result = measure(model, level, threads, checker, cube)
                data[model].setdefault(level, []).append(result)
        a, b = [median(sum(r.values()) for r in runs[level]) * 1000 / (nc + nd)
                for runs in data.values()]
        print(level, a, b, a / b, flush=True)
        (HERE / "local/stage14-times.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    run()
