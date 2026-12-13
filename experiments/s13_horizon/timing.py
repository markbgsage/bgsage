# SPDX-License-Identifier: MPL-2.0
"""Time S13 on identical backgame and general unlimited panels.

Run with the bgsage package and the native build under test on PYTHONPATH.
Use --full to add 1,296-path 3P decision rollouts.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from bgsage import STARTING_BOARD, BgBotAnalyzer, WeightConfigPair, flip_board

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_money as bm
import score_backgame_pr as bg


def panel(name):
    if name == "money_benchmark":
        decisions = bm._read_dataset(ROOT / "data" / name / "benchmark.json")["decisions"]
        rows = [r for r in decisions if not bm._missing_tier(r)]
    else:
        rows = [r for r in bg.load_reference(name, None)
                if r["kind"] == "checker" or any(bg.cube_subdecisions(r))]
    rows.sort(key=lambda r: r["kind"])
    selected = np.random.default_rng(3309).choice(len(rows), size=36, replace=False)
    return [rows[i]["board"] for i in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    weights = WeightConfigPair.from_model("stage13")

    def analyzer(level, **kwargs):
        return BgBotAnalyzer(weights=weights, eval_level=level, parallel_threads=args.threads, **kwargs)

    if args.full:
        snake = flip_board([0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 2, 2, 2, 3, 2, 2, 0, -7, -7, 0])
        classic = flip_board([0, 0, 0, 0, 0, 1, 2, 3, 2, 0, 0, 0, -2, 3, 0, -1, 0, 0, -2, -3, -3, -4, 2, 0, 2, 0])
        for name, board in (("snake", snake), ("3-1", classic), ("start", STARTING_BOARD)):
            az = analyzer("rollout", decision_ply=3, n_trials=1296, seed=42)
            start = time.perf_counter()
            cd = az.cube_action(board, jacoby=True, beaver=True)
            print(name, "ND", cd.equity_nd, "SE", cd.equity_nd_se, "s", time.perf_counter() - start, flush=True)

    levels = ("1ply", "2ply", "3ply", "4ply", "truncated1", "truncated2", "truncated3")
    print("Mean milliseconds per centered cube action", *levels)
    for name in ("snake", "31 backgame", "massive backgame", "containment", "money_benchmark"):
        boards = panel(name)
        times = []
        for level, count, repeat in zip(levels, (36, 36, 24, 4, 10, 4, 2), (24, 4, 1, 1, 1, 1, 1)):
            az = analyzer(level)
            az.cube_action(boards[0], jacoby=True, beaver=True)
            start = time.perf_counter()
            for _ in range(repeat):
                for board in boards[:count]:
                    az.cube_action(board, jacoby=True, beaver=True)
            times.append(1000 * (time.perf_counter() - start) / (count * repeat))
        print(name, *(f"{v:.4f}" for v in times), flush=True)


if __name__ == "__main__":
    main()
