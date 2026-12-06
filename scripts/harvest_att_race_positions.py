#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Harvest att_race (net 05) positions from cubeless Sage 1-ply self-play.

Net 05 (``att_race``: the side to move attacking, the opponent racing) was
trained only on GNUbg 0-ply-rollout targets (``contact-train-data`` /
``crashed-train-data``), and it is the net with the largest per-decision
deficit when Sage 1P plays XG 1-ply. This script builds the data to retrain
it on rollouts that Sage played.

Sage plays both sides of cubeless money games at 1-ply. In 1-ply checker
play the net that values every candidate is chosen by the PRE-move board
(``evaluate_probs(candidate, pre_move_board)``), so the positions net 05
actually values in play are the candidates of decisions whose pre-move
board routes to net 05. Three sets are written, all post-move boards in the
NN's output convention (the side that just moved is positive, the opponent
rolls next):

* ``<prefix>-data`` -- in-filter positions: for every 05-routed decision,
  the played move (1-ply best) plus up to ``--top``-1 more candidates within
  ``--window`` cubeless equity of it. Positions the bearoff database values
  exactly, and finished games, are left out.
* ``<prefix>-cont-data`` -- continuation positions: where a side's run of
  05-routed decisions ends, the positions the game is in one and two
  half-moves later (the opponent's reply, then the side's own next, no longer
  05-routed, move; a dance counts, its board is unchanged). Same role as the
  snake net's exit-reply pile: the neighbourhood just outside the region.
  Pure races are left out here: no contact net ever values one that the game
  reaches after leaving the region (in the in-filter set they stay, because
  1-ply play has net 05 value a candidate that breaks contact).
* ``<prefix>-benchmark-data`` -- held-out in-filter positions from games
  played on a separate seed stream, with every board (in either orientation)
  that occurs in the other two sets removed. Capped by whole decisions, so
  each decision's candidates stay together.

Each set has a ``.meta.jsonl`` sidecar (one row per line of the data file,
same order) with the decision it came from: game seed, half-move, dice, the
pre-move board, the candidate's 1-ply rank and equity, and the net the board
routes to on its own. ``scripts/score_att_race_benchmark.py`` uses the
benchmark's sidecar to score a model exactly as 1-ply play values the
positions.

Output: data/<prefix>-data, data/<prefix>-cont-data,
data/<prefix>-benchmark-data (26 ints per line), for
    python scripts/rollout_backgame_positions.py <file> ...
(parent repo), which writes the rolled-out probabilities as <...>-rollout.

Usage:
    py -3.14 scripts/harvest_att_race_positions.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_DATA = _PROJECT_ROOT / "data"

NET = 5                  # att_race in the pair layout
MODEL = "stage11r"
MASTER_SEED = 505
MAX_HALF_MOVES = 400
STARTING_BOARD = [0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5, 5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0]


def _flip(b):
    return [b[25]] + [-b[25 - i] for i in range(1, 25)] + [b[0]]


def _is_bearoff(b) -> bool:
    """Both sides home with nothing on the bar: the bearoff DB values it exactly."""
    if b[0] or b[25]:
        return False
    return (all(b[i] <= 0 for i in range(7, 25))
            and all(b[i] >= 0 for i in range(1, 19)))


def play_worker(args):
    """Games [start, start+count) on one seed stream. Returns (records, n_games, n_decisions)."""
    start, count, stream, top, window, master_seed, model = args
    import bgbot_cpp
    from bgsage import BgBotAnalyzer, check_game_over, is_race, possible_moves
    from bgsage.weights import WeightConfig

    w = WeightConfig.from_model(model)
    router = bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    analyzer = BgBotAnalyzer(weights=w, eval_level="1ply", cubeful=False, parallel_threads=1)
    out: list[dict] = []
    n_dec = 0

    for g in range(start, start + count):
        rng = random.Random(f"{master_seed}:{stream}:{g}")
        board = list(STARTING_BOARD)
        hist = []       # per half-move: (mover, routed05, pre, dice, post or None, n_moves)
        for hm in range(MAX_HALF_MOVES):
            d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
            while hm == 0 and d1 == d2:              # opening roll: no doubles
                d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
            moves = analyzer.checker_play(board, d1, d2).moves if possible_moves(board, d1, d2) else []
            routed = bool(moves) and router.select_nn_idx(list(board)) == NET
            post = list(moves[0].board) if moves else list(board)
            if moves:
                n_dec += 1
            if routed:
                best = moves[0].cubeless_equity
                for rank, m in enumerate(moves[:top]):
                    if rank and m.cubeless_equity < best - window:
                        break
                    b = list(m.board)
                    if check_game_over(b) != 0 or _is_bearoff(b):
                        continue
                    out.append({"set": "in", "board": b, "game": g, "hm": hm, "dice": [d1, d2],
                                "pre": list(board), "rank": rank, "n_moves": len(moves),
                                "eq_1p": round(m.cubeless_equity, 5),
                                "own_net": router.select_nn_idx(b)})
            hist.append((hm % 2, routed, list(board), [d1, d2], post, len(moves)))
            if check_game_over(post) != 0:
                break
            board = _flip(post)

        # Continuations: where a side's run of 05-routed decisions ends at t
        # (its next decision, t+2, is not 05-routed or never comes), the
        # positions at t+1 and t+2 that are not themselves 05-routed.
        for t, (_mover, routed, *_rest) in enumerate(hist):
            if not routed:
                continue
            if t + 2 < len(hist) and hist[t + 2][1]:
                continue                              # the run goes on
            for off in (1, 2):
                k = t + off
                if k >= len(hist) or hist[k][1]:
                    continue
                _m, _r, pre, dice, post, n_moves = hist[k]
                if check_game_over(post) != 0 or is_race(post):
                    continue
                out.append({"set": "cont", "board": post, "game": g, "hm": k, "dice": dice,
                            "pre": pre, "offset": off, "n_moves": n_moves,
                            "own_net": router.select_nn_idx(post)})
    return out, count, n_dec


def _play(stream: str, games: int, workers: int, top: int, window: float,
          master_seed: int, model: str) -> list[dict]:
    chunk = max(1, min(500, -(-games // (workers * 4))))
    jobs = [(s, min(chunk, games - s), stream, top, window, master_seed, model)
            for s in range(0, games, chunk)]
    recs: list[dict] = []
    n_dec = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r, _n, d in pool.map(play_worker, jobs):
            recs.extend(r)
            n_dec += d
    n_in = sum(r["set"] == "in" for r in recs)
    print(f"[{stream}] {games} games, {n_dec} decisions -> {n_in} in-filter boards, "
          f"{len(recs) - n_in} continuation boards ({time.time() - t0:.0f} s)", flush=True)
    return recs


def _dedup(recs: list[dict], taken: set) -> list[dict]:
    keep = []
    for r in recs:
        key = tuple(r["board"])
        if key in taken:
            continue
        taken.add(key)
        keep.append(r)
    return keep


def _write(name: str, recs: list[dict], set_name: str) -> None:
    with (_DATA / name).open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(" ".join(str(x) for x in r["board"]) + "\n")
    with (_DATA / f"{name}.meta.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            row = {k: v for k, v in r.items() if k != "set"}
            row["set"] = set_name
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(f"wrote {len(recs)} positions -> data/{name} (+ .meta.jsonl)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-games", type=int, default=30_000)
    parser.add_argument("--bench-games", type=int, default=8_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--top", type=int, default=3, help="Candidates kept per decision, at most")
    parser.add_argument("--window", type=float, default=0.08,
                        help="Keep a candidate only within this cubeless equity of the 1-ply best")
    parser.add_argument("--train-limit", type=int, default=100_000)
    parser.add_argument("--cont-limit", type=int, default=40_000)
    parser.add_argument("--bench-limit", type=int, default=20_000)
    parser.add_argument("--master-seed", type=int, default=MASTER_SEED)
    parser.add_argument("--model", default=MODEL, help="Model both sides play with")
    parser.add_argument("--prefix", default="s11-att-race")
    args = parser.parse_args()

    if str(_PROJECT_ROOT / "python") not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT / "python"))

    rng = random.Random(args.master_seed)
    train = _play("train", args.train_games, args.workers, args.top, args.window,
                  args.master_seed, args.model)
    bench = _play("bench", args.bench_games, args.workers, args.top, args.window,
                  args.master_seed, args.model)

    # Training sets: distinct boards, shuffled, capped. In-filter first, so a
    # board that is both stays in the in-filter set.
    taken: set = set()
    tin = _dedup([r for r in train if r["set"] == "in"], taken)
    tcont = _dedup([r for r in train if r["set"] == "cont"], taken)
    rng.shuffle(tin)
    rng.shuffle(tcont)
    tin, tcont = tin[:args.train_limit], tcont[:args.cont_limit]
    print(f"distinct: {len(tin)} in-filter (cap {args.train_limit}), "
          f"{len(tcont)} continuation (cap {args.cont_limit})", flush=True)

    # Benchmark: in-filter boards from the other seed stream, none of which
    # (in either orientation) occurs among the boards kept above; whole
    # decisions, shuffled, until the cap.
    used = set()
    for r in tin + tcont:
        used.add(tuple(r["board"]))
        used.add(tuple(_flip(r["board"])))
    groups: dict[tuple, list[dict]] = {}
    seen: set = set()
    for r in bench:
        key = tuple(r["board"])
        if r["set"] != "in" or key in used or key in seen:
            continue
        seen.add(key)
        groups.setdefault((r["game"], r["hm"]), []).append(r)
    order = list(groups)
    rng.shuffle(order)
    bsel: list[dict] = []
    for k in order:
        if len(bsel) >= args.bench_limit:
            break
        bsel.extend(groups[k][: args.bench_limit - len(bsel)])
    print(f"benchmark: {len(bsel)} positions from {len(order)} disjoint decisions", flush=True)
    if len(tin) < args.train_limit or len(tcont) < args.cont_limit or len(bsel) < args.bench_limit:
        print("WARNING: a set is below its cap -- raise --train-games / --bench-games", flush=True)

    _write(f"{args.prefix}-data", tin, "train")
    _write(f"{args.prefix}-cont-data", tcont, "cont")
    _write(f"{args.prefix}-benchmark-data", bsel, "benchmark")


if __name__ == "__main__":
    main()
