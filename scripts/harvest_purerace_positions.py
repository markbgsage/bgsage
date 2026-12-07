#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Harvest pure-race (net 00) positions from cubeless Sage 1-ply self-play.

Net 00 (``purerace``) is the Stage 6 net, copied unchanged into every model
since: 100 hidden units, the raw 196-input encoding, trained on GNUbg's race
corpus (GNUbg 0-ply rollouts). Against XG 1-ply it is the third-largest leak
in the head to head (ATT_RACE_RETRAIN.md, appendix), and two thirds of that
leak is in races where the side to move has more than 60 pips.

Sage plays both sides of cubeless money games at 1-ply. A decision is in the
filter when its pre-move board is a pure race the one-sided bearoff database
does not cover; every candidate of such a decision is a race too, so net 00
values it whether the net is chosen by the pre-move board (1-ply checker
play) or by the board itself (N-ply leaves). Kept per decision: the played
move (1-ply best) plus up to ``--top``-1 more candidates within ``--window``
cubeless equity of it; candidates the bearoff database covers, and finished
games, are left out. All boards are post-move, in the NN's output convention
(the side that just moved is positive, the opponent rolls next).

The sets are drawn to a fixed mix of the side to move's PRE-move pip count
(``MIX``: 15% at 1-30 pips, 20% at 31-60, 35% at 61-90, 30% at 91+), which
follows where S11R2 1P loses to XG 1-ply in races (16 / 18 / 35 / 31% of the
race loss, cubeless). Whole decisions are drawn, so a decision's candidates
stay together.

* ``<prefix>-data`` -- the training set. No board in it (in either
  orientation) occurs in the s11-att-race sets, so those sets' pure-race rows
  can be added as extra training data without double counting, and the
  att_race benchmark stays held out.
* ``<prefix>-benchmark-data`` -- games on a separate seed stream, with every
  board (in either orientation) that occurs in the training set, in the
  s11-att-race sets or in the GNUbg race corpus the current net trained on
  (``--gnubg``) removed.

Each set has a ``.meta.jsonl`` sidecar (one row per line of the data file,
same order): game seed, half-move, dice, the pre-move board, the candidate's
1-ply rank and equity, both pip counts of the pre-move board, and its bucket.

Output: data/<prefix>-data, data/<prefix>-benchmark-data (26 ints per line),
for ``python scripts/rollout_backgame_positions.py <file> ...`` (parent repo),
which writes the rolled-out probabilities as <...>-rollout.

Usage:
    py -3.14 scripts/harvest_purerace_positions.py --workers 8 \\
        --gnubg C:/Users/mghig/Dropbox/agents/bgbot/bgsage/data/purerace-train-data
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_DATA = _PROJECT_ROOT / "data"

NET = 0                  # purerace
MODEL = "stage11r"
MASTER_SEED = 2026120700
MAX_HALF_MOVES = 400
STARTING_BOARD = [0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5, 5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0]
BUCKETS = ("1-30", "31-60", "61-90", "91+")
MIX = {"1-30": 0.15, "31-60": 0.20, "61-90": 0.35, "91+": 0.30}
ATT_RACE_SETS = ("s11-att-race-data", "s11-att-race-cont-data", "s11-att-race-benchmark-data")


def _flip(b):
    return [b[25]] + [-b[25 - i] for i in range(1, 25)] + [b[0]]


def _is_bearoff(b) -> bool:
    """Both sides home with nothing on the bar: the bearoff DB values it exactly."""
    if b[0] or b[25]:
        return False
    return (all(b[i] <= 0 for i in range(7, 25))
            and all(b[i] >= 0 for i in range(1, 19)))


def _bucket(pips: int) -> str:
    return "1-30" if pips <= 30 else "31-60" if pips <= 60 else "61-90" if pips <= 90 else "91+"


def play_worker(args):
    """Games [start, start+count) on one seed stream. Returns (records, n_decisions)."""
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
        for hm in range(MAX_HALF_MOVES):
            d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
            while hm == 0 and d1 == d2:              # opening roll: no doubles
                d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
            moves = analyzer.checker_play(board, d1, d2).moves if possible_moves(board, d1, d2) else []
            post = list(moves[0].board) if moves else list(board)
            if moves:
                n_dec += 1
            if moves and is_race(board) and not _is_bearoff(board):
                pre_net = router.select_nn_idx(list(board))
                if pre_net != NET:
                    raise RuntimeError(f"a race board routed to net {pre_net}: {board}")
                pips = [int(p) for p in bgbot_cpp.pip_counts(list(board))]
                best = moves[0].cubeless_equity
                for rank, m in enumerate(moves[:top]):
                    if rank and m.cubeless_equity < best - window:
                        break
                    b = list(m.board)
                    if check_game_over(b) != 0 or _is_bearoff(b):
                        continue
                    if router.select_nn_idx(b) != NET:
                        raise RuntimeError(f"a race candidate routed elsewhere: {b}")
                    out.append({"board": b, "game": g, "hm": hm, "dice": [d1, d2],
                                "pre": list(board), "rank": rank, "n_moves": len(moves),
                                "eq_1p": round(m.cubeless_equity, 5),
                                "pips": pips, "bucket": _bucket(pips[0])})
            if check_game_over(post) != 0:
                break
            board = _flip(post)
    return out, n_dec


def _play(stream: str, games: int, workers: int, top: int, window: float,
          master_seed: int, model: str) -> list[dict]:
    chunk = max(1, min(500, -(-games // (workers * 4))))
    jobs = [(s, min(chunk, games - s), stream, top, window, master_seed, model)
            for s in range(0, games, chunk)]
    recs: list[dict] = []
    n_dec = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r, d in pool.map(play_worker, jobs):
            recs.extend(r)
            n_dec += d
    by = Counter(r["bucket"] for r in recs)
    print(f"[{stream}] {games} games, {n_dec} decisions -> {len(recs)} in-filter boards "
          f"({', '.join(f'{b} {by[b]}' for b in BUCKETS)}; {time.time() - t0:.0f} s)", flush=True)
    return recs


def _boards_of(path: Path) -> set:
    """Every board in a data file (26 ints per line), in both orientations."""
    out = set()
    for line in path.open(encoding="utf-8"):
        parts = line.split()
        if len(parts) >= 26:
            b = [int(x) for x in parts[:26]]
            out.add(tuple(b))
            out.add(tuple(_flip(b)))
    return out


def _gnubg_boards(path: Path) -> set:
    from bgsage.data import board_from_gnubg_position_string
    out = set()
    for line in path.open(encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        b = board_from_gnubg_position_string(line.split()[0])
        out.add(tuple(b))
        out.add(tuple(_flip(b)))
    return out


def _draw(recs: list[dict], exclude: set, limit: int, rng: random.Random, label: str) -> list[dict]:
    """Distinct boards not in `exclude`, grouped by decision, drawn to MIX by whole decisions."""
    groups: dict[tuple, list[dict]] = {}
    seen: set = set()
    for r in recs:
        key = tuple(r["board"])
        if key in exclude or key in seen:
            continue
        seen.add(key)
        groups.setdefault((r["game"], r["hm"]), []).append(r)
    by_bucket: dict[str, list[tuple]] = defaultdict(list)
    for k, g in groups.items():
        by_bucket[g[0]["bucket"]].append(k)
    out: list[dict] = []
    short = []
    for b in BUCKETS:
        quota = round(limit * MIX[b])
        keys = by_bucket[b]
        rng.shuffle(keys)
        got: list[dict] = []
        for k in keys:
            if len(got) >= quota:
                break
            got.extend(groups[k][: quota - len(got)])
        if len(got) < quota:
            short.append(f"{b} {len(got)}/{quota}")
        print(f"  {label} {b:6s}: {len(got):7d} of quota {quota} "
              f"({sum(len(groups[k]) for k in keys)} distinct boards available)", flush=True)
        out.extend(got)
    rng.shuffle(out)
    if short:
        print(f"WARNING: {label} below quota in {', '.join(short)} -- raise the game count", flush=True)
    return out


def _write(name: str, recs: list[dict], set_name: str) -> None:
    with (_DATA / name).open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(" ".join(str(x) for x in r["board"]) + "\n")
    with (_DATA / f"{name}.meta.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(dict(r, set=set_name), separators=(",", ":")) + "\n")
    print(f"wrote {len(recs)} positions -> data/{name} (+ .meta.jsonl)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-games", type=int, default=80_000)
    parser.add_argument("--bench-games", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--top", type=int, default=3, help="Candidates kept per decision, at most")
    parser.add_argument("--window", type=float, default=0.08,
                        help="Keep a candidate only within this cubeless equity of the 1-ply best")
    parser.add_argument("--train-limit", type=int, default=250_000)
    parser.add_argument("--bench-limit", type=int, default=20_000)
    parser.add_argument("--gnubg", type=Path, default=None,
                        help="GNUbg purerace-train-data: its boards are kept out of the benchmark")
    parser.add_argument("--master-seed", type=int, default=MASTER_SEED)
    parser.add_argument("--model", default=MODEL, help="Model both sides play with")
    parser.add_argument("--prefix", default="s11-purerace")
    parser.add_argument("--dry-run", action="store_true", help="Play and report the draw; write nothing")
    args = parser.parse_args()

    if str(_PROJECT_ROOT / "python") not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT / "python"))

    rng = random.Random(args.master_seed)
    att_race: set = set()
    for name in ATT_RACE_SETS:
        att_race |= _boards_of(_DATA / name)
    print(f"{len(att_race)} board orientations in the s11-att-race sets", flush=True)
    gnubg: set = set()
    if args.gnubg:
        gnubg = _gnubg_boards(args.gnubg)
        print(f"{len(gnubg)} board orientations in {args.gnubg.name}", flush=True)
    else:
        print("WARNING: no --gnubg corpus given, so the benchmark may share boards with it", flush=True)

    train = _play("train", args.train_games, args.workers, args.top, args.window,
                  args.master_seed, args.model)
    bench = _play("bench", args.bench_games, args.workers, args.top, args.window,
                  args.master_seed, args.model)

    tsel = _draw(train, att_race, args.train_limit, rng, "train")
    used = set(att_race) | gnubg
    for r in tsel:
        used.add(tuple(r["board"]))
        used.add(tuple(_flip(r["board"])))
    bsel = _draw(bench, used, args.bench_limit, rng, "benchmark")
    print(f"train {len(tsel)} positions from {len({(r['game'], r['hm']) for r in tsel})} decisions; "
          f"benchmark {len(bsel)} from {len({(r['game'], r['hm']) for r in bsel})} decisions", flush=True)
    if args.dry_run:
        return
    _write(f"{args.prefix}-data", tsel, "train")
    _write(f"{args.prefix}-benchmark-data", bsel, "benchmark")


if __name__ == "__main__":
    main()
