# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Collect no-contact positions and label their win/gammon/backgammon chances.

Usage: collect.py CORPUS OUT.npz [--games N] [--synthetic N]

Boards are from the side to roll. CORPUS holds ``base_boards.npy`` (int8, 26 per
row). Games start from random corpus boards and are played to the end by Stage
13 at 1-ply with the cube on the trailing side, so gammons are played for. Every
position after contact ends is kept. The synthetic boards add stragglers in and
near the winner's home board, which games rarely reach. S11R3 labels them all:
at 4-ply when a checker is still in the other side's home board, where shallower
labels miss some backgammons, and at 2-ply otherwise.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def no_contact(board):
    ours = max((i for i in range(1, 26) if board[i] > 0), default=0)
    theirs = min((i for i in range(1, 25) if board[i] < 0), default=25)
    return board[0] == 0 and board[25] == 0 and ours < theirs


def play(args):
    import bgbot_cpp
    from bgsage import BgBotAnalyzer, WeightConfig
    boards, seed = args
    rng = np.random.default_rng(seed)
    bot = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="1ply")
    found = []
    for start in boards:
        board, owner = [int(v) for v in start], ("opponent", "player")
        ahead = bot.cube_action(board, cube_value=2, cube_owner="opponent", jacoby=False).equity_nd > 0
        side = 0 if ahead else 1
        for _ in range(200):
            if no_contact(board):
                found.append(board)
            d1, d2 = (int(v) for v in rng.integers(1, 7, 2))
            moves = bot.checker_play(board, d1, d2, cube_value=2, cube_owner=owner[side], jacoby=False).moves
            if moves:
                board = list(moves[0].board)
            if int(bgbot_cpp.check_game_over(board)):
                break
            board, side = list(bgbot_cpp.flip_board(board)), 1 - side
    return np.array(found, dtype=np.int8).reshape(-1, 26)


def synthetic(n, seed):
    import bgbot_cpp
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        board = [0] * 26
        left = int(rng.integers(1, 16))
        top = int(rng.integers(1, 7)) if rng.random() < .8 else int(rng.integers(6, 13))
        for p in rng.integers(1, top + 1, left):
            board[p] += 1
        back = max(i for i in range(26) if board[i])
        stragglers = int(rng.integers(0, 6))
        zone = 7 if rng.random() < .5 else 19
        low = [back + 1, max(zone, back + 2)]
        for p in rng.integers(low[0], low[1], stragglers) if low[0] < 19 else []:
            board[p] -= 1
        spread = 13 if rng.random() < .4 else 19
        for p in rng.integers(max(spread, back + 1), 25, 15 + sum(v for v in board if v < 0)):
            board[p] -= 1
        if no_contact(board):
            out.append(board if rng.random() < .5 else list(bgbot_cpp.flip_board(board)))
    return np.array(out, dtype=np.int8)


def main():
    from bgsage import WeightConfig
    from bgsage.batch import batch_evaluate
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--games", type=int, default=60_000)
    ap.add_argument("--synthetic", type=int, default=250_000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    corpus = np.load(a.corpus / "base_boards.npy", mmap_mode="r")
    pick = np.sort(np.random.default_rng(a.seed).choice(len(corpus), a.games, replace=False))
    parts = np.array_split(np.array(corpus[pick]), a.workers * 8)
    with ProcessPoolExecutor(a.workers) as pool:
        games = np.concatenate(list(pool.map(play, [(p, a.seed * 1000 + i) for i, p in enumerate(parts)])))
    games = np.unique(games, axis=0)
    made = np.unique(synthetic(a.synthetic, a.seed), axis=0)
    boards = np.concatenate((games, made))
    source = np.r_[np.zeros(len(games), np.uint8), np.ones(len(made), np.uint8)]
    print("from games", len(games), "synthetic", len(made), flush=True)
    s11 = WeightConfig.from_model("stage11r3")
    chances = np.empty((len(boards), 5), np.float32)
    straggler = (boards[:, 1:7] < 0).any(1) | (boards[:, 19:25] > 0).any(1)
    for level, rows in (("2ply", np.nonzero(~straggler)[0]), ("4ply", np.nonzero(straggler)[0])):
        print(level, len(rows), flush=True)
        for i in range(0, len(rows), 20_000):
            part = rows[i:i + 20_000]
            r = batch_evaluate([dict(board=[int(v) for v in boards[j]], cube_value=2, cube_owner="opponent") for j in part],
                               level, s11, jacoby=False)
            chances[part] = [[x.probs.win, x.probs.gammon_win, x.probs.backgammon_win,
                              x.probs.gammon_loss, x.probs.backgammon_loss] for x in r]
    np.savez_compressed(a.out, boards=boards, chances=chances, source=source)
    print("saved", len(boards), flush=True)


if __name__ == "__main__":
    main()
