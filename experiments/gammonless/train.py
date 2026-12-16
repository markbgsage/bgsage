"""Local, reproducible gammonless S13 readout experiment. Run from bgsage/."""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'build'), str(ROOT / 'python')]
from bgsage import STARTING_BOARD, DirectCubefulAnalyzer, flip_board, is_race

BASE = ROOT / 'logs' / 'gammonless'
MODES = ('janowski', 'zero_price', True)


def samples(n, seed):
    rng = random.Random(seed)
    az = DirectCubefulAnalyzer(parallel_threads=1)
    seen = set()
    for game in range(n):
        board = list(STARTING_BOARD)
        for turn in range(1, 81):
            d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
            while turn == 1 and d1 == d2:
                d2 = rng.randint(1, 6)
            moves = az.checker_play(board, d1, d2, gammonless='janowski', beaver=False)
            if moves:
                board = moves[0].board
            # Sampling cutoff for the original fit, independent of settlement.
            # Positive entries include both bars. Keep the same sampling
            # sequence when reproducing the fitted coefficients.
            if sum(max(v, 0) for v in board) < 15 and -sum(min(v, 0) for v in board) < 15:
                break
            board = flip_board(board)
            if max(board) <= 0 or min(board) >= 0:
                break
            if turn % 6 or tuple(board) in seen:
                continue
            seen.add(tuple(board))
            yield game, board, rng.choice(['centered', 'player'])


def rules(owner):
    return dict(cube_owner=owner, cube_value=1 if owner == 'centered' else 2, beaver=False)


def generate(args):
    BASE.mkdir(parents=True, exist_ok=True)
    path = BASE / (args.name + '.jsonl')
    az = DirectCubefulAnalyzer(eval_level='rollout', n_trials=args.trials,
                               parallel_threads=args.threads)
    with path.open('x') as out:
        for i, (game, board, owner) in enumerate(samples(args.games, args.seed)):
            az.set_seed(args.seed + 20000 + i)
            c = az.cube_action(board, gammonless='janowski', **rules(owner))
            row = dict(game=game, board=board, owner=owner, race=bool(is_race(board)),
                       target=[c.equity_nd, c.equity_dt / 2],
                       se=[c.equity_nd_se, c.equity_dt_se / 2])
            print(json.dumps(row), file=out, flush=True)
            if i % 200 == 0:
                print(i, game, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name', choices=('train', 'test'))
    p.add_argument('--games', type=int, default=240)
    p.add_argument('--trials', type=int, default=36)
    p.add_argument('--seed', type=int, default=1612)
    p.add_argument('--threads', type=int, default=10)
    generate(p.parse_args())
