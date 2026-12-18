"""All 441 two-vs-two home-board pairs. Exact recursion, no beavers."""
import argparse
from functools import cache
from itertools import combinations_with_replacement, product

import numpy as np

from train import DirectCubefulAnalyzer
from bgsage import possible_moves


def board(x, y):
    return [0, *(x.count(i) for i in range(1, 7)), *([0]*12),
            *(-y.count(i) for i in range(6, 0, -1)), 0]


@cache
def children(x):
    rolls = []
    for i in range(1, 7):
        for j in range(1, i+1):
            plays = possible_moves(board(x, (6, 6)), i, j)
            sides = [tuple(k for k in range(1, 7) for _ in range(b[k])) for b in plays]
            rolls.append((1 if i == j else 2, sides))
    return rolls


@cache
def no_double(x, y, owner):
    return sum(n * max(1. if not z else -optimal(y, z, -owner) for z in plays)
               for n, plays in children(x)) / 36.


@cache
def optimal(x, y, owner):
    nd = no_double(x, y, owner)
    return nd if owner < 0 else max(nd, min(1., 2*no_double(x, y, -1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('stage13', 'stage14'), default='stage13')
    args = parser.parse_args()
    sides = list(combinations_with_replacement(range(1, 7), 2))
    for level in ('1ply', '2ply'):
        a = DirectCubefulAnalyzer(model=args.model, eval_level=level)
        errors = []
        for x, y in product(sides, repeat=2):
            b = board(x, y)
            c = a.cube_action(b, gammonless=True, beaver=False)
            regular = a.cube_action(b, jacoby=False, beaver=False)
            np.testing.assert_allclose([c.equity_nd, c.equity_dt],
                                       [regular.equity_nd, regular.equity_dt], atol=1e-6)
            errors.append([c.equity_nd - no_double(x, y, 0), c.equity_dt - 2*no_double(x, y, -1)])
        print(level, len(errors), 'ND/DT RMSE', np.mean(np.square(errors), axis=0)**.5)


if __name__ == '__main__':
    main()
