"""Fit a small, owner-specific residual readout on frozen Stage 13 values."""
import argparse
import json

import numpy as np

from train import BASE, MODES, DirectCubefulAnalyzer, rules
from bgsage import check_game_over


def load(name):
    with (BASE / (name + '.jsonl')).open() as stream:
        return [row for row in map(json.loads, stream) if not check_game_over(row['board'])]


def predict(az, row, mode):
    c = az.cube_action(row['board'], gammonless=mode, **rules(row['owner']))
    return c.equity_nd, c.equity_dt / 2


def features(rows):
    az = DirectCubefulAnalyzer(parallel_threads=1)
    data = []
    for row in rows:
        dead = az.cube_action(row['board'], away1=1, away2=1, is_crawford=True).equity_nd
        jan = predict(az, row, 'janowski')
        zero = predict(az, row, 'zero_price')
        for i, owner in enumerate((row['owner'], 'opponent')):
            data.append((row['game'], ['centered', 'player', 'opponent'].index(owner),
                         dead, jan[i], zero[i], row['target'][i]))
    game, owner, d, j, z, y = np.array(data).T
    # Bound the contribution of a second, out-of-distribution prediction.
    tail = 1 - np.abs(d)
    x = np.column_stack((j-d, tail, tail*d, tail*np.abs(d), np.clip(z-j, -.2, .2)))
    return game, owner, x, j, y


def fit(rows):
    game, owner, x, j, y = features(rows)
    for k in range(3):
        group = owner == k
        for size in (4, 5):
            train = group & (game % 5 != 0)
            valid = group & ~train
            def solve(idx):
                a = x[idx, :size]
                return np.linalg.solve(a.T @ a + .1*np.eye(size), a.T @ (y[idx] - j[idx]))
            err = j[valid] - y[valid]
            print(k, size, 'validation RMSE Janowski vs fit',
                  np.round([np.mean(err**2)**.5, np.mean((err+x[valid, :size] @ solve(train))**2)**.5], 6))
            print('full fit', ', '.join(f'{v:.8f}f' for v in solve(group)))


def score(rows, depth):
    az = DirectCubefulAnalyzer(eval_level=f'{depth}ply', parallel_threads=1)
    y = np.array([r['target'] for r in rows])
    print('positions', len(rows), 'races', sum(r['race'] for r in rows))
    for mode in MODES:
        pred = np.array([predict(az, r, mode) for r in rows])
        rmse = np.mean((pred-y)**2, axis=0)**.5
        def gaps(a):
            return np.minimum(1, 2*a[:, 1]) - a[:, 0]
        missed = np.where((gaps(pred) > 0) != (gaps(y) > 0), np.abs(gaps(y)), 0)
        take = np.where((pred[:, 1] > .5) != (y[:, 1] > .5), np.abs(2*y[:, 1]-1), 0)
        print(depth, mode, 'RMSE ND/T', rmse, 'mean offer/take regret', missed.mean(), take.mean())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--test', action='store_true')
    args = p.parse_args()
    train = load('train')
    if args.test:
        seen = {tuple(row['board']) for row in train}
        test = [row for row in load('test') if tuple(row['board']) not in seen]
        for depth in (1, 2):
            score(test, depth)
    else:
        print('training positions', len(train))
        fit(train)
