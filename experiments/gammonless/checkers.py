"""Compare 1P recommendations on held-out games with paired full rollouts."""
import json
import random

import numpy as np

from fit import load
from train import BASE, MODES, DirectCubefulAnalyzer, rules


def main():
    seen = {tuple(r['board']) for r in load('train')}
    test = [r for r in load('test') if tuple(r['board']) not in seen]
    rng = random.Random(534)
    az = DirectCubefulAnalyzer(parallel_threads=1)
    teacher = DirectCubefulAnalyzer(eval_level='rollout', n_trials=144, parallel_threads=8)
    regrets = []
    with (BASE / 'checkers.jsonl').open('x') as out:
        for i, r in enumerate(test):
            dice = [rng.randint(1, 6), rng.randint(1, 6)]
            kw = rules(r['owner'])
            picks = []
            for mode in MODES:
                moves = az.checker_play(r['board'], *dice, gammonless=mode, **kw)
                picks.append(tuple(moves[0].board if moves else r['board']))
            if len(set(picks)) == 1:
                continue
            values = {}
            for board in dict.fromkeys(picks):
                teacher.set_seed(90500 + i)
                pm = teacher.post_move_analytics(list(board), gammonless='janowski', **kw)
                values[board] = pm.cubeful_equity
            scores = np.array([values[b] for b in picks])
            regrets.append(scores.max() - scores)
            print(json.dumps(dict(i=i, dice=dice, picks=picks, scores=scores.tolist())), file=out, flush=True)
    print('total', len(test), 'disputed', len(regrets), 'mean regret over all',
          np.sum(regrets, axis=0) / len(test))


if __name__ == '__main__':
    main()
