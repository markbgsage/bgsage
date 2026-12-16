"""Build offline 1P accuracy panels in native score order, independent of reference order."""
import hashlib
import json
import numpy as np
from prepare import LOCAL, dataset, encode, flip
from score import context, money
from freeze_data import BASE, extract
from bgsage import DirectCubefulAnalyzer
from fresh import games


class Player(money.SageBot):
    def __init__(self, path):
        self.eval_level = "1ply"
        self._analyzer = DirectCubefulAnalyzer(dcfn_path=str(path), eval_level="1ply",
                                               parallel_threads=1)

    def checker_play(self, board, die1, die2, cube_value, cube_owner):
        return self._analyzer.checker_play(board, die1, die2, cube_value=cube_value,
                                            cube_owner=cube_owner, jacoby=True, beaver=True)


def cache(name):
    data = games() if name=="fresh" else dataset(name)["decisions"]
    paired = LOCAL / "native_paired.dcfn"
    ref, model = Player(BASE), Player(paired)
    rows, states, values, errors, valid, base = [], [], [], [], [], []
    seed, cube, double, take, inputs, cstates = [], [], [], [], [], []
    for j, d in enumerate(data):
        group = d.get("seed", j)
        official = money._score_entry(ref, d)
        assert official
        if d["kind"]=="cube":
            marks = money._score_entry(model, d)["scored"]
            c = model._analyzer.cube_action(d["board"], cube_value=d["cube_value"],
                                            cube_owner=d["cube_owner"], jacoby=True, beaver=True)
            inputs.append(d["board"])
            cstates.append(context(d))
            cube.append([group, len(marks), sum(s["error"] for s in official["scored"]),
                         sum(s["error"] for s in marks), c.equity_nd, c.equity_dt,
                         d["equity_nd"], d["equity_dt"], d["equity_dp"]])
            double.append(d.get("has_double", False))
            take.append(d.get("has_take", False))
            continue
        seed.append(group)
        base.append(official["scored"][0]["error"])
        moves = model.checker_play(d["board"], *d["dice"], d["cube_value"], d["cube_owner"])
        answer = {tuple(m["board"]):m["equity"] for m in d["moves"]}
        assert len(moves)>=2 and len(answer)==len(moves)
        valid.append([True, True, len(moves)>=3])
        top = list(moves[:3])
        if len(top)==2:
            top.append(top[-1])
        rows.extend(list(m.board) for m in top)
        states.extend([context(d)]*3)
        errors.append([max(0, d["moves"][0]["equity"]-answer[tuple(m.board)]) for m in top])
        values.append([m.equity for m in top])
    from prepare import on_roll
    b = np.array(rows, np.int8)
    x = encode(b, np.array(states, np.int16)).reshape(-1, 3, 320)
    cx = on_roll(np.array(inputs, np.int8), np.array(cstates, np.int16))
    ids = extract(flip(b))["ids"].reshape(-1, 3)
    cube = np.array(cube)
    n = len(seed)+int(cube[:, 1].sum())
    pr = 500*(np.array(errors)[:, 0].sum()+cube[:, 3].sum())/n
    baseline = 500*(sum(base)+cube[:, 2].sum())/n
    if name!="fresh":
        known = json.loads((LOCAL.parent / "native_results.json").read_text())[name]
        np.testing.assert_allclose([baseline, pr], [known[t]["total_pr"] for t in ("S13","paired")])
    print(name, len(set(seed)), "groups", n, "decisions", baseline, pr, flush=True)
    np.savez(LOCAL / f"panel_{name}.npz", x=x, ids=ids, valid=valid, scores=values, y=errors,
             seed=seed, cube=cube, double=double, take=take, base=base, cx=cx,
             sha=hashlib.sha256(paired.read_bytes()).hexdigest())


if __name__ == "__main__":
    for name in ("unlimited", "pasko", "fresh"):
        cache(name)
