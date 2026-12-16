"""Frozen candidates only. Fresh full-game rollouts on novel checker disagreements."""
import json
import numpy as np
from prepare import LOCAL
from fresh import games
from compact import CompactBot
from panel import Player
from freeze_data import BASE
from bgsage import DirectCubefulAnalyzer
from final_score import interval

N = 108


def run():
    bot = CompactBot("joint")
    base = Player(BASE)
    cutoff = json.loads((LOCAL / "trigger.json").read_text())["cutoff"]
    analyzer = DirectCubefulAnalyzer(model="stage13",eval_level="rollout",parallel_threads=1,
                                    n_trials=N,truncation_depth=0,decision_ply=1,filter_max_moves=1,
                                    filter_threshold=0.)
    ds = [d for d in games() if d["kind"]=="checker"]
    mask = np.load(LOCAL / "fresh_novel.npz")["play"]
    folder = LOCAL / "rollout_check"
    folder.mkdir(exist_ok=True)
    groups = {}
    rows = []
    for i in np.flatnonzero(mask):
        d = ds[i]
        seed = d["seed"]
        slot = groups.setdefault(seed,[0,0.,0.,0.])
        slot[0] += 1
        args = (d["board"],*d["dice"],d["cube_value"],d["cube_owner"])
        plain = base.checker_play(*args)
        paired = bot.native.checker_play(*args)
        full = bot.checker_play(*args)[0]
        narrow = full if paired[0].equity-paired[1].equity<=cutoff else paired[0]
        proposals = [tuple(m.board) for m in (plain[0],paired[0],full,narrow)]
        selected = list(dict.fromkeys(proposals))
        if len(selected)==1:
            continue
        path = folder / f"r{N}_{i}.json"
        if not path.exists():
            analyzer.set_seed(302655+int(i))
            moves = analyzer.checker_play(*args,force_boards=[list(b) for b in selected])
            estimated = {tuple(m.board):m.equity for m in moves if m.std_error is not None}
            assert all(b in estimated for b in selected)
            path.write_text(json.dumps([dict(board=b,eq=estimated[b]) for b in selected]))
        eq = {tuple(m["board"]):m["eq"] for m in json.loads(path.read_text())}
        gain = np.array([eq[b]-eq[proposals[0]] for b in proposals[1:]])
        for j,g in enumerate(gain,1):
            slot[j]+=g
        rows.append(gain)
        if len(rows)%10==0 or len(rows)==1:
            print(len(rows),"disagreement positions",flush=True)
    grouped = np.array(list(groups.values()))
    gains = np.stack(rows)
    ci = interval(-grouped[:,1:],grouped[:,0])
    result = dict(positions=int(mask.sum()),trials=N,union=len(rows))
    for i,tag in enumerate(("paired","compact_joint","gated")):
        result[tag] = dict(delta=-500*gains[:,i].sum()/mask.sum(),interval=ci[i],
                           positive=int((gains[:,i]>0).sum()),negative=int((gains[:,i]<0).sum()))
    print(result,flush=True)
    (LOCAL / "rollout_check.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    run()
