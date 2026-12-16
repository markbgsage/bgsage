"""New dice, frozen ensemble against S13. No training on the results."""
import json
import numpy as np
from base import OUT,DATA
from fresh import games
from score import cpp,money
from bgsage import DirectCubefulAnalyzer
from final_score import interval


def run():
    folder = OUT/"new_dice"
    folder.mkdir(exist_ok=True)
    tag = "large_1_wide_1_large_1"
    policy = np.load(OUT/f"{tag}_fresh.npz")["turn"]
    turns = [d for d in games() if d["kind"]=="checker"]
    valid = np.load(DATA/"fresh_novel.npz")["play"]
    n = np.load(OUT/"fresh.npz")["lens"]
    starts = np.cumsum(n)-n
    plain = money.SageBot(eval_level="1ply",model="stage13",parallel_threads=1)
    diff = []
    for i in np.flatnonzero(valid):
        d = turns[i]
        args = (d["board"],*d["dice"],d["cube_value"],d["cube_owner"])
        a = list(plain.checker_play(*args)[0].board)
        legal = cpp.possible_moves(*args[:3])
        assert len(legal)==n[i]
        b = list(legal[policy[starts[i]:starts[i]+n[i]].argmax()])
        if a!=b:
            diff.append((int(i),a,b))
    rng = np.random.default_rng(8919104)
    sample = rng.choice(len(diff),min(96,len(diff)),replace=False)
    print("checker turns",int(valid.sum()),"disagreements",len(diff),"sample",len(sample),flush=True)
    engine = DirectCubefulAnalyzer(model="stage13",eval_level="rollout",n_trials=36,
                                  truncation_depth=0,decision_ply=1,parallel_threads=1,
                                  filter_max_moves=1,filter_threshold=0.)
    result = []
    for j in sample:
        i,a,b = diff[j]
        d = turns[i]
        path = folder/f"r36_{i}.json"
        if not path.exists():
            engine.set_seed(8504000+i)
            moves = engine.checker_play(d["board"],*d["dice"],d["cube_value"],d["cube_owner"],
                                        force_boards=[a,b])
            equity = {tuple(m.board):m.equity for m in moves if m.std_error is not None}
            path.write_text(json.dumps([a,b,equity[tuple(a)],equity[tuple(b)]]))
        pa,pb,old,new = json.loads(path.read_text())
        assert pa==a and pb==b
        result.append((d["seed"],old-new))
        if len(result)%16==0:
            print("rolled",len(result),flush=True)
    # Uniform sample of disagreements. Remaining matched decisions have zero change.
    seeds,delta = np.array(result).T
    _,idx = np.unique(seeds,return_inverse=True)
    freq = len(diff)/int(valid.sum())
    bounds = interval(np.bincount(idx,weights=delta*freq)[:,None],np.bincount(idx))[0]
    stats = dict(teacher=tag,n=int(valid.sum()),disagreements=len(diff),sample=len(sample),
                 trials=36,games=len(set(seeds)),delta=500*delta.mean()*freq,
                 ci_fixed_disagreement_rate=bounds,wins=int((delta<0).sum()),losses=int((delta>0).sum()))
    print(stats,flush=True)
    (OUT/"new_dice.json").write_text(json.dumps(stats,indent=2))


if __name__=="__main__":
    run()
