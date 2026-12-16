"""Spend search on active disagreements. Never used by the player."""
import argparse
import json
import numpy as np
from base import OUT
from bgsage import DirectCubefulAnalyzer


def proposals(n,score,pred,order):
    start = np.cumsum(n)-n
    result = []
    for t in order:
        i = start[t]
        values = pred[:,i:i+n[t]]
        opts = [0,values[1].argmax(),values[0].argmax(),values[2].argmax(),1]
        # Draw a diverse challenger occasionally. Use the model only for
        # allocation. Only the reference search supplies action values.
        opts = list(dict.fromkeys(map(int,opts)))
        result.append([i+j for j in opts[:3]])
    return result


def run(tag,count,trials):
    p = np.load(OUT/"parents.npz")
    b,d,ctx,n,post,s = [p[k] for k in ("b","dice","ctx","n","post","score")]
    a = np.load(OUT/f"mine_{tag}.npz")
    order = a["order"][:count]
    opts = proposals(n,s,a["pred"],order)
    bot = DirectCubefulAnalyzer(model="stage13",eval_level="3ply",parallel_threads=1,
                                filter_max_moves=1,filter_threshold=0.)
    folder = OUT/f"labels_{tag}"
    folder.mkdir(exist_ok=True)
    def evaluate(t,ii,model):
        cv,owner = ctx[t,:2]
        boards = post[ii].tolist()
        rows = model.checker_play(b[t].tolist(),*map(int,d[t]),int(cv),
                                  ("centered","player","opponent")[owner],
                                  force_boards=boards,jacoby=True,beaver=True)
        result = {tuple(r.board):r for r in rows}
        selected = [result[tuple(v)] for v in boards]
        if model is bot:
            assert all(r.eval_level.startswith("3") for r in selected),[r.eval_level for r in selected]
        else:
            assert all(r.std_error is not None for r in selected)
        return [r.equity for r in selected]

    rows = []
    for j,(t,ii) in enumerate(zip(order,opts,strict=True)):
        path = folder/f"turn_{int(t)}.json"
        if not path.exists():
            vals = evaluate(t,ii,bot)
            path.write_text(json.dumps([list(map(int,ii)),vals]))
        picked,vals = json.loads(path.read_text())
        assert picked==ii
        rows.append((int(t),picked,vals))
        if j in (0,31) or (j+1)%512==0:
            print("3ply",j+1,"changes",sum(np.argmax(r[2])!=0 for r in rows),flush=True)
    (OUT/f"labels_{tag}.json").write_text(json.dumps(rows))
    if not trials:
        return
    # Narrow the live-cube simulation to the leading two after reanalysis.
    # Favor turns with a reversal, mixing in uncertain non-reversals.
    rng = np.random.default_rng(8232)
    priority = []
    for t,ii,vals in rows:
        k,l = np.argsort(-np.array(vals))[:2]
        gap = vals[k]-vals[l]
        if gap<.045:
            priority.append((rng.exponential()/(1+(k!=0)*3),t,[ii[k],ii[l]]))
    sim = DirectCubefulAnalyzer(model="stage13",eval_level="rollout",parallel_threads=1,
                                filter_max_moves=1,filter_threshold=0.,decision_ply=1,
                                truncation_depth=7,n_trials=36)
    records = []
    for _,t,ii in sorted(priority)[:trials]:
        sim.set_seed(983201+t)
        path = folder/f"roll_{int(t)}.json"
        if not path.exists():
            path.write_text(json.dumps([ii,evaluate(t,ii,sim)]))
        picked,vals = json.loads(path.read_text())
        assert picked==ii
        records.append((t,ii,vals))
        if len(records)%32==0:
            print("paired",len(records),flush=True)
    (OUT/f"roll_{tag}.json").write_text(json.dumps(records))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--count",type=int,default=4096)
    p.add_argument("--trials",type=int,default=128)
    a = p.parse_args()
    run(a.tag,a.count,a.trials)
