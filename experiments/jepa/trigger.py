"""Skip auxiliary evaluation when the leading move is sufficiently clear."""
import json
import numpy as np
import torch

from compact import Compact, LIMIT, rerank
from freeze_data import recover
from prepare import flip, LOCAL
from panel_score import result
from trial_score import panels
from contrast import load


def play(net,x,s,valid,trigger):
    near = valid & (s>=s[:,:1]-LIMIT)
    active = (s[:,0]-s[:,1]<=trigger) & valid[:,1]
    need = near & active[:,None]
    output = np.zeros_like(s)
    ids = np.full_like(s,40,dtype=np.int32)
    a = x[need]
    owner = np.array([0,2,1])[a[:,297:300].argmax(1)]
    output[need],ids[need] = net.predict(flip(recover(a)),np.column_stack((1+(owner!=0),owner)))
    adjusted = rerank(s,output,ids,valid)
    return np.where(valid,adjusted,-np.inf).argmax(1),int(need.sum())


def run():
    net = Compact(LOCAL / "compact_joint.bin")
    x,s,_,_,valid = [v.cpu().numpy() for v in load(["val"])]
    # Fit the gate to decision changes alone, independent of reference regrets.
    # Keep 98% of observed switches on live unlimited development turns.
    use = (x[:,0,312]==1) & (x[:,0,318]==0)
    picks,_ = play(net,x[use],s[use],valid[use],LIMIT)
    switched = s[use][picks!=0]
    cutoff = float(np.quantile(switched[:,0]-switched[:,1],.98,method="higher"))
    data = dict(dev_n=int(use.sum()),dev_switches=len(switched),cutoff=cutoff)
    print(data,flush=True)
    for name,p in panels():
        old,n = play(net,p["x"],p["scores"],p["valid"],LIMIT)
        pick,m = play(net,p["x"],p["scores"],p["valid"],cutoff)
        row = result(p,pick)
        row.update(boards=m,previous=n,changed_vs_full=int((old!=pick).sum()))
        print(name,round(row["pr"],5),m,n,row["changed_vs_full"],flush=True)
        data[name] = row
    (LOCAL / "trigger.json").write_text(json.dumps(data,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
