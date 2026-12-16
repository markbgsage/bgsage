"""Independent legal-move generation, padded model inference and official PR."""
import argparse
import json

import numpy as np
import torch
from base import OUT
from score import money,cpp,context
from teacher import restore
from doubling import load_cube
from prepare import dataset,encode,on_roll
from cube import actions


@torch.no_grad()
def decide(batch,nets,cubes):
    # Input contains only boards, dice and cube state.
    check = [(b,d,c) for b,d,c in batch if d]
    offers = [(b,c) for b,d,c in batch if not d]
    if check:
        legal = [cpp.possible_moves(b,*d) for b,d,c in check]
        n = np.array(list(map(len,legal)))
        assert n.min()>0
        post = np.array([m for moves in legal for m in moves],np.int8)
        ctx = np.repeat(np.array([c for b,d,c in check],np.int16),n,axis=0)
        x = torch.from_numpy(encode(post,ctx).astype(np.float16)).cuda().float()
        length = torch.from_numpy(n).cuda()
        col = torch.arange(int(n.max()),device="cuda")[None,:]
        valid = col<length[:,None]
        rows = (length.cumsum(0)-length)[:,None]+col*valid
        scores = []
        for net in nets:
            z,v = net.embed(x)
            values = v[rows].masked_fill(~valid,-torch.inf)
            top = values.topk(min(6,values.shape[1]),1).indices
            near = torch.zeros_like(valid).scatter_(1,top,True)&valid
            scores.append(net.read(z[rows],v[rows],near))
        score = torch.stack(scores).mean(0).masked_fill(~valid,-torch.inf)
        pick = score.argmax(1).tolist()
        moves = iter([m[i] for m,i in zip(legal,pick,strict=True)])
    if offers:
        b,c = zip(*offers)
        inp = torch.from_numpy(on_roll(np.array(b,np.int8),np.array(c,np.int16))).cuda()
        v = torch.stack([cube(inp) for cube in cubes]).mean(0).cpu().numpy()
        doubles,takes = actions(v)
        answers = iter([money.CubeAssessment(bool(d),bool(t)) for d,t in zip(doubles,takes,strict=True)])
    return [next(moves) if dice else next(answers) for _,dice,_ in batch]


class OneDecision:
    def __init__(self,answer):
        self.answer = answer

    def checker_play(self,*args):
        return [money.CheckerCandidate(self.answer,0.)]

    def cube_action(self,*args):
        return self.answer


def replay(tags,ctags):
    nets = [restore(t).eval() for t in tags]
    cubes = [load_cube(t) for t in ctags]
    name = "_".join(tags+ctags)
    result = {}
    for suite in ("unlimited","pasko"):
        rows = dataset(suite)["decisions"]
        assessed,tiers = [],{}
        for i in range(0,len(rows),96):
            entries = rows[i:i+96]
            inputs = [(d["board"],d["dice"] if d["kind"]=="checker" else None,context(d)) for d in entries]
            for d,answer in zip(entries,decide(inputs,nets,cubes),strict=True):
                row = money._score_entry(OneDecision(answer),d)
                if not row:
                    raise ValueError(d["key"])
                assessed.append(row)
                tiers.setdefault(d.get("tier","all"),[]).append(row)
        full = money._aggregate(assessed)
        full["tiers"] = {k:{s:v for s,v in money._aggregate(rows).items() if s in
                           ("n_decisions","total_pr","checker_pr","cube_pr")} for k,rows in tiers.items()}
        result[suite] = full
        print(name,suite,full["total_pr"],full["blunders"],full["tiers"],flush=True)
    (OUT/f"checked_{name}.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags",nargs="+")
    p.add_argument("--cubes",nargs="+",default=["large_1"])
    a = p.parse_args()
    torch.set_num_threads(1)
    replay(a.tags,a.cubes)
