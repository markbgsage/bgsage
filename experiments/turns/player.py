"""Single-turn legal-play interface for the unrestricted teachers."""
import argparse
import json
import numpy as np
import torch
from base import OUT
from teacher import restore
from doubling import load_cube
from prepare import dataset,encode,on_roll
from score import money,cpp
from cube import actions


class Player:
    """Unlimited Jacoby + beavers, rank scores only. No search."""
    def __init__(self,tags,cube,device="cpu"):
        self.device = device
        self.nets = [restore(t,device).eval() for t in tags]
        self.cubes = [load_cube(t,device) for t in cube.split("+")]

    @staticmethod
    def context(cv,owner):
        return [cv,("centered","player","opponent").index(owner),0,0,6,0]

    @torch.no_grad()
    def checker_play(self,board,die1,die2,cube_value=1,cube_owner="centered"):
        legal = cpp.possible_moves(board,die1,die2)
        if not legal:
            return []
        ctx = np.tile(np.array(self.context(cube_value,cube_owner),np.int16),(len(legal),1))
        inp = encode(np.array(legal,np.int8),ctx).astype(np.float16)
        x = torch.as_tensor(inp,device=self.device).float()
        values = []
        for net in self.nets:
            z,v = net.embed(x)
            mask = torch.zeros_like(v,dtype=torch.bool)
            mask[v.topk(min(len(v),6)).indices] = True
            values.append(net.read(z[None],v[None],mask[None])[0])
        rank = torch.stack(values).mean(0).cpu().tolist()
        return sorted([money.CheckerCandidate(b,q) for b,q in zip(legal,rank)],key=lambda m:-m.equity)

    @torch.no_grad()
    def cube_action(self,board,cube_value=1,cube_owner="centered"):
        if cube_owner=="opponent":
            raise ValueError("cannot offer an opponent-owned cube")
        ctx = np.array([self.context(cube_value,cube_owner)],np.int16)
        x = on_roll(np.array([board],np.int8),ctx)
        inp = torch.as_tensor(x,device=self.device)
        v = torch.stack([net(inp) for net in self.cubes]).mean(0)
        d,t = actions(v.cpu().numpy())
        return money.CubeAssessment(bool(d[0]),bool(t[0]))


def run(tags,cube):
    bot = Player(tags,cube)
    name = "_".join([*tags,cube])
    out = {}
    for suite in ("unlimited","pasko"):
        rows = []
        for i,d in enumerate(dataset(suite)["decisions"]):
            record = money._score_entry(bot,d)
            if not record or not record["scored"]:
                raise ValueError(d["key"])
            rows.append(record)
            if (i+1)%4000==0:
                print(suite,i+1,flush=True)
        result = money._aggregate(rows)
        print(suite,result["total_pr"],result["checker_pr"],result["cube_pr"],flush=True)
        out[suite] = result
        (OUT/f"official_{name}.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags",nargs="+")
    p.add_argument("--cube",default="large_1")
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.tags,args.cube)
