"""Evaluate the shared parent encoder on complete legal sets."""
import json
import sys
import numpy as np
import torch
from base import OUT
from contextual import TurnModel,features
from evaluate import panels,grade
from predict import choose
from fresh import games
from prepare import dataset
from score import context
from doubling import evaluations


def parents(suite):
    entries = games() if suite=="fresh" else dataset(suite)["decisions"]
    rows = [r for r in entries if r["kind"]=="checker"]
    return features(np.array([r["board"] for r in rows],np.int8),
                    np.array([r["dice"] for r in rows],np.int8),
                    np.array([context(r) for r in rows],np.int16))


@torch.no_grad()
def evaluate(tag,suffix):
    name = tag+"_"+suffix
    c = torch.load(OUT/f"{name}.pt",map_location="cpu",weights_only=True)
    model = TurnModel(c["adapt"])
    model.load_state_dict(c["net"])
    model.cuda().eval()
    out = dict(step=c["step"])
    ce = evaluations("large_1")
    for suite,x,n,loss,p in panels():
        source = np.load(OUT/f"{tag}_{suite}.npz")
        values = np.column_stack([source[k] for k in ("solo","turn","all")])
        q = parents(suite)
        assert len(q)==len(n)
        scores = []
        j = 0
        for i in range(0,len(n),512):
            lengths = n[i:i+512]
            idx = np.repeat(np.arange(len(lengths)),lengths)
            sl = slice(j,j+len(idx))
            scores.append(model(torch.from_numpy(q[i:i+512]).cuda(),
                                torch.as_tensor(x[sl].copy(),device="cuda").float(),
                                torch.from_numpy(values[sl]).cuda(),
                                torch.from_numpy(idx).cuda()).cpu().numpy())
            j += len(idx)
        v = np.concatenate(scores)
        assert len(v)==len(x) and np.isfinite(v).all()
        np.save(OUT/f"{name}_{suite}.npy",v)
        error = loss[choose(v,n)]
        for group in ([suite,"filtered"] if suite=="fresh" else [suite]):
            row = grade(p,error,ce[suite],group=="filtered")
            print(name,group,row,flush=True)
            out[group] = row
    (OUT/f"results_{name}.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    evaluate(*sys.argv[1:])
