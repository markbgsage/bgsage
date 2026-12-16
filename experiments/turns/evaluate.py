"""Complete accuracy tests. Frozen checker and cube choices, whole-game bootstrap."""
import argparse
import hashlib
import json
import numpy as np
import torch
from base import DATA,OUT
from predict import predict,choose
from teacher import restore
from prepare import encode
from score import cpp,context
from fresh import games
from final_score import interval


def fresh():
    path = OUT/"fresh.npz"
    if not path.exists():
        boards,ctx,errors,n = [],[],[],[]
        for d in games():
            if d["kind"]!="checker":
                continue
            moves = cpp.possible_moves(d["board"],*d["dice"])
            answers = {tuple(a["board"]):a["equity"] for a in d["moves"]}
            assert set(answers)==set(map(tuple,moves))
            errors.extend(max(answers.values())-answers[tuple(m)] for m in moves)
            n.append(len(moves))
            ctx.extend([context(d)]*len(moves))
            boards.extend(moves)
        np.savez(path,x=encode(np.array(boards,np.int8),np.array(ctx,np.int16)).astype(np.float16),
                 lens=n,regret=errors)
    f = np.load(path)
    return f["x"],f["lens"],f["regret"]


def panels():
    for name in ("unlimited","pasko","fresh"):
        if name=="fresh":
            x,n,loss = fresh()
        else:
            p = np.load(DATA/f"{name}.npz")
            x,n,loss = np.load(DATA/f"{name}.npy",mmap_mode="c"),p["lens"],p["regret"]
        panel = np.load(DATA/f"panel_{name}.npz")
        assert len(x)==n.sum() and len(n)==len(panel["base"])
        yield name,x,n,loss,panel


def grade(p,e,ce=None,filtered=False):
    c,ref,seeds = p["cube"],p["base"],p["seed"]
    if ce is None:
        ce = c[:,2]
    if filtered:
        masks = np.load(DATA/"fresh_novel.npz")
        a,b = masks["play"],masks["cube"]
        e,ref,seeds,c,ce = e[a],ref[a],seeds[a],c[b],ce[b]
    counts = np.r_[np.ones(len(e)),c[:,1]]
    groups,idx = np.unique(np.r_[seeds,c[:,0]],return_inverse=True)
    delta = np.bincount(idx,weights=np.r_[e-ref,ce-c[:,2]])
    ci = interval(delta[:,None],np.bincount(idx,weights=counts))[0]
    return dict(n=int(counts.sum()),games=len(groups),checker=500*e.mean(),
                cube=500*ce.sum()/c[:,1].sum(),pr=500*(e.sum()+ce.sum())/counts.sum(),
                change=500*delta.sum()/counts.sum(),ci=ci,blunders=int((e>.08).sum()))


def run(tags,cube=None):
    nets = [restore(tag).eval() for tag in tags]
    name = "_".join(tags)
    ce = None
    if cube:
        from doubling import evaluations
        ce = evaluations(cube)
        name += "_"+cube
    results = {"models":{tag:hashlib.sha256((OUT/(tag+".pt")).read_bytes()).hexdigest() for tag in tags}}
    for suite,x,n,loss,p in panels():
        s = np.mean([predict(net,n,x=x) for net in nets],axis=0)
        assert np.isfinite(s).all()
        variants = dict(zip(("solo","turn","all"),s))
        if suite=="unlimited":
            base = np.load(DATA/"unlimited_base.npz")["s13"]
            variants["blend"] = .5*(base+s[1])
            np.testing.assert_allclose(loss[choose(base,n)],p["base"])
        keep = {}
        for tag,value in variants.items():
            idx = choose(value,n)
            err = loss[idx]
            keep[tag] = value
            for subgroup in ([suite,"filtered"] if suite=="fresh" else [suite]):
                row = grade(p,err,None if ce is None else ce[suite],subgroup=="filtered")
                results.setdefault(subgroup,{})[tag] = row
                print(name,subgroup,tag,round(row["pr"],5),round(row["checker"],5),flush=True)
        np.savez(OUT/f"{name}_{suite}.npz",**keep)
    (OUT/f"results_{name}.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("tags",nargs="+")
    p.add_argument("--cube")
    args = p.parse_args()
    run(args.tags,args.cube)
