"""Shared board-encoding adaptation. Each export has the original int8 player architecture."""
import argparse
import json

import numpy as np
import torch
from contrast import load
from native_train import cube_contexts, cube_values, cube_loss, preference_loss, fit_loss
from prepare import LOCAL
from reply_train import execute
from stems import Tune, Bank

B, C = 768, 512


@torch.no_grad()
def bank(model, x, ids):
    x, ids = x.reshape(-1,320), ids.reshape(-1).clamp_max(28)
    pre = torch.empty(len(x),320, device=x.device)
    for i in range(0,len(x),8192):
        sl = slice(i,i+8192)
        pre[sl] = model.precompute(x[sl], ids[sl])
    return pre


@torch.no_grad()
def prepare():
    base = Tune().cuda()
    for tag in ("val","pairs",*range(10,4,-1)):
        x,s,y,t,m,i = load([tag], True)
        # Masked rows do not contribute to the supervised objective.
        i = i.clamp_max(28)
        p = bank(base,x,i)
        arrays = [v.cpu().numpy() for v in (x,i,p.view(len(i),3,-1),s,y,t,m)]
        np.savez(LOCAL / f"stem_{tag}.npz", **dict(zip("xipsytm",arrays)))
        print("prepared",tag,flush=True)

    rng = np.random.default_rng(10834)
    for r in range(10,4,-1):
        rng.choice(len(np.load(LOCAL / f"unl{r}.npz")["lens"]), 140000, replace=False)
    src = np.load(LOCAL / "unl_cube.npy", mmap_mode="r")
    idx = np.sort(rng.choice(len(src),600000,replace=False))
    d = np.load(LOCAL / "fixed_cube.npz")
    np.testing.assert_array_equal(src[idx,-23:],d["ctx"])
    keep = np.flatnonzero(d["ctx"][:,15]==1)[32768:]
    keep = keep[d["ids"][keep]<29]
    x = torch.from_numpy(src[idx[keep]]).cuda()
    i = torch.from_numpy(d["ids"][keep]).cuda()
    p = bank(base,x,i)
    np.savez(LOCAL / "stem_cube.npz", x=x.cpu().numpy(),i=i.cpu().numpy(),p=p.cpu().numpy(),
             y=d["y"][keep],t=d["teacher"][keep])
    print("prepared cube",len(keep),flush=True)


def fetch(tags):
    files = [np.load(LOCAL / f"stem_{tag}.npz") for tag in tags]
    return {k: torch.from_numpy(np.concatenate([f[k] for f in files])).cuda()
            for k in files[0].files}


def fit(arm, d, c, val, steps):
    torch.manual_seed(961)
    rank = 16 if arm=="factor" else 0
    model = Tune(rank).cuda()
    lr = torch.tensor(.000001,device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, capturable=True, fused=True)
    rows = torch.empty(B,dtype=torch.long,device="cuda")
    cubes = torch.empty(C,dtype=torch.long,device="cuda")
    extra = len(np.load(LOCAL / "stem_pairs.npz")["s"])
    count = len(d["s"])-extra
    history = []
    quant = arm!="smooth"

    def sample():
        rows[:576].random_(count)
        rows[576:].random_(count, count+extra)
        cubes.random_(len(c["x"]))

    def step():
        opt.zero_grad(set_to_none=True)
        x = torch.cat((d["x"][rows].flatten(0,1), c["nd"][cubes], c["tk"][cubes]))
        i = torch.cat((d["i"][rows].flatten(),c["i"][cubes],c["i"][cubes]))
        p = torch.cat((d["p"][rows].flatten(0,1),c["p"][cubes],c["p"][cubes]))
        raw = model(x,i,p,quant)
        pred = -raw[:3*B].view(B,3)
        q = cube_values(raw[3*B:], c["x"][cubes,-23:])
        y = torch.lerp(d["y"][rows],d["t"][rows],.35)
        value = torch.lerp(c["y"][cubes],c["t"][cubes],.35)
        play = preference_loss(pred,y,d["m"][rows],d["s"][rows])
        cube = cube_loss(q,value)
        loss = play+.22*cube+.025*(fit_loss(pred-d["s"][rows],.03)*d["m"][rows]).mean()
        loss.backward()
        opt.step()
        return torch.stack([play.detach(),cube.detach()])

    @torch.no_grad()
    def record(t, vals):
        v = val
        pred = -model(v["x"].flatten(0,1), v["i"].flatten(), v["p"].flatten(0,1)).view(-1,3)
        score = preference_loss(pred,v["y"],v["m"],v["s"]).item()
        best = pred.masked_fill(~v["m"],-torch.inf).argmax(1, True)
        diff = (v["y"][:,:1]-v["y"].gather(1,best)).sum().item()*500/14042
        row = dict(step=t, loss=score, delta=diff)
        print(arm, row, flush=True)
        if t and (len(history)==1 or score<min(r["loss"] for r in history[1:])):
            Bank().export(model.edit(),LOCAL / f"native_stem_{arm}.dcfn")
        history.append(row)
        (LOCAL / f"stem_{arm}.json").write_text(json.dumps(history, indent=2))

    record(0,[])
    execute(step,sample,lr,.00012 if rank else .000014,steps,steps//8,record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--steps",type=int,default=2400)
    parser.add_argument("arms",nargs="*",choices=["factor","full","smooth"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.prepare:
        prepare()
        torch.cuda.empty_cache()
    if args.arms:
        val = fetch(["val"])
        d = fetch([*range(10,4,-1),"pairs"])
        c = fetch(["cube"])
        nd,tk = cube_contexts(c["x"][:,-23:])
        c["nd"],c["tk"] = [torch.cat((c["x"][:,:297],ctx),1) for ctx in (nd,tk)]
        for arm in args.arms:
            fit(arm,d,c,val,args.steps)
