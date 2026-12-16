"""Fit a rounded network for use only on the strongest few one-ply alternatives."""
import json

import torch
import torch.nn.functional as F

from contrast import load, weighted_mean
from native_train import fit_loss
from prepare import LOCAL
from reply_train import execute
from student_score import model, quantize


def fake(x):
    return x+(quantize(x)-x).detach()


def simulate(net,x):
    def linear(layer,a):
        return F.linear(fake(a),fake(layer.weight),layer.bias)
    w = net.stem.weight
    w = w+(w.half().float()-w).detach()
    a,b = F.linear(F.pad(x[...,:283],(0,5)),w,net.stem.bias).chunk(2,-1)
    h = a*b.relu()
    z = linear(net.proj,h)
    a,b = linear(net.up,z).chunk(2,-1)
    z = z+linear(net.down,a*b.relu())
    a,b = linear(net.gate,torch.cat([z,h,F.pad(x[...,297:],(0,9))],-1)).chunk(2,-1)
    return net.out(a*b.relu()).squeeze(-1)


def fit(arm, main, pairs, val):
    torch.manual_seed(8204)
    net = model("value").cuda()
    lr = torch.tensor(.000001,device="cuda")
    opt = torch.optim.AdamW(net.parameters(),lr=lr,capturable=True,fused=True)
    data = [torch.cat((a,b)) for a,b in zip(main,pairs)]
    ids = torch.empty(2048,dtype=torch.long,device="cuda")
    history = []
    alpha = .22

    def sample():
        ids[:1792].random_(len(main[0]))
        ids[1792:].random_(len(main[0]),len(data[0]))

    def objective(items,learn):
        x,base,y,t,mask = items
        v = simulate(net,x.float())
        def center(z):
            return z-weighted_mean(z.unsqueeze(-1),mask).squeeze(-1)
        target = torch.lerp(y,t,.35) if learn else y
        adj = (alpha*center(v-base)).clamp(-.035,.035)
        score = base+adj
        err = fit_loss(center(score-target),.016)
        if learn:
            direct = fit_loss(center(v-target),.02)
            if arm=="qat":
                err = direct
            else:
                err = err+.06*direct
            err = err+.005*fit_loss(v-target,.08)
        return (err*mask).sum()/mask.sum(),score

    def step():
        opt.zero_grad(set_to_none=True)
        loss,_ = objective([a[ids] for a in data],True)
        loss.backward()
        opt.step()
        return loss.detach().reshape(1)

    @torch.no_grad()
    def record(t,metrics):
        loss,score = objective(val,False)
        choice = score.masked_fill(~val[-1],-torch.inf).argmax(1,True)
        delta = (val[2][:,:1]-val[2].gather(1,choice)).sum().item()*500/14042
        row = dict(step=t,loss=loss.item(),delta=delta)
        print(arm,row,flush=True)
        if not history or loss.item()<min(r["loss"] for r in history):
            torch.save(dict(weights=net.state_dict(),step=t),LOCAL / f"student_{arm}_2.pt")
        history.append(row)

    record(0,[])
    execute(step,sample,lr,.00015,4800,600,record)
    (LOCAL / f"polish_{arm}.json").write_text(json.dumps(history,indent=2))


if __name__=="__main__":
    data = [load(tags) for tags in (list(range(10,4,-1)),["pairs"],["val"])]
    for arm in ("qat","joint"):
        fit(arm,*data)
