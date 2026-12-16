"""Share the pre-roll representation, then score sparse edits to the board.
A student learns from full turns. A second variant adapts the frozen
teacher using only search results for the queried moves.
"""
import json
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from base import DATA,OUT
from prepare import encode
from reply_train import execute
from teacher import Block


def features(b,dice,c):
    # Same orientation as each afterstate so a subtraction isolates changed points.
    parent = encode(b,c)
    pair = np.eye(6,dtype=np.float32)[np.sort(dice,axis=1)-1].reshape(len(b),12)
    return np.column_stack([parent,pair,np.zeros((len(b),4),np.float32)])


class TurnModel(nn.Module):
    """One shared pass, then a small gated network per candidate."""
    def __init__(self,adapt):
        super().__init__()
        self.adapt = adapt
        d = 64 if adapt else 256
        self.stem = nn.Linear(336,2*d)
        self.core = nn.Sequential(Block(d),Block(d)) if not adapt else nn.Identity()
        self.turn = nn.Linear(d,192)
        self.delta = nn.Linear(320,192,bias=False)
        self.out = nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1,bias=False))
        if adapt:
            nn.init.zeros_(self.out[-1].weight)
            self.trust = nn.Parameter(torch.zeros(2))

    def forward(self,p,x,values,groups=None):
        a,b = self.stem(p).chunk(2,-1)
        common = self.turn(self.core(a*F.silu(b)))
        if groups is None:
            h = common[:,None]
            parent = p[:,None,:320]
        else:
            h = common[groups]
            parent = p[groups,:320]
        # Use both changes in point occupancy and differences in tactical globals.
        delta = self.delta(x-parent)
        a,b,c = h.chunk(3,-1)
        u,v,w = delta.chunk(3,-1)
        score = self.out((a+u)*F.silu(b+v)+c*w).squeeze(-1)
        if self.adapt:
            solo,turn,all_moves = values.unbind(-1)
            aux = torch.stack((solo-turn,all_moves-turn),-1)
            score = turn+.02*score.tanh()+(aux*self.trust).sum(-1)
        return score


def source(tag,active):
    a = np.load(OUT/"parents.npz")
    b,d,c,n = [a[k] for k in ("b","dice","ctx","n")]
    base = np.cumsum(n)-n
    pred = np.load(OUT/f"mine_{tag}.npz")["pred"]
    records = json.loads((OUT/f"labels_{tag}.json").read_text())
    paired = json.loads((OUT/f"roll_{tag}.json").read_text()) if active else []
    rng = np.random.default_rng(67641)
    # Reserve by unique parent. Both arms use identical active validation turns.
    held = {r[0] for r in records[::5]}
    if active:
        records = [r for r in records if r[0] not in held]+[r for r in records if r[0] in held]
        t = np.array([r[0] for r in records])
        ii = np.array([r[1]+[r[1][0]]*(3-len(r[1])) for r in records])
        mask = np.arange(3)[None,:]<np.array([len(r[1]) for r in records])[:,None]
        y = np.array([r[2]+[r[2][0]]*(3-len(r[1])) for r in records],np.float32)
        lookup = {row[0]:j for j,row in enumerate(records)}
        for tid,move,eq in paired:
            if tid in held:
                continue
            j = lookup[tid]
            left,right = [records[j][1].index(i) for i in move]
            correction = np.clip((eq[0]-eq[1])-(y[j,left]-y[j,right]),-.04,.04)
            y[j,left] += .25*correction
            y[j,right] -= .25*correction
    else:
        t = np.array([i for i in range(len(n)) if i not in held]+sorted(held))
        # Keep the best six under the teacher and two random alternatives.
        ii,mask = [],[]
        for j in t:
            pos = np.arange(base[j],base[j]+n[j])
            sel = pos[(-pred[1,pos]).argsort()]
            valid = min(8,len(sel))
            if len(sel)>8:
                rng.shuffle(sel[6:])
            ii.append(np.resize(sel,8))
            mask.append(np.arange(8)<valid)
        ii,mask = np.array(ii),np.array(mask)
        y = pred[1,ii]
    assert ((ii>=base[t,None])&(ii<base[t,None]+n[t,None])).all()
    valid = len(t)-len(held)
    x = encode(a["post"][ii.ravel()],np.repeat(c[t],ii.shape[1],axis=0)).reshape(*ii.shape,320)
    fields = [features(b[t],d[t],c[t]),x,pred.T[ii],mask,y]
    print("turns",valid,"dev",len(held),"paired",sum(r[0] not in held for r in paired),flush=True)
    data = [torch.from_numpy(v).cuda() for v in fields]
    return [v[:valid] for v in data],[v[valid:] for v in data]


def errors(score,y,mask):
    diff = score-y
    gap = y.masked_fill(~mask,-torch.inf).amax(1,True)-y
    w = mask/(1+gap.clamp_min(0)*12)
    diff = diff-(diff*w).sum(1,True)/w.sum(1,True)
    e = F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.018,reduction="none")
    return (e*w).sum()/w.sum()


def fit(tag,adapt):
    torch.manual_seed(7390)
    suffix = "adapt" if adapt else "student"
    train,val = source(tag,adapt)
    net = TurnModel(adapt).cuda()
    lr = torch.tensor(.00001,device="cuda")
    opt = torch.optim.AdamW(net.parameters(),lr=lr,capturable=True,fused=True)
    sample = torch.empty(192 if adapt else 768,dtype=torch.long,device="cuda")
    history = []

    def step():
        opt.zero_grad(set_to_none=True)
        p,x,v,m,y = [z[sample] for z in train]
        s = net(p,x,v)
        loss = errors(s,y,m)
        if adapt:
            loss = loss+.4*errors(s,v[:,:,1],m)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.25)
        opt.step()
        return loss.detach().reshape(1)

    @torch.no_grad()
    def record(t,metrics):
        p,x,v,m,y = val
        s = net(p,x,v)
        def regret(score):
            i = score.masked_fill(~m,-torch.inf).argmax(1,True)
            return 500*(y.masked_fill(~m,-torch.inf).amax(1)-y.gather(1,i).flatten()).mean().item()
        row = dict(step=t,loss=errors(s,y,m).item(),regret=regret(s),teacher=regret(v[:,:,1]))
        if not history or row["loss"]<min(r["loss"] for r in history):
            torch.save(dict(net=net.state_dict(),adapt=adapt,step=t),OUT/f"{tag}_{suffix}.pt")
        print(suffix,row,flush=True)
        history.append(row)
    if adapt:
        record(0,[])
    execute(step,lambda:sample.random_(len(train[0])),lr,.002 if adapt else .001,
            500 if adapt else 12500,50 if adapt else 1250,record)
    (OUT/f"{tag}_{suffix}.json").write_text(json.dumps(history,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--student",action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        fit(a.tag,not a.student)
