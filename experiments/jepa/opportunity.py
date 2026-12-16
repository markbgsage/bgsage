"""Fit tactical residuals without regenerating opponent moves or using evaluation panels."""
import json

import torch
from torch import nn
from torch.nn import functional as F

from prepare import LOCAL
from reply_train import execute
from contrast import load, weighted_mean
from native_train import fit_loss
from tactics import Masks


def context(x,s,mask):
    mean = weighted_mean(s.unsqueeze(-1),mask).expand_as(s.unsqueeze(-1))
    return torch.cat([x[...,196:283].float(),x[...,297:300].float(),mean],-1)


def features(x,s,mask,masks):
    events = masks.encode(x.reshape(-1,320)).reshape(*s.shape,21,48)
    return context(x,s,mask),events


class Opportunity(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.register_buffer("weights", Masks("cpu").weights)
        if mode=="roll":
            self.dice = nn.Linear(48,24)
        self.context = nn.Linear(91,32)
        self.mix = nn.Linear(32+(24 if mode=="roll" else 48),64)
        self.out = nn.Linear(32,1,bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self,ctx,events,mask):
        x = events.float()
        if self.mode=="roll":
            x = self.dice(x).relu()
        pooled = (self.weights[:,None]*x).sum(-2)
        # Remove the common features for the turn. No correction is possible
        # when the tactical opportunities are the same for all alternatives.
        relative = pooled-weighted_mean(pooled,mask)
        plan = self.context(weighted_mean(ctx,mask)).expand(*ctx.shape[:-1],32)
        a,b = self.mix(torch.cat([relative,plan],-1)).chunk(2,-1)
        val = self.out(a*b.relu())
        return .035*(val-weighted_mean(val,mask)).squeeze(-1).tanh()*mask


@torch.no_grad()
def prepare(tags):
    x,s,y,t,mask = load(tags)
    masks = Masks("cuda")
    cards = torch.empty(len(x),3,21,48,dtype=torch.bool,device="cuda")
    for start in range(0,len(x),4096):
        sl = slice(start,start+4096)
        cards[sl] = features(x[sl],s[sl],mask[sl],masks)[1]
    return context(x,s,mask),cards,s,y,t,mask


def train(mode, main, extra, val):
    torch.manual_seed(1204)
    model = Opportunity(mode).cuda()
    lr = torch.tensor(.00005,device="cuda")
    opt = torch.optim.AdamW(model.parameters(),lr=lr,capturable=True,fused=True)
    data = [torch.cat((a,b)) for a,b in zip(main,extra)]
    batch = torch.empty(2048,dtype=torch.long,device="cuda")
    history = []

    def sample():
        batch[:1792].random_(len(main[0]))
        batch[1792:].random_(len(main[0]),len(data[0]))

    def objective(items, teacher):
        ctx,events,s,y,t,mask = items
        target = torch.lerp(y,t,teacher)-s
        residual = target-weighted_mean(target.unsqueeze(-1),mask).squeeze(-1)
        pred = model(ctx,events,mask)
        loss = fit_loss(pred-residual,.015)
        return (loss*mask).sum()/mask.sum(),pred

    def step():
        opt.zero_grad(set_to_none=True)
        loss,_ = objective([a[batch] for a in data],.25)
        loss.backward()
        opt.step()
        return loss.detach().reshape(1)

    @torch.no_grad()
    def record(t,metrics):
        _,_,s,y,_,mask = val
        loss,p = objective(val,0.)
        choice = (s+p).masked_fill(~mask,-torch.inf).argmax(1,True)
        delta = (y[:,:1]-y.gather(1,choice)).sum().item()*500/14042
        row = dict(step=t,loss=loss.item(),delta=delta,changed=int((choice!=0).sum()))
        print(mode,row,flush=True)
        if not history or row["loss"] < min(r["loss"] for r in history):
            torch.save(model.state_dict(),LOCAL / f"chance_{mode}.pt")
        history.append(row)

    record(0,[])
    execute(step,sample,lr,.003,4000,500,record)
    (LOCAL / f"chance_{mode}.json").write_text(json.dumps(history,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    data = [prepare(tags) for tags in (list(range(10,4,-1)),["pairs"],["val"])]
    for mode in ("pool","roll"):
        train(mode,*data)
