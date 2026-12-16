"""Update an unrestricted teacher on active labels with replay of the original corpus."""
import argparse
import copy
import json
import numpy as np
import torch
from base import OUT,DATA
from contextual import source
from teacher import restore,validate,objective
from reply_train import execute,checker_data,validation
from reply_model import unpack,point_lookup


def refine(tag,active,steps):
    torch.manual_seed(497838)
    name = tag+("_search" if active else "_replay")
    net = restore(tag)
    config = torch.load(OUT/(tag+".pt"),map_location="cpu",weights_only=True)["config"]
    ema = copy.deepcopy(net).requires_grad_(False)
    src,dst = list(net.parameters()),list(ema.parameters())
    train,hold = source("large_1",True)
    _,ax,_,am,ay = train
    # Reuse 6-slot kernel. Padded alternatives never participate.
    ax = torch.cat([ax,ax],1)
    am = torch.cat([am,torch.zeros_like(am)],1)
    ay = torch.cat([ay,ay],1)
    val = validation()
    names = ["unl10","extra9","unl8","extra7","extra6","unl5"]
    tok,aux,y,offset,n = checker_data(names)
    col = torch.arange(6,device="cuda")[None]
    lut = point_lookup("cuda")
    batch = torch.empty(1024,dtype=torch.long,device="cuda")
    query = torch.empty(24,dtype=torch.long,device="cuda")
    lr = torch.tensor(.000001,device="cuda")
    opt = torch.optim.AdamW(net.parameters(),lr=lr,capturable=True,fused=True)
    history = []

    def sample():
        batch.random_(len(n))
        query.random_(len(ax))

    def step():
        opt.zero_grad(set_to_none=True)
        m = col<n[batch,None]
        idx = offset[batch,None]+col*m
        x = unpack(tok[idx],aux[idx].float(),lut)
        target = y[idx]
        if active:
            m = torch.cat([m[:-24],am[query]])
            x = torch.cat([x[:-24],ax[query]])
            target = torch.cat([target[:-24],ay[query]])
        # Improve precision of predictions of differences between near-equal moves.
        with torch.autocast("cuda",torch.float16,cache_enabled=False):
            z,_ = net.embed(x)
        v = net.value(z.float()).squeeze(-1)
        s = net.read(z.float(),v,m)
        loss = (objective(s,target,m)+.45*objective(v,target,m)).mean()
        (loss*128).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.35*128)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(dst,src,.007)
        return loss.detach().reshape(1)

    @torch.no_grad()
    def record(t,metrics):
        loss,dev,solo = validate(ema,val)
        _,x,_,m,y0 = hold
        z,v = ema.embed(x)
        s = ema.read(z,v,m)
        err = y0.masked_fill(~m,-torch.inf).amax(1)-y0.gather(1,s.masked_fill(~m,-torch.inf).argmax(1,True)).flatten()
        row = dict(step=t,loss=loss,dev=dev,solo=solo,held_search=500*err.mean().item())
        if not history or loss<min(r["loss"] for r in history):
            torch.save(dict(net=ema.state_dict(),config=config,step=t),OUT/(name+".pt"))
        print(name,row,flush=True)
        history.append(row)
        (OUT/(name+".json")).write_text(json.dumps(history,indent=2))

    record(0,[])
    execute(step,sample,lr,.00011,steps,steps//8,record)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--control",action="store_true")
    parser.add_argument("--steps",type=int,default=9600)
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        refine(a.tag,not a.control,a.steps)
