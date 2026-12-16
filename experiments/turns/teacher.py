"""Large set-equivariant value teacher, with an independent candidate path."""
import argparse
import copy
import gc
import json
import math
import torch
from torch import nn
from torch.nn import functional as F

from base import DATA,OUT
from reply_model import point_lookup,unpack
from reply_train import checker_data,validation,execute


class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.up = nn.Linear(d,d*4)
        self.down = nn.Linear(d*2,d)
        nn.init.normal_(self.down.weight,std=.012)

    def forward(self,x):
        a,b = self.up(self.norm(x)).chunk(2,-1)
        return x+self.down(a*F.silu(b))


class Teacher(nn.Module):
    def __init__(self,d=256,blocks=5):
        super().__init__()
        self.stem = nn.Linear(320,4*d)
        self.proj = nn.Linear(2*d,d)
        self.body = nn.Sequential(*(Block(d) for _ in range(blocks)))
        self.value = nn.Linear(d,1)
        self.merge = nn.Linear(3*d,2*d)
        self.compare = nn.Sequential(Block(d),Block(d),nn.Linear(d,1))
        nn.init.zeros_(self.compare[-1].weight)
        nn.init.zeros_(self.compare[-1].bias)

    def embed(self,x):
        a,b = self.stem(x).chunk(2,-1)
        z = self.body(self.proj(a*F.silu(b)))
        return z,self.value(z.float()).squeeze(-1)

    def read(self,z,v,mask):
        # No candidate indices, ranks or source evaluator scores.
        weight = (.5*mask/mask.sum(1,True)+
                  .5*(v.detach().float().masked_fill(~mask,-torch.inf)/.04).softmax(1))
        pooled = (weight.unsqueeze(-1)*z.float()).sum(1,True)
        diff = z.float()-pooled
        a,b = self.merge(torch.cat([pooled.expand_as(diff),diff,pooled*diff],-1)).chunk(2,-1)
        shift = self.compare(a*F.silu(b)).float().squeeze(-1)
        return v.float()+shift-(shift*mask).sum(1,True)/mask.sum(1,True)

    def forward(self,x,mask):
        with torch.autocast(x.device.type,torch.bfloat16,enabled=x.is_cuda,cache_enabled=False):
            z,_ = self.embed(x)
        # Keep the final equity differences in FP32.
        v = self.value(z.float()).squeeze(-1)
        return self.read(z.float(),v,mask),v


def objective(score,y,mask):
    top = y.masked_fill(~mask,-torch.inf).amax(1,True)
    gap = top-y
    w = mask/(1+12*gap.clamp_min(0))
    e = score-y
    rel = e-(w*e).sum(1,True)/w.sum(1,True)
    def huber(x,beta):
        return F.smooth_l1_loss(x,torch.zeros_like(x),beta=beta,reduction="none")
    policy = (score.masked_fill(~mask,-torch.inf)/.024).softmax(1)
    return (((huber(rel,.025)+.035*huber(e,.1))*w).sum(1)/w.sum(1)+
            .16*(policy*gap).sum(1))


@torch.no_grad()
def validate(net,val):
    x,y,offset,n = val
    stats = []
    for ids in torch.arange(len(n),device=n.device).split(768):
        col = torch.arange(6,device=n.device)[None]
        m = col<n[ids,None]
        i = offset[ids,None]+col*m
        target = y[i]
        scores = net(x[i].float(),m)
        def regret(s):
            return 500*(target.masked_fill(~m,-torch.inf).amax(1)-
                        target.gather(1,s.masked_fill(~m,-torch.inf).argmax(1,True)).flatten())
        stats.append(torch.stack([objective(scores[0],target,m),*map(regret,scores)],1))
    return torch.cat(stats).mean(0).tolist()


def restore(tag,device="cuda"):
    c = torch.load(OUT / (tag+".pt"),weights_only=True,map_location="cpu")
    model = Teacher(**c["config"])
    model.load_state_dict(c["net"])
    return model.to(device)


def train(args):
    torch.manual_seed(args.seed)
    config = dict(d=args.width,blocks=args.depth)
    net = Teacher(**config).cuda()
    print("parameters",sum(p.numel() for p in net.parameters()),flush=True)
    val = validation()
    for phase,prefix in enumerate(("unl","extra")):
        if phase:
            net = restore(args.name+"_0")
        data = checker_data([f"{prefix}{i}" for i in range(10,4,-1)])
        fit(net,data,val,args,phase,config)
        del data
        gc.collect()
        torch.cuda.empty_cache()


def fit(net,data,val,args,phase,config):
    tag = args.name+"_"+str(phase)
    tok,aux,y,offset,n = data
    lr = torch.tensor(.00001,device="cuda")
    opt = torch.optim.AdamW(net.parameters(),lr=lr,capturable=True,fused=True)
    lut = point_lookup("cuda")
    col = torch.arange(6,device="cuda")[None]
    batch = torch.empty(args.batch,device="cuda",dtype=torch.long)
    history = []
    ema = copy.deepcopy(net).requires_grad_(False) if args.ema else net
    src,dst = list(net.parameters()),list(ema.parameters())
    def step():
        opt.zero_grad(set_to_none=True)
        mask = col<n[batch,None]
        i = offset[batch,None]+col*mask
        x = unpack(tok[i],aux[i].float(),lut)
        s,v = net(x,mask)
        loss = (objective(s,y[i],mask)+.55*objective(v,y[i],mask)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.35)
        opt.step()
        if args.ema:
            with torch.no_grad():
                torch._foreach_lerp_(dst,src,.007)
        return loss.detach().reshape(1)

    def record(t,m):
        loss,dev,solo = validate(ema,val)
        if not math.isfinite(loss):
            raise ArithmeticError("nonfinite validation")
        row = dict(step=t,train=m[0],loss=loss,dev=dev,solo=solo)
        if not history or loss < min(r["loss"] for r in history):
            torch.save(dict(net=ema.state_dict(),config=config,step=t),OUT / (tag+".pt"))
        history.append(row)
        (OUT / (tag+".json")).write_text(json.dumps(history,indent=2))
        print(tag,row,flush=True)
    execute(step,lambda: batch.random_(len(n)),lr,(.00065 if not phase else .00027)*args.rate,
            args.steps,max(1,args.steps//10),record)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name",default="large")
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--depth",type=int,default=5)
    p.add_argument("--steps",type=int,default=16000)
    p.add_argument("--batch",type=int,default=1024)
    p.add_argument("--seed",type=int,default=1579)
    p.add_argument("--ema",action="store_true")
    p.add_argument("--rate",type=float,default=1.)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        train(p.parse_args())
