"""Transfer large board encoder to no-double and accepted-double predictions."""
import argparse
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from base import DATA,OUT
from teacher import restore
from reply_train import execute
from cube import losses


class Double(nn.Module):
    def __init__(self,tag):
        super().__init__()
        net = restore(tag,"cpu")
        self.stem,self.proj,self.body = net.stem,net.proj,net.body
        self.v = nn.Linear(net.value.in_features,2)
        with torch.no_grad():
            scale = torch.tensor([-1.,-2.])
            self.v.weight.copy_(net.value.weight*scale[:,None])
            self.v.bias.copy_(net.value.bias*scale)

    def forward(self,x):
        a,b = self.stem(x).chunk(2,-1)
        return self.v(self.body(self.proj(a*F.silu(b))))


def criterion(out,y):
    def err(diff,t):
        return F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=t,reduction="none")
    def margin(v):
        return v[:,1].clamp_max(1.)-v[:,0]
    return (err(out-y,.06).mean()+err(margin(out)-margin(y),.025).mean()+
            .5*(err(out[:,1]-y[:,1],.035)/(1+8*(y[:,1]-1).abs())).mean())


def train(tag):
    torch.manual_seed(3970)
    x,y = [torch.from_numpy(np.load(DATA/f"unl_cube{k}.npy",mmap_mode="c")).cuda() for k in ("","_y")]
    print("cube",len(y),flush=True)
    net = Double(tag).cuda()
    lr = torch.tensor(.00001,device="cuda")
    opt = torch.optim.AdamW(net.parameters(),lr=lr,capturable=True,fused=True)
    sample = torch.empty(3072,dtype=torch.long,device="cuda")
    history = []
    start = 32768
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",torch.bfloat16,cache_enabled=False):
            a,b = net.stem(x[sample].float()).chunk(2,-1)
            z = net.body(net.proj(a*F.silu(b)))
        loss = criterion(net.v(z.float()),y[sample])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
        opt.step()
        return loss.detach().reshape(1)

    @torch.no_grad()
    def record(t,m):
        pred = torch.cat([net(v.float()) for v in x[:start].split(4096)])
        loss = criterion(pred,y[:start]).item()
        if not history or loss<min(r["dev"] for r in history):
            torch.save(dict(tag=tag,net=net.state_dict(),step=t),OUT/f"double_{tag}.pt")
        row = dict(step=t,loss=m[0],dev=loss)
        history.append(row)
        print(row,flush=True)
        (OUT/f"double_{tag}.json").write_text(json.dumps(history,indent=2))
    execute(step,lambda:sample.random_(start,len(x)),lr,.00033,16000,1600,record)


def load_cube(tag,device="cuda"):
    c = torch.load(OUT/f"double_{tag}.pt",map_location="cpu",weights_only=True)
    net = Double(c["tag"])
    net.load_state_dict(c["net"])
    return net.to(device).eval()


@torch.no_grad()
def evaluations(tag):
    nets = [load_cube(t) for t in tag.split("+")]
    out = {}
    for name in ("unlimited","pasko","fresh"):
        p = np.load(DATA/f"panel_{name}.npz")
        x = torch.from_numpy(p["cx"]).cuda().float()
        pred = torch.stack([net(x) for net in nets]).mean(0).cpu().numpy()
        ref = np.column_stack([p["cube"][:,6:9],p["double"],p["take"]])
        out[name] = losses(pred,ref)
        np.save(OUT/f"double_{tag}_{name}.npy",pred)
        print(name,"cube PR",500*out[name].sum()/p["cube"][:,1].sum(),flush=True)
    return out


if __name__=="__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        train(a.tag)
        evaluations(a.tag)
