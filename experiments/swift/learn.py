"""Train a shared ordinary-contact student for native DCFN v6.3."""
import argparse
import copy
import gc
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from paths import DATA, OUT
from teacher import objective
from reply_train import checker_data, validation, execute
from reply_model import unpack, point_lookup
from native_train import cube_loss, cube_contexts, cube_values


def fake(a):
    scale = a.abs().amax(-1,True).clamp_min(1.e-8)/127.
    return a+((a/scale).round()*scale-a).detach()


def reglu(x):
    a,b = x.chunk(2,-1)
    return a.relu()*b


class Native(nn.Module):
    def __init__(self,s=192,b=96,m=128,l=1):
        super().__init__()
        self.config = dict(s=s,b=b,m=m,l=l)
        self.stem = nn.Linear(288,2*s)
        self.proj = nn.Linear(s,b)
        self.up = nn.ModuleList(nn.Linear(b,2*m) for _ in range(l))
        self.down = nn.ModuleList(nn.Linear(m,b) for _ in range(l))
        self.board = nn.Linear(s+b,80)
        self.ctx = nn.Linear(23,64)
        self.gate = nn.Linear(32,16,bias=False)
        self.route = nn.Sequential(nn.Linear(39,32),nn.ReLU(),nn.Linear(32,16))
        self.quant = False

    def body(self,x):
        def linear(layer,x):
            return F.linear(fake(x),fake(layer.weight),layer.bias) if self.quant else layer(x)
        w = self.stem.weight
        if self.quant:
            w = w+(w.half().float()-w).detach()
        h = reglu(F.linear(F.pad(x[...,:283],(0,5)),w,self.stem.bias))
        z = linear(self.proj,h)
        for u,d in zip(self.up,self.down):
            z = z+linear(d,reglu(linear(u,z)))
        return torch.cat([h,z],-1)

    def value(self,a,x):
        g = reglu(a[...,:64]+self.ctx(x[...,-23:]))
        e = a[...,64:]+self.gate(g)
        weights = self.route(torch.cat([x[...,196:212],x[...,-23:]],-1)).softmax(-1)
        return (weights*e).sum(-1)

    def forward(self,x):
        h = self.body(x)
        a = F.linear(fake(h),fake(self.board.weight),self.board.bias) if self.quant else self.board(h)
        return self.value(a,x)


def restore(tag):
    ck = torch.load(OUT/f"{tag}.pt",map_location="cpu",weights_only=True)
    model = Native(**ck["config"])
    model.load_state_dict(ck["net"])
    return model


def cube_data():
    x = np.load(DATA/"unl_cube.npy",mmap_mode="c")
    i = np.flatnonzero(x[:,312]==1)
    rng = np.random.default_rng(1261)
    i = rng.choice(i,min(len(i),940000),replace=False)
    y = np.load(DATA/"unl_cube_y.npy")[i]
    target = np.load(OUT/"cube.npy")[i]
    x,y,target = [torch.from_numpy(a).cuda() for a in (x[i],y,target)]
    nd,tk = cube_contexts(x[:,-23:])
    return x,nd,tk,y,target


def inputs(cube,ids):
    x,nd,tk = [t[ids] for t in cube[:3]]
    return torch.cat([torch.cat((x[:,:297],a),1) for a in (nd,tk)]).float()


@torch.no_grad()
def validate(net,val,cube):
    x,y,offset,n = val
    col = torch.arange(6,device="cuda")[None,:]
    rows = []
    for j in torch.arange(len(n),device="cuda").split(1536):
        m = col<n[j,None]
        i = offset[j,None]+col*m
        v = -net(x[i].float())
        sel = v.masked_fill(~m,-torch.inf).argmax(1,True)
        gap = y[i].masked_fill(~m,-torch.inf).amax(1)-y[i].gather(1,sel).flatten()
        rows.append(torch.stack([objective(v,y[i],m),500*gap],1))
    loss,pr = torch.cat(rows).mean(0).tolist()
    idx = torch.arange(16384,device="cuda")
    cv = cube_values(net(inputs(cube,idx)),cube[0][idx,-23:])
    cl = cube_loss(cv,cube[3][idx]).item()
    return dict(dev=loss+.32*cl,regret=pr,checker=loss,cube=cl)


def phase(net,tag,names,cube,val,count,peak,qat,trust):
    tok,aux,y,offset,n = checker_data(names)
    label = torch.from_numpy(np.concatenate([np.load(OUT/f"{s}.npy") for s in names])).cuda()
    assert len(y)==len(label)
    net.quant = qat
    avg = copy.deepcopy(net).requires_grad_(False)
    src,dst = list(net.parameters()),list(avg.parameters())
    lr = torch.tensor(.00001,device="cuda")
    opt = torch.optim.AdamW(src,lr=lr,fused=True,capturable=True)
    lut = point_lookup("cuda")
    col = torch.arange(6,device="cuda")[None]
    batch = torch.empty(1152,dtype=torch.long,device="cuda")
    k = torch.empty(640,dtype=torch.long,device="cuda")
    history = []
    def step():
        opt.zero_grad(set_to_none=True)
        mask = col<n[batch,None]
        idx = offset[batch,None]+col*mask
        x = unpack(tok[idx],aux[idx].float(),lut)
        merged = torch.cat([x.flatten(0,1),inputs(cube,k)])
        with torch.autocast("cuda",torch.float16,enabled=not qat,cache_enabled=False):
            h = net.body(merged)
        a = F.linear(fake(h),fake(net.board.weight),net.board.bias) if qat else net.board(h.float())
        values = net.value(a,merged)
        v = -values[:-2*len(k)].reshape_as(idx)
        target = torch.lerp(y[idx],label[idx],trust)
        cl = objective(v,target,mask).mean()
        cv = cube_values(values[-2*len(k):],cube[0][k,-23:])
        loss = cl+.32*cube_loss(cv,torch.lerp(cube[3][k],cube[4][k],.55))
        (loss*64).backward()
        torch.nn.utils.clip_grad_norm_(src,16.)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(dst,src,.012)
        return torch.stack((loss.detach(),cl.detach()))

    def sample():
        batch.random_(len(n))
        k.random_(16384,len(cube[0]))

    def record(t,metrics):
        row = dict(step=t,**validate(avg,val,cube))
        print(tag,row,flush=True)
        if not history or row["dev"]<min(r["dev"] for r in history):
            torch.save(dict(config=avg.config,net=avg.state_dict(),step=t),OUT/f"{tag}.pt")
        history.append(row)
        (OUT/f"{tag}.json").write_text(json.dumps(history,indent=2))
    if qat:
        record(0,[])
    execute(step,sample,lr,peak,count,count//10,record)


def run(args):
    torch.manual_seed(args.seed)
    val,cube = validation(),cube_data()
    for i,prefix in enumerate(("unl","extra","mix")):
        tag = f"{args.tag}{i}"
        model = restore(f"{args.tag}{i-1}") if i else Native(*args.dims)
        names = [prefix+str(n) for n in range(10,4,-1)] if i<2 else [
            "unl10","extra9","unl8","extra7","extra6","unl5"]
        phase(model.cuda(),tag,names,cube,val,(22000,21000,9800)[i],
              (.0015,.00065,.00019)[i],i==2,args.trust)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag",default="swift")
    p.add_argument("--seed",default=9351,type=int)
    p.add_argument("--trust",default=.64,type=float)
    p.add_argument("--dims",type=int,nargs=4,default=[192,96,128,1])
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        run(p.parse_args())
