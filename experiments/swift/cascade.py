"""Train sparse move screening and a separate S13 residual for close plays."""
import argparse
import copy
import gc
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from paths import DATA,OUT
from base import OUT as TURN
from teacher import objective
from reply_model import point_lookup,unpack
from reply_train import checker_data,execute
from learn import fake,reglu
from stems import lift


class Screen(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(224,128)
        self.value = nn.Linear(64,1,bias=False)

    def forward(self,x,base):
        t = torch.cat([x[...,:196],x[...,-23:]],-1)
        return self.value(reglu(self.stem(F.pad(t,(0,5))))).squeeze(-1).float()


class Sieve(Screen):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(224,256)
        self.mix = nn.Linear(128,96)
        self.value = nn.Linear(48,1,bias=False)
        self.quant = False

    def forward(self,x,base):
        t = torch.cat([x[...,:196],x[...,-23:]],-1)
        h = reglu(self.stem(F.pad(t,(0,5))))
        w = F.linear(fake(h),fake(self.mix.weight),self.mix.bias) if self.quant else self.mix(h)
        return self.value(reglu(w)).squeeze(-1).float()


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(320,512)
        self.proj = nn.Linear(256,128)
        self.up = nn.ModuleList(nn.Linear(128,384) for i in range(3))
        self.down = nn.ModuleList(nn.Linear(192,128) for i in range(3))
        self.value = nn.Linear(128,1)
        self.quant = False

    def body(self,x):
        def layer(linear,x):
            if self.quant:
                return F.linear(fake(x),fake(linear.weight),linear.bias)
            return linear(x)
        def gated(z):
            a,b = z.chunk(2,-1)
            return F.silu(a)*b
        t = torch.cat([x[...,:283],x[...,-23:]],-1)
        h = gated(self.stem(F.pad(t,(0,14))))
        z = layer(self.proj,h)
        for u,d in zip(self.up,self.down):
            y = F.layer_norm(z,(128,))
            z = z+layer(d,gated(layer(u,y)))
        return z

    def forward(self,x,base):
        return base+.05*self.value(self.body(x)).squeeze(-1).float()


class Absolute(Residual):
    def forward(self,x,base):
        z = self.body(x)
        with torch.autocast("cuda",enabled=False):
            return self.value(z.float()).squeeze(-1)


def save(model,tag):
    from export import raw,linear
    model = copy.deepcopy(model).cpu().requires_grad_(False)
    torch.save(model.state_dict(),OUT/f"{tag}.pt")
    w = model.stem.weight.numpy().T
    end = 196 if isinstance(model,Screen) else 283
    table = np.vstack([lift()@w[:196],w[196:end+23]])
    blob = raw(table,"<f2")+raw(model.stem.bias)
    if isinstance(model,Sieve):
        blob += linear(model.mix)
    if isinstance(model,Residual):
        blob += linear(model.proj)
        for u,d in zip(model.up,model.down):
            blob += linear(u)+linear(d)
    blob += raw(model.value.weight)
    if model.value.bias is not None:
        blob += raw(model.value.bias)
    (OUT/f"{tag}.bin").write_bytes(blob)


def sample_data(names,screen):
    tok,aux,y,offset,n = checker_data(names)
    teacher = np.concatenate([np.load(OUT/f"{name}.npy") for name in names])
    if screen:
        p = np.load(TURN/"parents.npz")
        v = np.load(TURN/"mine_large_1.npz")["pred"][1]
        top = np.cumsum(p["n"])-p["n"]
        rng = np.random.default_rng(87)
        selected = rng.integers(len(top),size=420000)
        idx = top[selected,None]+np.column_stack([np.zeros(len(selected),int),
              rng.integers(1,p["n"][selected,None],size=(len(selected),5))])
        idx = idx.flatten()
        def extend(t,z):
            return torch.cat([t,torch.as_tensor(z,device=t.device,dtype=t.dtype)])
        offset = extend(offset,len(y)+np.arange(len(selected))*6)
        n = extend(n,np.full(len(selected),6))
        y = extend(y,p["score"][idx])
        tok = extend(tok,np.load(TURN/"parents_ids.npy",mmap_mode="c")[idx])
        aux = extend(aux,np.load(TURN/"parents_aux.npy",mmap_mode="c")[idx])
        teacher = np.r_[teacher,v[idx]]
        base = y
    else:
        base = torch.from_numpy(np.concatenate([np.load(OUT/f"base_{s}.npz")["s"] for s in names])).cuda()
    return tok,aux,torch.lerp(y,torch.from_numpy(teacher).cuda(),.80),offset,n,base


def phase(net,tag,names,steps,rate,quant):
    screen = isinstance(net,Screen)
    tok,aux,y,offset,n,base = sample_data(names,screen)
    net.quant = quant
    avg = copy.deepcopy(net).requires_grad_(False)
    lr = torch.tensor(.00001,device="cuda")
    opt = torch.optim.AdamW(net.parameters(),lr=lr,capturable=True,fused=True)
    src,dst = list(net.parameters()),list(avg.parameters())
    lut = point_lookup("cuda")
    col = torch.arange(6,device="cuda")[None,:]
    batch = torch.empty(1536 if screen else 1024,dtype=torch.long,device="cuda")
    v = np.load(DATA/"contrast_val.npz")
    x0,b0,y0,n0 = [torch.from_numpy(v[k]).cuda() for k in ("x","base","y","n")]
    m = col<n0[:,None]
    i = (n0.cumsum(0)-n0)[:,None]+col*m
    history = []

    def step():
        opt.zero_grad(set_to_none=True)
        mask = col<n[batch,None]
        idx = offset[batch,None]+col*mask
        x = unpack(tok[idx],aux[idx].float(),lut)
        with torch.autocast("cuda",torch.bfloat16,enabled=not quant,cache_enabled=False):
            pred = net(x,base[idx])
        loss = objective(pred,y[idx],mask).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(src,.25)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(dst,src,.012)
        return loss.detach()[None]

    @torch.no_grad()
    def record(t,metrics):
        score = torch.cat([avg(x0[j].float(),b0[j]) for j in i.split(1024)])
        dev = objective(score,y0[i],m).mean().item()
        order = score.masked_fill(~m,-torch.inf).argsort(1,descending=True)
        chosen = y0[i].masked_fill(~m,-torch.inf).gather(1,order)
        gap = 500*(chosen.amax(1,True)-chosen.cummax(1).values)
        row = dict(step=t,dev=dev,regret=gap.mean(0).tolist()[:4])
        print(tag,row,flush=True)
        if not history or dev<min(h["dev"] for h in history):
            save(avg,tag)
        history.append(row)
        (OUT/f"{tag}.json").write_text(json.dumps(history,indent=2))

    execute(step,lambda:batch.random_(len(n)),lr,rate,steps,steps//8,record)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind",choices=["screen","sieve","residual","absolute"])
    args = p.parse_args()
    screen = args.kind!="residual"
    torch.set_num_threads(1)
    torch.manual_seed(7622)
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in range(2 if args.kind=="screen" else 3):
            net = {"sieve":Sieve,"screen":Screen,"residual":Residual,"absolute":Absolute}[args.kind]()
            if i:
                net.load_state_dict(torch.load(OUT/f"{args.kind}{i-1}.pt",weights_only=True))
            names = [("extra" if i==1 or (i==2 and k%2) else "unl")+str(k) for k in range(10,4,-1)]
            phase(net.cuda(),args.kind+str(i),names,12000 if args.kind=="screen" else (20000,18000,7200)[i],
                  ((.003,.001) if args.kind=="screen" else
                   (.001,.00038,.00011) if args.kind=="absolute" else (.0016,.00065,.00018))[i],i==2)
            del net
            gc.collect()
            torch.cuda.empty_cache()
