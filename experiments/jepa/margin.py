"""Small residual cube head using two existing branch values and contact globals."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from contrast_data import current
from native_train import KEYS, cube_contexts, cube_values, load, fit_loss
from prepare import LOCAL
from reply_train import execute


def margins(values):
    nd,dt = values.unbind(-1)
    return torch.stack([dt.clamp_max(1)-nd, 1-dt],-1)


class Margin(nn.Module):
    def __init__(self,board):
        super().__init__()
        self.board = board
        self.hidden = nn.Linear(304 if board else 96,64)
        self.output = nn.Linear(32,2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,x,raw):
        v = x[:,:283] if self.board else x[:,196:283]
        f = torch.cat((v,x[:,297:299],raw,margins(raw),x[:,313:314]),1)
        a,b = self.hidden(F.pad(f,(0,self.hidden.in_features-f.shape[1]))).chunk(2,-1)
        shift = .06*torch.tanh(self.output(a*b.relu()))
        return raw+shift


@torch.no_grad()
def data():
    model = current()
    d = load(["cube"],KEYS+("y","teacher"))
    valid = (d["ctx"][:,15]==1) & (d["ids"]<29)
    rng = np.random.default_rng(10834)
    for r in range(10,4,-1):
        rng.choice(len(np.load(LOCAL / f"unl{r}.npz")["lens"]),140000,replace=False)
    src = np.load(LOCAL / "unl_cube.npy",mmap_mode="r")
    idx = np.sort(rng.choice(len(src),600000,replace=False))
    x = torch.from_numpy(src[idx]).cuda()
    assert torch.equal(x[:,-23:],d["ctx"])
    values = []
    for i in range(0,len(x),8192):
        sl = slice(i,i+8192)
        nd,tk = cube_contexts(d["ctx"][sl])
        args = [torch.cat((d[k][sl],d[k][sl])) for k in KEYS[:-1]]
        v = model(*args,torch.cat((nd,tk)))
        values.append(cube_values(v,d["ctx"][sl]))
    raw = torch.cat(values)
    # Use the same reserved prefix as native training. No test positions in this file.
    hold = (d["ctx"][:,15]==1).long().cumsum(0)<=32768
    return [tuple(z[m].float() for z in (x,raw,d["y"],d["teacher"]))
            for m in (valid & ~hold,valid & hold)]


def train(arm, pool, val):
    torch.manual_seed(863)
    net = Margin(arm=="board").cuda()
    lr = torch.tensor(.0001,device="cuda")
    opt = torch.optim.AdamW(net.parameters(),lr=lr,capturable=True,fused=True)
    idx = torch.empty(4096,dtype=torch.long,device="cuda")
    history = []

    def objective(inputs,teacher=0.):
        x,raw,y,t = inputs
        pred = net(x,raw)
        truth = torch.lerp(y,t,teacher)
        dy = margins(truth)
        weight = 1/(1+10*dy.abs())
        loss = (weight*fit_loss(margins(pred)-dy,.025)).mean()
        loss = loss+.05*fit_loss(pred-truth,.04).mean()+.2*fit_loss(pred-raw,.025).mean()
        return loss,pred

    def step():
        opt.zero_grad(set_to_none=True)
        loss,_ = objective([z[idx] for z in pool],.0 if arm=="plain" else .35)
        loss.backward()
        opt.step()
        return loss.detach().reshape(1)

    @torch.no_grad()
    def record(t,metrics):
        loss,pred = objective(val)
        delta = ((margins(pred)>0).float()-(margins(val[1])>0).float())*margins(val[2])
        row = dict(step=t,loss=loss.item(),delta=-500*delta.sum(1).mean().item())
        print(arm,row,flush=True)
        if not history or row["loss"] < min(r["loss"] for r in history):
            torch.save(net.state_dict(),LOCAL / f"margin_{arm}.pt")
        history.append(row)
    record(0,[])
    execute(step,lambda:idx.random_(len(pool[0])),lr,.003,4000,500,record)
    (LOCAL / f"margin_{arm}.json").write_text(json.dumps(history,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    samples = data()
    print("train, reserved",*[len(t[0]) for t in samples])
    for arm in ("global","plain","board"):
        train(arm,*samples)
