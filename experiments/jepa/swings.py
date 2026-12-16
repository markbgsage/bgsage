"""Joint cubeful ranking and 21-roll prediction with the same compact inference layers."""
import argparse
import gc
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import supervised, quantiles, spread_loss
from prepare import LOCAL
from reply_data import WEIGHT
from reply_model import ReplyScorer, RoutedScorer, point_lookup, unpack
from reply_train import checker_data, execute, validation, load
from student import Student
from train import evaluate


class Future(nn.Module):
    def __init__(self):
        super().__init__()
        self.view = nn.Sequential(nn.Linear(26,64),nn.SiLU(),nn.Linear(64,16))
        self.recover = nn.Linear(16,26)
        self.register_buffer("weights",torch.tensor(WEIGHT))

    def objective(self,net,x,y,normal,mode):
        # Static board plus fixed neutral context. Use the native final gate's
        # coordinates for swings, probabilities and the 16-channel prediction.
        a,b = net.stem(F.pad(x[...,:283],(0,5))).chunk(2,-1)
        h = a*b.relu()
        z = net.proj(h)
        a,b = net.up(z).chunk(2,-1)
        z = z+net.down(a*b.relu())
        c = F.pad(x[...,-23:],(0,9))
        gate,_ = net.gate(torch.cat((z,h,c),-1)).chunk(2,-1)
        rolls = y[:,:21]
        mean = rolls @ self.weights
        target = torch.cat((4*(rolls-mean[:,None]),3*(y[:,21:]-.2)),1)
        loss = F.smooth_l1_loss(gate[:,:26],target,beta=.4)
        loss = loss+F.smooth_l1_loss(gate[:,26],mean,beta=.1)
        if mode=="jepa":
            code = self.view(target)
            proj = torch.randn(16,16,device=x.device)
            loss = loss+.12*F.mse_loss(gate[:,27:43],code)
            loss = loss+.2*F.mse_loss(self.recover(code),target)
            loss = loss+.15*spread_loss(code,proj,normal)
        return loss


class Forecast(Student):
    """Only predicted response coordinates and cube context enter the value gate."""
    def __init__(self):
        super().__init__()
        with torch.no_grad():
            self.gate.weight[:,27:192].zero_()

    def predict(self,x):
        a,b = self.stem(F.pad(x[...,:283],(0,5))).chunk(2,-1)
        z = self.proj(a*b.relu())
        a,b = self.up(z).chunk(2,-1)
        return (z+self.down(a*b.relu()))[...,:27]

    def forward(self,x):
        code = self.predict(x)
        w = torch.cat((F.pad(code,(0,165)),F.pad(x[...,-23:],(0,9))),-1)
        a,b = self.gate(w).chunk(2,-1)
        return self.out(a*b.relu()).squeeze(-1),code


class ForecastTarget(nn.Module):
    def __init__(self):
        super().__init__()
        self.view = nn.Sequential(nn.Linear(26,64),nn.SiLU(),nn.Linear(64,26))
        self.recover = nn.Linear(26,26)
        self.register_buffer("weights",torch.tensor(WEIGHT))

    def objective(self,net,x,y,normal,mode):
        pred = net.predict(x)
        r = y[:,:21]
        mean = r @ self.weights
        target = torch.cat([4*(r-mean[:,None]),3*(y[:,21:]-.2)],1)
        loss = F.smooth_l1_loss(pred[:,26],mean,beta=.1)
        if mode in ("jepa","decorrelated"):
            code = self.view(target)
            directions = torch.randn(26,26,device=x.device)
            loss = loss+.25*F.mse_loss(pred[:,:26],code)
            loss = loss+.5*F.mse_loss(self.recover(code),target)
            loss = loss+.3*spread_loss(code,directions,normal)
            if mode=="decorrelated":
                # Check for redundant coordinates even when each marginal
                # passes the variance floor. Whiten the target only.
                c = code-code.mean(0)
                cov = c.T@c/(len(c)-1)
                loss = loss+.04*(cov-torch.eye(26,device=x.device)).square().sum()/26
        else:
            loss = loss+F.smooth_l1_loss(pred[:,:26],target,beta=.4)
        return loss


def run_phase(mode,phase,reply,turns,val,teacher,steps,repeat,forecast=False):
    seed_offset = 10000 if repeat else 0
    tag = mode+"_repeat" if repeat else mode
    torch.manual_seed(3612+phase+seed_offset)
    if forecast:
        tag = "forecast_"+tag
        net,head = Forecast().cuda(),ForecastTarget().cuda()
    else:
        net,head = Student().cuda(),Future().cuda()
    if phase:
        ck = torch.load(LOCAL / f"swing_{tag}_{phase-1}.pt",weights_only=True)
        net.load_state_dict(ck["weights"])
        head.load_state_dict(ck["head"])
    params = list(net.parameters())+list(head.parameters())
    lr = torch.tensor(.00005,device="cuda")
    opt = torch.optim.AdamW(params,lr=lr,capturable=True,fused=True)
    tok,aux,r = reply
    n = 1024 if phase else 4096
    normal = quantiles(n,"cuda")
    lut = point_lookup("cuda")
    rid = torch.empty(n,dtype=torch.long,device="cuda")
    ids = torch.empty(1536,dtype=torch.long,device="cuda")
    cols = torch.arange(6,device="cuda")[None,:]
    rng = torch.Generator(device="cuda").manual_seed(3725+phase+seed_offset)
    history = []

    def sample():
        rid.random_(len(r),generator=rng)
        if phase:
            ids.random_(len(turns[-1]),generator=rng)

    def step():
        opt.zero_grad(set_to_none=True)
        x = unpack(tok[rid],aux[rid].float(),lut)
        side = head.objective(net,x,r[rid],normal,mode)
        total = side
        if phase:
            t,a,y,offset,length = turns
            mask = cols<length[ids,None]
            idx = offset[ids,None]+cols*mask
            inp = unpack(t[idx],a[idx].float(),lut)
            with torch.autocast("cuda",torch.bfloat16,cache_enabled=False):
                v,_ = net(inp)
            target = torch.lerp(y[idx],teacher[idx],.55)
            weight = .01 if forecast else (.008 if phase==1 else .003)
            total = supervised(v.float(),target,mask)+weight*side
        total.backward()
        torch.nn.utils.clip_grad_norm_(params,.5)
        opt.step()
        return torch.stack([total.detach(),side.detach()])

    def record(t,metrics):
        info = evaluate(net,val,cols) if phase else {}
        score = info.get("validation_regret_500",metrics[0])
        row = dict(step=t,loss=metrics[0],auxiliary=metrics[1],dev=score)
        if forecast:
            assert not net.gate.weight[:,27:192].count_nonzero()
            row.update(info)
        print(tag,phase,row,flush=True)
        if not history or score<min(entry["dev"] for entry in history):
            torch.save(dict(weights=net.state_dict(),head=head.state_dict(),step=t),
                       LOCAL / f"swing_{tag}_{phase}.pt")
        history.append(row)
        (LOCAL / f"swing_{tag}_{phase}.json").write_text(json.dumps(history,indent=2))

    execute(step,sample,lr,(.0015,.001,.0004)[phase],steps,steps//6,record)


@torch.no_grad()
def ensemble(tok,aux):
    # Training only. Never used when choosing moves.
    nets = []
    for arm,cls in [("routed",RoutedScorer),("plain",ReplyScorer)]:
        net = cls().cuda()
        net.load_state_dict(torch.load(LOCAL / f"reply_{arm}.pt",map_location="cpu",
                                        weights_only=True)["weights"])
        nets.append(net.eval())
    lut = point_lookup("cuda")
    y = torch.empty(len(tok),device="cuda")
    for i in range(0,len(y),16384):
        sl = slice(i,i+16384)
        x = unpack(tok[sl],aux[sl].float(),lut)
        y[sl] = .5*(nets[0](x)[0]+nets[1](x)[0])
    return y


def run(arms,repeat=False,forecast=False):
    reply = [load(["base","sib"],key) for key in ("ids","aux","response")]
    val = validation()
    for phase,prefix in enumerate((None,"unl","extra")):
        turns = teacher = None
        if phase:
            turns = checker_data([f"{prefix}{i}" for i in range(10,4,-1)])
            teacher = ensemble(*turns[:2])
        for arm in arms:
            run_phase(arm,phase,reply,turns,val,teacher,18000 if phase else 6000,repeat,forecast)
        del turns,teacher
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms",nargs="+",choices=["jepa","direct","decorrelated"])
    p.add_argument("--repeat",action="store_true")
    p.add_argument("--forecast",action="store_true")
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        args = p.parse_args()
        if not args.forecast and "decorrelated" in args.arms:
            p.error("decorrelated requires --forecast")
        run(args.arms,args.repeat,args.forecast)
