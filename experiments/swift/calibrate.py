"""Fit the trust in an independent second opinion on development moves only."""
import torch
import numpy as np
from paths import DATA,OUT
from cascade import Absolute,Residual
from teacher import objective


@torch.no_grad()
def fit():
    v = np.load(DATA/"contrast_val.npz")
    x,b,y,n = [torch.from_numpy(v[k]).cuda() for k in ("x","base","y","n")]
    col = torch.arange(6,device="cuda")[None,:]
    m = col<n[:,None]
    i = (n.cumsum(0)-n)[:,None]+col*m
    order = b[i].masked_fill(~m,-torch.inf).argsort(1,descending=True)
    j = i.gather(1,order)
    q = b[j]
    mask = m & (col<3) & (q>=q[:,:1]-.045)
    for tag,kind in (("absolute2",Absolute),("residual2",Residual)):
        model = kind()
        model.load_state_dict(torch.load(OUT/f"{tag}.pt",weights_only=True))
        model.cuda().eval()
        model.quant = True
        p = torch.cat([model(x[t].float(),b[t]) for t in j.split(1024)])
        change = p-q
        center = (change*mask).sum(1,True)/mask.sum(1,True)
        for a in (0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1):
            pred = q+((change-center)*a).clamp(-.025,.025)*mask
            value = y[j].masked_fill(~m,-torch.inf)
            gap = value.amax(1)-value.gather(1,pred.masked_fill(~m,-torch.inf).argmax(1,True)).flatten()
            print(tag,a,round(objective(pred,y[j],m).mean().item(),8),round(500*gap.mean().item(),5))


if __name__=="__main__":
    torch.set_num_threads(1)
    fit()
