"""One-ply predictions in legal move order. No reference inputs."""
import numpy as np
import torch
from base import OUT
from reply_model import unpack,point_lookup


@torch.no_grad()
def predict(net,n,x=None,tokens=None):
    """Pool over the best six from the solo readout. Also return all-move pooling."""
    device = next(net.parameters()).device
    lut = point_lookup(device)
    starts = np.cumsum(n)-n
    out = []
    for lo in range(0,len(n),768):
        size = n[lo:lo+768]
        a = starts[lo]
        sl = slice(a,a+size.sum())
        if x is None:
            t,h = [torch.as_tensor(q[sl],device=device) for q in tokens]
            inp = unpack(t,h.float(),lut)
        else:
            inp = torch.as_tensor(x[sl],device=device).float()
        z,v = net.embed(inp)
        length = torch.as_tensor(size,device=device)
        group = torch.repeat_interleave(torch.arange(len(size),device=device),length,output_size=len(v))
        def pooled(flag):
            tau = .04
            masked = v.masked_fill(~flag,-torch.inf)
            peak = v.new_full((len(size),),-torch.inf).scatter_reduce_(0,group,masked,"amax")
            numer = ((masked-peak[group])/tau).exp()
            def total(val):
                return val.new_zeros(len(size)).index_add_(0,group,val)
            f = flag.float()
            weight = .5*(numer/total(numer)[group]+f/total(f)[group])
            pool = z.new_zeros((len(size),z.shape[-1])).index_add_(0,group,z*weight[:,None])[group]
            diff = z-pool
            u,w = net.merge(torch.cat([pool,diff,pool*diff],1)).chunk(2,-1)
            shift = net.compare(u*torch.nn.functional.silu(w)).squeeze(-1)
            return v+shift-(total(shift*f)/total(f))[group]
        col = torch.arange(int(size.max()),device=device)[None,:]
        m = col<length[:,None]
        idx = length.cumsum(0)[:,None]-length[:,None]+col*m
        selected = idx.gather(1,v[idx].masked_fill(~m,-torch.inf).topk(min(6,int(size.max())),1).indices)
        flag = torch.zeros_like(v,dtype=torch.bool)
        flag[selected] = True
        out.append(torch.stack([v,pooled(flag),pooled(torch.ones_like(flag))],0).cpu().numpy())
    return np.concatenate(out,axis=1)


def choose(v,n):
    start = np.cumsum(n)-n
    peak = np.maximum.reduceat(v,start)
    return np.minimum.reduceat(np.where(v==np.repeat(peak,n),np.arange(len(v)),len(v)),start)


def mine(name):
    from teacher import restore
    net = restore(name).eval()
    tokens = [np.load(OUT/f"parents_{k}.npy",mmap_mode="c") for k in ("ids","aux")]
    p = np.load(OUT/"parents.npz")
    n,base = p["n"],p["score"]
    pred = predict(net,n,tokens=tokens)
    assert np.isfinite(pred).all()
    first = np.cumsum(n)-n
    ia,ib,ic = [choose(v,n) for v in pred]
    # Prioritize material disagreements, including confident errors. Reserve
    # probability for arbitrary turns so the learner can correct shared mistakes.
    score = np.abs(pred[1,first]-pred[1,ib])+np.abs(base[first]-base[ib])
    w = 1.+(ib!=first)*6.+(ia!=ib)*2.+(ic!=ib)*2.+np.minimum(score,.1)*130
    order = np.argsort(np.random.default_rng(5712).exponential(size=len(w))/w)
    print("disagreements",int((first!=ib).sum()),"of",len(n),flush=True)
    np.savez(OUT/f"mine_{name}.npz",pred=pred,order=order)


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    mine(sys.argv[1])
