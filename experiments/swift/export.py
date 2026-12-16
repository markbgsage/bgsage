"""Export native weights. Regress the auxiliary logits against frozen S13 on training rows."""
import argparse
import hashlib
import numpy as np
import torch
from paths import DATA, OUT
from learn import restore, fake, reglu
from stems import lift
from native_heads import Layout, Heads


def ridge(x,y):
    a = torch.cat([x,torch.ones_like(x[:,:1])],1)
    a = a.double()
    gram = a.T@a
    gram.diagonal()[:-1].add_(.03)
    return torch.linalg.solve(gram.double(),a.T@y.double()).float()


def outputs(layout,i):
    at = layout.tables[i]["out"].ctypes.data+64-np.frombuffer(layout.data,"u1").ctypes.data
    return np.vstack([np.ndarray((54,78),"<f2",layout.data,at),
                      np.ndarray((24,78),"<f4",layout.data,at+54*78*2)])


def reference(layout,name):
    a = np.load(DATA/f"fixed_{name}.npz")
    b = np.load(DATA/f"contrast_{name}.npz")
    np.testing.assert_array_equal(a["ids"],b["ids"])
    keep = a["ids"]<29
    ids,t,m,c,x = [torch.from_numpy(v[keep]).cuda() for v in (
        a["ids"],a["tokens"],a["meta"],a["ctx"],b["x"])]
    c = c.float()
    net = Heads().cuda()
    old = net(ids,t,m,c,debug=True)
    targets = torch.empty((len(ids),78),device="cuda")
    for i in range(29):
        j = (ids==i).nonzero().flatten()
        w = {k:v[i] for k,v in net.frozen.items()}
        g = reglu(old[j,:64]+c[j]@w["ctx"]+w["cb"])
        e = old[j,64:80]+g@w["gate"]
        f = torch.cat([g,e,old[j,80:86],c[j],torch.ones_like(g[:,:1])],1)
        targets[j] = f@torch.from_numpy(outputs(layout,i)).cuda()
    return x.float(),c,old[:,80:86],targets


def center(v):
    return v-v.mean(1,True)


def analytics(net,data,weights=None):
    x,c,cl,out = data
    h = torch.cat([fake(net.body(t)) for t in x.split(8192)])
    p = ridge(h,center(cl)) if weights is None else weights[0]
    z = h@fake(p[:-1].T).T+p[-1]
    a = h@fake(net.board.weight).T+net.board.bias
    g = reglu(a[:,:64]+net.ctx(c))
    e = a[:,64:]+net.gate(g)
    f = torch.cat([g,e,z,c],1)
    q = ridge(f,center(out)) if weights is None else weights[1]
    if weights is not None:
        for key,pred,y in (("cl",z,cl),("out",f@q[:-1]+q[-1],out)):
            print(key,"mean total variation (unmasked)",
                  (.5*(pred.softmax(1)-y.softmax(1)).abs().sum(1).mean()).item())
    return p,q


def raw(x,dtype="<f4"):
    x = np.asarray(x,dtype=dtype)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite export")
    return x.tobytes()


def linear(layer,extra=None):
    w = layer.weight.numpy().T
    b = layer.bias.numpy()
    if extra is not None:
        w = np.pad(np.column_stack([w,extra[:-1]]),((0,0),(0,10)))
        b = np.pad(np.r_[b,extra[-1]],(0,10))
    scale = np.maximum(np.abs(w).max(0),1e-8)/127
    return raw(np.rint(w/scale).clip(-127,127),"i1")+raw(scale)+raw(b)


@torch.no_grad()
def export(tag,layout,data,val):
    net = restore(tag).eval().requires_grad_(False).cuda()
    net.quant = True
    weights = analytics(net,data)
    analytics(net,val,weights)
    p,q = [w.cpu().numpy() for w in weights]
    net.cpu()
    head = np.frombuffer(layout.data,"<u4",20).copy()
    head[5:9] = list(net.config.values())
    w = net.stem.weight.numpy().T
    stem = raw(lift()@w[:196],"<f2")+raw(np.pad(w[196:283],((0,25),(0,0))),"<f2")
    stem += raw(net.stem.bias)
    spec = linear(net.proj)
    for u,d in zip(net.up,net.down):
        spec += linear(u)+linear(d)
    spec += linear(net.board,p)
    for layer in (net.ctx,net.gate,net.route[0],net.route[2]):
        spec += raw(layer.weight.T)
        if layer.bias is not None:
            spec += raw(layer.bias)
    spec += raw(q[:54],"<f2")+raw(q[54:])
    a = 80+14*922*320*2
    b = a+6*954*320*2+2*834*256*2
    stride = layout.tables[1]["q"].ctypes.data-layout.tables[0]["q"].ctypes.data
    blob = head.tobytes()+stem*14+layout.data[a:b]+spec*29+layout.data[b+stride*29:]
    path = OUT/f"{tag}.dcfn"
    path.write_bytes(blob)
    print(path,len(blob),hashlib.sha256(blob).hexdigest())


if __name__=="__main__":
    args = argparse.ArgumentParser()
    args.add_argument("tags",nargs="+")
    torch.set_num_threads(1)
    layout = Layout()
    with torch.no_grad():
        data,val = [reference(layout,k) for k in (10,"val")]
        for tag in args.parse_args().tags:
            export(tag,layout,data,val)
