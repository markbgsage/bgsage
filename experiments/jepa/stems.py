"""Learn edits to S13 point embeddings while keeping the packed execution path unchanged."""
import numpy as np
import torch
from torch import nn

from native_heads import Layout, tiles
from prepare import LOCAL
from freeze_data import recover

# Map each ordinary contact specialist to its structural regime and shared stem.
REGIME = [0,0,1,1,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,2,13,14,15,16]
SHARED = [min(r,13) for r in REGIME]


def lift():
    # Translate a linear edit on 196 point features to the 808-row native sum.
    out = np.zeros((808,196), np.float32)
    for i in range(24):
        for count in range(1,16):
            for sign, col in ((1,98+i*4),(-1,(23-i)*4)):
                out[31*i+15+sign*count,col:col+4] = [1,count>=2,count>=3,max(0,count-3)*.5]
    for i in range(16):
        for start, col, divisor in ((744,194,2),(760,96,2),(776,195,15),(792,97,15)):
            out[start+i,col] = i/divisor
    return out


def token_ids(x):
    # x is in roller perspective. The native sparse stem consumes mover perspective.
    b = recover(x)
    points = -b[:,24:0:-1].astype(np.int32)
    bars = b[:,[0,25]]
    off = 15-bars-np.stack([points.clip(min=0).sum(1), (-points).clip(min=0).sum(1)],1)
    counts = np.column_stack((points, bars, off))
    keys = np.r_[np.arange(24)*31+15,[744,760,776,792]]
    return np.where(counts!=0, counts+keys, 808).astype(np.int32)


class Bank:
    def __init__(self):
        self.layout = Layout()
        payload = (LOCAL / "native_paired.dcfn").read_bytes()
        if len(payload)!=len(self.layout.data):
            raise ValueError("weight size")
        self.layout.data[:] = payload
        blob = self.layout.data
        self.table = np.ndarray((14,922,320), "<f2", blob, 80)
        self.bias = np.ndarray((14,320), "<f4", blob, 80+920*320*2, (922*320*2,4))
        self.trunk = {}
        pos = 80+(14*922+6*954)*320*2+2*834*256*2
        for sid in range(29):
            for key, k, m in (("proj",160,96),("up1",96,256),("down1",128,96),
                              ("up2",96,256),("down2",128,96),("head",256,96)):
                q = np.ndarray((k,m), "i1", blob, pos)
                scale = np.ndarray((m,), "<f4", blob, pos+k*m)
                bias = np.ndarray((m,), "<f4", blob, pos+(k+4)*m)
                self.trunk.setdefault(key, []).append(q*scale)
                self.trunk.setdefault(key+"_b", []).append(bias)
                pos += (k+8)*m
            assert np.shares_memory(q, self.layout.tables[sid]["q"])
            pos += 4*(23*64+64+32*16+39*32+32+32*16+16+24*78)+54*78*2

    def export(self, edit, path):
        addition = edit.detach().cpu().numpy()
        # Keep the native bias and all regime indicators frozen.
        change = np.concatenate((lift() @ addition[:, :196], addition[:,196:283]),1)
        if not np.isfinite(change).all():
            raise ValueError("nonfinite stem update")
        self.table[:,:895] += change
        path.write_bytes(self.layout.data)


def qact(x):
    scale = x.detach().abs().amax(-1,keepdim=True).clamp_min(1e-7)/127.
    return x+((x/scale).round()*scale-x).detach()


def gated(x):
    a,b = x.chunk(2,-1)
    return a.relu()*b


class Tune(nn.Module):
    def __init__(self, rank=0):
        super().__init__()
        bank = Bank()
        def add(key, a):
            self.register_buffer(key, torch.from_numpy(np.array(a, np.float32)))
        for key, a in bank.trunk.items():
            add(key, a)
        for key in ("ctx","cb","gate","r1","rb","r2","out"):
            add(key, bank.layout.stacked(key)[:29].numpy())
        add("emb", np.concatenate([bank.table[:,:808],np.zeros((14,1,320))],1))
        add("globals", bank.table[:,808:920])
        add("bias", bank.bias)
        self.register_buffer("stems", torch.tensor(SHARED))
        self.register_buffer("regime", torch.tensor(REGIME))
        self.rank = rank
        if rank:
            self.left = nn.Parameter(torch.randn(14,288,rank)*.04)
            self.right = nn.Parameter(torch.zeros(14,rank,320))
        else:
            self.free = nn.Parameter(torch.zeros(14,288,320))

    def edit(self):
        return self.left @ self.right if self.rank else self.free

    @torch.no_grad()
    def precompute(self, x, ids):
        assert ids.max()<29
        token = torch.from_numpy(token_ids(x.cpu().numpy())).to(x.device)
        st = self.stems[ids.long()]
        g = self.globals[st,87+self.regime[ids.long()]]
        a = self.emb[st[:,None],token].sum(1)+g+self.bias[st]
        rows,s,undo = tiles(ids)
        # Tile padding uses unused high specialist IDs.
        stems = self.stems[s.clamp_max(28)]
        cont = x[rows,196:283].float()
        return a+(cont @ self.globals[stems,:87]).flatten(0,1)[undo]

    def forward(self, x, ids, pre, quant=True):
        rows,s,undo = tiles(ids)
        s = s.clamp_max(28)
        w = self.edit()[self.stems[s]]
        v = x[rows].float()
        edit = torch.nn.functional.pad(v[:,:,:283], (0,5)) @ w
        h = gated(pre[rows].float()+edit)

        def layer(k, a):
            z = qact(a) if quant else a
            return z @ getattr(self,k)[s]+getattr(self,k+"_b")[s,None]

        b = layer("proj",h)
        for i in ("1","2"):
            b = b+layer("down"+i,gated(layer("up"+i,b)))
        head = layer("head",torch.cat([h,b],-1))
        c = v[:,:,297:]
        g = gated(head[:,:,:64]+c @ self.ctx[s]+self.cb[s,None])
        scores = head[:,:,64:80]+g @ self.gate[s]
        u = torch.cat((v[:,:,196:212],c),-1) @ self.r1[s]+self.rb[s,None]
        r = (u.relu() @ self.r2[s]+self.out[s,None]).softmax(-1)
        return (scores*r).sum(-1).flatten()[undo]
