"""Differentiable S13 readout, with a byte-preserving exporter for frozen layers."""
import hashlib
import numpy as np
import torch
from torch import nn
from freeze_data import BASE, SHA

SPECS = 43
TILE = 64


class Layout:
    def __init__(self):
        self.data = bytearray(BASE.read_bytes())
        if hashlib.sha256(self.data).hexdigest() != SHA:
            raise ValueError("Unknown v6 layout")
        # See UnifiedDcfnV6::load_from_stream, including the 6 extra cube specialists.
        def stem(s, globals_):
            return (808+globals_+2)*2*s*2

        pos = 80+14*stem(160, 112)+6*stem(160, 144)+2*stem(128, 24)
        self.tables = []
        for sid in range(SPECS):
            if sid == 37:
                pos += 6*stem(160, 144)
            s, b, m = (128, 64, 96) if sid in (35, 36) else (160, 96, 128)
            pos += (s+8)*b + 2*((b+8)*2*m+(m+8)*b)
            table = {}
            for name, shape in dict(q=(s+b, 96), scale=(96,), bias=(96,), ctx=(23, 64),
                                    cb=(64,), gate=(32, 16), r1=(39, 32), rb=(32,),
                                    r2=(32, 16), out=(16,)).items():
                a = np.ndarray(shape, "i1" if name == "q" else "<f4", self.data, pos)
                pos += a.nbytes
                table[name] = a
            self.tables.append(table)
            pos += 54*78*2+24*78*4
        if pos != len(self.data):
            raise ValueError((pos, len(self.data)))

    def stacked(self, name):
        def pad(x):
            if name == "q" and len(x) < 256:
                return np.pad(x, ((0, 256-len(x)), (0, 0)))
            return x
        return torch.from_numpy(np.stack([pad(t[name]) for t in self.tables])).float()


def tiles(ids):
    # Sort by specialist, pad each run to full tiles, and undo the sort on return.
    # Fixed size allows CUDA graph replay even when the mix of game plans changes.
    ids = ids.long()
    order = ids.argsort()
    seq = torch.arange(len(ids), device=ids.device)
    ranks = torch.empty_like(ids).scatter_(0, order, seq)
    count = ids.new_zeros(SPECS).scatter_add_(0, ids, torch.ones_like(ids))
    end = count.cumsum(0)
    padded = ((count+TILE-1)//TILE*TILE).cumsum(0)
    gap = torch.cat((ids.new_zeros(1), (padded-end)[:-1]))
    blocks = torch.arange((len(ids)+TILE-1)//TILE+SPECS, device=ids.device)
    sid = torch.searchsorted(padded, blocks*TILE, right=True).clamp_max(SPECS-1)
    index = (blocks*TILE-gap[sid])[:, None]+torch.arange(TILE, device=ids.device)
    return order[index.clamp_max(len(ids)-1)], sid, ranks+gap[ids]


class Heads(nn.Module):
    def __init__(self, quant=False):
        super().__init__()
        base = Layout()
        self.frozen = nn.ParameterDict({k: nn.Parameter(base.stacked(k), requires_grad=False)
                                        for k in base.tables[0]})
        self.delta = nn.ParameterDict()
        for name, value in self.frozen.items():
            if name != "q" or quant:
                self.delta[name] = nn.Parameter(torch.zeros_like(value))
        # Adapt regular contact only, retaining S13 on races and rare deep games.
        self.register_buffer("mask", (torch.arange(SPECS) < 29).float())

    def params(self):
        out = dict(self.frozen)
        for k, d in self.delta.items():
            step = {"q": 150., "scale": .04, "bias": 2., "cb": 2.}.get(k, 1.)
            x = out[k]+step*d*self.mask.view(-1, *([1]*(d.ndim-1)))
            if k == "q":
                x = x + (x.round().clamp(-127, 127)-x).detach()
            if k in ("bias", "scale", "q"):
                x = torch.cat((x[..., :80], out[k][..., 80:]), dim=-1)
            out[k] = x
        return out

    @torch.no_grad()
    def export(self, path):
        layout = Layout()
        for name, t in self.params().items():
            a = t.cpu().numpy()
            if not np.isfinite(a).all():
                raise ValueError(name)
            for i, tab in enumerate(layout.tables[:29]):
                tab[name][:] = a[i]
        path.write_bytes(layout.data)

    def forward(self, ids, tokens, meta, ctx, debug=False):
        rows, s, undo = tiles(ids)
        w = self.params()
        z = tokens[rows].float()-128
        h = (z @ w["q"][s]) * meta[rows, :1] * w["scale"][s, None]+w["bias"][s, None]
        if debug:
            return h.flatten(0, 1)[undo]
        c = ctx[rows].float()
        u, v = (h[:, :, :64]+c @ w["ctx"][s]+w["cb"][s, None]).chunk(2, -1)
        scores = h[:, :, 64:80] + (u.relu()*v) @ w["gate"][s]
        hidden = torch.cat((meta[rows, 1:], c), -1) @ w["r1"][s]+w["rb"][s, None]
        router = (hidden.relu() @ w["r2"][s]+w["out"][s, None]).softmax(-1)
        return (scores*router).sum(-1).flatten()[undo]
