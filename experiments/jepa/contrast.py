"""Shared-context correction for at most three 1P finalists. Training never loads a benchmark."""
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from prepare import LOCAL
from reply_train import execute
from native_train import fit_loss

K = 3
LIMIT = .070
B = 2048


def eligible(base, ids, valid):
    # Turn off the correction when a race or deep alternative competes.
    near = valid & (base >= base[:, :1]-LIMIT)
    return near & ((ids < 29) | ~near).all(1, keepdim=True) & (near.sum(1, keepdim=True) >= 2)


def weighted_mean(x, mask):
    m = mask.unsqueeze(-1)
    return (x*m).sum(1, keepdim=True)/m.sum(1, keepdim=True).clamp_min(1)


class Compare(nn.Module):
    """Shuffled or padded alternatives cannot supply order information."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(320, 192)
        self.mix = nn.Linear(192, 128)
        self.correction = nn.Linear(64, 1, bias=False)
        self.value = nn.Linear(96, 1)
        nn.init.zeros_(self.correction.weight)

    def forward(self, x, base, mask):
        # First 87 globals are already present in the normal S13 contact path.
        # Supply the turn's strength but keep the score difference out of the MLP.
        strength = weighted_mean(base.unsqueeze(-1), mask).expand_as(base.unsqueeze(-1))
        inp = torch.cat((x[..., :283], x[..., 297:], strength), -1)
        a, b = self.stem(F.pad(inp, (0, 13))).chunk(2, -1)
        h = a*b.relu()
        mean = weighted_mean(h, mask)
        u, v = self.mix(torch.cat((mean.expand_as(h), h-mean), -1)).chunk(2, -1)
        shift = self.correction(u*v.relu())
        shift = (shift-weighted_mean(shift, mask)).squeeze(-1)
        return .035*shift.tanh()*mask, self.value(h).squeeze(-1)


def load(names, include_ids=False):
    files = [np.load(LOCAL / f"contrast_{tag}.npz") for tag in names]
    d = {k: torch.from_numpy(np.concatenate([f[k] for f in files])).cuda()
         for k in ("x", "base", "n", "ids", "y", "teacher")}
    n = d["n"].long()
    ranks = torch.arange(6, device="cuda")
    rows = (n.cumsum(0)-n)[:, None] + torch.minimum(ranks, n[:, None]-1)
    s = d["base"][rows].masked_fill(ranks >= n[:, None], -torch.inf)
    top = rows.gather(1, s.topk(K, dim=1).indices)
    base, ids = d["base"][top], d["ids"][top]
    mask = eligible(base, ids, ranks[:K] < n[:, None])
    keep = mask.any(1)
    t = top[keep]
    print(names, "eligible", len(t), "of", len(n), flush=True)
    out = tuple(d[k][t] for k in ("x", "base", "y", "teacher"))+(mask[keep],)
    return out+(ids[keep],) if include_ids else out


def objective(net, data, teacher, auxiliary):
    x, base, y, alt, mask = data
    delta, val = net(x.float(), base, mask)
    target = torch.lerp(y, alt, teacher)
    def center(z):
        return z-weighted_mean(z.unsqueeze(-1), mask).squeeze(-1)
    residual = center(target-base).clamp(-.04, .04)
    rel = fit_loss(center(delta-residual), .012)
    # The auxiliary head has no access to the precise base score of each move.
    loss = rel+.035*fit_loss(delta)
    if auxiliary:
        loss = loss+.25*fit_loss(center(val-target), .035)+.025*fit_loss(val-target, .12)
    return ((loss*mask).sum()/mask.sum()), delta


def train(name, ordinary, extra, val):
    torch.manual_seed(7251)
    net = Compare().cuda()
    lr = torch.tensor(.00005, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, capturable=True, fused=True)
    count = len(ordinary[0])
    pool = [torch.cat((a,b)) for a,b in zip(ordinary, extra)]
    idx = torch.empty(B, dtype=torch.long, device="cuda")
    history = []

    def sample():
        idx[:1792].random_(count)
        idx[1792:].random_(count, len(pool[0]))

    def step():
        opt.zero_grad(set_to_none=True)
        loss, _ = objective(net, [a[idx] for a in pool], .0 if name=="label" else .4, name!="direct")
        loss.backward()
        opt.step()
        return loss.detach().reshape(1)

    @torch.no_grad()
    def record(t, vals):
        loss, change = objective(net, val, 0., False)
        _, s, y, _, mask = val
        best = (s+change).masked_fill(~mask, -torch.inf).argmax(1, keepdim=True)
        diff = (y[:, :1]-y.gather(1, best)).sum()*500/14042
        row = dict(step=t, loss=loss.item(), delta=diff.item(), changed=int((best!=0).sum()))
        print(name, row, flush=True)
        if not history or row["loss"] < min(r["loss"] for r in history):
            torch.save(net.state_dict(), LOCAL / f"compare_{name}.pt")
        history.append(row)

    record(0, [])
    execute(step, sample, lr, .0012, 5000, 500, record)
    (LOCAL / f"compare_{name}.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="+", choices=["joint", "label", "direct"])
    args = parser.parse_args()
    data = [load(tags) for tags in (list(range(10, 4, -1)), ["pairs"], ["val"])]
    for arm in args.arms:
        train(arm, *data)
