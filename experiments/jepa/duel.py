"""A training and offline accuracy probe for a bounded, antisymmetric top-two correction."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import LOCAL, encode
from native_heads import Heads
from native_train import KEYS, load, original, indices
from reply_model import point_lookup, unpack
from reply_train import execute


def features(x, scores):
    # Keep only cheap point occupancies, bar/off, owner, and a shared strength scalar.
    mean = scores.mean(1, keepdim=True).expand_as(scores).unsqueeze(-1)
    return F.pad(torch.cat([x[..., :196], x[..., 297:300], mean], -1), (0, 8))


class Duel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(208, 128)
        self.join = nn.Linear(128, 128)
        self.value = nn.Linear(64, 1, bias=False)
        nn.init.zeros_(self.value.weight)

    def forward(self, x):
        a, b = self.encode(x).chunk(2, -1)
        z = a*b.relu()
        shared = z.mean(1, keepdim=True)
        a, b = self.join(torch.cat((shared.expand_as(z), z-shared), -1)).chunk(2, -1)
        score = self.value(a*b.relu()).squeeze(-1)
        return .04*torch.tanh(score[:, 0]-score[:, 1])


def finalists(scores, rows, mask):
    ranked = scores[rows].masked_fill(~mask, -torch.inf)
    chosen = ranked.topk(2, 1).indices
    return rows.gather(1, chosen)


@torch.no_grad()
def prepare():
    rng = np.random.default_rng(10834)
    net = Heads().cuda()
    lut = point_lookup("cuda")
    for tag in ("val", "pairs", *range(10, 4, -1)):
        d = load([tag], KEYS+("n", "y"))
        indices(d)
        s = original(net, d)
        pick = finalists(s, d["rows"], d["mask"])
        y = d["y"][pick]
        pair = s[pick]
        if tag == "val":
            data = np.load(LOCAL / "val.npz")
            keep = (data["ctx"][:, 2] == 0) & ((data["ctx"][:, 4] & 2) != 0)
            x = np.load(LOCAL / "val.npy")[np.repeat(keep, data["lens"])]
            x = torch.from_numpy(x).cuda().float()[pick]
        elif tag == "pairs":
            b = np.load(LOCAL / "fixed_pairs.npz")["b"]
            ctx = np.tile(np.array([1,0,0,0,6,0], np.int16), (len(b), 1))
            x = torch.from_numpy(encode(b, ctx)).cuda()[pick]
        else:
            src = np.load(LOCAL / f"unl{tag}.npz")
            n = src["lens"]
            turns = np.sort(rng.choice(len(n), 140000, replace=False))
            np.testing.assert_array_equal(n[turns], d["n"].cpu().numpy())
            starts = torch.from_numpy((np.cumsum(n)-n)[turns]).cuda()
            idx = (pick-d["rows"][:, :1]+starts[:, None]).cpu().numpy()
            np.testing.assert_array_equal(src["eq"][idx], y.cpu().numpy())
            t, a = [np.load(LOCAL / f"unl{tag}_{k}.npy", mmap_mode="r")[idx]
                    for k in ("ids", "aux")]
            x = unpack(torch.from_numpy(t).cuda(), torch.from_numpy(a).cuda(), lut)
        delta = pair[:, 0]-pair[:, 1]
        target = y[:, 0]-y[:, 1]
        # Restrict to decisions where a bounded correction could change the pick.
        ok = (delta < .04) & (d["ids"][pick].amax(1) < 29)
        feat = features(x, pair)[ok].half()
        np.savez(LOCAL / f"duel_{tag}.npz", x=feat.cpu().numpy(), gap=delta[ok].cpu().numpy(),
                 truth=target[ok].cpu().numpy())
        print(tag, int(ok.sum()), flush=True)


def data(tags):
    inputs = [np.load(LOCAL / f"duel_{t}.npz") for t in tags]
    return tuple(torch.from_numpy(np.concatenate([f[k] for f in inputs])).cuda()
                 for k in ("x", "gap", "truth"))


def train():
    torch.manual_seed(902)
    net = Duel().cuda()
    lr = torch.tensor(.00005, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, fused=True, capturable=True)
    val, turns, pairs = data(["val"]), data(range(10, 4, -1)), data(["pairs"])
    x, gap, truth = (torch.cat([a,b]) for a,b in zip(turns, pairs))
    idx = torch.empty(2048, device="cuda", dtype=torch.long)
    history = []

    def sample():
        idx[:1792].random_(len(turns[0]))
        idx[1792:].random_(len(turns[0]), len(gap))

    def step():
        opt.zero_grad(set_to_none=True)
        corr = net(x[idx].float())
        residual = truth[idx]-gap[idx]
        loss = F.smooth_l1_loss(corr, residual, beta=.015)
        loss.backward()
        opt.step()
        return torch.stack([loss.detach()])

    @torch.no_grad()
    def record(t, vals):
        vx, g, y = val
        adj = net(vx.float())
        diff = torch.where(g+adj < 0, y, 0.)
        proxy = F.smooth_l1_loss(adj, y-g, beta=.015).item()
        row = dict(step=t, proxy=proxy, switches=int((diff != 0).sum()),
                   delta_checker_500=float(diff.sum())*500/14042)
        print(row, flush=True)
        if not history or proxy < min(r["proxy"] for r in history):
            torch.save(net.state_dict(), LOCAL / "duel.pt")
        history.append(row)

    execute(step, sample, lr, .001, 5000, 500, record)
    (LOCAL / "duel.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare()
    train()
