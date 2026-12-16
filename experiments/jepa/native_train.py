"""Jointly adapt a deployable native checker/cube readout. No benchmark access."""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from native_heads import Heads
from prepare import LOCAL
from reply_train import execute

KEYS = ("ids", "tokens", "meta", "ctx")
B, C = 1024, 1024


def load(parts, keys):
    files = [np.load(LOCAL / f"fixed_{p}.npz") for p in parts]
    return {k: torch.from_numpy(np.concatenate([f[k] for f in files])).cuda() for k in keys}


def indices(d):
    n = d["n"].long()
    starts = n.cumsum(0)-n
    slots = torch.arange(6, device=n.device)
    d["rows"] = starts[:, None]+slots.minimum(n[:, None]-1)
    d["mask"] = slots<n[:, None]


def cube_contexts(ctx):
    # Uncapped money. Neither branch allows immediate cube action by the roller.
    nd = ctx.clone()
    nd[:, 3] = 0
    tk = ctx.new_tensor([0,0,1,0,0,1,2,1,2,0,0,1,1,1,0,1,0,0,.5,1,1,0,0])
    return nd, tk.expand_as(nd)


def cube_values(out, ctx):
    nd, take = out.chunk(2)
    dt = torch.where((ctx[:, 16] == 1) & (take < 0), 4*take, 2*take)
    return torch.stack((nd, dt), -1)


def joint_input(d, rows, c, idx):
    return [torch.cat((d[k][rows], c[k][idx], c[k][idx])) for k in KEYS[:-1]] + [
        torch.cat((d["ctx"][rows], c["nd"][idx], c["tk"][idx]))]


def fit_loss(x, beta=.025):
    return F.smooth_l1_loss(x, torch.zeros_like(x), beta=beta, reduction="none")


def checker_loss(p, y, mask):
    # Position-dependent weights emphasize the close alternatives at the top.
    gap = y.masked_fill(~mask, -torch.inf).amax(1, keepdim=True)-y
    weight = mask/(1+30*gap.clamp_min(0))
    weight = weight/weight.sum(1, keepdim=True)
    e = p-y
    centered = e-(weight*e).sum(1, keepdim=True)
    return (weight*(fit_loss(centered)+.035*fit_loss(e, .12))).sum(1).mean()


def cube_loss(p, y):
    def margins(a):
        nd, dt = a.unbind(1)
        return torch.stack((dt.clamp_max(1)-nd, dt-1), -1)
    e = margins(p)-margins(y)
    return (fit_loss(e, .04)/(1+10*margins(y).abs())).mean()+.04*fit_loss(p-y, .1).mean()


def preference_loss(p, y, mask, base):
    # Find strong alternatives according to either the label or the incumbent.
    def gap(x):
        return x.masked_fill(~mask, -torch.inf).amax(1, keepdim=True)-x
    w = torch.minimum(gap(y), gap(base)).clamp_min(0)
    w = mask/(1+(w/.045).square())
    w = w/w.sum(1, keepdim=True)
    # Ask for small changes in relative equity. This suppresses moves where
    # raw S13 values and the training labels differ by a forced cube action.
    e = y-base
    correction = (e-(w*e).sum(1, keepdim=True)).clamp(-.035, .035)
    change = p-base
    residual = change-correction
    relative = residual-(w*residual).sum(1, keepdim=True)
    return (w*(fit_loss(relative, .015)+.10*fit_loss(change, .03))).sum(1).mean()


@torch.no_grad()
def original(model, d):
    return torch.cat([-model(*(d[k][i:i+32768] for k in KEYS))
                      for i in range(0, len(d["ids"]), 32768)])


def train(tag, d, c, val, steps, pairs=None):
    quant = tag in ("int8", "paired_int8")
    paired = tag.startswith("paired")
    close = paired or tag == "close"
    teacher = 0. if tag in ("labels", "paired_labels") else .45
    torch.manual_seed(1563 if tag == "paired_repeat" else 817)
    model = Heads(quant).cuda()
    if close:
        d["base"] = original(model, d)
        val["base"] = original(model, val)
    if paired:
        pairs["base"] = original(model, pairs)
        pairs["teacher"] = pairs["y"]
        d = {k: torch.cat((d[k], pairs[k])) for k in (*KEYS, "base", "y", "teacher", "n")}
        indices(d)
    lr = torch.tensor(.00001, device="cuda")
    opt = torch.optim.AdamW(model.delta.parameters(), lr=lr, weight_decay=.1,
                            fused=True, capturable=True)
    turns = torch.empty(B, device="cuda", dtype=torch.long)
    cubes = torch.empty(C, device="cuda", dtype=torch.long)
    avail = torch.where(c["ctx"][:, 15] == 1)[0]
    hold = avail[:32768]
    avail = avail[len(hold):]
    history = []

    def sample():
        if paired:
            start = len(d["n"])-len(pairs["n"])
            split = 512 if tag == "paired_half" else 768
            turns[:split].random_(start)
            turns[split:].random_(start, len(d["n"]))
        else:
            turns.random_(len(d["n"]))
        cubes.random_(len(avail))

    def step():
        opt.zero_grad(set_to_none=True)
        rows = d["rows"][turns].flatten()
        idx = avail[cubes]
        out = model(*joint_input(d, rows, c, idx))
        p = -out[:6*B].view(B, 6)
        q = cube_values(out[6*B:], c["ctx"][idx])
        y = torch.lerp(d["y"][rows], d["teacher"][rows], teacher)
        v = torch.lerp(c["y"][idx], c["teacher"][idx], teacher)
        if close:
            checker = preference_loss(p, y.view(B, 6), d["mask"][turns], d["base"][rows].view(B, 6))
        else:
            checker = checker_loss(p, y.view(B, 6), d["mask"][turns])
        cube = cube_loss(q, v)
        loss = checker+.25*cube
        loss.backward()
        opt.step()
        return torch.stack([checker.detach(), cube.detach()])

    @torch.no_grad()
    def record(t, metrics):
        inputs = joint_input(val, torch.arange(len(val["ids"]), device="cuda"), c, hold)
        out = model(*inputs)
        p = -out[:len(val["ids"])][val["rows"]]
        v = cube_values(out[len(val["ids"]):], c["ctx"][hold])
        y = val["y"][val["rows"]]
        mask = val["mask"]
        pick = p.masked_fill(~mask, -torch.inf).argmax(1, keepdim=True)
        regret = y.masked_fill(~mask, -torch.inf).amax(1)-y.gather(1, pick).flatten()
        if close:
            ck = preference_loss(p, y, mask, val["base"][val["rows"]]).item()
        else:
            ck = checker_loss(p, y, mask).item()
        cu = cube_loss(v, c["y"][hold]).item()
        score = ck+.25*cu
        row = dict(step=t, proxy=score, checker=ck, cube=cu, checker_regret=500*regret.mean().item())
        print(tag, t, *(round(x, 7) for x in list(row.values())[1:]), flush=True)
        if t and (len(history) == 1 or score < min(r["proxy"] for r in history[1:])):
            model.export(LOCAL / f"native_{tag}.dcfn")
        history.append(row)
        (LOCAL / f"native_{tag}.json").write_text(json.dumps(history, indent=2))

    record(0, [])
    execute(step, sample, lr, .00009, steps, max(1, steps//10), record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="+", choices=["labels", "reply", "int8", "close",
                                                    "paired", "paired_int8", "paired_labels",
                                                    "paired_repeat", "paired_half"])
    parser.add_argument("--steps", type=int, default=3600)
    args = parser.parse_args()
    torch.set_num_threads(1)
    val = load(["val"], KEYS+("y", "n"))
    indices(val)
    d = load(range(10, 4, -1), KEYS+("y", "teacher", "n"))
    indices(d)
    c = load(["cube"], KEYS+("y", "teacher"))
    c["nd"], c["tk"] = cube_contexts(c["ctx"])
    pairs = load(["pairs"], KEYS+("y", "n")) if any(t.startswith("paired") for t in args.arms) else None
    for tag in args.arms:
        train(tag, d, c, val, args.steps, pairs)
