"""Train the response model and a matched no-JEPA control on one GPU."""
import argparse
import json
import math

import numpy as np
import torch

from prepare import LOCAL
from model import supervised
from reply_model import ReplyScorer, ReplyTraining, RoutedScorer, unpack, point_lookup
from train import evaluate

NAMES = [f"unl{i}" for i in range(10, 4, -1)]
BATCH = 1536


def load(names, suffix):
    arrays = [np.load(LOCAL / f"{p}_{suffix}.npy", mmap_mode="c") for p in names]
    size = sum(map(len, arrays))
    dest = torch.empty((size, arrays[0].shape[1]), device="cuda",
                       dtype=torch.from_numpy(arrays[0]).dtype)
    start = 0
    for arr in arrays:
        dest[start:start+len(arr)].copy_(torch.from_numpy(arr))
        start += len(arr)
    return dest


def checker_data(names=NAMES):
    parts = [np.load(LOCAL / f"{p}.npz") for p in names]
    n = np.concatenate([p["lens"] for p in parts])
    y = np.concatenate([p["eq"] for p in parts])
    tok, extra = load(names, "ids"), load(names, "aux")
    assert n.sum() == len(y) == len(tok) == len(extra)
    print("training turns", len(n), "boards", len(y), flush=True)
    return tok, extra, *(torch.from_numpy(a).cuda() for a in (y, np.cumsum(n)-n, n))


def validation():
    with np.load(LOCAL / "val.npz") as d:
        c, n, y = d["ctx"], d["lens"], d["eq"]
    keep = (c[:, 2] == 0) & ((c[:, 4] & 2) != 0)
    mask = np.repeat(keep, n)
    x = np.load(LOCAL / "val.npy", mmap_mode="r")[mask]
    n = n[keep]
    print("validation turns", len(n), flush=True)
    return tuple(torch.from_numpy(a).cuda() for a in (x, y[mask], np.cumsum(n)-n, n))


def execute(step, sample, lr, peak, steps, interval, record):
    for _ in range(4):
        sample()
        metrics = step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        metrics = step()
    for t in range(1, steps+1):
        if (t-1) % 20 == 0:
            scale = min(1., (t+50)/500) * (.04 + .96 * math.cos(math.pi*t/(2*steps))**2)
            lr.fill_(peak * scale)
        sample()
        graph.replay()
        if t % interval == 0 or t == steps:
            vals = metrics.tolist()
            if not all(map(math.isfinite, vals)):
                raise ArithmeticError((t, vals))
            record(t, vals)


def pretrain(arm, data, steps):
    torch.manual_seed(125)
    n = 4096
    tok, extra, labels = data
    lut = point_lookup("cuda")
    net = ReplyScorer().cuda()
    head = ReplyTraining(n, arm == "jepa").cuda()
    params = list(net.parameters())+list(head.parameters())
    lr = torch.tensor(.0001, device="cuda")
    opt = torch.optim.AdamW(params, lr=lr, fused=True, capturable=True)
    order = torch.Generator(device="cuda").manual_seed(126)
    idx = torch.empty(n, device="cuda", dtype=torch.long)

    def step():
        opt.zero_grad(set_to_none=True)
        x = unpack(tok[idx], extra[idx].float(), lut)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            z = net.features(x)
        loss, direct, align = head(z.float(), labels[idx])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        return torch.stack([loss.detach(), direct, align, norm])

    def sample():
        idx.random_(len(labels), generator=order)

    def record(t, vals):
        print("response", arm, t, vals, flush=True)

    execute(step, sample, lr, .0012, steps, 1000, record)
    torch.save(net.state_dict(), LOCAL / f"reply_{arm}_init.pt")


def tune(arm, data, val, steps, extend=False):
    torch.manual_seed(127)
    net = (RoutedScorer() if arm == "routed" else ReplyScorer()).cuda()
    if extend:
        state = torch.load(LOCAL / "reply_jepa.pt", weights_only=True)["weights"]
        missing, unexpected = net.load_state_dict(state, strict=False)
        assert not unexpected and set(missing) == ({"router.weight", "router.bias",
            "experts.weight", "experts.bias"} if arm == "routed" else set())
    else:
        net.load_state_dict(torch.load(LOCAL / f"reply_{arm}_init.pt", weights_only=True))
    tok, extra, eq, start, sizes = data
    lr = torch.tensor(.0001, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, fused=True, capturable=True)
    order = torch.Generator(device="cuda").manual_seed(128)
    ids = torch.empty(BATCH, device="cuda", dtype=torch.long)
    lut = point_lookup("cuda")
    cols = torch.arange(6, device="cuda")[None, :]
    history = []

    def step():
        opt.zero_grad(set_to_none=True)
        valid = cols < sizes[ids, None]
        idx = start[ids, None] + cols*valid
        x = unpack(tok[idx], extra[idx].float(), lut)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            scores, _ = net(x)
        loss = supervised(scores.float(), eq[idx], valid)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
        opt.step()
        return torch.stack([loss.detach(), norm])

    def sample():
        ids.random_(len(sizes), generator=order)

    def record(t, vals):
        metrics = evaluate(net, val, cols)
        row = dict(step=t, arm=arm, **metrics)
        print(json.dumps(row), flush=True)
        if not history or metrics["validation_regret_500"] < min(r["validation_regret_500"] for r in history):
            torch.save(dict(weights=net.state_dict(), step=t), LOCAL / f"reply_{arm}.pt")
        history.append(row)
        (LOCAL / f"reply_{arm}.json").write_text(json.dumps(history, indent=2))

    execute(step, sample, lr, .00048 if extend else .0012, steps, 2000, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["pretrain", "tune", "extend"])
    p.add_argument("--arms", nargs="+", choices=["jepa", "control"], default=["jepa", "control"])
    args = p.parse_args()
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.stage == "pretrain":
            data = [load(["base", "sib"], key) for key in ("ids", "aux", "response")]
            for arm in args.arms:
                pretrain(arm, data, 8000)
        elif args.stage == "extend":
            data = checker_data([f"extra{i}" for i in range(10, 4, -1)])
            val = validation()
            for arm in ("routed", "plain"):
                tune(arm, data, val, 18000, extend=True)
        else:
            data, val = checker_data(), validation()
            for arm in args.arms:
                tune(arm, data, val, 20000)
