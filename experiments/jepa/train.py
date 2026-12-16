"""Matched GPU training. Uses identical minibatches and initial weights for both arms."""
import argparse
import json
import math
import numpy as np
import torch

from prepare import LOCAL
from model import Scorer, SiblingPrediction, quantiles, spread_loss, supervised


def arrays(name):
    with np.load(LOCAL / f"{name}.npz") as data:
        sizes = data["lens"]
        y = torch.from_numpy(data["eq"]).cuda()
    x = torch.from_numpy(np.load(LOCAL / f"{name}.npy", mmap_mode="c")).cuda()
    assert len(x) == len(y) == sizes.sum()
    start = np.cumsum(sizes) - sizes
    return x, y, torch.from_numpy(start).cuda(), torch.from_numpy(sizes).cuda()


def batch(data, ids, cols):
    x, y, offsets, sizes = data
    n = sizes[ids, None]
    valid = cols < n
    idx = offsets[ids, None] + cols * valid
    return x[idx].float(), y[idx], valid


@torch.no_grad()
def evaluate(net, val, cols):
    errors, codes = [], []
    for ids in torch.arange(len(val[2]), device="cuda").split(2048):
        x, y, mask = batch(val, ids, cols)
        scores, z = net(x)
        pick = scores.masked_fill(~mask, -torch.inf).argmax(1, keepdim=True)
        errors.append(y.masked_fill(~mask, -torch.inf).amax(1) - y.gather(1, pick).flatten())
        codes.append(z[:, 0])
    z = torch.cat(codes)
    eig = torch.linalg.eigvalsh(torch.cov(z.T)).clamp_min(1e-10)
    p = eig / eig.sum()
    return dict(validation_regret_500=float(torch.cat(errors).mean()*500),
                effective_rank=float(torch.exp(-p.xlogy(p).sum())),
                min_std=float(z.std(0).min()), mean_std=float(z.std(0).mean()))


def train(arm, args, data, val):
    torch.manual_seed(args.seed)
    net = Scorer().cuda()
    aux = SiblingPrediction().cuda()
    use_aux = arm != "control"
    params = list(net.parameters()) + (list(aux.parameters()) if use_aux else [])
    lr = torch.tensor(.0002, device="cuda")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=.01, fused=True, capturable=True)
    n = args.batch
    cols = torch.arange(6, device="cuda")[None, :]
    normal = quantiles(n, "cuda")
    ids = torch.empty(n, device="cuda", dtype=torch.long)
    rows = torch.arange(n, device="cuda")
    totals = torch.zeros(5, device="cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        x, y, mask = batch(data, ids, cols)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            scores, z = net(x)
        scores, z = scores.float(), z.float()
        fit = supervised(scores, y, mask)
        loss = fit
        totals[0].add_(fit.detach())
        if use_aux:
            size = mask.sum(1)
            pair = torch.rand(2, n, device="cuda")
            i = (pair[0] * size).long()
            j = (i + 1 + (pair[1] * (size-1)).long()) % size
            a, b = z[rows, i], z[rows, j]
            delta = x[rows, j, :196] - x[rows, i, :196]
            pred, inv = aux(a, b, delta)
            shape = spread_loss(a, torch.randn(64, 32, device="cuda"), normal)
            prediction = pred if arm == "jepa" else 0.
            loss = fit + .004 * (prediction + shape + 3 * inv)
            totals[1:4].add_(torch.stack([pred, inv, shape]).detach())
        loss.backward()
        totals[4].add_(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()

    # A separate RNG fixes training order even when the auxiliary loss draws random slices.
    order = torch.Generator(device="cuda").manual_seed(args.seed+1)

    def sample():
        torch.randint(len(data[2]), (n,), out=ids, generator=order, device="cuda")

    for _ in range(4):
        sample()
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    totals.zero_()
    best = math.inf
    prefix = LOCAL / f"{args.tag}_{arm}"
    history = []
    for t in range(1, args.steps+1):
        if (t-1) % 20 == 0:
            scale = min(1., (t+40)/400) * (.05 + .95 * math.cos(math.pi*t/(2*args.steps))**2)
            lr.fill_(.002 * scale)
        sample()
        graph.replay()
        if t % args.interval == 0 or t == args.steps:
            count = t - (history[-1]["step"] if history else 0)
            metrics = evaluate(net, val, cols)
            values = (totals / count).tolist()
            if not all(math.isfinite(x) for x in [*values, *metrics.values()]):
                raise ArithmeticError((t, values, metrics))
            totals.zero_()
            row = dict(arm=arm, step=t, **metrics,
                       **dict(zip(("fit", "prediction", "inverse", "spread", "grad_norm"), values)))
            print(json.dumps(row), flush=True)
            history.append(row)
            if metrics["validation_regret_500"] < best:
                best = metrics["validation_regret_500"]
                torch.save(dict(weights=net.state_dict(), step=t, args=vars(args)), prefix.with_suffix(".pt"))
            prefix.with_suffix(".json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--interval", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1216)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--arms", nargs="+", choices=["jepa", "control", "inverse"],
                        default=["jepa", "control"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        val = arrays("val")
        data = arrays("train")
        print("loaded", len(data[2]), torch.cuda.get_device_name(), flush=True)
        for arm in args.arms:
            train(arm, args, data, val)
