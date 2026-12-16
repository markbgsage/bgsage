"""Transfer the trained checker trunk to 1P no-double and double/take values."""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from model import Scorer
from prepare import LOCAL


def cube_net(tag="run"):
    if tag == "reply":
        from reply_model import ReplyScorer
        net = ReplyScorer()
        net.score = torch.nn.Linear(96, 2)
        return net
    net = Scorer()
    net.readout[-1] = torch.nn.Linear(64, 2)
    return net


def fit(data, tag, arm, unlimited=False):
    torch.manual_seed(739)
    state = torch.load(LOCAL / f"{tag}_{arm}.pt", map_location="cpu", weights_only=True)
    net = cube_net(tag)
    # The checker readout predicts the negative of roller equity. Start with
    # a sign flip and a two-stake estimate, then tune all parameters.
    weights = state["weights"]
    key = "score" if tag == "reply" else "readout.2"
    weights[key+".weight"] = torch.tensor([[-1.], [-2.]]) * weights[key+".weight"]
    weights[key+".bias"] = torch.tensor([-1., -2.]) * weights[key+".bias"]
    net.load_state_dict(weights)
    net.cuda()
    lr = torch.tensor(.0001, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.01, capturable=True, fused=True)
    idx = torch.empty(4096, device="cuda", dtype=torch.long)
    x, y = data
    total = torch.zeros((), device="cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        target = y[idx]
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            out, _ = net(x[idx].float())
        pred = out.float()
        margin = torch.minimum(pred[:, 1], torch.ones_like(pred[:, 1])) - pred[:, 0]
        truth = target[:, 1].clamp_max(1) - target[:, 0]
        loss = F.smooth_l1_loss(pred, target, beta=.1)
        loss += F.smooth_l1_loss(margin, truth, beta=.05)
        total.add_(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()

    for _ in range(4):
        idx.random_(len(x))
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    total.zero_()
    steps = 16000 if unlimited else (10000 if tag == "reply" else 6000)
    for t in range(steps):
        if t % 20 == 0:
            lr.fill_(.0006 * (.05 + .95 * math.cos(math.pi*t/(2*steps))**2))
        idx.random_(len(x))
        graph.replay()
        if (t+1) % 1000 == 0:
            loss = float(total)/1000
            if not math.isfinite(loss):
                raise ValueError(loss)
            print(arm, t+1, loss, flush=True)
            total.zero_()
    torch.save(net.state_dict(), LOCAL / f"{tag}_{arm}_cube.pt")


def actions(values):
    nd, dt = values.T
    return np.minimum(1., dt) > nd, dt <= 1.


def losses(values, refs):
    double, take = actions(values)
    nd, dt, dp, has_double, has_take = refs.T
    assert np.isfinite(values).all()
    best_double = np.minimum(dt, dp)
    d = np.maximum(nd, best_double) - np.where(double, best_double, nd)
    t = np.where(take, dt, dp) - best_double
    return d * has_double + t * has_take


def error(values, refs):
    return int(refs[:, 3:].sum()), float(losses(values, refs).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="run")
    parser.add_argument("--unlimited", action="store_true")
    args = parser.parse_args()
    if args.unlimited and args.tag != "reply":
        parser.error("--unlimited requires --tag reply")
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        name = "unl_cube" if args.unlimited else "cube"
        data = [torch.from_numpy(np.load(LOCAL / f"{s}.npy", mmap_mode="c")).cuda()
                for s in (name, name+"_y")]
        print("eligible cube positions", len(data[0]), flush=True)
        for arm in (["plain"] if args.unlimited else ["jepa", "control"]):
            fit(data, args.tag, arm, args.unlimited)
