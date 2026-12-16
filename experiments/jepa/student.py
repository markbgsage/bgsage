"""Compact static model with an auxiliary projection onto reply-teacher codes."""
import argparse
import gc
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import supervised
from prepare import LOCAL
from reply_model import RoutedScorer, point_lookup, unpack
from reply_train import checker_data, execute, validation


class Student(nn.Module):
    def __init__(self, outputs=1):
        super().__init__()
        self.stem = nn.Linear(288, 256)
        self.proj = nn.Linear(128, 64)
        self.up = nn.Linear(64, 192)
        self.down = nn.Linear(96, 64)
        self.gate = nn.Linear(64+128+32, 96)
        self.out = nn.Linear(48, outputs)

    def forward(self, x):
        a, b = self.stem(F.pad(x[..., :283], (0, 5))).chunk(2, -1)
        h = a*b.relu()
        z = self.proj(h)
        a, b = self.up(z).chunk(2, -1)
        z = z+self.down(a*b.relu())
        w = torch.cat([z, h, F.pad(x[..., -23:], (0, 9))], -1)
        a, b = self.gate(w).chunk(2, -1)
        return self.out(a*b.relu()).squeeze(-1), z


@torch.no_grad()
def target_codes(tok, aux, lut):
    teacher = RoutedScorer().cuda()
    teacher.load_state_dict(torch.load(LOCAL / "reply_routed.pt", map_location="cpu",
                                        weights_only=True)["weights"])
    teacher.eval()
    # A fixed projection lets a large bank of targets coexist with the input data on GPU.
    projection = torch.linalg.qr(torch.randn(128, 24, device="cuda"))[0]
    latent = torch.empty(len(tok), 24, device="cuda", dtype=torch.float16)
    values = torch.empty(len(tok), device="cuda")
    for i in range(0, len(tok), 32768):
        sl = slice(i, i+32768)
        x = unpack(tok[sl], aux[sl].float(), lut)
        pred, z = teacher(x)
        latent[sl] = z @ projection
        values[sl] = pred
    assert torch.isfinite(values).all() and torch.isfinite(latent).all()
    return values, latent


def train(arm, phase, steps, data, val, distilled):
    torch.manual_seed(1457)
    net = Student().cuda()
    project = nn.Linear(64, 24).cuda()
    if phase==2:
        ck = torch.load(LOCAL / f"student_{arm}_1.pt", weights_only=True)
        net.load_state_dict(ck["weights"])
        project.load_state_dict(ck["project"])
    tok, aux, y, offset, n = data
    lut = point_lookup("cuda")
    lr = torch.tensor(.00005, device="cuda")
    params = list(net.parameters())+list(project.parameters())
    opt = torch.optim.AdamW(params, lr=lr, capturable=True, fused=True)
    batch = torch.empty(1536, device="cuda", dtype=torch.long)
    cols = torch.arange(6, device="cuda")[None, :]
    history = []
    if distilled is not None:
        target, code = distilled
        sample = code[::64].float()
        mu, sd = sample.mean(0), sample.std(0).clamp_min(.01)

    def step():
        opt.zero_grad(set_to_none=True)
        mask = cols < n[batch, None]
        idx = offset[batch, None]+cols*mask
        x = unpack(tok[idx], aux[idx].float(), lut)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            pred, z = net(x)
        labels = y[idx]
        if arm != "control":
            labels = torch.lerp(labels, target[idx], .40)
        loss = supervised(pred.float(), labels, mask)
        if arm == "latent":
            t = (code[idx].float()-mu)/sd
            p = project(z.float())
            diff = p-t
            # Match both plan and the change between legal alternatives.
            pair = diff-(diff*mask[..., None]).sum(1, True)/mask.sum(1)[:, None, None]
            loss = loss + .004*F.smooth_l1_loss(p, t)+.008*pair.abs().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, .5)
        opt.step()
        return torch.stack([loss.detach(), norm])

    @torch.no_grad()
    def record(t, metrics):
        vx, vy, start, lens = val
        m = cols < lens[:, None]
        idx = start[:, None]+cols*m
        p, _ = net(vx[idx].float())
        truth = vy[idx]
        best = p.masked_fill(~m, -torch.inf).argmax(1, True)
        regret = truth.max(1, True).values-truth.gather(1, best)
        row = dict(step=t, loss=metrics[0], val=500*regret.mean().item())
        print(arm, phase, row, flush=True)
        if not history or row["val"] < min(r["val"] for r in history):
            torch.save(dict(weights=net.state_dict(), project=project.state_dict(), step=t),
                       LOCAL / f"student_{arm}_{phase}.pt")
        history.append(row)
        (LOCAL / f"student_{arm}_{phase}.json").write_text(json.dumps(history, indent=2))

    execute(step, lambda: batch.random_(len(n)), lr, .0014 if phase==1 else .00055,
            steps, steps//8, record)


def run(args):
    val = validation()
    for phase, prefix in enumerate(("unl","extra"), 1):
        data = checker_data([f"{prefix}{i}" for i in range(10,4,-1)])
        targets = None
        if args.arms != ["control"]:
            torch.manual_seed(676)
            targets = target_codes(data[0], data[1], point_lookup("cuda"))
            print("teacher projection ready", phase, flush=True)
        for arm in args.arms:
            train(arm, phase, args.steps, data, val, targets)
        del data, targets
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+", choices=["latent","value","control"])
    p.add_argument("--steps", type=int, default=16000)
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(p.parse_args())
