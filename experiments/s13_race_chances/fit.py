# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Fit the race chances of the Stage 13 network file on top of its frozen trunk.

Usage: fit.py MODEL.dcfn TRAIN.npz TEST.npz OUT.dcfn

Writes a linear readout per race specialist into spare columns of its head and
sets the file's ``race chances`` flag. No other byte changes. See README.md.
Needs CUDA PyTorch and an importable ``bgbot_cpp``.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "experiments/cubeful_net")]
import bgbot_cpp
import torch
import torch.nn.functional as F
from dcfn_v5_funnel_model import boards_i8_to_emb28_gpu

HEADER = [0x4e464344, 6, 0x214006b, 35, 2, 160, 96, 128, 2, 128, 64, 96, 2, 32, 16, 32, 160, 96, 128, 2]
S, B, M, HEAD = 128, 64, 96, 96          # race stem, trunk, block and head widths
WARN = "unexpected Stage 13 file layout"
OLD, NEW, FLAG = 80, 86, 128             # head columns of the old and new logits, and the header flag


class RaceTrunk:
    """The frozen stem and trunk of race specialist 0 (short) or 1 (long)."""

    def __init__(self, raw, spec):
        contact = (160 + 8) * 96 + 2 * ((96 + 8) * 256 + (128 + 8) * 96) + (256 + 8) * 96
        tail = 4 * (24 * 64 + 32 * 16 + 40 * 32 + 33 * 16) + 54 * 78 * 2 + 24 * 78 * 4
        lin = lambda k, m: (k + 8) * m
        race = lin(S, B) + 2 * (lin(B, 2 * M) + lin(M, B)) + lin(S + B, HEAD) + tail
        stem = (808 + 24 + 2) * 2 * S * 2
        stems = 80 + (14 * (808 + 112 + 2) + 6 * (808 + 144 + 2)) * 320 * 2
        specs = stems + 2 * stem + 35 * (contact + tail)
        assert specs + 2 * race + 6 * ((808 + 144 + 2) * 320 * 2 + contact + tail) == len(raw), WARN
        self.raw, self.at = raw, stems + spec * stem
        self.emb = self.read(808, 2 * S, dt="<f2")
        self.glob = self.read(24, 2 * S, dt="<f2")
        self.bias = self.read(2 * S)
        self.at = specs + spec * race
        self.layers = [self.linear(S, B), *(self.linear(*s) for _ in range(2) for s in ((B, 2 * M), (M, B)))]
        self.head_at = self.at               # int8 [S+B][HEAD], scale[HEAD], bias[HEAD]

    def read(self, *shape, dt="<f4"):
        a = np.frombuffer(self.raw, dt, int(np.prod(shape)), self.at).reshape(shape)
        self.at += a.nbytes
        return torch.tensor(a.astype(np.float32), device="cuda")

    def linear(self, k, m):
        w = self.read(k, m, dt="i1")
        return w * self.read(m), self.read(m)

    @staticmethod
    def rounded(x):
        scale = x.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
        return torch.round(x / scale) * scale

    @torch.no_grad()
    def features(self, boards, glob):
        """The head's input, as the engine rounds it."""
        z = F.embedding_bag(boards_i8_to_emb28_gpu(torch.as_tensor(boards, device="cuda")),
                            F.pad(self.emb, (0, 0, 0, 1)), mode="sum")
        z = z + torch.as_tensor(glob, device="cuda") @ self.glob + self.bias
        h = F.relu(z[:, :S]) * z[:, S:]
        apply = lambda x, layer: self.rounded(x) @ layer[0] + layer[1]
        d = apply(h, self.layers[0])
        for i in (1, 3):
            u, v = apply(d, self.layers[i]).chunk(2, 1)
            d = d + apply(F.relu(u) * v, self.layers[i + 1])
        return self.rounded(torch.cat((h, d), 1))


def possible(boards):
    """Which of [win 1/2/3, loss 1/2/3] can happen, with the engine's rules."""
    ours, theirs = np.maximum(boards[:, 1:25], 0), np.maximum(-boards[:, 1:25], 0)
    n, m = ours.sum(1), theirs.sum(1)

    def escapes(count, winner, rolls):     # count[:, s-1]: checkers s steps from getting out
        turns = (winner + 3) // 4 - rolls
        steps = np.arange(1, 7)
        twos, ones = (count * (steps // 2)).sum(1), (count * (steps % 2)).sum(1)
        return np.where(ones > turns, twos + ones - turns <= turns, 2 * (twos - turns) <= turns - ones)

    back, ours_back = theirs[:, 5::-1], ours[:, 18:24]
    win3 = (m == 15) & (back.sum(1) > 0) & ~escapes(back, n, 1)
    loss3 = (n == 15) & (ours_back.sum(1) > 0) & ~escapes(ours_back, m, 0)
    yes = np.ones(len(boards), bool)
    return np.stack((yes, m == 15, win3, yes, n == 15, loss3), 1)


def load(path):
    d = np.load(path)
    boards, p = d["boards"], d["chances"].astype(np.float32)
    glob, spec = bgbot_cpp.encode_dcfn_v6_boards_batch(boards, 16, 35, 2)
    can = possible(boards)
    p = np.stack((p[:, 0] - p[:, 1], p[:, 1] - p[:, 2], p[:, 2], 1 - p[:, 0] - p[:, 3], p[:, 3] - p[:, 4], p[:, 4]), 1)
    p = np.clip(p, 0, 1) * can
    p /= p.sum(1, keepdims=True)
    straggler = (boards[:, 1:7] < 0).any(1) | (boards[:, 19:25] > 0).any(1)
    return dict(boards=boards, glob=glob[:, :24], spec=spec - 35, can=can, p=p, source=d["source"], straggler=straggler)


def cumulative(q):
    return torch.stack((q[:, :3].sum(1), q[:, 1] + q[:, 2], q[:, 2], q[:, 4] + q[:, 5], q[:, 5]), 1)


def report(name, q, p, rows):
    for label, r in rows:
        e = (cumulative(q[r]) - cumulative(p[r])).abs()
        print(f"  {name:22} {label:20} {int(r.sum()):8,} | mean error win {e[:, 0].mean():.4f} gammon {e[:, 1].mean():.4f}/{e[:, 3].mean():.4f}"
              f" backgammon {e[:, 2].mean():.4f}/{e[:, 4].mean():.4f} | off by >0.1 {(e.amax(1) > .1).float().mean():.2%}, worst {e.max():.2f}", flush=True)


def main():
    raw = bytearray(Path(sys.argv[1]).read_bytes())
    header = np.frombuffer(raw, "<u4", 20)
    assert [*header[:2], int(header[2]) & ~FLAG, *header[3:]] == HEADER, WARN
    train, test = load(sys.argv[2]), load(sys.argv[3])
    seen = set(map(bytes, train["boards"]))
    fresh = np.array([bytes(b) not in seen for b in test["boards"]])
    gpu = lambda a: torch.as_tensor(a, device="cuda")
    for spec, kind in ((0, "short"), (1, "long")):
        trunk = RaceTrunk(raw, spec)
        feats = lambda d, r: torch.cat([trunk.features(d["boards"][i], d["glob"][i]) for i in np.array_split(np.nonzero(r)[0], 1 + r.sum() // 65536)])
        a, b = train["spec"] == spec, (test["spec"] == spec) & fresh
        x, y, can = feats(train, a), gpu(train["p"][a]), gpu(train["can"][a])
        xt, yt, cant = feats(test, b), gpu(test["p"][b]), gpu(test["can"][b])
        rows = [(n, gpu(m[b])) for n, m in (("games", test["source"] == 0), ("games, straggler", (test["source"] == 0) & test["straggler"]), ("synthetic", test["source"] == 1))]
        trunk.at = trunk.head_at
        w, bias = trunk.linear(S + B, HEAD)
        chance = lambda z, c: z.masked_fill(~c, -1e9).softmax(1)
        report(kind + ": before", chance(xt @ w[:, OLD:OLD + 6] + bias[OLD:OLD + 6], cant), yt, rows)
        # The file holds 8-bit weights with one scale per output. Round them in
        # the forward pass, so that the fit allows for it. Steps are taken in
        # standardized features, which have very different sizes.
        mu, sd = x.mean(0), x.std(0)
        sd = sd.clamp_min(.1 * sd.median())
        weight = torch.zeros(S + B, 6, device="cuda", requires_grad=True)
        offset = torch.zeros(6, device="cuda", requires_grad=True)

        def rounded():
            full = weight / sd[:, None]
            scale = full.detach().abs().amax(0).clamp_min(1e-8) / 127
            q = torch.round(full.detach() / scale)
            return full + (q * scale - full).detach(), q, scale

        torch.manual_seed(1)
        steps, opt = 60_000, torch.optim.Adam([weight, offset], lr=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 1e-5)
        for _ in range(steps):
            i = torch.randint(len(x), (8192,), device="cuda")
            logp = ((x[i] - mu) @ rounded()[0] + offset).masked_fill(~can[i], -1e9).log_softmax(1)
            loss = (-(y[i] * logp.masked_fill(~can[i], 0)).sum(1).mean()
                    + 4 * (cumulative(logp.exp()) - cumulative(y[i])).square().sum(1).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            _, q, scale = rounded()
            fb = offset - mu @ (q * scale)
            report(kind + ": after", chance(xt @ (q * scale) + fb, cant), yt, rows)
        n, at = (S + B) * HEAD, trunk.head_at
        cols = slice(NEW, NEW + 6)
        np.frombuffer(raw, "i1", n, at).reshape(S + B, HEAD)[:, cols] = q.cpu().numpy()
        np.frombuffer(raw, "<f4", HEAD, at + n)[cols] = scale.cpu().numpy()
        np.frombuffer(raw, "<f4", HEAD, at + n + 4 * HEAD)[cols] = fb.cpu().numpy()
    header[2] |= FLAG
    Path(sys.argv[4]).write_bytes(raw)
    print("wrote", sys.argv[4])


if __name__ == "__main__":
    main()
