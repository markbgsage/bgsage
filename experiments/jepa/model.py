"""One-pass cubeful checker scorer. Training-only sibling prediction and dynamics heads."""
import torch
from torch import nn
import torch.nn.functional as F


def gated(x):
    value, gate = x.chunk(2, dim=-1)
    return value * F.silu(gate)


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(320, 256)
        self.mix = nn.Linear(128, 128)
        self.latent = nn.Linear(128, 64)
        self.readout = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x):
        h = gated(self.stem(x))
        z = self.latent(h + F.silu(self.mix(h)))
        return self.readout(z).squeeze(-1), z


class SiblingPrediction(nn.Module):
    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(nn.Linear(64+196, 192), nn.SiLU(), nn.Linear(192, 64))
        self.inverse = nn.Linear(64, 196, bias=False)

    def forward(self, a, b, delta):
        # delta describes a counterfactual edit, not the opponent's next roll.
        pred = a + self.predict(torch.cat([a, delta], -1))
        prediction = (pred - b).square().mean()
        inverse = (self.inverse(b - a) - delta).square().mean()
        return prediction, inverse


def spread_loss(z, directions, normal):
    """VISReg-inspired scale floor and sliced shape loss, no stopped target."""
    centered = z - z.mean(0)
    std = (centered.square().mean(0) + 1e-5).sqrt()
    projected = (centered / std) @ F.normalize(directions, dim=0)
    shape = (projected.sort(dim=0).values - normal).square().mean()
    return F.relu(1.0 - std).mean() + shape


def quantiles(n, device):
    p = (torch.arange(n, device=device) + .5) / n
    return torch.special.ndtri(p)[:, None]


def supervised(scores, y, mask):
    # Within-turn differences dominate. Retain a smaller absolute calibration term.
    n = mask.sum(1, keepdim=True)
    gap = y.masked_fill(~mask, -torch.inf).amax(1, keepdim=True) - y
    err = scores - y
    centered = err - (err * mask).sum(1, keepdim=True) / n
    weight = mask / (1 + 8 * gap.clamp_min(0))
    relative = F.smooth_l1_loss(centered, torch.zeros_like(y), beta=.04, reduction="none")
    absolute = F.smooth_l1_loss(err, torch.zeros_like(y), beta=.15, reduction="none")
    fit = ((relative + .05 * absolute) * weight).sum() / weight.sum()
    policy = (scores.masked_fill(~mask, -torch.inf) / .035).softmax(1)
    return fit + .20 * (policy * gap).sum(1).mean()
