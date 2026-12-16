"""Static scorer and training-only opponent response targets."""
import torch
from torch import nn
import torch.nn.functional as F
from model import spread_loss, quantiles
from reply_data import WEIGHT


def point_lookup(device):
    v = torch.arange(-15, 16, device=device)
    return torch.stack([v > 0, v > 1, v > 2, (v - 3).clamp_min(0)*.5], 1)


def unpack(tokens, aux, lut):
    a = lut[tokens.long()].flatten(-2)
    b = lut[30-tokens.flip(-1).long()].flatten(-2)
    return torch.cat((a, aux[..., :2], b, aux[..., 2:]), -1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(128, 384)
        self.down = nn.Linear(192, 128)

    def forward(self, x):
        v, g = self.up(x).chunk(2, -1)
        return x + self.down(v * F.relu(g))


class ReplyScorer(nn.Module):
    """Board representation independent of cube, followed by a conditional readout."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(304, 512)
        self.body = nn.Sequential(nn.Linear(256, 128), Block(), Block(), Block())
        self.read = nn.Linear(128+24, 192)
        self.score = nn.Linear(96, 1)

    def features(self, x):
        v, g = self.stem(F.pad(x[..., :297], (0, 7))).chunk(2, -1)
        return self.body(v * F.relu(g))

    def forward(self, x):
        z = self.features(x)
        h = torch.cat([z, F.pad(x[..., 297:], (0, 1))], -1)
        v, g = self.read(h).chunk(2, -1)
        return self.score(v * F.silu(g)).squeeze(-1), z


class ReplyTraining(nn.Module):
    """Learn a representation of conditional equity swings and settlement chances."""
    def __init__(self, n, jepa):
        super().__init__()
        self.jepa = jepa
        self.direct = nn.Linear(128, 26)
        self.encode = nn.Sequential(nn.Linear(26, 96), nn.SiLU(), nn.Linear(96, 32))
        self.predict = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 32))
        self.reconstruct = nn.Linear(32, 26)
        self.register_buffer("weights", torch.tensor(WEIGHT))
        self.register_buffer("q", quantiles(n, "cpu"))

    def forward(self, z, y):
        r = y[:, :21]
        # Scaled swings preserve which specific rolls are dangerous. Multiplicity
        # weights distinguish doubles from non-doubles in the expected equity.
        swings = (r - (r @ self.weights)[:, None]) * 4
        target = torch.cat([swings, (y[:, 21:] - .2) * 3], dim=1)
        fit = F.mse_loss(self.direct(z), target)
        if not self.jepa:
            return fit, fit.detach(), fit.new_zeros(())
        code = self.encode(target)
        pred = self.predict(z)
        align = F.mse_loss(pred, code)
        spread = spread_loss(code, torch.randn(32, 32, device=z.device), self.q)
        recon = F.mse_loss(self.reconstruct(code), target)
        return fit + .1*align + .2*recon + .1*spread, fit.detach(), align.detach()


class RoutedScorer(ReplyScorer):
    """Eight learned residual values. Zero initialization preserves the parent score."""
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(152, 8)
        self.experts = nn.Linear(96, 8)
        nn.init.zeros_(self.experts.weight)
        nn.init.zeros_(self.experts.bias)

    def forward(self, x):
        z = self.features(x)
        h = torch.cat([z, F.pad(x[..., 297:], (0, 1))], -1)
        v, g = self.read(h).chunk(2, -1)
        state = v * F.silu(g)
        weights = self.router(h).float().softmax(-1)
        correction = (weights * self.experts(state).float()).sum(-1)
        return self.score(state).squeeze(-1).float() + correction, z
