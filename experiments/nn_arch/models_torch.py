#!/usr/bin/env python3
"""Candidate Neural Network Architectures for CPU-first Backgammon Evaluation."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def probs5_to_outcomes6(p5: torch.Tensor) -> torch.Tensor:
    """Convert [W, Gw, Bw, Gl, Bl] into 6 mutually exclusive outcome probs summing to 1.

    Order: [Bw (+3), Gw_only (+2), SingleW (+1), SingleL (-1), Gl_only (-2), Bl (-3)]
    """
    w = p5[:, 0].clamp(0.0, 1.0)
    gw = torch.minimum(p5[:, 1].clamp(0.0, 1.0), w)
    bw = torch.minimum(p5[:, 2].clamp(0.0, 1.0), gw)
    gl = torch.minimum(p5[:, 3].clamp(0.0, 1.0), 1.0 - w)
    bl = torch.minimum(p5[:, 4].clamp(0.0, 1.0), gl)

    q0 = bw
    q1 = (gw - bw).clamp(min=0.0)
    q2 = (w - gw).clamp(min=0.0)
    q5 = bl
    q4 = (gl - bl).clamp(min=0.0)
    q3 = ((1.0 - w) - gl).clamp(min=0.0)

    q = torch.stack([q0, q1, q2, q3, q4, q5], dim=-1)
    q = q / q.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return q


def logits6_to_probs5(logits6: torch.Tensor) -> torch.Tensor:
    """Convert 6 outcome logits -> [W, Gw, Bw, Gl, Bl] cumulative probabilities."""
    p = F.softmax(logits6, dim=-1)
    bw = p[:, 0]
    gw = p[:, 0] + p[:, 1]
    w = gw + p[:, 2]
    bl = p[:, 5]
    gl = p[:, 4] + p[:, 5]
    return torch.stack([w, gw, bw, gl, bl], dim=-1)


def probs5_equity(p5: torch.Tensor) -> torch.Tensor:
    return 2.0 * p5[:, 0] - 1.0 + p5[:, 1] - p5[:, 3] + p5[:, 2] - p5[:, 4]


class BackgammonLoss(nn.Module):
    """Composite 6-outcome KL/Cross-Entropy + Cubeless Equity MSE & Smooth-L1 loss."""

    def __init__(self, eq_mse_weight: float = 0.5, eq_l1_weight: float = 0.15):
        super().__init__()
        self.eq_mse_weight = eq_mse_weight
        self.eq_l1_weight = eq_l1_weight

    def forward(
        self,
        logits6: torch.Tensor,
        target_q6: torch.Tensor,
        target_eq: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        log_p = F.log_softmax(logits6, dim=-1)
        ce = -(target_q6 * log_p).sum(dim=-1)

        p = log_p.exp()
        pred_eq = 3.0 * p[:, 0] + 2.0 * p[:, 1] + p[:, 2] - p[:, 3] - 2.0 * p[:, 4] - 3.0 * p[:, 5]
        diff = pred_eq - target_eq
        loss = ce + self.eq_mse_weight * (diff * diff) + self.eq_l1_weight * F.smooth_l1_loss(
            pred_eq, target_eq, reduction="none", beta=0.02
        )
        if sample_weight is not None:
            return (loss * sample_weight).sum() / sample_weight.sum()
        return loss.mean()


# ------------------------ Quantization Helpers (STE) ------------------------

def ste_round_clamp(x: torch.Tensor, scale: float, lo: int, hi: int) -> torch.Tensor:
    q = torch.clamp(torch.round(x * scale), lo, hi)
    dq = q / scale
    return x + (dq - x).detach()


def screlu(x: torch.Tensor) -> torch.Tensor:
    c = torch.clamp(x, 0.0, 1.0)
    return c * c


def pairwise_crelu(x: torch.Tensor, qat: bool = False) -> torch.Tensor:
    """Split [B, 2*H] into u, v of [B, H] and compute clamp(u,0,1) * clamp(v,0,1)."""
    c = torch.clamp(x, 0.0, 1.0)
    if qat:
        c = ste_round_clamp(c, 127.0, 0, 127)
    u, v = c.chunk(2, dim=-1)
    prod = u * v
    if qat:
        # Mirrors C++ `(u_i16 * v_i16) >> 7` -> uint8 in [0..127]
        prod = ste_round_clamp(prod, 127.0, 0, 127)
    return prod


class QATLinear(nn.Linear):
    """Linear layer supporting INT8 weight fake-quantization with per-row scale."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.qat = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.qat:
            return F.linear(x, self.weight, self.bias)
        # Per-output-channel symmetric int8 quantization [-127, 127]
        w_max = self.weight.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        scale = 127.0 / w_max
        w_q = torch.clamp(torch.round(self.weight * scale), -127, 127) / scale
        w_ste = self.weight + (w_q - self.weight).detach()
        return F.linear(x, w_ste, self.bias)


# ======================== Candidate Architectures ========================

class Modern1LayerMLP(nn.Module):
    """1-hidden-layer baseline trained with modern 6-way Softmax + AdamW (Sigmoid or SCReLU)."""

    def __init__(self, n_inputs: int, n_hidden: int, act: str = "sigmoid"):
        super().__init__()
        self.fc1 = nn.Linear(n_inputs, n_hidden)
        self.fc2 = nn.Linear(n_hidden, 6)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        if self.act == "sigmoid":
            h = torch.sigmoid(h)
        elif self.act == "screlu":
            h = screlu(h)
        else:
            h = F.silu(h)
        return self.fc2(h)


class RawBoardPairwiseNNUE(nn.Module):
    """NNUE Architecture: 808-state discrete board EmbeddingBag (+ optional FastO1 globals)
    -> Pairwise CReLU (2*H0 -> H0) -> H1 (SCReLU) -> H2 (SCReLU) -> 6-Softmax.

    Supports INT16 accumulator + INT8 hidden QAT for ultra-fast AVX2 CPU inference!
    """

    def __init__(
        self,
        h0_pairs: int = 128,
        h1: int = 64,
        h2: int = 32,
        n_fast_globals: int = 0,
    ):
        super().__init__()
        self.h0_pairs = h0_pairs
        self.acc_dim = 2 * h0_pairs
        self.n_fast_globals = n_fast_globals
        self.qat = False

        # 808 discrete (slot, count) embeddings summed across 28 board slots
        self.embed = nn.EmbeddingBag(808, self.acc_dim, mode="sum")
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.08)
        self.acc_bias = nn.Parameter(torch.full((self.acc_dim,), 0.25))

        if n_fast_globals > 0:
            self.fast_proj = nn.Linear(n_fast_globals, self.acc_dim, bias=False)
        else:
            self.fast_proj = None

        self.fc1 = QATLinear(h0_pairs, h1)
        self.fc2 = QATLinear(h1, h2) if h2 > 0 else None
        out_in = h2 if h2 > 0 else h1
        self.fc_out = nn.Linear(out_in, 6)

    def set_qat(self, enabled: bool = True) -> None:
        self.qat = enabled
        self.fc1.qat = enabled
        if self.fc2 is not None:
            self.fc2.qat = enabled

    def forward(self, raw28_idx: torch.Tensor, fast_globals: torch.Tensor | None = None) -> torch.Tensor:
        acc = self.embed(raw28_idx.long()) + self.acc_bias
        if self.fast_proj is not None and fast_globals is not None:
            acc = acc + self.fast_proj(fast_globals)
        if self.qat:
            # INT16 accumulator with scale 256 -> range [-128, +127] without overflow
            acc = ste_round_clamp(acc, 256.0, -32000, 32000)

        h0 = pairwise_crelu(acc, qat=self.qat)
        h1 = screlu(self.fc1(h0))
        if self.qat:
            h1 = ste_round_clamp(h1, 127.0, 0, 127)
        if self.fc2 is not None:
            h2 = screlu(self.fc2(h1))
            if self.qat:
                h2 = ste_round_clamp(h2, 127.0, 0, 127)
            return self.fc_out(h2)
        return self.fc_out(h1)


class DiceConv1DNet(nn.Module):
    """Spatial 1D Dice-Kernel Convolutional ResNet over the 24 board points + bar/off context."""

    def __init__(self, channels: int = 48, mlp_dim: int = 96):
        super().__init__()
        # Per-point state [-15..+15] -> 31 states
        self.pt_embed = nn.Embedding(31, channels)
        # Positional bias for each of the 24 points
        self.pos_embed = nn.Parameter(torch.randn(1, channels, 24) * 0.05)
        # Bar & borne-off embeddings (4 slots x 16 states)
        self.aux_embed = nn.EmbeddingBag(64, channels * 2, mode="sum")

        # Kernel size 7 covers dice distances 1..6 natively!
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=7, padding=3)
        self.conv_dil = nn.Conv1d(channels, channels, kernel_size=5, padding=4, dilation=2)

        # Pool across 4 board quadrants (home, outer, opp-outer, opp-home) -> 4 * channels
        in_mlp = 4 * channels + 2 * channels
        self.fc1 = nn.Linear(in_mlp, 2 * mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, 64)
        self.fc_out = nn.Linear(64, 6)

    def forward(self, raw28_idx: torch.Tensor) -> torch.Tensor:
        # Recover per-point state [0..30] from raw28_idx[:, :24] (which was p*31 + state)
        offsets = torch.arange(24, device=raw28_idx.device, dtype=raw28_idx.dtype).unsqueeze(0) * 31
        pt_states = (raw28_idx[:, :24] - offsets).long()  # [B, 24]
        x = self.pt_embed(pt_states).transpose(1, 2) + self.pos_embed  # [B, C, 24]

        x = x + F.silu(self.conv1(x))
        x = x + F.silu(self.conv2(x)) + 0.5 * F.silu(self.conv_dil(x))

        # Quadrant average + max pooling (each quadrant = 6 points!)
        q_avg = F.avg_pool1d(x, kernel_size=6, stride=6).flatten(1)  # [B, 4*C]

        aux_offsets = torch.tensor([744, 760, 776, 792], device=raw28_idx.device)
        aux_local = (raw28_idx[:, 24:28].long() - aux_offsets) + torch.tensor([0, 16, 32, 48], device=raw28_idx.device)
        aux = self.aux_embed(aux_local)

        feat = torch.cat([q_avg, aux], dim=-1)
        h = pairwise_crelu(self.fc1(feat))
        h = screlu(self.fc2(h))
        return self.fc_out(h)


class ExtendedPairwiseNNUE(nn.Module):
    """Modern Deep Pairwise-SCReLU Bottleneck Network on 196 or 244 features (QAT-ready)."""

    def __init__(self, n_inputs: int = 244, h0_pairs: int = 128, h1: int = 64, h2: int = 32):
        super().__init__()
        self.n_inputs = n_inputs
        self.h0_pairs = h0_pairs
        self.qat = False

        self.fc0 = nn.Linear(n_inputs, 2 * h0_pairs)
        nn.init.kaiming_normal_(self.fc0.weight, nonlinearity="relu")
        nn.init.constant_(self.fc0.bias, 0.25)

        self.fc1 = QATLinear(h0_pairs, h1)
        self.fc2 = QATLinear(h1, h2) if h2 > 0 else None
        out_in = h2 if h2 > 0 else h1
        self.fc_out = nn.Linear(out_in, 6)

    def set_qat(self, enabled: bool = True) -> None:
        self.qat = enabled
        self.fc1.qat = enabled
        if self.fc2 is not None:
            self.fc2.qat = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc = self.fc0(x)
        if self.qat:
            acc = ste_round_clamp(acc, 256.0, -32000, 32000)
        h0 = pairwise_crelu(acc, qat=self.qat)
        h1 = screlu(self.fc1(h0))
        if self.qat:
            h1 = ste_round_clamp(h1, 127.0, 0, 127)
        if self.fc2 is not None:
            h2 = screlu(self.fc2(h1))
            if self.qat:
                h2 = ste_round_clamp(h2, 127.0, 0, 127)
            return self.fc_out(h2)
        return self.fc_out(h1)


class ResGatedBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc_gate = nn.Linear(dim, 2 * dim)
        self.fc_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.fc_proj.weight)
        nn.init.zeros_(self.fc_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.fc_gate(self.norm(x)).chunk(2, dim=-1)
        return x + self.fc_proj(F.silu(u) * v)


class DeepResGatedMLP(nn.Module):
    """Upper-bound expressive Residual SwiGLU MLP (tests capacity ceiling on GPU)."""

    def __init__(self, n_inputs: int = 244, dim: int = 256, n_blocks: int = 2):
        super().__init__()
        self.stem = nn.Linear(n_inputs, dim)
        self.blocks = nn.ModuleList([ResGatedBlock(dim) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))
