#!/usr/bin/env python3
"""PyTorch model definitions + binary .rrnn / .fgnn exporters & C++ AVX2 parity/speed verifier
for CompactResReGLUNet, SharedMultiHeadResReGLUNet, FunnelGatedResNet, and SharedMultiHeadFunnelNet.
"""

from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
DROPBOX_DATA = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage\data")

RR_MAGIC = 0x5252474C  # "RRGL" (Uniform-Width ResReGLU)
FN_MAGIC = 0x464E474C  # "FNGL" (Asymmetric Wide-Stem Funnel ResReGLU)
HN_MAGIC = 0x484E464C    # "HNFL" (HybridNNUE 808-Table + Globals Funnel ResReGLU)
HNF2_MAGIC = 0x484E4632  # "HNF2" (Dual-Stem: 13-Head Standard Contact + Dedicated Backgame Specialist)


class FusedBNLinear(nn.Module):
    """BatchNorm1d + Linear during training; folds algebraically into a single
    Linear(W, b) at export/inference time (zero runtime BatchNorm cost on CPU).
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(in_dim)
        self.fc = nn.Linear(in_dim, out_dim)
        self.pre_folded = False

    def fused_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pre_folded:
            return self.fc.weight, self.fc.bias
        scale = self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps)
        w = self.fc.weight * scale.unsqueeze(0)
        b = self.fc.bias + self.fc.weight @ (self.bn.bias - self.bn.running_mean * scale)
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_folded:
            return self.fc(x)
        if self.training:
            return self.fc(self.bn(x))
        w, b = self.fused_weight_bias()
        return F.linear(x, w, b)


class ResReGLUBlock(nn.Module):
    """CPU-first Residual ReGLU Block:
       u, v = FusedBNLinear(x)
       g = ReLU(u) * v
       out = x + Linear_proj(g)
    Zero exp(), zero div(), zero LayerNorm/BatchNorm at CPU inference time!
    """

    def __init__(self, dim: int):
        super().__init__()
        self.gate = FusedBNLinear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.gate(x).chunk(2, dim=-1)
        return x + self.proj(F.relu(u) * v)


class ExpertHeadBranch(nn.Module):
    """One specialist branch (n_blocks ResReGLU blocks + FusedBNLinear(dim -> 6)) atop a shared stem."""

    def __init__(self, dim: int, n_blocks: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList([ResReGLUBlock(dim) for _ in range(n_blocks)])
        self.head = FusedBNLinear(dim, 6)

    def forward_from_stem(self, h: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class CompactResReGLUNet(nn.Module):
    """Uniform-width 1-head Residual ReGLU Network (.rrnn)."""

    def __init__(self, n_inputs: int = 228, dim: int = 96, n_blocks: int = 2):
        super().__init__()
        self.n_inputs = n_inputs
        self.dim = dim
        self.n_blocks = n_blocks
        self.stem = nn.Linear(n_inputs, dim)
        self.blocks = nn.ModuleList([ResReGLUBlock(dim) for _ in range(n_blocks)])
        self.head = FusedBNLinear(dim, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.stem(x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class SharedMultiHeadResReGLUNet(nn.Module):
    """Shared-Stem K-Expert Uniform-Width Residual ReGLU Network (.rrnn)."""

    def __init__(self, n_inputs: int = 228, dim: int = 128, n_blocks: int = 2, n_heads: int = 6):
        super().__init__()
        self.n_inputs = n_inputs
        self.dim = dim
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.stem = nn.Linear(n_inputs, dim)
        self.experts = nn.ModuleList([ExpertHeadBranch(dim, n_blocks) for _ in range(n_heads)])

    @classmethod
    def from_unified(cls, unified: CompactResReGLUNet, n_heads: int = 6) -> "SharedMultiHeadResReGLUNet":
        m = cls(unified.n_inputs, unified.dim, unified.n_blocks, n_heads=n_heads)
        m.stem.load_state_dict(unified.stem.state_dict())
        for exp in m.experts:
            exp.blocks.load_state_dict(unified.blocks.state_dict())
            exp.head.load_state_dict(unified.head.state_dict())
        return m

    def forward_routed(self, x: torch.Tensor, head_ids: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.stem(x))
        out = torch.empty((x.shape[0], 6), dtype=h.dtype, device=h.device)
        for k in range(self.n_heads):
            mask = head_ids == k
            if mask.any():
                out[mask] = self.experts[k].forward_from_stem(h[mask])
        return out


# ============================================================================
# Asymmetric Wide-Stem Gated Funnel Residual Network (.fgnn)
# ============================================================================

class FunnelExpertBranch(nn.Module):
    """Direct Skip Highway (S -> 6) + L1-Resident Bottleneck ResReGLU (S -> B -> [B->2B->B]*K -> 6)."""

    def __init__(self, stem_pairs: int, bottleneck: int = 32, n_blocks: int = 2):
        super().__init__()
        self.stem_pairs = stem_pairs
        self.bottleneck = bottleneck
        self.n_blocks = n_blocks
        self.skip = FusedBNLinear(stem_pairs, 6)
        if bottleneck > 0:
            self.down = FusedBNLinear(stem_pairs, bottleneck)
            self.blocks = nn.ModuleList([ResReGLUBlock(bottleneck) for _ in range(n_blocks)])
            self.head = FusedBNLinear(bottleneck, 6)
        else:
            self.down = None
            self.blocks = nn.ModuleList()
            self.head = None

    def forward_from_h0(self, h0: torch.Tensor) -> torch.Tensor:
        logits = self.skip(h0)
        if self.down is not None and self.head is not None:
            z = F.relu(self.down(h0))
            for blk in self.blocks:
                z = blk(z)
            logits = logits + self.head(z)
        return logits


class FunnelGatedResNet(nn.Module):
    """CPU-Optimal Asymmetric Funnel Network with Fused Stem BatchNorm:
       1. Wide Incremental Gated Stem: FusedBNLinear(n_inputs -> 2*S) -> h0 = ReLU(u0) * v0 [width S]
          (Stem BN folds 100% into stem weights/bias at export -> updated incrementally in O(deltas)!)
       2. Direct Skip Highway: FusedBNLinear(S -> 6)
       3. L1-Resident Bottleneck Residual Path: FusedBNLinear(S -> B) -> ReLU -> K x ResReGLUBlock(B) -> FusedBNLinear(B -> 6)
    """

    def __init__(self, n_inputs: int = 228, stem_pairs: int = 128, bottleneck: int = 32, n_blocks: int = 2):
        super().__init__()
        self.n_inputs = n_inputs
        self.stem_pairs = stem_pairs
        self.bottleneck = bottleneck
        self.n_blocks = n_blocks
        self.stem = nn.Linear(n_inputs, 2 * stem_pairs)
        self.stem_bn = nn.BatchNorm1d(2 * stem_pairs)
        self.branch = FunnelExpertBranch(stem_pairs, bottleneck, n_blocks)

    def fused_stem_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale = self.stem_bn.weight / torch.sqrt(self.stem_bn.running_var + self.stem_bn.eps)
        w = self.stem.weight * scale.unsqueeze(1)
        b = self.stem.bias * scale + (self.stem_bn.bias - self.stem_bn.running_mean * scale)
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            acc = self.stem_bn(self.stem(x))
        else:
            w, b = self.fused_stem_weight_bias()
            acc = F.linear(x, w, b)
        u0, v0 = acc.chunk(2, dim=-1)
        h0 = F.relu(u0) * v0
        return self.branch.forward_from_h0(h0)


class SharedMultiHeadFunnelNet(nn.Module):
    """Shared Wide Incremental Gated Stem (228 -> 2*S) + K Tiny L1-Resident Specialist Funnel Branches."""

    def __init__(
        self,
        n_inputs: int = 228,
        stem_pairs: int = 128,
        bottleneck: int = 32,
        n_blocks: int = 2,
        n_heads: int = 6,
    ):
        super().__init__()
        self.n_inputs = n_inputs
        self.stem_pairs = stem_pairs
        self.bottleneck = bottleneck
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.stem = nn.Linear(n_inputs, 2 * stem_pairs)
        self.stem_bn = nn.BatchNorm1d(2 * stem_pairs)
        self.experts = nn.ModuleList(
            [FunnelExpertBranch(stem_pairs, bottleneck, n_blocks) for _ in range(n_heads)]
        )

    def fused_stem_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale = self.stem_bn.weight / torch.sqrt(self.stem_bn.running_var + self.stem_bn.eps)
        w = self.stem.weight * scale.unsqueeze(1)
        b = self.stem.bias * scale + (self.stem_bn.bias - self.stem_bn.running_mean * scale)
        return w, b

    @classmethod
    def from_unified(cls, unified: FunnelGatedResNet, n_heads: int = 6) -> "SharedMultiHeadFunnelNet":
        m = cls(
            unified.n_inputs,
            unified.stem_pairs,
            unified.bottleneck,
            unified.n_blocks,
            n_heads=n_heads,
        )
        m.stem.load_state_dict(unified.stem.state_dict())
        m.stem_bn.load_state_dict(unified.stem_bn.state_dict())
        for exp in m.experts:
            exp.load_state_dict(unified.branch.state_dict())
        return m

    def _stem_h0(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            acc = self.stem_bn(self.stem(x))
        else:
            w, b = self.fused_stem_weight_bias()
            acc = F.linear(x, w, b)
        u0, v0 = acc.chunk(2, dim=-1)
        return F.relu(u0) * v0

    def forward_head(self, x: torch.Tensor, head_idx: int) -> torch.Tensor:
        return self.experts[head_idx].forward_from_h0(self._stem_h0(x))

    def forward_routed(self, x: torch.Tensor, head_ids: torch.Tensor) -> torch.Tensor:
        h0 = self._stem_h0(x)
        out = torch.empty((x.shape[0], 6), dtype=h0.dtype, device=h0.device)
        for k in range(self.n_heads):
            mask = head_ids == k
            if mask.any():
                out[mask] = self.experts[k].forward_from_h0(h0[mask])
        return out


class HybridNNUEFunnelNet(nn.Module):
    """Hybrid NNUE-Funnel Architecture (.hnfl):
       - 808-state exact (slot, count) EmbeddingBag(808, 2*S) [ZERO multiplications on CPU,
         2-4 vector additions per sibling candidate!]
       - + Optional O(1) Global Linear(n_globals -> 2*S) (6 scalars for PureRace, 32 for Contact)
       - + Fused Stem BatchNorm1d(2*S) -> h0 = ReLU(u0) * v0
       - + Direct Skip Highway (S -> 6) & L1-Resident Bottleneck ResReGLU (S -> B -> [B->2B->B]*K -> 6)
    """

    def __init__(
        self,
        n_globals: int = 32,
        stem_pairs: int = 128,
        bottleneck: int = 32,
        n_blocks: int = 2,
    ):
        super().__init__()
        self.n_inputs = n_globals
        self.stem_pairs = stem_pairs
        self.bottleneck = bottleneck
        self.n_blocks = n_blocks
        self.embed = nn.EmbeddingBag(808, 2 * stem_pairs, mode="sum")
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.06)
        if n_globals > 0:
            self.glob_fc = nn.Linear(n_globals, 2 * stem_pairs, bias=True)
            self.stem_bias = None
        else:
            self.glob_fc = None
            self.stem_bias = nn.Parameter(torch.zeros(2 * stem_pairs))
        self.stem_bn = nn.BatchNorm1d(2 * stem_pairs)
        self.branch = FunnelExpertBranch(stem_pairs, bottleneck, n_blocks)

    def fused_hybrid_stem(self) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        scale = self.stem_bn.weight / torch.sqrt(self.stem_bn.running_var + self.stem_bn.eps)
        bn_shift = self.stem_bn.bias - self.stem_bn.running_mean * scale
        e_folded = (self.embed.weight * scale.unsqueeze(0)).clone()
        if self.glob_fc is not None:
            w_glob = self.glob_fc.weight * scale.unsqueeze(1)
            b0 = self.glob_fc.bias * scale + bn_shift
        else:
            w_glob = None
            b0 = self.stem_bias * scale + bn_shift

        # Zero-center all 28 empty-board slot embeddings into b0 so C++ skips empty points!
        b0 = b0.clone()
        for s in range(24):
            z_idx = s * 31 + 15
            ez = e_folded[z_idx].clone()
            b0 = b0 + ez
            e_folded[s * 31 : (s + 1) * 31] -= ez
        for s in range(4):
            base = 744 + 16 * s
            ez = e_folded[base].clone()
            b0 = b0 + ez
            e_folded[base : base + 16] -= ez
        return e_folded, w_glob, b0

    def forward(self, raw28_idx: torch.Tensor, glob_x: torch.Tensor | None = None) -> torch.Tensor:
        acc = self.embed(raw28_idx.long())
        if self.glob_fc is not None and glob_x is not None:
            acc = acc + self.glob_fc(glob_x)
        elif self.stem_bias is not None:
            acc = acc + self.stem_bias
        acc = self.stem_bn(acc)
        u0, v0 = acc.chunk(2, dim=-1)
        h0 = F.relu(u0) * v0
        return self.branch.forward_from_h0(h0)


class SharedMultiHeadHybridFunnelNet(nn.Module):
    """Shared 808-Table + 32-Global Wide Gated Stem + K Specialist Funnel Branches (.hnfl)."""

    def __init__(
        self,
        n_globals: int = 32,
        stem_pairs: int = 128,
        bottleneck: int = 32,
        n_blocks: int = 2,
        n_heads: int = 6,
    ):
        super().__init__()
        self.n_inputs = n_globals
        self.stem_pairs = stem_pairs
        self.bottleneck = bottleneck
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.embed = nn.EmbeddingBag(808, 2 * stem_pairs, mode="sum")
        if n_globals > 0:
            self.glob_fc = nn.Linear(n_globals, 2 * stem_pairs, bias=True)
            self.stem_bias = None
        else:
            self.glob_fc = None
            self.stem_bias = nn.Parameter(torch.zeros(2 * stem_pairs))
        self.stem_bn = nn.BatchNorm1d(2 * stem_pairs)
        self.experts = nn.ModuleList(
            [FunnelExpertBranch(stem_pairs, bottleneck, n_blocks) for _ in range(n_heads)]
        )

    @classmethod
    def from_unified(cls, unified: HybridNNUEFunnelNet, n_heads: int = 6) -> "SharedMultiHeadHybridFunnelNet":
        m = cls(unified.n_inputs, unified.stem_pairs, unified.bottleneck, unified.n_blocks, n_heads=n_heads)
        m.embed.load_state_dict(unified.embed.state_dict())
        if unified.glob_fc is not None and m.glob_fc is not None:
            m.glob_fc.load_state_dict(unified.glob_fc.state_dict())
        elif unified.stem_bias is not None and m.stem_bias is not None:
            m.stem_bias.data.copy_(unified.stem_bias.data)
        m.stem_bn.load_state_dict(unified.stem_bn.state_dict())
        for exp in m.experts:
            exp.load_state_dict(unified.branch.state_dict())
        return m

    def fused_hybrid_stem(self) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        scale = self.stem_bn.weight / torch.sqrt(self.stem_bn.running_var + self.stem_bn.eps)
        bn_shift = self.stem_bn.bias - self.stem_bn.running_mean * scale
        e_folded = (self.embed.weight * scale.unsqueeze(0)).clone()
        if self.glob_fc is not None:
            w_glob = self.glob_fc.weight * scale.unsqueeze(1)
            b0 = self.glob_fc.bias * scale + bn_shift
        else:
            w_glob = None
            b0 = self.stem_bias * scale + bn_shift

        b0 = b0.clone()
        for s in range(24):
            z_idx = s * 31 + 15
            ez = e_folded[z_idx].clone()
            b0 = b0 + ez
            e_folded[s * 31 : (s + 1) * 31] -= ez
        for s in range(4):
            base = 744 + 16 * s
            ez = e_folded[base].clone()
            b0 = b0 + ez
            e_folded[base : base + 16] -= ez
        return e_folded, w_glob, b0

    def forward_routed(
        self,
        raw28_idx: torch.Tensor,
        glob_x: torch.Tensor | None,
        head_ids: torch.Tensor,
    ) -> torch.Tensor:
        acc = self.embed(raw28_idx.long())
        if self.glob_fc is not None and glob_x is not None:
            acc = acc + self.glob_fc(glob_x)
        elif self.stem_bias is not None:
            acc = acc + self.stem_bias
        acc = self.stem_bn(acc)
        u0, v0 = acc.chunk(2, dim=-1)
        h0 = F.relu(u0) * v0
        out = torch.empty((raw28_idx.shape[0], 6), dtype=h0.dtype, device=h0.device)
        for k in range(self.n_heads):
            mask = head_ids == k
            if mask.any():
                out[mask] = self.experts[k].forward_from_h0(h0[mask])
        return out


@torch.no_grad()
def export_rrnn(model: CompactResReGLUNet | SharedMultiHeadResReGLUNet, out_path: str | Path) -> Path:
    """Export folded FP32 weights in binary .rrnn/.fgnn format for native C++ AVX2 ResReGLUNet."""
    if isinstance(model, (FunnelGatedResNet, SharedMultiHeadFunnelNet)):
        return export_fgnn(model, out_path)
    if isinstance(model, (HybridNNUEFunnelNet, SharedMultiHeadHybridFunnelNet)):
        return export_hnfl(model, out_path)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    if isinstance(model, CompactResReGLUNet):
        branches = [(model.blocks, model.head)]
    elif isinstance(model, SharedMultiHeadResReGLUNet):
        branches = [(exp.blocks, exp.head) for exp in model.experts]
    else:
        raise TypeError(f"Unsupported model type: {type(model)}")

    ni, d, nb, nh = int(model.n_inputs), int(model.dim), int(model.n_blocks), len(branches)
    with out_path.open("wb") as f:
        f.write(struct.pack("<IIiii", RR_MAGIC, ni, d, nb, nh))
        w0_T = model.stem.weight.detach().cpu().float().T.contiguous().numpy()
        b0 = model.stem.bias.detach().cpu().float().contiguous().numpy()
        f.write(w0_T.tobytes())
        f.write(b0.tobytes())

        for blocks, head_fc in branches:
            for blk in blocks:
                wg, bg = blk.gate.fused_weight_bias()
                f.write(wg.detach().cpu().float().T.contiguous().numpy().tobytes())
                f.write(bg.detach().cpu().float().contiguous().numpy().tobytes())
                f.write(blk.proj.weight.detach().cpu().float().T.contiguous().numpy().tobytes())
                f.write(blk.proj.bias.detach().cpu().float().contiguous().numpy().tobytes())
            wo, bo = head_fc.fused_weight_bias()
            f.write(wo.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(bo.detach().cpu().float().contiguous().numpy().tobytes())
    return out_path


@torch.no_grad()
def export_fgnn(model: FunnelGatedResNet | SharedMultiHeadFunnelNet, out_path: str | Path) -> Path:
    """Export folded FP32 weights of FunnelGatedResNet / SharedMultiHeadFunnelNet."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    branches = [model.branch] if isinstance(model, FunnelGatedResNet) else list(model.experts)
    ni = int(model.n_inputs)
    sp = int(model.stem_pairs)
    bt = int(model.bottleneck)
    nb = int(model.n_blocks)
    nh = len(branches)

    with out_path.open("wb") as f:
        f.write(struct.pack("<IIiiii", FN_MAGIC, ni, sp, bt, nb, nh))
        ws, bs = model.fused_stem_weight_bias()
        w0_T = ws.detach().cpu().float().T.contiguous().numpy()
        b0 = bs.detach().cpu().float().contiguous().numpy()
        assert w0_T.shape == (ni, 2 * sp) and b0.shape == (2 * sp,)
        f.write(w0_T.tobytes())
        f.write(b0.tobytes())

        for br in branches:
            _write_funnel_branch(f, br, bt)

    return out_path


def _write_funnel_branch(f, br: FunnelExpertBranch, bt: int) -> None:
    w_skip, b_skip = br.skip.fused_weight_bias()
    if bt > 0 and br.head is not None and br.down is not None:
        w_out, b_head = br.head.fused_weight_bias()
        b_comb = (b_skip + b_head).detach().cpu().float().contiguous().numpy()
        f.write(w_skip.detach().cpu().float().contiguous().numpy().tobytes())
        f.write(b_comb.tobytes())

        wd, bd = br.down.fused_weight_bias()
        f.write(wd.detach().cpu().float().T.contiguous().numpy().tobytes())
        f.write(bd.detach().cpu().float().contiguous().numpy().tobytes())

        for blk in br.blocks:
            wg, bg = blk.gate.fused_weight_bias()
            f.write(wg.detach().cpu().float().T.contiguous().numpy().tobytes())
            f.write(bg.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(blk.proj.weight.detach().cpu().float().T.contiguous().numpy().tobytes())
            f.write(blk.proj.bias.detach().cpu().float().contiguous().numpy().tobytes())

        f.write(w_out.detach().cpu().float().contiguous().numpy().tobytes())
    else:
        f.write(w_skip.detach().cpu().float().contiguous().numpy().tobytes())
        f.write(b_skip.detach().cpu().float().contiguous().numpy().tobytes())


@torch.no_grad()
def export_hnfl(model: HybridNNUEFunnelNet | SharedMultiHeadHybridFunnelNet, out_path: str | Path) -> Path:
    """Export zero-centered 808-table + folded StemBN + Funnel weights in binary .hnfl format."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    branches = [model.branch] if isinstance(model, HybridNNUEFunnelNet) else list(model.experts)
    ni = int(model.n_inputs)
    sp = int(model.stem_pairs)
    bt = int(model.bottleneck)
    nb = int(model.n_blocks)
    nh = len(branches)

    e_folded, w_glob, b0 = model.fused_hybrid_stem()
    e_np = e_folded.detach().cpu().float().contiguous().numpy()
    b0_np = b0.detach().cpu().float().contiguous().numpy()
    assert e_np.shape == (808, 2 * sp) and b0_np.shape == (2 * sp,)

    with out_path.open("wb") as f:
        f.write(struct.pack("<IIiiii", HN_MAGIC, ni, sp, bt, nb, nh))
        f.write(e_np.tobytes())
        if ni > 0 and w_glob is not None:
            wg_T = w_glob.detach().cpu().float().T.contiguous().numpy()
            assert wg_T.shape == (ni, 2 * sp)
            f.write(wg_T.tobytes())
        f.write(b0_np.tobytes())
        for br in branches:
            _write_funnel_branch(f, br, bt)

    return out_path


def _hnfl_head_byte_size(sp: int, bt: int, nb: int) -> int:
    if bt <= 0:
        return (6 * sp + 6) * 4
    n_floats = (6 * sp) + 6 + (sp * bt) + bt + nb * (bt * 2 * bt + 2 * bt + bt * bt + bt) + (6 * bt)
    return n_floats * 4


def _hnfl_block_byte_size(raw: bytes, offset: int = 0) -> tuple[int, int, int, int, int, int]:
    magic, ni, sp, bt, nb, nh = struct.unpack_from("<IIiiii", raw, offset)
    assert magic == HN_MAGIC, f"Expected HNFL magic at offset {offset}, got {hex(magic)}"
    stem_floats = 808 * (2 * sp) + (ni * (2 * sp) if ni > 0 else 0) + (2 * sp)
    total_bytes = 24 + stem_floats * 4 + nh * _hnfl_head_byte_size(sp, bt, nb)
    return total_bytes, ni, sp, bt, nb, nh


def extract_std13_hnfl_bytes(contact_path: str | Path) -> bytes:
    """Extract the exact 13-head (0..12) standard-contact HNFL block from either
    a 20-head single-stem .hnfl file or an existing HNF2 dual-stem file.
    """
    raw = Path(contact_path).read_bytes()
    top_magic = struct.unpack_from("<I", raw, 0)[0]
    if top_magic == HNF2_MAGIC:
        blk0_len, _, _, _, _, nh0 = _hnfl_block_byte_size(raw, 4)
        assert nh0 == 13, f"Expected 13 standard heads in HNF2 block 0, got {nh0}"
        return raw[4 : 4 + blk0_len]

    total_len, ni, sp, bt, nb, nh = _hnfl_block_byte_size(raw, 0)
    assert total_len == len(raw) and nh >= 13, f"Unexpected HNFL size/heads: {len(raw)} vs {total_len}, nh={nh}"
    stem_bytes = (808 * (2 * sp) + (ni * (2 * sp) if ni > 0 else 0) + (2 * sp)) * 4
    head_bytes = _hnfl_head_byte_size(sp, bt, nb)
    new_hdr = struct.pack("<IIiiii", HN_MAGIC, ni, sp, bt, nb, 13)
    return new_hdr + raw[24 : 24 + stem_bytes + 13 * head_bytes]


@torch.no_grad()
def export_hnf2(
    std13_source: bytes | str | Path | SharedMultiHeadHybridFunnelNet,
    bg_model: HybridNNUEFunnelNet | SharedMultiHeadHybridFunnelNet | bytes | str | Path,
    out_path: str | Path,
) -> Path:
    """Package a Dual-Stem Stage 12 Contact + Backgame Specialist HNF2 (.hnfl) file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(std13_source, (str, Path)):
        std_bytes = extract_std13_hnfl_bytes(std13_source)
    elif isinstance(std13_source, bytes):
        std_bytes = std13_source
    else:
        with tempfile.TemporaryDirectory() as td:
            p0 = export_hnfl(std13_source, Path(td) / "std13.hnfl")
            std_bytes = p0.read_bytes()

    if isinstance(bg_model, (str, Path)):
        bg_bytes = Path(bg_model).read_bytes()
    elif isinstance(bg_model, bytes):
        bg_bytes = bg_model
    else:
        with tempfile.TemporaryDirectory() as td:
            p1 = export_hnfl(bg_model, Path(td) / "bg.hnfl")
            bg_bytes = p1.read_bytes()

    blk0_len, _, _, _, _, nh0 = _hnfl_block_byte_size(std_bytes, 0)
    blk1_len, _, _, _, _, nh1 = _hnfl_block_byte_size(bg_bytes, 0)
    assert blk0_len == len(std_bytes) and nh0 == 13
    assert blk1_len == len(bg_bytes) and nh1 in (7, 14)

    out_path.write_bytes(struct.pack("<I", HNF2_MAGIC) + std_bytes + bg_bytes)
    return out_path


def _verify_smoke() -> None:
    sys.path.insert(0, str(EXP_DIR / "build"))
    sys.path.insert(0, str(BGSAGE_ROOT / "build"))
    sys.path.insert(0, str(BGSAGE_ROOT / "python"))
    import nn_arch_micro
    from bgsage.weights import PRODUCTION_MODEL, WeightConfig
    from models_torch import logits6_to_probs5
    from run_baseline import sample_decisions
    from run_stage_a_shootout import clamp_probs_to_boards_np

    print("=== Parity & Side-by-Side Real Pre-Move Speed Test vs S11R3 ===", flush=True)
    b_ar, _ = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-att-race-rollout"))
    b_pr, _ = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-purerace-rollout"))
    b_sample = np.concatenate([b_ar[:300], b_pr[:200]], axis=0)
    x_t = torch.from_numpy(nn_arch_micro.encode_fast228_batch(b_sample))
    regimes = nn_arch_micro.classify_regime6_batch(b_sample)
    c_mask = regimes >= 0
    r_mask = ~c_mask

    torch.manual_seed(1234)
    f_race = FunnelGatedResNet(228, stem_pairs=64, bottleneck=32, n_blocks=1)
    f_cont_fast = FunnelGatedResNet(228, stem_pairs=96, bottleneck=32, n_blocks=2)
    f_cont_128 = FunnelGatedResNet(228, stem_pairs=128, bottleneck=32, n_blocks=2)
    f_cont_6h = SharedMultiHeadFunnelNet.from_unified(f_cont_128, n_heads=6)
    u_cont_64 = CompactResReGLUNet(228, dim=64, n_blocks=2)
    u_cont_96 = CompactResReGLUNet(228, dim=96, n_blocks=2)

    for m in (f_race, f_cont_fast, f_cont_128, u_cont_64, u_cont_96):
        for p in m.modules():
            if isinstance(p, ResReGLUBlock):
                nn.init.normal_(p.proj.weight, std=0.10)
        m.train()
        _ = m(x_t)
        m.eval()

    for k, exp in enumerate(f_cont_6h.experts):
        for blk in exp.blocks:
            nn.init.normal_(blk.proj.weight, std=0.08 + 0.01 * k)
    f_cont_6h.train()
    _ = f_cont_6h.forward_routed(x_t[c_mask], torch.from_numpy(regimes[c_mask]).long())
    f_cont_6h.eval()

    with torch.no_grad():
        py_f = np.zeros((len(b_sample), 5), dtype=np.float32)
        py_f[r_mask] = logits6_to_probs5(f_race(x_t[r_mask])).numpy()
        py_f[c_mask] = logits6_to_probs5(
            f_cont_6h.forward_routed(x_t[c_mask], torch.from_numpy(regimes[c_mask]).long())
        ).numpy()
        py_f = clamp_probs_to_boards_np(py_f, b_sample)

    c_boards, c_dice, r_boards, r_dice = sample_decisions()
    w_s11 = WeightConfig.from_model(PRODUCTION_MODEL)
    bm_contact = nn_arch_micro.load_bm_fast(str(DROPBOX_DATA / "contact.bm"), 1)
    bm_race = nn_arch_micro.load_bm_fast(str(DROPBOX_DATA / "purerace.bm"), 1)

    with tempfile.TemporaryDirectory() as td:
        rp = export_fgnn(f_race, Path(td) / "f_race64.fgnn")
        cp_f96 = export_fgnn(f_cont_fast, Path(td) / "f_cont96.fgnn")
        cp_f128 = export_fgnn(f_cont_128, Path(td) / "f_cont128.fgnn")
        cp_f6h = export_fgnn(f_cont_6h, Path(td) / "f_cont128_6h.fgnn")
        cp_u64 = export_rrnn(u_cont_64, Path(td) / "u_cont64.rrnn")
        cp_u96 = export_rrnn(u_cont_96, Path(td) / "u_cont96.rrnn")

        eng_f6h = nn_arch_micro.NativeResReGLUEngine(str(rp), str(cp_f6h), "", False, True)
        cpp_f = eng_f6h.evaluate_boards_batch(b_sample, False)
        diff_f = float(np.max(np.abs(cpp_f - py_f)))
        print(f"  Funnel6H (S=128, B=32, 2b) FP32 max |C++ - PyTorch|: {diff_f:.2e}", flush=True)
        assert diff_f < 1e-5, f"Funnel parity mismatch: {diff_f}"

        # Side-by-side S11R3 vs Candidate micro-timings + contact.bm (107k) & purerace.bm (111k) wall-clock!
        s11_m = nn_arch_micro.profile_s11_components(
            list(w_s11.weight_paths_list), list(w_s11.hidden_sizes_list),
            c_boards, c_dice, r_boards, r_dice, 15,
        )
        s11_cbm = nn_arch_micro.score_bm_phased(bm_contact, list(w_s11.weight_paths_list), list(w_s11.hidden_sizes_list), 16)
        s11_rbm = nn_arch_micro.score_bm_phased(bm_race, list(w_s11.weight_paths_list), list(w_s11.hidden_sizes_list), 16)
        print(
            f"\n  [S11R3 Baseline (24 NNs)] enc244={s11_m['encode_extended_244_ns']:5.1f}ns | "
            f"cont_sib={s11_m['s11_contact_sibling_per_cand_ns']:6.1f}ns/cand | "
            f"race_sib={s11_m['s11_race_sibling_per_cand_ns']:5.1f}ns/cand | "
            f"contact.bm(16T)={s11_cbm['elapsed_s']:.4f}s | purerace.bm(16T)={s11_rbm['elapsed_s']:.4f}s",
            flush=True,
        )

        for label, cp, i8 in [
            ("Funnel S=96,B=32,2b FP32",  cp_f96,  False),
            ("Funnel S=128,B=32,2b FP32", cp_f128, False),
            ("Funnel S=128,B=32,2b INT8", cp_f128, True),
            ("Funnel6H S=128,B=32 FP32",  cp_f6h,  False),
            ("ResReGLU 64d_2b FP32",      cp_u64,  False),
            ("ResReGLU 96d_2b FP32",      cp_u96,  False),
        ]:
            eng = nn_arch_micro.NativeResReGLUEngine(str(rp), str(cp), "", i8, True)
            pm = eng.profile_micro(c_boards, c_dice, r_boards, r_dice, 15)
            cbm = eng.score_bm(bm_contact, 16, 1)
            rbm = eng.score_bm(bm_race, 16, 1)
            print(
                f"  [{label:25s}] enc228={pm['encode_fast228_ns']:5.1f}ns | "
                f"cont_sib={pm['contact_sibling_per_cand_ns']:6.1f}ns/cand | "
                f"race_sib={pm['race_sibling_per_cand_ns']:5.1f}ns/cand | "
                f"contact.bm(16T)={cbm['elapsed_s']:.4f}s | purerace.bm(16T)={rbm['elapsed_s']:.4f}s",
                flush=True,
            )


if __name__ == "__main__":
    _verify_smoke()
