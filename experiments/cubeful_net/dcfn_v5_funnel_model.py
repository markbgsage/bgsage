# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""DCFN v5 (`DirectResReGLUFunnel`): First-Principles CPU-First Direct Cubeful Architecture.

Combines Open Sage's Asymmetric 808-State NNUE `ResReGLU` Funnel with Universal Two-Phase Direct
Cubeful Value & 78-Way `1..32+` Outcome Modeling (single `.dcfn` v5 file, zero `BearoffDB` at runtime):
  1. Zero-Multiplication 808-State Exact `(slot, count)` Incremental Board Embedding (`28 -> 2*S`)
     + `101` O(1) Tactical/Geometry Globals (`flags3 + geom4 + BG80 + Race14`) + `23` Two-Phase Context
     -> Multiplicative `ReGLU` Stem `h0 = ReLU(u0) * v0` (`S = 384`, updated in O(diff_pts) across moves!).
  2. L2-Resident Signed Residual `ResReGLU` Bottleneck Trunk (`B = 192`, `L = 3` blocks of `B -> 2*M -> ReGLU(M) -> B`,
     `M = 256`, with Two-Phase `ctx23` injected into every block's `u, v` gates — mathematically immune to
     terminal ReLU rank-1 cone collapse!).
  3. 16-Expert Phase x Context Bilinear Value Head reading `[h0 (S), b_L (B)]` (`576` features) gated by
     `softmax(Router([phase16, ctx23]))` (`39 -> 64 -> 16`), giving dedicated 576-D linear readouts across
     contact/race/backgame regimes, unlimited rules, match scores, cube ownership, and `ica in {0, 1}`.
  4. Shared `[h0, b_L, ctx23]` 78-way `CubefulOutcomes` head (`599 -> 78`) + `[h0, b_L]` 6-class masked
     cubeless probability head (`576 -> 6`, `flags = 3`).
  5. 100% Exact Algebraic `BatchNorm1d` Folding (`< 1e-6` FP32 parity) into pure AVX2 FMA + `max(0,u)*v`.
"""
from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DCFN_MAGIC = 0x4E464344  # "DCFN"
DCFN_V5_VERSION = 5
EMB_VOCAB_808 = 808
EMB_PAD_IDX = 808
N_EMB_SLOTS = 28
GLOB_DIM_V5 = 101   # cols 196..296 of encode_board297: [flags3, geom4, bg80, race14]
CTX_DIM_V5 = 23     # Two-phase universal payoff context
PHASE_DIM_V5 = 16   # First 16 floats of globals101: [flags3, geom4, first 9 BG80 summary globals]
ROUTER_IN_V5 = PHASE_DIM_V5 + CTX_DIM_V5  # 39
OUT_CLASSES_78 = 78
CL_CLASSES_6 = 6


def boards_i8_to_emb28_gpu(roller_b_i8: torch.Tensor) -> torch.Tensor:
    """Bit-exact vectorized GPU equivalent of C++ 808-state NNUE slot indexer on `post_b = flip(roller_b)`.
    Input: `roller_b_i8` `int8[N, 26]` on GPU (or CPU).
    Returns: `int64[N, 28]` indices in `0..808` (`808` = empty slot padding_idx with fixed 0 vector).
    """
    b = roller_b_i8.to(torch.int64)
    # post_b[pt + 1] = -roller_b[24 - pt] for pt in 0..23; post_b[25] = roller_b[0]; post_b[0] = roller_b[25]
    post_pts = -torch.flip(b[:, 1:25], dims=[1])  # [N, 24]
    p_bar = b[:, 0].clamp(0, 15)
    o_bar = b[:, 25].clamp(0, 15)

    pt_offsets = (torch.arange(24, device=b.device, dtype=torch.int64) * 31).unsqueeze(0)
    pt_ids = torch.where(
        post_pts != 0,
        pt_offsets + (post_pts.clamp(-15, 15) + 15),
        torch.full_like(post_pts, EMB_PAD_IDX),
    )

    p_on = post_pts.clamp(min=0).sum(dim=1) + p_bar
    o_on = (-post_pts).clamp(min=0).sum(dim=1) + o_bar
    p_off = (15 - p_on).clamp(0, 15)
    o_off = (15 - o_on).clamp(0, 15)

    pad_col = torch.full_like(p_bar, EMB_PAD_IDX)
    id_pbar = torch.where(p_bar != 0, 744 + p_bar, pad_col)
    id_obar = torch.where(o_bar != 0, 760 + o_bar, pad_col)
    id_poff = torch.where(p_off != 0, 776 + p_off, pad_col)
    id_ooff = torch.where(o_off != 0, 792 + o_off, pad_col)

    return torch.cat(
        [pt_ids, id_pbar.unsqueeze(1), id_obar.unsqueeze(1), id_poff.unsqueeze(1), id_ooff.unsqueeze(1)],
        dim=1,
    )


class DirectResReGLUFunnelTorch(nn.Module):
    """Folded inference-ready DCFN v5 model (zero BatchNorm ops; pure Linear + EmbeddingBag + ReGLU)."""

    def __init__(
        self,
        stem_dim: int = 384,
         trunk_dim: int = 192,
        block_mid: int = 256,
        n_blocks: int = 3,
        n_experts: int = 16,
        router_hidden: int = 64,
    ):
        super().__init__()
        assert stem_dim % 32 == 0 and trunk_dim % 32 == 0 and block_mid % 32 == 0
        self.stem_dim = int(stem_dim)
        self.trunk_dim = int(trunk_dim)
        self.block_mid = int(block_mid)
        self.n_blocks = int(n_blocks)
        self.n_experts = int(n_experts)
        self.router_hidden = int(router_hidden)
        self.feat_dim = self.stem_dim + self.trunk_dim

        # 1. Incremental 808-State + 101-Global + 23-Context ReGLU Stem (2*S)
        self.emb = nn.EmbeddingBag(EMB_VOCAB_808 + 1, 2 * self.stem_dim, mode="sum", padding_idx=EMB_PAD_IDX)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.emb.weight[EMB_PAD_IDX].zero_()
        self.stem_glob = nn.Linear(GLOB_DIM_V5, 2 * self.stem_dim, bias=False)
        self.stem_ctx = nn.Linear(CTX_DIM_V5, 2 * self.stem_dim, bias=True)

        # 2. Signed Bottleneck Entry Projection: [h0 (S), ctx23 (23)] -> b0 (B)
        self.proj_h0 = nn.Linear(self.stem_dim, self.trunk_dim, bias=False)
        self.proj_ctx = nn.Linear(CTX_DIM_V5, self.trunk_dim, bias=True)

        # 3. L Residual ResReGLU Blocks: (b_l, ctx23) -> 2*M -> ReGLU(M) -> +b_l (B)
        self.blk_up = nn.ModuleList([nn.Linear(self.trunk_dim, 2 * self.block_mid, bias=True) for _ in range(self.n_blocks)])
        self.blk_ctx = nn.ModuleList([nn.Linear(CTX_DIM_V5, 2 * self.block_mid, bias=False) for _ in range(self.n_blocks)])
        self.blk_dn = nn.ModuleList([nn.Linear(self.block_mid, self.trunk_dim, bias=True) for _ in range(self.n_blocks)])

        # 4. 16-Expert Phase x Context Router & Bilinear Value Readout
        self.router_fc1 = nn.Linear(ROUTER_IN_V5, self.router_hidden)
        self.router_fc2 = nn.Linear(self.router_hidden, self.n_experts)
        self.val_experts = nn.Linear(self.feat_dim, self.n_experts)

        # 5. 78-Way CubefulOutcomes Head & Optional 6-Class Cubeless Head
        self.out78_head = nn.Linear(self.feat_dim + CTX_DIM_V5, OUT_CLASSES_78)
        self.cl6_head: nn.Linear | None = None
        self.drop_prob: float = 0.0

    def forward_features(
        self, emb28: torch.Tensor, glob101: torch.Tensor, ctx23: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        z0 = self.emb(emb28) + self.stem_glob(glob101) + self.stem_ctx(ctx23)
        u0, v0 = z0.chunk(2, dim=-1)
        h0 = F.relu(u0) * v0
        if self.training and self.drop_prob > 0.0:
            h0 = F.dropout(h0, p=self.drop_prob, training=True)

        b = self.proj_h0(h0) + self.proj_ctx(ctx23)
        nz_acc = float((u0 > 0).float().mean().item())
        for up, cproj, dn in zip(self.blk_up, self.blk_ctx, self.blk_dn):
            zb = up(b) + cproj(ctx23)
            ub, vb = zb.chunk(2, dim=-1)
            gb = F.relu(ub) * vb
            if self.training and self.drop_prob > 0.0:
                gb = F.dropout(gb, p=self.drop_prob, training=True)
            b = b + dn(gb)
            with torch.no_grad():
                nz_acc += float((ub > 0).float().mean().item())
        feat = torch.cat([h0, b], dim=-1)
        return feat, nz_acc / (1 + self.n_blocks)

    def readout_raw_val(
        self, feat: torch.Tensor, glob101: torch.Tensor, ctx23: torch.Tensor
    ) -> torch.Tensor:
        r_in = torch.cat([glob101[:, :PHASE_DIM_V5], ctx23], dim=-1)
        alpha = F.softmax(self.router_fc2(F.relu(self.router_fc1(r_in))), dim=-1)
        exp_scores = self.val_experts(feat)
        return (alpha * exp_scores).sum(dim=-1)

    def forward_trunk_and_val(
        self, emb28: torch.Tensor, glob101: torch.Tensor, ctx23: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        feat, nz = self.forward_features(emb28, glob101, ctx23)
        raw_val = self.readout_raw_val(feat, glob101, ctx23)
        return feat, raw_val, nz

    @torch.no_grad()
    def export_dcfn_v5(self, out_path: str | Path, cl6_head: nn.Linear | None = None) -> Path:
        """Exports single-file binary `.dcfn` v5 atomically via temp file rename."""
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")

        use_cl6 = cl6_head if cl6_head is not None else self.cl6_head
        flags = 3 if use_cl6 is not None else 1  # bit0 = has_outcomes78, bit1 = has_cubeless6

        hdr = struct.pack(
            "<16I",
            DCFN_MAGIC,
            DCFN_V5_VERSION,
            flags,
            self.stem_dim,
            self.trunk_dim,
            self.block_mid,
            self.n_blocks,
            self.n_experts,
            self.router_hidden,
            GLOB_DIM_V5,
            CTX_DIM_V5,
            PHASE_DIM_V5,
            OUT_CLASSES_78,
            0, 0, 0,
        )
        assert len(hdr) == 64

        chunks: list[bytes] = [hdr]

        def add_mat_t(w: torch.Tensor):
            # Export [out_dim, in_dim] transposed as contiguous [in_dim, out_dim] float32 for AVX2 row-broadcast!
            chunks.append(w.detach().float().cpu().t().contiguous().numpy().tobytes())

        def add_vec(v: torch.Tensor):
            chunks.append(v.detach().float().cpu().contiguous().numpy().tobytes())

        # 1. Stem: E_808 [808, 2*S], W_glob [101, 2*S], W_ctx [23, 2*S], b_stem [2*S]
        e808 = self.emb.weight.detach().float().cpu()[:EMB_VOCAB_808].contiguous().numpy()
        assert e808.shape == (EMB_VOCAB_808, 2 * self.stem_dim)
        chunks.append(e808.tobytes())
        add_mat_t(self.stem_glob.weight)
        add_mat_t(self.stem_ctx.weight)
        add_vec(self.stem_ctx.bias)

        # 2. Entry projection: W_proj_h0 [S, B], W_proj_ctx [23, B], b_proj [B]
        add_mat_t(self.proj_h0.weight)
        add_mat_t(self.proj_ctx.weight)
        add_vec(self.proj_ctx.bias)

        # 3. L ResReGLU blocks
        for l in range(self.n_blocks):
            add_mat_t(self.blk_up[l].weight)   # [B, 2*M]
            add_mat_t(self.blk_ctx[l].weight)  # [23, 2*M]
            add_vec(self.blk_up[l].bias)       # [2*M]
            add_mat_t(self.blk_dn[l].weight)   # [M, B]
            add_vec(self.blk_dn[l].bias)       # [B]

        # 4. 16-Expert Router & Value Experts
        add_mat_t(self.router_fc1.weight)      # [39, Rh]
        add_vec(self.router_fc1.bias)          # [Rh]
        add_mat_t(self.router_fc2.weight)      # [Rh, E]
        add_vec(self.router_fc2.bias)          # [E]
        add_mat_t(self.val_experts.weight)     # [S+B, E]
        add_vec(self.val_experts.bias)         # [E]

        # 5. 78-Way Outcomes Head [S+B+23, 78] + [78]
        add_mat_t(self.out78_head.weight)
        add_vec(self.out78_head.bias)

        # 6. Optional 6-Class Cubeless Head [S+B, 6] + [6]
        if use_cl6 is not None:
            assert use_cl6.weight.shape == (CL_CLASSES_6, self.feat_dim)
            add_mat_t(use_cl6.weight)
            add_vec(use_cl6.bias)

        tmp.write_bytes(b"".join(chunks))
        tmp.replace(p)
        return p


class DirectResReGLUFunnelFoldedBnTorch(nn.Module):
    """BatchNorm-preconditioned DCFN v5 trainer that algebraically folds with 0-ULP drift
    into `DirectResReGLUFunnelTorch` (leaving `E[808] == 0` exact!).
    """

    def __init__(
        self,
        stem_dim: int = 384,
        trunk_dim: int = 192,
        block_mid: int = 256,
        n_blocks: int = 3,
        n_experts: int = 16,
        router_hidden: int = 64,
        gate_bias_init: float = -0.25,
    ):
        super().__init__()
        self.stem_dim = int(stem_dim)
        self.trunk_dim = int(trunk_dim)
        self.block_mid = int(block_mid)
        self.n_blocks = int(n_blocks)
        self.n_experts = int(n_experts)
        self.router_hidden = int(router_hidden)
        self.feat_dim = self.stem_dim + self.trunk_dim

        # 1. Stem + BN(2*S)
        self.emb = nn.EmbeddingBag(EMB_VOCAB_808 + 1, 2 * self.stem_dim, mode="sum", padding_idx=EMB_PAD_IDX)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.08)
        with torch.no_grad():
            self.emb.weight[EMB_PAD_IDX].zero_()
        self.stem_glob = nn.Linear(GLOB_DIM_V5, 2 * self.stem_dim, bias=False)
        nn.init.kaiming_normal_(self.stem_glob.weight, nonlinearity="relu")
        self.stem_ctx = nn.Linear(CTX_DIM_V5, 2 * self.stem_dim, bias=False)
        nn.init.kaiming_normal_(self.stem_ctx.weight, nonlinearity="relu")
        self.stem_bn = nn.BatchNorm1d(2 * self.stem_dim, eps=1e-5, momentum=0.05)
        with torch.no_grad():
            self.stem_bn.bias[: self.stem_dim].fill_(float(gate_bias_init))
            self.stem_bn.bias[self.stem_dim :].zero_()

        # 2. Signed Bottleneck Entry + BN(B)
        self.proj_h0 = nn.Linear(self.stem_dim, self.trunk_dim, bias=False)
        nn.init.kaiming_normal_(self.proj_h0.weight, nonlinearity="linear")
        self.proj_ctx = nn.Linear(CTX_DIM_V5, self.trunk_dim, bias=False)
        nn.init.kaiming_normal_(self.proj_ctx.weight, nonlinearity="linear")
        self.proj_bn = nn.BatchNorm1d(self.trunk_dim, eps=1e-5, momentum=0.05)

        # 3. L Residual ResReGLU Blocks: [up + ctx] -> BN(2*M) -> ReGLU(M) -> dn -> BN_res(B, zero-init gamma!)
        self.blk_up = nn.ModuleList()
        self.blk_ctx = nn.ModuleList()
        self.blk_bn = nn.ModuleList()
        self.blk_dn = nn.ModuleList()
        for _ in range(self.n_blocks):
            up = nn.Linear(self.trunk_dim, 2 * self.block_mid, bias=False)
            nn.init.kaiming_normal_(up.weight, nonlinearity="relu")
            cp = nn.Linear(CTX_DIM_V5, 2 * self.block_mid, bias=False)
            nn.init.xavier_normal_(cp.weight, gain=0.5)
            bn = nn.BatchNorm1d(2 * self.block_mid, eps=1e-5, momentum=0.05)
            with torch.no_grad():
                bn.bias[: self.block_mid].fill_(float(gate_bias_init * 0.6))
                bn.bias[self.block_mid :].zero_()
            dn = nn.Linear(self.block_mid, self.trunk_dim, bias=True)
            # Near-zero residual branch init so initial gradient highway is 100% clean!
            nn.init.normal_(dn.weight, mean=0.0, std=0.015)
            nn.init.zeros_(dn.bias)
            self.blk_up.append(up)
            self.blk_ctx.append(cp)
            self.blk_bn.append(bn)
            self.blk_dn.append(dn)

        # 4. 16-Expert Phase x Context Router & Bilinear Value Readout
        self.router_fc1 = nn.Linear(ROUTER_IN_V5, self.router_hidden)
        self.router_fc2 = nn.Linear(self.router_hidden, self.n_experts)
        nn.init.xavier_uniform_(self.router_fc2.weight, gain=0.4)
        nn.init.zeros_(self.router_fc2.bias)

        self.val_experts = nn.Linear(self.feat_dim, self.n_experts)
        nn.init.xavier_uniform_(self.val_experts.weight, gain=0.15)
        nn.init.zeros_(self.val_experts.bias)

        # 5. 78-Way Outcomes Head
        self.out78_head = nn.Linear(self.feat_dim + CTX_DIM_V5, OUT_CLASSES_78)
        nn.init.xavier_uniform_(self.out78_head.weight, gain=0.2)
        nn.init.zeros_(self.out78_head.bias)
        self.drop_prob: float = 0.0

    @staticmethod
    def _run_bn(z: torch.Tensor, bn: nn.BatchNorm1d) -> torch.Tensor:
        if bn.training:
            mean = z.mean(dim=0)
            var = z.var(dim=0, unbiased=False)
            with torch.no_grad():
                bn.running_mean.lerp_(mean, bn.momentum)
                bn.running_var.lerp_(var, bn.momentum)
        else:
            mean = bn.running_mean
            var = bn.running_var
        scale = bn.weight * torch.rsqrt(var + bn.eps)
        return (z - mean) * scale + bn.bias

    def forward_features(
        self, emb28: torch.Tensor, glob101: torch.Tensor, ctx23: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        with torch.no_grad():
            self.emb.weight[EMB_PAD_IDX].zero_()
        z0 = self._run_bn(self.emb(emb28) + self.stem_glob(glob101) + self.stem_ctx(ctx23), self.stem_bn)
        u0, v0 = z0.chunk(2, dim=-1)
        h0 = F.relu(u0) * v0
        if self.training and self.drop_prob > 0.0:
            h0 = F.dropout(h0, p=self.drop_prob, training=True)

        b = self._run_bn(self.proj_h0(h0) + self.proj_ctx(ctx23), self.proj_bn)
        nz_acc = float((u0 > 0).float().mean().item())
        for up, cproj, bn, dn in zip(self.blk_up, self.blk_ctx, self.blk_bn, self.blk_dn):
            zb = self._run_bn(up(b) + cproj(ctx23), bn)
            ub, vb = zb.chunk(2, dim=-1)
            gb = F.relu(ub) * vb
            if self.training and self.drop_prob > 0.0:
                gb = F.dropout(gb, p=self.drop_prob, training=True)
            b = b + dn(gb)
            with torch.no_grad():
                nz_acc += float((ub > 0).float().mean().item())
        return torch.cat([h0, b], dim=-1), nz_acc / (1 + self.n_blocks)

    def forward_trunk_and_val(
        self, emb28: torch.Tensor, glob101: torch.Tensor, ctx23: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        feat, nz = self.forward_features(emb28, glob101, ctx23)
        r_in = torch.cat([glob101[:, :PHASE_DIM_V5], ctx23], dim=-1)
        alpha = F.softmax(self.router_fc2(F.relu(self.router_fc1(r_in))), dim=-1)
        raw_val = (alpha * self.val_experts(feat)).sum(dim=-1)
        return feat, raw_val, nz

    @torch.no_grad()
    def fold_to_dcfn_v5(self) -> DirectResReGLUFunnelTorch:
        device = next(self.parameters()).device
        self.emb.weight[EMB_PAD_IDX].zero_()
        dst = DirectResReGLUFunnelTorch(
            stem_dim=self.stem_dim,
            trunk_dim=self.trunk_dim,
            block_mid=self.block_mid,
            n_blocks=self.n_blocks,
            n_experts=self.n_experts,
            router_hidden=self.router_hidden,
        ).to(device)

        # 1. Fold stem_bn into emb, stem_glob, stem_ctx, and stem_ctx.bias (keeping emb[808] == 0!)
        s0 = self.stem_bn.weight * torch.rsqrt(self.stem_bn.running_var + self.stem_bn.eps)
        b0 = self.stem_bn.bias - self.stem_bn.running_mean * s0
        dst.emb.weight.copy_(self.emb.weight * s0.unsqueeze(0))
        dst.emb.weight[EMB_PAD_IDX].zero_()
        dst.stem_glob.weight.copy_(self.stem_glob.weight * s0.unsqueeze(1))
        dst.stem_ctx.weight.copy_(self.stem_ctx.weight * s0.unsqueeze(1))
        dst.stem_ctx.bias.copy_(b0)

        # 2. Fold proj_bn into proj_h0, proj_ctx, proj_ctx.bias
        sp = self.proj_bn.weight * torch.rsqrt(self.proj_bn.running_var + self.proj_bn.eps)
        bp = self.proj_bn.bias - self.proj_bn.running_mean * sp
        dst.proj_h0.weight.copy_(self.proj_h0.weight * sp.unsqueeze(1))
        dst.proj_ctx.weight.copy_(self.proj_ctx.weight * sp.unsqueeze(1))
        dst.proj_ctx.bias.copy_(bp)

        # 3. Fold blk_bn[l] into blk_up[l], blk_ctx[l], blk_up[l].bias
        for l in range(self.n_blocks):
            sb = self.blk_bn[l].weight * torch.rsqrt(self.blk_bn[l].running_var + self.blk_bn[l].eps)
            bb = self.blk_bn[l].bias - self.blk_bn[l].running_mean * sb
            dst.blk_up[l].weight.copy_(self.blk_up[l].weight * sb.unsqueeze(1))
            dst.blk_ctx[l].weight.copy_(self.blk_ctx[l].weight * sb.unsqueeze(1))
            dst.blk_up[l].bias.copy_(bb)
            dst.blk_dn[l].weight.copy_(self.blk_dn[l].weight)
            dst.blk_dn[l].bias.copy_(self.blk_dn[l].bias)

        # 4. Copy router, value experts, and out78_head
        dst.router_fc1.load_state_dict(self.router_fc1.state_dict())
        dst.router_fc2.load_state_dict(self.router_fc2.state_dict())
        dst.val_experts.load_state_dict(self.val_experts.state_dict())
        dst.out78_head.load_state_dict(self.out78_head.state_dict())
        return dst


@torch.no_grad()
def fuse_two_dcfn_v5_shared_router(
    net_a: DirectResReGLUFunnelTorch,
    net_b: DirectResReGLUFunnelTorch,
    w_a: float = 0.5,
    w_b: float = 0.5,
) -> DirectResReGLUFunnelTorch:
    """Algebraically fuses two independent `DirectResReGLUFunnelTorch` networks `(Sa, Ba, Ma, L, E0, Rh)`
    and `(Sb, Bb, Mb, L, E0, Rh)` (symmetric or asymmetric!) that share identical `(router_fc1, router_fc2)`
    weights into ONE single-file standard `.dcfn` v5 network `(Sa+Sb, Ba+Bb, Ma+Mb, L, 2*E0, Rh)` whose
    `raw_val(x)` equals `w_a * raw_val_a(x) + w_b * raw_val_b(x)` to 0-ULP FP32 precision, with zero custom
    runtime logic (and automatic per-panel zero-block skipping in `PackedLinearV5`)!
    """
    assert net_a.n_blocks == net_b.n_blocks
    assert net_a.n_experts == net_b.n_experts
    assert net_a.router_hidden == net_b.router_hidden
    assert torch.allclose(net_a.router_fc1.weight, net_b.router_fc1.weight, atol=1e-6)
    assert torch.allclose(net_a.router_fc2.weight, net_b.router_fc2.weight, atol=1e-6)

    device = next(net_a.parameters()).device
    sa, sb = net_a.stem_dim, net_b.stem_dim
    ba, bb = net_a.trunk_dim, net_b.trunk_dim
    ma, mb = net_a.block_mid, net_b.block_mid
    s_tot = sa + sb
    b_tot = ba + bb
    m_tot = ma + mb
    L = net_a.n_blocks
    e0 = net_a.n_experts
    rh = net_a.router_hidden

    fused = DirectResReGLUFunnelTorch(
        stem_dim=s_tot,
        trunk_dim=b_tot,
        block_mid=m_tot,
        n_blocks=L,
        n_experts=2 * e0,
        router_hidden=rh,
    ).to(device)
    fused.eval()

    # 1. Stem: interleave [u_a(sa), u_b(sb), v_a(sa), v_b(sb)] so ReGLU produces [h0_a(sa), h0_b(sb)]
    ua, va = net_a.emb.weight.chunk(2, dim=1)
    ub, vb = net_b.emb.weight.chunk(2, dim=1)
    fused.emb.weight.copy_(torch.cat([ua, ub, va, vb], dim=1))
    fused.emb.weight[EMB_PAD_IDX].zero_()

    gua, gva = net_a.stem_glob.weight.chunk(2, dim=0)
    gub, gvb = net_b.stem_glob.weight.chunk(2, dim=0)
    fused.stem_glob.weight.copy_(torch.cat([gua, gub, gva, gvb], dim=0))

    cua, cva = net_a.stem_ctx.weight.chunk(2, dim=0)
    cub, cvb = net_b.stem_ctx.weight.chunk(2, dim=0)
    fused.stem_ctx.weight.copy_(torch.cat([cua, cub, cva, cvb], dim=0))

    bua, bva = net_a.stem_ctx.bias.chunk(2, dim=0)
    bub, bvb = net_b.stem_ctx.bias.chunk(2, dim=0)
    fused.stem_ctx.bias.copy_(torch.cat([bua, bub, bva, bvb], dim=0))

    # 2. Entry projection: block-diagonal [h0_a(sa), h0_b(sb)] -> [b0_a(ba), b0_b(bb)]
    fused.proj_h0.weight.zero_()
    fused.proj_h0.weight[:ba, :sa].copy_(net_a.proj_h0.weight)
    fused.proj_h0.weight[ba:, sa:].copy_(net_b.proj_h0.weight)
    fused.proj_ctx.weight.copy_(torch.cat([net_a.proj_ctx.weight, net_b.proj_ctx.weight], dim=0))
    fused.proj_ctx.bias.copy_(torch.cat([net_a.proj_ctx.bias, net_b.proj_ctx.bias], dim=0))

    # 3. L ResReGLU blocks
    for l in range(L):
        ua_w, va_w = net_a.blk_up[l].weight.chunk(2, dim=0)
        ub_w, vb_w = net_b.blk_up[l].weight.chunk(2, dim=0)
        fused.blk_up[l].weight.zero_()
        fused.blk_up[l].weight[0:ma, :ba].copy_(ua_w)
        fused.blk_up[l].weight[ma:m_tot, ba:].copy_(ub_w)
        fused.blk_up[l].weight[m_tot : m_tot + ma, :ba].copy_(va_w)
        fused.blk_up[l].weight[m_tot + ma : 2 * m_tot, ba:].copy_(vb_w)

        ua_b, va_b = net_a.blk_up[l].bias.chunk(2, dim=0)
        ub_b, vb_b = net_b.blk_up[l].bias.chunk(2, dim=0)
        fused.blk_up[l].bias.copy_(torch.cat([ua_b, ub_b, va_b, vb_b], dim=0))

        ca_w, da_w = net_a.blk_ctx[l].weight.chunk(2, dim=0)
        cb_w, db_w = net_b.blk_ctx[l].weight.chunk(2, dim=0)
        fused.blk_ctx[l].weight.copy_(torch.cat([ca_w, cb_w, da_w, db_w], dim=0))

        fused.blk_dn[l].weight.zero_()
        fused.blk_dn[l].weight[:ba, :ma].copy_(net_a.blk_dn[l].weight)
        fused.blk_dn[l].weight[ba:, ma:].copy_(net_b.blk_dn[l].weight)
        fused.blk_dn[l].bias.copy_(torch.cat([net_a.blk_dn[l].bias, net_b.blk_dn[l].bias], dim=0))

    # 4. Shared Router + 2*E0 Value Experts -> exact w_a * V_a + w_b * V_b
    # Because softmax([rlog, rlog]) == [0.5 * alpha, 0.5 * alpha], scaling expert group A by (2*w_a)
    # and expert group B by (2*w_b) yields (0.5 * 2 * w_a) * V_a + (0.5 * 2 * w_b) * V_b == w_a * V_a + w_b * V_b!
    fused.router_fc1.load_state_dict(net_a.router_fc1.state_dict())
    fused.router_fc2.weight.copy_(torch.cat([net_a.router_fc2.weight, net_a.router_fc2.weight], dim=0))
    fused.router_fc2.bias.copy_(torch.cat([net_a.router_fc2.bias, net_a.router_fc2.bias], dim=0))

    scale_a = float(2.0 * w_a)
    scale_b = float(2.0 * w_b)
    fused.val_experts.weight.zero_()
    # feat = [h0_a(0:sa), h0_b(sa:s_tot), b_a(s_tot:s_tot+ba), b_b(s_tot+ba:s_tot+b_tot)]
    fused.val_experts.weight[:e0, 0:sa].copy_(scale_a * net_a.val_experts.weight[:, :sa])
    fused.val_experts.weight[:e0, s_tot : s_tot + ba].copy_(scale_a * net_a.val_experts.weight[:, sa:])
    fused.val_experts.weight[e0:, sa:s_tot].copy_(scale_b * net_b.val_experts.weight[:, :sb])
    fused.val_experts.weight[e0:, s_tot + ba : s_tot + b_tot].copy_(scale_b * net_b.val_experts.weight[:, sb:])
    fused.val_experts.bias.copy_(torch.cat([scale_a * net_a.val_experts.bias, scale_b * net_b.val_experts.bias], dim=0))

    # 5. Weighted log-linear average of 78-way outcomes heads
    fused.out78_head.weight.zero_()
    fused.out78_head.weight[:, 0:sa].copy_(w_a * net_a.out78_head.weight[:, 0:sa])
    fused.out78_head.weight[:, sa:s_tot].copy_(w_b * net_b.out78_head.weight[:, 0:sb])
    fused.out78_head.weight[:, s_tot : s_tot + ba].copy_(w_a * net_a.out78_head.weight[:, sa : sa + ba])
    fused.out78_head.weight[:, s_tot + ba : s_tot + b_tot].copy_(w_b * net_b.out78_head.weight[:, sb : sb + bb])
    fused.out78_head.weight[:, s_tot + b_tot :].copy_(
        w_a * net_a.out78_head.weight[:, sa + ba :] + w_b * net_b.out78_head.weight[:, sb + bb :]
    )
    fused.out78_head.bias.copy_(w_a * net_a.out78_head.bias + w_b * net_b.out78_head.bias)
    return fused


@torch.no_grad()
def fuse_two_dcfn_v5_same_experts(
    net_a: DirectResReGLUFunnelTorch,
    net_b: DirectResReGLUFunnelTorch,
    w_a: float = 0.5,
    w_b: float = 0.5,
) -> DirectResReGLUFunnelTorch:
    """Algebraically fuses two `DirectResReGLUFunnelTorch` networks `(Sa, Ba, Ma, L, E, Rh)` and
    `(Sb, Bb, Mb, L, E, Rh)` that share identical `(router_fc1, router_fc2)` weights into ONE single-file
    standard `.dcfn` v5 network `(Sa+Sb, Ba+Bb, Ma+Mb, L, E, Rh)` (keeping the SAME `E` experts — works
    even when `E == 32 == MAX_EXPERTS`!) whose `raw_val(x)` equals `w_a * raw_val_a(x) + w_b * raw_val_b(x)`
    to 0-ULP FP32 precision, with automatic per-panel zero-block skipping in `PackedLinearV5`!
    """
    assert net_a.n_blocks == net_b.n_blocks
    assert net_a.n_experts == net_b.n_experts
    assert net_a.router_hidden == net_b.router_hidden
    assert torch.allclose(net_a.router_fc1.weight, net_b.router_fc1.weight, atol=1e-6)
    assert torch.allclose(net_a.router_fc2.weight, net_b.router_fc2.weight, atol=1e-6)

    device = next(net_a.parameters()).device
    sa, sb = net_a.stem_dim, net_b.stem_dim
    ba, bb = net_a.trunk_dim, net_b.trunk_dim
    ma, mb = net_a.block_mid, net_b.block_mid
    s_tot, b_tot, m_tot = sa + sb, ba + bb, ma + mb
    L = net_a.n_blocks

    fused = DirectResReGLUFunnelTorch(
        stem_dim=s_tot,
        trunk_dim=b_tot,
        block_mid=m_tot,
        n_blocks=L,
        n_experts=net_a.n_experts,
        router_hidden=net_a.router_hidden,
    ).to(device)
    fused.eval()

    ua, va = net_a.emb.weight.chunk(2, dim=1)
    ub, vb = net_b.emb.weight.chunk(2, dim=1)
    fused.emb.weight.copy_(torch.cat([ua, ub, va, vb], dim=1))
    fused.emb.weight[EMB_PAD_IDX].zero_()

    gua, gva = net_a.stem_glob.weight.chunk(2, dim=0)
    gub, gvb = net_b.stem_glob.weight.chunk(2, dim=0)
    fused.stem_glob.weight.copy_(torch.cat([gua, gub, gva, gvb], dim=0))

    cua, cva = net_a.stem_ctx.weight.chunk(2, dim=0)
    cub, cvb = net_b.stem_ctx.weight.chunk(2, dim=0)
    fused.stem_ctx.weight.copy_(torch.cat([cua, cub, cva, cvb], dim=0))

    bua, bva = net_a.stem_ctx.bias.chunk(2, dim=0)
    bub, bvb = net_b.stem_ctx.bias.chunk(2, dim=0)
    fused.stem_ctx.bias.copy_(torch.cat([bua, bub, bva, bvb], dim=0))

    fused.proj_h0.weight.zero_()
    fused.proj_h0.weight[:ba, :sa].copy_(net_a.proj_h0.weight)
    fused.proj_h0.weight[ba:, sa:].copy_(net_b.proj_h0.weight)
    fused.proj_ctx.weight.copy_(torch.cat([net_a.proj_ctx.weight, net_b.proj_ctx.weight], dim=0))
    fused.proj_ctx.bias.copy_(torch.cat([net_a.proj_ctx.bias, net_b.proj_ctx.bias], dim=0))

    for l in range(L):
        ua_w, va_w = net_a.blk_up[l].weight.chunk(2, dim=0)
        ub_w, vb_w = net_b.blk_up[l].weight.chunk(2, dim=0)
        fused.blk_up[l].weight.zero_()
        fused.blk_up[l].weight[0:ma, :ba].copy_(ua_w)
        fused.blk_up[l].weight[ma:m_tot, ba:].copy_(ub_w)
        fused.blk_up[l].weight[m_tot : m_tot + ma, :ba].copy_(va_w)
        fused.blk_up[l].weight[m_tot + ma : 2 * m_tot, ba:].copy_(vb_w)

        ua_b, va_b = net_a.blk_up[l].bias.chunk(2, dim=0)
        ub_b, vb_b = net_b.blk_up[l].bias.chunk(2, dim=0)
        fused.blk_up[l].bias.copy_(torch.cat([ua_b, ub_b, va_b, vb_b], dim=0))

        ca_w, da_w = net_a.blk_ctx[l].weight.chunk(2, dim=0)
        cb_w, db_w = net_b.blk_ctx[l].weight.chunk(2, dim=0)
        fused.blk_ctx[l].weight.copy_(torch.cat([ca_w, cb_w, da_w, db_w], dim=0))

        fused.blk_dn[l].weight.zero_()
        fused.blk_dn[l].weight[:ba, :ma].copy_(net_a.blk_dn[l].weight)
        fused.blk_dn[l].weight[ba:, ma:].copy_(net_b.blk_dn[l].weight)
        fused.blk_dn[l].bias.copy_(torch.cat([net_a.blk_dn[l].bias, net_b.blk_dn[l].bias], dim=0))

    fused.router_fc1.load_state_dict(net_a.router_fc1.state_dict())
    fused.router_fc2.load_state_dict(net_a.router_fc2.state_dict())

    fused.val_experts.weight.zero_()
    fused.val_experts.weight[:, 0:sa].copy_(float(w_a) * net_a.val_experts.weight[:, :sa])
    fused.val_experts.weight[:, sa:s_tot].copy_(float(w_b) * net_b.val_experts.weight[:, :sb])
    fused.val_experts.weight[:, s_tot : s_tot + ba].copy_(float(w_a) * net_a.val_experts.weight[:, sa:])
    fused.val_experts.weight[:, s_tot + ba : s_tot + b_tot].copy_(float(w_b) * net_b.val_experts.weight[:, sb:])
    fused.val_experts.bias.copy_(float(w_a) * net_a.val_experts.bias + float(w_b) * net_b.val_experts.bias)

    fused.out78_head.weight.zero_()
    fused.out78_head.weight[:, 0:sa].copy_(w_a * net_a.out78_head.weight[:, 0:sa])
    fused.out78_head.weight[:, sa:s_tot].copy_(w_b * net_b.out78_head.weight[:, 0:sb])
    fused.out78_head.weight[:, s_tot : s_tot + ba].copy_(w_a * net_a.out78_head.weight[:, sa : sa + ba])
    fused.out78_head.weight[:, s_tot + ba : s_tot + b_tot].copy_(w_b * net_b.out78_head.weight[:, sb : sb + bb])
    fused.out78_head.weight[:, s_tot + b_tot :].copy_(
        w_a * net_a.out78_head.weight[:, sa + ba :] + w_b * net_b.out78_head.weight[:, sb + bb :]
    )
    fused.out78_head.bias.copy_(w_a * net_a.out78_head.bias + w_b * net_b.out78_head.bias)
    return fused
