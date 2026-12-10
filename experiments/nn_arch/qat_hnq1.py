#!/usr/bin/env python3
"""Fixed-Scale QAT HybridNNUE-Funnel (`HNQ1`: int16 incremental stem + uint8*int8 post-stem heads)
with 21-Roll Auxiliary Training Readout and Listwise/Pairwise Sibling-Regret Loss.

Matches `HybridNNUENet` (`HNQ1_MAGIC = 0x484E5131`) in `bgsage/cpp/include/bgbot/hybrid_nnue.h`
to < 1e-5 probability parity across x86-64 AVX2, ARM64 NEON, and portable scalar C++.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HNQ1_MAGIC = 0x484E5131  # "HNQ1"
MAX_STEM_UV = 4080.0 / 2048.0  # 1.9921875 -> exact 127 ceiling in (32*u16*v16)>>22


def ste_int_grid(x: torch.Tensor, scale: float, lo: int, hi: int) -> torch.Tensor:
    q = torch.clamp(torch.round(x * scale), float(lo), float(hi))
    dq = q / scale
    return x + (dq - x).detach()


def ste_weight_i8(w: torch.Tensor) -> torch.Tensor:
    w_max = w.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    sc = 127.0 / w_max
    wq = torch.clamp(torch.round(w * sc), -127.0, 127.0) / sc
    return w + (wq - w).detach()


def stem_creglu_act(u: torch.Tensor, v: torch.Tensor, qat: bool) -> torch.Tensor:
    uc = u.clamp(0.0, MAX_STEM_UV)
    vc = v.clamp(0.0, MAX_STEM_UV)
    if not qat:
        return (32.0 / 127.0) * uc * vc
    # Exact C++ integer formula: u16, v16 in [0..4080], p16 = ((32*u16*v16 + 16384) >> 15), h0_u8 = p16 >> 7
    with torch.no_grad():
        u16 = torch.clamp(torch.round(u * 2048.0), 0.0, 4080.0).to(torch.int64)
        v16 = torch.clamp(torch.round(v * 2048.0), 0.0, 4080.0).to(torch.int64)
        p16 = (32 * u16 * v16 + 16384) >> 15
        h0_u8 = (p16 >> 7).clamp(0, 127).to(u.dtype) / 127.0
    smooth = (32.0 / 127.0) * uc * vc
    return smooth + (h0_u8 - smooth).detach()


def block_creglu_act(u: torch.Tensor, v: torch.Tensor, qat: bool) -> torch.Tensor:
    uc = u.clamp(0.0, 2.0)
    vc = v.clamp(0.0, 2.0)
    g = 0.25 * uc * vc
    if not qat:
        return g
    return ste_int_grid(g, 127.0, 0, 127)


def z_quant_act(z: torch.Tensor, qat: bool) -> torch.Tensor:
    zc = z.clamp(0.0, 2.0)
    if not qat:
        return zc
    return ste_int_grid(zc, 63.5, 0, 127)


class QATBNLinear(nn.Module):
    """BatchNorm1d + Linear during FP32 warm-up; folds BN once when `freeze_bn_for_qat()` is called,
    then applies exact per-channel INT8 weight STE during QAT fine-tuning.
    """

    def __init__(self, in_dim: int, out_dim: int, use_bn: bool = True):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.bn = nn.BatchNorm1d(in_dim) if use_bn else None
        self.fc = nn.Linear(in_dim, out_dim)
        self.bn_frozen = not use_bn
        self.qat = False

    def fused_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.bn_frozen or self.bn is None:
            return self.fc.weight, self.fc.bias
        scale = self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps)
        w = self.fc.weight * scale.unsqueeze(0)
        b = self.fc.bias + self.fc.weight @ (self.bn.bias - self.bn.running_mean * scale)
        return w, b

    @torch.no_grad()
    def freeze_bn_for_qat(self) -> None:
        if not self.bn_frozen and self.bn is not None:
            w, b = self.fused_weight_bias()
            self.fc.weight.data.copy_(w)
            self.fc.bias.data.copy_(b)
            self.bn = None
            self.bn_frozen = True
        self.qat = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.bn_frozen and self.bn is not None:
            if self.training:
                return self.fc(self.bn(x))
            w, b = self.fused_weight_bias()
            return F.linear(x, w, b)
        w = ste_weight_i8(self.fc.weight) if self.qat else self.fc.weight
        return F.linear(x, w, self.fc.bias)


class QATResCReGLUBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.gate = QATBNLinear(dim, 2 * dim, use_bn=True)
        # Initialize gate bias of v-half to +1.0 so bounded CReGLU has strong gradients at step 0
        with torch.no_grad():
            self.gate.fc.bias[dim:].fill_(1.0)
        self.proj = QATBNLinear(dim, dim, use_bn=False)
        nn.init.zeros_(self.proj.fc.weight)
        nn.init.zeros_(self.proj.fc.bias)
        self.qat = False

    @torch.no_grad()
    def freeze_bn_for_qat(self) -> None:
        self.gate.freeze_bn_for_qat()
        self.proj.freeze_bn_for_qat()
        self.qat = True

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zq = z_quant_act(z, self.qat)
        u, v = self.gate(zq).chunk(2, dim=-1)
        g = block_creglu_act(u, v, self.qat)
        return z + self.proj(g)


class QATFunnelExpertBranch(nn.Module):
    """Direct Skip (S -> 6) + Bottleneck Residual CReGLU (S -> B -> K*Block(B) -> 6)
    + Training-only 21-Roll Auxiliary Head (dropped at export -> 0 ns runtime cost!).
    """

    def __init__(self, stem_pairs: int, bottleneck: int = 48, n_blocks: int = 2):
        super().__init__()
        self.stem_pairs = stem_pairs
        self.bottleneck = bottleneck
        self.n_blocks = n_blocks
        self.skip = QATBNLinear(stem_pairs, 6, use_bn=True)
        self.down = QATBNLinear(stem_pairs, bottleneck, use_bn=True)
        self.blocks = nn.ModuleList([QATResCReGLUBlock(bottleneck) for _ in range(n_blocks)])
        self.head = QATBNLinear(bottleneck, 6, use_bn=True)
        # Auxiliary 21-roll equity readout (training-only multi-task head!)
        self.aux_roll21_skip = nn.Linear(stem_pairs, 21)
        self.aux_roll21_head = nn.Linear(bottleneck, 21)
        self.qat = False

    @torch.no_grad()
    def freeze_bn_for_qat(self) -> None:
        self.skip.freeze_bn_for_qat()
        self.down.freeze_bn_for_qat()
        for blk in self.blocks:
            blk.freeze_bn_for_qat()
        self.head.freeze_bn_for_qat()
        self.qat = True

    def forward_from_h0(self, h0: torch.Tensor, return_aux21: bool = False):
        logits = self.skip(h0)
        z = F.relu(self.down(h0))
        for blk in self.blocks:
            z = blk(z)
        zq = z_quant_act(z, self.qat)
        logits = logits + self.head(zq)
        if return_aux21:
            r21 = self.aux_roll21_skip(h0) + self.aux_roll21_head(zq)
            return logits, r21
        return logits


class QATHybridFunnelNet(nn.Module):
    """Unified 1-head QAT HybridNNUE-Funnel for shared-stem + trunk warm-starting."""

    def __init__(
        self,
        n_globals: int = 88,
        stem_pairs: int = 320,
        bottleneck: int = 48,
        n_blocks: int = 2,
    ):
        super().__init__()
        assert stem_pairs % 16 == 0 and bottleneck % 8 == 0
        self.n_inputs = n_globals
        self.stem_pairs = stem_pairs
        self.bottleneck = bottleneck
        self.n_blocks = n_blocks

        self.embed = nn.EmbeddingBag(808, 2 * stem_pairs, mode="sum")
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.05)
        self.glob_fc = nn.Linear(n_globals, 2 * stem_pairs, bias=True) if n_globals > 0 else None
        self.stem_bias = nn.Parameter(torch.zeros(2 * stem_pairs)) if n_globals == 0 else None
        self.stem_bn = nn.BatchNorm1d(2 * stem_pairs)
        with torch.no_grad():
            self.stem_bn.bias[stem_pairs:].fill_(1.0)

        self.bn_frozen = False
        self.qat = False
        self.branch = QATFunnelExpertBranch(stem_pairs, bottleneck, n_blocks)

    def fused_hybrid_stem(self) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if self.bn_frozen or self.stem_bn is None:
            e_folded = self.embed.weight.clone()
            if self.glob_fc is not None:
                w_glob = self.glob_fc.weight.clone()
                b0 = self.glob_fc.bias.clone()
            else:
                w_glob = None
                b0 = self.stem_bias.clone()
        else:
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

    @torch.no_grad()
    def freeze_bn_for_qat(self) -> None:
        if not self.bn_frozen:
            e_f, w_g, b0 = self.fused_hybrid_stem()
            self.embed.weight.data.copy_(e_f)
            if self.glob_fc is not None and w_g is not None:
                self.glob_fc.weight.data.copy_(w_g)
                self.glob_fc.bias.data.copy_(b0)
            elif self.stem_bias is not None:
                self.stem_bias.data.copy_(b0)
            self.stem_bn = None
            self.bn_frozen = True
        self.qat = True
        self.branch.freeze_bn_for_qat()

    def compute_h0(self, raw28_idx: torch.Tensor, glob_x: torch.Tensor | None = None) -> torch.Tensor:
        if not self.bn_frozen and self.stem_bn is not None:
            acc = self.embed(raw28_idx.long())
            if self.glob_fc is not None and glob_x is not None:
                acc = acc + self.glob_fc(glob_x.float())
            elif self.stem_bias is not None:
                acc = acc + self.stem_bias
            if self.training:
                acc = self.stem_bn(acc)
            else:
                e_f, w_g, b0 = self.fused_hybrid_stem()
                acc = F.embedding_bag(raw28_idx.long(), e_f, mode="sum") + b0
                if w_g is not None and glob_x is not None:
                    acc = acc + F.linear(glob_x.float(), w_g)
        else:
            # Zero-center empty slots dynamically during QAT so empty points remain 0
            e_w = self.embed.weight
            if self.qat:
                e_w = ste_int_grid(e_w, 2048.0, -30000, 30000)
            acc = F.embedding_bag(raw28_idx.long(), e_w, mode="sum")
            if self.glob_fc is not None and glob_x is not None:
                gx = glob_x.float().clamp(-3.9, 3.9)
                if self.qat:
                    gx = ste_int_grid(gx, 8192.0, -31949, 31949)
                    wg = ste_int_grid(self.glob_fc.weight, 8192.0, -31949, 31949)
                    bg = ste_int_grid(self.glob_fc.bias, 2048.0, -30000, 30000)
                else:
                    wg = self.glob_fc.weight
                    bg = self.glob_fc.bias
                acc = acc + F.linear(gx, wg, bg)
            elif self.stem_bias is not None:
                sb = ste_int_grid(self.stem_bias, 2048.0, -30000, 30000) if self.qat else self.stem_bias
                acc = acc + sb

        u0, v0 = acc.chunk(2, dim=-1)
        return stem_creglu_act(u0, v0, self.qat)

    def forward(
        self,
        raw28_idx: torch.Tensor,
        glob_x: torch.Tensor | None = None,
        return_aux21: bool = False,
    ):
        h0 = self.compute_h0(raw28_idx, glob_x)
        return self.branch.forward_from_h0(h0, return_aux21=return_aux21)


class SharedMultiHeadQATHybridFunnelNet(nn.Module):
    """Shared int16 Stem + K Specialist int8 Funnel Heads (`HNQ1`)."""

    def __init__(
        self,
        n_globals: int = 88,
        stem_pairs: int = 320,
        bottleneck: int = 48,
        n_blocks: int = 2,
        n_heads: int = 20,
    ):
        super().__init__()
        assert stem_pairs % 16 == 0 and bottleneck % 8 == 0
        self.n_inputs = n_globals
        self.stem_pairs = stem_pairs
        self.bottleneck = bottleneck
        self.n_blocks = n_blocks
        self.n_heads = n_heads

        self.embed = nn.EmbeddingBag(808, 2 * stem_pairs, mode="sum")
        self.glob_fc = nn.Linear(n_globals, 2 * stem_pairs, bias=True) if n_globals > 0 else None
        self.stem_bias = nn.Parameter(torch.zeros(2 * stem_pairs)) if n_globals == 0 else None
        self.stem_bn = nn.BatchNorm1d(2 * stem_pairs)
        self.bn_frozen = False
        self.qat = False
        self.experts = nn.ModuleList(
            [QATFunnelExpertBranch(stem_pairs, bottleneck, n_blocks) for _ in range(n_heads)]
        )

    @classmethod
    def from_unified(cls, unified: QATHybridFunnelNet, n_heads: int = 20) -> "SharedMultiHeadQATHybridFunnelNet":
        m = cls(unified.n_inputs, unified.stem_pairs, unified.bottleneck, unified.n_blocks, n_heads=n_heads)
        m.embed.load_state_dict(unified.embed.state_dict())
        if unified.glob_fc is not None and m.glob_fc is not None:
            m.glob_fc.load_state_dict(unified.glob_fc.state_dict())
        elif unified.stem_bias is not None and m.stem_bias is not None:
            m.stem_bias.data.copy_(unified.stem_bias.data)
        if unified.bn_frozen or unified.stem_bn is None:
            m.stem_bn = None
            m.bn_frozen = True
        else:
            m.stem_bn.load_state_dict(unified.stem_bn.state_dict())
        m.qat = unified.qat
        for exp in m.experts:
            if unified.branch.qat:
                exp.freeze_bn_for_qat()
            exp.load_state_dict(unified.branch.state_dict())
        return m

    def fused_hybrid_stem(self) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if self.bn_frozen or self.stem_bn is None:
            e_folded = self.embed.weight.clone()
            if self.glob_fc is not None:
                w_glob = self.glob_fc.weight.clone()
                b0 = self.glob_fc.bias.clone()
            else:
                w_glob = None
                b0 = self.stem_bias.clone()
        else:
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

    @torch.no_grad()
    def freeze_bn_for_qat(self) -> None:
        if not self.bn_frozen:
            e_f, w_g, b0 = self.fused_hybrid_stem()
            self.embed.weight.data.copy_(e_f)
            if self.glob_fc is not None and w_g is not None:
                self.glob_fc.weight.data.copy_(w_g)
                self.glob_fc.bias.data.copy_(b0)
            elif self.stem_bias is not None:
                self.stem_bias.data.copy_(b0)
            self.stem_bn = None
            self.bn_frozen = True
        self.qat = True
        for exp in self.experts:
            exp.freeze_bn_for_qat()

    def compute_h0(self, raw28_idx: torch.Tensor, glob_x: torch.Tensor | None = None) -> torch.Tensor:
        if not self.bn_frozen and self.stem_bn is not None:
            acc = self.embed(raw28_idx.long())
            if self.glob_fc is not None and glob_x is not None:
                acc = acc + self.glob_fc(glob_x.float())
            elif self.stem_bias is not None:
                acc = acc + self.stem_bias
            if self.training:
                acc = self.stem_bn(acc)
            else:
                e_f, w_g, b0 = self.fused_hybrid_stem()
                acc = F.embedding_bag(raw28_idx.long(), e_f, mode="sum") + b0
                if w_g is not None and glob_x is not None:
                    acc = acc + F.linear(glob_x.float(), w_g)
        else:
            e_w = self.embed.weight
            if self.qat:
                e_w = ste_int_grid(e_w, 2048.0, -30000, 30000)
            acc = F.embedding_bag(raw28_idx.long(), e_w, mode="sum")
            if self.glob_fc is not None and glob_x is not None:
                gx = glob_x.float().clamp(-3.9, 3.9)
                if self.qat:
                    gx = ste_int_grid(gx, 8192.0, -31949, 31949)
                    wg = ste_int_grid(self.glob_fc.weight, 8192.0, -31949, 31949)
                    bg = ste_int_grid(self.glob_fc.bias, 2048.0, -30000, 30000)
                else:
                    wg = self.glob_fc.weight
                    bg = self.glob_fc.bias
                acc = acc + F.linear(gx, wg, bg)
            elif self.stem_bias is not None:
                sb = ste_int_grid(self.stem_bias, 2048.0, -30000, 30000) if self.qat else self.stem_bias
                acc = acc + sb

        u0, v0 = acc.chunk(2, dim=-1)
        return stem_creglu_act(u0, v0, self.qat)

    def forward_routed(
        self,
        raw28_idx: torch.Tensor,
        glob_x: torch.Tensor | None,
        head_ids: torch.Tensor,
        return_aux21: bool = False,
    ):
        h0 = self.compute_h0(raw28_idx, glob_x)
        return self.forward_from_h0_routed(h0, head_ids, return_aux21=return_aux21)

    def forward_from_h0_routed(
        self,
        h0: torch.Tensor,
        head_ids: torch.Tensor,
        return_aux21: bool = False,
    ):
        out = torch.empty((h0.shape[0], 6), dtype=h0.dtype, device=h0.device)
        aux = torch.empty((h0.shape[0], 21), dtype=h0.dtype, device=h0.device) if return_aux21 else None
        for k in range(self.n_heads):
            mask = head_ids == k
            if mask.any():
                if return_aux21:
                    l_k, a_k = self.experts[k].forward_from_h0(h0[mask], return_aux21=True)
                    out[mask] = l_k
                    aux[mask] = a_k
                else:
                    out[mask] = self.experts[k].forward_from_h0(h0[mask], return_aux21=False)
        if return_aux21:
            return out, aux
        return out


def _write_quant_linear(f, w_f32: torch.Tensor, b_f32: torch.Tensor, act_scale: float, pad_out: int | None = None) -> None:
    """Pack [Out, In] FP32 weights into [In//4, Out_padded, 4] int8 + float32 scale + float32 bias."""
    w = w_f32.detach().cpu().float()
    b = b_f32.detach().cpu().float()
    out_d, in_d = w.shape
    assert in_d % 4 == 0
    if pad_out is not None and pad_out > out_d:
        w_pad = torch.zeros((pad_out, in_d), dtype=torch.float32)
        b_pad = torch.zeros((pad_out,), dtype=torch.float32)
        w_pad[:out_d] = w
        b_pad[:out_d] = b
        w, b = w_pad, b_pad
        out_d = pad_out
    assert out_d % 8 == 0

    w_max = w.abs().amax(dim=1)
    safe_max = w_max.clamp(min=1e-6)
    w_i8 = torch.clamp(torch.round(w * (127.0 / safe_max.unsqueeze(1))), -127.0, 127.0).to(torch.int8)
    # Zero rows stay zero scale
    deq_scale = torch.where(w_max > 0, w_max / (127.0 * act_scale), torch.zeros_like(w_max))

    w_packed = w_i8.view(out_d, in_d // 4, 4).permute(1, 0, 2).contiguous().numpy()
    f.write(w_packed.tobytes())
    f.write(deq_scale.contiguous().numpy().astype(np.float32).tobytes())
    f.write(b.contiguous().numpy().astype(np.float32).tobytes())


@torch.no_grad()
def export_hnq1(model: QATHybridFunnelNet | SharedMultiHeadQATHybridFunnelNet, out_path: str | Path) -> Path:
    """Export fixed-scale QAT `HNQ1` binary (.hnfl extension, magic `0x484E5131`)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    branches = [model.branch] if isinstance(model, QATHybridFunnelNet) else list(model.experts)
    ni = int(model.n_inputs)
    sp = int(model.stem_pairs)
    bt = int(model.bottleneck)
    nb = int(model.n_blocks)
    nh = len(branches)

    e_folded, w_glob, b0 = model.fused_hybrid_stem()
    e_i16 = torch.clamp(torch.round(e_folded.detach().cpu().float() * 2048.0), -30000, 30000).to(torch.int16).contiguous().numpy()
    b0_i16 = torch.clamp(torch.round(b0.detach().cpu().float() * 2048.0), -30000, 30000).to(torch.int16).contiguous().numpy()

    with out_path.open("wb") as f:
        f.write(struct.pack("<IIiiii", HNQ1_MAGIC, ni, sp, bt, nb, nh))
        f.write(e_i16.tobytes())
        if ni > 0 and w_glob is not None:
            wg_T = w_glob.detach().cpu().float().T.contiguous()
            wg_i16 = torch.clamp(torch.round(wg_T * 8192.0), -31949, 31949).to(torch.int16).contiguous().numpy()
            assert wg_i16.shape == (ni, 2 * sp)
            f.write(wg_i16.tobytes())
        f.write(b0_i16.tobytes())

        for br in branches:
            ws, bs = br.skip.fused_weight_bias()
            wo, bo = br.head.fused_weight_bias()
            # Fold b_head into q_skip.bias; set q_out.bias = 0
            _write_quant_linear(f, ws, bs + bo, act_scale=127.0, pad_out=8)
            wd, bd = br.down.fused_weight_bias()
            _write_quant_linear(f, wd, bd, act_scale=127.0)
            for blk in br.blocks:
                wg, bg = blk.gate.fused_weight_bias()
                _write_quant_linear(f, wg, bg, act_scale=63.5)
                wp, bp = blk.proj.fused_weight_bias()
                _write_quant_linear(f, wp, bp, act_scale=127.0)
            _write_quant_linear(f, wo, torch.zeros_like(bo), act_scale=63.5, pad_out=8)

    return out_path
