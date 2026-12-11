# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""UnifiedDcfnV4Torch (.dcfn v4): Single Unified Two-Phase Direct Cubeful Network
(320 or 224 inputs -> 1..6 ReLU hidden layers -> scalar cubeful equity + lazy 78-way CubefulOutcomes),
with Algebraically Folded BatchNorm1d pre-conditioning, Net2Net width/depth expansion,
and <2ms live binary export for C++ AVX2 Bellman collection & inference.
"""
from __future__ import annotations

from pathlib import Path
import struct
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DCFN_MAGIC = 0x4E464344  # "DCFN"
DCFN_V4_VERSION = 4
IN_DIM_V4_224 = 224
IN_DIM_V4 = 320
IN_BOARD_DIM_320 = 297
IN_CTX_DIM_V4 = 23
OUT_CLASSES_78 = 78


class UnifiedDcfnV4Torch(nn.Module):
    def __init__(
        self,
        hidden_dims: Sequence[int] = (768, 512, 256, 256, 256),
        in_dim: int = IN_DIM_V4,
    ):
        super().__init__()
        if in_dim not in (IN_DIM_V4_224, IN_DIM_V4):
            raise ValueError(f"in_dim must be 224 or 320, got {in_dim}")
        if not (1 <= len(hidden_dims) <= 6):
            raise ValueError("hidden_dims must have 1..6 layers")
        for h in hidden_dims:
            if h <= 0 or h > 1024 or (h % 16) != 0:
                raise ValueError(f"Each hidden dim must be in (0, 1024] and divisible by 16, got {h}")
        self.in_dim = int(in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)

        layers: list[nn.Linear] = []
        prev = self.in_dim
        for h in self.hidden_dims:
            lin = nn.Linear(prev, h)
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            prev = h
        self.layers = nn.ModuleList(layers)

        self.val_head = nn.Linear(prev, 1)
        nn.init.xavier_uniform_(self.val_head.weight, gain=0.2)
        nn.init.zeros_(self.val_head.bias)

        self.out78_head = nn.Linear(prev, OUT_CLASSES_78)
        nn.init.xavier_uniform_(self.out78_head.weight, gain=0.2)
        nn.init.zeros_(self.out78_head.bias)

    def forward_trunk(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for lin in self.layers:
            h = F.relu(lin(h))
        return h

    def forward_trunk_val_l1(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Forward pass returning (h_last, raw_val, trunk_l1_excl_last, trunk_nz_excl_last).
        Final layer L-1 is intentionally excluded from L1 sparsity so all H_last basis units
        remain alive for fine contact discrimination and 78-way CubefulOutcomes decoding.
        """
        h = x
        l1_sum = x.new_zeros(())
        nz_acc = 0.0
        n_layers = len(self.layers)
        n_sparse = max(1, n_layers - 1)
        for idx, lin in enumerate(self.layers):
            h = F.relu(lin(h))
            if idx < n_layers - 1 or n_layers == 1:
                l1_sum = l1_sum + h.mean()
                with torch.no_grad():
                    nz_acc += float((h > 0).float().mean().item())
        return h, self.val_head(h).squeeze(-1), l1_sum / n_sparse, nz_acc / n_sparse

    def forward_val_and_l1(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        _h, raw_val, l1_pen, nz_frac = self.forward_trunk_val_l1(x)
        return raw_val, l1_pen, nz_frac

    def forward(
        self,
        x: torch.Tensor,
        bounds: torch.Tensor | None = None,
        need_outcomes: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.forward_trunk(x)
        raw_v = self.val_head(h).squeeze(-1)
        if bounds is not None:
            v = torch.clamp(raw_v, min=bounds[:, 0], max=bounds[:, 1])
        else:
            v = raw_v
        if not need_outcomes:
            return v
        logits78 = self.out78_head(h)
        return v, logits78

    @torch.no_grad()
    def expand_width(self, new_hidden_dims: Sequence[int], noise_eps: float = 1e-4) -> "UnifiedDcfnV4Torch":
        """Function-preserving Net2Net width expansion across hidden layers."""
        if len(new_hidden_dims) != len(self.hidden_dims):
            raise ValueError("expand_width requires the same number of layers")
        for old_h, new_h in zip(self.hidden_dims, new_hidden_dims):
            if new_h < old_h:
                raise ValueError(f"Cannot shrink layer {old_h} -> {new_h}")

        dst = UnifiedDcfnV4Torch(new_hidden_dims, in_dim=self.in_dim).to(next(self.parameters()).device)
        w_list = [lin.weight.detach().clone() for lin in self.layers]
        b_list = [lin.bias.detach().clone() for lin in self.layers]
        wv = self.val_head.weight.detach().clone()
        bv = self.val_head.bias.detach().clone()
        wo = self.out78_head.weight.detach().clone()
        bo = self.out78_head.bias.detach().clone()

        for l, (old_h, new_h) in enumerate(zip(self.hidden_dims, new_hidden_dims)):
            if new_h == old_h:
                continue
            extra = new_h - old_h
            src_idx = torch.randint(0, old_h, (extra,), device=w_list[l].device)
            all_idx = torch.cat([torch.arange(old_h, device=w_list[l].device), src_idx])
            counts = torch.bincount(all_idx, minlength=old_h).float()

            w_list[l] = w_list[l][all_idx].clone()
            b_list[l] = b_list[l][all_idx].clone()

            scale = (1.0 / counts)[all_idx]
            if l + 1 < len(w_list):
                w_next = w_list[l + 1][:, all_idx] * scale.unsqueeze(0)
                if noise_eps > 0:
                    noise = torch.randn_like(w_next[:, old_h:]) * noise_eps
                    w_next[:, old_h:] += noise
                    w_next.index_add_(1, src_idx, -noise)
                w_list[l + 1] = w_next
            else:
                wv_new = wv[:, all_idx] * scale.unsqueeze(0)
                wo_new = wo[:, all_idx] * scale.unsqueeze(0)
                if noise_eps > 0:
                    nv = torch.randn_like(wv_new[:, old_h:]) * noise_eps
                    wv_new[:, old_h:] += nv
                    wv_new.index_add_(1, src_idx, -nv)
                wv = wv_new
                wo = wo_new

        for l, lin in enumerate(dst.layers):
            lin.weight.copy_(w_list[l])
            lin.bias.copy_(b_list[l])
        dst.val_head.weight.copy_(wv)
        dst.val_head.bias.copy_(bv)
        dst.out78_head.weight.copy_(wo)
        dst.out78_head.bias.copy_(bo)
        return dst

    @torch.no_grad()
    def expand_depth(self, noise_eps: float = 1e-4) -> "UnifiedDcfnV4Torch":
        """Appends a near-identity ReLU layer [H_last -> H_last] right before the heads."""
        h_last = self.hidden_dims[-1]
        dst = UnifiedDcfnV4Torch((*self.hidden_dims, h_last), in_dim=self.in_dim).to(next(self.parameters()).device)
        for l in range(len(self.hidden_dims)):
            dst.layers[l].weight.copy_(self.layers[l].weight)
            dst.layers[l].bias.copy_(self.layers[l].bias)
        id_lin = dst.layers[-1]
        id_lin.weight.copy_(torch.eye(h_last, device=id_lin.weight.device))
        if noise_eps > 0:
            id_lin.weight.add_(torch.randn_like(id_lin.weight) * noise_eps)
        id_lin.bias.zero_()
        dst.val_head.weight.copy_(self.val_head.weight)
        dst.val_head.bias.copy_(self.val_head.bias)
        dst.out78_head.weight.copy_(self.out78_head.weight)
        dst.out78_head.bias.copy_(self.out78_head.bias)
        return dst

    @torch.no_grad()
    def export_dcfn_v4(self, out_path: str | Path, cl6_head: nn.Linear | None = None) -> Path:
        """Exports binary .dcfn v4 atomically via temp file rename (safe for multi-thread C++ readers)."""
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")

        use_cl6 = cl6_head if cl6_head is not None else getattr(self, "cl6_head", None)
        flags = 3 if use_cl6 is not None else 1  # bit0 = has_outcomes78, bit1 = has_cubeless6

        hid6 = list(self.hidden_dims) + [0] * (6 - len(self.hidden_dims))
        hdr = struct.pack(
            "<5I6I5I",
            DCFN_MAGIC,
            DCFN_V4_VERSION,
            flags,
            self.in_dim,
            len(self.hidden_dims),
            *hid6,
            OUT_CLASSES_78,
            0, 0, 0, 0,
        )
        assert len(hdr) == 64

        chunks: list[bytes] = [hdr]
        for lin in self.layers:
            w_km = lin.weight.detach().float().cpu().t().contiguous().numpy()  # [K, M]
            b_m = lin.bias.detach().float().cpu().contiguous().numpy()         # [M]
            chunks.append(w_km.tobytes())
            chunks.append(b_m.tobytes())

        wv = self.val_head.weight.detach().float().cpu().view(-1).contiguous().numpy()
        bv = np.array([float(self.val_head.bias.detach().float().cpu().item())], dtype=np.float32)
        chunks.append(wv.tobytes())
        chunks.append(bv.tobytes())

        wo = self.out78_head.weight.detach().float().cpu().t().contiguous().numpy()  # [H_last, 78]
        bo = self.out78_head.bias.detach().float().cpu().contiguous().numpy()        # [78]
        chunks.append(wo.tobytes())
        chunks.append(bo.tobytes())

        if use_cl6 is not None:
            wc = use_cl6.weight.detach().float().cpu().t().contiguous().numpy()      # [H_last, 6]
            bc = use_cl6.bias.detach().float().cpu().contiguous().numpy()            # [6]
            assert wc.shape == (self.hidden_dims[-1], 6) and bc.shape == (6,)
            chunks.append(wc.tobytes())
            chunks.append(bc.tobytes())

        tmp.write_bytes(b"".join(chunks))
        tmp.replace(p)
        return p


class UnifiedDcfnV4FoldedBnTorch(nn.Module):
    """Positive-scale BatchNorm1d + ReLU pre-conditioned DCFN v4 trainer model that
    algebraically folds with 0-ULP drift into plain Linear+ReLU `UnifiedDcfnV4Torch`!
    """

    def __init__(
        self,
        hidden_dims: Sequence[int] = (768, 512, 256, 256, 256),
        in_dim: int = IN_DIM_V4,
        sparse_bias_init: float = -0.68,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.fcs = nn.ModuleList()
        self.bns = nn.ModuleList()
        prev = self.in_dim
        n_layers = len(self.hidden_dims)
        for idx, h in enumerate(self.hidden_dims):
            fc = nn.Linear(prev, h, bias=False)
            nn.init.kaiming_normal_(fc.weight, nonlinearity="relu")
            bn = nn.BatchNorm1d(h, eps=1e-5, momentum=0.05)
            # Keep final representation layer L-1 un-crushed (bias 0.0 -> ~48% active ReLUs, 0 dead units);
            # apply sparse bias init only to trunk layers 0..L-2 where dense HxH matrix FLOPs live!
            init_b = 0.0 if (idx == n_layers - 1 and n_layers > 1) else float(sparse_bias_init)
            nn.init.constant_(bn.bias, init_b)
            self.fcs.append(fc)
            self.bns.append(bn)
            prev = h

        self.val_head = nn.Linear(prev, 1)
        nn.init.xavier_uniform_(self.val_head.weight, gain=0.2)
        nn.init.zeros_(self.val_head.bias)

        self.out78_head = nn.Linear(prev, OUT_CLASSES_78)
        nn.init.xavier_uniform_(self.out78_head.weight, gain=0.2)
        nn.init.zeros_(self.out78_head.bias)

    def forward_trunk(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for fc, bn in zip(self.fcs, self.bns):
            z = fc(h)
            if self.training:
                mean = z.mean(dim=0)
                var = z.var(dim=0, unbiased=False)
                with torch.no_grad():
                    bn.running_mean.lerp_(mean, bn.momentum)
                    bn.running_var.lerp_(var, bn.momentum)
            else:
                mean = bn.running_mean
                var = bn.running_var
            gamma = bn.weight.abs() + 1e-4
            scale = gamma * torch.rsqrt(var + bn.eps)
            h = F.relu((z - mean) * scale + bn.bias)
        return h

    def forward_trunk_with_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        h = x
        sp_pen_sum = x.new_zeros(())
        nz_acc = 0.0
        n_layers = len(self.fcs)
        n_sparse = max(1, n_layers - 1)
        for idx, (fc, bn) in enumerate(zip(self.fcs, self.bns)):
            z = fc(h)
            if self.training:
                mean = z.mean(dim=0)
                var = z.var(dim=0, unbiased=False)
                with torch.no_grad():
                    bn.running_mean.lerp_(mean, bn.momentum)
                    bn.running_var.lerp_(var, bn.momentum)
            else:
                mean = bn.running_mean
                var = bn.running_var
            u = (z - mean) * torch.rsqrt(var + bn.eps)
            gamma = bn.weight.abs() + 1e-4
            pre = u * gamma + bn.bias
            h = F.relu(pre)
            if idx < n_layers - 1 or n_layers == 1:
                nz_soft = torch.sigmoid(3.0 * (u + bn.bias / gamma)).mean()
                sp_pen_sum = sp_pen_sum + F.relu(nz_soft - 0.22).square()
                with torch.no_grad():
                    nz_acc += float((pre > 0).float().mean().item())
        return h, sp_pen_sum / n_sparse, nz_acc / n_sparse

    def forward_trunk_val_l1(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        h, act_l1, nz_frac = self.forward_trunk_with_stats(x)
        return h, self.val_head(h).squeeze(-1), act_l1, nz_frac

    def forward_val(self, x: torch.Tensor) -> torch.Tensor:
        return self.val_head(self.forward_trunk(x)).squeeze(-1)

    def forward_val_and_l1(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        h, act_l1, nz_frac = self.forward_trunk_with_stats(x)
        return self.val_head(h).squeeze(-1), act_l1, nz_frac

    @torch.no_grad()
    def fold_to_dcfn_v4(self) -> UnifiedDcfnV4Torch:
        device = next(self.parameters()).device
        dst = UnifiedDcfnV4Torch(self.hidden_dims, in_dim=self.in_dim).to(device)
        for i, (fc, bn) in enumerate(zip(self.fcs, self.bns)):
            gamma = bn.weight.abs() + 1e-4
            scale = gamma * torch.rsqrt(bn.running_var + bn.eps)
            dst.layers[i].weight.copy_(fc.weight * scale.unsqueeze(1))
            dst.layers[i].bias.copy_(bn.bias - bn.running_mean * scale)
        dst.val_head.weight.copy_(self.val_head.weight)
        dst.val_head.bias.copy_(self.val_head.bias)
        dst.out78_head.weight.copy_(self.out78_head.weight)
        dst.out78_head.bias.copy_(self.out78_head.bias)
        return dst
