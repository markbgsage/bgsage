# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""DCFN v6 (`RoutedDcfnV6Torch`): L2-Resident Macro-Specialist Hard-Routed Context-Factored
AVX-VNNI INT8 + FP16-Stem + Incremental BG80 Direct Cubeful Neural Network Architecture.

Matches `bgsage/cpp/include/bgbot/dcfn_v6_routed.h` (`UnifiedDcfnV6`, `.dcfn` version 6, `flags = 11`):
  1. Complete BG80 + Race14 + 20-Regime One-Hot Tactical Representation (`CONT_GLOB_DIM_V6 = 112`,
     `RACE_GLOB_DIM_V6 = 24`) with zero-copy GPU conversion `glob112_to_v5_glob101_gpu(glob112)`
     for live zero-leakage Stage 13 `v5` Teacher Ensemble distillation!
  2. Macro-Specialist Deterministic Routing (`n_cont_specs = 8` balanced contact macro-specialists
     + `n_race_specs = 2` Short/Long pure-race specialists = `10` specialists by default; also
     supports `n_cont_specs` in `{1, 8, 20}`).
  3. FP16 Sparse NNUE Stems + Per-Channel Symmetric INT8 VNNI Specialist Trunks (`ste_int8` / `ste_fp16`
     Straight-Through Estimator) + Multiplicative Context-Factored ReGLU Value (`G=48, E=32, Rh=48`),
     78-Way `1..32+` `CubefulOutcomes`, and 6-Class Masked Cubeless Heads.
"""
from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dcfn_v5_funnel_model import (
    CL_CLASSES_6,
    CTX_DIM_V5,
    DCFN_MAGIC,
    EMB_PAD_IDX,
    EMB_VOCAB_808,
    OUT_CLASSES_78,
    PHASE_DIM_V5,
    ROUTER_IN_V5,
    boards_i8_to_emb28_gpu,
)

DCFN_V6_VERSION = 6
CONT_GLOB_DIM_V6 = 112  # [flags3, geom4, bg80, onehot_regime20, pad5]
RACE_GLOB_DIM_V6 = 24   # [flags3, geom4, race6, race_extra8, pad3]
TILE_BMM = 128

_SPEC32_TO_H20  = [
    0, 0, 1, 1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 2, 13, 14, 15, 16, 17, 18, 19,
]
_H20_TO_MACRO16 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 13, 13, 14, 15, 15]
_H20_TO_MACRO12 = [0, 1, 2, 2, 1, 3, 4, 5, 6, 4, 7, 8, 8, 9, 9, 9, 9, 10, 11, 11]
_H20_TO_MACRO8  = [0, 1, 2, 2, 1, 1, 3, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 6, 7, 7]


def _map_h20_to_stem(h20: int, n_cont_stems: int) -> int:
    if n_cont_stems <= 1:
        return 0
    if n_cont_stems >= 20:
        return min(h20, n_cont_stems - 1)
    if n_cont_stems == 16:
        return _H20_TO_MACRO16[h20]
    if n_cont_stems == 12:
        return _H20_TO_MACRO12[h20]
    if n_cont_stems == 8:
        return _H20_TO_MACRO8[h20]
    return min((h20 * n_cont_stems) // 20, n_cont_stems - 1)


def build_cont_spec_to_stem_lut(n_cont_specs: int, n_cont_stems: int) -> list[int]:
    """Exact mirror of `UnifiedDcfnV6::cont_stem_for_spec` in `dcfn_v6_routed.h`."""
    if n_cont_stems <= 1:
        return [0] * n_cont_specs
    if n_cont_specs == 32:
        return [_map_h20_to_stem(_SPEC32_TO_H20[i], n_cont_stems) for i in range(32)]
    if n_cont_specs == 20:
        return [_map_h20_to_stem(i, n_cont_stems) for i in range(20)]
    if n_cont_stems == n_cont_specs:
        return list(range(n_cont_specs))
    return [min((i * n_cont_stems) // max(1, n_cont_specs), n_cont_stems - 1) for i in range(n_cont_specs)]


def build_race_spec_to_stem_lut(n_race_specs: int, n_race_stems: int) -> list[int]:
    """Exact mirror of `UnifiedDcfnV6::race_stem_for_spec` in `dcfn_v6_routed.h`."""
    if n_race_stems <= 1:
        return [0] * n_race_specs
    if n_race_stems == n_race_specs:
        return list(range(n_race_specs))
    return [min((i * n_race_stems) // max(1, n_race_specs), n_race_stems - 1) for i in range(n_race_specs)]


def glob112_to_v5_glob101_gpu(glob112: torch.Tensor) -> torch.Tensor:
    """Bit-exact 0-ULP GPU reconstruction of `DCFN v5` `glob101 [N, 101]` from `DCFN v6` `glob112 [N, 112]`:
      - Contact (`glob112[:, 0] < 0.5`): `glob101[:, 0:87] = glob112[:, 0:87]`, `glob101[:, 87:101] = 0`
      - Pure Race (`glob112[:, 0] > 0.5`): `glob101[:, 0:7] = glob112[:, 0:7]`, `glob101[:, 7:87] = 0`,
        `glob101[:, 87:101] = glob112[:, 7:21]`.
    """
    n = glob112.shape[0]
    g101 = torch.zeros((n, 101), dtype=glob112.dtype, device=glob112.device)
    g101[:, :7] = glob112[:, :7]
    is_race = (glob112[:, 0:1] > 0.5)
    g101[:, 7:87] = torch.where(is_race, torch.zeros_like(glob112[:, 7:87]), glob112[:, 7:87])
    g101[:, 87:101] = torch.where(is_race, glob112[:, 7:21], torch.zeros_like(glob112[:, 7:21]))
    return g101


def _q16(w: torch.Tensor, ste: bool) -> torch.Tensor:
    if not ste:
        return w
    w16 = w.to(torch.float16).to(w.dtype)
    if not torch.is_grad_enabled():
        return w16
    return w + (w16 - w).detach()


def _quantize_weight_i8_km(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 quantization on `[..., K, M]` weight tensor.
    Returns `(w_q_float [..., K, M] in [-127..127], scale_w [..., 1, M])`.
    """
    w_max = w.detach().abs().amax(dim=-2, keepdim=True).clamp(min=1e-8)
    sw = (w_max * (1.0 / 127.0)).to(torch.float32)
    inv_w = (127.0 / w_max).to(torch.float32)
    wq = torch.clamp(torch.round(w.detach().float() * inv_w), -127.0, 127.0)
    return wq, sw


def _linear_2d_int8(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, ste: bool) -> torch.Tensor:
    """2D `[N, K] @ [K, M] + [M]` with exact C++ VNNI INT8 QAT (`ste=True`) or FP32 (`ste=False`)."""
    if not ste:
        return x @ w + b
    wq, sw = _quantize_weight_i8_km(w)
    x_f = x.float()
    x_max = x_f.detach().abs().amax(dim=-1, keepdim=True)
    nz = x_max > 1e-12
    sx = torch.where(nz, x_max * (1.0 / 127.0), torch.zeros_like(x_max))
    inv_x = torch.where(nz, 127.0 / x_max.clamp(min=1e-12), torch.zeros_like(x_max))
    xq = torch.clamp(torch.round(x_f.detach() * inv_x), -127.0, 127.0)
    if not torch.is_grad_enabled():
        return (xq @ wq) * (sx * sw) + b
    x_ste = x_f + (xq * sx - x_f).detach()
    w_ste = w.float() + (wq * sw - w.float()).detach()
    return x_ste @ w_ste + b


def _bmm_3d_int8(
    x_t: torch.Tensor, w_all: torch.Tensor, b_all: torch.Tensor, t_sid: torch.Tensor, ste: bool
) -> torch.Tensor:
    """3D tiled `[M_tiles, T, K] @ [M_tiles, K, M] + [M_tiles, 1, M]` with exact C++ VNNI INT8 QAT."""
    if not ste:
        return torch.bmm(x_t, w_all[t_sid]) + b_all[t_sid].unsqueeze(1)
    wq_all, sw_all = _quantize_weight_i8_km(w_all)  # [K_sp, K, M], [K_sp, 1, M]
    x_f = x_t.float()
    x_max = x_f.detach().abs().amax(dim=-1, keepdim=True)  # [M_tiles, T, 1]
    nz = x_max > 1e-12
    sx = torch.where(nz, x_max * (1.0 / 127.0), torch.zeros_like(x_max))
    inv_x = torch.where(nz, 127.0 / x_max.clamp(min=1e-12), torch.zeros_like(x_max))
    xq = torch.clamp(torch.round(x_f.detach() * inv_x), -127.0, 127.0)
    if not torch.is_grad_enabled():
        acc = torch.bmm(xq, wq_all[t_sid])
        return acc * (sx * sw_all[t_sid]) + b_all[t_sid].unsqueeze(1)
    w_ste_all = w_all.float() + (wq_all * sw_all - w_all.float()).detach()
    x_ste = x_f + (xq * sx - x_f).detach()
    return torch.bmm(x_ste, w_ste_all[t_sid]) + b_all[t_sid].unsqueeze(1)


def _pack_sorted_tiles(
    x: torch.Tensor, sid: torch.Tensor, n_specs: int, tile_sz: int = TILE_BMM
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, d = x.shape
    dev = x.device
    m_tiles = (n // tile_sz) + n_specs
    perm = torch.argsort(sid)
    sid_s = sid[perm]
    x_s = x[perm]

    counts = torch.bincount(sid_s, minlength=n_specs)
    starts = counts.cumsum(0) - counts
    intra = torch.arange(n, device=dev, dtype=torch.long) - starts[sid_s]
    tiles_per_k = (counts + (tile_sz - 1)) // tile_sz
    tile_starts = tiles_per_k.cumsum(0) - tiles_per_k
    my_tile = tile_starts[sid_s] + (intra // tile_sz)
    flat_slot = my_tile * tile_sz + (intra % tile_sz)

    tile_sid = torch.zeros(m_tiles, dtype=torch.long, device=dev)
    tile_sid.scatter_(0, my_tile, sid_s)

    x_tiles = torch.zeros((m_tiles * tile_sz, d), dtype=x.dtype, device=dev)
    x_tiles.index_copy_(0, flat_slot, x_s)
    return x_tiles.view(m_tiles, tile_sz, d), tile_sid, perm, flat_slot


def _unpack_sorted_tiles(
    y_tiles: torch.Tensor, perm: torch.Tensor, flat_slot: torch.Tensor, n_orig: int
) -> torch.Tensor:
    d_out = y_tiles.shape[-1]
    y_sorted = y_tiles.reshape(-1, d_out).index_select(0, flat_slot)
    y_out = torch.empty((n_orig, d_out), dtype=y_tiles.dtype, device=y_tiles.device)
    y_out.index_copy_(0, perm, y_sorted)
    return y_out


class RoutedDcfnV6Torch(nn.Module):
    """Macro-Specialist Hard-Routed Context-Factored AVX-VNNI INT8 + BG80 DCFN v6 Engine."""

    def __init__(
        self,
        n_cont_specs: int = 20,
        n_race_specs: int = 2,
        cont_S: int = 160,
        cont_B: int = 96,
        cont_M: int = 128,
        cont_L: int = 2,
        race_S: int = 128,
        race_B: int = 64,
        race_M: int = 96,
        race_L: int = 2,
        gate_dim: int = 32,
        n_experts: int = 16,
        router_hidden: int = 32,
        n_cont_stems: int = 1,
        n_race_stems: int = 1,
        has_ctx_res2: bool = False,
    ):
        super().__init__()
        assert cont_S % 16 == 0 and cont_B % 16 == 0 and cont_M % 16 == 0
        assert race_S % 16 == 0 and race_B % 16 == 0 and race_M % 16 == 0
        assert gate_dim % 8 == 0 and gate_dim <= 48 and router_hidden % 16 == 0 and n_experts in (16, 32)
        assert 1 <= n_cont_stems <= n_cont_specs and 1 <= n_race_stems <= n_race_specs

        self.n_cont_specs = int(n_cont_specs)
        self.n_race_specs = int(n_race_specs)
        self.n_cont_stems = int(n_cont_stems)
        self.n_race_stems = int(n_race_stems)
        self.has_ctx_res2 = bool(has_ctx_res2)
        self.total_specs = self.n_cont_specs + self.n_race_specs
        self.cont_S = int(cont_S)
        self.cont_B = int(cont_B)
        self.cont_M = int(cont_M)
        self.cont_L = int(cont_L)
        self.race_S = int(race_S)
        self.race_B = int(race_B)
        self.race_M = int(race_M)
        self.race_L = int(race_L)
        self.G = int(gate_dim)
        self.n_experts = int(n_experts)
        self.Rh = int(router_hidden)
        self.raw_head_out = 2 * self.G + self.n_experts + CL_CLASSES_6  # [p_u(G), p_v(G), e_base(E), z_cl6(6)]
        self.padded_head_out = 2 * self.G + self.n_experts + 16         # multiple of 16 for C++ PackedLinearInt8!

        self.shared_mode: bool = False
        self.ste_fp16: bool = False  # Enables stem FP16 + trunk INT8 QAT
        self.ste_int8: bool = False
        self.drop_prob: float = 0.0

        self.register_buffer(
            "cont_spec_to_stem",
            torch.tensor(build_cont_spec_to_stem_lut(self.n_cont_specs, self.n_cont_stems), dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "race_spec_to_stem",
            torch.tensor(build_race_spec_to_stem_lut(self.n_race_specs, self.n_race_stems), dtype=torch.long),
            persistent=False,
        )

        # 1. Routed Multi-Stem Contact & Pure-Race Sparse FP16 NNUE Stems (`[K_stems, ...]`)
        self.cont_emb_w = nn.Parameter(torch.empty(self.n_cont_stems, EMB_VOCAB_808 + 1, 2 * self.cont_S))
        self.cont_glob_w = nn.Parameter(torch.empty(self.n_cont_stems, CONT_GLOB_DIM_V6, 2 * self.cont_S))
        self.cont_glob_b = nn.Parameter(torch.zeros(self.n_cont_stems, 2 * self.cont_S))

        self.race_emb_w = nn.Parameter(torch.empty(self.n_race_stems, EMB_VOCAB_808 + 1, 2 * self.race_S))
        self.race_glob_w = nn.Parameter(torch.empty(self.n_race_stems, RACE_GLOB_DIM_V6, 2 * self.race_S))
        self.race_glob_b = nn.Parameter(torch.zeros(self.n_race_stems, 2 * self.race_S))

        # 2. Contact Specialist Trunks [Kc, in, out] (INT8 VNNI)
        kc = self.n_cont_specs
        fc = self.cont_S + self.cont_B
        self.cont_proj_w = nn.Parameter(torch.empty(kc, self.cont_S, self.cont_B))
        self.cont_proj_b = nn.Parameter(torch.zeros(kc, self.cont_B))
        self.cont_up_w = nn.ParameterList(
            [nn.Parameter(torch.empty(kc, self.cont_B, 2 * self.cont_M)) for _ in range(self.cont_L)]
        )
        self.cont_up_b = nn.ParameterList(
            [nn.Parameter(torch.zeros(kc, 2 * self.cont_M)) for _ in range(self.cont_L)]
        )
        self.cont_dn_w = nn.ParameterList(
            [nn.Parameter(torch.empty(kc, self.cont_M, self.cont_B)) for _ in range(self.cont_L)]
        )
        self.cont_dn_b = nn.ParameterList(
            [nn.Parameter(torch.zeros(kc, self.cont_B)) for _ in range(self.cont_L)]
        )
        self.cont_head_w = nn.Parameter(torch.empty(kc, fc, self.raw_head_out))
        self.cont_head_b = nn.Parameter(torch.zeros(kc, self.raw_head_out))

        # 3. Pure-Race Specialist Trunks [Kr, in, out] (INT8 VNNI)
        kr = self.n_race_specs
        fr = self.race_S + self.race_B
        self.race_proj_w = nn.Parameter(torch.empty(kr, self.race_S, self.race_B))
        self.race_proj_b = nn.Parameter(torch.zeros(kr, self.race_B))
        self.race_up_w = nn.ParameterList(
            [nn.Parameter(torch.empty(kr, self.race_B, 2 * self.race_M)) for _ in range(self.race_L)]
        )
        self.race_up_b = nn.ParameterList(
            [nn.Parameter(torch.zeros(kr, 2 * self.race_M)) for _ in range(self.race_L)]
        )
        self.race_dn_w = nn.ParameterList(
            [nn.Parameter(torch.empty(kr, self.race_M, self.race_B)) for _ in range(self.race_L)]
        )
        self.race_dn_b = nn.ParameterList(
            [nn.Parameter(torch.zeros(kr, self.race_B)) for _ in range(self.race_L)]
        )
        self.race_head_w = nn.Parameter(torch.empty(kr, fr, self.raw_head_out))
        self.race_head_b = nn.Parameter(torch.zeros(kr, self.raw_head_out))

        # 4. Per-Specialist Context-Factored ReGLU Value & 78-Way Outcome Heads [K_tot, ...]
        kt = self.total_specs
        gec_dim = self.G + self.n_experts + CL_CLASSES_6
        self.U_ctx_uv = nn.Parameter(torch.empty(kt, CTX_DIM_V5, 2 * self.G))
        self.b_ctx_uv = nn.Parameter(torch.zeros(kt, 2 * self.G))
        if self.has_ctx_res2:
            self.W_g2 = nn.Parameter(torch.empty(kt, self.G, 2 * self.G))
            self.U_ctx_uv2 = nn.Parameter(torch.empty(kt, CTX_DIM_V5, 2 * self.G))
            self.b_ctx_uv2 = nn.Parameter(torch.zeros(kt, 2 * self.G))
        else:
            self.register_parameter("W_g2", None)
            self.register_parameter("U_ctx_uv2", None)
            self.register_parameter("b_ctx_uv2", None)
        self.W_egate = nn.Parameter(torch.empty(kt, self.G, self.n_experts))
        self.W_r1 = nn.Parameter(torch.empty(kt, ROUTER_IN_V5, self.Rh))
        self.b_r1 = nn.Parameter(torch.zeros(kt, self.Rh))
        self.W_r2 = nn.Parameter(torch.empty(kt, self.Rh, self.n_experts))
        self.b_r2 = nn.Parameter(torch.zeros(kt, self.n_experts))

        self.W_out78_gec = nn.Parameter(torch.empty(kt, gec_dim, OUT_CLASSES_78))
        self.W_out78_ctx = nn.Parameter(torch.empty(kt, CTX_DIM_V5, OUT_CLASSES_78))
        self.b_out78 = nn.Parameter(torch.zeros(kt, OUT_CLASSES_78))

        self.reset_parameters()

    @property
    def _use_q(self) -> bool:
        return bool(self.ste_fp16 or self.ste_int8)

    @torch.no_grad()
    def zero_pad_rows(self) -> None:
        self.cont_emb_w.data[:, EMB_PAD_IDX, :].zero_()
        self.race_emb_w.data[:, EMB_PAD_IDX, :].zero_()

    @torch.no_grad()
    def reset_parameters(self, seed: int = 20270601) -> None:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)

        ce0 = torch.empty((EMB_VOCAB_808 + 1, 2 * self.cont_S), dtype=torch.float32)
        nn.init.normal_(ce0, mean=0.0, std=0.04, generator=g)
        ce0[EMB_PAD_IDX].zero_()
        self.cont_emb_w.copy_(ce0.unsqueeze(0).expand(self.n_cont_stems, -1, -1).clone())

        cg0 = torch.empty((2 * self.cont_S, CONT_GLOB_DIM_V6), dtype=torch.float32)
        nn.init.kaiming_normal_(cg0, nonlinearity="relu", generator=g)
        self.cont_glob_w.copy_(cg0.t().unsqueeze(0).expand(self.n_cont_stems, -1, -1).clone())
        self.cont_glob_b.zero_()
        self.cont_glob_b[:, : self.cont_S].fill_(0.05)

        re0 = torch.empty((EMB_VOCAB_808 + 1, 2 * self.race_S), dtype=torch.float32)
        nn.init.normal_(re0, mean=0.0, std=0.04, generator=g)
        re0[EMB_PAD_IDX].zero_()
        self.race_emb_w.copy_(re0.unsqueeze(0).expand(self.n_race_stems, -1, -1).clone())

        rg0 = torch.empty((2 * self.race_S, RACE_GLOB_DIM_V6), dtype=torch.float32)
        nn.init.kaiming_normal_(rg0, nonlinearity="relu", generator=g)
        self.race_glob_w.copy_(rg0.t().unsqueeze(0).expand(self.n_race_stems, -1, -1).clone())
        self.race_glob_b.zero_()
        self.race_glob_b[:, : self.race_S].fill_(0.05)

        def init_group(proj_w, proj_b, up_w_list, up_b_list, dn_w_list, dn_b_list, head_w, head_b, b_mid):
            k_cnt = proj_w.shape[0]
            w0 = torch.empty(proj_w.shape[1:], dtype=torch.float32)
            nn.init.xavier_normal_(w0, gain=0.8, generator=g)
            proj_w.copy_(w0.unsqueeze(0).expand(k_cnt, -1, -1).clone())
            proj_b.zero_()

            for up_w, up_b, dn_w, dn_b in zip(up_w_list, up_b_list, dn_w_list, dn_b_list):
                wu = torch.empty(up_w.shape[1:], dtype=torch.float32)
                nn.init.xavier_normal_(wu, gain=0.85, generator=g)
                up_w.copy_(wu.unsqueeze(0).expand(k_cnt, -1, -1).clone())
                up_b.zero_()
                up_b[:, :b_mid].fill_(0.06)

                wd = torch.randn(dn_w.shape[1:], generator=g) * 0.02
                dn_w.copy_(wd.unsqueeze(0).expand(k_cnt, -1, -1).clone())
                dn_b.zero_()

            wh = torch.empty(head_w.shape[1:], dtype=torch.float32)
            nn.init.xavier_normal_(wh, gain=0.35, generator=g)
            head_w.copy_(wh.unsqueeze(0).expand(k_cnt, -1, -1).clone())
            head_b.zero_()
            head_b[:, : self.G].fill_(0.05)

        init_group(
            self.cont_proj_w, self.cont_proj_b,
            self.cont_up_w, self.cont_up_b, self.cont_dn_w, self.cont_dn_b,
            self.cont_head_w, self.cont_head_b, self.cont_M,
        )
        init_group(
            self.race_proj_w, self.race_proj_b,
            self.race_up_w, self.race_up_b, self.race_dn_w, self.race_dn_b,
            self.race_head_w, self.race_head_b, self.race_M,
        )

        def init_shared_3d(param: nn.Parameter, gain: float):
            w = torch.empty(param.shape[1:], dtype=torch.float32)
            nn.init.xavier_uniform_(w, gain=gain, generator=g)
            param.copy_(w.unsqueeze(0).expand(param.shape[0], -1, -1).clone())

        init_shared_3d(self.U_ctx_uv, 0.45)
        self.b_ctx_uv.zero_()
        if self.has_ctx_res2:
            # u2 (cols 0..G-1) active from step 1, v2 (cols G..2G-1) zero-initialized ->
            # exact 0.000 discontinuity on warm-start + immediate non-zero gradient on step 1!
            wu2 = torch.empty((self.G, self.G), dtype=torch.float32)
            nn.init.xavier_uniform_(wu2, gain=0.25, generator=g)
            self.W_g2.zero_()
            self.W_g2[:, :, : self.G].copy_(wu2.unsqueeze(0).expand(self.total_specs, -1, -1))
            uc2 = torch.empty((CTX_DIM_V5, self.G), dtype=torch.float32)
            nn.init.xavier_uniform_(uc2, gain=0.30, generator=g)
            self.U_ctx_uv2.zero_()
            self.U_ctx_uv2[:, :, : self.G].copy_(uc2.unsqueeze(0).expand(self.total_specs, -1, -1))
            self.b_ctx_uv2.zero_()
            self.b_ctx_uv2[:, : self.G].fill_(0.05)
        init_shared_3d(self.W_egate, 0.25)
        init_shared_3d(self.W_r1, 0.60)
        self.b_r1.zero_()
        init_shared_3d(self.W_r2, 0.35)
        self.b_r2.zero_()
        init_shared_3d(self.W_out78_gec, 0.25)
        init_shared_3d(self.W_out78_ctx, 0.35)
        self.b_out78.zero_()

    @torch.no_grad()
    def clone_shared_to_specialists(self) -> None:
        if self.n_cont_stems > 1:
            self.cont_emb_w.data[1:].copy_(self.cont_emb_w.data[0:1].expand(self.n_cont_stems - 1, -1, -1))
            self.cont_glob_w.data[1:].copy_(self.cont_glob_w.data[0:1].expand(self.n_cont_stems - 1, -1, -1))
            self.cont_glob_b.data[1:].copy_(self.cont_glob_b.data[0:1].expand(self.n_cont_stems - 1, -1))
        if self.n_race_stems > 1:
            self.race_emb_w.data[1:].copy_(self.race_emb_w.data[0:1].expand(self.n_race_stems - 1, -1, -1))
            self.race_glob_w.data[1:].copy_(self.race_glob_w.data[0:1].expand(self.n_race_stems - 1, -1, -1))
            self.race_glob_b.data[1:].copy_(self.race_glob_b.data[0:1].expand(self.n_race_stems - 1, -1))
        self.zero_pad_rows()

        kc = self.n_cont_specs
        kr = self.n_race_specs
        if kc > 1:
            self.cont_proj_w.data[1:].copy_(self.cont_proj_w.data[0:1].expand(kc - 1, -1, -1))
            self.cont_proj_b.data[1:].copy_(self.cont_proj_b.data[0:1].expand(kc - 1, -1))
            for l in range(self.cont_L):
                self.cont_up_w[l].data[1:].copy_(self.cont_up_w[l].data[0:1].expand(kc - 1, -1, -1))
                self.cont_up_b[l].data[1:].copy_(self.cont_up_b[l].data[0:1].expand(kc - 1, -1))
                self.cont_dn_w[l].data[1:].copy_(self.cont_dn_w[l].data[0:1].expand(kc - 1, -1, -1))
                self.cont_dn_b[l].data[1:].copy_(self.cont_dn_b[l].data[0:1].expand(kc - 1, -1))
            self.cont_head_w.data[1:].copy_(self.cont_head_w.data[0:1].expand(kc - 1, -1, -1))
            self.cont_head_b.data[1:].copy_(self.cont_head_b.data[0:1].expand(kc - 1, -1))

        if kr > 1:
            self.race_proj_w.data[1:].copy_(self.race_proj_w.data[0:1].expand(kr - 1, -1, -1))
            self.race_proj_b.data[1:].copy_(self.race_proj_b.data[0:1].expand(kr - 1, -1))
            for l in range(self.race_L):
                self.race_up_w[l].data[1:].copy_(self.race_up_w[l].data[0:1].expand(kr - 1, -1, -1))
                self.race_up_b[l].data[1:].copy_(self.race_up_b[l].data[0:1].expand(kr - 1, -1))
                self.race_dn_w[l].data[1:].copy_(self.race_dn_w[l].data[0:1].expand(kr - 1, -1, -1))
                self.race_dn_b[l].data[1:].copy_(self.race_dn_b[l].data[0:1].expand(kr - 1, -1))
            self.race_head_w.data[1:].copy_(self.race_head_w.data[0:1].expand(kr - 1, -1, -1))
            self.race_head_b.data[1:].copy_(self.race_head_b.data[0:1].expand(kr - 1, -1))

        head_params = [
            self.U_ctx_uv, self.b_ctx_uv, self.W_egate,
            self.W_r1, self.b_r1, self.W_r2, self.b_r2,
            self.W_out78_gec, self.W_out78_ctx, self.b_out78,
        ]
        if self.has_ctx_res2:
            head_params.extend([self.W_g2, self.U_ctx_uv2, self.b_ctx_uv2])
        for p in head_params:
            if kc > 1:
                p.data[1:kc].copy_(p.data[0:1].expand(kc - 1, *([-1] * (p.ndim - 1))))
            if kr > 1:
                p.data[kc + 1 : kc + kr].copy_(p.data[kc : kc + 1].expand(kr - 1, *([-1] * (p.ndim - 1))))

    @torch.no_grad()
    def load_from_legacy_phase_a(self, sd: dict[str, torch.Tensor]) -> None:
        """Warm-starts a Multi-Stem / Expanded-Specialist `RoutedDcfnV6Torch` from either:
          - a single-stem Phase-A `.pt` checkpoint, OR
          - a trained 12-stem 20-contact-specialist `.pt` checkpoint -> 16-stem 32-contact-specialist (+ ctx_res2)
        with exact `0.000` discontinuity!"""
        if "cont_emb_w" in sd:
            new_sd = dict(sd)
            old_kcs = int(new_sd["cont_emb_w"].shape[0])
            old_krs = int(new_sd["race_emb_w"].shape[0])
            old_kc = int(new_sd["cont_proj_w"].shape[0])
            old_kr = int(new_sd["race_proj_w"].shape[0])

            # 1. Expand contact stems (`1 -> K` or `12 -> 16`)
            if old_kcs != self.n_cont_stems:
                if old_kcs == 1:
                    src_cs = [0] * self.n_cont_stems
                elif old_kcs == 12 and self.n_cont_stems == 16:
                    # Exact parent macro12 stem for each macro16 stem (`0..12 -> h20`, `13 -> bg`, `14 -> cont`, `15 -> snake`)
                    rep_h20 = list(range(13)) + [13, 17, 18]
                    src_cs = [_H20_TO_MACRO12[h] for h in rep_h20]
                else:
                    raise ValueError(f"Unsupported contact stem warm-start: {old_kcs} -> {self.n_cont_stems}")
                idx_cs = torch.tensor(src_cs, dtype=torch.long, device=new_sd["cont_emb_w"].device)
                for k in ("cont_emb_w", "cont_glob_w", "cont_glob_b"):
                    new_sd[k] = new_sd[k].index_select(0, idx_cs).clone()

            # 2. Expand race stems (`1 -> K`)
            if old_krs != self.n_race_stems:
                if old_krs == 1:
                    for k in ("race_emb_w", "race_glob_w", "race_glob_b"):
                        new_sd[k] = new_sd[k].expand(self.n_race_stems, *([-1] * (new_sd[k].ndim - 1))).clone()
                else:
                    raise ValueError(f"Unsupported race stem warm-start: {old_krs} -> {self.n_race_stems}")

            # 3. Expand contact specialists (`20 -> 32` race-lead split)
            if old_kc != self.n_cont_specs:
                if old_kc == 20 and self.n_cont_specs == 32:
                    src_kc = list(_SPEC32_TO_H20)
                else:
                    raise ValueError(f"Unsupported contact specialist warm-start: {old_kc} -> {self.n_cont_specs}")
                idx_kc = torch.tensor(src_kc, dtype=torch.long, device=new_sd["cont_proj_w"].device)
                for k in list(new_sd.keys()):
                    if k.startswith(("cont_proj_", "cont_up_", "cont_dn_", "cont_head_")):
                        new_sd[k] = new_sd[k].index_select(0, idx_kc).clone()
                src_kt = src_kc + [old_kc + r for r in range(old_kr)]
                idx_kt = torch.tensor(src_kt, dtype=torch.long, device=new_sd["U_ctx_uv"].device)
                for k in (
                    "U_ctx_uv", "b_ctx_uv", "W_g2", "U_ctx_uv2", "b_ctx_uv2", "W_egate",
                    "W_r1", "b_r1", "W_r2", "b_r2",
                    "W_out78_gec", "W_out78_ctx", "b_out78",
                ):
                    if k in new_sd:
                        new_sd[k] = new_sd[k].index_select(0, idx_kt).clone()

            # 4. Preserve zero-init ctx_res2 weights if upgrading from a v6 checkpoint without ctx_res2
            if self.has_ctx_res2 and "W_g2" not in new_sd:
                new_sd["W_g2"] = self.W_g2.detach().clone()
                new_sd["U_ctx_uv2"] = self.U_ctx_uv2.detach().clone()
                new_sd["b_ctx_uv2"] = self.b_ctx_uv2.detach().clone()
            elif not self.has_ctx_res2:
                for k in ("W_g2", "U_ctx_uv2", "b_ctx_uv2"):
                    new_sd.pop(k, None)

            self.load_state_dict(new_sd, strict=True)
            self.zero_pad_rows()
            return

        mapped = {k: v for k, v in sd.items() if k not in {
            "cont_emb.weight", "cont_glob.weight", "cont_glob.bias",
            "race_emb.weight", "race_glob.weight", "race_glob.bias",
        }}
        mapped["cont_emb_w"] = sd["cont_emb.weight"].unsqueeze(0).expand(self.n_cont_stems, -1, -1).clone()
        mapped["cont_glob_w"] = sd["cont_glob.weight"].t().unsqueeze(0).expand(self.n_cont_stems, -1, -1).clone()
        mapped["cont_glob_b"] = sd["cont_glob.bias"].unsqueeze(0).expand(self.n_cont_stems, -1).clone()
        mapped["race_emb_w"] = sd["race_emb.weight"].unsqueeze(0).expand(self.n_race_stems, -1, -1).clone()
        mapped["race_glob_w"] = sd["race_glob.weight"].t().unsqueeze(0).expand(self.n_race_stems, -1, -1).clone()
        mapped["race_glob_b"] = sd["race_glob.bias"].unsqueeze(0).expand(self.n_race_stems, -1).clone()
        self.load_state_dict(mapped, strict=True)
        self.zero_pad_rows()

    def eval_group_stem(
        self,
        emb28: torch.Tensor,
        glob_x: torch.Tensor,
        local_sid: torch.Tensor,
        is_race_group: bool,
    ) -> torch.Tensor:
        ste = self._use_q
        if not is_race_group:
            emb_w = _q16(self.cont_emb_w, ste)
            glob_w = _q16(self.cont_glob_w, ste)
            glob_b = self.cont_glob_b
            n_stems = self.n_cont_stems
            lut = self.cont_spec_to_stem
            s_dim = self.cont_S
        else:
            emb_w = _q16(self.race_emb_w, ste)
            glob_w = _q16(self.race_glob_w, ste)
            glob_b = self.race_glob_b
            n_stems = self.n_race_stems
            lut = self.race_spec_to_stem
            s_dim = self.race_S

        if self.shared_mode or n_stems == 1:
            z = F.embedding_bag(emb28, emb_w[0], mode="sum", padding_idx=EMB_PAD_IDX) + (glob_x @ glob_w[0] + glob_b[0])
        else:
            stem_id = lut[local_sid]
            flat_emb = emb28 + stem_id.unsqueeze(1) * (EMB_VOCAB_808 + 1)
            z_emb = F.embedding_bag(flat_emb, emb_w.reshape(-1, 2 * s_dim), mode="sum")
            g_t, t_sid, perm, flat_slot = _pack_sorted_tiles(glob_x, stem_id, n_stems, TILE_BMM)
            zg_t = torch.bmm(g_t, glob_w[t_sid]) + glob_b[t_sid].unsqueeze(1)
            z = z_emb + _unpack_sorted_tiles(zg_t, perm, flat_slot, glob_x.shape[0])

        u, v = z.chunk(2, dim=-1)
        h0 = F.relu(u) * v
        if self.training and self.drop_prob > 0.0:
            h0 = F.dropout(h0, p=self.drop_prob, training=True)
        return h0

    def _effective_regimes(self, regime_id: torch.Tensor) -> torch.Tensor:
        if not self.shared_mode:
            return regime_id.to(torch.long)
        return torch.where(
            regime_id < self.n_cont_specs,
            torch.zeros_like(regime_id, dtype=torch.long),
            torch.full_like(regime_id, self.n_cont_specs, dtype=torch.long),
        )

    def _run_group_trunks(
        self,
        h0: torch.Tensor,
        local_sid: torch.Tensor,
        n_specs: int,
        proj_w: torch.Tensor,
        proj_b: torch.Tensor,
        up_w_list: nn.ParameterList,
        up_b_list: nn.ParameterList,
        dn_w_list: nn.ParameterList,
        dn_b_list: nn.ParameterList,
        head_w: torch.Tensor,
        head_b: torch.Tensor,
    ) -> torch.Tensor:
        if h0.shape[0] == 0:
            return h0.new_empty((0, self.raw_head_out))

        ste = self._use_q

        if self.shared_mode or n_specs == 1:
            b = _linear_2d_int8(h0, proj_w[0], proj_b[0], ste)
            for uw, ub, dw, db in zip(up_w_list, up_b_list, dn_w_list, dn_b_list):
                zb = _linear_2d_int8(b, uw[0], ub[0], ste)
                u, v = zb.chunk(2, dim=-1)
                gb = F.relu(u) * v
                if self.training and self.drop_prob > 0.0:
                    gb = F.dropout(gb, p=self.drop_prob, training=True)
                b = b + _linear_2d_int8(gb, dw[0], db[0], ste)
            feat = torch.cat([h0, b], dim=-1)
            return _linear_2d_int8(feat, head_w[0], head_b[0], ste)

        h0_t, t_sid, perm, flat_slot = _pack_sorted_tiles(h0, local_sid, n_specs, TILE_BMM)
        b_t = _bmm_3d_int8(h0_t, proj_w, proj_b, t_sid, ste)
        for uw, ub, dw, db in zip(up_w_list, up_b_list, dn_w_list, dn_b_list):
            zb = _bmm_3d_int8(b_t, uw, ub, t_sid, ste)
            u, v = zb.chunk(2, dim=-1)
            gb = F.relu(u) * v
            if self.training and self.drop_prob > 0.0:
                gb = F.dropout(gb, p=self.drop_prob, training=True)
            b_t = b_t + _bmm_3d_int8(gb, dw, db, t_sid, ste)
        feat_t = torch.cat([h0_t, b_t], dim=-1)
        head_t = _bmm_3d_int8(feat_t, head_w, head_b, t_sid, ste)
        return _unpack_sorted_tiles(head_t, perm, flat_slot, h0.shape[0])

    def encode_board_summary(
        self, emb28: torch.Tensor, glob112: torch.Tensor, regime_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluates the routed board trunk ONCE per unique board!
        `glob112` is `[N, 112]` produced by `bgbot_cpp.encode_dcfn_v6_boards_batch`.
        Returns `(head_raw [N, 2*G + E + 6], phase16 [N, 16], eff_reg [N])`.
        """
        n = emb28.shape[0]
        eff_reg = self._effective_regimes(regime_id)
        is_race = regime_id >= self.n_cont_specs
        ste = self._use_q

        phase16 = glob112[:, :PHASE_DIM_V5]
        head_raw = glob112.new_empty((n, self.raw_head_out))

        # Contact boards (`regime_id < Kc`)
        c_idx = torch.nonzero(~is_race, as_tuple=False).squeeze(1)
        if c_idx.numel() > 0:
            c_emb = emb28.index_select(0, c_idx)
            c_g112 = glob112.index_select(0, c_idx)
            c_lsid = eff_reg.index_select(0, c_idx)
            h0_c = self.eval_group_stem(c_emb, c_g112, c_lsid, is_race_group=False)
            c_head = self._run_group_trunks(
                h0_c,
                c_lsid,
                self.n_cont_specs,
                self.cont_proj_w,
                self.cont_proj_b,
                self.cont_up_w,
                self.cont_up_b,
                self.cont_dn_w,
                self.cont_dn_b,
                self.cont_head_w,
                self.cont_head_b,
            )
            head_raw.index_copy_(0, c_idx, c_head)

        # Pure-Race / Bearoff boards (`regime_id >= Kc`)
        r_idx = torch.nonzero(is_race, as_tuple=False).squeeze(1)
        if r_idx.numel() > 0:
            r_emb = emb28.index_select(0, r_idx)
            r_g24 = glob112.index_select(0, r_idx)[:, :RACE_GLOB_DIM_V6]
            r_lsid = eff_reg.index_select(0, r_idx) - self.n_cont_specs
            h0_r = self.eval_group_stem(r_emb, r_g24, r_lsid, is_race_group=True)
            r_head = self._run_group_trunks(
                h0_r,
                r_lsid,
                self.n_race_specs,
                self.race_proj_w,
                self.race_proj_b,
                self.race_up_w,
                self.race_up_b,
                self.race_dn_w,
                self.race_dn_b,
                self.race_head_w,
                self.race_head_b,
            )
            head_raw.index_copy_(0, r_idx, r_head)

        return head_raw, phase16, eff_reg

    def readout_ctx_from_summary(
        self,
        head_raw: torch.Tensor,
        phase16: torch.Tensor,
        eff_reg: torch.Tensor,
        ctx23: torch.Tensor,
        need_out78: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n = head_raw.shape[0]
        if n == 0:
            return head_raw.new_empty((0,)), (head_raw.new_empty((0, OUT_CLASSES_78)) if need_out78 else None)

        packed_in = torch.cat([head_raw, phase16, ctx23], dim=-1)
        p_t, t_sid, perm, flat_slot = _pack_sorted_tiles(packed_in, eff_reg, self.total_specs, TILE_BMM)

        g_dim = self.G
        g2 = 2 * g_dim
        e_dim = self.n_experts
        h_end = self.raw_head_out
        ph_end = h_end + PHASE_DIM_V5

        pu = p_t[:, :, :g_dim]
        pv = p_t[:, :, g_dim:g2]
        e_base = p_t[:, :, g2 : g2 + e_dim]
        z_cl6 = p_t[:, :, g2 + e_dim : h_end]
        ph_t = p_t[:, :, h_end:ph_end]
        cx_t = p_t[:, :, ph_end:]

        c_uv = torch.bmm(cx_t, self.U_ctx_uv[t_sid]) + self.b_ctx_uv[t_sid].unsqueeze(1)
        cu, cv = c_uv.chunk(2, dim=-1)
        g_act = F.relu(pu + cu) * (pv + cv)
        if self.has_ctx_res2:
            z2 = (
                torch.bmm(g_act, self.W_g2[t_sid])
                + torch.bmm(cx_t, self.U_ctx_uv2[t_sid])
                + self.b_ctx_uv2[t_sid].unsqueeze(1)
            )
            u2, v2 = z2.chunk(2, dim=-1)
            g_act = g_act + F.relu(u2) * v2

        e_scores = e_base + torch.bmm(g_act, self.W_egate[t_sid])

        r_in = torch.cat([ph_t, cx_t], dim=-1)
        rh = F.relu(torch.bmm(r_in, self.W_r1[t_sid]) + self.b_r1[t_sid].unsqueeze(1))
        r_log = torch.bmm(rh, self.W_r2[t_sid]) + self.b_r2[t_sid].unsqueeze(1)
        alpha = F.softmax(r_log, dim=-1)
        raw_t = (alpha * e_scores).sum(dim=-1, keepdim=True)

        if not need_out78:
            raw_val = _unpack_sorted_tiles(raw_t, perm, flat_slot, n).squeeze(1)
            return raw_val, None

        gec = torch.cat([g_act, e_scores, z_cl6], dim=-1)
        w_gec = _q16(self.W_out78_gec, self._use_q)
        out_t = (
            torch.bmm(gec, w_gec[t_sid])
            + torch.bmm(cx_t, self.W_out78_ctx[t_sid])
            + self.b_out78[t_sid].unsqueeze(1)
        )
        both = _unpack_sorted_tiles(torch.cat([raw_t, out_t], dim=-1), perm, flat_slot, n)
        return both[:, 0], both[:, 1:]

    def cubeless_logits_from_summary(self, head_raw: torch.Tensor) -> torch.Tensor:
        e_end = 2 * self.G + self.n_experts
        return head_raw[:, e_end : e_end + CL_CLASSES_6]

    def forward_val(
        self, emb28: torch.Tensor, glob112: torch.Tensor, regime_id: torch.Tensor, ctx23: torch.Tensor
    ) -> torch.Tensor:
        head_raw, phase16, eff_reg = self.encode_board_summary(emb28, glob112, regime_id)
        raw_val, _ = self.readout_ctx_from_summary(head_raw, phase16, eff_reg, ctx23, need_out78=False)
        return raw_val

    @torch.no_grad()
    def export_dcfn_v6(self, out_path: str | Path) -> Path:
        """Atomically exports `.dcfn` v6 (`flags = 11`: FP16 stems + INT8 VNNI trunks + FP32 routers)."""
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")

        # bit0 = has_outcomes78, bit1 = has_cubeless6, bit3 = int8_vnni_trunks, bit4 = has_ctx_res2
        # bits 16..23 = n_cont_stems (0 -> 1), bits 24..31 = n_race_stems (0 -> 1)
        flags = 11 | (16 if self.has_ctx_res2 else 0)
        if self.n_cont_stems > 1 or self.n_race_stems > 1:
            flags |= ((self.n_cont_stems & 0xFF) << 16) | ((self.n_race_stems & 0xFF) << 24)
        hdr = struct.pack(
            "<16I",
            DCFN_MAGIC,
            DCFN_V6_VERSION,
            flags,
            self.n_cont_specs,
            self.n_race_specs,
            self.cont_S,
            self.cont_B,
            self.cont_M,
            self.cont_L,
            self.race_S,
            self.race_B,
            self.race_M,
            self.race_L,
            self.G,
            self.n_experts,
            self.Rh,
        )
        assert len(hdr) == 64
        chunks: list[bytes] = [hdr]

        def add_f16(t: torch.Tensor, expected_shape: tuple[int, ...]):
            arr = t.detach().cpu().to(torch.float16).contiguous().numpy()
            assert arr.shape == expected_shape, f"Shape mismatch: {arr.shape} != {expected_shape}"
            chunks.append(arr.tobytes())

        def add_f32(t: torch.Tensor, expected_shape: tuple[int, ...]):
            arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
            assert arr.shape == expected_shape, f"Shape mismatch: {arr.shape} != {expected_shape}"
            chunks.append(arr.tobytes())

        def add_i8_linear(w: torch.Tensor, b: torch.Tensor, k_in: int, m_out: int):
            assert w.shape == (k_in, m_out) and b.shape == (m_out,), f"Bad linear shapes: {w.shape}, {b.shape}"
            wq, sw = _quantize_weight_i8_km(w.detach().cpu().float())
            wi8_np = wq.to(torch.int8).contiguous().numpy()
            sw_np = sw.squeeze(0).to(torch.float32).contiguous().numpy()
            b_np = b.detach().cpu().to(torch.float32).contiguous().numpy()
            assert wi8_np.shape == (k_in, m_out) and sw_np.shape == (m_out,) and b_np.shape == (m_out,)
            chunks.append(wi8_np.tobytes())
            chunks.append(sw_np.tobytes())
            chunks.append(b_np.tobytes())

        # 1. Contact stems & Race stems (FP16)
        for s in range(self.n_cont_stems):
            eff_s = 0 if self.shared_mode else s
            add_f16(self.cont_emb_w[eff_s, :EMB_VOCAB_808], (EMB_VOCAB_808, 2 * self.cont_S))
            add_f16(self.cont_glob_w[eff_s], (CONT_GLOB_DIM_V6, 2 * self.cont_S))
            add_f32(self.cont_glob_b[eff_s], (2 * self.cont_S,))

        for s in range(self.n_race_stems):
            eff_s = 0 if self.shared_mode else s
            add_f16(self.race_emb_w[eff_s, :EMB_VOCAB_808], (EMB_VOCAB_808, 2 * self.race_S))
            add_f16(self.race_glob_w[eff_s], (RACE_GLOB_DIM_V6, 2 * self.race_S))
            add_f32(self.race_glob_b[eff_s], (2 * self.race_S,))

        # 2. All specialists (0..Kc-1 contact, Kc..Kc+Kr-1 race)
        gec_dim = self.G + self.n_experts + CL_CLASSES_6
        pad_cols = self.padded_head_out - self.raw_head_out
        for k in range(self.total_specs):
            is_r = k >= self.n_cont_specs
            eff_k = (self.n_cont_specs if is_r else 0) if self.shared_mode else k
            if not is_r:
                loc_k = 0 if self.shared_mode else k
                s_d, b_d, m_d, l_cnt = self.cont_S, self.cont_B, self.cont_M, self.cont_L
                pw, pb = self.cont_proj_w[loc_k], self.cont_proj_b[loc_k]
                uw_l, ub_l = self.cont_up_w, self.cont_up_b
                dw_l, db_l = self.cont_dn_w, self.cont_dn_b
                hw, hb = self.cont_head_w[loc_k], self.cont_head_b[loc_k]
            else:
                loc_k = 0 if self.shared_mode else (k - self.n_cont_specs)
                s_d, b_d, m_d, l_cnt = self.race_S, self.race_B, self.race_M, self.race_L
                pw, pb = self.race_proj_w[loc_k], self.race_proj_b[loc_k]
                uw_l, ub_l = self.race_up_w, self.race_up_b
                dw_l, db_l = self.race_dn_w, self.race_dn_b
                hw, hb = self.race_head_w[loc_k], self.race_head_b[loc_k]

            add_i8_linear(pw, pb, s_d, b_d)
            for l in range(l_cnt):
                add_i8_linear(uw_l[l][loc_k], ub_l[l][loc_k], b_d, 2 * m_d)
                add_i8_linear(dw_l[l][loc_k], db_l[l][loc_k], m_d, b_d)

            hw_pad = F.pad(hw, (0, pad_cols), value=0.0)
            hb_pad = F.pad(hb, (0, pad_cols), value=0.0)
            add_i8_linear(hw_pad, hb_pad, s_d + b_d, self.padded_head_out)

            add_f32(self.U_ctx_uv[eff_k], (CTX_DIM_V5, 2 * self.G))
            add_f32(self.b_ctx_uv[eff_k], (2 * self.G,))
            if self.has_ctx_res2:
                add_f32(self.W_g2[eff_k], (self.G, 2 * self.G))
                add_f32(self.U_ctx_uv2[eff_k], (CTX_DIM_V5, 2 * self.G))
                add_f32(self.b_ctx_uv2[eff_k], (2 * self.G,))
            add_f32(self.W_egate[eff_k], (self.G, self.n_experts))
            add_f32(self.W_r1[eff_k], (ROUTER_IN_V5, self.Rh))
            add_f32(self.b_r1[eff_k], (self.Rh,))
            add_f32(self.W_r2[eff_k], (self.Rh, self.n_experts))
            add_f32(self.b_r2[eff_k], (self.n_experts,))

            add_f16(self.W_out78_gec[eff_k], (gec_dim, OUT_CLASSES_78))
            add_f32(self.W_out78_ctx[eff_k], (CTX_DIM_V5, OUT_CLASSES_78))
            add_f32(self.b_out78[eff_k], (OUT_CLASSES_78,))

        tmp.write_bytes(b"".join(chunks))
        tmp.replace(p)
        return p
