# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Warm-started DCFN v6.3 6-Role Deep Backgame Specialist Trainer & Hot-Grafter.

Key First-Principles Design (Zero Slowdown, Zero Out-of-Distribution Hallucination):
  1. Byte-identical freeze of all standard contact stems (0..13), race stems (0..1),
     normal+2anchor contact specialists (0..28), and pure-race specialists (35..36) from v6.2!
  2. Exact 82M-board warm-start of the 6 role-split deep stems (14..19, S=160, glob_dim=144)
     and 6 INT8 VNNI deep specialists (29..34, B=96, M=128, L=2) directly from v6.2's
     stem 14/15 and specs 29/30/31 (with zero-initialized deep_extra32 weights W_glob[112:144]).
     -> At step 0, matches v6.2 bit-for-bit on ALL 15 backgame suites AND runs at identical speed!
  3. Unpinned CRN Cross-Boundary Calibration against Frozen v6.2:
     - Candidates staying in specs 29..34 are evaluated by our trainable 6 deep specialists.
     - Candidates exiting to specs 0..28 or pure race 35..36 keep their exact frozen v6.2
       prediction, so every (stay, exit) CRN pair directly eliminates the inter-specialist
       boundary offset WITHOUT forcing garbage broken-prime moves into deep specialists!
  4. Non-top-K Foil Move Guard + Decoupled Anchor-L2 toward v6.2:
     - Preserves 82M-board knowledge on all bad/foil legal moves (zero hallucination!).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
WT_BGSAGE = EXP_DIR.parent.parent
WORKTREE_ROOT = EXP_DIR.parents[2]
DEEP_CORPUS_DIR = Path(r"D:\BGBotData\cubeful_deep_bg_corpus")
MAIN_DATA = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage\data")
LOCAL_DATA = WT_BGSAGE / "data"

sys.path[:0] = [
    str(WT_BGSAGE / "build_worktree"),
    str(WT_BGSAGE / "build"),
    str(WT_BGSAGE / "python"),
    str(WT_BGSAGE / "scripts"),
    str(EXP_DIR),
    str(WORKTREE_ROOT),
]
if os.name == "nt":
    cuda_x64 = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64")
    if cuda_x64.is_dir():
        os.add_dll_directory(str(cuda_x64))
    os.add_dll_directory(str(WT_BGSAGE / "build_worktree"))

import bgbot_cpp
from common_utils import (
    ARTIFACTS_DIR,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
)
from dcfn_v5_funnel_model import EMB_PAD_IDX, boards_i8_to_emb28_gpu
from dcfn_v6_routed_model import (
    CL_CLASSES_6,
    CONT_GLOB_DIM_V6,
    CTX_DIM_V5,
    DCFN_MAGIC,
    DCFN_V6_VERSION,
    EMB_VOCAB_808,
    OUT_CLASSES_78,
    PHASE_DIM_V5,
    RACE_GLOB_DIM_V6,
    ROUTER_IN_V5,
    _bmm_3d_int8,
    _q16,
    _quantize_weight_i8_km,
)
from fit_cubeless_head_v4 import probs5_roller_to_excl6_roller

DEEP_GLOB_DIM_V63 = 144
N_DEEP_SPECS = 6


# ---------------------------------------------------------------------------
# Binary v6.2 slicer, warm-start unpacker, & v6.3 hot-grafter
# ---------------------------------------------------------------------------
def _stem_bytes(s_dim: int, g_dim: int) -> int:
    return (EMB_VOCAB_808 * 2 * s_dim + g_dim * 2 * s_dim) * 2 + (2 * s_dim) * 4


def _i8_lin_bytes(k_in: int, m_out: int) -> int:
    return k_in * m_out + m_out * 8


def _spec_bytes(s_dim: int, b_dim: int, m_dim: int, l_cnt: int, g_dim: int, e_dim: int, rh_dim: int, has_ctx_res2: bool) -> int:
    head_out = 2 * g_dim + e_dim + 16
    tot = _i8_lin_bytes(s_dim, b_dim)
    tot += l_cnt * (_i8_lin_bytes(b_dim, 2 * m_dim) + _i8_lin_bytes(m_dim, b_dim))
    tot += _i8_lin_bytes(s_dim + b_dim, head_out)
    tot += (CTX_DIM_V5 * 2 * g_dim + 2 * g_dim) * 4
    if has_ctx_res2:
        tot += (g_dim * 2 * g_dim + CTX_DIM_V5 * 2 * g_dim + 2 * g_dim) * 4
    tot += (g_dim * e_dim + ROUTER_IN_V5 * rh_dim + rh_dim + rh_dim * e_dim + e_dim) * 4
    gec_dim = g_dim + e_dim + CL_CLASSES_6
    tot += (gec_dim * OUT_CLASSES_78) * 2 + (CTX_DIM_V5 * OUT_CLASSES_78 + OUT_CLASSES_78) * 4
    return tot


def parse_v62_base_sections(v62_path: Path) -> dict:
    raw = v62_path.read_bytes()
    hdr_vals = struct.unpack("<16I", raw[:64])
    (
        magic, ver, flags, n_cs, n_rs,
        cont_S, cont_B, cont_M, cont_L,
        race_S, race_B, race_M, race_L,
        G, E, Rh,
    ) = hdr_vals
    assert magic == DCFN_MAGIC and ver == DCFN_V6_VERSION
    assert (flags & 32) == 0, f"Base file {v62_path} is already v6.3; pass v6.2 backup!"
    assert n_cs == 32 and n_rs == 2
    n_c_stems = (flags >> 16) & 0xFF
    n_r_stems = (flags >> 24) & 0xFF
    assert n_c_stems == 16 and n_r_stems == 2
    has_ctx_res2 = (flags & 16) != 0

    cur = 64
    c_stem_sz = _stem_bytes(cont_S, CONT_GLOB_DIM_V6)
    cont_stems_0_13 = raw[cur : cur + 14 * c_stem_sz]
    cur += n_c_stems * c_stem_sz

    r_stem_sz = _stem_bytes(race_S, RACE_GLOB_DIM_V6)
    race_stems_all = raw[cur : cur + n_r_stems * r_stem_sz]
    cur += n_r_stems * r_stem_sz

    c_spec_sz = _spec_bytes(cont_S, cont_B, cont_M, cont_L, G, E, Rh, has_ctx_res2)
    cont_specs_0_28 = raw[cur : cur + 29 * c_spec_sz]
    cur += n_cs * c_spec_sz

    r_spec_sz = _spec_bytes(race_S, race_B, race_M, race_L, G, E, Rh, has_ctx_res2)
    race_specs_all = raw[cur : cur + n_rs * r_spec_sz]
    cur += n_rs * r_spec_sz

    assert cur == len(raw), f"Binary parse mismatch: cur={cur} != len={len(raw)}"
    return {
        "hdr_vals": hdr_vals,
        "cont_stems_0_13": cont_stems_0_13,
        "race_stems_all": race_stems_all,
        "cont_specs_0_28": cont_specs_0_28,
        "race_specs_all": race_specs_all,
        "cont_S": cont_S, "cont_B": cont_B, "cont_M": cont_M, "cont_L": cont_L,
        "G": G, "E": E, "Rh": Rh, "has_ctx_res2": has_ctx_res2,
    }


class DeepBg6GroupTorch(nn.Module):
    def __init__(
        self,
        deep_S: int = 160,
        deep_B: int = 96,
        deep_M: int = 128,
        deep_L: int = 2,
        gate_dim: int = 32,
        n_experts: int = 16,
        router_hidden: int = 32,
    ):
        super().__init__()
        self.K = N_DEEP_SPECS
        self.S = deep_S
        self.B = deep_B
        self.M = deep_M
        self.L = deep_L
        self.F_dim = deep_S + deep_B
        self.G = gate_dim
        self.E = n_experts
        self.Rh = router_hidden
        self.raw_head_out = 2 * gate_dim + n_experts + CL_CLASSES_6
        self.padded_head_out = 2 * gate_dim + n_experts + 16
        self.ste_fp16 = True
        self.ste_int8 = True

        self.emb_w = nn.Parameter(torch.zeros(self.K, EMB_VOCAB_808 + 1, 2 * deep_S))
        self.glob_w = nn.Parameter(torch.zeros(self.K, DEEP_GLOB_DIM_V63, 2 * deep_S))
        self.glob_b = nn.Parameter(torch.zeros(self.K, 2 * deep_S))

        self.proj_w = nn.Parameter(torch.zeros(self.K, deep_S, deep_B))
        self.proj_b = nn.Parameter(torch.zeros(self.K, deep_B))
        self.up_w = nn.ParameterList([nn.Parameter(torch.zeros(self.K, deep_B, 2 * deep_M)) for _ in range(deep_L)])
        self.up_b = nn.ParameterList([nn.Parameter(torch.zeros(self.K, 2 * deep_M)) for _ in range(deep_L)])
        self.dn_w = nn.ParameterList([nn.Parameter(torch.zeros(self.K, deep_M, deep_B)) for _ in range(deep_L)])
        self.dn_b = nn.ParameterList([nn.Parameter(torch.zeros(self.K, deep_B)) for _ in range(deep_L)])
        self.head_w = nn.Parameter(torch.zeros(self.K, self.F_dim, self.raw_head_out))
        self.head_b = nn.Parameter(torch.zeros(self.K, self.raw_head_out))

        self.U_ctx_uv = nn.Parameter(torch.zeros(self.K, CTX_DIM_V5, 2 * gate_dim))
        self.b_ctx_uv = nn.Parameter(torch.zeros(self.K, 2 * gate_dim))
        self.W_egate = nn.Parameter(torch.zeros(self.K, gate_dim, n_experts))
        self.W_r1 = nn.Parameter(torch.zeros(self.K, ROUTER_IN_V5, router_hidden))
        self.b_r1 = nn.Parameter(torch.zeros(self.K, router_hidden))
        self.W_r2 = nn.Parameter(torch.zeros(self.K, router_hidden, n_experts))
        self.b_r2 = nn.Parameter(torch.zeros(self.K, n_experts))

        gec_dim = gate_dim + n_experts + CL_CLASSES_6
        self.W_out78_gec = nn.Parameter(torch.zeros(self.K, gec_dim, OUT_CLASSES_78))
        self.W_out78_ctx = nn.Parameter(torch.zeros(self.K, CTX_DIM_V5, OUT_CLASSES_78))
        self.b_out78 = nn.Parameter(torch.zeros(self.K, OUT_CLASSES_78))

    def warmstart_from_v62(self, v62_file: Path) -> None:
        buf = v62_file.read_bytes()
        hdr = struct.unpack("<16I", buf[:64])
        _, _, flags, _ncs, _nrs, cont_S, cont_B, cont_M, cont_L, race_S, _, _, _, G, E, Rh = hdr
        assert cont_S == self.S and cont_B == self.B and cont_M == self.M and cont_L == self.L
        assert G == self.G and E == self.E and Rh == self.Rh
        has_ctx_res2 = (flags & 16) != 0
        c_stem_sz = _stem_bytes(cont_S, CONT_GLOB_DIM_V6)
        r_stem_sz = _stem_bytes(race_S, RACE_GLOB_DIM_V6)
        c_spec_sz = _spec_bytes(cont_S, cont_B, cont_M, cont_L, G, E, Rh, has_ctx_res2)

        def read_stem(off: int):
            p = off
            ec = EMB_VOCAB_808 * 2 * cont_S
            ea = np.frombuffer(buf, dtype=np.float16, count=ec, offset=p).reshape(EMB_VOCAB_808, 2 * cont_S).astype(np.float32)
            p += ec * 2
            gc = CONT_GLOB_DIM_V6 * 2 * cont_S
            ga = np.frombuffer(buf, dtype=np.float16, count=gc, offset=p).reshape(CONT_GLOB_DIM_V6, 2 * cont_S).astype(np.float32)
            p += gc * 2
            ba = np.frombuffer(buf, dtype=np.float32, count=2 * cont_S, offset=p).copy()
            return ea, ga, ba

        def read_i8(p: int, k_in: int, m_out: int):
            wi8 = np.frombuffer(buf, dtype=np.int8, count=k_in * m_out, offset=p).reshape(k_in, m_out).astype(np.float32)
            p += k_in * m_out
            sw = np.frombuffer(buf, dtype=np.float32, count=m_out, offset=p).copy()
            p += m_out * 4
            b = np.frombuffer(buf, dtype=np.float32, count=m_out, offset=p).copy()
            p += m_out * 4
            return wi8 * sw[None, :], b, p

        def read_spec(off: int):
            p = off
            d = {}
            d["proj_w"], d["proj_b"], p = read_i8(p, cont_S, cont_B)
            d["up_w"], d["up_b"], d["dn_w"], d["dn_b"] = [], [], [], []
            for _ in range(cont_L):
                uw, ub, p = read_i8(p, cont_B, 2 * cont_M)
                dw, db, p = read_i8(p, cont_M, cont_B)
                d["up_w"].append(uw); d["up_b"].append(ub); d["dn_w"].append(dw); d["dn_b"].append(db)
            hw_pad, hb_pad, p = read_i8(p, cont_S + cont_B, self.padded_head_out)
            d["head_w"] = hw_pad[:, : self.raw_head_out].copy()
            d["head_b"] = hb_pad[: self.raw_head_out].copy()

            def rf32(sh):
                nonlocal p
                c = int(np.prod(sh))
                a = np.frombuffer(buf, dtype=np.float32, count=c, offset=p).reshape(sh).copy()
                p += c * 4
                return a

            def rf16(sh):
                nonlocal p
                c = int(np.prod(sh))
                a = np.frombuffer(buf, dtype=np.float16, count=c, offset=p).reshape(sh).astype(np.float32)
                p += c * 2
                return a

            d["U_ctx_uv"] = rf32((CTX_DIM_V5, 2 * G))
            d["b_ctx_uv"] = rf32((2 * G,))
            d["W_egate"] = rf32((G, E))
            d["W_r1"] = rf32((ROUTER_IN_V5, Rh))
            d["b_r1"] = rf32((Rh,))
            d["W_r2"] = rf32((Rh, E))
            d["b_r2"] = rf32((E,))
            gec_dim = G + E + CL_CLASSES_6
            d["W_out78_gec"] = rf16((gec_dim, OUT_CLASSES_78))
            d["W_out78_ctx"] = rf32((CTX_DIM_V5, OUT_CLASSES_78))
            d["b_out78"] = rf32((OUT_CLASSES_78,))
            assert p - off == c_spec_sz
            return d

        s14 = read_stem(64 + 14 * c_stem_sz)
        s15 = read_stem(64 + 15 * c_stem_sz)
        sp_off = 64 + 16 * c_stem_sz + 2 * r_stem_sz
        sp29 = read_spec(sp_off + 29 * c_spec_sz)
        sp30 = read_spec(sp_off + 30 * c_spec_sz)
        sp31 = read_spec(sp_off + 31 * c_spec_sz)

        stems = [s14, s14, s15, s15, s15, s15]
        specs = [sp29, sp29, sp30, sp30, sp31, sp31]
        with torch.no_grad():
            for k in range(self.K):
                ea, ga, ba = stems[k]
                self.emb_w[k, :EMB_VOCAB_808].copy_(torch.from_numpy(ea))
                self.emb_w[k, EMB_VOCAB_808].zero_()
                self.glob_w[k, :CONT_GLOB_DIM_V6].copy_(torch.from_numpy(ga))
                self.glob_w[k, CONT_GLOB_DIM_V6:].zero_()
                self.glob_b[k].copy_(torch.from_numpy(ba))
                sp = specs[k]
                self.proj_w[k].copy_(torch.from_numpy(sp["proj_w"]))
                self.proj_b[k].copy_(torch.from_numpy(sp["proj_b"]))
                for l in range(self.L):
                    self.up_w[l][k].copy_(torch.from_numpy(sp["up_w"][l]))
                    self.up_b[l][k].copy_(torch.from_numpy(sp["up_b"][l]))
                    self.dn_w[l][k].copy_(torch.from_numpy(sp["dn_w"][l]))
                    self.dn_b[l][k].copy_(torch.from_numpy(sp["dn_b"][l]))
                self.head_w[k].copy_(torch.from_numpy(sp["head_w"]))
                self.head_b[k].copy_(torch.from_numpy(sp["head_b"]))
                self.U_ctx_uv[k].copy_(torch.from_numpy(sp["U_ctx_uv"]))
                self.b_ctx_uv[k].copy_(torch.from_numpy(sp["b_ctx_uv"]))
                self.W_egate[k].copy_(torch.from_numpy(sp["W_egate"]))
                self.W_r1[k].copy_(torch.from_numpy(sp["W_r1"]))
                self.b_r1[k].copy_(torch.from_numpy(sp["b_r1"]))
                self.W_r2[k].copy_(torch.from_numpy(sp["W_r2"]))
                self.b_r2[k].copy_(torch.from_numpy(sp["b_r2"]))
                self.W_out78_gec[k].copy_(torch.from_numpy(sp["W_out78_gec"]))
                self.W_out78_ctx[k].copy_(torch.from_numpy(sp["W_out78_ctx"]))
                self.b_out78[k].copy_(torch.from_numpy(sp["b_out78"]))

    def forward_board_head(self, emb28: torch.Tensor, glob144: torch.Tensor, loc_spec: torch.Tensor) -> torch.Tensor:
        n = emb28.shape[0]
        device = emb28.device
        out = torch.empty((n, self.raw_head_out), dtype=torch.float32, device=device)
        q16, qi8 = self.ste_fp16, self.ste_int8
        z_sid = torch.zeros(1, dtype=torch.long, device=device)

        for k in range(self.K):
            mask = (loc_spec == k)
            if not mask.any():
                continue
            idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
            eb = emb28[idx]
            gb = glob144[idx]
            ew = _q16(self.emb_w[k], q16)
            gw = _q16(self.glob_w[k], q16)
            z0 = F.embedding(eb, ew, padding_idx=EMB_PAD_IDX).sum(dim=1) + gb @ gw + self.glob_b[k]
            u0, v0 = z0.chunk(2, dim=-1)
            h0_3 = (F.relu(u0) * v0).unsqueeze(0)
            b = _bmm_3d_int8(h0_3, self.proj_w[k : k + 1], self.proj_b[k : k + 1], z_sid, qi8)
            for l in range(self.L):
                zb = _bmm_3d_int8(b, self.up_w[l][k : k + 1], self.up_b[l][k : k + 1], z_sid, qi8)
                ub, vb = zb.chunk(2, dim=-1)
                b = b + _bmm_3d_int8(F.relu(ub) * vb, self.dn_w[l][k : k + 1], self.dn_b[l][k : k + 1], z_sid, qi8)
            feat = torch.cat([h0_3, b], dim=-1)
            out[idx] = _bmm_3d_int8(feat, self.head_w[k : k + 1], self.head_b[k : k + 1], z_sid, qi8).squeeze(0)
        return out

    def eval_ctx_from_head(
        self,
        head: torch.Tensor,
        phase16: torch.Tensor,
        ctx23: torch.Tensor,
        loc_spec: torch.Tensor,
        need_out78: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        n = head.shape[0]
        device = head.device
        raw_v = torch.empty(n, dtype=torch.float32, device=device)
        z_cl6 = head[:, 2 * self.G + self.E : 2 * self.G + self.E + CL_CLASSES_6]
        out78 = torch.empty((n, OUT_CLASSES_78), dtype=torch.float32, device=device) if need_out78 else None
        q16 = self.ste_fp16

        for k in range(self.K):
            mask = (loc_spec == k)
            if not mask.any():
                continue
            idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
            hk, ck, pk = head[idx], ctx23[idx], phase16[idx]
            p_u = hk[:, : self.G]
            p_v = hk[:, self.G : 2 * self.G]
            e_base = hk[:, 2 * self.G : 2 * self.G + self.E]
            c_uv = ck @ self.U_ctx_uv[k] + self.b_ctx_uv[k]
            g = F.relu(p_u + c_uv[:, : self.G]) * (p_v + c_uv[:, self.G :])
            e_sc = e_base + g @ self.W_egate[k]
            r_in = torch.cat([pk, ck], dim=-1)
            alpha = F.softmax(F.relu(r_in @ self.W_r1[k] + self.b_r1[k]) @ self.W_r2[k] + self.b_r2[k], dim=-1)
            raw_v[idx] = (alpha * e_sc).sum(dim=-1)
            if need_out78 and out78 is not None:
                gec = torch.cat([g, e_sc, z_cl6[idx]], dim=-1)
                out78[idx] = gec @ _q16(self.W_out78_gec[k], q16) + ck @ self.W_out78_ctx[k] + self.b_out78[k]
        return raw_v, z_cl6, out78

    def export_grafted_v63(self, v62_base_path: Path, out_path: Path) -> Path:
        base = parse_v62_base_sections(v62_base_path)
        (
            magic, ver, _flags_old, _ncs, n_rs,
            cont_S, cont_B, cont_M, cont_L,
            race_S, race_B, race_M, race_L,
            G, E, Rh,
        ) = base["hdr_vals"]
        flags = 11 | 32 | ((20 & 0xFF) << 16) | ((2 & 0xFF) << 24)
        hdr = struct.pack(
            "<16I", magic, ver, flags, 35, n_rs,
            cont_S, cont_B, cont_M, cont_L,
            race_S, race_B, race_M, race_L,
            G, E, Rh,
        )
        deep_hdr = struct.pack("<4I", self.S, self.B, self.M, self.L)
        chunks: list[bytes] = [hdr, deep_hdr]

        def add_f16(t: torch.Tensor, shape: tuple[int, ...]):
            arr = t.detach().cpu().to(torch.float16).contiguous().numpy()
            assert arr.shape == shape
            chunks.append(arr.tobytes())

        def add_f32(t: torch.Tensor, shape: tuple[int, ...]):
            arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
            assert arr.shape == shape
            chunks.append(arr.tobytes())

        def add_i8(w: torch.Tensor, b: torch.Tensor, k_in: int, m_out: int):
            wq, sw = _quantize_weight_i8_km(w.detach().cpu().float())
            chunks.append(wq.to(torch.int8).contiguous().numpy().tobytes())
            chunks.append(sw.squeeze(0).to(torch.float32).contiguous().numpy().tobytes())
            chunks.append(b.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())

        chunks.append(base["cont_stems_0_13"])
        for k in range(self.K):
            add_f16(self.emb_w[k, :EMB_VOCAB_808], (EMB_VOCAB_808, 2 * self.S))
            add_f16(self.glob_w[k], (DEEP_GLOB_DIM_V63, 2 * self.S))
            add_f32(self.glob_b[k], (2 * self.S,))

        chunks.append(base["race_stems_all"])
        chunks.append(base["cont_specs_0_28"])

        pad_cols = self.padded_head_out - self.raw_head_out
        gec_dim = self.G + self.E + CL_CLASSES_6
        for k in range(self.K):
            add_i8(self.proj_w[k], self.proj_b[k], self.S, self.B)
            for l in range(self.L):
                add_i8(self.up_w[l][k], self.up_b[l][k], self.B, 2 * self.M)
                add_i8(self.dn_w[l][k], self.dn_b[l][k], self.M, self.B)
            add_i8(F.pad(self.head_w[k], (0, pad_cols)), F.pad(self.head_b[k], (0, pad_cols)), self.F_dim, self.padded_head_out)
            add_f32(self.U_ctx_uv[k], (CTX_DIM_V5, 2 * self.G))
            add_f32(self.b_ctx_uv[k], (2 * self.G,))
            add_f32(self.W_egate[k], (self.G, self.E))
            add_f32(self.W_r1[k], (ROUTER_IN_V5, self.Rh))
            add_f32(self.b_r1[k], (self.Rh,))
            add_f32(self.W_r2[k], (self.Rh, self.E))
            add_f32(self.b_r2[k], (self.E,))
            add_f16(self.W_out78_gec[k], (gec_dim, OUT_CLASSES_78))
            add_f32(self.W_out78_ctx[k], (CTX_DIM_V5, OUT_CLASSES_78))
            add_f32(self.b_out78[k], (OUT_CLASSES_78,))

        chunks.append(base["race_specs_all"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_bytes(b"".join(chunks))
        tmp.replace(out_path)
        return out_path


# ---------------------------------------------------------------------------
# Context & Frozen v6.2 Precomputation Helpers
# ---------------------------------------------------------------------------
def encode_ctx23_batch_np(
    ctx_i16: np.ndarray,
    boards_i8: np.ndarray | None = None,
    can_double_override: int | None = None,
) -> np.ndarray:
    n = len(ctx_i16)
    c = np.ascontiguousarray(ctx_i16, dtype=np.int16)
    if can_double_override is not None:
        can_d = np.full(n, int(can_double_override), dtype=np.uint8)
    else:
        is_m = (c[:, 2] > 0) | (c[:, 3] > 0)
        can_d = (c[:, 1] != 2) & ((c[:, 5] == 0) | (c[:, 0] < c[:, 5]))
        can_d = (can_d & ((~is_m) | (((c[:, 4] & 1) == 0) & (c[:, 2] > c[:, 0])))).astype(np.uint8)
    b = np.zeros((n, 26), dtype=np.int8) if boards_i8 is None else np.ascontiguousarray(boards_i8, dtype=np.int8)
    x320, _, _ = bgbot_cpp.encode_dcfn_v4_batch(b, c, can_d, False, 24, 320)
    return np.ascontiguousarray(x320[:, 297:320], dtype=np.float32)


def make_taken_ctx_and_target(ctx_i16: np.ndarray, dt_eq: np.ndarray, is_beaver: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(ctx_i16)
    tk_ctx = ctx_i16.copy()
    tk_ctx[:, 0] = np.minimum(64, tk_ctx[:, 0] * 2)
    tk_ctx[:, 1] = 2
    tk_y = np.empty(n, dtype=np.float32)
    for i in range(n):
        cv, _ow, a1, a2, fl, _cap = [int(x) for x in ctx_i16[i]]
        if a1 == 0 and a2 == 0:
            tk_y[i] = dt_eq[i] / (4.0 if is_beaver[i] else 2.0)
        else:
            craw = bool(fl & 1)
            mwc = float(bgbot_cpp.eq2mwc(float(dt_eq[i]), a1, a2, cv, craw))
            tk_y[i] = float(bgbot_cpp.mwc2eq(mwc, a1, a2, 2 * cv, craw))
    return tk_ctx, tk_y


def flip_ctx_i16(ctx_i16: np.ndarray) -> np.ndarray:
    out = ctx_i16.copy()
    ow = ctx_i16[:, 1]
    out[:, 1] = np.where(ow == 1, 2, np.where(ow == 2, 1, 0)).astype(np.int16)
    a1, a2 = ctx_i16[:, 2].copy(), ctx_i16[:, 3].copy()
    out[:, 2], out[:, 3] = a2, a1
    return out


def eval_v62_opp_opt_batch(eng_v62, opp_boards_i8: np.ndarray, opp_ctx_i16: np.ndarray) -> np.ndarray:
    """Fast C++ evaluation of frozen v6.2 opponent-optimal cubeful equity for a list of (opp_b, opp_ctx)."""
    n = len(opp_boards_i8)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    owners = ("centered", "player", "opponent")
    reqs = []
    for i in range(n):
        cv, ow, a1, a2, fl, cap = [int(x) for x in opp_ctx_i16[i]]
        is_m = (a1 > 0) or (a2 > 0)
        reqs.append(dict(
            board=opp_boards_i8[i].tolist(),
            cube_value=cv,
            cube_owner=owners[ow],
            away1=a1,
            away2=a2,
            is_crawford=bool(fl & 1),
            jacoby=(False if is_m else bool(fl & 2)),
            beaver=(False if is_m else bool(fl & 4)),
            max_cube_value=cap,
        ))
    # Evaluate in parallel chunks via batch_evaluate_cube
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, 4096):
        chunk = reqs[s : s + 4096]
        res = eng_v62.batch_cube_action(chunk, 1, 16, False)
        for j, cd in enumerate(res):
            out[s + j] = float(cd.optimal_equity)
    return out


def load_5184_dead_anchors(rng: np.random.Generator, max_rows: int = 150_000) -> dict:
    """Load strictly zero-leakage 5,184-path cubeless rollouts (SE < 0.015) as ultra-clean board-eval anchors."""
    forb_v = build_all_benchmarks_forbidden_void26()
    files = [
        ("s11-bg-snake-broad-rollout", 45000),
        ("s11-bg-snake-s11r2-rollout", 25000),
        ("s11-bg-containment-general-rollout", 55000),
        ("s11-bg-containment-rollout", 30000),
        ("s11-bg-massive-s11v2-rollout", 45000),
        ("s11-bg-massive-nbhd-s11v2-rollout", 45000),
    ]
    bs, ps = [], []
    for fn, cap in files:
        fp = (MAIN_DATA / fn) if (MAIN_DATA / fn).is_file() else (LOCAL_DATA / fn)
        if not fp.is_file():
            continue
        lb, lp = [], []
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 31:
                    continue
                lb.append([int(x) for x in parts[:26]])
                lp.append([float(x) for x in parts[26:31]])
        if not lb:
            continue
        ba = np.array(lb, dtype=np.int8)
        pa = np.array(lp, dtype=np.float32)
        if len(ba) > cap:
            idx = rng.choice(len(ba), size=cap, replace=False)
            ba, pa = ba[idx], pa[idx]
        bs.append(ba); ps.append(pa)

    B = np.concatenate(bs, axis=0)
    P = np.concatenate(ps, axis=0)
    Bf = flip_boards_np(B)
    Pf = np.empty_like(P)
    Pf[:, 0] = 1.0 - P[:, 0]
    Pf[:, 1], Pf[:, 2], Pf[:, 3], Pf[:, 4] = P[:, 3], P[:, 4], P[:, 1], P[:, 2]
    B = np.concatenate([B, Bf], axis=0)
    P = np.concatenate([P, Pf], axis=0)
    clean = is_clean_both_orientations(B, forb_v)
    B, P = B[clean], P[clean]
    g144, sp = bgbot_cpp.encode_dcfn_v63_boards_batch(B, None, 24)
    keep = (sp >= 29) & (sp < 35)
    B, P, g144, sp = B[keep], P[keep], g144[keep], sp[keep]
    if len(B) > max_rows:
        sel = rng.choice(len(B), size=max_rows, replace=False)
        B, P, g144, sp = B[sel], P[sel], g144[sel], sp[sel]
    n = len(B)
    ctx = np.zeros((n, 6), dtype=np.int16)
    h = n // 2
    ctx[:h] = [64, 0, 0, 0, 0, 64]  # dead-cube unlimited (Jacoby OFF -> exact cubeless eq!)
    ctx[h:] = [1, 0, 1, 1, 0, 0]    # 1a-1a DMP match (exact 2*W - 1!)
    eq = np.empty(n, dtype=np.float32)
    eq[:h] = (2.0 * P[:h, 0] - 1.0 + P[:h, 1] - P[:h, 3] + P[:h, 2] - P[:h, 4]).astype(np.float32)
    eq[h:] = (2.0 * P[h:, 0] - 1.0).astype(np.float32)
    ctx23 = encode_ctx23_batch_np(ctx, B, can_double_override=0)
    cl6 = probs5_roller_to_excl6_roller(P)
    return dict(boards=B, g144=g144, loc=(sp - 29).astype(np.int64), ctx23=ctx23, eq=eq, cl6=cl6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v62-base", type=Path, default=ARTIFACTS_DIR / "sl_s13_cubeful_v62_backup.dcfn")
    parser.add_argument("--out-dcfn", type=Path, default=WT_BGSAGE / "models" / "sl_s13_cubeful.dcfn")
    parser.add_argument("--epochs-fp32", type=int, default=14)
    parser.add_argument("--epochs-qat", type=int, default=12)
    parser.add_argument("--epochs-phasec", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2.2e-4)
    parser.add_argument("--anchor-l2", type=float, default=2.0e-3)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(20261212)
    np.random.seed(20261212)
    rng = np.random.default_rng(20261212)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Warm-Started DCFN v6.3 Deep-BG Trainer on {device} ===", flush=True)

    base_info = parse_v62_base_sections(args.v62_base)
    eng_v62 = bgbot_cpp.DirectCubefulEngine(str(args.v62_base))

    # 1. Load AWS VR cubeful rollout datasets
    print("\n[1/5] Loading AWS VR cubeful rollouts & computing frozen-v6.2 boundary/foil anchors ...", flush=True)
    cube_npz = np.load(DEEP_CORPUS_DIR / "deep_bg_cube_ro.npz")
    chk_npz = np.load(DEEP_CORPUS_DIR / "deep_bg_checker_crn_ro.npz")

    c_boards = cube_npz["boards"]
    c_probs5 = cube_npz["probs5"]
    c_ctx = cube_npz["ctx"]
    c_nd_eq = cube_npz["nd_eq"]
    c_nd_se = cube_npz["nd_se"]
    c_nd_out78 = cube_npz["nd_out78"]
    c_has_dt = cube_npz["has_dt"]
    c_dt_eq = cube_npz["dt_eq"]
    c_is_bev = cube_npz["is_beaver"]

    c_g144, c_specs = bgbot_cpp.encode_dcfn_v63_boards_batch(c_boards, None, 24)
    c_keep = (c_specs >= 29) & (c_specs < 35) & np.isfinite(c_nd_eq)
    c_boards = c_boards[c_keep]
    c_probs5 = c_probs5[c_keep]
    c_ctx = c_ctx[c_keep]
    c_nd_eq = c_nd_eq[c_keep]
    c_nd_se = c_nd_se[c_keep]
    c_nd_out78 = c_nd_out78[c_keep]
    c_has_dt = c_has_dt[c_keep]
    c_dt_eq = c_dt_eq[c_keep]
    c_is_bev = c_is_bev[c_keep]
    c_g144 = c_g144[c_keep]
    c_loc = (c_specs[c_keep] - 29).astype(np.int64)
    c_nd_ctx23 = encode_ctx23_batch_np(c_ctx, c_boards, can_double_override=0)
    c_opt_ctx23 = encode_ctx23_batch_np(c_ctx, c_boards, can_double_override=1)
    c_opt_y = np.where(c_has_dt > 0, np.maximum(c_nd_eq, np.minimum(c_dt_eq, 1.0)), c_nd_eq).astype(np.float32)
    c_tk_ctx, c_tk_y = make_taken_ctx_and_target(c_ctx, np.where(c_has_dt > 0, c_dt_eq, 0.0), c_is_bev)
    c_tk_ctx23 = encode_ctx23_batch_np(c_tk_ctx, c_boards, can_double_override=0)
    print(f"  Cube VR rollouts: {len(c_boards):,} (counts={np.bincount(c_loc, minlength=6).tolist()}, has_dt={int(c_has_dt.sum()):,})", flush=True)

    anc = load_5184_dead_anchors(rng, max_rows=150_000)
    print(f"  5,184-path dead-cube/DMP anchors: {len(anc['boards']):,} (counts={np.bincount(anc['loc'], minlength=6).tolist()})", flush=True)

    n_c = len(c_boards)
    n_c_val = max(2500, n_c // 20)
    c_perm = rng.permutation(n_c)
    c_va_idx, c_tr_idx = c_perm[:n_c_val], c_perm[n_c_val:]

    # 2. Unpinned CRN checker turns: trainable deep candidates + frozen-v6.2 exited candidates!
    k_boards = chk_npz["boards"]
    k_dice = chk_npz["dice"]
    k_ctx = chk_npz["ctx"]
    k_off = chk_npz["turn_offsets"]
    k_cb = chk_npz["cand_boards"]
    k_ceq = chk_npz["cand_eq"]
    k_cse = chk_npz["cand_se"]

    n_turns_raw = len(k_boards)
    opp_k_ctx = flip_ctx_i16(k_ctx)
    cand_opp_ctx = np.empty((len(k_cb), 6), dtype=np.int16)
    for t in range(n_turns_raw):
        a, b = int(k_off[t]), int(k_off[t + 1])
        if b > a:
            cand_opp_ctx[a:b] = opp_k_ctx[t]

    cand_opp_b = flip_boards_np(k_cb)
    # UNPINNED encoding — 100% exact match to C++ unpinned eval_checker_1ply_v6!
    cand_g144, cand_spec = bgbot_cpp.encode_dcfn_v63_boards_batch(cand_opp_b, None, 24)
    cand_ctx23 = encode_ctx23_batch_np(cand_opp_ctx, cand_opp_b, can_double_override=None)
    cand_is_deep = (cand_spec >= 29) & (cand_spec < 35)

    # Precompute EXACT frozen v6.2 opponent-optimal equity for ALL candidates (~0.6s)!
    # Used BOTH for frozen exited candidates AND for v6.2-anchor on noisy/close CRN pairs!
    t_frz = time.perf_counter()
    cand_v62_opp_v = eval_v62_opp_opt_batch(eng_v62, cand_opp_b, cand_opp_ctx)
    exit_idx = np.nonzero(~cand_is_deep)[0]
    print(f"  CRN candidates: total={len(k_cb):,}, in-deep={int(cand_is_deep.sum()):,}, exited-frozen={len(exit_idx):,} (v6.2 precomputed in {time.perf_counter()-t_frz:.1f}s)", flush=True)

    # Keep turns with >=2 finite candidates and AT LEAST 1 trainable deep candidate!
    valid_turns = []
    for t in range(n_turns_raw):
        a, b = int(k_off[t]), int(k_off[t + 1])
        if b - a < 2:
            continue
        if np.all(np.isfinite(k_ceq[a:b])) and np.any(cand_is_deep[a:b]):
            valid_turns.append((t, a, b))

    # Build Foil / Garbage-Move Guard dataset (~70k non-CRN legal moves that land in specs 29..34, scored by frozen v6.2!)
    t_fl = time.perf_counter()
    foil_opp_b_l, foil_opp_c_l, foil_best_crn_l = [], [], []
    sample_turns_for_foil = rng.choice(len(valid_turns), size=min(18000, len(valid_turns)), replace=False)
    for vi in sample_turns_for_foil:
        t, a, b = valid_turns[int(vi)]
        crn_set = {tuple(k_cb[j].tolist()) for j in range(a, b)}
        best_crn_mv = float(np.max(k_ceq[a:b]))
        all_mvs = bgbot_cpp.possible_moves(k_boards[t].tolist(), int(k_dice[t, 0]), int(k_dice[t, 1]))
        others = [m for m in all_mvs if tuple(m) not in crn_set]
        if not others:
            continue
        pick_n = min(3, len(others))
        chosen_idx = rng.choice(len(others), size=pick_n, replace=False) if len(others) > pick_n else np.arange(len(others))
        oc = opp_k_ctx[t]
        for ci in chosen_idx:
            foil_opp_b_l.append(others[int(ci)])
            foil_opp_c_l.append(oc)
            foil_best_crn_l.append(best_crn_mv)

    foil_mv_b = np.array(foil_opp_b_l, dtype=np.int8)
    foil_opp_b = flip_boards_np(foil_mv_b)
    foil_opp_c = np.array(foil_opp_c_l, dtype=np.int16)
    foil_best_crn = np.array(foil_best_crn_l, dtype=np.float32)
    foil_g144, foil_spec = bgbot_cpp.encode_dcfn_v63_boards_batch(foil_opp_b, None, 24)
    f_keep = (foil_spec >= 29) & (foil_spec < 35)
    foil_opp_b = foil_opp_b[f_keep]
    foil_opp_c = foil_opp_c[f_keep]
    foil_best_crn = foil_best_crn[f_keep]
    foil_g144 = foil_g144[f_keep]
    foil_loc = (foil_spec[f_keep] - 29).astype(np.int64)
    foil_ctx23 = encode_ctx23_batch_np(foil_opp_c, foil_opp_b, can_double_override=None)
    foil_v62_opp_v = eval_v62_opp_opt_batch(eng_v62, foil_opp_b, foil_opp_c)
    print(f"  Foil-move guard pool: {len(foil_opp_b):,} in-deep non-CRN moves (built in {time.perf_counter()-t_fl:.1f}s)", flush=True)

    # Split CRN turns 95% train / 5% val
    max_k = 4
    n_vt = len(valid_turns)
    vt_perm = rng.permutation(n_vt)
    n_vt_val = max(1800, n_vt // 20)
    vt_va_ids = [valid_turns[i] for i in vt_perm[:n_vt_val]]
    vt_tr_ids = [valid_turns[i] for i in vt_perm[n_vt_val:]]

    def pack_turns(tlist):
        T = len(tlist)
        tb = np.zeros((T, max_k, 26), dtype=np.int8)
        tg = np.zeros((T, max_k, DEEP_GLOB_DIM_V63), dtype=np.float32)
        tc = np.zeros((T, max_k, CTX_DIM_V5), dtype=np.float32)
        ts = np.zeros((T, max_k), dtype=np.int64)
        ty = np.zeros((T, max_k), dtype=np.float32)      # opp eq = -cand_eq
        tse = np.full((T, max_k), 0.10, dtype=np.float32)
        tm = np.zeros((T, max_k), dtype=np.float32)      # valid candidate mask
        td = np.zeros((T, max_k), dtype=np.float32)      # 1 if in-deep (trainable), 0 if exited (frozen v6.2!)
        tf = np.zeros((T, max_k), dtype=np.float32)      # frozen v6.2 opp_v for ALL candidates!
        for i, (_t, a, b) in enumerate(tlist):
            m = min(max_k, b - a)
            tb[i, :m] = cand_opp_b[a : a + m]
            tg[i, :m] = cand_g144[a : a + m]
            tc[i, :m] = cand_ctx23[a : a + m]
            is_d = cand_is_deep[a : a + m]
            ts[i, :m] = np.where(is_d, cand_spec[a : a + m] - 29, 0).astype(np.int64)
            ty[i, :m] = (-k_ceq[a : a + m]).astype(np.float32)
            tse[i, :m] = np.clip(k_cse[a : a + m], 0.02, 0.35).astype(np.float32)
            tm[i, :m] = 1.0
            td[i, :m] = is_d.astype(np.float32)
            tf[i, :m] = cand_v62_opp_v[a : a + m]
        return dict(b=tb, g=tg, c=tc, s=ts, y=ty, se=tse, m=tm, d=td, f=tf)

    trn_turns = pack_turns(vt_tr_ids)
    val_turns = pack_turns(vt_va_ids)
    print(f"  CRN turns: train={len(vt_tr_ids):,}, val={len(vt_va_ids):,}", flush=True)

    # Move tensors to GPU
    def to_gpu(arr, dtype=None):
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if dtype is not None:
            t = t.to(dtype)
        return t.to(device, non_blocking=True)

    c_tr_emb = boards_i8_to_emb28_gpu(to_gpu(c_boards[c_tr_idx], torch.int8))
    c_tr_g = to_gpu(c_g144[c_tr_idx], torch.float32)
    c_tr_s = to_gpu(c_loc[c_tr_idx], torch.long)
    c_tr_nd_c = to_gpu(c_nd_ctx23[c_tr_idx], torch.float32)
    c_tr_nd_y = to_gpu(c_nd_eq[c_tr_idx], torch.float32)
    c_tr_opt_c = to_gpu(c_opt_ctx23[c_tr_idx], torch.float32)
    c_tr_opt_y = to_gpu(c_opt_y[c_tr_idx], torch.float32)
    c_tr_nd_w = to_gpu(1.0 / np.clip(c_nd_se[c_tr_idx], 0.04, 0.25), torch.float32)
    c_tr_nd_w = c_tr_nd_w / c_tr_nd_w.mean()
    c_tr_has_dt = to_gpu(c_has_dt[c_tr_idx], torch.bool)
    c_tr_tk_c = to_gpu(c_tk_ctx23[c_tr_idx], torch.float32)
    c_tr_tk_y = to_gpu(c_tk_y[c_tr_idx], torch.float32)
    c_tr_is_bev = to_gpu(c_is_bev[c_tr_idx], torch.bool)
    c_tr_is_money = to_gpu((c_ctx[c_tr_idx, 2] == 0) & (c_ctx[c_tr_idx, 3] == 0), torch.bool)
    c_tr_out78 = to_gpu(c_nd_out78[c_tr_idx], torch.float32)

    c_va_emb = boards_i8_to_emb28_gpu(to_gpu(c_boards[c_va_idx], torch.int8))
    c_va_g = to_gpu(c_g144[c_va_idx], torch.float32)
    c_va_s = to_gpu(c_loc[c_va_idx], torch.long)
    c_va_nd_c = to_gpu(c_nd_ctx23[c_va_idx], torch.float32)
    c_va_nd_y = to_gpu(c_nd_eq[c_va_idx], torch.float32)
    c_va_opt_c = to_gpu(c_opt_ctx23[c_va_idx], torch.float32)
    c_va_opt_y = to_gpu(c_opt_y[c_va_idx], torch.float32)
    c_va_has_dt = to_gpu(c_has_dt[c_va_idx], torch.bool)
    c_va_tk_c = to_gpu(c_tk_ctx23[c_va_idx], torch.float32)
    c_va_tk_y = to_gpu(c_tk_y[c_va_idx], torch.float32)

    kt_emb = boards_i8_to_emb28_gpu(to_gpu(trn_turns["b"].reshape(-1, 26), torch.int8)).view(-1, max_k, 28)
    kt_g = to_gpu(trn_turns["g"], torch.float32)
    kt_c = to_gpu(trn_turns["c"], torch.float32)
    kt_s = to_gpu(trn_turns["s"], torch.long)
    kt_y = to_gpu(trn_turns["y"], torch.float32)
    kt_se = to_gpu(trn_turns["se"], torch.float32)
    kt_m = to_gpu(trn_turns["m"], torch.float32)
    kt_d = to_gpu(trn_turns["d"], torch.float32)
    kt_f = to_gpu(trn_turns["f"], torch.float32)

    kv_emb = boards_i8_to_emb28_gpu(to_gpu(val_turns["b"].reshape(-1, 26), torch.int8)).view(-1, max_k, 28)
    kv_g = to_gpu(val_turns["g"], torch.float32)
    kv_c = to_gpu(val_turns["c"], torch.float32)
    kv_s = to_gpu(val_turns["s"], torch.long)
    kv_y = to_gpu(val_turns["y"], torch.float32)
    kv_m = to_gpu(val_turns["m"], torch.float32)
    kv_d = to_gpu(val_turns["d"], torch.float32)
    kv_f = to_gpu(val_turns["f"], torch.float32)

    anc_emb = boards_i8_to_emb28_gpu(to_gpu(anc["boards"], torch.int8))
    anc_g = to_gpu(anc["g144"], torch.float32)
    anc_s = to_gpu(anc["loc"], torch.long)
    anc_c = to_gpu(anc["ctx23"], torch.float32)
    anc_y = to_gpu(anc["eq"], torch.float32)
    anc_cl6 = to_gpu(anc["cl6"], torch.float32)

    f_emb = boards_i8_to_emb28_gpu(to_gpu(foil_opp_b, torch.int8))
    f_g = to_gpu(foil_g144, torch.float32)
    f_s = to_gpu(foil_loc, torch.long)
    f_c = to_gpu(foil_ctx23, torch.float32)
    f_v62 = to_gpu(foil_v62_opp_v, torch.float32)
    f_bcrn = to_gpu(foil_best_crn, torch.float32)

    c_has_cl = ~np.isnan(c_probs5[c_tr_idx, 0])
    c_cl_emb = c_tr_emb[to_gpu(c_has_cl, torch.bool)]
    c_cl_g = c_tr_g[to_gpu(c_has_cl, torch.bool)]
    c_cl_s = c_tr_s[to_gpu(c_has_cl, torch.bool)]
    c_cl_y6 = to_gpu(probs5_roller_to_excl6_roller(c_probs5[c_tr_idx][c_has_cl]), torch.float32)

    # 3. Initialize model with EXACT v6.2 82M-board weights + snapshot for Anchor-L2!
    model = DeepBg6GroupTorch(
        deep_S=base_info["cont_S"],
        deep_B=base_info["cont_B"],
        deep_M=base_info["cont_M"],
        deep_L=base_info["cont_L"],
        gate_dim=base_info["G"],
        n_experts=base_info["E"],
        router_hidden=base_info["Rh"],
    ).to(device)
    model.warmstart_from_v62(args.v62_base)
    anchor_snap = {name: p.detach().clone() for name, p in model.named_parameters()}

    @torch.no_grad()
    def eval_turns_opp_pred(eb_t, gb_t, cb_t, sb_t, dm_t, frz_t):
        """Returns mover-perspective pred [B, K], using trainable model on in-deep and frozen v6.2 on exited!"""
        B_sz = eb_t.shape[0]
        eb = eb_t.reshape(-1, 28)
        gb = gb_t.reshape(-1, DEEP_GLOB_DIM_V63)
        cb = cb_t.reshape(-1, CTX_DIM_V5)
        sb = sb_t.reshape(-1)
        dm = dm_t.reshape(-1) > 0.5
        opp_pred = frz_t.reshape(-1).clone()
        if dm.any():
            idx = torch.nonzero(dm, as_tuple=False).squeeze(1)
            hd = model.forward_board_head(eb[idx], gb[idx], sb[idx])
            pv, _, _ = model.eval_ctx_from_head(hd, gb[idx, :16], cb[idx], sb[idx])
            opp_pred[idx] = pv
        return (-opp_pred).view(B_sz, max_k)

    @torch.no_grad()
    def evaluate_val() -> dict:
        model.eval()
        nd_preds, tk_preds = [], []
        for i in range(0, c_va_emb.shape[0], 2048):
            hd = model.forward_board_head(c_va_emb[i : i + 2048], c_va_g[i : i + 2048], c_va_s[i : i + 2048])
            p_nd, _, _ = model.eval_ctx_from_head(hd, c_va_g[i : i + 2048, :16], c_va_nd_c[i : i + 2048], c_va_s[i : i + 2048])
            p_tk, _, _ = model.eval_ctx_from_head(hd, c_va_g[i : i + 2048, :16], c_va_tk_c[i : i + 2048], c_va_s[i : i + 2048])
            nd_preds.append(p_nd); tk_preds.append(p_tk)
        p_nd = torch.cat(nd_preds); p_tk = torch.cat(tk_preds)
        nd_mae = float((p_nd - c_va_nd_y).abs().mean().item())
        nd_bias = float((p_nd - c_va_nd_y).mean().item())
        dt_m = c_va_has_dt
        tk_mae = float((p_tk[dt_m] - c_va_tk_y[dt_m]).abs().mean().item())
        tk_bias = float((p_tk[dt_m] - c_va_tk_y[dt_m]).mean().item())

        T_v = kv_emb.shape[0]
        reg_sum = cross_sum = 0.0
        cross_n = 0
        for i in range(0, T_v, 512):
            mv_p = eval_turns_opp_pred(kv_emb[i:i+512], kv_g[i:i+512], kv_c[i:i+512], kv_s[i:i+512], kv_d[i:i+512], kv_f[i:i+512])
            mv_y = -kv_y[i:i+512]
            msk = kv_m[i:i+512] > 0.5
            mv_p = mv_p.masked_fill(~msk, -1e9)
            best_y = mv_y.masked_fill(~msk, -1e9).max(dim=1).values
            pick_y = mv_y.gather(1, mv_p.argmax(dim=1, keepdim=True)).squeeze(1)
            reg = (best_y - pick_y).clamp(min=0.0)
            reg_sum += float(reg.sum().item())
            has_both = (kv_d[i:i+512].sum(dim=1) > 0.5) & ((kv_m[i:i+512] - kv_d[i:i+512]).sum(dim=1) > 0.5)
            if has_both.any():
                cross_sum += float(reg[has_both].sum().item())
                cross_n += int(has_both.sum().item())
        chk_pr = (reg_sum / max(1, T_v)) * 500.0
        cross_pr = (cross_sum / max(1, cross_n)) * 500.0
        score = chk_pr + 25.0 * (nd_mae + tk_mae)
        return dict(nd_mae=nd_mae, nd_bias=nd_bias, tk_mae=tk_mae, tk_bias=tk_bias, chk_pr=chk_pr, cross_pr=cross_pr, score=score)

    model.ste_fp16 = True
    model.ste_int8 = True
    v0 = evaluate_val()
    print(f"\n[Step 0 (exact v6.2 warmstart)] val ND={v0['nd_mae']:.4f}({v0['nd_bias']:+.4f}) TK={v0['tk_mae']:.4f}({v0['tk_bias']:+.4f}) chkPR={v0['chk_pr']:.2f} crossPR={v0['cross_pr']:.2f}", flush=True)

    def run_stage(name: str, n_epochs: int, lr_init: float, ste_fp16: bool, ste_int8: bool, use_swa: bool = False):
        model.ste_fp16 = ste_fp16
        model.ste_int8 = ste_int8
        opt = torch.optim.AdamW(model.parameters(), lr=lr_init, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr_init * 0.05)

        n_c_tr = c_tr_emb.shape[0]
        n_k_tr = kt_emb.shape[0]
        n_f_tr = f_emb.shape[0]
        n_a_tr = anc_emb.shape[0]
        bs_c = args.batch_size
        bs_k = max(128, args.batch_size // 4)
        bs_f = args.batch_size
        bs_a = args.batch_size
        steps = max(n_c_tr // bs_c, n_k_tr // bs_k)

        best_sc = evaluate_val()["score"]
        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        swa_sd = None
        swa_n = 0

        print(f"\n=== {name} (epochs={n_epochs}, lr={lr_init:.1e}, fp16={ste_fp16}, int8={ste_int8}) ===", flush=True)
        for ep in range(1, n_epochs + 1):
            model.train()
            t_ep = time.perf_counter()
            c_ord = torch.randperm(n_c_tr, device=device)
            k_ord = torch.randperm(n_k_tr, device=device)
            f_ord = torch.randperm(n_f_tr, device=device)
            a_ord = torch.randperm(n_a_tr, device=device)
            l_acc = 0.0

            for st in range(steps):
                opt.zero_grad(set_to_none=True)

                # 1) Cube VR rollout batch: ND (can_double=0) + DT (can_double=0) + OPT (can_double=1!! used by checker_play!)
                ci = c_ord[(st * bs_c) % n_c_tr : ((st * bs_c) % n_c_tr) + bs_c]
                if len(ci) < 64:
                    ci = c_ord[:bs_c]
                hd_c = model.forward_board_head(c_tr_emb[ci], c_tr_g[ci], c_tr_s[ci])
                p_nd, _, _ = model.eval_ctx_from_head(hd_c, c_tr_g[ci, :16], c_tr_nd_c[ci], c_tr_s[ci])
                l_nd = (F.huber_loss(p_nd, c_tr_nd_y[ci], reduction="none", delta=0.15) * c_tr_nd_w[ci]).mean()

                dt_m = c_tr_has_dt[ci]
                if dt_m.any():
                    p_tk, _, _ = model.eval_ctx_from_head(hd_c[dt_m], c_tr_g[ci][dt_m, :16], c_tr_tk_c[ci][dt_m], c_tr_s[ci][dt_m])
                    y_tk = c_tr_tk_y[ci][dt_m]
                    l_tk = F.huber_loss(p_tk, y_tk, reduction="mean", delta=0.15)
                    # CRITICAL: train can_double=1 optimal equity directly from 72-trial VR cube rollouts!
                    p_opt, _, _ = model.eval_ctx_from_head(hd_c[dt_m], c_tr_g[ci][dt_m, :16], c_tr_opt_c[ci][dt_m], c_tr_s[ci][dt_m])
                    l_opt = (F.huber_loss(p_opt, c_tr_opt_y[ci][dt_m], reduction="none", delta=0.15) * c_tr_nd_w[ci][dt_m]).mean()
                    mon_m = c_tr_is_money[ci][dt_m]
                    if mon_m.any():
                        mult = torch.where(c_tr_is_bev[ci][dt_m][mon_m], 4.0, 2.0)
                        p_dt_e = mult * p_tk[mon_m]
                        y_dt_e = mult * y_tk[mon_m]
                        l_margin = (
                            F.huber_loss(p_dt_e.clamp(max=1.0) - p_nd[dt_m][mon_m], y_dt_e.clamp(max=1.0) - c_tr_nd_y[ci][dt_m][mon_m], reduction="mean", delta=0.15)
                            + 0.5 * F.huber_loss(p_dt_e, y_dt_e, reduction="mean", delta=0.25)
                        )
                    else:
                        l_margin = torch.tensor(0.0, device=device)
                else:
                    l_tk = torch.tensor(0.0, device=device)
                    l_opt = torch.tensor(0.0, device=device)
                    l_margin = torch.tensor(0.0, device=device)

                # 2) Unpinned SNR-Gated CRN checker turn batch (only trust pairs with |diff| > 1.5 * se_pair; anchor close pairs to v6.2!)
                ki = k_ord[(st * bs_k) % n_k_tr : ((st * bs_k) % n_k_tr) + bs_k]
                if len(ki) < 32:
                    ki = k_ord[:bs_k]
                B_k = len(ki)
                eb_k = kt_emb[ki].reshape(-1, 28)
                gb_k = kt_g[ki].reshape(-1, DEEP_GLOB_DIM_V63)
                cb_k = kt_c[ki].reshape(-1, CTX_DIM_V5)
                sb_k = kt_s[ki].reshape(-1)
                dm_k = kt_d[ki].reshape(-1) > 0.5
                opp_p = kt_f[ki].reshape(-1).clone()
                if dm_k.any():
                    d_idx = torch.nonzero(dm_k, as_tuple=False).squeeze(1)
                    hd_k = model.forward_board_head(eb_k[d_idx], gb_k[d_idx], sb_k[d_idx])
                    pv_k, _, _ = model.eval_ctx_from_head(hd_k, gb_k[d_idx, :16], cb_k[d_idx], sb_k[d_idx])
                    opp_p[d_idx] = pv_k
                mv_p = (-opp_p).view(B_k, max_k)
                mv_y = -kt_y[ki]
                mv_v62 = -kt_f[ki]
                mv_se = kt_se[ki]
                mv_m = kt_m[ki]
                mv_d = kt_d[ki]

                d_w = mv_m * mv_d
                l_chk_abs = (F.huber_loss(mv_p, mv_y, reduction="none", delta=0.18) * d_w).sum() / d_w.sum().clamp(min=1.0)

                pair_m = mv_m.unsqueeze(2) * mv_m.unsqueeze(1) * (1.0 - torch.eye(max_k, device=device).unsqueeze(0))
                has_train_p = ((mv_d.unsqueeze(2) + mv_d.unsqueeze(1)) > 0.5).float()
                t_diff = mv_y.unsqueeze(2) - mv_y.unsqueeze(1)
                v62_diff = mv_v62.unsqueeze(2) - mv_v62.unsqueeze(1)
                p_diff = mv_p.unsqueeze(2) - mv_p.unsqueeze(1)
                se_pair = torch.sqrt(mv_se.unsqueeze(2).pow(2) + mv_se.unsqueeze(1).pow(2))
                # Signal-to-noise gate: 0 when |t_diff| <= 1.5*se_pair (pure MC noise!), ramps to 1 on clear blunders!
                snr_w = (t_diff.abs() - 1.5 * se_pair).clamp(min=0.0) / (t_diff.abs() + 0.05)
                base_p = pair_m * has_train_p
                sig_p = base_p * snr_w
                close_p = base_p * (1.0 - snr_w)

                l_pair_sig = (F.huber_loss(p_diff, t_diff, reduction="none", delta=0.10) * sig_p).sum() / sig_p.sum().clamp(min=1.0)
                l_rank_sig = (F.relu(t_diff) * sig_p * F.softplus(12.0 * (-p_diff)) / 12.0).sum() / sig_p.sum().clamp(min=1.0)
                # Preserve smooth 82M-board v6.2 move ordering on noisy/close pairs!
                l_pair_close = (F.huber_loss(p_diff, v62_diff, reduction="none", delta=0.08) * close_p).sum() / close_p.sum().clamp(min=1.0)

                # 3) Non-CRN Foil Move Guard (keeps ALL non-top-K bad moves anchored to v6.2!)
                fi = f_ord[(st * bs_f) % n_f_tr : ((st * bs_f) % n_f_tr) + bs_f]
                if len(fi) < 64:
                    fi = f_ord[:bs_f]
                hd_f = model.forward_board_head(f_emb[fi], f_g[fi], f_s[fi])
                pv_f, _, _ = model.eval_ctx_from_head(hd_f, f_g[fi, :16], f_c[fi], f_s[fi])
                l_foil = (
                    0.8 * F.huber_loss(pv_f, f_v62[fi], reduction="mean", delta=0.15)
                    + 1.5 * F.relu((-pv_f) - (f_bcrn[fi] - 0.04)).pow(2).mean()
                )

                # 4) Ultra-low-noise 5,184-path dead-cube / DMP anchor batch (SE < 0.015!)
                ai = a_ord[(st * bs_a) % n_a_tr : ((st * bs_a) % n_a_tr) + bs_a]
                if len(ai) < 64:
                    ai = a_ord[:bs_a]
                hd_a = model.forward_board_head(anc_emb[ai], anc_g[ai], anc_s[ai])
                pv_a, _, _ = model.eval_ctx_from_head(hd_a, anc_g[ai, :16], anc_c[ai], anc_s[ai])
                l_anc_5184 = F.huber_loss(pv_a, anc_y[ai], reduction="mean", delta=0.12)

                # 5) Decoupled Anchor-L2 toward v6.2 (zero penalty on new extra32 cols W_glob[:, 112:144]!)
                l_anc_reg = torch.tensor(0.0, device=device)
                for pname, p in model.named_parameters():
                    if not p.requires_grad:
                        continue
                    diff = p - anchor_snap[pname]
                    if pname == "glob_w":
                        l_anc_reg = l_anc_reg + diff[:, :CONT_GLOB_DIM_V6].pow(2).mean() + 0.02 * diff[:, CONT_GLOB_DIM_V6:].pow(2).mean()
                    else:
                        l_anc_reg = l_anc_reg + diff.pow(2).mean()

                loss = (
                    1.5 * l_nd + 1.8 * l_tk + 2.0 * l_opt + 1.5 * l_margin
                    + 0.4 * l_chk_abs + 1.4 * l_pair_sig + 1.2 * l_rank_sig + 1.5 * l_pair_close
                    + 1.0 * l_foil + 0.9 * l_anc_5184 + args.anchor_l2 * l_anc_reg
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                with torch.no_grad():
                    model.emb_w[:, EMB_PAD_IDX].zero_()
                l_acc += float(loss.item())

            sched.step()
            if ep == 1 or ep % 2 == 0 or ep == n_epochs:
                vm = evaluate_val()
                print(
                    f"  ep {ep:2d}/{n_epochs} ({time.perf_counter()-t_ep:4.1f}s) loss={l_acc/steps:.4f} | "
                    f"val ND={vm['nd_mae']:.4f}({vm['nd_bias']:+.4f}) TK={vm['tk_mae']:.4f}({vm['tk_bias']:+.4f}) "
                    f"chkPR={vm['chk_pr']:.2f} crossPR={vm['cross_pr']:.2f}",
                    flush=True,
                )
                if vm["score"] < best_sc:
                    best_sc = vm["score"]
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if use_swa and ep >= int(n_epochs * 0.55):
                if swa_sd is None:
                    swa_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    swa_n = 1
                else:
                    for k, v in model.state_dict().items():
                        swa_sd[k].add_(v.detach().cpu())
                    swa_n += 1

        if use_swa and swa_sd is not None and swa_n > 1:
            for k in swa_sd:
                swa_sd[k].div_(float(swa_n))
            model.load_state_dict(swa_sd)
            vm_s = evaluate_val()
            print(f"  [SWA n={swa_n}] ND={vm_s['nd_mae']:.4f} TK={vm_s['tk_mae']:.4f} chkPR={vm_s['chk_pr']:.2f} crossPR={vm_s['cross_pr']:.2f}", flush=True)
            if vm_s["score"] > best_sc:
                model.load_state_dict(best_sd)
                print("  -> Kept best checkpoint over SWA", flush=True)
        else:
            model.load_state_dict(best_sd)

    # Stage 1: Smooth FP32 fine-tuning from v6.2 82M-board weights
    run_stage("Stage 1: v6.2-Warmstarted Deep Specialists (FP32)", args.epochs_fp32, args.lr, ste_fp16=False, ste_int8=False)
    # Stage 2: Exact INT8 VNNI + FP16-Stem QAT + SWA
    run_stage("Stage 2: INT8 VNNI + FP16-Stem QAT + SWA", args.epochs_qat, args.lr * 0.30, ste_fp16=True, ste_int8=True, use_swa=True)

    # Stage 3: Frozen-Value Phase C (cl6 + out78)
    print(f"\n=== Stage 3: Frozen-Value Phase C (cl6 + out78, epochs={args.epochs_phasec}) ===", flush=True)
    model.ste_fp16 = True
    model.ste_int8 = True
    for p in model.parameters():
        p.requires_grad_(False)
    for p in (model.head_w, model.head_b, model.W_out78_gec, model.W_out78_ctx, model.b_out78):
        p.requires_grad_(True)
    val_cols = 2 * model.G + model.E
    hw_snap = model.head_w[:, :, :val_cols].detach().clone()
    hb_snap = model.head_b[:, :val_cols].detach().clone()
    opt_c = torch.optim.AdamW([model.head_w, model.head_b, model.W_out78_gec, model.W_out78_ctx, model.b_out78], lr=2e-3, weight_decay=1e-4)
    n_cl = c_cl_emb.shape[0]
    n_o = c_tr_emb.shape[0]
    steps_c = max(n_cl // 1024, n_o // 1024)
    for ep in range(1, args.epochs_phasec + 1):
        model.train()
        o1 = torch.randperm(n_cl, device=device)
        o2 = torch.randperm(n_o, device=device)
        lc = lo = 0.0
        for st in range(steps_c):
            opt_c.zero_grad(set_to_none=True)
            i1 = o1[(st * 1024) % n_cl : ((st * 1024) % n_cl) + 1024]
            if len(i1) < 64: i1 = o1[:1024]
            z6 = model.forward_board_head(c_cl_emb[i1], c_cl_g[i1], c_cl_s[i1])[:, val_cols : val_cols + CL_CLASSES_6]
            l1 = -(c_cl_y6[i1] * F.log_softmax(z6, dim=-1)).sum(dim=-1).mean()
            i2 = o2[(st * 1024) % n_o : ((st * 1024) % n_o) + 1024]
            if len(i2) < 64: i2 = o2[:1024]
            hd2 = model.forward_board_head(c_tr_emb[i2], c_tr_g[i2], c_tr_s[i2])
            _, _, l78 = model.eval_ctx_from_head(hd2, c_tr_g[i2, :16], c_tr_nd_c[i2], c_tr_s[i2], need_out78=True)
            l2 = -(c_tr_out78[i2] * F.log_softmax(l78, dim=-1)).sum(dim=-1).mean()
            (l1 + l2).backward()
            if model.head_w.grad is not None: model.head_w.grad[:, :, :val_cols].zero_()
            if model.head_b.grad is not None: model.head_b.grad[:, :val_cols].zero_()
            opt_c.step()
            with torch.no_grad():
                model.head_w[:, :, :val_cols].copy_(hw_snap)
                model.head_b[:, :val_cols].copy_(hb_snap)
            lc += float(l1.item()); lo += float(l2.item())
        if ep in (1, args.epochs_phasec // 2, args.epochs_phasec):
            print(f"  Phase C ep {ep:2d}/{args.epochs_phasec}: cl6_ce={lc/steps_c:.4f} out78_ce={lo/steps_c:.4f}", flush=True)

    pt_path = ARTIFACTS_DIR / "s13_v63_deep_bg6_warm.pt"
    torch.save(model.state_dict(), pt_path)
    out_dcfn = model.export_grafted_v63(args.v62_base, args.out_dcfn)
    print(f"\nExported DCFN v6.3 -> {out_dcfn} ({out_dcfn.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Strict C++ parity & standard bit-identity check
    eng_v63 = bgbot_cpp.DirectCubefulEngine(str(out_dcfn))
    model.eval()
    max_par = 0.0
    n_par = min(128, len(c_va_idx))
    with torch.no_grad():
        hd_p = model.forward_board_head(c_va_emb[:n_par], c_va_g[:n_par], c_va_s[:n_par])
        py_nd, _, _ = model.eval_ctx_from_head(hd_p, c_va_g[:n_par, :16], c_va_nd_c[:n_par], c_va_s[:n_par])
        py_nd_np = py_nd.cpu().numpy()
    owners = ("centered", "player", "opponent")
    for j in range(n_par):
        idx_j = int(c_va_idx[j])
        cv, ow, a1, a2, fl, cap = [int(x) for x in c_ctx[idx_j]]
        is_m = (a1 > 0) or (a2 > 0)
        cd = eng_v63.cube_action(
            c_boards[idx_j].tolist(), cube_value=cv, cube_owner=owners[ow],
            away1=a1, away2=a2, is_crawford=bool(fl & 1),
            jacoby=(False if is_m else bool(fl & 2)),
            beaver=(False if is_m else bool(fl & 4)),
            max_cube_value=cap, n_plies=1, n_threads=1,
        )
        if -0.99 < float(py_nd_np[j]) < 0.99:
            max_par = max(max_par, abs(float(cd.equity_nd) - float(py_nd_np[j])))

    start_b = [0, 2, 0, 0, 0, 0, -5, 0, -3, 0, 0, 0, 5, -5, 0, 0, 0, 3, 0, 5, 0, 0, 0, 0, -2, 0]
    cd62 = eng_v62.cube_action(start_b, cube_value=1, cube_owner="centered", n_plies=1, n_threads=1)
    cd63 = eng_v63.cube_action(start_b, cube_value=1, cube_owner="centered", n_plies=1, n_threads=1)
    std_diff = abs(float(cd62.equity_nd) - float(cd63.equity_nd)) + abs(float(cd62.equity_dt) - float(cd63.equity_dt))
    print(f"  Deep-BG C++ parity max_err = {max_par:.3e} | Standard-game opening diff = {std_diff:.3e}", flush=True)
    assert std_diff == 0.0

    vm_f = evaluate_val()
    summary = {
        "v63_bytes": out_dcfn.stat().st_size,
        "deep_dims": [base_info["cont_S"], base_info["cont_B"], base_info["cont_M"], base_info["cont_L"]],
        "max_cpp_parity_err": max_par,
        "std_opening_diff": std_diff,
        "step0_val": v0,
        "final_val": vm_f,
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
    }
    sum_path = ARTIFACTS_DIR / "s13_v63_deep_bg_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE in {summary['elapsed_min']:.2f} min! Summary -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
