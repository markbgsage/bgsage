# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Stage 13 DCFN v6 (`RoutedDcfnV6Torch`) 22-Specialist Hard-Routed FP16-QAT 80M-Board Super-Trainer.

Architecture & Training Pipeline:
  1. 22 O(1)-Routed Specialists (20 Stage-12 Contact/Backgame/Containment/Snake/Massive regimes
     + Short Pure-Race/Bearoff + Long Pure-Race) sharing compact O(1) 808-state NNUE Contact (51 globals)
     and Race (21 globals) stems, with Context-Factored ReGLU cubeful heads, 78-way `1..32+`
     `CubefulOutcomes` heads, and 6-class cubeless W/G/BG heads.
  2. Trains across all 10 zero-leakage 3-Ply + Rollout DAgger rounds (~80M unique boards, ~15.5M 3-ply
     checker turns, ~6.7M 3-ply + rollout cube decisions, 240k exact BearoffDB positions, 760k dead-cube
     rollouts; 0 / 2,237,470 orientation overlaps with any benchmark position).
  3. Three-Phase Training:
       - Phase A (`shared_mode=True`): Trains a shared contact foundation + shared pure-race foundation
         on 100% of the corpus so every regime inherits full 80M-board tactical representation.
       - Phase B (`shared_mode=False` + per-regime Decoupled Anchor-L2 toward Phase A + late `ste_fp16=True`
         FP16 Quantization-Aware Training + SWA + WiSE-FT validation simplex selection): Specializes all
         22 routed trunks & context-factored heads in exact IEEE-754 FP16 weight space (`0.000` PR export loss).
       - Phase C (`ste_fp16=True`, value trunk & value heads 100% frozen): Polishes `z_cl6` cubeless columns
         first (`0.000000` change to cubeful equities), then polishes per-specialist 78-way `out78` heads.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
WT_BGSAGE = EXP_DIR.parent.parent
WORKTREE_ROOT = EXP_DIR.parents[2]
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
    for bd in (WT_BGSAGE / "build_worktree", WT_BGSAGE / "build"):
        if bd.is_dir():
            os.add_dll_directory(str(bd))

import bgbot_cpp
from aws_mega_dagger_3ply import (
    AWS_CORPUS_V1,
    AWS_CORPUS_V2,
    DAGGER_ROOT,
    _pack_turns_fast,
    update_ema,
)
from benchmark_money import PR_MULTIPLIER
from common_utils import (
    ARTIFACTS_DIR,
    boards_to_void26,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
    resolve_bgsage_path,
)
from dcfn_v5_funnel_model import (
    DirectResReGLUFunnelTorch,
    EMB_PAD_IDX,
    boards_i8_to_emb28_gpu,
)
from dcfn_v6_routed_model import (
    CONT_GLOB_DIM_V6,
    RACE_GLOB_DIM_V6,
    RoutedDcfnV6Torch,
    _bmm_3d_int8,
    _pack_sorted_tiles,
    _q16,
    _quantize_weight_i8_km,
    _unpack_sorted_tiles,
    glob112_to_v5_glob101_gpu,
)
from fit_cubeless_head_v4 import probs5_roller_to_excl6_roller
from score_backgame_pr import cube_subdecisions
from train_e2e_direct_cubeful import (
    build_crn_and_dead_sibling_turns,
    build_dead_cube_augmentation,
    compute_dt_affine_and_true_dt,
    make_take_ctx_i16,
)
from train_s13_v2_super import precompute_dead_context_payoffs_320
from train_s13_v2_uncrushed_23m import build_alias_table, load_rollout_dead_slice
from train_s13_v2_unified import (
    BenchmarkSuiteEvaluator,
    compose_opt_outcomes78_np,
    generate_exact_bearoff_pool,
)
from train_s13_v5_mse_refine_fuse import scaled_quad_huber
from unified_dcfn_v4_model import IN_BOARD_DIM_320, IN_DIM_V4


def reconstruct_glob112_gpu(g87_f16: torch.Tensor, h20_u8: torch.Tensor) -> torch.Tensor:
    """Bit-exact 0-ULP GPU reconstruction of `glob112 [N, 112]` from compact `float16[N, 87]` + `uint8[N]`."""
    n = g87_f16.shape[0]
    out = torch.zeros((n, CONT_GLOB_DIM_V6), dtype=torch.float32, device=g87_f16.device)
    out[:, :87] = g87_f16.float()
    is_c = h20_u8 < 20
    if is_c.any():
        c_idx = torch.nonzero(is_c, as_tuple=False).squeeze(1)
        out[c_idx, 87 + h20_u8[c_idx].to(torch.long)] = 1.0
    return out


@torch.no_grad()
def eval_v5_teacher_raw_fast(
    t_net: DirectResReGLUFunnelTorch,
    emb28: torch.Tensor,
    glob101: torch.Tensor,
    ctx23: torch.Tensor,
) -> torch.Tensor:
    """Sync-free FP32/TF32 teacher forward pass (faster than FP16 autocast and immune to ReGLU >65504 overflow!)."""
    z0 = t_net.emb(emb28) + t_net.stem_glob(glob101) + t_net.stem_ctx(ctx23)
    u0, v0 = z0.chunk(2, dim=-1)
    h0 = F.relu(u0) * v0
    b = t_net.proj_h0(h0) + t_net.proj_ctx(ctx23)
    for up, cproj, dn in zip(t_net.blk_up, t_net.blk_ctx, t_net.blk_dn):
        zb = up(b) + cproj(ctx23)
        ub, vb = zb.chunk(2, dim=-1)
        b = b + dn(F.relu(ub) * vb)
    feat = torch.cat([h0, b], dim=-1)
    r_in = torch.cat([glob101[:, :16], ctx23], dim=-1)
    alpha = F.softmax(t_net.router_fc2(F.relu(t_net.router_fc1(r_in))), dim=-1)
    exp_scores = t_net.val_experts(feat)
    return (alpha * exp_scores).sum(dim=-1)


def load_v5_teacher_ensemble(device: torch.device) -> list[tuple[float, DirectResReGLUFunnelTorch]]:
    """Loads our 3 verified zero-leakage Stage 13 `v5` teacher checkpoints (1.043 1P Unlimited PR ensemble)."""
    specs = [
        (0.45, ARTIFACTS_DIR / "s13_v5_superfused896_l4_cl6.pt", dict(stem_dim=896, trunk_dim=544, block_mid=736, n_blocks=4, n_experts=32, router_hidden=64)),
        (0.25, ARTIFACTS_DIR / "s13_v5_coupled_all_l5_80m_cl6.pt", dict(stem_dim=640, trunk_dim=352, block_mid=480, n_blocks=5, n_experts=32, router_hidden=64)),
        (0.30, ARTIFACTS_DIR / "s13_v5_coupled2_l4_62m_swa_cl6.pt", dict(stem_dim=640, trunk_dim=352, block_mid=480, n_blocks=4, n_experts=32, router_hidden=64)),
    ]
    out: list[tuple[float, DirectResReGLUFunnelTorch]] = []
    for w, path, cfg in specs:
        assert path.is_file(), f"Missing zero-leakage Stage 13 v5 teacher checkpoint: {path}"
        net = DirectResReGLUFunnelTorch(**cfg)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd_clean = {k: v for k, v in sd.items() if not k.startswith("cl6_head.")}
        net.load_state_dict(sd_clean, strict=True)
        net.eval().to(device)
        for p in net.parameters():
            p.requires_grad_(False)
        out.append((w, net))
    return out


@torch.no_grad()
def eval_v5_ensemble_raw(
    teachers: list[tuple[float, DirectResReGLUFunnelTorch]],
    emb28: torch.Tensor,
    glob101: torch.Tensor,
    ctx23: torch.Tensor,
) -> torch.Tensor:
    acc: torch.Tensor | None = None
    for w, t_net in teachers:
        v = eval_v5_teacher_raw_fast(t_net, emb28, glob101, ctx23)
        acc = (w * v) if acc is None else (acc + w * v)
    assert acc is not None
    return acc


class GpuV6BenchmarkEvaluator:
    """Pre-encodes `money_benchmark` (17,535 decisions), `match_benchmark/5pt`, and `snake rollout`
    once at startup with `encode_dcfn_v6_boards_batch` so full 1P PR evaluation of `RoutedDcfnV6Torch`
    runs on GPU in <0.12s!
    """

    def __init__(self, ev: BenchmarkSuiteEvaluator, device: torch.device, n_cont_specs: int = 20, n_race_specs: int = 2):
        self.ev = ev
        self.device = device
        self.n_cont_specs = int(n_cont_specs)
        self.n_race_specs = int(n_race_specs)
        self._ow_map = {"centered": 0, "player": 1, "opponent": 2, 0: 0, 1: 1, 2: 2}
        self.money_chk_pack = self._prep_checker(ev.money_chk, ev.money_chk_reqs, is_match=False)
        self.money_cub_pack = self._prep_cube(ev.money_cub, ev.money_cub_reqs, is_match=False)
        self.match_chk_pack = self._prep_checker(ev.match_chk, ev.match_chk_reqs, is_match=True)
        self.match_cub_pack = self._prep_cube(ev.match_cub, ev.match_cub_reqs, is_match=True)
        self.snake_chk_pack = self._prep_checker(ev.snake_chk, ev.snake_chk_reqs, is_match=False, is_snake=True)
        self.snake_cub_pack = self._prep_cube(ev.snake_cub, ev.snake_cub_reqs, is_match=False, is_snake=True)

    def _prep_checker(self, items: list[dict], reqs: list[dict], is_match: bool, is_snake: bool = False) -> dict:
        opp_b_list, opp_c_list = [], []
        turn_meta = []
        cursor = 0
        for d, req in zip(items, reqs):
            cands = bgbot_cpp.possible_moves(req["board"], req["die1"], req["die2"])
            if len(cands) == 0:
                continue
            ow = self._ow_map[req["cube_owner"]]
            o_ow = 2 if ow == 1 else (1 if ow == 2 else 0)
            cv = int(req["cube_value"])
            if is_match:
                a1, a2 = int(req["away1"]), int(req["away2"])
                craw = 1 if req.get("is_crawford", False) else 0
                octx_row = np.array([[cv, o_ow, a2, a1, craw, 0]], dtype=np.int16)
            else:
                a1 = a2 = craw = 0
                fl = 6 if is_snake else 2
                cap = 0 if is_snake else 64
                octx_row = np.array([[cv, o_ow, 0, 0, fl, cap]], dtype=np.int16)

            ob_arr = flip_boards_np(np.array(cands, dtype=np.int8))
            m = len(cands)
            term_eq = np.full(m, np.nan, dtype=np.float32)
            for k in range(m):
                gov = int(bgbot_cpp.check_game_over(ob_arr[k].tolist()))
                if gov != 0:
                    if not is_match:
                        jac_active = (o_ow == 0) and (is_snake or cv < 64)
                        opp_v = (1.0 if gov > 0 else -1.0) if jac_active else float(gov)
                    else:
                        pts = cv * abs(gov)
                        mwc = float(bgbot_cpp.get_met_after(a2, a1, pts, gov > 0, bool(craw)))
                        opp_v = float(bgbot_cpp.mwc2eq(mwc, a2, a1, cv, bool(craw)))
                    term_eq[k] = np.float32(-opp_v)

            opp_b_list.append(ob_arr)
            opp_c_list.append(np.repeat(octx_row, m, axis=0))

            if is_snake:
                gt_map = {
                    tuple(mv["board"]): float(mv["equity"])
                    for mv in d["moves"]
                    if mv.get("eval_level") == "Rollout"
                }
                best_gt = float(d["moves"][0]["equity"]) if d["moves"] else 0.0
            else:
                gt_map = {tuple(mv["board"]): float(mv["equity"]) for mv in d["moves"]}
                best_gt = float(d["moves"][0]["equity"]) if d["moves"] else 0.0

            cand_gt = np.array([gt_map.get(tuple(c), np.nan) for c in cands], dtype=np.float32)
            is_pr = (not is_match and not is_snake and d.get("game_plan") == "purerace")
            is_bdb = is_pr and self.ev._is_bdb_zone(d["board"])
            turn_meta.append((cursor, cursor + m, term_eq, cand_gt, best_gt, is_pr, is_bdb))
            cursor += m

        cat_ob = np.concatenate(opp_b_list, axis=0)
        cat_oc = np.concatenate(opp_c_list, axis=0)
        o_can_dbl = ((cat_oc[:, 1] != 2) & ((cat_oc[:, 5] == 0) | (cat_oc[:, 0] < cat_oc[:, 5]))).astype(np.uint8)
        if is_match:
            o_can_dbl = (o_can_dbl & ((cat_oc[:, 4] & 1) == 0) & (cat_oc[:, 2] > cat_oc[:, 0])).astype(np.uint8)
        x320, bnds, _ = bgbot_cpp.encode_dcfn_v4_batch(cat_ob, cat_oc, o_can_dbl, False, 24, IN_DIM_V4)
        g51, reg_u8 = bgbot_cpp.encode_dcfn_v6_boards_batch(cat_ob, 24, self.n_cont_specs, self.n_race_specs)
        return {
            "boards_i8": cat_ob,
            "glob51": np.ascontiguousarray(g51, dtype=np.float32),
            "reg_i64": np.ascontiguousarray(reg_u8, dtype=np.int64),
            "ctx23": np.ascontiguousarray(x320[:, 297:320], dtype=np.float32),
            "bnds": np.ascontiguousarray(bnds, dtype=np.float32),
            "meta": turn_meta,
        }

    def _prep_cube(self, items: list[dict], reqs: list[dict], is_match: bool, is_snake: bool = False) -> dict:
        b_arr = np.array([r["board"] for r in reqs], dtype=np.int8)
        c_nd = np.zeros((len(reqs), 6), dtype=np.int16)
        for i, r in enumerate(reqs):
            cv = int(r["cube_value"])
            ow = self._ow_map[r["cube_owner"]]
            if is_match:
                c_nd[i] = [cv, ow, int(r["away1"]), int(r["away2"]), 1 if r.get("is_crawford", False) else 0, 0]
            else:
                c_nd[i] = [cv, ow, 0, 0, 6 if is_snake else 2, 0 if is_snake else 64]
        c_tk = make_take_ctx_i16(c_nd)
        z_ica = np.zeros(len(b_arr), dtype=np.uint8)
        x_nd, bnd_nd, _ = bgbot_cpp.encode_dcfn_v4_batch(b_arr, c_nd, z_ica, False, 16, IN_DIM_V4)
        x_tk, bnd_tk, _ = bgbot_cpp.encode_dcfn_v4_batch(b_arr, c_tk, z_ica, False, 16, IN_DIM_V4)
        g51, reg_u8 = bgbot_cpp.encode_dcfn_v6_boards_batch(b_arr, 16, self.n_cont_specs, self.n_race_specs)
        return {
            "boards_i8": b_arr,
            "glob51": np.ascontiguousarray(g51, dtype=np.float32),
            "reg_i64": np.ascontiguousarray(reg_u8, dtype=np.int64),
            "ctx_nd": np.ascontiguousarray(x_nd[:, 297:320], dtype=np.float32),
            "ctx_tk": np.ascontiguousarray(x_tk[:, 297:320], dtype=np.float32),
            "bnd_nd": np.ascontiguousarray(bnd_nd, dtype=np.float32),
            "bnd_tk": np.ascontiguousarray(bnd_tk, dtype=np.float32),
            "c_nd": c_nd,
            "items": items,
            "is_match": is_match,
            "is_snake": is_snake,
        }

    @torch.no_grad()
    def _eval_pack_vals(
        self,
        net: RoutedDcfnV6Torch,
        boards_i8: np.ndarray,
        glob51: np.ndarray,
        reg_i64: np.ndarray,
        ctx23: np.ndarray,
        bnds: np.ndarray,
    ) -> np.ndarray:
        n = len(boards_i8)
        out = np.empty(n, dtype=np.float32)
        for s in range(0, n, 32768):
            e = min(n, s + 32768)
            eb = boards_i8_to_emb28_gpu(torch.from_numpy(boards_i8[s:e]).to(self.device))
            gb = torch.from_numpy(glob51[s:e]).to(self.device)
            rb = torch.from_numpy(reg_i64[s:e]).to(self.device)
            cb = torch.from_numpy(ctx23[s:e]).to(self.device)
            bb = torch.from_numpy(bnds[s:e]).to(self.device)
            raw = net.forward_val(eb, gb, rb, cb)
            out[s:e] = torch.clamp(raw, min=bb[:, 0], max=bb[:, 1]).cpu().numpy()
        return out

    @torch.no_grad()
    def evaluate(self, net: RoutedDcfnV6Torch) -> dict:
        t0 = time.perf_counter()
        was_tr = net.training
        net.eval()

        def score_chk(pack: dict):
            vals = self._eval_pack_vals(
                net, pack["boards_i8"], pack["glob51"], pack["reg_i64"], pack["ctx23"], pack["bnds"]
            )
            err_all = err_pr = err_bdb = 0.0
            n_all = n_pr = n_bdb = 0
            for s0, s1, term_eq, cand_gt, best_gt, is_pr, is_bdb in pack["meta"]:
                meq = -vals[s0:s1]
                has_t = ~np.isnan(term_eq)
                if has_t.any():
                    meq = np.where(has_t, term_eq, meq)
                pick = int(np.argmax(meq))
                c_eq = float(cand_gt[pick])
                if np.isnan(c_eq):
                    continue
                err = max(0.0, best_gt - c_eq)
                err_all += err
                n_all += 1
                if is_pr:
                    err_pr += err
                    n_pr += 1
                    if is_bdb:
                        err_bdb += err
                        n_bdb += 1
            return err_all, n_all, err_pr, n_pr, err_bdb, n_bdb

        def score_cub(pack: dict):
            eb = boards_i8_to_emb28_gpu(torch.from_numpy(pack["boards_i8"]).to(self.device))
            gb = torch.from_numpy(pack["glob51"]).to(self.device)
            rb = torch.from_numpy(pack["reg_i64"]).to(self.device)
            head_raw, ph16, eff_reg = net.encode_board_summary(eb, gb, rb)
            r_nd, _ = net.readout_ctx_from_summary(
                head_raw, ph16, eff_reg, torch.from_numpy(pack["ctx_nd"]).to(self.device), need_out78=False
            )
            r_tk, _ = net.readout_ctx_from_summary(
                head_raw, ph16, eff_reg, torch.from_numpy(pack["ctx_tk"]).to(self.device), need_out78=False
            )
            bnd_nd_g = torch.from_numpy(pack["bnd_nd"]).to(self.device)
            bnd_tk_g = torch.from_numpy(pack["bnd_tk"]).to(self.device)
            vnd = torch.clamp(r_nd, min=bnd_nd_g[:, 0], max=bnd_nd_g[:, 1]).cpu().numpy()
            vtk = torch.clamp(r_tk, min=bnd_tk_g[:, 0], max=bnd_tk_g[:, 1]).cpu().numpy()

            dbl_err = tak_err = 0.0
            dbl_n = tak_n = 0
            c_nd = pack["c_nd"]
            is_match = pack["is_match"]
            is_snake = pack["is_snake"]
            for i, d in enumerate(pack["items"]):
                cv, ow, a1, a2, fl, cap = (int(x) for x in c_nd[i])
                craw = bool(fl & 1)
                can_d = (ow != 2) and (cap == 0 or cv < cap) and (not is_match or (not craw and a1 > cv))
                p_nd = float(vnd[i])
                if not can_d:
                    p_dt = p_nd
                    sh_dbl = False
                    sh_take = True
                else:
                    if not is_match:
                        tk_v = float(vtk[i])
                        p_dt = (4.0 * tk_v) if (bool(fl & 4) and cap == 0 and tk_v < 0.0) else (2.0 * tk_v)
                    else:
                        mwc = float(bgbot_cpp.eq2mwc(float(vtk[i]), a1, a2, 2 * cv, craw))
                        p_dt = float(bgbot_cpp.mwc2eq(mwc, a1, a2, cv, craw))
                    sh_dbl = min(1.0, p_dt) > p_nd
                    sh_take = p_dt <= 1.0

                nd_t, dt_t, dp_t = float(d["equity_nd"]), float(d["equity_dt"]), float(d["equity_dp"])
                if is_snake:
                    hd, ht = cube_subdecisions(d)
                else:
                    hd, ht = bool(d.get("has_double")), bool(d.get("has_take"))
                if hd:
                    opt_d = max(nd_t, min(dt_t, dp_t))
                    act_d = min(dt_t, dp_t) if sh_dbl else nd_t
                    dbl_err += max(0.0, opt_d - act_d)
                    dbl_n += 1
                if ht:
                    opt_t = min(dt_t, dp_t)
                    act_t = dt_t if sh_take else dp_t
                    tak_err += max(0.0, act_t - opt_t)
                    tak_n += 1
            return dbl_err, dbl_n, tak_err, tak_n

        m_ce, m_cn, pr_e, pr_n, bdb_e, bdb_n = score_chk(self.money_chk_pack)
        m_de, m_dn, m_te, m_tn = score_cub(self.money_cub_pack)
        m_cube_e = m_de + m_te
        m_cube_n = m_dn + m_tn

        mt_ce, mt_cn, _, _, _, _ = score_chk(self.match_chk_pack)
        mt_de, mt_dn, mt_te, mt_tn = score_cub(self.match_cub_pack)
        mt_cube_e = mt_de + mt_te
        mt_cube_n = mt_dn + mt_tn

        sn_ce, sn_cn, _, _, _, _ = score_chk(self.snake_chk_pack)
        sn_de, sn_dn, sn_te, sn_tn = score_cub(self.snake_cub_pack)
        sn_tot_e = sn_ce + sn_de + sn_te
        sn_tot_n = sn_cn + sn_dn + sn_tn

        if was_tr:
            net.train()
        return {
            "money_pr": round(((m_ce + m_cube_e) / max(1, m_cn + m_cube_n)) * PR_MULTIPLIER, 3),
            "money_chk_pr": round((m_ce / max(1, m_cn)) * PR_MULTIPLIER, 3),
            "money_cub_pr": round((m_cube_e / max(1, m_cube_n)) * PR_MULTIPLIER, 3),
            "money_dbl_pr": round((m_de / max(1, m_dn)) * PR_MULTIPLIER, 3),
            "money_tak_pr": round((m_te / max(1, m_tn)) * PR_MULTIPLIER, 3),
            "purerace_chk_pr": round((pr_e / max(1, pr_n)) * PR_MULTIPLIER, 3),
            "bdb_zone_chk_pr": round((bdb_e / max(1, bdb_n)) * PR_MULTIPLIER, 3),
            "match5_pr": round(((mt_ce + mt_cube_e) / max(1, mt_cn + mt_cube_n)) * PR_MULTIPLIER, 3),
            "match5_chk_pr": round((mt_ce / max(1, mt_cn)) * PR_MULTIPLIER, 3),
            "match5_cub_pr": round((mt_cube_e / max(1, mt_cube_n)) * PR_MULTIPLIER, 3),
            "snake_pr_ro": round((sn_tot_e / max(1, sn_tot_n)) * PR_MULTIPLIER, 2),
            "eval_sec": round(time.perf_counter() - t0, 3),
        }


@torch.no_grad()
def extract_v6_group_features(
    net: RoutedDcfnV6Torch,
    emb28: torch.Tensor,
    glob112: torch.Tensor,
    is_race_group: bool,
    local_sid: torch.Tensor,
) -> torch.Tensor:
    """Extracts pre-head feature vector `feat = [h0, b]` (`[N, S + B]`) under exact INT8 VNNI + FP16-stem QAT."""
    ste = net._use_q
    if not is_race_group:
        h0 = net.eval_group_stem(emb28, glob112, local_sid, is_race_group=False)
        pw, pb = net.cont_proj_w, net.cont_proj_b
        uw_l, ub_l, dw_l, db_l = net.cont_up_w, net.cont_up_b, net.cont_dn_w, net.cont_dn_b
        n_sp = net.n_cont_specs
    else:
        h0 = net.eval_group_stem(emb28, glob112[:, :RACE_GLOB_DIM_V6], local_sid, is_race_group=True)
        pw, pb = net.race_proj_w, net.race_proj_b
        uw_l, ub_l, dw_l, db_l = net.race_up_w, net.race_up_b, net.race_dn_w, net.race_dn_b
        n_sp = net.n_race_specs

    h0_t, t_sid, perm, flat_slot = _pack_sorted_tiles(h0, local_sid, n_sp)
    b_t = _bmm_3d_int8(h0_t, pw, pb, t_sid, ste)
    for uw, ub, dw, db in zip(uw_l, ub_l, dw_l, db_l):
        zb = _bmm_3d_int8(b_t, uw, ub, t_sid, ste)
        u, v = zb.chunk(2, dim=-1)
        gb = F.relu(u) * v
        b_t = b_t + _bmm_3d_int8(gb, dw, db, t_sid, ste)
    feat_t = torch.cat([h0_t, b_t], dim=-1)
    return _unpack_sorted_tiles(feat_t, perm, flat_slot, h0.shape[0])


def polish_v6_cubeless_and_outcomes_heads(
    net: RoutedDcfnV6Torch,
    device: torch.device,
    rng: np.random.Generator,
    forb_v: np.ndarray,
    ro_b: np.ndarray,
    ro_c: np.ndarray,
    ro_ica: np.ndarray,
    ro_p78: np.ndarray,
    ro_dead_boards: np.ndarray,
    ro_dead_excl6: np.ndarray,
    bdb_boards: np.ndarray,
    bdb_excl6: np.ndarray,
    phase3_steps: int,
    cl_steps: int,
    out_dcfn: Path,
    out_pt: Path,
) -> dict:
    """Phase C:
      1) Polishes ONLY the 6 cubeless logit columns (`2*G + 16 : 2*G + 22`) of `cont_head_w/b` and
         `race_head_w/b` under `ste_fp16=True` (`0.000000` change to cubeful value outputs!).
      2) Polishes `W_out78_gec`, `W_out78_ctx`, `b_out78` under `ste_fp16=True` consuming the freshly
         calibrated `z_cl6` logits inside `gec = [g_act, e_scores, z_cl6]`.
    """
    net.eval()
    net.drop_prob = 0.0
    net.shared_mode = False
    net.ste_fp16 = True
    for p in net.parameters():
        p.requires_grad_(False)

    g_dim = net.G
    e_dim = net.n_experts
    cl_c0 = 2 * g_dim + e_dim
    cl_c1 = cl_c0 + 6

    # --- C1. Polish 6-Class Masked Cubeless Head Columns (0.000000 Cubeful Value Drift!) ---
    n_bdb_use = min(160_000, len(bdb_boards))
    all_cl_b = np.concatenate([ro_dead_boards, bdb_boards[:n_bdb_use]], axis=0)
    all_cl_q6 = np.concatenate([ro_dead_excl6, bdb_excl6[:n_bdb_use]], axis=0)
    perm_cl = rng.permutation(len(all_cl_b))
    all_cl_b = all_cl_b[perm_cl]
    all_cl_q6 = all_cl_q6[perm_cl]

    g51_cl, reg_cl = bgbot_cpp.encode_dcfn_v6_boards_batch(all_cl_b, 28, net.n_cont_specs, net.n_race_specs)
    lim_w = np.rint(1.0 + 2.0 * g51_cl[:, 3]).astype(np.int32)
    lim_l = np.rint(1.0 + 2.0 * g51_cl[:, 4]).astype(np.int32)
    mask6_np = np.stack(
        [
            np.ones(len(all_cl_b), dtype=bool),
            lim_w >= 2,
            lim_w >= 3,
            np.ones(len(all_cl_b), dtype=bool),
            lim_l >= 2,
            lim_l >= 3,
        ],
        axis=-1,
    )
    all_cl_q6 = np.where(mask6_np, all_cl_q6, 0.0)
    all_cl_q6 /= np.maximum(1e-8, all_cl_q6.sum(axis=-1, keepdims=True))

    n_val = 25_000
    n_tr = len(all_cl_b) - n_val

    def fit_group_cl6(is_race_grp: bool, init_w: torch.Tensor, init_b: torch.Tensor):
        if not is_race_grp:
            tr_sel = np.nonzero(reg_cl[:n_tr] < net.n_cont_specs)[0]
            va_sel = n_tr + np.nonzero(reg_cl[n_tr:] < net.n_cont_specs)[0]
            sid_off = 0
        else:
            tr_sel = np.nonzero(reg_cl[:n_tr] >= net.n_cont_specs)[0]
            va_sel = n_tr + np.nonzero(reg_cl[n_tr:] >= net.n_cont_specs)[0]
            sid_off = net.n_cont_specs

        def extract_split(idxs: np.ndarray):
            f_dim = init_w.shape[1]
            ft_f16 = np.empty((len(idxs), f_dim), dtype=np.float16)
            for s in range(0, len(idxs), 32768):
                e = min(len(idxs), s + 32768)
                sl = idxs[s:e]
                eb = boards_i8_to_emb28_gpu(torch.from_numpy(all_cl_b[sl]).to(device))
                gb = torch.from_numpy(g51_cl[sl]).to(device)
                lsid = torch.from_numpy((reg_cl[sl] - sid_off).astype(np.int64)).to(device)
                ft = extract_v6_group_features(net, eb, gb, is_race_grp, lsid)
                ft_f16[s:e] = ft.half().cpu().numpy()
            return (
                torch.from_numpy(ft_f16).to(device),
                torch.from_numpy((reg_cl[idxs] - sid_off).astype(np.int64)).to(device),
                torch.from_numpy(all_cl_q6[idxs]).to(device),
                torch.from_numpy(mask6_np[idxs]).to(device),
            )

        ft_tr, sid_tr, q_tr, m_tr = extract_split(tr_sel)
        ft_va, sid_va, q_va, m_va = extract_split(va_sel)

        w_param = nn.Parameter(init_w.detach().clone())
        b_param = nn.Parameter(init_b.detach().clone())
        w_anc = init_w.detach().clone()
        opt_c = torch.optim.AdamW(
            [{"params": [w_param], "weight_decay": 0.0}, {"params": [b_param], "weight_decay": 0.0}],
            lr=2.5e-3,
        )
        sch_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=cl_steps, eta_min=2e-5)
        pay6_g = torch.tensor([1.0, 2.0, 3.0, -1.0, -2.0, -3.0], dtype=torch.float32, device=device)

        def _q_int8_row_x(x_in: torch.Tensor) -> torch.Tensor:
            xm = x_in.detach().abs().amax(dim=-1, keepdim=True)
            nz = xm > 1e-12
            sx = torch.where(nz, xm * (1.0 / 127.0), torch.zeros_like(xm))
            ix = torch.where(nz, 127.0 / xm.clamp(min=1e-12), torch.zeros_like(xm))
            return torch.clamp(torch.round(x_in.detach() * ix), -127.0, 127.0) * sx

        for _st in range(1, cl_steps + 1):
            idx = torch.randint(0, len(ft_tr), (min(4096, len(ft_tr)),), device=device)
            opt_c.zero_grad(set_to_none=True)
            x_b = _q_int8_row_x(ft_tr[idx].float())
            s_b = sid_tr[idx]
            wq_i8, sw_i8 = _quantize_weight_i8_km(w_param)
            w_ste = w_param + (wq_i8 * sw_i8 - w_param).detach()
            logits = torch.bmm(x_b.unsqueeze(1), w_ste[s_b]).squeeze(1) + b_param[s_b]
            logits = logits.masked_fill(~m_tr[idx], -1e9)
            log_p = F.log_softmax(logits, dim=-1)
            p6 = log_p.exp()
            ce = -(q_tr[idx] * log_p).sum(dim=-1).mean()
            brier = (p6 - q_tr[idx]).square().sum(dim=-1).mean()
            eq_l = F.smooth_l1_loss((p6 * pay6_g).sum(dim=-1), (q_tr[idx] * pay6_g).sum(dim=-1), beta=0.015)
            anc_l = 1e-4 * (w_param - w_anc).square().mean()
            (ce + 2.0 * brier + 1.5 * eq_l + anc_l).backward()
            opt_c.step()
            sch_c.step()

        with torch.no_grad():
            wq_i8, sw_i8 = _quantize_weight_i8_km(w_param)
            w_q_eff = wq_i8 * sw_i8
            x_va_q = _q_int8_row_x(ft_va.float())
            vlog = (torch.bmm(x_va_q.unsqueeze(1), w_q_eff[sid_va]).squeeze(1) + b_param[sid_va]).masked_fill(
                ~m_va, -1e9
            )
            vp6 = F.softmax(vlog, dim=-1)
        return w_param.detach(), b_param.detach(), vp6, q_va

    cw_cl, cb_cl, vp_c, qv_c = fit_group_cl6(
        False, net.cont_head_w[:, :, cl_c0:cl_c1], net.cont_head_b[:, cl_c0:cl_c1]
    )
    rw_cl, rb_cl, vp_r, qv_r = fit_group_cl6(
        True, net.race_head_w[:, :, cl_c0:cl_c1], net.race_head_b[:, cl_c0:cl_c1]
    )
    with torch.no_grad():
        net.cont_head_w.data[:, :, cl_c0:cl_c1].copy_(cw_cl)
        net.cont_head_b.data[:, cl_c0:cl_c1].copy_(cb_cl)
        net.race_head_w.data[:, :, cl_c0:cl_c1].copy_(rw_cl)
        net.race_head_b.data[:, cl_c0:cl_c1].copy_(rb_cl)

    pay6_g = torch.tensor([1.0, 2.0, 3.0, -1.0, -2.0, -3.0], dtype=torch.float32, device=device)
    vp_all = torch.cat([vp_c, vp_r], dim=0)
    qv_all = torch.cat([qv_c, qv_r], dim=0)
    val_brier6 = float((vp_all - qv_all).square().sum(dim=-1).mean().item())
    val_eq_mae = float(((vp_all * pay6_g).sum(dim=-1) - (qv_all * pay6_g).sum(dim=-1)).abs().mean().item())
    val_w_mae = float((vp_all[:, :3].sum(dim=-1) - qv_all[:, :3].sum(dim=-1)).abs().mean().item())
    val_gw_mae = float((vp_all[:, 1:3].sum(dim=-1) - qv_all[:, 1:3].sum(dim=-1)).abs().mean().item())
    del g51_cl, reg_cl, all_cl_b, all_cl_q6, mask6_np, vp_c, qv_c, vp_r, qv_r, vp_all, qv_all

    # --- C2. Polish Per-Specialist 78-Way `1..32+` `CubefulOutcomes` Head ---
    dead_aug2 = build_dead_cube_augmentation(rng, forb_v, n_rows=140_000)
    out_b2 = np.concatenate([ro_b, dead_aug2["boards"]], axis=0)
    out_c2 = np.concatenate([ro_c, dead_aug2["ctx"]], axis=0)
    out_ica2 = np.concatenate([ro_ica, np.zeros(len(dead_aug2["boards"]), dtype=np.uint8)], axis=0)
    out_p78_2 = np.clip(np.concatenate([ro_p78, dead_aug2["out78"]], axis=0), 0.0, 1.0)
    out_p78_2 /= np.maximum(1e-8, out_p78_2.sum(axis=1, keepdims=True))
    out_w2 = np.concatenate([
        np.full(len(ro_b), 4.5, dtype=np.float32),
        np.ones(len(dead_aug2["boards"]), dtype=np.float32),
    ])
    out_x2, _, out_msk2 = bgbot_cpp.encode_dcfn_v4_batch(out_b2, out_c2, out_ica2, True, 28, IN_DIM_V4)
    out_g51_2, out_reg2 = bgbot_cpp.encode_dcfn_v6_boards_batch(out_b2, 28, net.n_cont_specs, net.n_race_specs)

    gec_chunks, ctx_chunks = [], []
    with torch.no_grad():
        for s in range(0, len(out_b2), 32768):
            e = min(len(out_b2), s + 32768)
            eb = boards_i8_to_emb28_gpu(torch.from_numpy(out_b2[s:e]).to(device))
            gb = torch.from_numpy(out_g51_2[s:e]).to(device)
            rb = torch.from_numpy(out_reg2[s:e].astype(np.int64)).to(device)
            cb = torch.from_numpy(out_x2[s:e, 297:320]).to(device)
            head_raw, _, _ = net.encode_board_summary(eb, gb, rb)
            pu = head_raw[:, :g_dim]
            pv = head_raw[:, g_dim : 2 * g_dim]
            e_base = head_raw[:, 2 * g_dim : 2 * g_dim + e_dim]
            z_cl6 = head_raw[:, cl_c0:cl_c1]
            c_uv = torch.bmm(cb.unsqueeze(1), net.U_ctx_uv[rb]).squeeze(1) + net.b_ctx_uv[rb]
            cu, cv = c_uv.chunk(2, dim=-1)
            g_act = F.relu(pu + cu) * (pv + cv)
            if net.has_ctx_res2:
                z2 = (
                    torch.bmm(g_act.unsqueeze(1), net.W_g2[rb]).squeeze(1)
                    + torch.bmm(cb.unsqueeze(1), net.U_ctx_uv2[rb]).squeeze(1)
                    + net.b_ctx_uv2[rb]
                )
                u2, v2 = z2.chunk(2, dim=-1)
                g_act = g_act + F.relu(u2) * v2
            e_scores = e_base + torch.bmm(g_act.unsqueeze(1), net.W_egate[rb]).squeeze(1)
            gec_chunks.append(torch.cat([g_act, e_scores, z_cl6], dim=-1).half())
            ctx_chunks.append(cb.half())

    gec_g = torch.cat(gec_chunks, dim=0)
    ctx78_g = torch.cat(ctx_chunks, dim=0)
    reg78_g = torch.from_numpy(out_reg2.astype(np.int64)).to(device)
    p78_g = torch.from_numpy(out_p78_2).to(device)
    msk78_g = torch.from_numpy(out_msk2.astype(bool)).to(device)
    w78_g = torch.from_numpy(out_w2).to(device)
    del out_x2, out_g51_2, out_reg2, dead_aug2, gec_chunks, ctx_chunks

    net.W_out78_gec.requires_grad_(True)
    net.W_out78_ctx.requires_grad_(True)
    net.b_out78.requires_grad_(True)
    anc_gec = net.W_out78_gec.detach().clone()
    anc_ctx = net.W_out78_ctx.detach().clone()

    opt78 = torch.optim.AdamW([net.W_out78_gec, net.W_out78_ctx, net.b_out78], lr=1.8e-3, weight_decay=0.0)
    sch78 = torch.optim.lr_scheduler.CosineAnnealingLR(opt78, T_max=phase3_steps, eta_min=2e-5)
    for _st in range(1, phase3_steps + 1):
        opt78.zero_grad(set_to_none=True)
        idx = torch.randint(0, len(gec_g), (2048,), device=device)
        sb = reg78_g[idx]
        gec_b = gec_g[idx].float()
        ctx_b = ctx78_g[idx].float()
        w_gec_q = _q16(net.W_out78_gec, True)
        logits = (
            torch.bmm(gec_b.unsqueeze(1), w_gec_q[sb]).squeeze(1)
            + torch.bmm(ctx_b.unsqueeze(1), net.W_out78_ctx[sb]).squeeze(1)
            + net.b_out78[sb]
        ).masked_fill(~msk78_g[idx], -1e9)
        log_q = F.log_softmax(logits, dim=-1)
        ce = -(p78_g[idx] * log_q).sum(dim=-1)
        brier = (log_q.exp() - p78_g[idx]).square().sum(dim=-1)
        anc78 = 1e-4 * ((net.W_out78_gec - anc_gec).square().mean() + (net.W_out78_ctx - anc_ctx).square().mean())
        loss78 = (w78_g[idx] * (ce + 1.8 * brier)).mean() / w78_g[idx].mean() + anc78
        loss78.backward()
        opt78.step()
        sch78.step()

    net.W_out78_gec.requires_grad_(False)
    net.W_out78_ctx.requires_grad_(False)
    net.b_out78.requires_grad_(False)
    del gec_g, ctx78_g, reg78_g, p78_g, msk78_g, w78_g

    rp_va = np.load(AWS_CORPUS_V1 / "rollout_rp78_calib_val.npz")
    va_b = np.array(rp_va["boards"], dtype=np.int8)
    va_c = np.array(rp_va["ctx"], dtype=np.int16)
    va_htk = np.array(rp_va["has_tk"], dtype=np.uint8)
    va_tkm = va_htk == 1
    va_all_b = np.concatenate([va_b, va_b[va_tkm]], axis=0)
    va_all_c = np.concatenate([va_c, make_take_ctx_i16(va_c[va_tkm])], axis=0)
    va_all_p78 = np.concatenate([rp_va["nd_out78"], rp_va["tk_out78"][va_tkm]], axis=0)
    va_x, _, va_msk = bgbot_cpp.encode_dcfn_v4_batch(
        va_all_b, va_all_c, np.zeros(len(va_all_b), dtype=np.uint8), True, 16, IN_DIM_V4
    )
    va_g51, va_reg = bgbot_cpp.encode_dcfn_v6_boards_batch(va_all_b, 16, net.n_cont_specs, net.n_race_specs)
    with torch.no_grad():
        eb_v = boards_i8_to_emb28_gpu(torch.from_numpy(va_all_b).to(device))
        gb_v = torch.from_numpy(va_g51).to(device)
        rb_v = torch.from_numpy(va_reg.astype(np.int64)).to(device)
        cb_v = torch.from_numpy(va_x[:, 297:320]).to(device)
        hr_v, ph_v, er_v = net.encode_board_summary(eb_v, gb_v, rb_v)
        _, vlog = net.readout_ctx_from_summary(hr_v, ph_v, er_v, cb_v, need_out78=True)
        vlog = vlog.masked_fill(~torch.from_numpy(va_msk.astype(bool)).to(device), -1e9)
        vq = torch.softmax(vlog, dim=-1).cpu().numpy()
    brier_all = float(np.mean(np.sum((vq - va_all_p78) ** 2, axis=-1)))
    brier_nd = float(np.mean(np.sum((vq[: len(va_b)] - rp_va["nd_out78"]) ** 2, axis=-1)))

    net.export_dcfn_v6(out_dcfn)
    torch.save(net.state_dict(), out_pt)
    return {
        "heldout_brier78_all_branches": round(brier_all, 5),
        "heldout_brier78_nd": round(brier_nd, 5),
        "cl_val_brier6": round(val_brier6, 5),
        "cl_val_eq_mae": round(val_eq_mae, 4),
        "cl_val_win_mae": round(val_w_mae, 4),
        "cl_val_gw_mae": round(val_gw_mae, 4),
        "dcfn_bytes": out_dcfn.stat().st_size,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cont-specs", type=int, default=20)
    ap.add_argument("--n-race-specs", type=int, default=2)
    ap.add_argument("--n-cont-stems", type=int, default=12)
    ap.add_argument("--n-race-stems", type=int, default=2)
    ap.add_argument("--ctx-res2", action="store_true")
    ap.add_argument("--cube-loss-scale", type=float, default=1.0)
    ap.add_argument("--qat-start-frac", type=float, default=0.50)
    ap.add_argument("--init-phase-a", type=str, default="")
    ap.add_argument("--cont-s", type=int, default=160)
    ap.add_argument("--cont-b", type=int, default=96)
    ap.add_argument("--cont-m", type=int, default=128)
    ap.add_argument("--cont-l", type=int, default=2)
    ap.add_argument("--race-s", type=int, default=128)
    ap.add_argument("--race-b", type=int, default=64)
    ap.add_argument("--race-m", type=int, default=96)
    ap.add_argument("--race-l", type=int, default=2)
    ap.add_argument("--gate-dim", type=int, default=32)
    ap.add_argument("--n-experts", type=int, default=16)
    ap.add_argument("--router-hidden", type=int, default=32)
    ap.add_argument("--phase-a-steps", type=int, default=20_000)
    ap.add_argument("--phase-b-steps", type=int, default=44_000)
    ap.add_argument("--lr-a", type=float, default=1.4e-3)
    ap.add_argument("--lr-a-end", type=float, default=3.2e-4)
    ap.add_argument("--lr-b-spec", type=float, default=3.5e-4)
    ap.add_argument("--lr-b-stem", type=float, default=1.4e-4)
    ap.add_argument("--lr-b-end", type=float, default=2.5e-6)
    ap.add_argument("--anchor-common", type=float, default=1.0e-4)
    ap.add_argument("--anchor-rare", type=float, default=4.5e-4)
    ap.add_argument("--drop-max", type=float, default=0.015)
    ap.add_argument("--distill-weight", type=float, default=0.75)
    ap.add_argument("--no-teachers", action="store_true")
    ap.add_argument("--turn-bs", type=int, default=3072)
    ap.add_argument("--dec-bs", type=int, default=2048)
    ap.add_argument("--eval-every", type=int, default=4_000)
    ap.add_argument("--phase3-steps", type=int, default=6_000)
    ap.add_argument("--cl-steps", type=int, default=10_000)
    ap.add_argument("--tag", default="v6_vnni_kd_80m")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    kc = int(args.n_cont_specs)
    kr = int(args.n_race_specs)
    kcs = int(args.n_cont_stems)
    krs = int(args.n_race_stems)
    kt = kc + kr

    def make_model() -> RoutedDcfnV6Torch:
        return RoutedDcfnV6Torch(
            n_cont_specs=kc,
            n_race_specs=kr,
            cont_S=args.cont_s,
            cont_B=args.cont_b,
            cont_M=args.cont_m,
            cont_L=args.cont_l,
            race_S=args.race_s,
            race_B=args.race_b,
            race_M=args.race_m,
            race_L=args.race_l,
            gate_dim=args.gate_dim,
            n_experts=args.n_experts,
            router_hidden=args.router_hidden,
            n_cont_stems=kcs,
            n_race_stems=krs,
            has_ctx_res2=bool(args.ctx_res2),
        ).to(device)

    if args.smoke:
        torch.backends.cuda.matmul.allow_tf32 = False
        net = make_model().eval()
        # Perturb every stem & specialist distinctly so parity verifies multi-stem routing!
        with torch.no_grad():
            net.cont_emb_w.add_(torch.randn_like(net.cont_emb_w) * 0.02)
            net.cont_glob_w.add_(torch.randn_like(net.cont_glob_w) * 0.02)
            net.race_emb_w.add_(torch.randn_like(net.race_emb_w) * 0.02)
            net.race_glob_w.add_(torch.randn_like(net.race_glob_w) * 0.02)
            if net.has_ctx_res2:
                net.W_g2.add_(torch.randn_like(net.W_g2) * 0.05)
                net.U_ctx_uv2.add_(torch.randn_like(net.U_ctx_uv2) * 0.05)
                net.b_ctx_uv2.add_(torch.randn_like(net.b_ctx_uv2) * 0.05)
            net.zero_pad_rows()
        net.ste_fp16 = True
        ev = BenchmarkSuiteEvaluator()
        gpu_ev = GpuV6BenchmarkEvaluator(ev, device, n_cont_specs=kc, n_race_specs=kr)
        m0 = gpu_ev.evaluate(net)
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "smoke_v6.dcfn"
            net.export_dcfn_v6(fp)
            eng = bgbot_cpp.DirectCubefulEngine(str(fp))
            assert eng.is_v6() and eng.has_cubeless_head()
            max_cpp_err = 0.0
            for req in ev.money_cub_reqs[:80]:
                b = np.array([req["board"]], dtype=np.int8)
                ow_i = {"centered": 0, "player": 1, "opponent": 2}[req["cube_owner"]]
                c = np.array([[int(req["cube_value"]), ow_i, 0, 0, 2, 64]], dtype=np.int16)
                x, bnd, _ = bgbot_cpp.encode_dcfn_v4_batch(b, c, np.zeros(1, dtype=np.uint8), False, 1, 320)
                g112, reg_u8 = bgbot_cpp.encode_dcfn_v6_boards_batch(b, 1, kc, kr)
                with torch.no_grad():
                    rf = net.forward_val(
                        boards_i8_to_emb28_gpu(torch.from_numpy(b).to(device)),
                        torch.from_numpy(g112).to(device),
                        torch.from_numpy(reg_u8.astype(np.int64)).to(device),
                        torch.from_numpy(x[:, 297:320]).to(device),
                    )
                    nd_pt = float(np.clip(float(rf[0].cpu()), bnd[0, 0], bnd[0, 1]))
                cd = eng.cube_action(
                    req["board"], cube_value=req["cube_value"], cube_owner=req["cube_owner"],
                    jacoby=True, beaver=False, max_cube_value=64,
                )
                max_cpp_err = max(max_cpp_err, abs(nd_pt - float(cd.equity_nd)))
            # Also verify exact 1P checker delta stem parity vs cube_action(flip(best)) (opp_ica=False)
            max_chk_err = 0.0
            for req in ev.money_chk_reqs[:30]:
                mvs = eng.checker_play(
                    req["board"], req["die1"], req["die2"],
                    cube_value=2, cube_owner="player",
                    jacoby=True, beaver=False, max_cube_value=64,
                )
                if mvs:
                    opp_b = flip_boards_np(np.array([mvs[0].board], dtype=np.int8))[0].tolist()
                    cd_o = eng.cube_action(
                        opp_b, cube_value=2, cube_owner="opponent",
                        jacoby=True, beaver=False, max_cube_value=64,
                    )
                    max_chk_err = max(max_chk_err, abs(float(mvs[0].equity) + float(cd_o.optimal_equity)))
            dcfn_kb = fp.stat().st_size / 1024.0
        print(
            f"SMOKE V6 OK (stems={kcs}c+{krs}r, specs={kc}c+{kr}r, {dcfn_kb:.0f} KB): "
            f"cpp_err={max_cpp_err:.2e} | chk_delta_parity={max_chk_err:.2e} | init_money_pr={m0['money_pr']} ({m0['eval_sec']}s)",
            flush=True,
        )
        assert max_cpp_err < 1.0e-4 and max_chk_err < 1.0e-4
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rng = np.random.default_rng(20270610)
    forb_v = build_all_benchmarks_forbidden_void26()
    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))
    base_ev = BenchmarkSuiteEvaluator()
    gpu_ev = GpuV6BenchmarkEvaluator(base_ev, device, n_cont_specs=kc, n_race_specs=kr)
    teachers = [] if args.no_teachers or args.distill_weight <= 0.0 else load_v5_teacher_ensemble(device)
    if teachers:
        print(f"  Loaded {len(teachers)} zero-leakage Stage 13 v5 teacher models for live KD (alpha_kd={args.distill_weight:.2f})", flush=True)

    dagger_dirs = [
        (DAGGER_ROOT / "round_1", 0.55, 0.50),
        (DAGGER_ROOT / "round_2", 0.70, 0.65),
        (DAGGER_ROOT / "round_3_mega", 1.05, 1.05),
        (DAGGER_ROOT / "round_4_mega", 1.20, 1.20),
        (DAGGER_ROOT / "round_5_v5_mega", 1.85, 1.85),
        (DAGGER_ROOT / "round_6_v5_mega", 2.00, 2.00),
        (DAGGER_ROOT / "round_7_v5_fused640", 2.15, 2.15),
        (DAGGER_ROOT / "round_8_v5_fused640", 2.25, 2.25),
    ]
    for opt_r, w_dec, w_trn in [
        ("round_9_v5_coupled_unl", 2.65, 2.75),
        ("round_10_v5_coupled_unl", 2.75, 2.85),
    ]:
        p_r = DAGGER_ROOT / opt_r
        if (p_r / "sibling_3p_turns.npz").is_file() and (p_r / "bellman_3p.npz").is_file():
            dagger_dirs.append((p_r, w_dec, w_trn))

    print(
        f"\n=== [Stage 13 {kt}-Specialist ({kcs}c+{krs}r Stems) Hard-Routed DCFN v6 Super-Trainer "
        f"(cont={args.cont_s}/{args.cont_b}/{args.cont_m}x{args.cont_l}, "
        f"race={args.race_s}/{args.race_b}/{args.race_m}x{args.race_l}, G={args.gate_dim}, Rh={args.router_hidden}) "
        f"across {len(dagger_dirs)} DAgger Rounds] ===",
        flush=True,
    )

    # 1. Load ALL zero-leakage 3-ply + rollout pre-roll cube decisions (holding out 16,000 from final round)
    b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list = [], [], [], [], [], [], []
    val_3p_cube: dict | None = None

    def make_cube_eval_slice(bb: np.ndarray, cc: np.ndarray, nd: np.ndarray, htk: np.ndarray, tk: np.ndarray) -> dict:
        htk_m = htk == 1
        bb_h, cc_h, nd_h, tk_h = bb[htk_m], cc[htk_m], nd[htk_m], tk[htk_m]
        tk_cc = make_take_ctx_i16(cc_h)
        alp_c, bet_c, bev_c, true_dt = compute_dt_affine_and_true_dt(cc_h, np.ones(len(cc_h), dtype=np.uint8), tk_h)
        is_pu_c = (cc_h[:, 2] == 0) & ((cc_h[:, 4] & 6) == 2) & ((cc_h[:, 5] == 64) | (cc_h[:, 5] == 0))
        x_nd, bnd_nd_s, _ = bgbot_cpp.encode_dcfn_v4_batch(bb_h, cc_h, np.zeros(len(bb_h), dtype=np.uint8), False, 28, IN_DIM_V4)
        x_tk, bnd_tk_s, _ = bgbot_cpp.encode_dcfn_v4_batch(bb_h, tk_cc, np.zeros(len(bb_h), dtype=np.uint8), False, 28, IN_DIM_V4)
        g51_s, reg_s = bgbot_cpp.encode_dcfn_v6_boards_batch(bb_h, 28, kc, kr)
        return {
            "emb28": boards_i8_to_emb28_gpu(torch.from_numpy(bb_h).to(device)),
            "glob51": torch.from_numpy(np.ascontiguousarray(g51_s)).to(device),
            "reg_i64": torch.from_numpy(reg_s.astype(np.int64)).to(device),
            "ctx_nd": torch.from_numpy(np.ascontiguousarray(x_nd[:, 297:320])).to(device),
            "ctx_tk": torch.from_numpy(np.ascontiguousarray(x_tk[:, 297:320])).to(device),
            "bnd_nd": torch.from_numpy(bnd_nd_s).to(device),
            "bnd_tk": torch.from_numpy(bnd_tk_s).to(device),
            "nd": nd_h.copy(),
            "true_dt": true_dt.copy(),
            "alp": alp_c.copy(),
            "bet": bet_c.copy(),
            "bev": bev_c.copy(),
            "is_prim_unl": is_pu_c.copy(),
        }

    def append_bellman_npz(path: Path, weight_val: float, holdout_last: int = 0):
        nonlocal val_3p_cube
        if not path.is_file():
            return
        d = np.load(path)
        bb = np.array(d["boards"], dtype=np.int8)
        cl = is_clean_both_orientations(bb, forb_v)
        bb = bb[cl]
        cc = np.array(d["ctx"][cl], dtype=np.int16)
        nd = np.array(d["nd_eq"][cl], dtype=np.float32)
        htk = np.array(d["has_tk"][cl], dtype=np.uint8)
        tk = np.where(htk == 1, np.nan_to_num(d["tk_eq"][cl], nan=0.0), 0.0).astype(np.float32)
        op = np.array(d["opt_eq"][cl], dtype=np.float32)
        if holdout_last > 0 and len(bb) > holdout_last * 3:
            sp = len(bb) - holdout_last
            val_3p_cube = make_cube_eval_slice(bb[sp:], cc[sp:], nd[sp:], htk[sp:], tk[sp:])
            bb, cc, nd, htk, tk, op = bb[:sp], cc[:sp], nd[:sp], htk[:sp], tk[:sp], op[:sp]
        b3_b_list.append(bb)
        b3_c_list.append(cc)
        b3_nd_list.append(nd)
        b3_htk_list.append(htk)
        b3_tk_list.append(tk)
        b3_op_list.append(op)
        b3_w_list.append(np.full(len(bb), weight_val, dtype=np.float32))

    append_bellman_npz(AWS_CORPUS_V2 / "bellman_3p.npz", 0.60)
    for idx_d, (ddir, dec_w, _tw) in enumerate(dagger_dirs):
        append_bellman_npz(ddir / "bellman_3p.npz", dec_w, holdout_last=(16_000 if idx_d == len(dagger_dirs) - 1 else 0))

    rp_tr = np.load(AWS_CORPUS_V1 / "rollout_rp78_train.npz")
    rp_b = np.array(rp_tr["boards"], dtype=np.int8)
    rp_cl = is_clean_both_orientations(rp_b, forb_v)
    rp_b = rp_b[rp_cl]
    rp_ctx = np.array(rp_tr["ctx"][rp_cl], dtype=np.int16)
    rp_nd = np.array(rp_tr["nd_eq"][rp_cl], dtype=np.float32)
    rp_nd78 = np.array(rp_tr["nd_out78"][rp_cl], dtype=np.float32)
    rp_htk = np.array(rp_tr["has_tk"][rp_cl], dtype=np.uint8)
    rp_tk = np.where(rp_htk == 1, np.nan_to_num(rp_tr["tk_eq"][rp_cl], nan=0.0), 0.0).astype(np.float32)
    rp_tk78 = np.array(rp_tr["tk_out78"][rp_cl], dtype=np.float32)
    rp_opt, rp_opt78 = compose_opt_outcomes78_np(rp_ctx, rp_nd, rp_htk, rp_tk, rp_nd78, rp_tk78)

    b3_b_list.append(rp_b)
    b3_c_list.append(rp_ctx)
    b3_nd_list.append(rp_nd)
    b3_htk_list.append(rp_htk)
    b3_tk_list.append(rp_tk)
    b3_op_list.append(rp_opt)
    b3_w_list.append(np.full(len(rp_b), 2.50, dtype=np.float32))

    g_boards = np.concatenate(b3_b_list, axis=0)
    g_ctx = np.concatenate(b3_c_list, axis=0)
    g_nd = np.concatenate(b3_nd_list, axis=0)
    g_htk = np.concatenate(b3_htk_list, axis=0)
    g_tk = np.concatenate(b3_tk_list, axis=0)
    g_op = np.concatenate(b3_op_list, axis=0)
    g_w_src = np.concatenate(b3_w_list, axis=0)
    del b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list

    # 2. Load ALL 3-Ply + CRN-2T multi-move checker turns (MAX_K = 6!)
    turn_ob_blocks, turn_meq_blocks, turn_offs_list, turn_octx_list, turn_w_list = [], [], [], [], []
    val_3p_turns: dict | None = None
    trn_3p_turns: dict | None = None

    def load_clean_sib_npz(path: Path):
        d = np.load(path)
        cb = np.array(d["cand_boards"], dtype=np.int8)
        opp_b = flip_boards_np(cb)
        meq = np.array(d["mover_eq"], dtype=np.float32)
        offs = np.array(d["offsets"], dtype=np.int32)
        tctx = np.array(d["turn_ctx"], dtype=np.int16)
        octx = tctx.copy()
        octx[:, 1] = np.array([0, 2, 1], dtype=np.int16)[tctx[:, 1]]
        octx[:, 2] = tctx[:, 3]
        octx[:, 3] = tctx[:, 2]
        cl = is_clean_both_orientations(opp_b, forb_v)
        if not bool(cl.all()):
            k_ob, k_eq, k_oc, k_ln = [], [], [], []
            for t in range(len(tctx)):
                s0_i, s1_i = int(offs[t]), int(offs[t + 1])
                if (s1_i - s0_i) >= 2 and bool(cl[s0_i:s1_i].all()):
                    k_ob.append(opp_b[s0_i:s1_i])
                    k_eq.append(meq[s0_i:s1_i])
                    k_oc.append(octx[t])
                    k_ln.append(s1_i - s0_i)
            opp_b = np.concatenate(k_ob, axis=0)
            meq = np.concatenate(k_eq, axis=0)
            octx = np.array(k_oc, dtype=np.int16)
            offs = np.zeros(len(k_ln) + 1, dtype=np.int32)
            offs[1:] = np.cumsum(k_ln, dtype=np.int32)
        return opp_b, meq, offs, octx

    def make_turn_eval_slice(ob_s: np.ndarray, eq_s: np.ndarray, of_s: np.ndarray, oc_s: np.ndarray) -> dict:
        rep_oc = np.repeat(oc_s, of_s[1:] - of_s[:-1], axis=0)
        o_can_d = (
            (rep_oc[:, 1] != 2)
            & ((rep_oc[:, 5] == 0) | (rep_oc[:, 0] < rep_oc[:, 5]))
            & ((rep_oc[:, 2] == 0) | (((rep_oc[:, 4] & 1) == 0) & (rep_oc[:, 2] > rep_oc[:, 0])))
        ).astype(np.uint8)
        vx, vbnd, _ = bgbot_cpp.encode_dcfn_v4_batch(ob_s, rep_oc, o_can_d, False, 28, IN_DIM_V4)
        vg51, vreg = bgbot_cpp.encode_dcfn_v6_boards_batch(ob_s, 28, kc, kr)
        is_pu_t = (oc_s[:, 2] == 0) & ((oc_s[:, 4] & 6) == 2) & ((oc_s[:, 5] == 64) | (oc_s[:, 5] == 0))
        return {
            "emb28": boards_i8_to_emb28_gpu(torch.from_numpy(ob_s).to(device)),
            "glob51": torch.from_numpy(np.ascontiguousarray(vg51)).to(device),
            "reg_i64": torch.from_numpy(vreg.astype(np.int64)).to(device),
            "ctx23": torch.from_numpy(np.ascontiguousarray(vx[:, 297:320])).to(device),
            "bnd": torch.from_numpy(vbnd).to(device),
            "meq": eq_s.copy(),
            "offs": of_s.copy(),
            "is_prim_unl": is_pu_t.copy(),
        }

    extra_p = AWS_CORPUS_V2 / "sibling_3p_turns.npz"
    if extra_p.is_file():
        ob0, eq0, of0, oc0 = load_clean_sib_npz(extra_p)
        turn_ob_blocks.append(ob0)
        turn_meq_blocks.append(eq0)
        turn_offs_list.append(of0)
        turn_octx_list.append(oc0)
        turn_w_list.append(np.full(len(oc0), 0.50, dtype=np.float32))

    for idx_d, (ddir, _dw, turn_w) in enumerate(dagger_dirs):
        ob_i, eq_i, of_i, oc_i = load_clean_sib_npz(ddir / "sibling_3p_turns.npz")
        if idx_d == len(dagger_dirs) - 1 and len(oc_i) > 48_000:
            c_tr = int(of_i[16_000])
            trn_3p_turns = make_turn_eval_slice(ob_i[:c_tr], eq_i[:c_tr], of_i[:16_001], oc_i[:16_000])

            split_t = len(oc_i) - 16_000
            split_c = int(of_i[split_t])
            val_3p_turns = make_turn_eval_slice(ob_i[split_c:], eq_i[split_c:], of_i[split_t:] - split_c, oc_i[split_t:])
            ob_i = ob_i[:split_c]
            eq_i = eq_i[:split_c]
            of_i = of_i[: split_t + 1]
            oc_i = oc_i[:split_t]
        turn_ob_blocks.append(ob_i)
        turn_meq_blocks.append(eq_i)
        turn_offs_list.append(of_i)
        turn_octx_list.append(oc_i)
        turn_w_list.append(np.full(len(oc_i), turn_w, dtype=np.float32))

    crn_and_sib = build_crn_and_dead_sibling_turns(rng, forb_v, n_extra_sib_turns=0)
    if len(crn_and_sib["turn_w"]) > 0:
        turn_ob_blocks.append(crn_and_sib["opp_boards"])
        turn_meq_blocks.append(crn_and_sib["mover_eq"])
        turn_offs_list.append(crn_and_sib["offsets"])
        turn_octx_list.append(crn_and_sib["opp_ctx"])
        turn_w_list.append(np.full(len(crn_and_sib["turn_w"]), 3.60, dtype=np.float32))

    all_sib_ob = np.concatenate(turn_ob_blocks, axis=0)
    all_sib_meq = np.concatenate(turn_meq_blocks, axis=0)
    all_sib_octx = np.concatenate(turn_octx_list, axis=0)
    all_sib_tw = np.concatenate(turn_w_list, axis=0)
    merged_lens = [offs[1:] - offs[:-1] for offs in turn_offs_list]
    all_turn_lens = np.concatenate(merged_lens, axis=0).astype(np.int64)
    all_turn_offs = np.zeros(len(all_turn_lens) + 1, dtype=np.int64)
    all_turn_offs[1:] = np.cumsum(all_turn_lens, dtype=np.int64)
    del turn_ob_blocks, turn_meq_blocks, turn_offs_list, turn_octx_list, turn_w_list, crn_and_sib

    bdb_boards, bdb_probs5 = generate_exact_bearoff_pool(rng, bdb, forb_v, n_target=240_000)
    bdb_excl6 = probs5_roller_to_excl6_roller(bdb_probs5)
    ro_dead_boards, ro_dead_excl6 = load_rollout_dead_slice(rng, forb_v, n_target=760_000)

    # 3. Auxiliary 78-Way Dataset
    rp_tkm = rp_htk == 1
    rp_tk_c = make_take_ctx_i16(rp_ctx[rp_tkm])
    ro_b = np.concatenate([rp_b, rp_b[rp_tkm], rp_b[rp_tkm]], axis=0)
    ro_c = np.concatenate([rp_ctx, rp_tk_c, rp_ctx[rp_tkm]], axis=0)
    ro_ica = np.concatenate([
        np.zeros(len(rp_b), dtype=np.uint8),
        np.zeros(int(rp_tkm.sum()), dtype=np.uint8),
        np.ones(int(rp_tkm.sum()), dtype=np.uint8),
    ], axis=0)
    ro_p78 = np.concatenate([rp_nd78, rp_tk78[rp_tkm], rp_opt78[rp_tkm]], axis=0)
    out_x_np, _, out_msk_np = bgbot_cpp.encode_dcfn_v4_batch(ro_b, ro_c, ro_ica, True, 28, IN_DIM_V4)
    out_g51_np, out_reg_np = bgbot_cpp.encode_dcfn_v6_boards_batch(ro_b, 28, kc, kr)
    aux78_gpu = {
        "boards_i8": torch.from_numpy(ro_b).to(device),
        "glob51": torch.from_numpy(out_g51_np.astype(np.float16)).to(device),
        "reg_i64": torch.from_numpy(out_reg_np.astype(np.int64)).to(device),
        "ctx23": torch.from_numpy(out_x_np[:, 297:320].astype(np.float16)).to(device),
        "p78": torch.from_numpy(np.clip(ro_p78, 0.0, 1.0)).to(device),
        "msk": torch.from_numpy(out_msk_np.astype(bool)).to(device),
    }
    del out_x_np, out_msk_np, out_g51_np, out_reg_np

    # 4. Deduplicate ALL unique roller boards & build compact O(1) float16[N, 51] + uint8[N] Host Table (~8.4 GB!)
    t_dedup = time.perf_counter()
    board_blocks = [g_boards, bdb_boards, ro_dead_boards, all_sib_ob]
    blk_lens = [len(x) for x in board_blocks]
    cat_b = np.concatenate(board_blocks, axis=0)
    del g_boards, all_sib_ob
    u_v, inv_all = np.unique(boards_to_void26(cat_b), return_inverse=True)
    u_boards_i8 = np.frombuffer(u_v.tobytes(), dtype=np.int8).reshape(-1, 26).copy()
    del cat_b, u_v

    leak_cnt = int((~is_clean_both_orientations(u_boards_i8, forb_v)).sum())
    assert leak_cnt == 0, f"CRITICAL benchmark leak detected: {leak_cnt}"

    n_unique = len(u_boards_i8)
    u_glob87_f16 = np.empty((n_unique, 87), dtype=np.float16)
    u_h20_u8 = np.empty((n_unique,), dtype=np.uint8)
    u_regime_u8 = np.empty((n_unique,), dtype=np.uint8)
    u_lim2 = np.empty((n_unique, 2), dtype=np.float32)

    enc_chunk = 1_500_000
    for s in range(0, n_unique, enc_chunk):
        e = min(n_unique, s + enc_chunk)
        sub_g112, sub_reg = bgbot_cpp.encode_dcfn_v6_boards_batch(u_boards_i8[s:e], 28, kc, kr)
        u_glob87_f16[s:e] = sub_g112[:, :87].astype(np.float16)
        is_r_sub = sub_g112[:, 0] > 0.5
        h20_sub = np.argmax(sub_g112[:, 87:107], axis=1).astype(np.uint8)
        u_h20_u8[s:e] = np.where(is_r_sub, np.uint8(255), h20_sub)
        u_regime_u8[s:e] = sub_reg
        u_lim2[s:e] = 1.0 + 2.0 * sub_g112[:, 3:5]
        del sub_g112, sub_reg

    reg_counts = np.bincount(u_regime_u8, minlength=kt)
    print(f"  Unique-board {kt}-specialist counts:", {int(k): int(reg_counts[k]) for k in range(kt)}, flush=True)

    b_offs = np.cumsum([0] + blk_lens)
    id_g = inv_all[b_offs[0] : b_offs[1]].astype(np.int32)
    id_bdb = inv_all[b_offs[1] : b_offs[2]].astype(np.int32)
    id_ro_dead = inv_all[b_offs[2] : b_offs[3]].astype(np.int32)
    id_sib = inv_all[b_offs[3] : b_offs[4]].astype(np.int32)
    del inv_all

    MAX_K = 6
    t_bids_np, t_meq_np, t_msk_np, t_octx_np, t_tw_src = _pack_turns_fast(
        id_sib, all_sib_meq, all_turn_offs, all_sib_octx, all_sib_tw, max_k=MAX_K
    )
    del id_sib, all_sib_meq, all_turn_offs, all_sib_octx, all_sib_tw
    n_turns = len(t_bids_np)

    # Walker-Vose Alias Tables with gentle 1.65x tactical boost on rare backgame/containment/Snake/Massive regimes 13..19
    gap01 = np.maximum(0.0, t_meq_np[:, 0] - t_meq_np[:, 1])
    diff_mult = np.where(
        (gap01 >= 0.0005) & (gap01 <= 0.140),
        1.55,
        np.where((gap01 > 0.140) & (gap01 <= 0.300), 1.05, 0.72),
    ).astype(np.float32)
    t_h20 = u_h20_u8[t_bids_np[:, 0]]
    is_contact_t = t_h20 < 20
    is_rare_tac_t = (t_h20 >= 13) & (t_h20 <= 19)
    is_prim_unl_t = (
        (t_octx_np[:, 2] == 0)
        & ((t_octx_np[:, 4] & 6) == 2)
        & ((t_octx_np[:, 5] == 64) | (t_octx_np[:, 5] == 0))
    )
    is_centered_jac_t = is_prim_unl_t & (t_octx_np[:, 1] == 0)
    turn_alias_p, turn_alias_idx = build_alias_table(
        t_tw_src
        * diff_mult
        * np.where(is_rare_tac_t, 1.75, np.where(is_contact_t, 1.15, 0.95))
        * np.where(is_centered_jac_t, 1.45, np.where(is_prim_unl_t, 1.25, 1.00))
    )
    del gap01, diff_mult, t_h20, is_contact_t, is_rare_tac_t, is_prim_unl_t, is_centered_jac_t, t_tw_src

    alp_g, bet_g, bev_g, true_dt_g = compute_dt_affine_and_true_dt(g_ctx, g_htk, g_tk)
    close_take_side = (g_htk == 1) & (true_dt_g >= 0.78) & (true_dt_g <= 1.00)
    close_pass_side = (g_htk == 1) & (true_dt_g > 1.00) & (true_dt_g <= 1.22)
    n_ct = max(1, int(close_take_side.sum()))
    n_cp = max(1, int(close_pass_side.sum()))
    pass_balance_ratio = float(np.clip(n_ct / n_cp, 0.75, 1.55))
    in_dbl_bdy = (g_htk == 1) & (~(close_take_side | close_pass_side)) & (np.abs(np.minimum(1.0, true_dt_g) - g_nd) < 0.16)
    cube_bdy_mult = np.where(
        close_take_side,
        2.05,
        np.where(close_pass_side, 2.05 * pass_balance_ratio, np.where(in_dbl_bdy, 1.55, 0.85)),
    ).astype(np.float32)
    is_prim_unl_g = (
        (g_ctx[:, 2] == 0)
        & ((g_ctx[:, 4] & 6) == 2)
        & ((g_ctx[:, 5] == 64) | (g_ctx[:, 5] == 0))
    )
    g_h20 = u_h20_u8[id_g]
    is_rare_tac_g = (g_h20 >= 13) & (g_h20 <= 19)
    dec_alias_p, dec_alias_idx = build_alias_table(
        g_w_src * cube_bdy_mult * np.where(is_prim_unl_g, 1.35, 1.00) * np.where(is_rare_tac_g, 1.65, 1.00)
    )
    del close_take_side, close_pass_side, in_dbl_bdy, cube_bdy_mult, is_prim_unl_g, g_h20, is_rare_tac_g, g_w_src, true_dt_g

    # 5. Deduplicated Context23 Lookup Table
    g_tk_ctx = make_take_ctx_i16(g_ctx)
    t_can_dbl = (
        (t_octx_np[:, 1] != 2)
        & ((t_octx_np[:, 5] == 0) | (t_octx_np[:, 0] < t_octx_np[:, 5]))
        & ((t_octx_np[:, 2] == 0) | (((t_octx_np[:, 4] & 1) == 0) & (t_octx_np[:, 2] > t_octx_np[:, 0])))
    ).astype(np.int16).reshape(-1, 1)
    all_ci7 = np.vstack([
        np.hstack([g_ctx, np.zeros((len(g_ctx), 1), dtype=np.int16)]),
        np.hstack([g_tk_ctx, np.zeros((len(g_tk_ctx), 1), dtype=np.int16)]),
        np.hstack([g_ctx, np.ones((len(g_ctx), 1), dtype=np.int16)]),
        np.hstack([t_octx_np, t_can_dbl]),
    ])
    del t_can_dbl
    ci_v = np.ascontiguousarray(all_ci7).view(np.dtype((np.void, 14))).ravel()
    uv_c, inv_c = np.unique(ci_v, return_inverse=True)
    del all_ci7, ci_v
    uci = uv_c.view(np.int16).reshape(-1, 7)
    dummy_b = np.zeros((len(uci), 26), dtype=np.int8)
    dummy_b[:, 6] = 15
    dummy_b[:, 19] = -15
    ux_c, _, _ = bgbot_cpp.encode_dcfn_v4_batch(dummy_b, uci[:, :6], uci[:, 6].astype(np.uint8), False, 4, IN_DIM_V4)
    ctx_table_g = torch.from_numpy(np.ascontiguousarray(ux_c[:, IN_BOARD_DIM_320:], dtype=np.float32)).to(device)

    n_gd = len(g_ctx)
    cid_g_nd = inv_c[0 : n_gd].astype(np.int32)
    cid_g_tk = inv_c[n_gd : 2 * n_gd].astype(np.int32)
    cid_g_op = inv_c[2 * n_gd : 3 * n_gd].astype(np.int32)
    cid_t_op = inv_c[3 * n_gd : 3 * n_gd + n_turns].astype(np.int32)
    del inv_c

    _, bnd_g_nd, _ = bgbot_cpp.encode_direct_context_batch(g_ctx, u_lim2[id_g], 24)
    _, bnd_g_tk, _ = bgbot_cpp.encode_direct_context_batch(g_tk_ctx, u_lim2[id_g], 24)
    bnd_g_op = bnd_g_nd
    del g_tk_ctx, g_ctx

    t_bnd_np = np.empty((n_turns, MAX_K, 2), dtype=np.float16)
    tb_chunk = 400_000
    for s in range(0, n_turns, tb_chunk):
        e = min(n_turns, s + tb_chunk)
        fb = t_bids_np[s:e].reshape(-1)
        fc = np.repeat(t_octx_np[s:e], MAX_K, axis=0)
        _, fbnd, _ = bgbot_cpp.encode_direct_context_batch(fc, u_lim2[fb], 24)
        t_bnd_np[s:e] = fbnd.astype(np.float16).reshape(e - s, MAX_K, 2)
        del fb, fc, fbnd
    del t_octx_np, u_lim2

    gold_meta_gpu = {
        "cid_nd": torch.from_numpy(cid_g_nd).to(device),
        "cid_tk": torch.from_numpy(cid_g_tk).to(device),
        "cid_op": torch.from_numpy(cid_g_op).to(device),
        "bnd_nd": torch.from_numpy(bnd_g_nd.astype(np.float16)).to(device),
        "bnd_tk": torch.from_numpy(bnd_g_tk.astype(np.float16)).to(device),
        "bnd_op": torch.from_numpy(bnd_g_op.astype(np.float16)).to(device),
        "nd": torch.from_numpy(g_nd).to(device),
        "tk": torch.from_numpy(g_tk).to(device),
        "op": torch.from_numpy(g_op).to(device),
        "htk": torch.from_numpy(g_htk.astype(bool)).to(device),
        "alp": torch.from_numpy(alp_g).to(device),
        "bet": torch.from_numpy(bet_g).to(device),
        "bev": torch.from_numpy(bev_g).to(device),
    }
    turns_meta_gpu = {
        "meq": torch.from_numpy(t_meq_np).to(device),
        "msk": torch.from_numpy(t_msk_np).to(device),
        "cid": torch.from_numpy(cid_t_op).to(device),
        "bnd": torch.from_numpy(t_bnd_np).to(device),
    }
    del t_meq_np, t_bnd_np, cid_g_nd, cid_g_tk, cid_g_op, cid_t_op
    bdb_excl6_g = torch.from_numpy(bdb_excl6).to(device)
    ro_dead_excl6_g = torch.from_numpy(ro_dead_excl6).to(device)
    dead_ctx23_g, dead_pay6_g = precompute_dead_context_payoffs_320(device)

    pair_i_list, pair_j_list, pair_is_top1 = [], [], []
    for i in range(MAX_K):
        for j in range(i + 1, MAX_K):
            pair_i_list.append(i)
            pair_j_list.append(j)
            pair_is_top1.append(i == 0)
    pair_i_g = torch.tensor(pair_i_list, dtype=torch.int64, device=device)
    pair_j_g = torch.tensor(pair_j_list, dtype=torch.int64, device=device)
    pair_top1_g = torch.tensor(pair_is_top1, dtype=torch.bool, device=device)

    host_ram_gb = (u_boards_i8.nbytes + u_glob87_f16.nbytes + u_h20_u8.nbytes + u_regime_u8.nbytes) / (1024**3)
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"  Prepared {n_unique:,} unique zero-leakage boards ({time.perf_counter()-t_dedup:.1f}s, pass_bal={pass_balance_ratio:.2f}) | "
        f"gold_3p_dec={n_gd:,}, gold_3p_turns={n_turns:,} | HostTable={host_ram_gb:.2f} GiB, GPU_VRAM={vram_gb:.2f} GiB",
        flush=True,
    )

    model = make_model()
    tag = args.tag
    log_path = ARTIFACTS_DIR / f"s13_{tag}_log.json"
    phase_a_pt = ARTIFACTS_DIR / f"s13_{tag}_phaseA.pt"
    best_pt = ARTIFACTS_DIR / f"s13_{tag}_best_plain.pt"
    ema_final_pt = ARTIFACTS_DIR / f"s13_{tag}_ema_final_plain.pt"
    swa_pt = ARTIFACTS_DIR / f"s13_{tag}_swa_plain.pt"
    history: list[dict] = []
    best_val3p_score = 1e9

    @torch.no_grad()
    def eval_turn_slice(plain_model: RoutedDcfnV6Torch, sl: dict | None, prim_unl_only: bool = True) -> float:
        if sl is None:
            return -1.0
        eb, gb, rb, cb, bb = sl["emb28"], sl["glob51"], sl["reg_i64"], sl["ctx23"], sl["bnd"]
        preds = []
        for s in range(0, len(eb), 32768):
            e = min(len(eb), s + 32768)
            raw = plain_model.forward_val(eb[s:e], gb[s:e], rb[s:e], cb[s:e])
            preds.append((-torch.clamp(raw, min=bb[s:e, 0], max=bb[s:e, 1])).cpu().numpy())
        p_all = np.concatenate(preds, axis=0)
        v_eq, v_of, pu_m = sl["meq"], sl["offs"], sl.get("is_prim_unl")
        err_sum = 0.0
        n_nontriv = 0
        for t in range(len(v_of) - 1):
            if prim_unl_only and pu_m is not None and not bool(pu_m[t]):
                continue
            a0, a1 = int(v_of[t]), int(v_of[t + 1])
            teq = v_eq[a0:a1]
            if float(teq.max() - teq.min()) <= 1e-6:
                continue
            pick = int(np.argmax(p_all[a0:a1]))
            err_sum += max(0.0, float(teq.max() - teq[pick]))
            n_nontriv += 1
        return 500.0 * err_sum / max(1, n_nontriv)

    @torch.no_grad()
    def eval_cube_slice(plain_model: RoutedDcfnV6Torch, sl: dict | None, prim_unl_only: bool = True) -> float:
        if sl is None:
            return -1.0
        eb, gb, rb = sl["emb28"], sl["glob51"], sl["reg_i64"]
        hr, ph, er = plain_model.encode_board_summary(eb, gb, rb)
        r_nd, _ = plain_model.readout_ctx_from_summary(hr, ph, er, sl["ctx_nd"], need_out78=False)
        r_tk, _ = plain_model.readout_ctx_from_summary(hr, ph, er, sl["ctx_tk"], need_out78=False)
        p_nd = torch.clamp(r_nd, min=sl["bnd_nd"][:, 0], max=sl["bnd_nd"][:, 1]).cpu().numpy()
        p_tk = torch.clamp(r_tk, min=sl["bnd_tk"][:, 0], max=sl["bnd_tk"][:, 1]).cpu().numpy()
        p_dt = np.where(sl["bev"] & (p_tk < 0.0), 4.0 * p_tk, sl["alp"] * p_tk + sl["bet"])
        t_nd, t_dt = sl["nd"], sl["true_dt"]
        if prim_unl_only and sl.get("is_prim_unl") is not None:
            m = sl["is_prim_unl"]
            p_nd, p_dt, t_nd, t_dt = p_nd[m], p_dt[m], t_nd[m], t_dt[m]
        t_offer, p_offer = np.minimum(1.0, t_dt), np.minimum(1.0, p_dt)
        pred_dbl = p_offer > p_nd
        dbl_err = np.where(pred_dbl, np.maximum(0.0, t_nd - t_offer), np.maximum(0.0, t_offer - t_nd))
        tw_m = (t_offer - t_nd) > -0.15
        pred_tak = p_dt[tw_m] <= 1.0
        tak_err = np.where(pred_tak, np.maximum(0.0, t_dt[tw_m] - 1.0), np.maximum(0.0, 1.0 - t_dt[tw_m]))
        return 500.0 * float(dbl_err.sum() + tak_err.sum()) / max(1, len(dbl_err) + int(tw_m.sum()))

    def eval_and_record(plain_model: RoutedDcfnV6Torch, stage_tag: str, step_num: int, record_best: bool = True) -> dict:
        nonlocal best_val3p_score
        plain_model.eval()
        m = gpu_ev.evaluate(plain_model)
        v_chk = eval_turn_slice(plain_model, val_3p_turns, prim_unl_only=True)
        tr_chk = eval_turn_slice(plain_model, trn_3p_turns, prim_unl_only=True)
        v_cub = eval_cube_slice(plain_model, val_3p_cube, prim_unl_only=True)
        val_tot = 0.84 * v_chk + 0.16 * max(0.0, v_cub)
        is_best = False
        if record_best and v_chk > 0.0 and val_tot < best_val3p_score:
            best_val3p_score = val_tot
            is_best = True
            torch.save(plain_model.state_dict(), best_pt)
        torch.save(plain_model.state_dict(), ema_final_pt)

        m.update({
            "tag": stage_tag,
            "step": step_num,
            "shared_mode": plain_model.shared_mode,
            "ste_fp16": plain_model.ste_fp16,
            "trn3p_chk_pr": round(tr_chk, 3),
            "val3p_chk_pr": round(v_chk, 3),
            "val3p_cub_pr": round(v_cub, 3),
            "val3p_tot_pr": round(val_tot, 4),
            "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            "is_best": is_best,
        })
        history.append(m)
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        mk = " *BEST*" if is_best else ""
        print(
            f"  [{stage_tag} {step_num:5d}]{mk} ({m['elapsed_min']:.1f}m) "
            f"trn3P={tr_chk:.3f} | val3P={v_chk:.3f}(cub={v_cub:.3f}) | "
            f"Money1P={m['money_pr']:.3f} (Chk={m['money_chk_pr']:.3f}, Cub={m['money_cub_pr']:.3f}, "
            f"Dbl={m['money_dbl_pr']:.3f}, Tak={m['money_tak_pr']:.3f}, PureRace={m['purerace_chk_pr']:.3f}, BDB={m['bdb_zone_chk_pr']:.3f}) | "
            f"Match5={m['match5_pr']:.3f} | Snake={m['snake_pr_ro']:.2f}",
            flush=True,
        )
        return m

    dec_bs, bdb_bs, ro_bs, turn_bs, aux78_bs = args.dec_bs, 512, 512, args.turn_bs, 256
    n_bdb, n_ro_d, n_dctx, n_aux78 = len(id_bdb), len(id_ro_dead), len(dead_ctx23_g), len(aux78_gpu["p78"])
    skip_phase_a = bool(args.init_phase_a)
    total_steps_ab = args.phase_b_steps if skip_phase_a else (args.phase_a_steps + args.phase_b_steps)

    batch_q: queue.Queue = queue.Queue(maxsize=4)
    stop_ev = threading.Event()
    max_rows_step = dec_bs + bdb_bs + ro_bs + turn_bs * MAX_K
    n_ring = 8
    worker_rings = [
        [
            (
                torch.empty((max_rows_step, 26), dtype=torch.int8, pin_memory=(device.type == "cuda")),
                torch.empty((max_rows_step, 87), dtype=torch.float16, pin_memory=(device.type == "cuda")),
                torch.empty((max_rows_step,), dtype=torch.uint8, pin_memory=(device.type == "cuda")),
                torch.empty((max_rows_step,), dtype=torch.uint8, pin_memory=(device.type == "cuda")),
                torch.empty((dec_bs,), dtype=torch.int64, pin_memory=(device.type == "cuda")),
                torch.empty((bdb_bs,), dtype=torch.int64, pin_memory=(device.type == "cuda")),
                torch.empty((ro_bs,), dtype=torch.int64, pin_memory=(device.type == "cuda")),
                torch.empty((turn_bs,), dtype=torch.int64, pin_memory=(device.type == "cuda")),
            )
            for _ in range(n_ring)
        ]
        for _w in range(2)
    ]

    def prefetch_worker(worker_id: int, step_indices: range):
        try:
            local_rng = np.random.default_rng(29300000 + worker_id * 10007)
            my_ring = worker_rings[worker_id]
            for loc_i, _ in enumerate(step_indices):
                if stop_ev.is_set():
                    break
                b_buf, g87_buf, h20_buf, reg_buf, gi_buf, ki_buf, ri_buf, ti_buf = my_ring[loc_i % n_ring]
                gi, ki, ri, ti = gi_buf.numpy(), ki_buf.numpy(), ri_buf.numpy(), ti_buf.numpy()

                c_g = local_rng.integers(0, n_gd, size=dec_bs, dtype=np.int64)
                gi[:] = np.where(local_rng.random(dec_bs, dtype=np.float32) < dec_alias_p[c_g], c_g, dec_alias_idx[c_g])
                ki[:] = local_rng.integers(0, n_bdb, size=bdb_bs, dtype=np.int64)
                ri[:] = local_rng.integers(0, n_ro_d, size=ro_bs, dtype=np.int64)
                c_t = local_rng.integers(0, n_turns, size=turn_bs, dtype=np.int64)
                ti[:] = np.where(local_rng.random(turn_bs, dtype=np.float32) < turn_alias_p[c_t], c_t, turn_alias_idx[c_t])

                bids_trn = t_bids_np[ti][t_msk_np[ti]]
                all_bids = np.concatenate([id_g[gi], id_bdb[ki], id_ro_dead[ri], bids_trn], axis=0)
                n_tot = len(all_bids)
                np.take(u_boards_i8, all_bids, axis=0, out=b_buf[:n_tot].numpy())
                np.take(u_glob87_f16, all_bids, axis=0, out=g87_buf[:n_tot].numpy())
                np.take(u_h20_u8, all_bids, axis=0, out=h20_buf[:n_tot].numpy())
                np.take(u_regime_u8, all_bids, axis=0, out=reg_buf[:n_tot].numpy())
                batch_q.put((b_buf[:n_tot], g87_buf[:n_tot], h20_buf[:n_tot], reg_buf[:n_tot], gi_buf, ki_buf, ri_buf, ti_buf, len(bids_trn)))
        except BaseException as exc:
            batch_q.put(exc)

    th_list = []
    for wid in range(2):
        th = threading.Thread(target=prefetch_worker, args=(wid, range(wid, total_steps_ab, 2)), daemon=True)
        th.start()
        th_list.append(th)

    copy_stream = torch.cuda.Stream(device=device)
    alpha_kd = float(args.distill_weight) if teachers else 0.0

    def run_one_step(cur_model: RoutedDcfnV6Torch, opt_cur: torch.optim.Optimizer) -> float:
        q_item = batch_q.get(timeout=90.0)
        if isinstance(q_item, BaseException):
            raise q_item
        b_pin, g87_pin, h20_pin, reg_pin, gi_pin, ki_pin, ri_pin, ti_pin, n_trn_valid = q_item
        with torch.cuda.stream(copy_stream):
            b_g = b_pin.to(device, non_blocking=True)
            g87_g = g87_pin.to(device, non_blocking=True)
            h20_g = h20_pin.to(device, non_blocking=True)
            reg_g = reg_pin.to(device, non_blocking=True)
            gi = gi_pin.to(device, non_blocking=True)
            ki_idx = ki_pin.to(device, non_blocking=True)
            ri_idx = ri_pin.to(device, non_blocking=True)
            ti = ti_pin.to(device, non_blocking=True)
        torch.cuda.current_stream(device).wait_stream(copy_stream)

        opt_cur.zero_grad(set_to_none=True)
        cur_model.zero_pad_rows()

        oi = torch.randint(0, n_aux78, (aux78_bs,), device=device)
        b_aux = aux78_gpu["boards_i8"][oi]
        glob_aux = aux78_gpu["glob51"][oi].float()
        reg_aux = aux78_gpu["reg_i64"][oi]
        ctx_aux = aux78_gpu["ctx23"][oi].float()

        # Single-pass routed board trunk across ALL unique boards in the step (`[dec, bdb, ro, trn, aux]`)!
        emb_u = boards_i8_to_emb28_gpu(torch.cat([b_g, b_aux], dim=0))
        g112_main = reconstruct_glob112_gpu(g87_g, h20_g)
        glob_u = torch.cat([g112_main, glob_aux], dim=0)
        reg_u = torch.cat([reg_g.to(torch.long), reg_aux], dim=0)

        head_u, ph16_u, eff_reg_u = cur_model.encode_board_summary(emb_u, glob_u, reg_u)

        o1 = dec_bs
        o2 = o1 + bdb_bs
        o3 = o2 + ro_bs
        o4 = o3 + n_trn_valid

        head_dec, ph_dec, er_dec = head_u[:o1], ph16_u[:o1], eff_reg_u[:o1]
        head_bdb, ph_bdb, er_bdb = head_u[o1:o2], ph16_u[o1:o2], eff_reg_u[o1:o2]
        head_ro, ph_ro, er_ro = head_u[o2:o3], ph16_u[o2:o3], eff_reg_u[o2:o3]
        head_trn, ph_trn, er_trn = head_u[o3:o4], ph16_u[o3:o4], eff_reg_u[o3:o4]
        head_aux, ph_aux, er_aux = head_u[o4:], ph16_u[o4:], eff_reg_u[o4:]

        htk = gold_meta_gpu["htk"][gi]
        cnd_d = ctx_table_g[gold_meta_gpu["cid_nd"][gi]]
        ctk_h = ctx_table_g[gold_meta_gpu["cid_tk"][gi[htk]]]
        cop_h = ctx_table_g[gold_meta_gpu["cid_op"][gi[htk]]]
        head_dec_h, ph_dec_h, er_dec_h = head_dec[htk], ph_dec[htk], er_dec[htk]

        bnd_nd = gold_meta_gpu["bnd_nd"][gi].float()
        bnd_tk_h = gold_meta_gpu["bnd_tk"][gi[htk]].float()
        bnd_op_h = gold_meta_gpu["bnd_op"][gi[htk]].float()
        t_nd_gold = gold_meta_gpu["nd"][gi]
        t_tk_gold = gold_meta_gpu["tk"][gi[htk]]
        t_op_gold = gold_meta_gpu["op"][gi[htk]]
        alp_h, bet_h, bev_h = gold_meta_gpu["alp"][gi[htk]], gold_meta_gpu["bet"][gi[htk]], gold_meta_gpu["bev"][gi[htk]]

        dci_b = torch.randint(0, n_dctx, (bdb_bs,), device=device)
        ctx_bdb, pay_b = dead_ctx23_g[dci_b], dead_pay6_g[dci_b]
        q6_bdb = bdb_excl6_g[ki_idx]
        y_bdb = (q6_bdb * pay_b).sum(dim=-1)
        bnd_bdb = torch.stack([pay_b[:, 5], pay_b[:, 2]], dim=-1)

        dci_r = torch.randint(0, n_dctx, (ro_bs,), device=device)
        ctx_ro, pay_r = dead_ctx23_g[dci_r], dead_pay6_g[dci_r]
        q6_ro = ro_dead_excl6_g[ri_idx]
        y_ro = (q6_ro * pay_r).sum(dim=-1)
        bnd_ro = torch.stack([pay_r[:, 5], pay_r[:, 2]], dim=-1)

        tb_meq_gold = turns_meta_gpu["meq"][ti]
        tb_msk = turns_meta_gpu["msk"][ti]
        tb_c23 = ctx_table_g[turns_meta_gpu["cid"][ti]]
        tb_bnd = turns_meta_gpu["bnd"][ti].float()

        flat_msk = tb_msk.view(-1)
        valid_c23 = tb_c23.unsqueeze(1).expand(-1, MAX_K, -1).reshape(-1, 23)[flat_msk]
        valid_bnd = tb_bnd.view(-1, 2)[flat_msk]

        # Live 3-Model Stage 13 v5 Teacher Ensemble Distillation Targets (1.043 1P PR, 100% zero-leakage!)
        if alpha_kd > 0.0:
            with torch.no_grad():
                emb_dec = emb_u[:o1]
                emb_dec_h = emb_dec[htk]
                emb_trn = emb_u[o3:o4]
                g101_dec = glob112_to_v5_glob101_gpu(g112_main[:o1])
                g101_dec_h = g101_dec[htk]
                g101_trn = glob112_to_v5_glob101_gpu(g112_main[o3:o4])

                t_cat_emb = torch.cat([emb_dec, emb_dec_h, emb_dec_h, emb_trn], dim=0)
                t_cat_g101 = torch.cat([g101_dec, g101_dec_h, g101_dec_h, g101_trn], dim=0)
                t_cat_ctx = torch.cat([cnd_d, ctk_h, cop_h, valid_c23], dim=0)
                t_raw_ens = eval_v5_ensemble_raw(teachers, t_cat_emb, t_cat_g101, t_cat_ctx)

                k0 = len(emb_dec)
                k1 = k0 + len(emb_dec_h)
                k2 = k1 + len(emb_dec_h)
                r_nd_e = t_raw_ens[:k0]
                r_tk_e = t_raw_ens[k0:k1]
                r_op_e = t_raw_ens[k1:k2]
                r_mv_e = t_raw_ens[k2:]
                t_nd_ens = torch.where(torch.isfinite(r_nd_e), torch.clamp(r_nd_e, min=bnd_nd[:, 0], max=bnd_nd[:, 1]), t_nd_gold)
                t_tk_ens = torch.where(torch.isfinite(r_tk_e), torch.clamp(r_tk_e, min=bnd_tk_h[:, 0], max=bnd_tk_h[:, 1]), t_tk_gold)
                t_op_ens = torch.where(torch.isfinite(r_op_e), torch.clamp(r_op_e, min=bnd_op_h[:, 0], max=bnd_op_h[:, 1]), t_op_gold)
                t_mv_gold_flat = tb_meq_gold.view(-1)[flat_msk]
                t_mv_ens = torch.where(torch.isfinite(r_mv_e), -torch.clamp(r_mv_e, min=valid_bnd[:, 0], max=valid_bnd[:, 1]), t_mv_gold_flat)

                t_nd = alpha_kd * t_nd_ens + (1.0 - alpha_kd) * t_nd_gold
                t_tk_h = alpha_kd * t_tk_ens + (1.0 - alpha_kd) * t_tk_gold
                t_op_h = alpha_kd * t_op_ens + (1.0 - alpha_kd) * t_op_gold

                tb_meq_ens = torch.full_like(tb_meq_gold, -1e4)
                tb_meq_ens.view(-1)[flat_msk] = t_mv_ens
                tb_meq = torch.where(tb_msk, alpha_kd * tb_meq_ens + (1.0 - alpha_kd) * tb_meq_gold, tb_meq_gold)
        else:
            t_nd, t_tk_h, t_op_h, tb_meq = t_nd_gold, t_tk_gold, t_op_gold, tb_meq_gold

        m0 = len(head_dec)
        m1 = m0 + len(head_dec_h)
        m2 = m1 + len(head_dec_h)
        m3 = m2 + bdb_bs
        m4 = m3 + ro_bs
        m5 = m4 + n_trn_valid

        raw_all, _ = cur_model.readout_ctx_from_summary(
            torch.cat([head_dec, head_dec_h, head_dec_h, head_bdb, head_ro, head_trn], dim=0),
            torch.cat([ph_dec, ph_dec_h, ph_dec_h, ph_bdb, ph_ro, ph_trn], dim=0),
            torch.cat([er_dec, er_dec_h, er_dec_h, er_bdb, er_ro, er_trn], dim=0),
            torch.cat([cnd_d, ctk_h, cop_h, ctx_bdb, ctx_ro, valid_c23], dim=0),
            need_out78=False,
        )
        _, logits78_raw = cur_model.readout_ctx_from_summary(head_aux, ph_aux, er_aux, ctx_aux, need_out78=True)

        p_nd = torch.clamp(raw_all[:m0], min=bnd_nd[:, 0], max=bnd_nd[:, 1])
        p_tk = torch.clamp(raw_all[m0:m1], min=bnd_tk_h[:, 0], max=bnd_tk_h[:, 1])
        p_op = torch.clamp(raw_all[m1:m2], min=bnd_op_h[:, 0], max=bnd_op_h[:, 1])
        p_bdb = torch.clamp(raw_all[m2:m3], min=bnd_bdb[:, 0], max=bnd_bdb[:, 1])
        p_ro = torch.clamp(raw_all[m3:m4], min=bnd_ro[:, 0], max=bnd_ro[:, 1])
        v_moves_valid = -torch.clamp(raw_all[m4:m5], min=valid_bnd[:, 0], max=valid_bnd[:, 1])

        logits78 = logits78_raw.masked_fill(~aux78_gpu["msk"][oi], -1e9)
        log_q78 = F.log_softmax(logits78, dim=-1)
        loss_aux78 = (
            -(aux78_gpu["p78"][oi] * log_q78).sum(dim=-1)
            + 1.5 * (log_q78.exp() - aux78_gpu["p78"][oi]).square().sum(dim=-1)
        ).mean()

        # Auxiliary 6-class cubeless supervision on `[bdb, ro]` sharpens gammon/BG trunk features!
        g_br = glob_u[o1:o3]
        mw_br = 1.0 + 2.0 * g_br[:, 3]
        ml_br = 1.0 + 2.0 * g_br[:, 4]
        msk6_br = torch.stack(
            [
                torch.ones_like(mw_br, dtype=torch.bool),
                mw_br >= 1.5,
                mw_br >= 2.5,
                torch.ones_like(ml_br, dtype=torch.bool),
                ml_br >= 1.5,
                ml_br >= 2.5,
            ],
            dim=-1,
        )
        q6_br = torch.where(msk6_br, torch.cat([q6_bdb, q6_ro], dim=0), 0.0)
        q6_br = q6_br / q6_br.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        cl_log_br = cur_model.cubeless_logits_from_summary(head_u[o1:o3]).masked_fill(~msk6_br, -1e9)
        log_p6_br = F.log_softmax(cl_log_br, dim=-1)
        loss_cl6_aux = (-(q6_br * log_p6_br).sum(dim=-1) + 1.5 * (log_p6_br.exp() - q6_br).square().sum(dim=-1)).mean()

        loss_nd = scaled_quad_huber(p_nd, t_nd, delta=0.12, ref=0.020)
        loss_bdb = scaled_quad_huber(p_bdb, y_bdb, delta=0.08, ref=0.012)
        loss_ro_dead = scaled_quad_huber(p_ro, y_ro, delta=0.12, ref=0.018)

        t_nd_h = t_nd[htk]
        p_dt = torch.where(bev_h & (p_tk < 0.0), 4.0 * p_tk, alp_h * p_tk + bet_h)
        t_dt = torch.where(bev_h & (t_tk_h < 0.0), 4.0 * t_tk_h, alp_h * t_tk_h + bet_h)

        wtk = torch.where(
            (t_dt >= 0.76) & (t_dt <= 1.24),
            9.0,
            torch.where((t_dt >= 0.45) & (t_dt <= 1.55), 2.8, 0.70),
        )
        loss_tk = (wtk * scaled_quad_huber(p_tk, t_tk_h, delta=0.10, ref=0.018, reduction="none")).mean() / wtk.mean()

        p_offer, t_offer = torch.clamp(p_dt, max=1.0), torch.clamp(t_dt, max=1.0)
        loss_op = scaled_quad_huber(p_op, t_op_h, delta=0.12, ref=0.020)
        loss_op_cons = scaled_quad_huber(p_op, torch.maximum(p_nd[htk], p_offer).detach(), delta=0.08, ref=0.015)

        w_dbl = torch.where((t_offer - t_nd_h).abs() < 0.15, 6.0, 0.85)
        loss_dbl_m = (
            w_dbl * scaled_quad_huber(p_offer - p_nd[htk], t_offer - t_nd_h, delta=0.10, ref=0.018, reduction="none")
        ).mean() / w_dbl.mean()

        tk_zone = (t_dt >= 0.65) & (t_dt <= 1.35)
        if tk_zone.any():
            td_z, pd_z = t_dt[tk_zone], p_dt[tk_zone]
            is_tk_side = td_z <= 1.0
            w_tak = torch.where((td_z - 1.0).abs() < 0.16, 8.5, 2.0)
            loss_tak_m = (
                w_tak * scaled_quad_huber(1.0 - pd_z, 1.0 - td_z, delta=0.10, ref=0.016, reduction="none")
            ).mean() / w_tak.mean()

            tak_regret = (td_z - 1.0).abs()
            wrong_dir = torch.where(is_tk_side, pd_z - 1.0, 1.0 - pd_z)
            loss_tak_soft_pr = (tak_regret * torch.sigmoid(wrong_dir / 0.015)).mean() * 14.0

            close_bdy = (td_z - 1.0).abs() < 0.15
            loss_tak_bias = (
                (((pd_z[close_bdy] - td_z[close_bdy]).mean()).square() * 8.0)
                if int(close_bdy.sum().item()) >= 8
                else (p_nd.sum() * 0.0)
            )
        else:
            loss_tak_m = loss_tak_soft_pr = loss_tak_bias = p_nd.sum() * 0.0

        pred_mat = torch.full((turn_bs, MAX_K), -1e4, dtype=torch.float32, device=device)
        pred_mat.view(-1)[flat_msk] = v_moves_valid

        p_pairs = pred_mat[:, pair_i_g] - pred_mat[:, pair_j_g]
        t_pairs = (tb_meq[:, pair_i_g] - tb_meq[:, pair_j_g]).clamp(min=0.0)
        m_pairs = tb_msk[:, pair_i_g] & tb_msk[:, pair_j_g]

        pair_w = torch.where(
            pair_top1_g.unsqueeze(0),
            torch.where(t_pairs <= 0.150, 6.2, torch.where(t_pairs <= 0.340, 2.2, 0.80)),
            torch.where(t_pairs <= 0.150, 1.35, 0.45),
        )
        pair_err = scaled_quad_huber(p_pairs, t_pairs, delta=0.14, ref=0.018, reduction="none")
        loss_pairs_all = (pair_w[m_pairs] * pair_err[m_pairs]).mean() / pair_w[m_pairs].mean()

        reg_mat = torch.where(tb_msk, (tb_meq[:, 0:1] - tb_meq).clamp(min=0.0), torch.zeros_like(tb_meq))
        loss_soft_pr = (
            0.55 * (F.softmax(pred_mat / 0.014, dim=-1) * reg_mat).sum(dim=-1).mean()
            + 0.45 * (F.softmax(pred_mat / 0.007, dim=-1) * reg_mat).sum(dim=-1).mean()
        ) * 21.0
        loss_move_lvl = scaled_quad_huber(v_moves_valid, tb_meq.view(-1)[flat_msk], delta=0.14, ref=0.020)

        cls = float(args.cube_loss_scale)
        loss = (
            (0.95 * cls) * loss_nd
            + (1.75 * cls) * loss_tk
            + (1.00 * cls) * loss_op
            + 0.25 * loss_op_cons
            + (1.45 * cls) * loss_dbl_m
            + (2.20 * cls) * loss_tak_m
            + (1.15 * cls) * loss_tak_soft_pr
            + (1.00 * cls) * loss_tak_bias
            + 1.05 * loss_bdb
            + 0.85 * loss_ro_dead
            + 6.60 * loss_pairs_all
            + 1.85 * loss_soft_pr
            + 1.35 * loss_move_lvl
            + 0.05 * loss_aux78
            + 0.10 * loss_cl6_aux
        )
        loss_val = float(loss.item())
        if not np.isfinite(loss_val):
            print("    [WARN] Non-finite loss encountered; skipping optimizer step!", flush=True)
            opt_cur.zero_grad(set_to_none=True)
            return 0.0
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(cur_model.parameters(), 2.0).item())
        if not np.isfinite(gn):
            print("    [WARN] Non-finite grad_norm encountered; skipping optimizer step!", flush=True)
            opt_cur.zero_grad(set_to_none=True)
            return loss_val
        opt_cur.step()
        cur_model.zero_pad_rows()
        return loss_val

    try:
        # =====================================================================
        # PHASE A: Shared Contact Foundation + Shared Pure-Race Foundation
        # =====================================================================
        if skip_phase_a:
            p_init = Path(args.init_phase_a)
            assert p_init.is_file(), f"Missing --init-phase-a checkpoint: {p_init}"
            print(f"\n  --- Warm-Starting Multi-Stem ({kcs}c+{krs}r) from Phase-A Checkpoint: {p_init.name} ---", flush=True)
            sd_init = torch.load(p_init, map_location=device, weights_only=True)
            model.load_from_legacy_phase_a(sd_init)
            model.shared_mode = False
            model.ste_fp16 = False
            model.drop_prob = 0.0
            ema_net = copy.deepcopy(model).eval()
            for p in ema_net.parameters():
                p.requires_grad_(False)
            torch.save(ema_net.state_dict(), phase_a_pt)
            phaseA_anchor = copy.deepcopy(ema_net).eval()
            for p in phaseA_anchor.parameters():
                p.requires_grad_(False)
            eval_and_record(ema_net, "v6_phaseB_warmstart_init", 0, record_best=True)
        else:
            model.shared_mode = True
            model.ste_fp16 = False
            model.drop_prob = 0.0
            ema_net = copy.deepcopy(model).eval()
            for p in ema_net.parameters():
                p.requires_grad_(False)

            decay_a, nodecay_a = [], []
            for name, p in model.named_parameters():
                if p.ndim >= 2 and "emb" not in name and not name.endswith("_b"):
                    decay_a.append(p)
                else:
                    nodecay_a.append(p)
            opt_a = torch.optim.AdamW(
                [{"params": decay_a, "weight_decay": 1.0e-4}, {"params": nodecay_a, "weight_decay": 0.0}],
                lr=args.lr_a,
            )
            warm_a = min(800, max(200, args.phase_a_steps // 20))
            r_end_a = args.lr_a_end / args.lr_a
            sched_a = torch.optim.lr_scheduler.LambdaLR(
                opt_a,
                lr_lambda=lambda si: (float(si + 1) / float(warm_a))
                if si < warm_a
                else float(
                    r_end_a + (1.0 - r_end_a) * 0.5 * (1.0 + np.cos(np.pi * float(si - warm_a) / max(1, args.phase_a_steps - warm_a)))
                ),
            )

            print(f"\n  --- Phase A: Shared Foundation ({args.phase_a_steps} steps, lr={args.lr_a:.1e}->{args.lr_a_end:.1e}) ---", flush=True)
            model.train()
            loss_acc = 0.0
            for st in range(1, args.phase_a_steps + 1):
                loss_acc += run_one_step(model, opt_a)
                sched_a.step()
                cur_decay = min(0.9992, 1.0 - 1.0 / (30.0 + st))
                update_ema(ema_net, model, cur_decay)
                ema_net.zero_pad_rows()

                if st == 500 or st % args.eval_every == 0 or st == args.phase_a_steps:
                    denom = 500 if st == 500 else min(args.eval_every, st)
                    print(
                        f"    [PhaseA] step {st:5d}/{args.phase_a_steps}: avg_loss={loss_acc/denom:.5f}, lr={sched_a.get_last_lr()[0]:.2e}",
                        flush=True,
                    )
                    loss_acc = 0.0
                    eval_and_record(ema_net, "v6_phaseA_shared_ema", st, record_best=False)

            # Clone Phase-A foundation to all stems & specialists (`0.0000` discontinuity!)
            ema_net.clone_shared_to_specialists()
            ema_net.shared_mode = False
            torch.save(ema_net.state_dict(), phase_a_pt)
            model.load_state_dict(ema_net.state_dict())
            model.shared_mode = False

            phaseA_anchor = copy.deepcopy(ema_net).eval()
            for p in phaseA_anchor.parameters():
                p.requires_grad_(False)

            print(f"\n  --- Cloned Phase-A Shared Foundation -> {kcs}c+{krs}r Stems & {kt} Specialists (verifying 0.000 discontinuity) ---", flush=True)
            eval_and_record(ema_net, "v6_phaseB_cloned_init", 0, record_best=True)

        # =====================================================================
        # PHASE B: Multi-Stem + Specialist Routed Specialization + Anchor-L2 + Late INT8/FP16 QAT + SWA
        # =====================================================================
        stem_names = {"cont_emb_w", "cont_glob_w", "cont_glob_b", "race_emb_w", "race_glob_w", "race_glob_b"}
        g_spec, g_stem = [], []
        anchor_pairs: list[tuple[str, torch.Tensor, torch.Tensor, int]] = []
        dict_anc = dict(phaseA_anchor.named_parameters())

        for name, p in model.named_parameters():
            if name in stem_names:
                g_stem.append(p)
                anchor_pairs.append((name, p, dict_anc[name], 1))
            else:
                g_spec.append(p)
                anchor_pairs.append((name, p, dict_anc[name], 0))

        # Per-regime anchor vector: stronger anchor on rare tactical regimes!
        wd_vec_kc = torch.full((kc, 1, 1), args.anchor_common, dtype=torch.float32, device=device)
        wd_vec_kt = torch.full((kt, 1, 1), args.anchor_common, dtype=torch.float32, device=device)
        if kc == 32:
            wd_vec_kc[25:32] = args.anchor_rare
            wd_vec_kt[25:32] = args.anchor_rare
        elif kc == 20:
            wd_vec_kc[13:20] = args.anchor_rare
            wd_vec_kt[13:20] = args.anchor_rare
        elif kc >= 8:
            wd_vec_kc[kc - 4 : kc] = args.anchor_rare
            wd_vec_kt[kc - 4 : kc] = args.anchor_rare

        opt_b = torch.optim.AdamW(
            [
                {"params": g_spec, "lr": args.lr_b_spec, "weight_decay": 0.0},
                {"params": g_stem, "lr": args.lr_b_stem, "weight_decay": 0.0},
            ]
        )
        warm_b = min(1500, max(200, args.phase_b_steps // 20))

        def make_lr_b(lr_start: float):
            r_end = args.lr_b_end / lr_start

            def _fn(si: int) -> float:
                if si < warm_b:
                    return float(si + 1) / float(warm_b)
                prog = float(si - warm_b) / float(max(1, args.phase_b_steps - warm_b))
                return float(r_end + (1.0 - r_end) * 0.5 * (1.0 + np.cos(np.pi * prog)))

            return _fn

        sched_b = torch.optim.lr_scheduler.LambdaLR(
            opt_b, lr_lambda=[make_lr_b(args.lr_b_spec), make_lr_b(args.lr_b_stem)]
        )

        swa_net = copy.deepcopy(ema_net).eval()
        for p in swa_net.parameters():
            p.requires_grad_(False)
            p.zero_()
        swa_count = 0
        qat_start_step = int(args.phase_b_steps * float(args.qat_start_frac))
        swa_start_step = int(args.phase_b_steps * 0.65)

        print(
            f"\n  --- Phase B: {kt}-Specialist Routed Specialization ({args.phase_b_steps} steps, "
            f"lr_spec={args.lr_b_spec:.1e}, lr_stem={args.lr_b_stem:.1e}, INT8/FP16-QAT@{qat_start_step}, SWA@{swa_start_step}) ---",
            flush=True,
        )
        model.train()
        loss_acc = 0.0
        for st in range(1, args.phase_b_steps + 1):
            if st <= warm_b:
                model.drop_prob = float(args.drop_max * (float(st) / float(warm_b)))
            elif st < qat_start_step:
                prog_d = float(st - warm_b) / float(max(1, qat_start_step - warm_b))
                model.drop_prob = float(args.drop_max * 0.5 * (1.0 + np.cos(np.pi * prog_d)))
            else:
                model.drop_prob = 0.0

            if st == qat_start_step:
                print(f"    >>> Enabling INT8 VNNI Trunk + FP16 Stem QAT (ste_fp16=True) at Phase-B step {st} <<<", flush=True)
                model.ste_fp16 = True
                ema_net.ste_fp16 = True
                swa_net.ste_fp16 = True

            loss_acc += run_one_step(model, opt_b)

            # Decoupled Per-Regime Anchor-L2 Shrinkage toward Phase-A Foundation
            lrs_now = sched_b.get_last_lr()
            with torch.no_grad():
                for name, p_cur, p_anc, g_idx in anchor_pairs:
                    lr_g = float(lrs_now[g_idx])
                    if p_cur.shape[0] == kc and p_cur.ndim == 3:
                        p_cur.add_((p_anc - p_cur) * (lr_g * wd_vec_kc))
                    elif p_cur.shape[0] == kc and p_cur.ndim == 2:
                        p_cur.add_((p_anc - p_cur) * (lr_g * wd_vec_kc.squeeze(-1)))
                    elif p_cur.shape[0] == kt and p_cur.ndim == 3:
                        p_cur.add_((p_anc - p_cur) * (lr_g * wd_vec_kt))
                    elif p_cur.shape[0] == kt and p_cur.ndim == 2:
                        p_cur.add_((p_anc - p_cur) * (lr_g * wd_vec_kt.squeeze(-1)))
                    else:
                        p_cur.add_(p_anc - p_cur, alpha=lr_g * args.anchor_common)
                model.zero_pad_rows()

            sched_b.step()

            cur_decay = min(0.9995, 1.0 - 1.0 / (40.0 + st))
            update_ema(ema_net, model, cur_decay)
            ema_net.zero_pad_rows()
            with torch.no_grad():
                if st >= swa_start_step and (st % 400 == 0 or st == args.phase_b_steps):
                    swa_count += 1
                    w_swa = 1.0 / float(swa_count)
                    for ps, pe in zip(swa_net.parameters(), ema_net.parameters()):
                        ps.mul_(1.0 - w_swa).add_(pe, alpha=w_swa)
                    swa_net.zero_pad_rows()

            if st % args.eval_every == 0 or st == args.phase_b_steps:
                denom = min(args.eval_every, st)
                lrs = sched_b.get_last_lr()
                print(
                    f"    [PhaseB] step {st:5d}/{args.phase_b_steps}: avg_loss={loss_acc/denom:.5f}, "
                    f"drop={model.drop_prob:.4f}, ste16={model.ste_fp16}, lr_spec={lrs[0]:.2e}, lr_stem={lrs[1]:.2e}",
                    flush=True,
                )
                loss_acc = 0.0
                eval_and_record(ema_net, "v6_phaseB_routed_ema", st, record_best=True)
    finally:
        stop_ev.set()
        while not batch_q.empty():
            try:
                batch_q.get_nowait()
            except queue.Empty:
                break
        for th in th_list:
            th.join(timeout=2.0)

    if swa_count > 0:
        torch.save(swa_net.state_dict(), swa_pt)
        eval_and_record(swa_net, "v6_phaseB_swa_tail", args.phase_b_steps, record_best=True)

    # WiSE-FT Simplex Selection strictly on Held-Out Primary-Unlimited 3-Ply Validation Slice (under ste_fp16=True!)
    sd_anc = phaseA_anchor.state_dict()
    sd_best = torch.load(best_pt, map_location=device, weights_only=True) if best_pt.is_file() else ema_net.state_dict()
    sd_tail = swa_net.state_dict() if swa_count > 0 else ema_net.state_dict()

    best_net = make_model().eval()
    best_net.shared_mode = False
    best_net.ste_fp16 = True

    cand_net = make_model().eval()
    cand_net.shared_mode = False
    cand_net.ste_fp16 = True

    win_weights = (0.0, 0.25, 0.75)
    win_score = 1e9
    print("\n=== [WiSE-FT Checkpoint Selection on Held-Out Primary-Unlimited 3-Ply Validation (FP16 Exact)] ===", flush=True)
    for w_anc in [0.00, 0.08, 0.15]:
        rem = 1.0 - w_anc
        for frac_tail in [0.00, 0.35, 0.65, 0.85, 1.00]:
            w_tail = rem * frac_tail
            w_best = rem - w_tail
            sd_mix = {
                k: (w_anc * sd_anc[k] + w_best * sd_best[k] + w_tail * sd_tail[k])
                if sd_tail[k].is_floating_point()
                else sd_tail[k]
                for k in sd_tail
            }
            cand_net.load_state_dict(sd_mix)
            vc = eval_turn_slice(cand_net, val_3p_turns, prim_unl_only=True)
            vq = eval_cube_slice(cand_net, val_3p_cube, prim_unl_only=True)
            sc = 0.84 * vc + 0.16 * max(0.0, vq)
            print(
                f"  (w_anc={w_anc:.2f}, w_best={w_best:.2f}, w_swa={w_tail:.2f}) -> val3P_unl={sc:.4f} (chk={vc:.3f}, cub={vq:.3f})",
                flush=True,
            )
            if sc < win_score:
                win_score = sc
                win_weights = (round(w_anc, 3), round(w_best, 3), round(w_tail, 3))
                best_net.load_state_dict(sd_mix)

    print(f"  -> Selected WiSE-FT weights {win_weights} (val3P_unl={win_score:.4f})", flush=True)

    final_val3p_chk = eval_turn_slice(best_net, val_3p_turns, prim_unl_only=True)
    final_val3p_cub = eval_cube_slice(best_net, val_3p_cube, prim_unl_only=True)
    final_trn3p_chk = eval_turn_slice(best_net, trn_3p_turns, prim_unl_only=True)

    del gold_meta_gpu, turns_meta_gpu, aux78_gpu, u_boards_i8, u_glob87_f16, u_h20_u8, u_regime_u8, t_bids_np, t_msk_np, teachers
    del val_3p_turns, trn_3p_turns, val_3p_cube
    torch.cuda.empty_cache()

    print("\n=== [Phase C: Polishing 6-Class Cubeless & 78-Way CubefulOutcomes Heads (INT8/FP16 Exact)] ===", flush=True)
    out_dcfn = ARTIFACTS_DIR / f"s13_{tag}.dcfn"
    out_pt = ARTIFACTS_DIR / f"s13_{tag}.pt"
    pre_c_pr = gpu_ev.evaluate(best_net)["money_pr"]
    calib = polish_v6_cubeless_and_outcomes_heads(
        best_net, device, rng, forb_v,
        ro_b, ro_c, ro_ica, ro_p78, ro_dead_boards, ro_dead_excl6, bdb_boards, bdb_excl6,
        args.phase3_steps, args.cl_steps, out_dcfn, out_pt,
    )
    summary = gpu_ev.evaluate(best_net)
    assert abs(summary["money_pr"] - pre_c_pr) < 1e-6, "Phase C altered cubeful PR!"

    # Verify C++ AVX-VNNI INT8 + FP16-stem parity on the exported trained .dcfn v6 file!
    torch.backends.cuda.matmul.allow_tf32 = False
    eng = bgbot_cpp.DirectCubefulEngine(str(out_dcfn))
    assert eng.is_v6() and eng.has_cubeless_head()
    max_cpp_err = 0.0
    for req in base_ev.money_cub_reqs[:64]:
        b = np.array([req["board"]], dtype=np.int8)
        ow_i = {"centered": 0, "player": 1, "opponent": 2}[req["cube_owner"]]
        c = np.array([[int(req["cube_value"]), ow_i, 0, 0, 2, 64]], dtype=np.int16)
        x, bnd, _ = bgbot_cpp.encode_dcfn_v4_batch(b, c, np.zeros(1, dtype=np.uint8), False, 1, 320)
        g112, reg_u8 = bgbot_cpp.encode_dcfn_v6_boards_batch(b, 1, kc, kr)
        with torch.no_grad():
            rf = best_net.forward_val(
                boards_i8_to_emb28_gpu(torch.from_numpy(b).to(device)),
                torch.from_numpy(g112).to(device),
                torch.from_numpy(reg_u8.astype(np.int64)).to(device),
                torch.from_numpy(x[:, 297:320]).to(device),
            )
            nd_pt = float(np.clip(float(rf[0].cpu()), bnd[0, 0], bnd[0, 1]))
        cd = eng.cube_action(
            req["board"], cube_value=req["cube_value"], cube_owner=req["cube_owner"],
            jacoby=True, beaver=False, max_cube_value=64,
        )
        max_cpp_err = max(max_cpp_err, abs(nd_pt - float(cd.equity_nd)))
    assert max_cpp_err < 1.0e-4, f"Exported C++ parity error too large: {max_cpp_err}"

    summary.update(calib)
    summary.update({
        "arch": f"DCFN_v6_Routed{kt}Spec_{kcs}c{krs}rStems{'_CtxRes2' if args.ctx_res2 else ''}_VNNI_INT8_KD",
        "n_cont_specs": kc,
        "n_race_specs": kr,
        "n_cont_stems": kcs,
        "n_race_stems": krs,
        "has_ctx_res2": bool(args.ctx_res2),
        "cont_dims": [args.cont_s, args.cont_b, args.cont_m, args.cont_l],
        "race_dims": [args.race_s, args.race_b, args.race_m, args.race_l],
        "gate_dim": args.gate_dim,
        "n_experts": args.n_experts,
        "router_hidden": args.router_hidden,
        "distill_weight": alpha_kd,
        "wise_ft_weights": win_weights,
        "max_cpp_parity_err": float(f"{max_cpp_err:.3e}"),
        "trn3p_chk_pr": round(final_trn3p_chk, 3),
        "val3p_chk_pr": round(final_val3p_chk, 3),
        "val3p_cub_pr": round(final_val3p_cub, 3),
        "total_elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    })
    (ARTIFACTS_DIR / f"s13_{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== [FINAL STAGE 13 DCFN V6 ROUTED SUMMARY] ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
