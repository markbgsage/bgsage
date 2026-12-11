# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Pure Direct-Cubeful Exact 21-Roll Self-Bellman Value Iteration Polish (`T[V] -> V`) for Stage 13.

Eliminates the residual ~0.015-0.020 ppg Janowski `cl2cf` 3-ply teacher leaf bias discovered in live H2H
phase forensics (where Stage 13 already beat PureTD 4L by +0.0144 ppg under Stage 12 2-ply evaluation
yet trailed by -0.0077 ppg on realized terminal game payouts):
  1. Warm-starts from our 1.057-PR 2-block-coupled `L=4` checkpoint (`0.15 * step4k + 0.85 * swa_tail`,
     `S=640, B=352, M=480, L=4, E=32`, `0.761s` 24T C++).
  2. Runs 2 outer rounds of On-Policy Exact 21-Roll Self-Bellman Value Iteration using `DirectCubefulEngine`
     self-play trajectories from `STARTING_BOARD` + `bgbot_cpp.expand_v4_21rolls_gpu_pack` + RTX Tensor-Core
     (`bfloat16`) 21-roll Bellman evaluation anchored directly to exact terminal bearoff/pass payoffs (`+-1,+-2,+-3`)
     and dead-cube `BearoffDB` closure — ZERO Stage 12 `cl2cf` anywhere in the Bellman operator!
  3. Generates BOTH multi-move checker sibling 21-roll Self-Bellman turns (`mover_eq = -y_OPT(opp_b, opp_ctx)`)
     AND pre-roll counterfactual No-Double / Take / Optimal 21-roll Self-Bellman cube targets, mixed 68%/32%
     with an anchor replay pool (`CRN-2T` rollout turns + `rollout_rp78_train` + `round_8` + `BearoffDB`)
     to preserve universal match, backgame (`Snake`), and rule-variant accuracy.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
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
    DAGGER_ROOT,
    _pack_turns_fast,
    sample_mega_contexts,
    update_ema,
)
from common_utils import (
    ARTIFACTS_DIR,
    boards_to_void26,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
    resolve_bgsage_path,
)
from dcfn_v5_funnel_model import (
    EMB_PAD_IDX,
    DirectResReGLUFunnelTorch,
    boards_i8_to_emb28_gpu,
)
from fit_cubeless_head_v4 import probs5_roller_to_excl6_roller
from train_e2e_direct_cubeful import (
    build_crn_and_dead_sibling_turns,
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
from train_s13_v5_coupled_top_58m import (
    build_differential_adamw,
    enforce_block_diag_masks,
)
from train_s13_v5_fast_42m import polish_outcomes_and_cubeless_heads
from train_s13_v5_mse_refine_fuse import scaled_quad_huber
from train_s13_v5_resreglu_23m import GpuV5BenchmarkEvaluator
from unified_dcfn_v4_model import IN_BOARD_DIM_320, IN_DIM_V4

ROLL_WEIGHTS_21 = np.array(
    [1, 2, 1, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 1],
    dtype=np.float32,
) / 36.0


def load_coupled_l4_blend(
    pt0: Path,
    pt1: Path,
    alpha: float,
    device: torch.device,
    n_sparse_blocks: int = 2,
    sa: int = 384,
    sb: int = 256,
    ba: int = 192,
    bb: int = 160,
    ma: int = 256,
    mb: int = 224,
) -> tuple[DirectResReGLUFunnelTorch, list[tuple[torch.Tensor, torch.Tensor]]]:
    sd0 = {k: v for k, v in torch.load(pt0, map_location=device, weights_only=True).items() if not k.startswith("cl6_head.")}
    sd1 = {k: v for k, v in torch.load(pt1, map_location=device, weights_only=True).items() if not k.startswith("cl6_head.")}
    net = DirectResReGLUFunnelTorch(sa + sb, ba + bb, ma + mb, 4, 32, 64).to(device)
    net.load_state_dict({k: (1.0 - alpha) * sd0[k] + alpha * sd1[k] for k in sd0}, strict=True)

    mask_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        net.emb.weight[EMB_PAD_IDX].zero_()
        m_proj = torch.zeros_like(net.proj_h0.weight)
        m_proj[:ba, :sa] = 1.0
        m_proj[ba:, sa:] = 1.0
        net.proj_h0.weight.mul_(m_proj)
        mask_pairs.append((net.proj_h0.weight, m_proj))

        m_tot = ma + mb
        for l in range(n_sparse_blocks):
            m_up = torch.zeros_like(net.blk_up[l].weight)
            m_up[0:ma, :ba] = 1.0
            m_up[ma:m_tot, ba:] = 1.0
            m_up[m_tot : m_tot + ma, :ba] = 1.0
            m_up[m_tot + ma : 2 * m_tot, ba:] = 1.0
            net.blk_up[l].weight.mul_(m_up)
            mask_pairs.append((net.blk_up[l].weight, m_up))

            m_dn = torch.zeros_like(net.blk_dn[l].weight)
            m_dn[:ba, :ma] = 1.0
            m_dn[ba:, ma:] = 1.0
            net.blk_dn[l].weight.mul_(m_dn)
            mask_pairs.append((net.blk_dn[l].weight, m_dn))
    return net, mask_pairs


@torch.no_grad()
def gpu_eval_21roll_bellman_states(
    teacher_net: DirectResReGLUFunnelTorch,
    boards_i8: np.ndarray,
    ctx_i16: np.ndarray,
    bdb: bgbot_cpp.BearoffDB,
    device: torch.device,
    use_bf16: bool = True,
    chunk_parents: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes exact 21-roll Self-Bellman `(nd_eq, tk_eq, opt_eq, has_tk)` on GPU using
    `bgbot_cpp.expand_v4_21rolls_gpu_pack` + exact terminal payoffs + training-only `BearoffDB` closure!
    """
    was_tr = teacher_net.training
    teacher_net.eval()
    n_tot = len(boards_i8)
    out_nd = np.empty(n_tot, dtype=np.float32)
    out_tk = np.zeros(n_tot, dtype=np.float32)
    out_opt = np.empty(n_tot, dtype=np.float32)
    out_htk = np.empty(n_tot, dtype=np.uint8)
    if n_tot == 0:
        return out_nd, out_tk, out_opt, out_htk

    # Ensure any beaver context uses cap=0 so dt_affine handles uncapped beaver identically to C++
    ctx_clean = ctx_i16.copy()
    bev_mask = (ctx_clean[:, 2] == 0) & ((ctx_clean[:, 4] & 4) != 0)
    ctx_clean[bev_mask, 5] = 0

    roll_w_g = torch.from_numpy(ROLL_WEIGHTS_21).to(device).unsqueeze(0)  # [1, 21]

    for p0 in range(0, n_tot, chunk_parents):
        p1 = min(n_tot, p0 + chunk_parents)
        nb = p1 - p0
        (
            ch_b,
            ch_par,
            ch_sl,
            ch_bnd_nd,
            ch_bnd_tk,
            octx_nd,
            octx_tk,
            htk,
            dt_aff,
            fix_nd,
            fix_tk,
        ) = bgbot_cpp.expand_v4_21rolls_gpu_pack(boards_i8[p0:p1], ctx_clean[p0:p1], bdb, 28)

        out_htk[p0:p1] = htk
        best_nd_g = torch.from_numpy(fix_nd).to(device).view(-1)  # [21 * nb]
        best_tk_g = torch.from_numpy(fix_tk).to(device).view(-1)  # [21 * nb]

        m_ch = len(ch_b)
        if m_ch > 0:
            uv, inv = np.unique(boards_to_void26(ch_b), return_inverse=True)
            ub = np.frombuffer(uv.tobytes(), dtype=np.int8).reshape(-1, 26).copy()
            ug = np.ascontiguousarray(bgbot_cpp.encode_dcfn_v4_boards_batch(ub, IN_DIM_V4, 28)[:, 196:297])

            ub_emb = boards_i8_to_emb28_gpu(torch.from_numpy(ub).to(device))
            ug_g = torch.from_numpy(ug).to(device)
            cnd_g = torch.from_numpy(octx_nd).to(device)
            ctk_g = torch.from_numpy(octx_tk).to(device)

            eval_bs = 32768
            for s in range(0, m_ch, eval_bs):
                e = min(m_ch, s + eval_bs)
                id_s = torch.from_numpy(inv[s:e].astype(np.int64)).to(device)
                par_s = torch.from_numpy(ch_par[s:e].astype(np.int64)).to(device)
                sl_s = torch.from_numpy(ch_sl[s:e].astype(np.int64)).to(device)
                bnd_n_s = torch.from_numpy(ch_bnd_nd[s:e]).to(device)
                bnd_t_s = torch.from_numpy(ch_bnd_tk[s:e]).to(device)

                eb_s = ub_emb[id_s]
                gb_s = ug_g[id_s]

                valid_n = bnd_n_s[:, 0] < 1e20
                if valid_n.any():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                        _, rn, _ = teacher_net.forward_trunk_and_val(eb_s[valid_n], gb_s[valid_n], cnd_g[par_s[valid_n]])
                    eq_n = -torch.clamp(rn.float(), min=bnd_n_s[valid_n, 0], max=bnd_n_s[valid_n, 1])
                    best_nd_g.scatter_reduce_(0, sl_s[valid_n], eq_n, reduce="amax", include_self=True)

                valid_t = bnd_t_s[:, 0] < 1e20
                if valid_t.any():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                        _, rt, _ = teacher_net.forward_trunk_and_val(eb_s[valid_t], gb_s[valid_t], ctk_g[par_s[valid_t]])
                    eq_t = -torch.clamp(rt.float(), min=bnd_t_s[valid_t, 0], max=bnd_t_s[valid_t, 1])
                    best_tk_g.scatter_reduce_(0, sl_s[valid_t], eq_t, reduce="amax", include_self=True)

        htk_g = torch.from_numpy(htk.astype(bool)).to(device)
        aff_g = torch.from_numpy(dt_aff).to(device)
        nd_v = (best_nd_g.view(nb, 21) * roll_w_g).sum(dim=-1)
        tk_v = torch.where(htk_g, (best_tk_g.view(nb, 21) * roll_w_g).sum(dim=-1), torch.zeros_like(nd_v))
        dt_v = torch.where((aff_g[:, 2] > 0.5) & (tk_v < 0.0), 4.0 * tk_v, aff_g[:, 0] * tk_v + aff_g[:, 1])
        opt_v = torch.where(htk_g, torch.maximum(nd_v, torch.clamp(dt_v, max=1.0)), nd_v)

        out_nd[p0:p1] = nd_v.cpu().numpy()
        out_tk[p0:p1] = tk_v.cpu().numpy()
        out_opt[p0:p1] = opt_v.cpu().numpy()

    if was_tr:
        teacher_net.train()
    return out_nd, out_tk, out_opt, out_htk


def eval_exact_terminal_mover_eq(opp_b_row: np.ndarray, turn_ctx_row: np.ndarray) -> float | None:
    over = int(bgbot_cpp.check_game_over(opp_b_row.tolist()))
    if over == 0:
        return None
    cv, ow, a1, a2, fl, cap = (int(x) for x in turn_ctx_row)
    if a1 == 0:
        jac = bool(fl & 2)
        if jac and ow == 0 and (cap == 0 or cv < cap):
            opp_v = 1.0 if over > 0 else -1.0
        else:
            opp_v = float(over)
    else:
        craw = bool(fl & 1)
        pts = cv * abs(over)
        mwc = float(bgbot_cpp.get_met_after(a2, a1, pts, over > 0, craw))
        opp_v = float(bgbot_cpp.mwc2eq(mwc, a2, a1, cv, craw))
    return -opp_v


def collect_self_bellman_round(
    round_idx: int,
    teacher_net: DirectResReGLUFunnelTorch,
    rng: np.random.Generator,
    forb_v: np.ndarray,
    bdb: bgbot_cpp.BearoffDB,
    seed_boards: np.ndarray,
    device: torch.device,
    n_sp_episodes: int = 40_000,
    n_turns_target: int = 120_000,
    n_cube_target: int = 140_000,
) -> tuple[dict, dict]:
    """Plays `n_sp_episodes` on-policy games with `teacher_net` from `STARTING_BOARD` (85% full games from opening,
    15% clean seed positions), preserving real H2H centered/owned occupancy on 78% of states, and labels
    `n_turns_target` multi-move turns + `n_cube_target` pre-roll cube decisions with `teacher_net`'s OWN
    exact 21-roll Self-Bellman backup on GPU!
    """
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        tmp_dcfn = Path(td) / f"sb_teacher_r{round_idx}.dcfn"
        teacher_net.eval()
        teacher_net.export_dcfn_v5(tmp_dcfn, cl6_head=None)
        eng = bgbot_cpp.DirectCubefulEngine(str(tmp_dcfn))

        sp_b_raw, sp_c_raw, kept_ep = eng.collect_v4_states(
            n_sp_episodes,
            seed=8_200_000 + round_idx * 410_000,
            n_threads=28,
            seed_boards=seed_boards,
            seed_prob=0.15,
        )
        cl_m = is_clean_both_orientations(sp_b_raw, forb_v)
        sp_b = np.ascontiguousarray(sp_b_raw[cl_m])
        sp_c = np.ascontiguousarray(sp_c_raw[cl_m])
        del sp_b_raw, sp_c_raw

        # Normalize 66% of states to primary H2H unlimited rules (jacoby=True, beaver=False, cap=64)
        # WHILE KEEPING their visited cube_value & cube_owner along the trajectory (natural centered vs owned ratio!)
        n_sp = len(sp_b)
        u_ctx = rng.random(n_sp)
        prim_m = u_ctx < 0.66
        sp_c[prim_m, 0] = np.minimum(32, np.maximum(1, sp_c[prim_m, 0]))
        sp_c[prim_m, 1] = np.where(sp_c[prim_m, 0] == 1, 0, np.where(sp_c[prim_m, 1] == 0, 1, sp_c[prim_m, 1]))
        sp_c[prim_m, 2] = 0
        sp_c[prim_m, 3] = 0
        sp_c[prim_m, 4] = 2  # jacoby=True, beaver=False
        sp_c[prim_m, 5] = 64

        mega_m = u_ctx >= 0.84
        if mega_m.any():
            mc = sample_mega_contexts(rng, int(mega_m.sum()))
            bev_m = (mc[:, 2] == 0) & ((mc[:, 4] & 4) != 0)
            mc[bev_m, 5] = 0
            sp_c[mega_m] = mc

        # 1. Select multi-move checker turns from the on-policy trajectory
        n_raw_t = min(n_sp, int(n_turns_target * 2.4))
        t_pick = rng.choice(n_sp, size=n_raw_t, replace=(n_sp < n_raw_t))
        raw_tb = np.ascontiguousarray(sp_b[t_pick])
        raw_tc = np.ascontiguousarray(sp_c[t_pick])
        raw_dice = rng.integers(1, 7, size=(n_raw_t, 2), dtype=np.int8)

        kept_tidx, offs_raw, cands_raw, st_eq = eng.select_dagger_turns(
            raw_tb, raw_dice, raw_tc, top_k=4, foil_k=1, seed=55100 + round_idx, n_threads=28
        )
        cand_clean = is_clean_both_orientations(cands_raw, forb_v)
        s0_v, s1_v = offs_raw[:-1], offs_raw[1:]
        cnt_v = s1_v - s0_v
        st_gap = st_eq[s0_v] - st_eq[np.minimum(len(st_eq) - 1, s0_v + 1)]
        bad_pref = np.zeros(len(cand_clean) + 1, dtype=np.int32)
        bad_pref[1:] = np.cumsum((~cand_clean).astype(np.int32))
        all_cl = (cnt_v >= 2) & ((bad_pref[s1_v] - bad_pref[s0_v]) == 0)
        keep_nt = (st_gap < 0.14) | (rng.random(len(kept_tidx)) < 0.25)
        valid_t = np.nonzero(all_cl & keep_nt)[0]
        if len(valid_t) > n_turns_target:
            valid_t = rng.choice(valid_t, size=n_turns_target, replace=False)

        sel_turns = [cands_raw[int(s0_v[j]) : int(s1_v[j])].copy() for j in valid_t]
        sel_tctx = np.ascontiguousarray(raw_tc[kept_tidx[valid_t]], dtype=np.int16)
        del raw_tb, raw_tc, raw_dice, cands_raw, st_eq

        # 2. Active-mine pre-roll cube decisions from the on-policy trajectory
        nd_s, dt_s, _op_s, can_dbl = eng.score_cube_array(sp_b, sp_c, n_threads=28)
        off_s = np.minimum(1.0, dt_s)
        in_tt = (can_dbl == 1) & (dt_s >= 0.72) & (dt_s <= 1.28)
        in_db = (can_dbl == 1) & (~in_tt) & (np.abs(off_s - nd_s) < 0.20)
        in_ot = ~(in_tt | in_db)

        tt_i, db_i, ot_i = np.nonzero(in_tt)[0], np.nonzero(in_db)[0], np.nonzero(in_ot)[0]
        n_tt = min(len(tt_i), int(n_cube_target * 0.36))
        n_db = min(len(db_i), int(n_cube_target * 0.34))
        n_ot = n_cube_target - n_tt - n_db
        sel_ci = np.concatenate([
            rng.choice(tt_i, size=n_tt, replace=False),
            rng.choice(db_i, size=n_db, replace=False),
            rng.choice(ot_i, size=n_ot, replace=(len(ot_i) < n_ot)),
        ])
        rng.shuffle(sel_ci)
        cb_b = np.ascontiguousarray(sp_b[sel_ci])
        cb_c = np.ascontiguousarray(sp_c[sel_ci])
        del sp_b, sp_c

    t_sp = time.perf_counter() - t0

    # 3. Evaluate exact 21-roll Self-Bellman targets for all candidate opponent boards + pre-roll cube boards!
    t1 = time.perf_counter()
    t_lens = np.array([len(x) for x in sel_turns], dtype=np.int32)
    t_offs = np.zeros(len(t_lens) + 1, dtype=np.int32)
    t_offs[1:] = np.cumsum(t_lens, dtype=np.int32)
    cat_cand_b = np.concatenate(sel_turns, axis=0)
    opp_b = flip_boards_np(cat_cand_b)

    octx = sel_tctx.copy()
    octx[:, 1] = np.array([0, 2, 1], dtype=np.int16)[sel_tctx[:, 1]]
    octx[:, 2] = sel_tctx[:, 3]
    octx[:, 3] = sel_tctx[:, 2]
    rep_octx = np.repeat(octx, t_lens, axis=0)

    mover_eq = np.empty(len(opp_b), dtype=np.float32)
    nonterm_idx = []
    for k in range(len(opp_b)):
        teq = eval_exact_terminal_mover_eq(opp_b[k], sel_tctx[np.searchsorted(t_offs[1:], k, side="right")])
        if teq is not None:
            mover_eq[k] = np.float32(teq)
        else:
            nonterm_idx.append(k)
    nt_arr = np.array(nonterm_idx, dtype=np.int64)
    if len(nt_arr) > 0:
        _, _, nt_opt, _ = gpu_eval_21roll_bellman_states(
            teacher_net, opp_b[nt_arr], rep_octx[nt_arr], bdb, device, use_bf16=True
        )
        mover_eq[nt_arr] = -nt_opt

    cb_nd, cb_tk, cb_opt, cb_htk = gpu_eval_21roll_bellman_states(
        teacher_net, cb_b, cb_c, bdb, device, use_bf16=True
    )
    t_eval = time.perf_counter() - t1
    print(
        f"  [Self-Bellman Round {round_idx}] episodes={kept_ep:,}, turns={len(sel_tctx):,} ({len(opp_b):,} cands), "
        f"cube={len(cb_b):,} | sp={t_sp:.1f}s, gpu_21roll={t_eval:.1f}s",
        flush=True,
    )
    turns_dict = {
        "opp_boards": opp_b,
        "mover_eq": mover_eq,
        "offsets": t_offs,
        "opp_ctx": octx,
    }
    cube_dict = {
        "boards": cb_b,
        "ctx": cb_c,
        "nd_eq": cb_nd,
        "tk_eq": cb_tk,
        "opt_eq": cb_opt,
        "has_tk": cb_htk,
    }
    return turns_dict, cube_dict


def encode_packed_turns_to_gpu(
    opp_b: np.ndarray,
    mover_eq: np.ndarray,
    offs: np.ndarray,
    opp_ctx: np.ndarray,
    max_k: int,
    device: torch.device,
) -> dict:
    # Pack top-K candidates in descending order of mover_eq!
    n_t = len(opp_ctx)
    b_mat = np.zeros((n_t, max_k, 26), dtype=np.int8)
    eq_mat = np.full((n_t, max_k), -1e4, dtype=np.float32)
    msk_mat = np.zeros((n_t, max_k), dtype=bool)
    for t in range(n_t):
        s0, s1 = int(offs[t]), int(offs[t + 1])
        eq_s = mover_eq[s0:s1]
        ob_s = opp_b[s0:s1]
        ord_i = np.argsort(-eq_s)[:max_k]
        k = len(ord_i)
        b_mat[t, :k] = ob_s[ord_i]
        eq_mat[t, :k] = eq_s[ord_i]
        msk_mat[t, :k] = True

    flat_m = msk_mat.reshape(-1)
    valid_b = b_mat.reshape(-1, 26)[flat_m]
    valid_c = np.repeat(opp_ctx, max_k, axis=0)[flat_m]
    x_v, bnd_v, _ = bgbot_cpp.encode_dcfn_v4_batch(
        valid_b, valid_c, np.ones(len(valid_b), dtype=np.uint8), False, 28, IN_DIM_V4
    )
    g101_mat = np.zeros((n_t * max_k, 101), dtype=np.float16)
    c23_mat = np.zeros((n_t * max_k, 23), dtype=np.float16)
    bnd_mat = np.zeros((n_t * max_k, 2), dtype=np.float16)
    g101_mat[flat_m] = x_v[:, 196:297].astype(np.float16)
    c23_mat[flat_m] = x_v[:, 297:320].astype(np.float16)
    bnd_mat[flat_m] = bnd_v.astype(np.float16)

    return {
        "boards_i8": torch.from_numpy(b_mat),       # host compact [N, K, 26]
        "glob101": torch.from_numpy(g101_mat.reshape(n_t, max_k, 101)),
        "ctx23": torch.from_numpy(c23_mat.reshape(n_t, max_k, 23)),
        "bnd": torch.from_numpy(bnd_mat.reshape(n_t, max_k, 2)),
        "meq": torch.from_numpy(eq_mat),
        "msk": torch.from_numpy(msk_mat),
    }


def encode_cube_pool_to_host(cube_d: dict) -> dict:
    bb = cube_d["boards"]
    cc = cube_d["ctx"]
    htk = cube_d["has_tk"]
    tk = cube_d["tk_eq"]
    tk_cc = make_take_ctx_i16(cc)
    alp, bet, bev, _ = compute_dt_affine_and_true_dt(cc, htk, tk)
    x_nd, bnd_nd, _ = bgbot_cpp.encode_dcfn_v4_batch(bb, cc, np.zeros(len(bb), dtype=np.uint8), False, 28, IN_DIM_V4)
    x_tk, bnd_tk, _ = bgbot_cpp.encode_dcfn_v4_batch(bb, tk_cc, np.zeros(len(bb), dtype=np.uint8), False, 28, IN_DIM_V4)
    x_op, bnd_op, _ = bgbot_cpp.encode_dcfn_v4_batch(bb, cc, np.ones(len(bb), dtype=np.uint8), False, 28, IN_DIM_V4)
    return {
        "boards_i8": torch.from_numpy(bb),
        "glob101": torch.from_numpy(x_nd[:, 196:297].astype(np.float16)),
        "cnd": torch.from_numpy(x_nd[:, 297:320].astype(np.float16)),
        "ctk": torch.from_numpy(x_tk[:, 297:320].astype(np.float16)),
        "cop": torch.from_numpy(x_op[:, 297:320].astype(np.float16)),
        "bnd_nd": torch.from_numpy(bnd_nd.astype(np.float16)),
        "bnd_tk": torch.from_numpy(bnd_tk.astype(np.float16)),
        "bnd_op": torch.from_numpy(bnd_op.astype(np.float16)),
        "nd": torch.from_numpy(cube_d["nd_eq"]),
        "tk": torch.from_numpy(tk),
        "op": torch.from_numpy(cube_d["opt_eq"]),
        "htk": torch.from_numpy(htk.astype(bool)),
        "alp": torch.from_numpy(alp),
        "bet": torch.from_numpy(bet),
        "bev": torch.from_numpy(bev),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt0", default=str(ARTIFACTS_DIR / "s13_v5_coupled2_l4_62m_best_plain.pt"))
    ap.add_argument("--pt1", default=str(ARTIFACTS_DIR / "s13_v5_coupled2_l4_62m_swa_plain.pt"))
    ap.add_argument("--init-alpha", type=float, default=0.85)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--steps-per-round", type=int, default=6_000)
    ap.add_argument("--sp-episodes", type=int, default=40_000)
    ap.add_argument("--sb-turns", type=int, default=120_000)
    ap.add_argument("--sb-cube", type=int, default=140_000)
    ap.add_argument("--tag", default="v5_coupled_l4_selfbellman")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))

    if args.smoke:
        torch.backends.cuda.matmul.allow_tf32 = False
        net, _ = load_coupled_l4_blend(Path(args.pt0), Path(args.pt1), args.init_alpha, device)
        net.eval()
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "sb_smoke.dcfn"
            net.export_dcfn_v5(fp, cl6_head=None)
            eng = bgbot_cpp.DirectCubefulEngine(str(fp))
            b_arr, c_arr, _ = eng.collect_v4_states(60, seed=99, n_threads=16, seed_boards=np.empty((0, 26), dtype=np.int8), seed_prob=0.0)
            b_s = b_arr[:120]
            c_s = c_arr[:120].copy()
            bev_m = (c_s[:, 2] == 0) & ((c_s[:, 4] & 4) != 0)
            c_s[bev_m, 5] = 0
            nd_cpp, tk_cpp, opt_cpp, htk_cpp = eng.eval_v4_21roll_targets(b_s, c_s, n_threads=16, bearoff_db=bdb)
            nd_gpu, tk_gpu, opt_gpu, htk_gpu = gpu_eval_21roll_bellman_states(net, b_s, c_s, bdb, device, use_bf16=False)
            assert np.array_equal(htk_cpp, htk_gpu)
            err_nd = float(np.max(np.abs(nd_cpp - nd_gpu)))
            err_tk = float(np.max(np.abs(tk_cpp[htk_cpp == 1] - tk_gpu[htk_cpp == 1])))
            err_op = float(np.max(np.abs(opt_cpp - opt_gpu)))
            print(f"SMOKE GPU 21-ROLL SELF-BELLMAN vs C++ PARITY: nd={err_nd:.3e}, tk={err_tk:.3e}, opt={err_op:.3e}", flush=True)
            assert max(err_nd, err_tk, err_op) < 5e-5
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rng = np.random.default_rng(20261231)
    forb_v = build_all_benchmarks_forbidden_void26()
    base_ev = BenchmarkSuiteEvaluator()
    gpu_ev = GpuV5BenchmarkEvaluator(base_ev, device)

    print("\n=== [Loading Anchor Replay Pool (Rollout CRN-2T + Rollout 78 + Round 8 + BearoffDB)] ===", flush=True)
    MAX_K = 5
    crn_d = build_crn_and_dead_sibling_turns(rng, forb_v, n_extra_sib_turns=0)
    r8_d = np.load(DAGGER_ROOT / "round_8_v5_fused640" / "sibling_3p_turns.npz")
    r8_offs = np.array(r8_d["offsets"], dtype=np.int32)
    n_r8_keep = min(220_000, len(r8_offs) - 1)
    r8_c1 = int(r8_offs[n_r8_keep])
    r8_ob = flip_boards_np(np.array(r8_d["cand_boards"][:r8_c1], dtype=np.int8))
    r8_eq = np.array(r8_d["mover_eq"][:r8_c1], dtype=np.float32)
    r8_tc = np.array(r8_d["turn_ctx"][:n_r8_keep], dtype=np.int16)
    r8_oc = r8_tc.copy()
    r8_oc[:, 1] = np.array([0, 2, 1], dtype=np.int16)[r8_tc[:, 1]]
    r8_oc[:, 2] = r8_tc[:, 3]
    r8_oc[:, 3] = r8_tc[:, 2]
    assert is_clean_both_orientations(r8_ob, forb_v).all()

    anc_ob = np.concatenate([crn_d["opp_boards"], r8_ob], axis=0)
    anc_eq = np.concatenate([crn_d["mover_eq"], r8_eq], axis=0)
    anc_oc = np.concatenate([crn_d["opp_ctx"], r8_oc], axis=0)
    anc_of = np.concatenate([crn_d["offsets"], r8_offs[1 : n_r8_keep + 1] + int(crn_d["offsets"][-1])], axis=0)
    anchor_turns = encode_packed_turns_to_gpu(anc_ob, anc_eq, anc_of, anc_oc, MAX_K, device)
    seed_boards = np.ascontiguousarray(r8_ob[rng.choice(len(r8_ob), size=min(80_000, len(r8_ob)), replace=False)])
    del crn_d, r8_d, r8_ob, r8_eq, anc_ob, anc_eq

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

    r8_cb = np.load(DAGGER_ROOT / "round_8_v5_fused640" / "bellman_3p.npz")
    n_rc = min(200_000, len(r8_cb["boards"]))
    rc_b = np.array(r8_cb["boards"][:n_rc], dtype=np.int8)
    assert is_clean_both_orientations(rc_b, forb_v).all()
    rc_htk = np.array(r8_cb["has_tk"][:n_rc], dtype=np.uint8)
    rc_tk = np.where(rc_htk == 1, np.nan_to_num(r8_cb["tk_eq"][:n_rc], nan=0.0), 0.0).astype(np.float32)
    anchor_cube = encode_cube_pool_to_host({
        "boards": np.concatenate([rp_b, rc_b], axis=0),
        "ctx": np.concatenate([rp_ctx, np.array(r8_cb["ctx"][:n_rc], dtype=np.int16)], axis=0),
        "nd_eq": np.concatenate([rp_nd, np.array(r8_cb["nd_eq"][:n_rc], dtype=np.float32)], axis=0),
        "tk_eq": np.concatenate([rp_tk, rc_tk], axis=0),
        "opt_eq": np.concatenate([rp_opt, np.array(r8_cb["opt_eq"][:n_rc], dtype=np.float32)], axis=0),
        "has_tk": np.concatenate([rp_htk, rc_htk], axis=0),
    })

    bdb_boards, bdb_probs5 = generate_exact_bearoff_pool(rng, bdb, forb_v, n_target=200_000)
    bdb_excl6 = probs5_roller_to_excl6_roller(bdb_probs5)
    bdb_x = bgbot_cpp.encode_dcfn_v4_boards_batch(bdb_boards, IN_DIM_V4, 28)
    bdb_b_t = torch.from_numpy(bdb_boards)
    bdb_g_t = torch.from_numpy(bdb_x[:, 196:297].astype(np.float16))
    bdb_q6_g = torch.from_numpy(bdb_excl6).to(device)
    del bdb_x

    ro_dead_boards, ro_dead_excl6 = load_rollout_dead_slice(rng, forb_v, n_target=400_000)
    dead_ctx23_g, dead_pay6_g = precompute_dead_context_payoffs_320(device)

    model, mask_pairs = load_coupled_l4_blend(Path(args.pt0), Path(args.pt1), args.init_alpha, device)
    ema_net = copy.deepcopy(model).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    ema_mask_pairs = [
        (ema_net.proj_h0.weight, mask_pairs[0][1]),
        (ema_net.blk_up[0].weight, mask_pairs[1][1]),
        (ema_net.blk_dn[0].weight, mask_pairs[2][1]),
        (ema_net.blk_up[1].weight, mask_pairs[3][1]),
        (ema_net.blk_dn[1].weight, mask_pairs[4][1]),
    ]

    history = []
    log_p = ARTIFACTS_DIR / f"s13_{args.tag}_log.json"
    m0_ev = gpu_ev.evaluate(ema_net)
    print(f"  [Init Coupled-L4] Money1P={m0_ev['money_pr']:.3f} (Chk={m0_ev['money_chk_pr']:.3f}, Cub={m0_ev['money_cub_pr']:.3f}) | Match5={m0_ev['match5_pr']:.3f} | Snake={m0_ev['snake_pr_ro']:.2f}", flush=True)
    history.append({"round": 0, "step": 0, **m0_ev})

    pair_i_l, pair_j_l, pair_t1_l = [], [], []
    for i in range(MAX_K):
        for j in range(i + 1, MAX_K):
            pair_i_l.append(i)
            pair_j_l.append(j)
            pair_t1_l.append(i == 0)
    pair_i_g = torch.tensor(pair_i_l, dtype=torch.int64, device=device)
    pair_j_g = torch.tensor(pair_j_l, dtype=torch.int64, device=device)
    pair_top1_g = torch.tensor(pair_t1_l, dtype=torch.bool, device=device)

    sb_turns_list: list[dict] = []
    sb_cube_list: list[dict] = []

    for r_idx in range(1, args.rounds + 1):
        sb_t_raw, sb_c_raw = collect_self_bellman_round(
            r_idx, ema_net, rng, forb_v, bdb, seed_boards, device,
            n_sp_episodes=args.sp_episodes, n_turns_target=args.sb_turns, n_cube_target=args.sb_cube,
        )
        sb_turns_list.append(encode_packed_turns_to_gpu(
            sb_t_raw["opp_boards"], sb_t_raw["mover_eq"], sb_t_raw["offsets"], sb_t_raw["opp_ctx"], MAX_K, device
        ))
        sb_cube_list.append(encode_cube_pool_to_host(sb_c_raw))
        del sb_t_raw, sb_c_raw

        # Concatenate cumulative Self-Bellman pools across rounds 1..r_idx
        sb_turns = {k: torch.cat([d[k] for d in sb_turns_list], dim=0) for k in sb_turns_list[0]}
        sb_cube = {k: torch.cat([d[k] for d in sb_cube_list], dim=0) for k in sb_cube_list[0]}

        lr_top = 5.5e-5 if r_idx == 1 else 3.2e-5
        lr_base = 2.6e-5 if r_idx == 1 else 1.5e-5
        lr_end = 4.0e-6 if r_idx == 1 else 1.0e-6
        n_st = args.steps_per_round

        opt = build_differential_adamw(model, lr_base=lr_base, lr_top=lr_top, wd=8.0e-5)
        wup = 250

        def mk_lr(lr0: float):
            def _f(si: int) -> float:
                if si < wup:
                    return float(si + 1) / float(wup)
                pr = float(si - wup) / float(max(1, n_st - wup))
                return float((lr_end / lr0) + (1.0 - lr_end / lr0) * 0.5 * (1.0 + np.cos(np.pi * pr)))
            return _f

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=[mk_lr(lr_top), mk_lr(lr_top), mk_lr(lr_base), mk_lr(lr_base)])
        model.train()
        model.drop_prob = 0.0

        sb_tbs, anc_tbs = 1408, 640   # 69% Self-Bellman 2P turns, 31% Anchor 3P/CRN-2T turns
        sb_cbs, anc_cbs = 1024, 512   # 67% Self-Bellman 2P cube, 33% Anchor Rollout/3P cube
        bdb_bs = 384
        n_sbt, n_anct = len(sb_turns["meq"]), len(anchor_turns["meq"])
        n_sbc, n_ancc = len(sb_cube["nd"]), len(anchor_cube["nd"])
        n_bdb, n_dctx = len(bdb_b_t), len(dead_ctx23_g)

        loss_acc = 0.0
        for st in range(1, n_st + 1):
            opt.zero_grad(set_to_none=True)
            i_sbt = torch.randint(0, n_sbt, (sb_tbs,))
            i_ant = torch.randint(0, n_anct, (anc_tbs,))
            i_sbc = torch.randint(0, n_sbc, (sb_cbs,))
            i_anc = torch.randint(0, n_ancc, (anc_cbs,))
            i_bdb = torch.randint(0, n_bdb, (bdb_bs,))

            # Assemble Turn batch [turn_bs, MAX_K, ...]
            turn_bs = sb_tbs + anc_tbs
            tb_b = torch.cat([sb_turns["boards_i8"][i_sbt], anchor_turns["boards_i8"][i_ant]], dim=0)
            tb_g = torch.cat([sb_turns["glob101"][i_sbt], anchor_turns["glob101"][i_ant]], dim=0)
            tb_c = torch.cat([sb_turns["ctx23"][i_sbt], anchor_turns["ctx23"][i_ant]], dim=0)
            tb_bnd = torch.cat([sb_turns["bnd"][i_sbt], anchor_turns["bnd"][i_ant]], dim=0)
            tb_meq = torch.cat([sb_turns["meq"][i_sbt], anchor_turns["meq"][i_ant]], dim=0).to(device)
            tb_msk = torch.cat([sb_turns["msk"][i_sbt], anchor_turns["msk"][i_ant]], dim=0).to(device)

            flat_m_cpu = tb_msk.cpu().view(-1)
            trn_b_g = tb_b.view(-1, 26)[flat_m_cpu].to(device)
            trn_g_g = tb_g.view(-1, 101)[flat_m_cpu].to(device).float()
            trn_c_g = tb_c.view(-1, 23)[flat_m_cpu].to(device).float()
            trn_bnd_g = tb_bnd.view(-1, 2)[flat_m_cpu].to(device).float()

            # Assemble Cube batch
            cb_b_g = torch.cat([sb_cube["boards_i8"][i_sbc], anchor_cube["boards_i8"][i_anc]], dim=0).to(device)
            cb_g_g = torch.cat([sb_cube["glob101"][i_sbc], anchor_cube["glob101"][i_anc]], dim=0).to(device).float()
            cnd_g = torch.cat([sb_cube["cnd"][i_sbc], anchor_cube["cnd"][i_anc]], dim=0).to(device).float()
            ctk_all = torch.cat([sb_cube["ctk"][i_sbc], anchor_cube["ctk"][i_anc]], dim=0).to(device).float()
            cop_all = torch.cat([sb_cube["cop"][i_sbc], anchor_cube["cop"][i_anc]], dim=0).to(device).float()
            bnd_nd = torch.cat([sb_cube["bnd_nd"][i_sbc], anchor_cube["bnd_nd"][i_anc]], dim=0).to(device).float()
            bnd_tk_all = torch.cat([sb_cube["bnd_tk"][i_sbc], anchor_cube["bnd_tk"][i_anc]], dim=0).to(device).float()
            bnd_op_all = torch.cat([sb_cube["bnd_op"][i_sbc], anchor_cube["bnd_op"][i_anc]], dim=0).to(device).float()
            t_nd = torch.cat([sb_cube["nd"][i_sbc], anchor_cube["nd"][i_anc]], dim=0).to(device)
            t_tk_all = torch.cat([sb_cube["tk"][i_sbc], anchor_cube["tk"][i_anc]], dim=0).to(device)
            t_op_all = torch.cat([sb_cube["op"][i_sbc], anchor_cube["op"][i_anc]], dim=0).to(device)
            htk = torch.cat([sb_cube["htk"][i_sbc], anchor_cube["htk"][i_anc]], dim=0).to(device)
            alp_h = torch.cat([sb_cube["alp"][i_sbc], anchor_cube["alp"][i_anc]], dim=0).to(device)[htk]
            bet_h = torch.cat([sb_cube["bet"][i_sbc], anchor_cube["bet"][i_anc]], dim=0).to(device)[htk]
            bev_h = torch.cat([sb_cube["bev"][i_sbc], anchor_cube["bev"][i_anc]], dim=0).to(device)[htk]

            emb_dec = boards_i8_to_emb28_gpu(cb_b_g)
            emb_dec_h, glob_dec_h = emb_dec[htk], cb_g_g[htk]
            ctk_h, cop_h = ctk_all[htk], cop_all[htk]
            bnd_tk_h, bnd_op_h = bnd_tk_all[htk], bnd_op_all[htk]
            t_tk_h, t_op_h = t_tk_all[htk], t_op_all[htk]

            # BearoffDB slice
            emb_bdb = boards_i8_to_emb28_gpu(bdb_b_t[i_bdb].to(device))
            glob_bdb = bdb_g_t[i_bdb].to(device).float()
            dci_b = torch.randint(0, n_dctx, (bdb_bs,), device=device)
            ctx_bdb = dead_ctx23_g[dci_b]
            pay_b = dead_pay6_g[dci_b]
            y_bdb = (bdb_q6_g[i_bdb.to(device)] * pay_b).sum(dim=-1)
            bnd_bdb = torch.stack([pay_b[:, 5], pay_b[:, 2]], dim=-1)

            emb_trn = boards_i8_to_emb28_gpu(trn_b_g)

            m0 = len(emb_dec)
            m1 = m0 + len(emb_dec_h)
            m2 = m1 + len(emb_dec_h)
            m3 = m2 + bdb_bs

            emb_cat = torch.cat([emb_dec, emb_dec_h, emb_dec_h, emb_bdb, emb_trn], dim=0)
            glob_cat = torch.cat([cb_g_g, glob_dec_h, glob_dec_h, glob_bdb, trn_g_g], dim=0)
            ctx_cat = torch.cat([cnd_g, ctk_h, cop_h, ctx_bdb, trn_c_g], dim=0)

            _, raw_all, _ = model.forward_trunk_and_val(emb_cat, glob_cat, ctx_cat)

            p_nd = torch.clamp(raw_all[:m0], min=bnd_nd[:, 0], max=bnd_nd[:, 1])
            p_tk = torch.clamp(raw_all[m0:m1], min=bnd_tk_h[:, 0], max=bnd_tk_h[:, 1])
            p_op = torch.clamp(raw_all[m1:m2], min=bnd_op_h[:, 0], max=bnd_op_h[:, 1])
            p_bdb = torch.clamp(raw_all[m2:m3], min=bnd_bdb[:, 0], max=bnd_bdb[:, 1])
            v_moves_valid = -torch.clamp(raw_all[m3:], min=trn_bnd_g[:, 0], max=trn_bnd_g[:, 1])

            # Pure Quadratic / Wide-Delta Bellman Value + Difference Losses
            loss_nd = scaled_quad_huber(p_nd, t_nd, delta=0.14, ref=0.020)
            loss_bdb = scaled_quad_huber(p_bdb, y_bdb, delta=0.08, ref=0.012)
            t_nd_h = t_nd[htk]
            p_dt = torch.where(bev_h & (p_tk < 0.0), 4.0 * p_tk, alp_h * p_tk + bet_h)
            t_dt = torch.where(bev_h & (t_tk_h < 0.0), 4.0 * t_tk_h, alp_h * t_tk_h + bet_h)

            wtk = torch.where((t_dt >= 0.72) & (t_dt <= 1.28), 8.0, torch.where((t_dt >= 0.40) & (t_dt <= 1.60), 3.0, 0.80))
            loss_tk = (wtk * scaled_quad_huber(p_tk, t_tk_h, delta=0.12, ref=0.018, reduction="none")).mean() / wtk.mean()
            p_off, t_off = torch.clamp(p_dt, max=1.0), torch.clamp(t_dt, max=1.0)
            loss_op = scaled_quad_huber(p_op, t_op_h, delta=0.14, ref=0.020)
            w_dbl = torch.where((t_off - t_nd_h).abs() < 0.16, 5.5, 0.90)
            loss_dbl_m = (w_dbl * scaled_quad_huber(p_off - p_nd[htk], t_off - t_nd_h, delta=0.12, ref=0.018, reduction="none")).mean() / w_dbl.mean()

            tk_zone = (t_dt >= 0.48) & (t_dt <= 1.52)
            if tk_zone.any():
                td_z, pd_z = t_dt[tk_zone], p_dt[tk_zone]
                is_ts = td_z <= 1.0
                n_ts, n_ps = float(max(1, int(is_ts.sum().item()))), float(max(1, int((~is_ts).sum().item())))
                s_bal = torch.where(is_ts, 0.5 * (n_ts + n_ps) / n_ts, 0.5 * (n_ts + n_ps) / n_ps)
                w_tak = s_bal * torch.where((td_z - 1.0).abs() < 0.18, 8.0, 1.5)
                loss_tak_m = (w_tak * scaled_quad_huber(1.0 - pd_z, 1.0 - td_z, delta=0.12, ref=0.016, reduction="none")).mean() / w_tak.mean()
            else:
                loss_tak_m = p_nd.sum() * 0.0

            pred_mat = torch.full((turn_bs, MAX_K), -1e4, dtype=torch.float32, device=device)
            pred_mat.view(-1)[tb_msk.view(-1)] = v_moves_valid
            p_pairs = pred_mat[:, pair_i_g] - pred_mat[:, pair_j_g]
            t_pairs = (tb_meq[:, pair_i_g] - tb_meq[:, pair_j_g]).clamp(min=0.0)
            m_pairs = tb_msk[:, pair_i_g] & tb_msk[:, pair_j_g]
            pair_w = torch.where(
                pair_top1_g.unsqueeze(0),
                torch.where(t_pairs <= 0.165, 5.5, torch.where(t_pairs <= 0.360, 2.2, 0.85)),
                torch.where(t_pairs <= 0.165, 1.30, 0.50),
            )
            loss_pairs = (pair_w[m_pairs] * scaled_quad_huber(p_pairs, t_pairs, delta=0.14, ref=0.018, reduction="none")[m_pairs]).mean() / pair_w[m_pairs].mean()

            reg_mat = torch.where(tb_msk, (tb_meq[:, 0:1] - tb_meq).clamp(min=0.0), torch.zeros_like(tb_meq))
            loss_soft_pr = (F.softmax(pred_mat / 0.011, dim=-1) * reg_mat).sum(dim=-1).mean() * 18.0
            loss_move_lvl = scaled_quad_huber(v_moves_valid, tb_meq.view(-1)[tb_msk.view(-1)], delta=0.14, ref=0.020)

            loss = (
                1.10 * loss_nd
                + 1.75 * loss_tk
                + 1.10 * loss_op
                + 1.40 * loss_dbl_m
                + 2.20 * loss_tak_m
                + 1.00 * loss_bdb
                + 6.20 * loss_pairs
                + 1.60 * loss_soft_pr
                + 1.80 * loss_move_lvl
            )
            loss.backward()
            enforce_block_diag_masks(mask_pairs, zero_grads=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                enforce_block_diag_masks(mask_pairs, zero_grads=False)
                model.emb.weight[EMB_PAD_IDX].zero_()
                cur_decay = min(0.9992, 1.0 - 1.0 / (30.0 + st))
                update_ema(ema_net, model, cur_decay)
                enforce_block_diag_masks(ema_mask_pairs, zero_grads=False)
                ema_net.emb.weight[EMB_PAD_IDX].zero_()

            loss_acc += float(loss.item())
            if st % 2000 == 0 or st == n_st:
                ev_m = gpu_ev.evaluate(ema_net)
                print(
                    f"    [Round {r_idx} step {st:4d}/{n_st}] ({(time.perf_counter()-t0)/60:.1f}m, loss={loss_acc/2000:.4f}) "
                    f"Money1P={ev_m['money_pr']:.3f} (Chk={ev_m['money_chk_pr']:.3f}, Cub={ev_m['money_cub_pr']:.3f}, "
                    f"Dbl={ev_m['money_dbl_pr']:.3f}, Tak={ev_m['money_tak_pr']:.3f}, PureRace={ev_m['purerace_chk_pr']:.3f}) | "
                    f"Match5={ev_m['match5_pr']:.3f} | Snake(RO)={ev_m['snake_pr_ro']:.2f}",
                    flush=True,
                )
                loss_acc = 0.0
                history.append({"round": r_idx, "step": st, **ev_m})
                log_p.write_text(json.dumps(history, indent=2), encoding="utf-8")
                torch.save(ema_net.state_dict(), ARTIFACTS_DIR / f"s13_{args.tag}_r{r_idx}_ema_plain.pt")

    # Polish 78-way + 5-way Cubeless Heads & Export Final .dcfn v5 (flags=3)
    rp_tkm = rp_htk == 1
    ro_b = np.concatenate([rp_b, rp_b[rp_tkm], rp_b[rp_tkm]], axis=0)
    ro_c = np.concatenate([rp_ctx, make_take_ctx_i16(rp_ctx[rp_tkm]), rp_ctx[rp_tkm]], axis=0)
    ro_ica = np.concatenate([
        np.zeros(len(rp_b), dtype=np.uint8),
        np.zeros(int(rp_tkm.sum()), dtype=np.uint8),
        np.ones(int(rp_tkm.sum()), dtype=np.uint8),
    ], axis=0)
    ro_p78 = np.concatenate([rp_nd78, rp_tk78[rp_tkm], rp_opt78[rp_tkm]], axis=0)

    out_dcfn = ARTIFACTS_DIR / f"s13_{args.tag}_cl6.dcfn"
    out_pt = ARTIFACTS_DIR / f"s13_{args.tag}_cl6.pt"
    calib = polish_outcomes_and_cubeless_heads(
        ema_net, device, rng, forb_v,
        ro_b, ro_c, ro_ica, ro_p78, ro_dead_boards, ro_dead_excl6, bdb_boards, bdb_excl6,
        6_000, 12_000, out_dcfn, out_pt,
    )
    final_m = gpu_ev.evaluate(ema_net)
    final_m.update(calib)
    final_m["total_elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    (ARTIFACTS_DIR / f"s13_{args.tag}_summary.json").write_text(json.dumps(final_m, indent=2), encoding="utf-8")
    print(f"\n=== [FINAL SELF-BELLMAN POLISHED SUMMARY] ===\n{json.dumps(final_m, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
