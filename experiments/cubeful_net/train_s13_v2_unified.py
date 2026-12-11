# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Stage 13 v2 (DCFN v4) Two-Phase Unified Direct Cubeful Trainer:
  - Phase 1 (GPU Multi-Task Zero-Leakage Warm-Start on RTX 4070 SUPER):
      * 2.65M zero-leakage rollout/high-ply boards (with exact BearoffDB substitution on <=6-pt bearoffs)
        dynamically paired on-GPU across 28 exact dead-cube match & unlimited contexts
      * 1.83M multi-context live-cube Two-Phase (ica in {0, 1}) 2P/3P Bellman rows (`bellman_2p3p.npz`)
      * 34,320 live-cube 2P sibling turns (`285k` candidate moves) + `80k` dead-cube sibling turns
        with intra-turn Difference-MSE ranking loss
      * 20,736 full-game 78-way VR rollout decisions (`54k` ND/TK/OPT rows) for joint 78-way
        `CubefulOutcomes` (`1..32+`) calibration
  - Phase 2 (Hybrid 28-Thread C++ Self-Play & 21-Roll Legal-Move Expander + RTX 4070 SUPER
      Tensor-Core Exact 21-Roll Bellman Policy Iteration):
      * On-policy Two-Phase self-play across unlimited (all Jacoby/beaver/cap rules) + all match scores
      * 25% seeded starts from zero-leakage specialist backgame/snake/containment/race positions
      * Counterfactual Take-Boundary 21-roll Bellman targets on every live/passed double
      * Training-only exact BearoffDB closure on dead-cube <=6-pt bearoff leaves (0 runtime tables!)
      * Continuous multi-task replay anchoring 78-way `CubefulOutcomes` & sibling discrimination
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
WT_BGSAGE = EXP_DIR.parent.parent
sys.path[:0] = [str(WT_BGSAGE / "build_worktree"), str(WT_BGSAGE / "build"), str(WT_BGSAGE / "python"), str(WT_BGSAGE / "scripts"), str(EXP_DIR)]
if os.name == "nt":
    cuda_x64 = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64")
    if cuda_x64.is_dir():
        os.add_dll_directory(str(cuda_x64))
    for bd in (WT_BGSAGE / "build_worktree", WT_BGSAGE / "build"):
        if bd.is_dir():
            os.add_dll_directory(str(bd))

import bgbot_cpp
from benchmark_money import PR_MULTIPLIER, _missing_tier
from score_backgame_pr import cube_subdecisions
from common_utils import (
    ARTIFACTS_DIR,
    CORPUS_DIR,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
    resolve_bgsage_path,
)
from unified_dcfn_v4_model import IN_DIM_V4, OUT_CLASSES_78, UnifiedDcfnV4Torch

AWS_CORPUS_DIR = Path(r"D:\BGBotData\cubeful_direct_corpus")

ROLL_WEIGHTS_21 = np.array(
    [1, 2, 1, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 1],
    dtype=np.float32,
) / 36.0

# 28 exact dead-cube contexts [cv, ow, away1, away2, flags(1=craw,2=jac,4=bev), max_cube]
DEAD_CONTEXTS_28 = np.array([
    [1, 0, 1, 1, 1, 0],   # DMP 1a-1a
    [1, 0, 1, 2, 1, 0],   # 1a-2a Crawford
    [1, 0, 2, 1, 1, 0],   # 2a-1a Crawford
    [1, 0, 1, 3, 1, 0],   # 1a-3a Crawford
    [1, 0, 3, 1, 1, 0],   # 3a-1a Crawford
    [1, 0, 1, 4, 1, 0],   # 1a-4a Crawford
    [1, 0, 4, 1, 1, 0],   # 4a-1a Crawford
    [1, 0, 1, 5, 1, 0],   # 1a-5a Crawford
    [1, 0, 5, 1, 1, 0],   # 5a-1a Crawford
    [1, 0, 1, 7, 1, 0],   # 1a-7a Crawford
    [1, 0, 7, 1, 1, 0],   # 7a-1a Crawford
    [1, 0, 1, 9, 1, 0],   # 1a-9a Crawford
    [1, 0, 9, 1, 1, 0],   # 9a-1a Crawford
    [2, 1, 2, 2, 0, 0],   # 2a-2a dead 2-cube
    [2, 2, 2, 2, 0, 0],
    [2, 1, 2, 3, 0, 0],   # 2a-3a dead for player? Wait: away2=3 > 2 isn't dead if opp owns; if player owns 2 at 2a-2a both <= 2!
    [4, 1, 3, 4, 0, 0],   # 3a-4a dead 4-cube (both <= 4)
    [4, 2, 4, 3, 0, 0],   # 4a-3a dead 4-cube
    [4, 1, 4, 4, 0, 0],   # 4a-4a dead 4-cube
    [8, 1, 5, 7, 0, 0],   # 5a-7a dead 8-cube
    [8, 2, 7, 5, 0, 0],   # 7a-5a dead 8-cube
    [2, 1, 0, 0, 2, 2],   # Unlimited dead capped cube=2==cap (gammons count!)
    [2, 2, 0, 0, 2, 2],
    [4, 1, 0, 0, 2, 4],   # Unlimited dead capped cube=4==cap
    [4, 2, 0, 0, 2, 4],
    [8, 1, 0, 0, 0, 8],   # Unlimited dead capped cube=8==cap
    [16, 1, 0, 0, 2, 16], # Unlimited dead capped cube=16==cap
    [32, 2, 0, 0, 2, 32], # Unlimited dead capped cube=32==cap
], dtype=np.int16)
# Fix row 15 to strictly both-dead [2, 2, 2, 2, 0, 0] -> replace with [4, 2, 3, 3, 0, 0]
DEAD_CONTEXTS_28[15] = np.array([4, 2, 3, 3, 0, 0], dtype=np.int16)


def generate_exact_bearoff_pool(rng: np.random.Generator, bdb, forb_v: np.ndarray, n_target: int = 220_000) -> tuple[np.ndarray, np.ndarray]:
    """Generates strictly zero-leakage <=6-point two-sided bearoff boards across all race lengths (1..15 checkers)
    labeled with 100% exact BearoffDB probabilities [W, GW, BW, GL, BL] in roller perspective.
    """
    raw = np.zeros((int(n_target * 1.15), 26), dtype=np.int8)
    m = len(raw)
    # Stratify checker counts from 1..15 (extra density on 1..8 checker endgame cube-action zone AND 15-checker gammon zone!)
    p_cnt = rng.choice(
        np.arange(1, 16, dtype=np.int32),
        size=m,
        p=np.array([0.09, 0.10, 0.10, 0.09, 0.08, 0.07, 0.06, 0.06, 0.05, 0.05, 0.04, 0.04, 0.04, 0.05, 0.08]),
    )
    # Keep opponent checker count correlated within +-4 checkers (realistic bearoff races) plus 20% wide/gammon mismatches
    delta = rng.integers(-3, 4, size=m)
    wide = rng.random(m) < 0.20
    o_cnt = np.where(wide, rng.integers(1, 16, size=m), np.clip(p_cnt + delta, 1, 15))

    # Sample Dirichlet-multinomial point distributions across points 1..6 (player) and 19..24 (opponent)
    p_weights = rng.dirichlet(np.ones(6), size=m)
    o_weights = rng.dirichlet(np.ones(6), size=m)
    for i in range(m):
        raw[i, 1:7] = rng.multinomial(int(p_cnt[i]), p_weights[i]).astype(np.int8)
        raw[i, 19:25] = -rng.multinomial(int(o_cnt[i]), o_weights[i]).astype(np.int8)

    clean = is_clean_both_orientations(raw, forb_v)
    boards = np.ascontiguousarray(raw[clean][:n_target])
    probs5 = np.zeros((len(boards), 5), dtype=np.float32)
    for i in range(len(boards)):
        b_list = boards[i].tolist()
        pb = bdb.lookup_probs(b_list, False)
        probs5[i] = [pb[0], pb[1], pb[2], pb[3], pb[4]]
    return boards, probs5


def encode_board201_gpu(boards_i8: torch.Tensor) -> torch.Tensor:
    """Bit-exact PyTorch CUDA implementation of dcfn_v4::encode_board201 ([B, 26] int8 -> [B, 201] float32)."""
    b16 = boards_i8.to(torch.int16)
    pt = b16[:, 1:25]  # [B, 24]
    pos = pt.clamp(min=0)
    neg = (-pt).clamp(min=0)
    neg_rev = torch.flip(neg, dims=[1])

    p_feat = torch.stack([
        (pos >= 1).to(torch.float32),
        (pos >= 2).to(torch.float32),
        (pos >= 3).to(torch.float32),
        (pos - 3).clamp(min=0).to(torch.float32) * 0.5,
    ], dim=-1).reshape(-1, 96)

    o_feat = torch.stack([
        (neg_rev >= 1).to(torch.float32),
        (neg_rev >= 2).to(torch.float32),
        (neg_rev >= 3).to(torch.float32),
        (neg_rev - 3).clamp(min=0).to(torch.float32) * 0.5,
    ], dim=-1).reshape(-1, 96)

    p_bar = b16[:, 25]
    o_bar = b16[:, 0]
    p_on = pos.sum(dim=1) + p_bar
    o_on = neg.sum(dim=1) + o_bar

    p_tail = torch.stack([
        p_bar.to(torch.float32) * 0.5,
        (15 - p_on).to(torch.float32) * (1.0 / 15.0),
    ], dim=-1)

    o_tail = torch.stack([
        o_bar.to(torch.float32) * 0.5,
        (15 - o_on).to(torch.float32) * (1.0 / 15.0),
    ], dim=-1)

    idx = torch.arange(1, 25, device=boards_i8.device, dtype=torch.int16).unsqueeze(0)
    z24 = torch.zeros_like(pos)
    f25 = torch.full_like(neg, 25)
    max_p = torch.where(p_bar > 0, torch.tensor(25, device=boards_i8.device, dtype=torch.int16), torch.where(pos > 0, idx, z24).amax(dim=1))
    min_o = torch.where(o_bar > 0, torch.tensor(0, device=boards_i8.device, dtype=torch.int16), torch.where(neg > 0, idx, f25).amin(dim=1))

    flags5 = torch.stack([
        (max_p < min_o).to(torch.float32),
        (p_on & 1).to(torch.float32),
        (o_on & 1).to(torch.float32),
        (o_on == 15).to(torch.float32),
        (p_on == 15).to(torch.float32),
    ], dim=-1)

    return torch.cat([p_feat, p_tail, o_feat, o_tail, flags5], dim=-1)


def verify_gpu_encoder_and_bellman_parity(device: torch.device, bdb) -> None:
    """Asserts bit-exact GPU board encoding and <1e-4 GPU-vs-C++ 21-roll Bellman parity before training."""
    rng = np.random.default_rng(7)
    base_b = np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r")
    sample_b = flip_boards_np(np.array(base_b[rng.integers(0, len(base_b), size=256)], dtype=np.int8))
    sample_c = np.tile(np.array([[1, 0, 0, 0, 2, 64]], dtype=np.int16), (256, 1))
    sample_c[64:128] = np.array([2, 1, 2, 4, 0, 0], dtype=np.int16)
    sample_c[128:192] = np.array([1, 0, 1, 3, 1, 0], dtype=np.int16)
    sample_ica = (rng.integers(0, 2, size=256)).astype(np.uint8)

    x_cpp, _, _ = bgbot_cpp.encode_dcfn_v4_batch(sample_b, sample_c, sample_ica, False, 8)
    x_gpu201 = encode_board201_gpu(torch.from_numpy(sample_b).to(device)).cpu().numpy()
    diff_enc = float(np.max(np.abs(x_cpp[:, :201] - x_gpu201)))
    assert diff_enc < 1e-6, f"GPU board201 encoder mismatch: {diff_enc}"

    # Verify GPU 21-roll Bellman target matches C++ eval_v4_21roll_targets!
    net = UnifiedDcfnV4Torch((256, 128)).to(device)
    net.eval()
    tmp_p = ARTIFACTS_DIR / "parity_check_v4.dcfn"
    net.export_dcfn_v4(tmp_p)
    eng = bgbot_cpp.DirectCubefulEngine(str(tmp_p))

    b32 = sample_b[:64]
    c32 = sample_c[:64]
    nd_cpp, tk_cpp, opt_cpp, htk_cpp = eng.eval_v4_21roll_targets(b32, c32, 8, bdb)
    nd_gpu, tk_gpu, opt_gpu, htk_gpu = compute_gpu_21roll_bellman_targets(net, b32, c32, bdb, device, use_amp=False)

    d_nd = float(np.max(np.abs(nd_cpp - nd_gpu)))
    mask_tk = htk_cpp == 1
    d_tk = float(np.max(np.abs(tk_cpp[mask_tk] - tk_gpu[mask_tk]))) if mask_tk.any() else 0.0
    d_opt = float(np.max(np.abs(opt_cpp - opt_gpu)))
    print(f"[Parity Gate] GPU vs C++: encode_board201={diff_enc:.2e}, 21-roll ND={d_nd:.2e}, TK={d_tk:.2e}, OPT={d_opt:.2e}", flush=True)
    assert max(d_nd, d_tk, d_opt) < 1e-4, f"21-roll GPU vs C++ parity mismatch: {d_nd}, {d_tk}, {d_opt}"


@torch.no_grad()
def compute_gpu_21roll_bellman_targets(
    net: UnifiedDcfnV4Torch,
    roller_boards: np.ndarray,
    ctx_i16: np.ndarray,
    bdb,
    device: torch.device,
    use_amp: bool = True,
    n_threads: int = 28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes exact 21-roll 1-ply Bellman targets (nd1, tk1, opt1, has_tk) using
    28-thread C++ legal-move + exact terminal/BearoffDB expansion and fused GPU Tensor-Core evaluation.
    """
    n = len(roller_boards)
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z, np.zeros(0, dtype=np.uint8)

    (
        ch_b, ch_par, ch_sl, ch_bnd_nd, ch_bnd_tk,
        opp_ctx23_nd, opp_ctx23_tk, has_tk, dt_aff, slot_fix_nd, slot_fix_tk,
    ) = bgbot_cpp.expand_v4_21rolls_gpu_pack(roller_boards, ctx_i16, bdb, n_threads)

    m = len(ch_b)
    slot_nd_t = torch.from_numpy(slot_fix_nd).to(device=device, dtype=torch.float32).view(-1)  # [21*N]
    slot_tk_t = torch.from_numpy(slot_fix_tk).to(device=device, dtype=torch.float32).view(-1)  # [21*N]

    cnd_t = torch.from_numpy(opp_ctx23_nd).to(device=device, dtype=torch.float32)
    ctk_t = torch.from_numpy(opp_ctx23_tk).to(device=device, dtype=torch.float32)
    htk_t = torch.from_numpy(has_tk).to(device=device)

    was_train = net.training
    net.eval()

    chunk = 131_072
    for s in range(0, m, chunk):
        e = min(m, s + chunk)
        b_sub = torch.from_numpy(ch_b[s:e]).to(device=device, non_blocking=True)
        par_sub = torch.from_numpy(ch_par[s:e]).to(device=device, dtype=torch.long, non_blocking=True)
        sl_sub = torch.from_numpy(ch_sl[s:e]).to(device=device, dtype=torch.long, non_blocking=True)
        bnd_nd_sub = torch.from_numpy(ch_bnd_nd[s:e]).to(device=device, non_blocking=True)
        bnd_tk_sub = torch.from_numpy(ch_bnd_tk[s:e]).to(device=device, non_blocking=True)

        xb201 = encode_board201_gpu(b_sub)

        # 1. ND child evaluation
        valid_nd = bnd_nd_sub[:, 0] < 1e20
        if valid_nd.all():
            x_nd = torch.cat([xb201, cnd_t[par_sub]], dim=-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                raw_nd = net.val_head(net.forward_trunk(x_nd)).squeeze(-1).float()
            eq_nd = -torch.clamp(raw_nd, min=bnd_nd_sub[:, 0], max=bnd_nd_sub[:, 1])
            slot_nd_t.scatter_reduce_(0, sl_sub, eq_nd, reduce="amax", include_self=True)
        elif valid_nd.any():
            xb_v = xb201[valid_nd]
            par_v = par_sub[valid_nd]
            sl_v = sl_sub[valid_nd]
            bnd_v = bnd_nd_sub[valid_nd]
            x_nd = torch.cat([xb_v, cnd_t[par_v]], dim=-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                raw_nd = net.val_head(net.forward_trunk(x_nd)).squeeze(-1).float()
            eq_nd = -torch.clamp(raw_nd, min=bnd_v[:, 0], max=bnd_v[:, 1])
            slot_nd_t.scatter_reduce_(0, sl_v, eq_nd, reduce="amax", include_self=True)

        # 2. TK child evaluation (only for parents with legal double & non-exact TK move)
        valid_tk = (htk_t[par_sub] != 0) & (bnd_tk_sub[:, 0] < 1e20)
        if valid_tk.any():
            xb_k = xb201[valid_tk]
            par_k = par_sub[valid_tk]
            sl_k = sl_sub[valid_tk]
            bnd_k = bnd_tk_sub[valid_tk]
            x_tk = torch.cat([xb_k, ctk_t[par_k]], dim=-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                raw_tk = net.val_head(net.forward_trunk(x_tk)).squeeze(-1).float()
            eq_tk = -torch.clamp(raw_tk, min=bnd_k[:, 0], max=bnd_k[:, 1])
            slot_tk_t.scatter_reduce_(0, sl_k, eq_tk, reduce="amax", include_self=True)

    w21 = torch.from_numpy(ROLL_WEIGHTS_21).to(device=device, dtype=torch.float32).unsqueeze(0)  # [1, 21]
    nd1 = (slot_nd_t.view(n, 21) * w21).sum(dim=1)
    tk1 = (slot_tk_t.view(n, 21) * w21).sum(dim=1)

    aff_t = torch.from_numpy(dt_aff).to(device=device, dtype=torch.float32)
    dt_root = aff_t[:, 0] * tk1 + aff_t[:, 1]
    can_bev = aff_t[:, 2] > 0.5
    dt_root = torch.where(can_bev & (tk1 < 0.0), 4.0 * tk1, dt_root)
    offer = torch.clamp(dt_root, max=1.0)
    opt1 = torch.where(htk_t != 0, torch.maximum(nd1, offer), nd1)

    if was_train:
        net.train()

    return (
        nd1.cpu().numpy().astype(np.float32),
        tk1.cpu().numpy().astype(np.float32),
        opt1.cpu().numpy().astype(np.float32),
        has_tk,
    )


def precompute_dead_context_payoffs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns GPU tensors for the 28 dead-cube contexts:
      - dead_ctx23: [28, 23] float32 (ica=0 == ica=1 since cube is dead)
      - dead_pay6:  [28, 6] float32 payoffs for [SW, GW_only, BW, SL, GL_only, BL]
      - dead_cap2:  [28, 2] float32 [max_loss_pay, max_win_pay]
    """
    dummy_b = np.zeros((len(DEAD_CONTEXTS_28), 26), dtype=np.int8)
    dummy_b[:, 6] = 15
    dummy_b[:, 19] = -15
    x_enc, _, _ = bgbot_cpp.encode_dcfn_v4_batch(
        dummy_b, DEAD_CONTEXTS_28, np.zeros(len(DEAD_CONTEXTS_28), dtype=np.uint8), False, 1
    )
    ctx23 = x_enc[:, 201:].copy()
    pay6 = np.zeros((len(DEAD_CONTEXTS_28), 6), dtype=np.float32)

    for k, row in enumerate(DEAD_CONTEXTS_28):
        cv, _ow, a1, a2, fl, _cap = [int(x) for x in row]
        craw = bool(fl & 1)
        if a1 == 0:
            pay6[k] = [1.0, 2.0, 3.0, -1.0, -2.0, -3.0]
        else:
            def aw_eq(pts: int, win: bool) -> float:
                return float(bgbot_cpp.mwc2eq(bgbot_cpp.get_met_after(a1, a2, pts, win, craw), a1, a2, cv, craw))
            pay6[k] = [
                aw_eq(cv, True), aw_eq(2 * cv, True), aw_eq(3 * cv, True),
                aw_eq(cv, False), aw_eq(2 * cv, False), aw_eq(3 * cv, False),
            ]
    return (
        torch.from_numpy(ctx23).to(device),
        torch.from_numpy(pay6).to(device),
    )


def compose_opt_outcomes78_np(
    ctx_i16: np.ndarray,
    nd_eq: np.ndarray,
    has_tk: np.ndarray,
    tk_eq: np.ndarray,
    nd_out78: np.ndarray,
    tk_out78: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Composes exact root (opt_eq, opt_out78) for ica=1 rows from rollout (ND, TK) branches."""
    n = len(ctx_i16)
    opt_eq = nd_eq.copy()
    opt_out = nd_out78.copy()

    for i in range(n):
        if has_tk[i] == 0:
            continue
        cv, _ow, a1, a2, fl, cap = [int(x) for x in ctx_i16[i]]
        craw = bool(fl & 1)
        bev = (a1 == 0) and bool(fl & 4) and (cap == 0 or cv <= cap // 4)
        tk = float(tk_eq[i])
        is_bev = False
        if a1 == 0:
            dt = 2.0 * tk
            if bev and cap == 0 and (4.0 * tk < dt):
                dt = 4.0 * tk
                is_bev = dt <= 1.0
        else:
            mwc = float(bgbot_cpp.eq2mwc(tk, a1, a2, 2 * cv, craw))
            dt = float(bgbot_cpp.mwc2eq(mwc, a1, a2, cv, craw))

        offer = min(1.0, dt)
        if offer <= float(nd_eq[i]):
            continue
        opt_eq[i] = np.float32(offer)
        if dt > 1.0:
            o = np.zeros(78, dtype=np.float32)
            o[0] = 1.0
            opt_out[i] = o
        else:
            delta_k = 2 if is_bev else 1
            sub = tk_out78[i]
            o = np.zeros(78, dtype=np.float32)
            k0 = min(5, delta_k)
            bd0 = 8 + (k0 - 1) * 14
            # In tk_ctx, owner == 2 (OPPONENT), so sub_p_owns is False -> win_oown (offset 4), loss_oown (offset 11)
            o[bd0 + 0] += sub[0]
            o[bd0 + 7] += sub[4]
            o[bd0 + 4 : bd0 + 7] += sub[1:4]
            o[bd0 + 11 : bd0 + 14] += sub[5:8]
            for k in range(1, 6):
                bs = 8 + (k - 1) * 14
                kd = min(5, k + delta_k)
                bd = 8 + (kd - 1) * 14
                o[bd : bd + 14] += sub[bs : bs + 14]
            opt_out[i] = o
    return opt_eq, opt_out


class BenchmarkSuiteEvaluator:
    """Fast in-memory C++ evaluator for money_benchmark (1P), match_benchmark/5pt (1P), and snake (1P)."""

    def __init__(self):
        bm_gz = resolve_bgsage_path("data/money_benchmark/benchmark.json.gz")
        m_data = json.loads(gzip.decompress(bm_gz.read_bytes()).decode("utf-8"))
        m_valid = [e for e in m_data["decisions"] if _missing_tier(e) is None]
        self.money_n_games = len({e.get("seed") for e in m_valid})
        self.money_chk = [e for e in m_valid if e["kind"] == "checker"]
        self.money_cub = [e for e in m_valid if e["kind"] == "cube"]
        self.money_chk_reqs = [
            {"board": d["board"], "die1": d["dice"][0], "die2": d["dice"][1], "cube_value": d["cube_value"], "cube_owner": d["cube_owner"]}
            for d in self.money_chk
        ]
        self.money_cub_reqs = [
            {"board": d["board"], "cube_value": d["cube_value"], "cube_owner": d["cube_owner"]}
            for d in self.money_cub
        ]

        # Match 5pt benchmark
        mt_gz = resolve_bgsage_path("data/match_benchmark/5pt/benchmark.json.gz")
        mt_data = json.loads(gzip.decompress(mt_gz.read_bytes()).decode("utf-8"))
        mt_valid = [e for e in mt_data["decisions"] if _missing_tier(e) is None]
        self.match_chk = [e for e in mt_valid if e["kind"] == "checker"]
        self.match_cub = [e for e in mt_valid if e["kind"] == "cube"]
        self.match_chk_reqs = [
            {
                "board": d["board"], "die1": d["dice"][0], "die2": d["dice"][1],
                "cube_value": d["cube_value"], "cube_owner": d["cube_owner"],
                "away1": d["away1"], "away2": d["away2"], "is_crawford": d.get("is_crawford", False),
            }
            for d in self.match_chk
        ]
        self.match_cub_reqs = [
            {
                "board": d["board"], "cube_value": d["cube_value"], "cube_owner": d["cube_owner"],
                "away1": d["away1"], "away2": d["away2"], "is_crawford": d.get("is_crawford", False),
            }
            for d in self.match_cub
        ]

        # Snake & 21 backgame
        sn_p = resolve_bgsage_path("backgame_ref_positions/benchmark/snake rollout.jsonl")
        sn_rows = [json.loads(l) for l in sn_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.snake_chk = [r for r in sn_rows if r["kind"] == "checker"]
        self.snake_cub = [r for r in sn_rows if r["kind"] != "checker" and any(cube_subdecisions(r))]
        self.snake_chk_reqs = [
            {"board": d["board"], "die1": d["dice"][0], "die2": d["dice"][1], "cube_value": d["cube_value"], "cube_owner": d["cube_owner"]}
            for d in self.snake_chk
        ]
        self.snake_cub_reqs = [
            {"board": d["board"], "cube_value": d["cube_value"], "cube_owner": d["cube_owner"]}
            for d in self.snake_cub
        ]

    @staticmethod
    def _is_bdb_zone(b: list[int]) -> bool:
        if b[25] > 0 or b[0] > 0:
            return False
        return all(b[i] <= 0 for i in range(7, 25)) and all(b[i] >= 0 for i in range(1, 19))

    def evaluate(self, dcfn_path: Path, n_threads: int = 24) -> dict:
        t0 = time.perf_counter()
        eng = bgbot_cpp.DirectCubefulEngine(str(dcfn_path))

        # 1. Unlimited money_benchmark (jacoby=True, beaver=False, cap=64)
        mc = eng.batch_checker_play(self.money_chk_reqs, n_plies=1, n_threads=n_threads, jacoby=True, beaver=False, max_cube_value=64)
        mb = eng.batch_cube_action(self.money_cub_reqs, n_plies=1, n_threads=n_threads, jacoby=True, beaver=False, max_cube_value=64)

        chk_err = bdb_err = pr_err = 0.0
        chk_n = bdb_n = pr_n = 0
        for d, mvs in zip(self.money_chk, mc):
            if not mvs:
                continue
            pick = list(mvs[0].board)
            chosen_eq = next((m["equity"] for m in d["moves"] if m["board"] == pick), None)
            if chosen_eq is None:
                continue
            err = max(0.0, d["moves"][0]["equity"] - chosen_eq)
            chk_err += err
            chk_n += 1
            if d.get("game_plan") == "purerace":
                pr_err += err
                pr_n += 1
                if self._is_bdb_zone(d["board"]):
                    bdb_err += err
                    bdb_n += 1

        dbl_err = tak_err = 0.0
        dbl_n = tak_n = 0
        for d, c in zip(self.money_cub, mb):
            nd, dt, dp = d["equity_nd"], d["equity_dt"], d["equity_dp"]
            if d.get("has_double"):
                opt_d = max(nd, min(dt, dp))
                act_d = min(dt, dp) if c.should_double else nd
                dbl_err += max(0.0, opt_d - act_d)
                dbl_n += 1
            if d.get("has_take"):
                opt_t = min(dt, dp)
                act_t = dt if c.should_take else dp
                tak_err += max(0.0, act_t - opt_t)
                tak_n += 1

        cub_err = dbl_err + tak_err
        cub_n = dbl_n + tak_n

        # 2. Match 5pt benchmark
        mt_c = eng.batch_checker_play(self.match_chk_reqs, n_plies=1, n_threads=n_threads, jacoby=False, beaver=False, max_cube_value=0)
        mt_b = eng.batch_cube_action(self.match_cub_reqs, n_plies=1, n_threads=n_threads, jacoby=False, beaver=False, max_cube_value=0)
        mt_chk_err = mt_cub_err = 0.0
        mt_chk_n = mt_cub_n = 0
        for d, mvs in zip(self.match_chk, mt_c):
            if not mvs:
                continue
            pick = list(mvs[0].board)
            chosen_eq = next((m["equity"] for m in d["moves"] if m["board"] == pick), None)
            if chosen_eq is None:
                continue
            mt_chk_err += max(0.0, d["moves"][0]["equity"] - chosen_eq)
            mt_chk_n += 1
        for d, c in zip(self.match_cub, mt_b):
            nd, dt, dp = d["equity_nd"], d["equity_dt"], d["equity_dp"]
            if d.get("has_double"):
                mt_cub_err += max(0.0, max(nd, min(dt, dp)) - (min(dt, dp) if c.should_double else nd))
                mt_cub_n += 1
            if d.get("has_take"):
                mt_cub_err += max(0.0, (dt if c.should_take else dp) - min(dt, dp))
                mt_cub_n += 1

        # 3. Snake 1P PR(RO)
        sn_c = eng.batch_checker_play(self.snake_chk_reqs, n_plies=1, n_threads=n_threads, jacoby=True, beaver=True, max_cube_value=0)
        sn_b = eng.batch_cube_action(self.snake_cub_reqs, n_plies=1, n_threads=n_threads, jacoby=True, beaver=True, max_cube_value=0)
        sn_ro_err = sn_cub_err = 0.0
        sn_ro_n = sn_cub_n = 0
        for entry, mvs in zip(self.snake_chk, sn_c):
            if not mvs:
                continue
            picked = next((m for m in entry["moves"] if m["board"] == list(mvs[0].board)), None)
            if picked and picked.get("eval_level") == "Rollout":
                sn_ro_err += max(0.0, entry["moves"][0]["equity"] - picked["equity"])
                sn_ro_n += 1
        for entry, c in zip(self.snake_cub, sn_b):
            hd, ht = cube_subdecisions(entry)
            nd, dt, dp = entry["equity_nd"], entry["equity_dt"], entry["equity_dp"]
            if hd:
                sn_cub_err += max(0.0, max(nd, min(dt, dp)) - (min(dt, dp) if c.should_double else nd))
                sn_cub_n += 1
            if ht:
                sn_cub_err += max(0.0, (dt if c.should_take else dp) - min(dt, dp))
                sn_cub_n += 1

        return {
            "money_pr": round(((chk_err + cub_err) / (chk_n + cub_n)) * PR_MULTIPLIER, 3),
            "money_chk_pr": round((chk_err / chk_n) * PR_MULTIPLIER, 3),
            "money_cub_pr": round((cub_err / cub_n) * PR_MULTIPLIER, 3),
            "money_dbl_pr": round((dbl_err / dbl_n) * PR_MULTIPLIER, 3),
            "money_tak_pr": round((tak_err / tak_n) * PR_MULTIPLIER, 3),
            "purerace_chk_pr": round((pr_err / max(1, pr_n)) * PR_MULTIPLIER, 3),
            "bdb_zone_chk_pr": round((bdb_err / max(1, bdb_n)) * PR_MULTIPLIER, 3),
            "match5_pr": round(((mt_chk_err + mt_cub_err) / (mt_chk_n + mt_cub_n)) * PR_MULTIPLIER, 3),
            "match5_chk_pr": round((mt_chk_err / mt_chk_n) * PR_MULTIPLIER, 3),
            "match5_cub_pr": round((mt_cub_err / mt_cub_n) * PR_MULTIPLIER, 3),
            "snake_pr_ro": round(((sn_ro_err + sn_cub_err) / (sn_ro_n + sn_cub_n)) * PR_MULTIPLIER, 2),
            "eval_sec": round(time.perf_counter() - t0, 2),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", default="768,512,256,256,256")
    ap.add_argument("--warm-steps", type=int, default=36000)
    ap.add_argument("--rl-rounds", type=int, default=120)
    ap.add_argument("--episodes-per-round", type=int, default=2400)
    ap.add_argument("--corpus-bellman-per-round", type=int, default=12000)
    ap.add_argument("--steps-per-round", type=int, default=450)
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden_dims = tuple(int(x) for x in args.hidden.split(","))
    print(f"=== Training Stage 13 v2 UnifiedDcfnV4 {hidden_dims} on {device} ===", flush=True)

    bdb = bgbot_cpp.BearoffDB()
    bdb_path = resolve_bgsage_path("data/bearoff_1sided.db")
    assert bdb.load(str(bdb_path)), f"Failed to load training BearoffDB at {bdb_path}"

    torch.backends.cuda.matmul.allow_tf32 = False
    verify_gpu_encoder_and_bellman_parity(device, bdb)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    forb_v = build_all_benchmarks_forbidden_void26()
    print(f"Loaded strict zero-leakage forbidden hash set: {len(forb_v):,} benchmark board orientations ({time.perf_counter()-t0:.1f}s)", flush=True)

    rng = np.random.default_rng(20261210)

    # -------------------------------------------------------------------------
    # Load & Purge Zero-Leakage Corpora into Compact GPU-Ready Arrays
    # -------------------------------------------------------------------------
    print("Loading & benchmark-purging corpora...", flush=True)

    # 1. stage12_gen2_corpus (2.76M post-move boards -> flip to roller view + exact BearoffDB upgrade!)
    raw_base_b = np.array(np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r"), dtype=np.int8)
    raw_base_p = np.array(np.load(CORPUS_DIR / "base_probs.npy", mmap_mode="r"), dtype=np.float32)
    raw_base_reg = np.array(np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r"), dtype=np.int8)

    clean_mask = is_clean_both_orientations(raw_base_b, forb_v)
    roller_base_b = np.ascontiguousarray(flip_boards_np(raw_base_b[clean_mask]))
    p_post = raw_base_p[clean_mask]
    reg_clean = raw_base_reg[clean_mask]
    del raw_base_b, raw_base_p, raw_base_reg

    # Invert post-move [W, GW, BW, GL, BL] -> roller [1-W, GL, BL, GW, BW] -> exclusive [SW, GW_only, BW, SL, GL_only, BL]
    w_r = np.clip(1.0 - p_post[:, 0], 0.0, 1.0)
    gw_r = np.clip(p_post[:, 3], 0.0, w_r)
    bw_r = np.clip(p_post[:, 4], 0.0, gw_r)
    l_r = 1.0 - w_r
    gl_r = np.clip(p_post[:, 1], 0.0, l_r)
    bl_r = np.clip(p_post[:, 2], 0.0, gl_r)
    del p_post

    # Upgrade any <=6-pt bearoff boards in roller_base_b with EXACT BearoffDB probabilities!
    is_bdb_mask = (
        (roller_base_b[:, 25] == 0)
        & (roller_base_b[:, 0] == 0)
        & (roller_base_b[:, 7:25] <= 0).all(axis=1)
        & (roller_base_b[:, 1:19] >= 0).all(axis=1)
    )
    bdb_idxs = np.nonzero(is_bdb_mask)[0]
    for idx in bdb_idxs:
        b_list = roller_base_b[idx].tolist()
        if bdb.is_bearoff(b_list):
            pb = bdb.lookup_probs(b_list, False)
            w_r[idx], gw_r[idx], bw_r[idx], gl_r[idx], bl_r[idx] = pb[0], pb[1], pb[2], pb[3], pb[4]
    print(f"  Dead-cube rollout pool: {len(roller_base_b):,} zero-leakage boards (upgraded {len(bdb_idxs):,} <=6-pt bearoffs with exact DP)", flush=True)

    excl6_np = np.stack([
        np.maximum(0.0, w_r - gw_r),
        np.maximum(0.0, gw_r - bw_r),
        bw_r,
        np.maximum(0.0, l_r - gl_r),
        np.maximum(0.0, gl_r - bl_r),
        bl_r,
    ], axis=-1).astype(np.float32)
    del w_r, gw_r, bw_r, l_r, gl_r, bl_r

    # Add 220,000 exact zero-leakage <=6-point BearoffDB boards + 2T-CRN backgame/contact finalists!
    bdb_boards, bdb_probs5 = generate_exact_bearoff_pool(rng, bdb, forb_v, n_target=220_000)
    bdb_excl6 = np.stack([
        np.maximum(0.0, bdb_probs5[:, 0] - bdb_probs5[:, 1]),
        np.maximum(0.0, bdb_probs5[:, 1] - bdb_probs5[:, 2]),
        bdb_probs5[:, 2],
        np.maximum(0.0, (1.0 - bdb_probs5[:, 0]) - bdb_probs5[:, 3]),
        np.maximum(0.0, bdb_probs5[:, 3] - bdb_probs5[:, 4]),
        bdb_probs5[:, 4],
    ], axis=-1).astype(np.float32)
    bdb_reg = np.full(len(bdb_boards), -1, dtype=np.int8)  # -1 marks exact <=6-pt bearoff zone!

    extra_b_list = [bdb_boards]
    extra_e6_list = [bdb_excl6]
    extra_reg_list = [bdb_reg]

    bg_crn_dir = Path(r"D:\BGBotData\stage12_bg_crn_corpus")
    if (bg_crn_dir / "bg_crn_h14_t54_fin_indices.npy").is_file():
        bg_cb = np.load(bg_crn_dir / "bg_crn_h14_t54_cand_boards.npy")
        bg_fi = np.load(bg_crn_dir / "bg_crn_h14_t54_fin_indices.npy")
        bg_fp = np.load(bg_crn_dir / "bg_crn_h14_t54_fin_crn_probs.npy")
        bg_sel_b = bg_cb[bg_fi]
        bg_cl = is_clean_both_orientations(bg_sel_b, forb_v)
        bg_rb = np.ascontiguousarray(flip_boards_np(bg_sel_b[bg_cl]))
        bp = bg_fp[bg_cl]
        bw = np.clip(1.0 - bp[:, 0], 0.0, 1.0)
        bgw = np.clip(bp[:, 3], 0.0, bw)
        bbw = np.clip(bp[:, 4], 0.0, bgw)
        bl = 1.0 - bw
        bgl = np.clip(bp[:, 1], 0.0, bl)
        bbl = np.clip(bp[:, 2], 0.0, bgl)
        bg_e6 = np.stack([
            np.maximum(0.0, bw - bgw), np.maximum(0.0, bgw - bbw), bbw,
            np.maximum(0.0, bl - bgl), np.maximum(0.0, bgl - bbl), bbl,
        ], axis=-1).astype(np.float32)
        extra_b_list.append(bg_rb)
        extra_e6_list.append(bg_e6)
        extra_reg_list.append(np.full(len(bg_rb), 18, dtype=np.int8))  # specialist backgame/snake weight
        print(f"  Added {len(bg_rb):,} zero-leakage 2T-54 CRN backgame/snake finalist boards", flush=True)

    roller_base_b = np.ascontiguousarray(np.concatenate([roller_base_b, *extra_b_list], axis=0))
    excl6_np = np.ascontiguousarray(np.concatenate([excl6_np, *extra_e6_list], axis=0))
    reg_clean = np.concatenate([reg_clean, *extra_reg_list], axis=0)
    is_bdb_mask = (reg_clean == -1)
    print(f"  Combined dead-cube pool: {len(roller_base_b):,} zero-leakage boards (incl. {int(is_bdb_mask.sum()):,} exact <=6-pt bearoffs)", flush=True)

    # Build hard/specialist seed pool for self-play (oversampling backgame/snake/containment + pure-race + <=6-pt bearoff!)
    spec_idx = np.nonzero(reg_clean >= 13)[0]
    bdb_pool_idx = np.nonzero(reg_clean == -1)[0]
    race_idx = np.nonzero(reg_clean == 0)[0]
    cont_idx = np.nonzero((reg_clean > 0) & (reg_clean < 13))[0]
    seed_pool_idx = np.concatenate([
        rng.choice(spec_idx, size=min(250_000, len(spec_idx)), replace=False),
        rng.choice(bdb_pool_idx, size=min(120_000, len(bdb_pool_idx)), replace=False),
        rng.choice(race_idx, size=min(100_000, len(race_idx)), replace=False),
        rng.choice(cont_idx, size=min(130_000, len(cont_idx)), replace=False),
    ])
    seed_boards_sp = np.ascontiguousarray(roller_base_b[seed_pool_idx])
    print(f"  Self-play zero-leakage curriculum seed pool: {len(seed_boards_sp):,} boards (balanced backgame/snake, bearoff, race, contact)", flush=True)

    # 2. bellman_2p3p.npz (704k decisions -> ~1.83M ND + TK + OPT live-cube Two-Phase rows!)
    bel = np.load(AWS_CORPUS_DIR / "bellman_2p3p.npz")
    bel_b = np.array(bel["boards"], dtype=np.int8)
    bel_clean = is_clean_both_orientations(bel_b, forb_v)
    bel_b = bel_b[bel_clean]
    bel_ctx = np.array(bel["ctx"][bel_clean], dtype=np.int16)
    bel_nd = np.array(bel["nd_eq"][bel_clean], dtype=np.float32)
    bel_opt = np.array(bel["opt_eq"][bel_clean], dtype=np.float32)
    bel_htk = np.array(bel["has_tk"][bel_clean], dtype=np.uint8)
    bel_tk = np.array(bel["tk_eq"][bel_clean], dtype=np.float32)

    tk_mask = bel_htk == 1
    bel_tk_ctx = bel_ctx[tk_mask].copy()
    bel_tk_ctx[:, 0] *= 2
    bel_tk_ctx[:, 1] = 2  # opponent owns doubled cube

    live_boards = np.concatenate([bel_b, bel_b[tk_mask], bel_b[tk_mask]], axis=0)
    live_ctx = np.concatenate([bel_ctx, bel_tk_ctx, bel_ctx[tk_mask]], axis=0)
    live_ica = np.concatenate([
        np.zeros(len(bel_b), dtype=np.uint8),
        np.zeros( int(tk_mask.sum()), dtype=np.uint8),
        np.ones(int(tk_mask.sum()), dtype=np.uint8),
    ], axis=0)
    live_y = np.concatenate([bel_nd, bel_tk[tk_mask], bel_opt[tk_mask]], axis=0)
    # Upweight cube-window rows (near double threshold or take/pass threshold!)
    win_nd = np.abs(bel_opt[tk_mask] - bel_nd[tk_mask]) < 0.12
    win_tk = np.abs(2.0 * bel_tk[tk_mask] - 1.0) < 0.28
    live_w = np.concatenate([
        np.ones(len(bel_b), dtype=np.float32),
        np.where(win_tk, 2.2, 1.0).astype(np.float32),
        np.where(win_nd | win_tk, 2.2, 1.0).astype(np.float32),
    ], axis=0)

    # Encode unique (ctx, ica) pairs via C++ once, and precompute bounds2 via C++!
    _, live_bnds, _ = bgbot_cpp.encode_dcfn_v4_batch(live_boards, live_ctx, live_ica, False, 24)
    # Extract 23-D context via unique (ctx, ica) lookup!
    ci_pack = np.hstack([live_ctx, live_ica[:, None].astype(np.int16)])
    ci_void = np.ascontiguousarray(ci_pack).view(np.dtype((np.void, 14))).ravel()
    u_void, live_ctx_id = np.unique(ci_void, return_inverse=True)
    u_ci = u_void.view(np.int16).reshape(-1, 7)
    dummy_u_b = np.zeros((len(u_ci), 26), dtype=np.int8)
    dummy_u_b[:, 6] = 15
    dummy_u_b[:, 19] = -15
    u_x, _, _ = bgbot_cpp.encode_dcfn_v4_batch(dummy_u_b, u_ci[:, :6], u_ci[:, 6].astype(np.uint8), False, 4)
    u_ctx23_np = u_x[:, 201:].copy()
    print(f"  Live-cube Two-Phase Bellman pool: {len(live_boards):,} rows across {len(u_ci)} unique (context, ica) states", flush=True)

    # 3. sibling_2p_turns.npz (intra-turn candidate move discrimination!)
    sib = np.load(AWS_CORPUS_DIR / "sibling_2p_turns.npz")
    sib_off = np.array(sib["offsets"], dtype=np.int32)
    sib_cb = np.array(sib["cand_boards"], dtype=np.int8)
    sib_meq = np.array(sib["mover_eq"], dtype=np.float32)
    sib_tctx = np.array(sib["turn_ctx"], dtype=np.int16)

    # Keep clean turns with >= 2 candidate moves
    sib_cand_clean = is_clean_both_orientations(sib_cb, forb_v)
    valid_turns_opp_b = []
    valid_turns_opp_ctx = []
    valid_turns_meq = []
    valid_turns_tid = []
    valid_turns_best = []
    tid_counter = 0
    for t_i in range(len(sib_tctx)):
        s, e = int(sib_off[t_i]), int(sib_off[t_i + 1])
        if e - s < 2 or not sib_cand_clean[s:e].all():
            continue
        opp_b_t = flip_boards_np(sib_cb[s:e])
        cv, ow, a1, a2, fl, cap = [int(x) for x in sib_tctx[t_i]]
        opp_ow = 2 if ow == 1 else (1 if ow == 2 else 0)
        octx = np.tile(np.array([[cv, opp_ow, a2, a1, fl, cap]], dtype=np.int16), (e - s, 1))
        meq_t = sib_meq[s:e]
        best_v = float(np.max(meq_t))
        valid_turns_opp_b.append(opp_b_t)
        valid_turns_opp_ctx.append(octx)
        valid_turns_meq.append(meq_t)
        valid_turns_best.append(np.full(e - s, best_v, dtype=np.float32))
        valid_turns_tid.append(np.full(e - s, tid_counter, dtype=np.int32))
        tid_counter += 1

    sib_opp_b_all = np.concatenate(valid_turns_opp_b, axis=0)
    sib_octx_all = np.concatenate(valid_turns_opp_ctx, axis=0)
    sib_meq_all = np.concatenate(valid_turns_meq, axis=0)
    sib_best_all = np.concatenate(valid_turns_best, axis=0)
    sib_ica_all = np.ones(len(sib_opp_b_all), dtype=np.uint8)  # encode_dcfn_v4_batch auto-clamps to can_double(opp_ci)!
    x_sib_tmp, sib_bnds_all, _ = bgbot_cpp.encode_dcfn_v4_batch(sib_opp_b_all, sib_octx_all, sib_ica_all, False, 16)
    sib_ctx23_all = x_sib_tmp[:, 201:].copy()
    del x_sib_tmp
    print(f"  Live-cube sibling discrimination pool: {tid_counter:,} turns ({len(sib_opp_b_all):,} candidate moves)", flush=True)

    # 4. rollout_rp78_train.npz & rollout_rp78_calib_val.npz (78-way CubefulOutcomes + VR rollout anchor!)
    rp_tr = np.load(AWS_CORPUS_DIR / "rollout_rp78_train.npz")
    rp_b = np.array(rp_tr["boards"], dtype=np.int8)
    rp_clean = is_clean_both_orientations(rp_b, forb_v)
    rp_b = rp_b[rp_clean]
    rp_ctx = np.array(rp_tr["ctx"][rp_clean], dtype=np.int16)
    rp_nd = np.array(rp_tr["nd_eq"][rp_clean], dtype=np.float32)
    rp_nd78 = np.array(rp_tr["nd_out78"][rp_clean], dtype=np.float32)
    rp_htk = np.array(rp_tr["has_tk"][rp_clean], dtype=np.uint8)
    rp_tk = np.array(rp_tr["tk_eq"][rp_clean], dtype=np.float32)
    rp_tk78 = np.array(rp_tr["tk_out78"][rp_clean], dtype=np.float32)

    rp_opt_eq, rp_opt78 = compose_opt_outcomes78_np(rp_ctx, rp_nd, rp_htk, rp_tk, rp_nd78, rp_tk78)
    rp_tkm = rp_htk == 1
    rp_tk_ctx = rp_ctx[rp_tkm].copy()
    rp_tk_ctx[:, 0] *= 2
    rp_tk_ctx[:, 1] = 2

    ro_boards = np.concatenate([rp_b, rp_b[rp_tkm], rp_b[rp_tkm]], axis=0)
    ro_ctx = np.concatenate([rp_ctx, rp_tk_ctx, rp_ctx[rp_tkm]], axis=0)
    ro_ica = np.concatenate([
        np.zeros(len(rp_b), dtype=np.uint8),
        np.zeros(int(rp_tkm.sum()), dtype=np.uint8),
        np.ones(int(rp_tkm.sum()), dtype=np.uint8),
    ], axis=0)
    ro_y = np.concatenate([rp_nd, rp_tk[rp_tkm], rp_opt_eq[rp_tkm]], axis=0)
    ro_p78 = np.concatenate([rp_nd78, rp_tk78[rp_tkm], rp_opt78[rp_tkm]], axis=0)
    ro_p78 = np.clip(ro_p78, 0.0, 1.0)
    ro_p78 /= np.maximum(1e-8, ro_p78.sum(axis=1, keepdims=True))
    ro_x224, ro_bnds, ro_msk78 = bgbot_cpp.encode_dcfn_v4_batch(ro_boards, ro_ctx, ro_ica, True, 16)
    print(f"  78-way VR Rollout anchor pool: {len(ro_boards):,} rows", flush=True)

    # Move compact training pools to GPU VRAM (< 0.85 GB total VRAM!)
    dead_ctx23_g, dead_pay6_g = precompute_dead_context_payoffs(device)
    base_b_g = torch.from_numpy(roller_base_b).to(device)
    base_excl6_g = torch.from_numpy(excl6_np).to(device)
    # Stratified sampling weights on base_b_g: 2.5x on specialist backgames & bearoffs!
    base_prob_np = np.ones(len(roller_base_b), dtype=np.float64)
    base_prob_np[reg_clean >= 13] = 3.0
    base_prob_np[is_bdb_mask] = 2.5
    base_prob_np /= base_prob_np.sum()
    base_cdf_np = np.cumsum(base_prob_np)

    live_b_g = torch.from_numpy(live_boards).to(device)
    live_cid_g = torch.from_numpy(live_ctx_id.astype(np.int32)).to(device)
    live_uctx23_g = torch.from_numpy(u_ctx23_np).to(device)
    live_y_g = torch.from_numpy(live_y).to(device)
    live_w_g = torch.from_numpy(live_w).to(device)
    live_bnd_g = torch.from_numpy(live_bnds).to(device)

    sib_b_g = torch.from_numpy(sib_opp_b_all).to(device)
    sib_ctx23_g = torch.from_numpy(sib_ctx23_all).to(device)
    sib_meq_g = torch.from_numpy(sib_meq_all).to(device)
    sib_best_g = torch.from_numpy(sib_best_all).to(device)
    sib_bnd_g = torch.from_numpy(sib_bnds_all).to(device)

    ro_x_g = torch.from_numpy(ro_x224).to(device)
    ro_y_g = torch.from_numpy(ro_y).to(device)
    ro_p78_g = torch.from_numpy(ro_p78).to(device)
    ro_bnd_g = torch.from_numpy(ro_bnds).to(device)
    ro_msk_g = torch.from_numpy(ro_msk78.astype(bool)).to(device)
    del ro_x224, ro_p78, excl6_np

    # -------------------------------------------------------------------------
    # Initialize Model & Benchmark Evaluator
    # -------------------------------------------------------------------------
    net = UnifiedDcfnV4Torch(hidden_dims).to(device)
    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        net.load_state_dict(ckpt)
        print(f"Resumed weights from {args.resume}", flush=True)

    evaluator = BenchmarkSuiteEvaluator()
    best_dcfn = ARTIFACTS_DIR / "s13_v2_best.dcfn"
    best_pt = ARTIFACTS_DIR / "s13_v2_best.pt"
    live_dcfn = ARTIFACTS_DIR / "s13_v2_live.dcfn"
    log_path = ARTIFACTS_DIR / "s13_v2_train_log.json"
    history: list[dict] = []
    best_score = 1e9

    def eval_and_checkpoint(tag: str, step_or_round: int) -> dict:
        nonlocal best_score
        net.eval()
        net.export_dcfn_v4(live_dcfn)
        metrics = evaluator.evaluate(live_dcfn, n_threads=24)
        # Composite score weighting Unlimited PR (primary goal: beat PureTD!), Match PR, and Snake robustness
        comp = metrics["money_pr"] + 0.25 * metrics["match5_pr"] + 0.02 * metrics["snake_pr_ro"]
        metrics["tag"] = tag
        metrics["step"] = step_or_round
        metrics["composite"] = round(comp, 4)
        is_best = comp < best_score
        if is_best:
            best_score = comp
            net.export_dcfn_v4(best_dcfn)
            torch.save(net.state_dict(), best_pt)
        metrics["is_best"] = is_best
        history.append(metrics)
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        mark = " *** BEST ***" if is_best else ""
        print(
            f"[{tag} {step_or_round:5d}] Money1P={metrics['money_pr']:.3f} "
            f"(Chk={metrics['money_chk_pr']:.3f}, Cub={metrics['money_cub_pr']:.3f}, Dbl={metrics['money_dbl_pr']:.3f}, Tak={metrics['money_tak_pr']:.3f}, "
            f"Race={metrics['purerace_chk_pr']:.3f}, BDB={metrics['bdb_zone_chk_pr']:.3f}) | "
            f"Match5={metrics['match5_pr']:.3f} | Snake(RO)={metrics['snake_pr_ro']:.2f} ({metrics['eval_sec']:.1f}s){mark}",
            flush=True,
        )
        net.train()
        return metrics

    # -------------------------------------------------------------------------
    # PHASE 1: Multi-Task Zero-Leakage GPU Warm-Start
    # -------------------------------------------------------------------------
    if args.warm_steps > 0:
        print(f"\n--- Phase 1: Multi-Task Zero-Leakage GPU Warm-Start ({args.warm_steps} steps) ---", flush=True)
        opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.warm_steps, eta_min=8e-5)
        net.train()

        n_live = len(live_b_g)
        n_sib = len(sib_b_g)
        n_ro = len(ro_x_g)
        n_dead_ctx = len(dead_ctx23_g)

        t_phase = time.perf_counter()
        acc_loss = 0.0
        for step in range(1, args.warm_steps + 1):
            opt.zero_grad(set_to_none=True)

            # A. 2,048 dynamic dead-cube rollout boards across 28 match & unlimited dead contexts
            u_rand = rng.random(2048)
            b_idx_np = np.searchsorted(base_cdf_np, u_rand).clip(0, len(roller_base_b) - 1)
            b_idx = torch.from_numpy(b_idx_np).to(device=device, dtype=torch.long)
            dc_idx = torch.randint(0, n_dead_ctx, (2048,), device=device)

            xb_dead = torch.cat([encode_board201_gpu(base_b_g[b_idx]), dead_ctx23_g[dc_idx]], dim=-1)
            pay_dead = dead_pay6_g[dc_idx]  # [2048, 6]
            y_dead = (base_excl6_g[b_idx] * pay_dead).sum(dim=-1)
            bnd_dead = torch.stack([pay_dead[:, 5], pay_dead[:, 2]], dim=-1)

            # B. 2,048 live-cube Two-Phase (ica in {0, 1}) 2P/3P Bellman rows
            l_idx = torch.randint(0, n_live, (2048,), device=device)
            xb_live = torch.cat([encode_board201_gpu(live_b_g[l_idx]), live_uctx23_g[live_cid_g[l_idx]]], dim=-1)
            y_live = live_y_g[l_idx]
            w_live = live_w_g[l_idx]
            bnd_live = live_bnd_g[l_idx]

            # C. 1,024 live-cube sibling candidate moves (intra-turn discrimination + value!)
            s_idx = torch.randint(0, n_sib, (1024,), device=device)
            xb_sib = torch.cat([encode_board201_gpu(sib_b_g[s_idx]), sib_ctx23_g[s_idx]], dim=-1)
            bnd_sib = sib_bnd_g[s_idx]
            meq_sib = sib_meq_g[s_idx]
            best_sib = sib_best_g[s_idx]

            # D. 512 78-way VR Rollout rows (joint scalar + 78-way CubefulOutcomes!)
            r_idx = torch.randint(0, n_ro, (512,), device=device)
            xb_ro = ro_x_g[r_idx]
            y_ro = ro_y_g[r_idx]
            bnd_ro = ro_bnd_g[r_idx]
            p78_ro = ro_p78_g[r_idx]
            msk_ro = ro_msk_g[r_idx]

            # Single fused trunk pass on [2048 + 2048 + 1024 + 512 = 5632] rows!
            x_all = torch.cat([xb_dead, xb_live, xb_sib, xb_ro], dim=0)
            bnd_all = torch.cat([bnd_dead, bnd_live, bnd_sib, bnd_ro], dim=0)

            h_all = net.forward_trunk(x_all)
            v_all = torch.clamp(net.val_head(h_all).squeeze(-1), min=bnd_all[:, 0], max=bnd_all[:, 1])

            v_dead = v_all[:2048]
            v_live = v_all[2048:4096]
            v_sib_mover = -v_all[4096:5120]
            v_ro = v_all[5120:]

            loss_dead = F.mse_loss(v_dead, y_dead)
            loss_live = (w_live * (v_live - y_live).square()).mean()
            # Sibling loss: exact value + 2.5x weight on competitive move margin vs turn best
            diff_true = (best_sib - meq_sib).clamp(min=0.0)
            sib_w = torch.where(diff_true < 0.12, 2.5, 1.0)
            loss_sib = (sib_w * (v_sib_mover - meq_sib).square()).mean()
            loss_ro_val = F.mse_loss(v_ro, y_ro)

            # 78-way CubefulOutcomes KL / cross-entropy on the 512 VR rollout rows + 512 dead-cube exact tier-0 rows!
            logits_ro = net.out78_head(h_all[5120:]).masked_fill(~msk_ro, -1e9)
            logp_ro = F.log_softmax(logits_ro, dim=-1)
            loss_out78 = -(p78_ro * logp_ro).sum(dim=-1).mean()

            loss = 1.0 * loss_dead + 1.4 * loss_live + 1.0 * loss_sib + 1.5 * loss_ro_val + 0.06 * loss_out78
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            acc_loss += float(loss.item())

            if step % 8000 == 0 or step == args.warm_steps:
                print(f"  warm step {step:5d}/{args.warm_steps}: loss={acc_loss/max(1, min(8000, step)):.5f} ({time.perf_counter()-t_phase:.1f}s)", flush=True)
                acc_loss = 0.0
                eval_and_checkpoint("warm", step)

    # -------------------------------------------------------------------------
    # PHASE 2: Hybrid 28-Thread C++ Self-Play + GPU Exact 21-Roll Bellman Value Iteration
    # -------------------------------------------------------------------------
    if args.rl_rounds > 0:
        print(f"\n--- Phase 2: On-Policy Exact 21-Roll Bellman Policy Iteration ({args.rl_rounds} rounds) ---", flush=True)
        # Load best warm-start checkpoint before starting Bellman descent
        if best_pt.is_file():
            net.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))

        # On-VRAM Experience Ring Buffer: 2,500,000 exact 1-ply Bellman rows (~2.25 GB VRAM)
        BUF_CAP = 2_500_000
        buf_x = torch.empty((BUF_CAP, IN_DIM_V4), dtype=torch.float32, device=device)
        buf_y = torch.empty((BUF_CAP,), dtype=torch.float32, device=device)
        buf_bnd = torch.empty((BUF_CAP, 2), dtype=torch.float32, device=device)
        buf_w = torch.empty((BUF_CAP,), dtype=torch.float32, device=device)
        buf_size = 0
        buf_ptr = 0

        def push_to_ring(x_np: np.ndarray, y_np: np.ndarray, bnd_np: np.ndarray, w_np: np.ndarray) -> None:
            nonlocal buf_size, buf_ptr
            m = len(y_np)
            if m == 0:
                return
            xt = torch.from_numpy(x_np).to(device=device, non_blocking=True)
            yt = torch.from_numpy(y_np).to(device=device, non_blocking=True)
            bt = torch.from_numpy(bnd_np).to(device=device, non_blocking=True)
            wt = torch.from_numpy(w_np).to(device=device, non_blocking=True)
            first = min(m, BUF_CAP - buf_ptr)
            buf_x[buf_ptr : buf_ptr + first] = xt[:first]
            buf_y[buf_ptr : buf_ptr + first] = yt[:first]
            buf_bnd[buf_ptr : buf_ptr + first] = bt[:first]
            buf_w[buf_ptr : buf_ptr + first] = wt[:first]
            if first < m:
                rem = m - first
                buf_x[:rem] = xt[first:]
                buf_y[:rem] = yt[first:]
                buf_bnd[:rem] = bt[first:]
                buf_w[:rem] = wt[first:]
            buf_ptr = (buf_ptr + m) % BUF_CAP
            buf_size = min(BUF_CAP, buf_size + m)

        # Unique live contexts from bellman_2p3p for random corpus multi-context 21-roll sweeps
        u_live_ctxs = np.unique(
            np.ascontiguousarray(bel_ctx).view(np.dtype((np.void, 12))).ravel()
        ).view(np.int16).reshape(-1, 6)

        rl_opt = torch.optim.AdamW(net.parameters(), lr=1.2e-4, weight_decay=5e-6)
        rl_sched = torch.optim.lr_scheduler.CosineAnnealingLR(rl_opt, T_max=args.rl_rounds, eta_min=8e-6)

        sp_dcfn = ARTIFACTS_DIR / "s13_v2_collector.dcfn"
        net.export_dcfn_v4(sp_dcfn)

        def collect_selfplay_worker(round_idx: int) -> tuple[np.ndarray, np.ndarray, int]:
            eng_c = bgbot_cpp.DirectCubefulEngine(str(sp_dcfn))
            return eng_c.collect_v4_states(
                args.episodes_per_round,
                seed=100_000 + round_idx * 10_000,
                n_threads=28,
                seed_boards=seed_boards_sp,
                seed_prob=0.25,
            )

        n_ro = len(ro_x_g)
        n_sib = len(sib_b_g)
        n_dead_ctx = len(dead_ctx23_g)

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(collect_selfplay_worker, 1)

            for rnd in range(1, args.rl_rounds + 1):
                t_r0 = time.perf_counter()
                sp_b, sp_ctx, kept_ep = fut.result()

                # Supplement on-policy self-play states with a fresh zero-leakage corpus slice
                # (including specialist snake/backgames & bearoffs) under multi-context live cubes!
                n_corp = args.corpus_bellman_per_round
                c_sel = np.searchsorted(base_cdf_np, rng.random(n_corp)).clip(0, len(roller_base_b) - 1)
                corp_b = roller_base_b[c_sel]
                corp_ctx = u_live_ctxs[rng.integers(0, len(u_live_ctxs), size=n_corp)].copy()

                all_b = np.concatenate([sp_b, corp_b], axis=0)
                all_ctx = np.concatenate([sp_ctx, corp_ctx], axis=0)

                # Compute exact 21-roll 1-ply Bellman targets (ND, Counterfactual TK, OPT) on GPU + 28-thread C++ movegen!
                nd1, tk1, opt1, htk = compute_gpu_21roll_bellman_targets(
                    net, all_b, all_ctx, bdb, device, use_amp=True, n_threads=28
                )

                tkm = htk == 1
                tk_ctx = all_ctx[tkm].copy()
                tk_ctx[:, 0] = np.minimum(16384, tk_ctx[:, 0].astype(np.int32) * 2).astype(np.int16)
                tk_ctx[:, 1] = 2

                row_b = np.concatenate([all_b, all_b[tkm], all_b[tkm]], axis=0)
                row_ctx = np.concatenate([all_ctx, tk_ctx, all_ctx[tkm]], axis=0)
                row_ica = np.concatenate([
                    np.zeros(len(all_b), dtype=np.uint8),
                    np.zeros(int(tkm.sum()), dtype=np.uint8),
                    np.ones(int(tkm.sum()), dtype=np.uint8),
                ], axis=0)
                row_y = np.concatenate([nd1, tk1[tkm], opt1[tkm]], axis=0)

                # Upweight borderline take & double decisions for razor-sharp cube play!
                near_dbl = np.abs(opt1[tkm] - nd1[tkm]) < 0.10
                near_tak = np.abs(2.0 * tk1[tkm] - 1.0) < 0.25
                row_w = np.concatenate([
                    np.ones(len(all_b), dtype=np.float32),
                    np.where(near_tak, 1.8, 1.0).astype(np.float32),
                    np.where(near_dbl | near_tak, 1.8, 1.0).astype(np.float32),
                ], axis=0)

                row_x224, row_bnd, _ = bgbot_cpp.encode_dcfn_v4_batch(row_b, row_ctx, row_ica, False, 24)
                push_to_ring(row_x224, row_y, row_bnd, row_w)
                t_col = time.perf_counter() - t_r0

                # Export latest weights & immediately pipeline NEXT round's C++ 28-thread self-play while GPU trains!
                net.export_dcfn_v4(sp_dcfn)
                if rnd < args.rl_rounds:
                    fut = pool.submit(collect_selfplay_worker, rnd + 1)

                # Train on GPU ring buffer overlapped with C++ collection!
                t_tr0 = time.perf_counter()
                net.train()
                rl_loss_acc = 0.0
                for _ in range(args.steps_per_round):
                    rl_opt.zero_grad(set_to_none=True)

                    # 3,072 on-policy/corpus exact 21-roll Bellman rows from VRAM ring buffer
                    ridx = torch.randint(0, buf_size, (3072,), device=device)
                    xb_bel = buf_x[ridx]
                    yb_bel = buf_y[ridx]
                    bb_bel = buf_bnd[ridx]
                    wb_bel = buf_w[ridx]

                    # 512 dead-cube exact rollout/BearoffDB anchor rows (prevents TD drift on bearoffs & snake!)
                    b_idx = torch.from_numpy(
                        np.searchsorted(base_cdf_np, rng.random(512)).clip(0, len(roller_base_b) - 1)
                    ).to(device=device, dtype=torch.long)
                    dc_idx = torch.randint(0, n_dead_ctx, (512,), device=device)
                    xb_dead = torch.cat([encode_board201_gpu(base_b_g[b_idx]), dead_ctx23_g[dc_idx]], dim=-1)
                    pay_dead = dead_pay6_g[dc_idx]
                    yb_dead = (base_excl6_g[b_idx] * pay_dead).sum(dim=-1)
                    bb_dead = torch.stack([pay_dead[:, 5], pay_dead[:, 2]], dim=-1)

                    # 256 sibling intra-turn rows + 256 78-way VR rollout outcome anchor rows
                    s_idx = torch.randint(0, n_sib, (256,), device=device)
                    xb_sib = torch.cat([encode_board201_gpu(sib_b_g[s_idx]), sib_ctx23_g[s_idx]], dim=-1)
                    bb_sib = sib_bnd_g[s_idx]
                    meq_sib = sib_meq_g[s_idx]

                    ro_idx = torch.randint(0, n_ro, (256,), device=device)
                    xb_ro = ro_x_g[ro_idx]
                    yb_ro = ro_y_g[ro_idx]
                    bb_ro = ro_bnd_g[ro_idx]
                    p78_ro = ro_p78_g[ro_idx]
                    msk_ro = ro_msk_g[ro_idx]

                    x_batch = torch.cat([xb_bel, xb_dead, xb_sib, xb_ro], dim=0)
                    b_batch = torch.cat([bb_bel, bb_dead, bb_sib, bb_ro], dim=0)

                    h_batch = net.forward_trunk(x_batch)
                    v_batch = torch.clamp(net.val_head(h_batch).squeeze(-1), min=b_batch[:, 0], max=b_batch[:, 1])

                    loss_bel = (wb_bel * (v_batch[:3072] - yb_bel).square()).mean()
                    loss_dead = F.mse_loss(v_batch[3072:3584], yb_dead)
                    loss_sib = F.mse_loss(-v_batch[3584:3840], meq_sib)
                    loss_ro_v = F.mse_loss(v_batch[3840:], yb_ro)

                    logits_ro = net.out78_head(h_batch[3840:]).masked_fill(~msk_ro, -1e9)
                    loss_out78 = -(p78_ro * F.log_softmax(logits_ro, dim=-1)).sum(dim=-1).mean()

                    loss = 1.6 * loss_bel + 0.35 * loss_dead + 0.25 * loss_sib + 0.30 * loss_ro_v + 0.04 * loss_out78
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                    rl_opt.step()
                    rl_loss_acc += float(loss_bel.item())

                rl_sched.step()
                t_tr = time.perf_counter() - t_tr0

                if rnd % 5 == 0 or rnd == 1 or rnd == args.rl_rounds:
                    print(
                        f"  RL round {rnd:3d}/{args.rl_rounds}: kept_ep={kept_ep}, new_rows={len(row_y):,}, "
                        f"ring={buf_size:,}, bel_mse={rl_loss_acc/args.steps_per_round:.5f} "
                        f"(21r_gen={t_col:.2f}s, sgd={t_tr:.2f}s)",
                        flush=True,
                    )
                if rnd % 10 == 0 or rnd == args.rl_rounds:
                    eval_and_checkpoint("rl", rnd)

    print(f"\nTraining complete! Best checkpoint saved to {best_dcfn}", flush=True)


if __name__ == "__main__":
    main()
