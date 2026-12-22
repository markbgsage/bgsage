"""Step 4: End-to-End GPU Training for Pure-Neural DirectCubefulEngine v3 (.hnfl + .dcfn v3, 78-way Cube 1..32+ outcomes).

Jointly trains on RTX 4070 SUPER:
  1. Upgraded 100% pure-neural Race NNUE trunk (ni=6, S=128, B=32, 2 ResReGLU blocks + 8 exact
     bearoff/roll-count globals — ZERO BearoffDB or endgame lookup table!).
  2. Unfrozen 20-head Contact sparse NNUE trunk (ni=56, S=160, B=24, 2 ResReGLU blocks,
     with gentle L2-to-Stage12 proximal anchor to preserve specialist backgame/snake/containment heads).
  3. Tactical bottleneck projectors (ct_fc, rt_fc) and Context HyperNetwork H(psi[20])
     compiling both scalar cubeful branch readouts AND 14-way CubefulOutcomes heads.

Training corpus (100% zero-leakage against all 2,237,470 benchmark board orientations):
  - AWS Family A (`rollout_rp_train.npz`): 13,824 decisions (~25,000 VR cubeful rollout branches =
    ~900,000 simulated games) with VR cubeful equities + empirical 14-way CubefulOutcomes.
  - AWS Family B (`bellman_2p3p.npz`): 704,000 multi-context 2P & 3P cubeful Bellman decisions
    (~1,268,868 branches across all 59 unlimited & match contexts, incl. 210,000 pure-race/bearoff).
  - AWS Family C (`sibling_2p_turns.npz`): 34,320 multi-context 2P cubeful checker turns
    (285,432 candidate post-move boards) for sharp intra-turn cubeful checker discrimination.
  - Dead-cube exact rollout augmentation: 140,000 zero-leakage Sage-rollout rows from
    `stage12_gen2_corpus` evaluated on exact dead-cube contexts (Crawford, DMP, dead capped cubes)
    where cube vig is identically zero and both scalar equity and 14-way outcomes are exact.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common_utils import (
    ARTIFACTS_DIR,
    CORPUS_DIR,
    WT_BGSAGE,
    boards_to_void26,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
    native,
)
from direct_cubeful_v2_model import DirectCubefulV2Torch, HybridNNUETorch

AWS_CORPUS_DIR = Path(r"D:\BGBotData\cubeful_direct_corpus")

DEAD_CONTEXTS_I16 = np.array([
    [1, 0, 1, 1, 0b000, 0],  # DMP 1a-1a
    [1, 0, 1, 2, 0b001, 0],  # 1a-2a Crawford
    [1, 0, 2, 1, 0b001, 0],  # 2a-1a Crawford
    [1, 0, 1, 3, 0b001, 0],  # 1a-3a Crawford
    [1, 0, 3, 1, 0b001, 0],  # 3a-1a Crawford
    [1, 0, 1, 4, 0b001, 0],  # 1a-4a Crawford
    [1, 0, 4, 1, 0b001, 0],  # 4a-1a Crawford
    [1, 0, 1, 5, 0b001, 0],  # 1a-5a Crawford
    [1, 0, 5, 1, 0b001, 0],  # 5a-1a Crawford
    [2, 1, 0, 0, 0b000, 2],  # Unlimited dead capped cube (2 == max_cube 2)
    [2, 2, 0, 0, 0b000, 2],  # Unlimited dead capped cube opp
], dtype=np.int16)


def compute_dt_affine_and_true_dt(
    ctx_i16: np.ndarray, has_tk_u8: np.ndarray, tk_eq: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes exact root-stake DT conversion parameters:
      - Match play: dt(tk) = alpha * tk + beta (100% exact affine identity of mwc2eq(eq2mwc(tk,2c),c)!)
      - Unlimited:  dt(tk) = 2*tk (or min(2*tk, 4*tk) when uncapped beaver is legal!)
    Returns (alpha [N], beta [N], can_unlim_bev [N] bool, true_dt [N]).
    """
    n = len(ctx_i16)
    alpha = np.ones(n, dtype=np.float32) * 2.0
    beta = np.zeros(n, dtype=np.float32)
    can_bev = np.zeros(n, dtype=bool)
    true_dt = np.zeros(n, dtype=np.float32)

    # Deduplicate contexts for ultra-fast C++ MET evaluation (~59 unique contexts!)
    ctx_void = np.ascontiguousarray(ctx_i16).view(np.dtype((np.void, 12))).ravel()
    u_void, inv = np.unique(ctx_void, return_inverse=True)
    u_ctx = u_void.view(np.int16).reshape(-1, 6)

    u_alpha = np.ones(len(u_ctx), dtype=np.float32) * 2.0
    u_beta = np.zeros(len(u_ctx), dtype=np.float32)
    u_bev = np.zeros(len(u_ctx), dtype=bool)

    for j, row in enumerate(u_ctx):
        cv, ow, a1, a2, fl, cap = [int(x) for x in row]
        craw = bool(fl & 1)
        bev = bool(fl & 4) and (a1 == 0)
        if a1 == 0:
            u_alpha[j] = 2.0
            u_beta[j] = 0.0
            u_bev[j] = bev and (ow != 2) and (cap == 0)
        else:
            if not craw and ow != 2 and a1 > cv and (cap == 0 or cv < cap):
                m0 = float(native.eq2mwc(0.0, a1, a2, 2 * cv, craw))
                b0 = float(native.mwc2eq(m0, a1, a2, cv, craw))
                m1 = float(native.eq2mwc(1.0, a1, a2, 2 * cv, craw))
                b1 = float(native.mwc2eq(m1, a1, a2, cv, craw))
                u_beta[j] = np.float32(b0)
                u_alpha[j] = np.float32(b1 - b0)

    alpha = u_alpha[inv]
    beta = u_beta[inv]
    can_bev = u_bev[inv]

    tk_clean = np.where(has_tk_u8 == 1, np.nan_to_num(tk_eq, nan=0.0), 0.0)
    dt_base = alpha * tk_clean + beta
    dt_bev = np.where(can_bev & (tk_clean < 0.0), 4.0 * tk_clean, dt_base)
    true_dt = np.where(has_tk_u8 == 1, dt_bev, 0.0).astype(np.float32)
    return alpha, beta, can_bev, true_dt


def make_take_ctx_i16(ctx_i16: np.ndarray) -> np.ndarray:
    tk_ctx = ctx_i16.copy()
    tk_ctx[:, 0] = ctx_i16[:, 0] * 2
    tk_ctx[:, 1] = 2  # opponent owns doubled cube
    return tk_ctx


def build_dead_cube_augmentation(
    rng: np.random.Generator, forb_v: np.ndarray, n_rows: int = 140_000
) -> dict:
    """Builds exact zero-leakage dead-cube rows from Sage rollout corpus (Crawford, DMP, dead cap),
    where cube vig is identically 0 and both cubeful equity and 14-way outcomes are exact.
    """
    base_boards = np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r")
    base_probs = np.load(CORPUS_DIR / "base_probs.npy", mmap_mode="r")
    base_reg20 = np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r")
    base_sf = np.load(CORPUS_DIR / "base_sf.npy", mmap_mode="r")

    # Prefer high-quality rollout rows (sf > 0 or race/rare specialist)
    # Wrong: 0 is a contact regime. Races are tagged -1, and only sib_* has any.
    # Fix before generating again: experiments/s13_race_chances.
    race_idx = np.nonzero(base_reg20 == 0)[0]
    cont_idx = np.nonzero(base_reg20 > 0)[0]

    sel_r = rng.choice(race_idx, size=min(80_000, len(race_idx)), replace=False)
    sel_c = rng.choice(cont_idx, size=min(80_000, len(cont_idx)), replace=False)
    sel = np.concatenate([sel_r, sel_c])
    rng.shuffle(sel)

    # Note: base_boards in stage12_gen2_corpus are POST-MOVE boards (mover view)!
    # Flip to ROLLER view (`roller_b = flip(post_b)`) and invert outcome frequencies to roller view!
    post_b = np.array(base_boards[sel], dtype=np.int8)
    clean = is_clean_both_orientations(post_b, forb_v)
    post_b = post_b[clean][:n_rows]
    p_post = np.array(base_probs[sel][clean][:n_rows], dtype=np.float32)
    _ = base_sf

    roller_b = flip_boards_np(post_b)
    # Invert from post-mover view [W, GW, BW, GL, BL] -> roller view [1-W, GL, BL, GW, BW]
    w_r = np.clip(1.0 - p_post[:, 0], 0.0, 1.0)
    gw_r = np.clip(p_post[:, 3], 0.0, w_r)
    bw_r = np.clip(p_post[:, 4], 0.0, gw_r)
    l_r = 1.0 - w_r
    gl_r = np.clip(p_post[:, 1], 0.0, l_r)
    bl_r = np.clip(p_post[:, 2], 0.0, gl_r)

    m = len(roller_b)
    dead_ctx = DEAD_CONTEXTS_I16[rng.integers(0, len(DEAD_CONTEXTS_I16), size=m)]

    nd_eq = np.empty(m, dtype=np.float32)
    out78 = np.zeros((m, 78), dtype=np.float32)
    u78 = np.zeros((m, 78), dtype=np.float32)

    sw = np.maximum(0.0, w_r - gw_r)
    gw_only = np.maximum(0.0, gw_r - bw_r)
    sl = np.maximum(0.0, l_r - gl_r)
    gl_only = np.maximum(0.0, gl_r - bl_r)

    for k in range(len(DEAD_CONTEXTS_I16)):
        cv, _ow, a1, a2, fl, _cap = [int(x) for x in DEAD_CONTEXTS_I16[k]]
        craw = bool(fl & 1)
        idxs = np.nonzero((dead_ctx == DEAD_CONTEXTS_I16[k]).all(axis=1))[0]
        if len(idxs) == 0:
            continue
        if a1 == 0:
            # Dead capped unlimited: awards are +1,+2,+3,-1,-2,-3
            pay_w = (1.0, 2.0, 3.0)
            pay_l = (-1.0, -2.0, -3.0)
            mw_cap, ml_cap = 3, 3
        else:
            def aw_eq(pts: int, win: bool) -> float:
                return float(native.mwc2eq(native.get_met_after(a1, a2, pts, win, craw), a1, a2, cv, craw))
            pay_w = (aw_eq(cv, True), aw_eq(2 * cv, True), aw_eq(3 * cv, True))
            pay_l = (aw_eq(cv, False), aw_eq(2 * cv, False), aw_eq(3 * cv, False))
            mw_cap = 1 if a1 <= cv else (2 if a1 <= 2 * cv else 3)
            ml_cap = 1 if a2 <= cv else (2 if a2 <= 2 * cv else 3)

        # Tier k=0 bearoff buckets: 1..3 (wins), 5..7 (losses)
        u78[idxs, 1] = pay_w[0]
        u78[idxs, 2] = pay_w[1]
        u78[idxs, 3] = pay_w[2]
        u78[idxs, 5] = pay_l[0]
        u78[idxs, 6] = pay_l[1]
        u78[idxs, 7] = pay_l[2]

        # Collapse overage gammons/BGs into realized match ceiling buckets!
        if mw_cap == 1:
            out78[idxs, 1] = w_r[idxs]
        elif mw_cap == 2:
            out78[idxs, 1] = sw[idxs]
            out78[idxs, 2] = gw_r[idxs]
        else:
            out78[idxs, 1] = sw[idxs]
            out78[idxs, 2] = gw_only[idxs]
            out78[idxs, 3] = bw_r[idxs]

        if ml_cap == 1:
            out78[idxs, 5] = l_r[idxs]
        elif ml_cap == 2:
            out78[idxs, 5] = sl[idxs]
            out78[idxs, 6] = gl_r[idxs]
        else:
            out78[idxs, 5] = sl[idxs]
            out78[idxs, 6] = gl_only[idxs]
            out78[idxs, 7] = bl_r[idxs]

        row_sum = out78[idxs].sum(axis=1, keepdims=True)
        out78[idxs] /= np.maximum(1e-8, row_sum)
        nd_eq[idxs] = (out78[idxs] * u78[idxs]).sum(axis=1)

    return {
        "boards": roller_b,
        "ctx": dead_ctx,
        "nd_eq": nd_eq,
        "out78": out78,
        "u78": u78,
    }


def build_crn_and_dead_sibling_turns(
    rng: np.random.Generator, forb_v: np.ndarray, n_extra_sib_turns: int = 48_000
) -> dict:
    """Loads zero-leakage Common-Random-Numbers 2T-72 rollout turns (`crn_2t_*.npy`, weight 2.5x)
    plus sampled `sib_boards.npy` rollout sibling turns (top-6 contenders + 2 tail moves, weight 1.0x),
    evaluated on exact dead-cube contexts (`DEAD_CONTEXTS_I16`) where cube vig is identically zero.
    """
    sib_boards_mm = np.load(CORPUS_DIR / "sib_boards.npy", mmap_mode="r")
    sib_probs_mm = np.load(CORPUS_DIR / "sib_probs.npy", mmap_mode="r")
    turn_offs_mm = np.load(CORPUS_DIR / "turn_offsets.npy", mmap_mode="r")

    crn_offs = np.load(CORPUS_DIR / "crn_2t_offsets.npy")
    crn_cidx = np.load(CORPUS_DIR / "crn_2t_cand_indices.npy")
    crn_probs = np.load(CORPUS_DIR / "crn_2t_probs.npy")
    crn_tids = np.load(CORPUS_DIR / "crn_2t_turn_ids.npy")

    # Precompute exact mover payoff awards [u(+1), u(+2), u(+3), u(-1), u(-2), u(-3)] for DEAD_CONTEXTS_I16
    n_dc = len(DEAD_CONTEXTS_I16)
    dc_awards = np.zeros((n_dc, 6), dtype=np.float32)
    for k in range(n_dc):
        cv, _ow, a1, a2, fl, _cap = [int(x) for x in DEAD_CONTEXTS_I16[k]]
        craw = bool(fl & 1)
        if a1 == 0:
            dc_awards[k] = [1.0, 2.0, 3.0, -1.0, -2.0, -3.0]
        else:
            def aw_m(pts: int, win: bool) -> float:
                return float(native.mwc2eq(native.get_met_after(a1, a2, pts, win, craw), a1, a2, cv, craw))
            dc_awards[k] = [
                aw_m(cv, True), aw_m(2 * cv, True), aw_m(3 * cv, True),
                aw_m(cv, False), aw_m(2 * cv, False), aw_m(3 * cv, False),
            ]

    # Context sampling distribution: 55% unlimited dead-cap (full single+gammon+BG), 15% DMP, 30% Crawford
    dc_probs = np.array([0.15, 0.0375, 0.0375, 0.0375, 0.0375, 0.0375, 0.0375, 0.0375, 0.0375, 0.275, 0.275])
    dc_probs /= dc_probs.sum()

    def probs5_to_exact_dead_mover_eq(p5: np.ndarray, dc_idx: int) -> np.ndarray:
        w = np.clip(p5[:, 0], 0.0, 1.0)
        gw = np.clip(p5[:, 1], 0.0, w)
        bw = np.clip(p5[:, 2], 0.0, gw)
        l = 1.0 - w
        gl = np.clip(p5[:, 3], 0.0, l)
        bl = np.clip(p5[:, 4], 0.0, gl)
        sw = np.maximum(0.0, w - gw)
        gwo = np.maximum(0.0, gw - bw)
        sl = np.maximum(0.0, l - gl)
        glo = np.maximum(0.0, gl - bl)
        aw = dc_awards[dc_idx]
        return (sw * aw[0] + gwo * aw[1] + bw * aw[2] + sl * aw[3] + glo * aw[4] + bl * aw[5]).astype(np.float32)

    kept_post_blocks = []
    kept_eq_blocks = []
    kept_mover_ctx = []
    kept_turn_w = []
    kept_offsets = [0]

    # 1. CRN 2T-72 rollout sibling turns (~34,000 turns)
    crn_post_all = np.array(sib_boards_mm[crn_cidx], dtype=np.int8)
    crn_clean_mask = is_clean_both_orientations(crn_post_all, forb_v)
    n_crn_turns = len(crn_offs) - 1
    crn_dc_choices = rng.choice(n_dc, size=n_crn_turns, p=dc_probs)
    n_crn_kept = 0
    for t in range(n_crn_turns):
        s0, s1 = int(crn_offs[t]), int(crn_offs[t + 1])
        if s1 - s0 < 2 or not bool(crn_clean_mask[s0:s1].all()):
            continue
        dc_k = int(crn_dc_choices[t])
        eqs = probs5_to_exact_dead_mover_eq(crn_probs[s0:s1], dc_k)
        kept_post_blocks.append(crn_post_all[s0:s1])
        kept_eq_blocks.append(eqs)
        kept_mover_ctx.append(DEAD_CONTEXTS_I16[dc_k])
        kept_turn_w.append(2.5)
        kept_offsets.append(kept_offsets[-1] + (s1 - s0))
        n_crn_kept += 1

    # 2. Sampled non-CRN sib_boards rollout turns (~48,000 turns, pruned to top-6 + 2 tail moves)
    n_all_sib_turns = len(turn_offs_mm) - 1
    non_crn_mask = np.ones(n_all_sib_turns, dtype=bool)
    non_crn_mask[crn_tids[crn_tids < n_all_sib_turns]] = False
    avail_tids = np.nonzero(non_crn_mask)[0]
    sel_tids = np.sort(rng.choice(avail_tids, size=min(n_extra_sib_turns + 6_000, len(avail_tids)), replace=False))

    # Gather candidate slices in one contiguous pass for vectorized zero-leakage filtering
    slice_starts = np.array([int(turn_offs_mm[t]) for t in sel_tids], dtype=np.int64)
    slice_ends = np.array([int(turn_offs_mm[t + 1]) for t in sel_tids], dtype=np.int64)
    valid_len = (slice_ends - slice_starts) >= 2
    sel_tids = sel_tids[valid_len]
    slice_starts = slice_starts[valid_len]
    slice_ends = slice_ends[valid_len]

    flat_idx_parts = [np.arange(s0, s1, dtype=np.int64) for s0, s1 in zip(slice_starts, slice_ends)]
    flat_idxs = np.concatenate(flat_idx_parts, axis=0)
    sub_post = np.array(sib_boards_mm[flat_idxs], dtype=np.int8)
    sub_probs = np.array(sib_probs_mm[flat_idxs], dtype=np.float32)
    sub_clean = is_clean_both_orientations(sub_post, forb_v)

    sib_dc_choices = rng.choice(n_dc, size=len(sel_tids), p=dc_probs)
    cur = 0
    n_sib_kept = 0
    for j in range(len(sel_tids)):
        cnt = int(slice_ends[j] - slice_starts[j])
        c0, c1 = cur, cur + cnt
        cur = c1
        if n_sib_kept >= n_extra_sib_turns:
            break
        if not bool(sub_clean[c0:c1].all()):
            continue
        dc_k = int(sib_dc_choices[j])
        eqs = probs5_to_exact_dead_mover_eq(sub_probs[c0:c1], dc_k)
        b_sub = sub_post[c0:c1]
        if cnt > 8:
            order = np.argsort(-eqs)
            keep_loc = np.concatenate([order[:6], rng.choice(order[6:], size=2, replace=False)])
            b_sub = b_sub[keep_loc]
            eqs = eqs[keep_loc]
        kept_post_blocks.append(b_sub)
        kept_eq_blocks.append(eqs)
        kept_mover_ctx.append(DEAD_CONTEXTS_I16[dc_k])
        kept_turn_w.append(1.0)
        kept_offsets.append(kept_offsets[-1] + len(eqs))
        n_sib_kept += 1

    post_cat = np.concatenate(kept_post_blocks, axis=0)
    opp_boards = flip_boards_np(post_cat)
    mover_eq = np.concatenate(kept_eq_blocks, axis=0)
    mover_ctx = np.stack(kept_mover_ctx, axis=0).astype(np.int16)
    opp_ctx = mover_ctx.copy()
    opp_ctx[:, 1] = np.array([0, 2, 1], dtype=np.int16)[mover_ctx[:, 1]]
    opp_ctx[:, 2] = mover_ctx[:, 3]
    opp_ctx[:, 3] = mover_ctx[:, 2]

    print(
        f"      Loaded zero-leakage rollout sibling turns: crn_2t={n_crn_kept:,} (2.5x) + "
        f"sib_dead={n_sib_kept:,} (1.0x) -> {len(opp_boards):,} candidate boards",
        flush=True,
    )
    return {
        "offsets": np.array(kept_offsets, dtype=np.int32),
        "opp_boards": opp_boards,
        "mover_eq": mover_eq,
        "opp_ctx": opp_ctx,
        "turn_w": np.array(kept_turn_w, dtype=np.float32),
    }


def train_end_to_end(epochs: int = 20, batch_size: int = 4096, seed: int = 20261210) -> dict:
    t0 = time.perf_counter()
    native.set_analytic_long_met(True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train E2E] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    # 1. Load AWS Parallelizor datasets + zero-leakage dead-cube rollout augmentation
    print("[1/5] Loading AWS Parallelizor 78-way cubeful datasets ...", flush=True)
    rp_tr = np.load(AWS_CORPUS_DIR / "rollout_rp78_train.npz")
    rp_va = np.load(AWS_CORPUS_DIR / "rollout_rp78_calib_val.npz")
    bm_all = np.load(AWS_CORPUS_DIR / "bellman_2p3p.npz")
    sib_all = np.load(AWS_CORPUS_DIR / "sibling_2p_turns.npz")

    forb_v = build_all_benchmarks_forbidden_void26()
    dead_aug = build_dead_cube_augmentation(rng, forb_v, n_rows=140_000)
    ro_sib = build_crn_and_dead_sibling_turns(rng, forb_v, n_extra_sib_turns=48_000)

    # Split bellman_2p3p into 684,000 train / 20,000 held-out val
    n_bm = len(bm_all["boards"])
    bm_val_n = 20_000
    bm_tr_sl = slice(0, n_bm - bm_val_n)
    bm_va_sl = slice(n_bm - bm_val_n, n_bm)

    # Sibling turns: cand_boards are mover post-move boards -> flip to opponent pre-roll boards!
    sib_offs = sib_all["offsets"]
    sib_opp_boards = flip_boards_np(sib_all["cand_boards"])
    sib_mover_eq = sib_all["mover_eq"]
    sib_turn_ctx = sib_all["turn_ctx"]
    # Flip turn_ctx to opponent pre-roll ctx (swap away1/away2, flip owner 0->0, 1->2, 2->1)
    sib_opp_ctx = sib_turn_ctx.copy()
    sib_opp_ctx[:, 1] = np.array([0, 2, 1], dtype=np.int16)[sib_turn_ctx[:, 1]]
    sib_opp_ctx[:, 2] = sib_turn_ctx[:, 3]
    sib_opp_ctx[:, 3] = sib_turn_ctx[:, 2]

    n_turns_all = len(sib_turn_ctx)
    n_turns_val = 2_320
    n_turns_tr = n_turns_all - n_turns_val

    # 2. Deduplicate ALL roller boards across every split into one compact GPU board-feature table!
    print("[2/5] Deduplicating roller boards & encoding sparse NNUE features in C++ (16 threads) ...", flush=True)
    all_board_blocks = [
        rp_tr["boards"],
        rp_va["boards"],
        bm_all["boards"],
        sib_opp_boards,
        dead_aug["boards"],
        ro_sib["opp_boards"],
    ]
    block_lens = [len(x) for x in all_board_blocks]
    cat_boards = np.concatenate(all_board_blocks, axis=0)
    cat_v = boards_to_void26(cat_boards)
    u_v, inv_all = np.unique(cat_v, return_inverse=True)
    u_boards = np.frombuffer(u_v.tobytes(), dtype=np.int8).reshape(-1, 26).copy()
    print(f"      Total rows={len(cat_boards):,} -> Unique physical roller boards={len(u_boards):,}", flush=True)

    # Double-check zero benchmark overlap on the entire deduplicated board table!
    leak_count = int((~is_clean_both_orientations(u_boards, forb_v)).sum())
    assert leak_count == 0, f"CRITICAL: {leak_count} boards overlapped forbidden benchmarks!"
    print("      Zero-leakage audit PASSED: 0 / 2,237,470 benchmark board overlaps!", flush=True)

    emb28_u, gc56_u, gr14_u, geom4_u, lim2_u, hd20_u, rc_u = native.encode_direct_nnue_inputs_batch(u_boards, 16)

    # Slice board table indices back out for each dataset
    offsets_blk = np.cumsum([0] + block_lens)
    idx_rp_tr = inv_all[offsets_blk[0] : offsets_blk[1]].astype(np.int32)
    idx_rp_va = inv_all[offsets_blk[1] : offsets_blk[2]].astype(np.int32)
    idx_bm_all = inv_all[offsets_blk[2] : offsets_blk[3]].astype(np.int32)
    idx_sib_all = inv_all[offsets_blk[3] : offsets_blk[4]].astype(np.int32)
    idx_dead = inv_all[offsets_blk[4] : offsets_blk[5]].astype(np.int32)
    idx_ro_sib = inv_all[offsets_blk[5] : offsets_blk[6]].astype(np.int32)

    idx_bm_tr = idx_bm_all[bm_tr_sl]
    idx_bm_va = idx_bm_all[bm_va_sl]

    # 3. Encode context psi20, structural bounds, mask78, and exact affine DT parameters in C++
    print("[3/5] Encoding Universal Payoff-Algebra psi20, bounds, and 78-way (1..32+) structural masks ...", flush=True)

    def pack_decision_split(b_idx: np.ndarray, ctx: np.ndarray, nd_eq: np.ndarray,
                            has_tk: np.ndarray, tk_eq: np.ndarray, opt_eq: np.ndarray | None,
                            ply_w: np.ndarray):
        lim_b = lim2_u[b_idx]
        psi_nd, bnd_nd, msk_nd = native.encode_direct_context_batch(ctx, lim_b, 16)
        tk_ctx = make_take_ctx_i16(ctx)
        psi_tk, bnd_tk, msk_tk = native.encode_direct_context_batch(tk_ctx, lim_b, 16)
        alpha, beta, can_bev, true_dt = compute_dt_affine_and_true_dt(ctx, has_tk, tk_eq)
        tk_clean = np.where(has_tk == 1, np.nan_to_num(tk_eq, nan=0.0), 0.0).astype(np.float32)
        if opt_eq is None:
            offer = np.minimum(1.0, true_dt)
            opt_eq = np.where(has_tk == 1, np.maximum(nd_eq, offer), nd_eq).astype(np.float32)
        return {
            "b_idx": torch.from_numpy(b_idx),
            "psi_nd": torch.from_numpy(psi_nd),
            "bnd_nd": torch.from_numpy(bnd_nd),
            "msk_nd": torch.from_numpy(msk_nd.astype(bool)),
            "psi_tk": torch.from_numpy(psi_tk),
            "bnd_tk": torch.from_numpy(bnd_tk),
            "msk_tk": torch.from_numpy(msk_tk.astype(bool)),
            "nd_eq": torch.from_numpy(nd_eq.astype(np.float32)),
            "has_tk": torch.from_numpy(has_tk.astype(bool)),
            "tk_eq": torch.from_numpy(tk_clean),
            "alpha": torch.from_numpy(alpha),
            "beta": torch.from_numpy(beta),
            "can_bev": torch.from_numpy(can_bev),
            "true_dt": torch.from_numpy(true_dt),
            "opt_eq": torch.from_numpy(opt_eq.astype(np.float32)),
            "base_w": torch.from_numpy(ply_w.astype(np.float32)),
        }

    # Combine Bellman train (684k) + Rollout RP train (13.8k, weighted 3.5x) for main decision pool
    bm_tr_ctx = bm_all["ctx"][bm_tr_sl]
    bm_tr_ply = bm_all["ply"][bm_tr_sl]
    bm_tr_w = np.where(bm_tr_ply >= 3, 1.8, 1.0).astype(np.float32)

    dec_tr = pack_decision_split(
        b_idx=np.concatenate([idx_bm_tr, idx_rp_tr]),
        ctx=np.concatenate([bm_tr_ctx, rp_tr["ctx"]]),
        nd_eq=np.concatenate([bm_all["nd_eq"][bm_tr_sl], rp_tr["nd_eq"]]),
        has_tk=np.concatenate([bm_all["has_tk"][bm_tr_sl], rp_tr["has_tk"]]),
        tk_eq=np.concatenate([bm_all["tk_eq"][bm_tr_sl], rp_tr["tk_eq"]]),
        opt_eq=np.concatenate([
            bm_all["opt_eq"][bm_tr_sl],
            np.where(
                rp_tr["has_tk"] == 1,
                np.maximum(
                    rp_tr["nd_eq"],
                    np.minimum(1.0, compute_dt_affine_and_true_dt(rp_tr["ctx"], rp_tr["has_tk"], rp_tr["tk_eq"])[3]),
                ),
                rp_tr["nd_eq"],
            ),
        ]),
        ply_w=np.concatenate([bm_tr_w, np.full(len(idx_rp_tr), 3.5, dtype=np.float32)]),
    )

    dec_va_bm = pack_decision_split(
        b_idx=idx_bm_va,
        ctx=bm_all["ctx"][bm_va_sl],
        nd_eq=bm_all["nd_eq"][bm_va_sl],
        has_tk=bm_all["has_tk"][bm_va_sl],
        tk_eq=bm_all["tk_eq"][bm_va_sl],
        opt_eq=bm_all["opt_eq"][bm_va_sl],
        ply_w=np.ones(len(idx_bm_va), dtype=np.float32),
    )

    # Outcomes78 training dataset: Rollout RP78 ND + Rollout RP78 Take + Dead-cube exact rows!
    rp_tr_tk_mask = rp_tr["has_tk"] == 1
    out_b_idx = np.concatenate([
        idx_rp_tr,
        idx_rp_tr[rp_tr_tk_mask],
        idx_dead,
    ])
    out_ctx = np.concatenate([
        rp_tr["ctx"],
        make_take_ctx_i16(rp_tr["ctx"][rp_tr_tk_mask]),
        dead_aug["ctx"],
    ])
    out_p78 = np.concatenate([
        rp_tr["nd_out78"],
        rp_tr["tk_out78"][rp_tr_tk_mask],
        dead_aug["out78"],
    ])
    out_eq = np.concatenate([
        rp_tr["nd_eq"],
        rp_tr["tk_eq"][rp_tr_tk_mask],
        dead_aug["nd_eq"],
    ])
    # Weight live-cube record_paths 78-way outcomes 4.5x vs dead-cube 1.0x
    out_w = np.concatenate([
        np.full(len(idx_rp_tr), 4.5, dtype=np.float32),
        np.full(int(rp_tr_tk_mask.sum()), 4.5, dtype=np.float32),
        np.ones(len(idx_dead), dtype=np.float32),
    ])
    out_is_dead = np.concatenate([
        np.zeros(len(idx_rp_tr) + int(rp_tr_tk_mask.sum()), dtype=bool),
        np.ones(len(idx_dead), dtype=bool),
    ])
    out_u78 = np.concatenate([
        np.zeros((len(idx_rp_tr) + int(rp_tr_tk_mask.sum()), 78), dtype=np.float32),
        dead_aug["u78"],
    ])
    out_psi, out_bnd, out_msk = native.encode_direct_context_batch(out_ctx, lim2_u[out_b_idx], 16)

    out_tr = {
        "b_idx": torch.from_numpy(out_b_idx),
        "psi": torch.from_numpy(out_psi),
        "bnd": torch.from_numpy(out_bnd),
        "msk": torch.from_numpy(out_msk.astype(bool)),
        "p78": torch.from_numpy(out_p78),
        "eq": torch.from_numpy(out_eq),
        "w": torch.from_numpy(out_w),
        "is_dead": torch.from_numpy(out_is_dead),
        "u78": torch.from_numpy(out_u78),
    }

    # Held-out calibration validation set (`rollout_rp78_calib_val.npz`)
    va_tk_m = rp_va["has_tk"] == 1
    va_out_b = np.concatenate([idx_rp_va, idx_rp_va[va_tk_m]])
    va_out_ctx = np.concatenate([rp_va["ctx"], make_take_ctx_i16(rp_va["ctx"][va_tk_m])])
    va_out_p78 = np.concatenate([rp_va["nd_out78"], rp_va["tk_out78"][va_tk_m]])
    va_out_eq = np.concatenate([rp_va["nd_eq"], rp_va["tk_eq"][va_tk_m]])
    va_psi, va_bnd, va_msk = native.encode_direct_context_batch(va_out_ctx, lim2_u[va_out_b], 16)
    out_va = {
        "b_idx": torch.from_numpy(va_out_b),
        "psi": torch.from_numpy(va_psi),
        "bnd": torch.from_numpy(va_bnd),
        "msk": torch.from_numpy(va_msk.astype(bool)),
        "p78": torch.from_numpy(va_out_p78),
        "eq": torch.from_numpy(va_out_eq),
    }

    # Sibling turn pairs: build flat (best_cand, alt_cand) pairs for fast vectorized GPU batches!
    def build_sibling_pairs_from_arrays(
        offs_arr: np.ndarray,
        idx_arr: np.ndarray,
        meq_arr: np.ndarray,
        octx_arr: np.ndarray,
        tw_arr: np.ndarray,
        t_start: int,
        t_end: int,
        tid_offset: int = 0,
    ):
        best_b_idx = []
        alt_b_idx = []
        pair_turn_id = []
        true_diff_list = []
        pair_w_list = []
        pair_octx_idx = []
        for t in range(t_start, t_end):
            s0, s1 = int(offs_arr[t]), int(offs_arr[t + 1])
            if s1 - s0 < 2:
                continue
            eqs = meq_arr[s0:s1]
            b_loc = int(np.argmax(eqs))
            best_global = s0 + b_loc
            best_v = float(eqs[b_loc])
            tw = float(tw_arr[t])
            for k in range(s0, s1):
                if k == best_global:
                    continue
                best_b_idx.append(idx_arr[best_global])
                alt_b_idx.append(idx_arr[k])
                pair_turn_id.append(tid_offset + t)
                true_diff_list.append(max(0.0, best_v - float(meq_arr[k])))
                pair_w_list.append(tw)
                pair_octx_idx.append(t)

        best_b_arr = np.array(best_b_idx, dtype=np.int32)
        alt_b_arr = np.array(alt_b_idx, dtype=np.int32)
        t_arr = np.array(pair_turn_id, dtype=np.int32)
        opp_c = octx_arr[np.array(pair_octx_idx, dtype=np.int32)]

        # Can opponent double in opp_c?
        cv = opp_c[:, 0]
        ow = opp_c[:, 1]
        a1 = opp_c[:, 2]
        fl = opp_c[:, 4]
        cap = opp_c[:, 5]
        craw = (fl & 1) != 0
        opp_has_tk = ((ow != 2) & ((cap == 0) | (cv < cap)) & ((a1 == 0) | ((~craw) & (a1 > cv)))).astype(np.uint8)
        opp_tk_c = make_take_ctx_i16(opp_c)

        psi_b_nd, bnd_b_nd, _ = native.encode_direct_context_batch(opp_c, lim2_u[best_b_arr], 16)
        psi_b_tk, bnd_b_tk, _ = native.encode_direct_context_batch(opp_tk_c, lim2_u[best_b_arr], 16)
        psi_a_nd, bnd_a_nd, _ = native.encode_direct_context_batch(opp_c, lim2_u[alt_b_arr], 16)
        psi_a_tk, bnd_a_tk, _ = native.encode_direct_context_batch(opp_tk_c, lim2_u[alt_b_arr], 16)
        alpha_s, beta_s, bev_s, _ = compute_dt_affine_and_true_dt(opp_c, opp_has_tk, np.zeros(len(opp_c), dtype=np.float32))

        return {
            "best_b": torch.from_numpy(best_b_arr),
            "alt_b": torch.from_numpy(alt_b_arr),
            "turn_id": torch.from_numpy(t_arr),
            "true_diff": torch.from_numpy(np.array(true_diff_list, dtype=np.float32)),
            "pair_w": torch.from_numpy(np.array(pair_w_list, dtype=np.float32)),
            "has_tk": torch.from_numpy(opp_has_tk.astype(bool)),
            "alpha": torch.from_numpy(alpha_s),
            "beta": torch.from_numpy(beta_s),
            "can_bev": torch.from_numpy(bev_s),
            "psi_b_nd": torch.from_numpy(psi_b_nd),
            "bnd_b_nd": torch.from_numpy(bnd_b_nd),
            "psi_b_tk": torch.from_numpy(psi_b_tk),
            "bnd_b_tk": torch.from_numpy(bnd_b_tk),
            "psi_a_nd": torch.from_numpy(psi_a_nd),
            "bnd_a_nd": torch.from_numpy(bnd_a_nd),
            "psi_a_tk": torch.from_numpy(psi_a_tk),
            "bnd_a_tk": torch.from_numpy(bnd_a_tk),
        }

    aws_tw = np.full(n_turns_all, 1.6, dtype=np.float32)
    sib_tr_aws = build_sibling_pairs_from_arrays(sib_offs, idx_sib_all, sib_mover_eq, sib_opp_ctx, aws_tw, 0, n_turns_tr, 0)
    sib_tr_ro = build_sibling_pairs_from_arrays(
        ro_sib["offsets"], idx_ro_sib, ro_sib["mover_eq"], ro_sib["opp_ctx"], ro_sib["turn_w"],
        0, len(ro_sib["turn_w"]), n_turns_all,
    )
    sib_tr = {k: torch.cat([sib_tr_aws[k], sib_tr_ro[k]], dim=0) for k in sib_tr_aws}
    sib_va = build_sibling_pairs_from_arrays(sib_offs, idx_sib_all, sib_mover_eq, sib_opp_ctx, aws_tw, n_turns_tr, n_turns_all, 0)
    print(f"      Prepared: dec_tr={len(dec_tr['b_idx']):,}, out_tr={len(out_tr['b_idx']):,}, "
          f"sib_pairs_tr={len(sib_tr['best_b']):,}, sib_pairs_va={len(sib_va['best_b']):,}", flush=True)

    # Move compact unique board feature table directly to GPU VRAM (~370 MB)!
    b_emb28_g = torch.from_numpy(emb28_u).long().to(device)
    b_gc56_g = torch.from_numpy(gc56_u).to(device)
    b_gr14_g = torch.from_numpy(gr14_u).to(device)
    b_geom4_g = torch.from_numpy(geom4_u).to(device)
    b_hd20_g = torch.from_numpy(hd20_u).to(device)
    b_rc_g = torch.from_numpy(rc_u.astype(bool)).to(device)

    # 4. Initialize Model: Upgraded Pure-Race NNUE (ni=6, S=128, B=32, 2b) + Unfrozen Contact 20H NNUE + HyperNet
    s12_race_path = WT_BGSAGE / "models" / "sl_s12_purerace.hnfl"
    s12_cont_path = WT_BGSAGE / "models" / "sl_s12_contact_20h.hnfl"
    race_trunk = HybridNNUETorch.upgrade_race_from_s12(s12_race_path, ni=6, sp=128, bt=32, nb=2, seed=seed)
    cont_trunk = HybridNNUETorch.from_hnfl(s12_cont_path)
    model = DirectCubefulV2Torch(race_trunk, cont_trunk, hyper_hidden=128).to(device)

    # Save frozen copy of Stage 12 contact parameters for calibrated L2 proximal anchor
    cont_init_params = [p.detach().clone() for p in model.cont_trunk.parameters()]
    n_cont_elems = float(sum(p.numel() for p in cont_init_params))

    def eval_board_ids(b_ids_g: torch.Tensor):
        return model.encode_board_phi(
            b_emb28_g[b_ids_g],
            b_gc56_g[b_ids_g],
            b_gr14_g[b_ids_g],
            b_geom4_g[b_ids_g],
            b_hd20_g[b_ids_g],
            b_rc_g[b_ids_g],
        ), b_rc_g[b_ids_g]

    def tk_to_root_dt(pred_tk: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, can_bev: torch.Tensor):
        dt_std = alpha * pred_tk + beta
        return torch.where(can_bev & (pred_tk < 0.0), 4.0 * pred_tk, dt_std)

    # Differential learning rate parameter groups
    head_params = (
        list(model.ct_fc.parameters())
        + list(model.rt_fc.parameters())
        + list(model.hyp_fc1.parameters())
        + list(model.hyp_fc2.parameters())
        + list(model.hyp_cont.parameters())
        + list(model.hyp_race.parameters())
    )
    race_params = list(model.race_trunk.parameters())
    cont_params = list(model.cont_trunk.parameters())

    optimizer = torch.optim.AdamW([
        {"params": head_params, "lr": 1.2e-3, "weight_decay": 1e-4},
        {"params": race_params, "lr": 9.0e-4, "weight_decay": 3e-5},
        {"params": cont_params, "lr": 0.0,    "weight_decay": 0.0},  # Frozen during warmup epochs 1..4!
    ])

    warmup_epochs = 4
    n_dec = len(dec_tr["b_idx"])
    n_out = len(out_tr["b_idx"])
    n_sib = len(sib_tr["best_b"])
    steps_per_epoch = math.ceil(n_dec / batch_size)

    best_score = float("inf")
    best_state = None
    history = []

    print(f"[4/5] Starting {epochs}-epoch End-to-End GPU training ({steps_per_epoch} steps/epoch, batch={batch_size}) ...", flush=True)

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()

        # Cosine LR schedule + Phase B gentle contact trunk fine-tuning at epoch 5!
        prog = (ep - 1) / max(1, epochs - 1)
        cos_mult = 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))
        optimizer.param_groups[0]["lr"] = 1.25e-3 * cos_mult
        optimizer.param_groups[1]["lr"] = 9.5e-4 * cos_mult
        if ep <= warmup_epochs:
            optimizer.param_groups[2]["lr"] = 0.0
            for p in cont_params:
                p.requires_grad_(False)
        else:
            prog_c = (ep - warmup_epochs - 1) / max(1, epochs - warmup_epochs - 1)
            cos_c = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog_c))
            optimizer.param_groups[2]["lr"] = 3.0e-5 * cos_c
            for p in cont_params:
                p.requires_grad_(True)

        perm_dec = torch.randperm(n_dec)
        perm_out = torch.randperm(n_out)
        perm_sib = torch.randperm(n_sib)

        out_bs = max(1024, n_out // steps_per_epoch)
        sib_bs = min(n_sib, max(4096, n_sib // steps_per_epoch))

        sum_loss = 0.0
        for st in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)

            # --- A. Multi-context Bellman + Rollout Decision Loss ---
            d_sl = perm_dec[st * batch_size : (st + 1) * batch_size]
            b_ids = dec_tr["b_idx"][d_sl].to(device)
            (phi_c, phi_r), rc_m = eval_board_ids(b_ids)

            psi_nd = dec_tr["psi_nd"][d_sl].to(device)
            bnd_nd = dec_tr["bnd_nd"][d_sl].to(device)
            true_nd = dec_tr["nd_eq"][d_sl].to(device)
            has_tk = dec_tr["has_tk"][d_sl].to(device)
            true_tk = dec_tr["tk_eq"][d_sl].to(device)
            true_dt = dec_tr["true_dt"][d_sl].to(device)
            true_opt = dec_tr["opt_eq"][d_sl].to(device)
            alpha = dec_tr["alpha"][d_sl].to(device)
            beta = dec_tr["beta"][d_sl].to(device)
            can_bev = dec_tr["can_bev"][d_sl].to(device)
            base_w = dec_tr["base_w"][d_sl].to(device)

            pred_nd, _ = model.eval_from_phi(phi_c, phi_r, rc_m, psi_nd, bnd_nd, None, False)

            ones = torch.ones_like(pred_nd)
            true_offer = torch.minimum(ones, true_dt)
            in_dbl_win = (true_offer - true_nd).abs() < 0.22
            w_nd = base_w * torch.where(has_tk & in_dbl_win, 2.5, 1.0)
            loss_nd = (w_nd * F.smooth_l1_loss(pred_nd, true_nd, beta=0.04, reduction="none")).mean()

            if has_tk.any():
                psi_tk = dec_tr["psi_tk"][d_sl].to(device)
                bnd_tk = dec_tr["bnd_tk"][d_sl].to(device)
                pred_tk, _ = model.eval_from_phi(phi_c, phi_r, rc_m, psi_tk, bnd_tk, None, False)
                pred_dt = tk_to_root_dt(pred_tk, alpha, beta, can_bev)

                in_tk_win = (true_dt >= -0.45) & (true_dt <= 1.42)
                deep_cash = true_dt > 1.55
                w_tk = base_w * torch.where(in_tk_win, 3.0, torch.where(deep_cash, 0.30, 1.0))
                loss_tk = (
                    w_tk[has_tk]
                    * F.smooth_l1_loss(pred_tk[has_tk], true_tk[has_tk], beta=0.04, reduction="none")
                ).mean()

                pred_offer = torch.minimum(ones, pred_dt)
                pred_opt = torch.where(has_tk, torch.maximum(pred_nd, pred_offer), pred_nd)
                loss_opt = (base_w * F.smooth_l1_loss(pred_opt, true_opt, beta=0.03, reduction="none")).mean()

                # Direct Double & Take decision-boundary margin losses
                loss_dbl_m = (
                    base_w[has_tk]
                    * F.smooth_l1_loss(
                        (pred_offer - pred_nd)[has_tk],
                        (true_offer - true_nd)[has_tk],
                        beta=0.025,
                        reduction="none",
                    )
                ).mean()

                tk_zone = has_tk & (true_dt >= 0.35) & (true_dt <= 1.55)
                if tk_zone.any():
                    loss_tak_m = (
                        base_w[tk_zone]
                        * F.smooth_l1_loss(pred_dt[tk_zone] - 1.0, true_dt[tk_zone] - 1.0, beta=0.025, reduction="none")
                    ).mean()
                else:
                    loss_tak_m = pred_nd.sum() * 0.0
            else:
                loss_tk = loss_opt = loss_dbl_m = loss_tak_m = pred_nd.sum() * 0.0

            # --- B. 78-Way (Cube 1..32+) CubefulOutcomes Masked KL + Dead-Cube Expectation Consistency ---
            o0 = (st * out_bs) % n_out
            o_sl = perm_out[o0 : min(n_out, o0 + out_bs)]
            ob_ids = out_tr["b_idx"][o_sl].to(device)
            (ophi_c, ophi_r), orc_m = eval_board_ids(ob_ids)
            o_eq_pred, o_logp78 = model.eval_from_phi(
                ophi_c, ophi_r, orc_m,
                out_tr["psi"][o_sl].to(device),
                out_tr["bnd"][o_sl].to(device),
                out_tr["msk"][o_sl].to(device),
                compute_outcomes=True,
            )
            tgt_p78 = out_tr["p78"][o_sl].to(device)
            ow = out_tr["w"][o_sl].to(device)
            # Masked cross-entropy (minimizes exact joint KL(tgt_p78 || pred_p78) across all 1..32+ cube & owner buckets)
            ce78 = -(tgt_p78 * o_logp78).sum(dim=-1)
            loss_out78 = (ow * ce78).mean() / float(ow.mean().item())
            loss_odead_eq = F.smooth_l1_loss(o_eq_pred, out_tr["eq"][o_sl].to(device), beta=0.04)

            dead_m = out_tr["is_dead"][o_sl].to(device)
            if dead_m.any():
                pred_p78 = o_logp78[dead_m].exp()
                u78_d = out_tr["u78"][o_sl].to(device)[dead_m]
                exp_eq_from_p78 = (pred_p78 * u78_d).sum(dim=-1)
                loss_consist = F.mse_loss(exp_eq_from_p78, o_eq_pred[dead_m].detach())
            else:
                loss_consist = pred_nd.sum() * 0.0

            # --- C. Intra-Turn Cubeful Checker Sibling Difference & Ranking Loss ---
            s0 = (st * sib_bs) % n_sib
            s_sl = perm_sib[s0 : min(n_sib, s0 + sib_bs)]
            bb_ids = sib_tr["best_b"][s_sl].to(device)
            ab_ids = sib_tr["alt_b"][s_sl].to(device)
            cat_sib_ids = torch.cat([bb_ids, ab_ids], dim=0)
            (sphi_c, sphi_r), src_m = eval_board_ids(cat_sib_ids)
            half = len(bb_ids)

            s_has_tk = sib_tr["has_tk"][s_sl].to(device)
            s_alpha = sib_tr["alpha"][s_sl].to(device)
            s_beta = sib_tr["beta"][s_sl].to(device)
            s_bev = sib_tr["can_bev"][s_sl].to(device)
            s_tdiff = sib_tr["true_diff"][s_sl].to(device)

            cat_psi_nd = torch.cat([sib_tr["psi_b_nd"][s_sl], sib_tr["psi_a_nd"][s_sl]], dim=0).to(device)
            cat_bnd_nd = torch.cat([sib_tr["bnd_b_nd"][s_sl], sib_tr["bnd_a_nd"][s_sl]], dim=0).to(device)
            cat_psi_tk = torch.cat([sib_tr["psi_b_tk"][s_sl], sib_tr["psi_a_tk"][s_sl]], dim=0).to(device)
            cat_bnd_tk = torch.cat([sib_tr["bnd_b_tk"][s_sl], sib_tr["bnd_a_tk"][s_sl]], dim=0).to(device)

            s_nd, _ = model.eval_from_phi(sphi_c, sphi_r, src_m, cat_psi_nd, cat_bnd_nd, None, False)
            s_tk, _ = model.eval_from_phi(sphi_c, sphi_r, src_m, cat_psi_tk, cat_bnd_tk, None, False)

            s_alpha2 = torch.cat([s_alpha, s_alpha], dim=0)
            s_beta2 = torch.cat([s_beta, s_beta], dim=0)
            s_bev2 = torch.cat([s_bev, s_bev], dim=0)
            s_htk2 = torch.cat([s_has_tk, s_has_tk], dim=0)

            s_dt = tk_to_root_dt(s_tk, s_alpha2, s_beta2, s_bev2)
            s_opt_opp = torch.where(s_htk2, torch.maximum(s_nd, torch.minimum(torch.ones_like(s_nd), s_dt)), s_nd)
            pred_mover_best = -s_opt_opp[:half]
            pred_mover_alt = -s_opt_opp[half:]
            pred_diff = pred_mover_best - pred_mover_alt

            # Focus heavily on close top-move contenders (true_diff < 0.12) + CRN 2T-72 pair weighting
            s_pw = sib_tr["pair_w"][s_sl].to(device)
            w_sib = s_pw * torch.where(s_tdiff < 0.06, 3.5, torch.where(s_tdiff < 0.15, 2.0, 0.8))
            loss_sib_diff = (w_sib * F.smooth_l1_loss(pred_diff, s_tdiff, beta=0.015, reduction="none")).mean() / float(s_pw.mean().item())
            loss_sib_rank = (s_pw * torch.clamp(s_tdiff, 0.0, 0.12) * F.softplus(-pred_diff / 0.025)).mean() / float(s_pw.mean().item())

            # --- D. Calibrated L2-to-Stage12 Proximal Anchor on Unfrozen Contact Trunk ---
            loss_prox = pred_nd.sum() * 0.0
            if ep > warmup_epochs:
                sq_drift = pred_nd.sum() * 0.0
                for p, p0 in zip(cont_params, cont_init_params):
                    sq_drift = sq_drift + (p - p0).pow(2).sum()
                loss_prox = sq_drift / n_cont_elems

            loss = (
                1.0 * loss_nd
                + 1.0 * loss_tk
                + 1.2 * loss_opt
                + 0.7 * loss_dbl_m
                + 0.7 * loss_tak_m
                + 0.5 * loss_odead_eq
                + 2.6 * loss_sib_diff
                + 0.9 * loss_sib_rank
                + 0.07 * loss_out78
                + 0.15 * loss_consist
                + 400.0 * loss_prox
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            with torch.no_grad():
                model.race_trunk.emb.weight[808].zero_()
                model.cont_trunk.emb.weight[808].zero_()
            sum_loss += float(loss.item())

        # --- Held-Out Validation Audit (Zero Benchmark Access!) ---
        model.eval()
        with torch.no_grad():
            # 1. Held-out Bellman 20k decisions
            vb_ids = dec_va_bm["b_idx"].to(device)
            (vphi_c, vphi_r), vrc_m = eval_board_ids(vb_ids)
            vnd, _ = model.eval_from_phi(
                vphi_c, vphi_r, vrc_m,
                dec_va_bm["psi_nd"].to(device), dec_va_bm["bnd_nd"].to(device), None, False,
            )
            vtk, _ = model.eval_from_phi(
                vphi_c, vphi_r, vrc_m,
                dec_va_bm["psi_tk"].to(device), dec_va_bm["bnd_tk"].to(device), None, False,
            )
            vhtk = dec_va_bm["has_tk"].to(device)
            vdt = tk_to_root_dt(
                vtk, dec_va_bm["alpha"].to(device), dec_va_bm["beta"].to(device), dec_va_bm["can_bev"].to(device),
            )
            t_nd = dec_va_bm["nd_eq"].to(device)
            t_dt = dec_va_bm["true_dt"].to(device)
            t_opt = dec_va_bm["opt_eq"].to(device)

            p_sh_dbl = torch.minimum(torch.ones_like(vdt), vdt) > vnd
            p_sh_tak = vdt <= 1.0
            act_dbl_eq = torch.where(p_sh_dbl, torch.minimum(torch.ones_like(t_dt), t_dt), t_nd)
            dbl_loss_meq = float((t_opt[vhtk] - act_dbl_eq[vhtk]).clamp(min=0.0).mean().item()) * 1000.0
            tak_mask = vhtk & (torch.minimum(torch.ones_like(t_dt), t_dt) > t_nd)
            act_tak_eq = torch.where(p_sh_tak, t_dt, torch.ones_like(t_dt))
            tak_loss_meq = float((act_tak_eq[tak_mask] - torch.minimum(torch.ones_like(t_dt), t_dt)[tak_mask]).clamp(min=0.0).mean().item()) * 1000.0
            opt_mae = float((torch.where(vhtk, torch.maximum(vnd, torch.minimum(torch.ones_like(vdt), vdt)), vnd) - t_opt).abs().mean().item())

            # Split race vs contact opt_mae!
            race_opt_mae = float((vnd[vrc_m] - t_nd[vrc_m]).abs().mean().item())
            cont_opt_mae = float((vnd[~vrc_m] - t_nd[~vrc_m]).abs().mean().item())

            # 2. Held-out record_paths Outcomes78 calibration
            ob_va = out_va["b_idx"].to(device)
            (ov_c, ov_r), ov_rc = eval_board_ids(ob_va)
            ov_eq, ov_logp = model.eval_from_phi(
                ov_c, ov_r, ov_rc,
                out_va["psi"].to(device), out_va["bnd"].to(device), out_va["msk"].to(device), True,
            )
            ov_p = ov_logp.exp()
            tgt_ov_p = out_va["p78"].to(device)
            rp_eq_mae = float((ov_eq - out_va["eq"].to(device)).abs().mean().item())
            # Exact KL(tgt || pred) over 78 joint classes
            kl_78 = float((tgt_ov_p * ((tgt_ov_p.clamp(min=1e-7)).log() - ov_logp)).sum(dim=-1).mean().item())
            brier_78 = float(((ov_p - tgt_ov_p).pow(2).sum(dim=-1)).mean().item())

            # 3. Held-out 2,320 Sibling Checker Turns (exact per-turn cubeful PR on validation turns!)
            sb_best = sib_va["best_b"].to(device)
            sb_alt = sib_va["alt_b"].to(device)
            sb_cat = torch.cat([sb_best, sb_alt], dim=0)
            (sv_c, sv_r), sv_rc = eval_board_ids(sb_cat)
            sh = len(sb_best)
            sv_nd, _ = model.eval_from_phi(
                sv_c, sv_r, sv_rc,
                torch.cat([sib_va["psi_b_nd"], sib_va["psi_a_nd"]], 0).to(device),
                torch.cat([sib_va["bnd_b_nd"], sib_va["bnd_a_nd"]], 0).to(device),
                None, False,
            )
            sv_tk, _ = model.eval_from_phi(
                sv_c, sv_r, sv_rc,
                torch.cat([sib_va["psi_b_tk"], sib_va["psi_a_tk"]], 0).to(device),
                torch.cat([sib_va["bnd_b_tk"], sib_va["bnd_a_tk"]], 0).to(device),
                None, False,
            )
            sv_a = torch.cat([sib_va["alpha"], sib_va["alpha"]], 0).to(device)
            sv_b = torch.cat([sib_va["beta"], sib_va["beta"]], 0).to(device)
            sv_bv = torch.cat([sib_va["can_bev"], sib_va["can_bev"]], 0).to(device)
            sv_htk = torch.cat([sib_va["has_tk"], sib_va["has_tk"]], 0).to(device)
            sv_dt = tk_to_root_dt(sv_tk, sv_a, sv_b, sv_bv)
            sv_opt = torch.where(sv_htk, torch.maximum(sv_nd, torch.minimum(torch.ones_like(sv_nd), sv_dt)), sv_nd)
            p_diff_va = (-sv_opt[:sh]) - (-sv_opt[sh:])  # > 0 means best beats alt!

            # Group by turn_id to compute exact held-out Checker PR on the 2,320 validation turns!
            p_diff_np = p_diff_va.cpu().numpy()
            t_diff_np = sib_va["true_diff"].numpy()
            t_ids_np = sib_va["turn_id"].numpy()
            # For each turn, if all p_diff > 0 -> 0 error; else pick alt with most negative p_diff!
            turn_err_sum = 0.0
            turn_cnt = 0
            u_tids, t_starts = np.unique(t_ids_np, return_index=True)
            t_ends = np.append(t_starts[1:], len(t_ids_np))
            for s_i, e_i in zip(t_starts, t_ends):
                p_sub = p_diff_np[s_i:e_i]
                min_idx = int(np.argmin(p_sub))
                if p_sub[min_idx] < 0.0:
                    turn_err_sum += float(t_diff_np[s_i + min_idx])
                turn_cnt += 1
            val_chk_pr = (turn_err_sum / max(1, turn_cnt)) * 500.0

        # Composite held-out validation selection criterion (all strictly held-out!)
        sel_score = val_chk_pr + 0.25 * (dbl_loss_meq + tak_loss_meq) + 1.6 * kl_78
        ep_s = time.perf_counter() - ep_t0
        rec = {
            "epoch": ep,
            "phase": "warmup" if ep <= warmup_epochs else "e2e_unfrozen",
            "train_loss": round(sum_loss / steps_per_epoch, 5),
            "val_chk_pr": round(val_chk_pr, 4),
            "val_dbl_meq": round(dbl_loss_meq, 3),
            "val_tak_meq": round(tak_loss_meq, 3),
            "val_opt_mae": round(opt_mae, 4),
            "val_race_mae": round(race_opt_mae, 4),
            "val_cont_mae": round(cont_opt_mae, 4),
            "val_rp_eq_mae": round(rp_eq_mae, 4),
            "val_out78_kl": round(kl_78, 4),
            "val_out78_brier": round(brier_78, 4),
            "sel_score": round(sel_score, 4),
            "elapsed_s": round(ep_s, 2),
        }
        history.append(rec)
        tag = ""
        if sel_score < best_score:
            best_score = sel_score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            tag = " *BEST*"
        print(
            f"  Ep {ep:02d}/{epochs} [{rec['phase']:12s}] loss={rec['train_loss']:.4f} | "
            f"val_chk_PR={val_chk_pr:.3f} dbl={dbl_loss_meq:.2f} tak={tak_loss_meq:.2f}mEq | "
            f"race_MAE={race_opt_mae:.4f} cont_MAE={cont_opt_mae:.4f} | "
            f"out78_KL={kl_78:.4f} Brier={brier_78:.4f} ({ep_s:.1f}s){tag}",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # 5. Export End-to-End Trained Weights (default canonical_1ply=True) & Verify < 1e-5 PyTorch-vs-C++ AVX2 Parity!
    out_race = ARTIFACTS_DIR / "direct_v2_race.hnfl"
    out_cont = ARTIFACTS_DIR / "direct_v2_contact.hnfl"
    out_dcfn = ARTIFACTS_DIR / "direct_v2_cubeful.dcfn"
    model.export_all(out_race, out_cont, out_dcfn, canonical_1ply=True)

    eng = native.DirectCubefulEngine(str(out_race), str(out_cont), str(out_dcfn))
    owners_str = ("centered", "player", "opponent")
    max_eq_diff = 0.0
    max_p78_diff = 0.0
    n_chk_par = min(64, len(rp_va["boards"]))
    with torch.no_grad():
        pb_ids = idx_rp_va[:n_chk_par]
        (p_c, p_r), p_rc = eval_board_ids(torch.from_numpy(pb_ids).to(device))
        p_psi, p_bnd, p_msk = native.encode_direct_context_batch(rp_va["ctx"][:n_chk_par], lim2_u[pb_ids], 4)
        pt_eq, pt_lp = model.eval_from_phi(
            p_c, p_r, p_rc,
            torch.from_numpy(p_psi).to(device),
            torch.from_numpy(p_bnd).to(device),
            torch.from_numpy(p_msk.astype(bool)).to(device),
            True,
        )
        pt_eq_np = pt_eq.cpu().numpy()
        pt_p_np = pt_lp.exp().cpu().numpy()

    for i in range(n_chk_par):
        b_list = rp_va["boards"][i].tolist()
        if int(native.check_game_over(b_list)) != 0:
            continue
        cv, ow, a1, a2, fl, cap = [int(x) for x in rp_va["ctx"][i]]
        cd = eng.cube_action(
            b_list, cube_value=cv, cube_owner=owners_str[ow],
            away1=a1, away2=a2, is_crawford=bool(fl & 1),
            jacoby=bool(fl & 2), beaver=bool(fl & 4), max_cube_value=cap, n_plies=1,
        )
        # Skip 1-roll certain bearoff boards where C++ uses exact 1-roll bearoff rule
        if sum(1 for x in cd.outcomes_nd.probs78 if x == 1.0) == 1:
            continue
        max_eq_diff = max(max_eq_diff, abs(float(cd.equity_nd) - float(pt_eq_np[i])))
        max_p78_diff = max(max_p78_diff, float(np.max(np.abs(np.array(cd.outcomes_nd.probs78) - pt_p_np[i]))))

    assert max_eq_diff < 1e-5 and max_p78_diff < 1e-5, (
        f"Parity check failed: eq={max_eq_diff}, p78={max_p78_diff}"
    )

    summary = {
        "total_train_time_s": round(time.perf_counter() - t0, 2),
        "best_sel_score": round(best_score, 4),
        "max_pytorch_cpp_eq_diff": float(max_eq_diff),
        "max_pytorch_cpp_p78_diff": float(max_p78_diff),
        "weights": {
            "race_hnfl": str(out_race),
            "race_hnfl_kb": round(out_race.stat().st_size / 1024, 1),
            "cont_hnfl": str(out_cont),
            "cont_hnfl_kb": round(out_cont.stat().st_size / 1024, 1),
            "dcfn_v3": str(out_dcfn),
            "dcfn_v3_kb": round(out_dcfn.stat().st_size / 1024, 1),
        },
        "history": history,
    }
    (ARTIFACTS_DIR / "train_e2e_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[5/5] Exported & verified DirectCubefulEngine v3 (78-way Cube 1..32+)! "
          f"eq_parity={max_eq_diff:.2e}, p78_parity={max_p78_diff:.2e}, "
          f"total_size={(out_race.stat().st_size + out_cont.stat().st_size + out_dcfn.stat().st_size)/(1024*1024):.2f} MB",
          flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4096)
    args = ap.parse_args()
    train_end_to_end(epochs=args.epochs, batch_size=args.batch_size)
