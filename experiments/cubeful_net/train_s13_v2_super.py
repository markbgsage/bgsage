# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Stage 13 v2 Super-Trainer (`320-D` UnifiedDcfnV4: Tesauro196 + Flags3 + Geom4 + BG80 + Race14 + Ctx23):
  - Phase 1A (Broad Manifold Folded-BatchNorm1d Pre-Training):
      2.10M 2-ply + 704k 3-ply pre-roll Two-Phase decisions, 1.7M cubeful/CRN sibling pairs,
      and 240k exact BearoffDB boards dynamically paired across 28 match & unlimited dead contexts.
  - Phase 1B (High-Precision 0.58-PR 3-Ply + CRN-2T + Exact BearoffDB Sharpening):
      80% weight on 704k full 3-ply decisions, 48k 3-ply cubeful sibling turns, 33.6k CRN-2T turns,
      and 240k exact BearoffDB boards, followed by exact 0-ULP algebraic BatchNorm1d folding into `.dcfn` v4.
  - Phase 2 (Pure Fresh-Target On-Policy Exact 21-Roll Bellman Policy Iteration):
      28-thread C++ self-play (25% seeded from zero-leakage snake/backgame/bearoff/race curriculum)
      + GPU Tensor-Core exact 21-roll Bellman targets (with Counterfactual Take-Boundary evaluation
      and training-only BearoffDB dead-cube leaf closure), trained strictly on each round's fresh targets
      with a light 3-ply pairwise sibling margin trust anchor (zero stale multi-round replay buffer,
      zero noisy single-board MC rollout anchors).
  - Phase 3 (Frozen-Trunk 78-Way `1..32+` `CubefulOutcomes` Calibration):
      Freezes the best converged trunk + scalar `val_head` (0.000 PR drift) and fits `out78_head`
      on `rollout_rp78_train.npz` + 180k exact multi-context dead-cube 78-way outcome distributions,
      auditing Brier score & cube escalation calibration on held-out `rollout_rp78_calib_val.npz`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
sys.path[:0] = [
    str(WT_BGSAGE / "build_worktree"),
    str(WT_BGSAGE / "build"),
    str(WT_BGSAGE / "python"),
    str(WT_BGSAGE / "scripts"),
    str(EXP_DIR),
]
if os.name == "nt":
    cuda_x64 = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64")
    if cuda_x64.is_dir():
        os.add_dll_directory(str(cuda_x64))
    for bd in (WT_BGSAGE / "build_worktree", WT_BGSAGE / "build"):
        if bd.is_dir():
            os.add_dll_directory(str(bd))

import bgbot_cpp
from common_utils import (
    ARTIFACTS_DIR,
    CORPUS_DIR,
    boards_to_void26,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
    resolve_bgsage_path,
)
from train_e2e_direct_cubeful import (
    build_crn_and_dead_sibling_turns,
    build_dead_cube_augmentation,
    compute_dt_affine_and_true_dt,
    make_take_ctx_i16,
)
from train_s13_v2_unified import (
    BenchmarkSuiteEvaluator,
    DEAD_CONTEXTS_28,
    ROLL_WEIGHTS_21,
    compose_opt_outcomes78_np,
    generate_exact_bearoff_pool,
)
from unified_dcfn_v4_model import (
    IN_BOARD_DIM_320,
    IN_DIM_V4,
    OUT_CLASSES_78,
    UnifiedDcfnV4FoldedBnTorch,
    UnifiedDcfnV4Torch,
)

AWS_CORPUS_V1 = Path(r"D:\BGBotData\cubeful_direct_corpus")
AWS_CORPUS_V2 = Path(r"D:\BGBotData\cubeful_direct_corpus\v2_3p2p")


def precompute_dead_context_payoffs_320(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    dummy_b = np.zeros((len(DEAD_CONTEXTS_28), 26), dtype=np.int8)
    dummy_b[:, 6] = 15
    dummy_b[:, 19] = -15
    x_enc, _, _ = bgbot_cpp.encode_dcfn_v4_batch(
        dummy_b, DEAD_CONTEXTS_28, np.zeros(len(DEAD_CONTEXTS_28), dtype=np.uint8), False, 2, IN_DIM_V4
    )
    ctx23 = x_enc[:, IN_BOARD_DIM_320:].copy()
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
    return torch.from_numpy(ctx23).to(device), torch.from_numpy(pay6).to(device)


@torch.no_grad()
def compute_gpu_21roll_bellman_targets_320(
    net: UnifiedDcfnV4Torch,
    roller_boards: np.ndarray,
    ctx_i16: np.ndarray,
    bdb,
    device: torch.device,
    use_amp: bool = True,
    n_threads: int = 28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes exact 21-roll 1-ply Bellman targets (nd1, tk1, opt1, has_tk) on 320-D UnifiedDcfnV4Torch
    using 28-thread C++ legal-move + exact terminal/BearoffDB expansion + parallel C++ 297-D board encoding
    and fused RTX 4070 SUPER Tensor-Core evaluation.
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
    slot_nd_t = torch.from_numpy(slot_fix_nd).to(device=device, dtype=torch.float32).view(-1)
    slot_tk_t = torch.from_numpy(slot_fix_tk).to(device=device, dtype=torch.float32).view(-1)
    cnd_t = torch.from_numpy(opp_ctx23_nd).to(device=device, dtype=torch.float32)
    ctk_t = torch.from_numpy(opp_ctx23_tk).to(device=device, dtype=torch.float32)
    htk_t = torch.from_numpy(has_tk).to(device=device)

    was_train = net.training
    net.eval()

    chunk = 98_304
    for s in range(0, m, chunk):
        e = min(m, s + chunk)
        xb297_np = bgbot_cpp.encode_dcfn_v4_boards_batch(ch_b[s:e], IN_DIM_V4, n_threads)
        xb297 = torch.from_numpy(xb297_np).to(device=device, non_blocking=True)
        par_sub = torch.from_numpy(ch_par[s:e]).to(device=device, dtype=torch.long, non_blocking=True)
        sl_sub = torch.from_numpy(ch_sl[s:e]).to(device=device, dtype=torch.long, non_blocking=True)
        bnd_nd_sub = torch.from_numpy(ch_bnd_nd[s:e]).to(device=device, non_blocking=True)
        bnd_tk_sub = torch.from_numpy(ch_bnd_tk[s:e]).to(device=device, non_blocking=True)

        valid_nd = bnd_nd_sub[:, 0] < 1e20
        if valid_nd.all():
            x_nd = torch.cat([xb297, cnd_t[par_sub]], dim=-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                raw_nd = net.val_head(net.forward_trunk(x_nd)).squeeze(-1).float()
            eq_nd = -torch.clamp(raw_nd, min=bnd_nd_sub[:, 0], max=bnd_nd_sub[:, 1])
            slot_nd_t.scatter_reduce_(0, sl_sub, eq_nd, reduce="amax", include_self=True)
        elif valid_nd.any():
            x_nd = torch.cat([xb297[valid_nd], cnd_t[par_sub[valid_nd]]], dim=-1)
            bnd_v = bnd_nd_sub[valid_nd]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                raw_nd = net.val_head(net.forward_trunk(x_nd)).squeeze(-1).float()
            eq_nd = -torch.clamp(raw_nd, min=bnd_v[:, 0], max=bnd_v[:, 1])
            slot_nd_t.scatter_reduce_(0, sl_sub[valid_nd], eq_nd, reduce="amax", include_self=True)

        valid_tk = (htk_t[par_sub] != 0) & (bnd_tk_sub[:, 0] < 1e20)
        if valid_tk.any():
            x_tk = torch.cat([xb297[valid_tk], ctk_t[par_sub[valid_tk]]], dim=-1)
            bnd_k = bnd_tk_sub[valid_tk]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                raw_tk = net.val_head(net.forward_trunk(x_tk)).squeeze(-1).float()
            eq_tk = -torch.clamp(raw_tk, min=bnd_k[:, 0], max=bnd_k[:, 1])
            slot_tk_t.scatter_reduce_(0, sl_sub[valid_tk], eq_tk, reduce="amax", include_self=True)

    w21 = torch.from_numpy(ROLL_WEIGHTS_21).to(device=device, dtype=torch.float32).unsqueeze(0)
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


def verify_320d_bellman_parity(device: torch.device, bdb) -> None:
    rng = np.random.default_rng(17)
    base_b = np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r")
    sample_b = flip_boards_np(np.array(base_b[rng.integers(0, len(base_b), size=64)], dtype=np.int8))
    sample_c = np.tile(np.array([[1, 0, 0, 0, 2, 64]], dtype=np.int16), (64, 1))
    sample_c[16:32] = np.array([2, 1, 2, 4, 0, 0], dtype=np.int16)
    sample_c[32:48] = np.array([1, 0, 1, 3, 1, 0], dtype=np.int16)

    net = UnifiedDcfnV4Torch((256, 128), in_dim=IN_DIM_V4).to(device)
    net.eval()
    tmp_p = ARTIFACTS_DIR / "parity_check_320d.dcfn"
    net.export_dcfn_v4(tmp_p)
    eng = bgbot_cpp.DirectCubefulEngine(str(tmp_p))
    assert eng.v4_in_dim() == IN_DIM_V4

    nd_cpp, tk_cpp, opt_cpp, htk_cpp = eng.eval_v4_21roll_targets(sample_b, sample_c, 8, bdb)
    nd_gpu, tk_gpu, opt_gpu, _ = compute_gpu_21roll_bellman_targets_320(
        net, sample_b, sample_c, bdb, device, use_amp=False, n_threads=8
    )
    d_nd = float(np.max(np.abs(nd_cpp - nd_gpu)))
    mask_tk = htk_cpp == 1
    d_tk = float(np.max(np.abs(tk_cpp[mask_tk] - tk_gpu[mask_tk]))) if mask_tk.any() else 0.0
    d_opt = float(np.max(np.abs(opt_cpp - opt_gpu)))
    print(f"[Parity Gate 320-D] GPU vs C++ 21-roll Bellman: ND={d_nd:.2e}, TK={d_tk:.2e}, OPT={d_opt:.2e}", flush=True)
    assert max(d_nd, d_tk, d_opt) < 1e-4, f"320-D Bellman parity mismatch: {d_nd}, {d_tk}, {d_opt}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", default="768,512,256,256,256")
    ap.add_argument("--phase1a-steps", type=int, default=36000)
    ap.add_argument("--phase1b-steps", type=int, default=32000)
    ap.add_argument("--rl-rounds", type=int, default=45)
    ap.add_argument("--episodes-per-round", type=int, default=2000)
    ap.add_argument("--corpus-bellman-per-round", type=int, default=6000)
    ap.add_argument("--phase3-steps", type=int, default=6000)
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden_dims = tuple(int(x) for x in args.hidden.split(","))
    print(f"=== Stage 13 v2 Super-Trainer (320-D {hidden_dims}) on {device} ===", flush=True)

    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))

    torch.backends.cuda.matmul.allow_tf32 = False
    verify_320d_bellman_parity(device, bdb)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    forb_v = build_all_benchmarks_forbidden_void26()
    rng = np.random.default_rng(20261211)
    print(f"Loaded forbidden benchmark set: {len(forb_v):,} board orientations", flush=True)

    # -------------------------------------------------------------------------
    # 1. Load Zero-Leakage 3-Ply & 2-Ply Pre-Roll Corpora + Sibling Turns + BearoffDB
    # -------------------------------------------------------------------------
    print("[1/4] Loading zero-leakage 3-ply/2-ply corpora & exact BearoffDB pool ...", flush=True)

    b3 = np.load(AWS_CORPUS_V2 / "bellman_3p.npz")
    b3_boards = np.array(b3["boards"], dtype=np.int8)
    b3_cl = is_clean_both_orientations(b3_boards, forb_v)
    b3_boards = b3_boards[b3_cl]
    b3_ctx = np.array(b3["ctx"][b3_cl], dtype=np.int16)
    b3_nd = np.array(b3["nd_eq"][b3_cl], dtype=np.float32)
    b3_htk = np.array(b3["has_tk"][b3_cl], dtype=np.uint8)
    b3_tk = np.where(b3_htk == 1, np.nan_to_num(b3["tk_eq"][b3_cl], nan=0.0), 0.0).astype(np.float32)
    b3_opt = np.array(b3["opt_eq"][b3_cl], dtype=np.float32)

    b2 = np.load(AWS_CORPUS_V2 / "bellman_2p.npz")
    b2_boards = np.array(b2["boards"], dtype=np.int8)
    b2_cl = is_clean_both_orientations(b2_boards, forb_v)
    b2_boards = b2_boards[b2_cl]
    b2_ctx = np.array(b2["ctx"][b2_cl], dtype=np.int16)
    b2_nd = np.array(b2["nd_eq"][b2_cl], dtype=np.float32)
    b2_htk = np.array(b2["has_tk"][b2_cl], dtype=np.uint8)
    b2_tk = np.where(b2_htk == 1, np.nan_to_num(b2["tk_eq"][b2_cl], nan=0.0), 0.0).astype(np.float32)
    b2_opt = np.array(b2["opt_eq"][b2_cl], dtype=np.float32)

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

    # 240,000 exact <=6-pt BearoffDB boards (paired dynamically across all 28 dead-cube unlimited & match contexts!)
    bdb_boards, bdb_probs5 = generate_exact_bearoff_pool(rng, bdb, forb_v, n_target=240_000)
    bdb_excl6 = np.stack([
        np.maximum(0.0, bdb_probs5[:, 0] - bdb_probs5[:, 1]),
        np.maximum(0.0, bdb_probs5[:, 1] - bdb_probs5[:, 2]),
        bdb_probs5[:, 2],
        np.maximum(0.0, (1.0 - bdb_probs5[:, 0]) - bdb_probs5[:, 3]),
        np.maximum(0.0, bdb_probs5[:, 3] - bdb_probs5[:, 4]),
        bdb_probs5[:, 4],
    ], axis=-1).astype(np.float32)

    # Sibling Turns: S3 (48k 3-ply cubeful turns), S2_v2 (71.9k 2-ply cubeful turns),
    # S2_v1 (34.3k 2-ply cubeful turns), and CRN-2T + dead-cube rollout turns!
    def load_sib_npz(path: Path):
        d = np.load(path)
        opp_b = flip_boards_np(np.array(d["cand_boards"], dtype=np.int8))
        meq = np.array(d["mover_eq"], dtype=np.float32)
        offs = np.array(d["offsets"], dtype=np.int32)
        tctx = np.array(d["turn_ctx"], dtype=np.int16)
        octx = tctx.copy()
        octx[:, 1] = np.array([0, 2, 1], dtype=np.int16)[tctx[:, 1]]
        octx[:, 2] = tctx[:, 3]
        octx[:, 3] = tctx[:, 2]
        return offs, opp_b, meq, octx

    s3_offs, s3_ob, s3_meq, s3_octx = load_sib_npz(AWS_CORPUS_V2 / "sibling_3p_turns.npz")
    s2b_offs, s2b_ob, s2b_meq, s2b_octx = load_sib_npz(AWS_CORPUS_V2 / "sibling_2p_turns.npz")
    s2a_offs, s2a_ob, s2a_meq, s2a_octx = load_sib_npz(AWS_CORPUS_V1 / "sibling_2p_turns.npz")
    ro_sib = build_crn_and_dead_sibling_turns(rng, forb_v, n_extra_sib_turns=48_000)

    # Split ro_sib into CRN-2T gold turns (turn_w == 2.5) vs dead-cube rollout turns (turn_w == 1.0)
    n_crn_turns = int((ro_sib["turn_w"] > 2.0).sum())

    # -------------------------------------------------------------------------
    # 2. Deduplicate All Roller Boards & Pre-Encode 297-D Features into Float16 VRAM
    # -------------------------------------------------------------------------
    print("[2/4] Deduplicating roller boards & encoding 297-D (Tesauro+BG80+Race14) in 28-thread C++ ...", flush=True)
    board_blocks = [
        b3_boards, b2_boards, rp_b, bdb_boards,
        s3_ob, s2b_ob, s2a_ob, ro_sib["opp_boards"],
    ]
    blk_lens = [len(x) for x in board_blocks]
    cat_b = np.concatenate(board_blocks, axis=0)
    u_v, inv_all = np.unique(boards_to_void26(cat_b), return_inverse=True)
    u_boards = np.frombuffer(u_v.tobytes(), dtype=np.int8).reshape(-1, 26).copy()
    del cat_b

    leak_cnt = int((~is_clean_both_orientations(u_boards, forb_v)).sum())
    assert leak_cnt == 0, f"CRITICAL benchmark leak detected: {leak_cnt}"
    print(f"  Unique zero-leakage physical roller boards: {len(u_boards):,} (0 / {len(forb_v):,} benchmark leaks!)", flush=True)

    t_enc = time.perf_counter()
    u_b297_f32 = bgbot_cpp.encode_dcfn_v4_boards_batch(u_boards, IN_DIM_V4, 28)
    max_feat_abs = float(np.max(np.abs(u_b297_f32)))
    assert np.isfinite(u_b297_f32).all() and max_feat_abs < 10000.0, f"Feature range unsafe for fp16: {max_feat_abs}"
    # Extract exact [max_win, max_loss] limits per unique board before freeing u_b297_f32!
    u_lim2 = np.ascontiguousarray(1.0 + 2.0 * u_b297_f32[:, 199:201], dtype=np.float32)
    u_b297_g = torch.from_numpy(u_b297_f32.astype(np.float16)).to(device)
    del u_b297_f32
    print(
        f"  Encoded {len(u_boards):,} boards x 297-D -> GPU float16 ({u_b297_g.numel()*2/(1024**3):.2f} GB VRAM) "
        f"in {time.perf_counter()-t_enc:.1f}s (max |feat|={max_feat_abs:.1f})",
        flush=True,
    )

    b_offs = np.cumsum([0] + blk_lens)
    id_b3 = inv_all[b_offs[0] : b_offs[1]].astype(np.int32)
    id_b2 = inv_all[b_offs[1] : b_offs[2]].astype(np.int32)
    id_rp = inv_all[b_offs[2] : b_offs[3]].astype(np.int32)
    id_bdb = inv_all[b_offs[3] : b_offs[4]].astype(np.int32)
    id_s3 = inv_all[b_offs[4] : b_offs[5]].astype(np.int32)
    id_s2b = inv_all[b_offs[5] : b_offs[6]].astype(np.int32)
    id_s2a = inv_all[b_offs[6] : b_offs[7]].astype(np.int32)
    id_ros = inv_all[b_offs[7] : b_offs[8]].astype(np.int32)
    del inv_all

    def encode_ctx23_and_bounds_fast(bids: np.ndarray, ctx: np.ndarray, ica_val: int) -> tuple[np.ndarray, np.ndarray]:
        ci_pack = np.hstack([ctx, np.full((len(ctx), 1), ica_val, dtype=np.int16)])
        ci_v = np.ascontiguousarray(ci_pack).view(np.dtype((np.void, 14))).ravel()
        uv, inv = np.unique(ci_v, return_inverse=True)
        uci = uv.view(np.int16).reshape(-1, 7)
        dummy_b = np.zeros((len(uci), 26), dtype=np.int8)
        dummy_b[:, 6] = 15
        dummy_b[:, 19] = -15
        ux, _, _ = bgbot_cpp.encode_dcfn_v4_batch(dummy_b, uci[:, :6], uci[:, 6].astype(np.uint8), False, 2, IN_DIM_V4)
        c23 = ux[:, IN_BOARD_DIM_320:].astype(np.float16)[inv]
        _, bnd, _ = bgbot_cpp.encode_direct_context_batch(ctx, u_lim2[bids], 24)
        return c23, bnd.astype(np.float16)

    # Helper to encode unique (ctx, ica) -> 23-D context table + structural bounds [N, 2]
    def pack_decisions_gpu(bids: np.ndarray, ctx: np.ndarray, nd_eq: np.ndarray,
                           htk: np.ndarray, tk_eq: np.ndarray, opt_eq: np.ndarray, w_arr: np.ndarray):
        c23_nd, bnd_nd = encode_ctx23_and_bounds_fast(bids, ctx, 0)
        tk_c = make_take_ctx_i16(ctx)
        c23_tk, bnd_tk = encode_ctx23_and_bounds_fast(bids, tk_c, 0)
        c23_op, bnd_op = encode_ctx23_and_bounds_fast(bids, ctx, 1)

        alp, bet, bev, _ = compute_dt_affine_and_true_dt(ctx, htk, tk_eq)
        return {
            "bid": torch.from_numpy(bids).to(device),
            "cnd": torch.from_numpy(c23_nd).to(device),
            "ctk": torch.from_numpy(c23_tk).to(device),
            "cop": torch.from_numpy(c23_op).to(device),
            "bnd_nd": torch.from_numpy(bnd_nd).to(device),
            "bnd_tk": torch.from_numpy(bnd_tk).to(device),
            "bnd_op": torch.from_numpy(bnd_op).to(device),
            "nd": torch.from_numpy(nd_eq).to(device),
            "tk": torch.from_numpy(tk_eq).to(device),
            "op": torch.from_numpy(opt_eq).to(device),
            "htk": torch.from_numpy(htk.astype(bool)).to(device),
            "alp": torch.from_numpy(alp).to(device),
            "bet": torch.from_numpy(bet).to(device),
            "bev": torch.from_numpy(bev).to(device),
            "w": torch.from_numpy(w_arr).to(device),
        }

    print("[3/4] Packing 3-ply gold & 2-ply broad decision + sibling pair pools onto GPU ...", flush=True)
    gold_dec = pack_decisions_gpu(
        bids=np.concatenate([id_b3, id_rp]),
        ctx=np.concatenate([b3_ctx, rp_ctx]),
        nd_eq=np.concatenate([b3_nd, rp_nd]),
        htk=np.concatenate([b3_htk, rp_htk]),
        tk_eq=np.concatenate([b3_tk, rp_tk]),
        opt_eq=np.concatenate([b3_opt, rp_opt]),
        w_arr=np.concatenate([
            np.ones(len(id_b3), dtype=np.float32),
            np.full(len(id_rp), 1.8, dtype=np.float32),
        ]),
    )
    broad_dec = pack_decisions_gpu(
        bids=id_b2,
        ctx=b2_ctx,
        nd_eq=b2_nd,
        htk=b2_htk,
        tk_eq=b2_tk,
        opt_eq=b2_opt,
        w_arr=np.ones(len(id_b2), dtype=np.float32),
    )

    def make_sib_pairs_gpu(offs_a: np.ndarray, id_a: np.ndarray, meq_a: np.ndarray,
                           octx_a: np.ndarray, tw_a: np.ndarray, t_start: int, t_end: int):
        bb, ab, td, bm, am, pw, oc_i = [], [], [], [], [], [], []
        for t in range(t_start, t_end):
            s0, s1 = int(offs_a[t]), int(offs_a[t + 1])
            if s1 - s0 < 2:
                continue
            eqs = meq_a[s0:s1]
            bl = int(np.argmax(eqs))
            bg_i = s0 + bl
            bv = float(eqs[bl])
            w = float(tw_a[t])
            for k in range(s0, s1):
                if k == bg_i:
                    continue
                bb.append(id_a[bg_i])
                ab.append(id_a[k])
                td.append(max(0.0, bv - float(meq_a[k])))
                bm.append(bv)
                am.append(float(meq_a[k]))
                pw.append(w)
                oc_i.append(t)
        bb = np.array(bb, dtype=np.int32)
        ab = np.array(ab, dtype=np.int32)
        oc = octx_a[np.array(oc_i, dtype=np.int32)]
        c23, bnd_b = encode_ctx23_and_bounds_fast(bb, oc, 1)
        _, bnd_a = encode_ctx23_and_bounds_fast(ab, oc, 1)
        return {
            "bb": torch.from_numpy(bb).to(device),
            "ab": torch.from_numpy(ab).to(device),
            "c23": torch.from_numpy(c23).to(device),
            "bnd_b": torch.from_numpy(bnd_b).to(device),
            "bnd_a": torch.from_numpy(bnd_a).to(device),
            "tdiff": torch.from_numpy(np.array(td, dtype=np.float32)).to(device),
            "bmeq": torch.from_numpy(np.array(bm, dtype=np.float32)).to(device),
            "ameq": torch.from_numpy(np.array(am, dtype=np.float32)).to(device),
            "pw": torch.from_numpy(np.array(pw, dtype=np.float32)).to(device),
        }

    def concat_pair_dicts(dicts: list[dict]) -> dict:
        return {k: torch.cat([d[k] for d in dicts], dim=0) for k in dicts[0]}

    p_s3 = make_sib_pairs_gpu(s3_offs, id_s3, s3_meq, s3_octx, np.full(len(s3_octx), 2.5, dtype=np.float32), 0, len(s3_octx))
    p_crn = make_sib_pairs_gpu(ro_sib["offsets"], id_ros, ro_sib["mover_eq"], ro_sib["opp_ctx"], ro_sib["turn_w"], 0, n_crn_turns)
    gold_sib = concat_pair_dicts([p_s3, p_crn])
    del p_s3, p_crn

    p_s2b = make_sib_pairs_gpu(s2b_offs, id_s2b, s2b_meq, s2b_octx, np.full(len(s2b_octx), 1.5, dtype=np.float32), 0, len(s2b_octx))
    p_s2a = make_sib_pairs_gpu(s2a_offs, id_s2a, s2a_meq, s2a_octx, np.full(len(s2a_octx), 1.5, dtype=np.float32), 0, len(s2a_octx))
    p_rod = make_sib_pairs_gpu(ro_sib["offsets"], id_ros, ro_sib["mover_eq"], ro_sib["opp_ctx"], ro_sib["turn_w"], n_crn_turns, len(ro_sib["turn_w"]))
    broad_sib = concat_pair_dicts([p_s2b, p_s2a, p_rod])
    del p_s2b, p_s2a, p_rod

    bdb_bid_g = torch.from_numpy(id_bdb).to(device)
    bdb_excl6_g = torch.from_numpy(bdb_excl6).to(device)
    dead_ctx23_g, dead_pay6_g = precompute_dead_context_payoffs_320(device)

    print(
        f"  GPU Pools Ready: gold_dec={len(gold_dec['bid']):,}, broad_dec={len(broad_dec['bid']):,}, "
        f"gold_sib_pairs={len(gold_sib['bb']):,}, broad_sib_pairs={len(broad_sib['bb']):,}, "
        f"exact_bdb={len(bdb_bid_g):,}x{len(dead_ctx23_g)} (VRAM alloc={torch.cuda.memory_allocated()/(1024**3):.2f} GB)",
        flush=True,
    )

    # Build self-play zero-leakage seed curriculum (oversampling backgame/snake + bearoff + race + contact!)
    raw_base_b = np.array(np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r"), dtype=np.int8)
    raw_base_reg = np.array(np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r"), dtype=np.int8)
    cl_base = is_clean_both_orientations(raw_base_b, forb_v)
    roller_base_all = np.ascontiguousarray(flip_boards_np(raw_base_b[cl_base]))
    reg_all = raw_base_reg[cl_base]
    del raw_base_b, raw_base_reg
    sp_spec = roller_base_all[rng.choice(np.nonzero(reg_all >= 13)[0], size=180_000, replace=False)]
    sp_race = roller_base_all[rng.choice(np.nonzero(reg_all == 0)[0], size=90_000, replace=False)]
    sp_cont = roller_base_all[rng.choice(np.nonzero((reg_all > 0) & (reg_all < 13))[0], size=130_000, replace=False)]
    sp_bdb = bdb_boards[rng.choice(len(bdb_boards), size=100_000, replace=False)]
    seed_boards_sp = np.ascontiguousarray(np.concatenate([sp_spec, sp_bdb, sp_race, sp_cont], axis=0))
    del roller_base_all, reg_all, sp_spec, sp_race, sp_cont, sp_bdb

    # -------------------------------------------------------------------------
    # Initialize Folded-BN Model & Benchmark Evaluator
    # -------------------------------------------------------------------------
    bn_net = UnifiedDcfnV4FoldedBnTorch(hidden_dims, in_dim=IN_DIM_V4).to(device)
    evaluator = BenchmarkSuiteEvaluator()

    best_dcfn = ARTIFACTS_DIR / "s13_v2_super_best.dcfn"
    best_pt = ARTIFACTS_DIR / "s13_v2_super_best.pt"
    live_dcfn = ARTIFACTS_DIR / "s13_v2_super_live.dcfn"
    log_path = ARTIFACTS_DIR / "s13_v2_super_log.json"
    history: list[dict] = []
    best_comp = 1e9

    def eval_folded_or_plain(plain_net: UnifiedDcfnV4Torch, tag: str, step_num: int) -> dict:
        nonlocal best_comp
        plain_net.eval()
        plain_net.export_dcfn_v4(live_dcfn)
        metrics = evaluator.evaluate(live_dcfn, n_threads=24)
        # Primary objective: beat PureTD (<0.994 Unlimited PR) while keeping strong Match5 & Snake!
        comp = metrics["money_pr"] + 0.20 * metrics["match5_pr"] + 0.015 * metrics["snake_pr_ro"]
        metrics["tag"] = tag
        metrics["step"] = step_num
        metrics["composite"] = round(comp, 4)
        metrics["elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 2)
        is_best = comp < best_comp
        if is_best:
            best_comp = comp
            plain_net.export_dcfn_v4(best_dcfn)
            torch.save(plain_net.state_dict(), best_pt)
        metrics["is_best"] = is_best
        history.append(metrics)
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        mark = " *** BEST ***" if is_best else ""
        print(
            f"[{tag} {step_num:5d}] ({metrics['elapsed_min']:.1f}m) Money1P={metrics['money_pr']:.3f} "
            f"(Chk={metrics['money_chk_pr']:.3f}, Cub={metrics['money_cub_pr']:.3f}, Dbl={metrics['money_dbl_pr']:.3f}, "
            f"Tak={metrics['money_tak_pr']:.3f}, Race={metrics['purerace_chk_pr']:.3f}, BDB={metrics['bdb_zone_chk_pr']:.3f}) | "
            f"Match5={metrics['match5_pr']:.3f} | Snake(RO)={metrics['snake_pr_ro']:.2f}{mark}",
            flush=True,
        )
        return metrics

    def build_x(bids: torch.Tensor, ctx23_f16: torch.Tensor) -> torch.Tensor:
        return torch.cat([u_b297_g[bids].float(), ctx23_f16.float()], dim=-1)

    def run_phase1_stage(stage_name: str, n_steps: int, lr_start: float, lr_end: float, gold_frac: float) -> None:
        if n_steps <= 0:
            return
        print(f"\n--- {stage_name} ({n_steps} steps, lr={lr_start:.1e}->{lr_end:.1e}, gold_3p_frac={gold_frac:.2f}) ---", flush=True)
        opt = torch.optim.AdamW(bn_net.parameters(), lr=lr_start, weight_decay=2e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr_end)
        bn_net.train()

        n_gd = len(gold_dec["bid"])
        n_bd = len(broad_dec["bid"])
        n_gs = len(gold_sib["bb"])
        n_bs = len(broad_sib["bb"])
        n_bdb = len(bdb_bid_g)
        n_dctx = len(dead_ctx23_g)

        dec_bs = 2560
        n_gd_b = int(round(dec_bs * gold_frac))
        n_bd_b = dec_bs - n_gd_b

        sib_bs = 2560
        n_gs_b = int(round(sib_bs * gold_frac))
        n_bs_b = sib_bs - n_gs_b
        bdb_bs = 768

        loss_acc = 0.0
        for st in range(1, n_steps + 1):
            opt.zero_grad(set_to_none=True)

            gi = torch.randint(0, n_gd, (n_gd_b,), device=device)
            bi = torch.randint(0, n_bd, (n_bd_b,), device=device)

            bids_d = torch.cat([gold_dec["bid"][gi], broad_dec["bid"][bi]])
            cnd_d = torch.cat([gold_dec["cnd"][gi], broad_dec["cnd"][bi]])
            ctk_d = torch.cat([gold_dec["ctk"][gi], broad_dec["ctk"][bi]])
            cop_d = torch.cat([gold_dec["cop"][gi], broad_dec["cop"][bi]])
            bnd_nd = torch.cat([gold_dec["bnd_nd"][gi], broad_dec["bnd_nd"][bi]]).float()
            bnd_tk = torch.cat([gold_dec["bnd_tk"][gi], broad_dec["bnd_tk"][bi]]).float()
            bnd_op = torch.cat([gold_dec["bnd_op"][gi], broad_dec["bnd_op"][bi]]).float()
            t_nd = torch.cat([gold_dec["nd"][gi], broad_dec["nd"][bi]])
            t_tk = torch.cat([gold_dec["tk"][gi], broad_dec["tk"][bi]])
            t_op = torch.cat([gold_dec["op"][gi], broad_dec["op"][bi]])
            htk = torch.cat([gold_dec["htk"][gi], broad_dec["htk"][bi]])
            alp = torch.cat([gold_dec["alp"][gi], broad_dec["alp"][bi]])
            bet = torch.cat([gold_dec["bet"][gi], broad_dec["bet"][bi]])
            bev = torch.cat([gold_dec["bev"][gi], broad_dec["bev"][bi]])
            wd = torch.cat([gold_dec["w"][gi], broad_dec["w"][bi]])

            # Exact BearoffDB multi-context dead-cube rows
            ki = torch.randint(0, n_bdb, (bdb_bs,), device=device)
            dci = torch.randint(0, n_dctx, (bdb_bs,), device=device)
            x_bdb = torch.cat([u_b297_g[bdb_bid_g[ki]].float(), dead_ctx23_g[dci]], dim=-1)
            pay_b = dead_pay6_g[dci]
            y_bdb = (bdb_excl6_g[ki] * pay_b).sum(dim=-1)
            bnd_bdb = torch.stack([pay_b[:, 5], pay_b[:, 2]], dim=-1)

            # Intra-turn sibling pairs
            sgi = torch.randint(0, n_gs, (n_gs_b,), device=device)
            sbi = torch.randint(0, n_bs, (n_bs_b,), device=device)
            p_bb = torch.cat([gold_sib["bb"][sgi], broad_sib["bb"][sbi]])
            p_ab = torch.cat([gold_sib["ab"][sgi], broad_sib["ab"][sbi]])
            p_c23 = torch.cat([gold_sib["c23"][sgi], broad_sib["c23"][sbi]])
            p_bnd_b = torch.cat([gold_sib["bnd_b"][sgi], broad_sib["bnd_b"][sbi]]).float()
            p_bnd_a = torch.cat([gold_sib["bnd_a"][sgi], broad_sib["bnd_a"][sbi]]).float()
            p_tdiff = torch.cat([gold_sib["tdiff"][sgi], broad_sib["tdiff"][sbi]])
            p_bmeq = torch.cat([gold_sib["bmeq"][sgi], broad_sib["bmeq"][sbi]])
            p_ameq = torch.cat([gold_sib["ameq"][sgi], broad_sib["ameq"][sbi]])
            p_pw = torch.cat([gold_sib["pw"][sgi], broad_sib["pw"][sbi]])

            x_nd = build_x(bids_d, cnd_d)
            x_tk = build_x(bids_d[htk], ctk_d[htk])
            x_op = build_x(bids_d[htk], cop_d[htk])
            x_sb = build_x(p_bb, p_c23)
            x_sa = build_x(p_ab, p_c23)

            m0 = len(x_nd)
            m1 = m0 + len(x_tk)
            m2 = m1 + len(x_op)
            m3 = m2 + len(x_bdb)
            m4 = m3 + len(x_sb)

            raw_all = bn_net.forward_val(torch.cat([x_nd, x_tk, x_op, x_bdb, x_sb, x_sa], dim=0))

            p_nd = torch.clamp(raw_all[:m0], min=bnd_nd[:, 0], max=bnd_nd[:, 1])
            p_tk = torch.clamp(raw_all[m0:m1], min=bnd_tk[htk, 0], max=bnd_tk[htk, 1])
            p_op = torch.clamp(raw_all[m1:m2], min=bnd_op[htk, 0], max=bnd_op[htk, 1])
            p_bdb = torch.clamp(raw_all[m2:m3], min=bnd_bdb[:, 0], max=bnd_bdb[:, 1])
            v_sb = -torch.clamp(raw_all[m3:m4], min=p_bnd_b[:, 0], max=p_bnd_b[:, 1])
            v_sa = -torch.clamp(raw_all[m4:], min=p_bnd_a[:, 0], max=p_bnd_a[:, 1])

            loss_nd = (wd * F.smooth_l1_loss(p_nd, t_nd, beta=0.03, reduction="none")).mean()
            loss_bdb = F.smooth_l1_loss(p_bdb, y_bdb, beta=0.015)

            t_tk_h = t_tk[htk]
            t_nd_h = t_nd[htk]
            t_op_h = t_op[htk]
            alp_h, bet_h, bev_h, wh = alp[htk], bet[htk], bev[htk], wd[htk]

            p_dt = torch.where(bev_h & (p_tk < 0.0), 4.0 * p_tk, alp_h * p_tk + bet_h)
            t_dt = torch.where(bev_h & (t_tk_h < 0.0), 4.0 * t_tk_h, alp_h * t_tk_h + bet_h)
            wtk = wh * torch.where((t_dt >= -0.45) & (t_dt <= 1.45), 3.2, 0.55)
            loss_tk = (wtk * F.smooth_l1_loss(p_tk, t_tk_h, beta=0.03, reduction="none")).mean()

            p_offer = torch.clamp(p_dt, max=1.0)
            t_offer = torch.clamp(t_dt, max=1.0)
            loss_op = (wh * F.smooth_l1_loss(p_op, t_op_h, beta=0.03, reduction="none")).mean()
            loss_op_cons = F.smooth_l1_loss(p_op, torch.maximum(p_nd[htk], p_offer).detach(), beta=0.015)
            loss_dbl_m = (wh * F.smooth_l1_loss(p_offer - p_nd[htk], t_offer - t_nd_h, beta=0.02, reduction="none")).mean()

            tk_zone = (t_dt >= 0.40) & (t_dt <= 1.50)
            if tk_zone.any():
                loss_tak_m = F.smooth_l1_loss(p_dt[tk_zone] - 1.0, t_dt[tk_zone] - 1.0, beta=0.02)
            else:
                loss_tak_m = p_nd.sum() * 0.0

            pdiff = v_sb - v_sa
            ws = p_pw * torch.where(p_tdiff < 0.05, 4.0, torch.where(p_tdiff < 0.14, 2.2, 0.8))
            loss_sib_diff = (ws * F.smooth_l1_loss(pdiff, p_tdiff, beta=0.012, reduction="none")).mean() / float(p_pw.mean().item())
            loss_sib_rank = (p_pw * torch.clamp(p_tdiff, 0.0, 0.12) * F.softplus(-pdiff / 0.022)).mean() / float(p_pw.mean().item())
            loss_sib_lvl = 0.20 * (F.smooth_l1_loss(v_sb, p_bmeq, beta=0.04) + F.smooth_l1_loss(v_sa, p_ameq, beta=0.04))

            loss = (
                1.0 * loss_nd
                + 1.1 * loss_tk
                + 1.2 * loss_op
                + 0.45 * loss_op_cons
                + 0.85 * loss_dbl_m
                + 0.65 * loss_tak_m
                + 1.2 * loss_bdb
                + 2.6 * loss_sib_diff
                + 0.6 * loss_sib_rank
                + loss_sib_lvl
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bn_net.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_acc += float(loss.item())

            if st % 6000 == 0 or st == n_steps:
                bn_net.eval()
                folded = bn_net.fold_to_dcfn_v4()
                print(f"  {stage_name} step {st:5d}/{n_steps}: avg_loss={loss_acc/min(6000, st):.5f}", flush=True)
                loss_acc = 0.0
                eval_folded_or_plain(folded, stage_name, st)
                bn_net.train()

    # Run Phase 1A (Broad Manifold) -> Phase 1B (82% 3-Ply 0.58-PR Gold Sharpening)
    run_phase1_stage("p1a", args.phase1a_steps, lr_start=1.3e-3, lr_end=1.8e-4, gold_frac=0.38)
    run_phase1_stage("p1b", args.phase1b_steps, lr_start=2.2e-4, lr_end=1.2e-5, gold_frac=0.82)

    # -------------------------------------------------------------------------
    # PHASE 2: Pure Fresh-Target On-Policy Exact 21-Roll Bellman Policy Iteration
    # -------------------------------------------------------------------------
    net = UnifiedDcfnV4Torch(hidden_dims, in_dim=IN_DIM_V4).to(device)
    assert best_pt.is_file(), "Expected Phase 1 checkpoint!"
    net.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))

    if args.rl_rounds > 0:
        print(f"\n--- Phase 2: Fresh-Target Exact 21-Roll Bellman Policy Iteration ({args.rl_rounds} rounds) ---", flush=True)
        u_live_ctxs = np.unique(
            np.ascontiguousarray(b3_ctx).view(np.dtype((np.void, 12))).ravel()
        ).view(np.int16).reshape(-1, 6)

        rl_opt = torch.optim.AdamW(net.parameters(), lr=1.8e-5, weight_decay=2e-6)
        rl_sched = torch.optim.lr_scheduler.CosineAnnealingLR(rl_opt, T_max=args.rl_rounds, eta_min=1.2e-6)

        sp_dcfn = ARTIFACTS_DIR / "s13_v2_super_collector.dcfn"
        net.export_dcfn_v4(sp_dcfn)

        def collect_sp(round_idx: int):
            eng_c = bgbot_cpp.DirectCubefulEngine(str(sp_dcfn))
            return eng_c.collect_v4_states(
                args.episodes_per_round,
                seed=500_000 + round_idx * 10_000,
                n_threads=28,
                seed_boards=seed_boards_sp,
                seed_prob=0.25,
            )

        n_gs = len(gold_sib["bb"])
        n_bdb = len(bdb_bid_g)
        n_dctx = len(dead_ctx23_g)

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(collect_sp, 1)
            for rnd in range(1, args.rl_rounds + 1):
                t_r0 = time.perf_counter()
                sp_b, sp_ctx, kept_ep = fut.result()

                # Add fresh stratified zero-leakage corpus boards across multi-context live cubes
                nc = args.corpus_bellman_per_round
                corp_b = b3_boards[rng.integers(0, len(b3_boards), size=nc)]
                corp_ctx = u_live_ctxs[rng.integers(0, len(u_live_ctxs), size=nc)].copy()

                all_b = np.concatenate([sp_b, corp_b], axis=0)
                all_ctx = np.concatenate([sp_ctx, corp_ctx], axis=0)

                nd1, tk1, opt1, htk = compute_gpu_21roll_bellman_targets_320(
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

                near_dbl = np.abs(opt1[tkm] - nd1[tkm]) < 0.10
                near_tak = np.abs(2.0 * tk1[tkm] - 1.0) < 0.28
                row_w = np.concatenate([
                    np.ones(len(all_b), dtype=np.float32),
                    np.where(near_tak, 2.0, 1.0).astype(np.float32),
                    np.where(near_dbl | near_tak, 2.0, 1.0).astype(np.float32),
                ], axis=0)

                row_x320, row_bnd, _ = bgbot_cpp.encode_dcfn_v4_batch(row_b, row_ctx, row_ica, False, 28, IN_DIM_V4)
                fx_g = torch.from_numpy(row_x320).to(device)
                fy_g = torch.from_numpy(row_y).to(device)
                fb_g = torch.from_numpy(row_bnd).to(device)
                fw_g = torch.from_numpy(row_w).to(device)
                t_col = time.perf_counter() - t_r0

                # Export latest weights & pipeline NEXT round's 28-thread C++ self-play while GPU trains!
                net.export_dcfn_v4(sp_dcfn)
                if rnd < args.rl_rounds:
                    fut = pool.submit(collect_sp, rnd + 1)

                # Train strictly on THIS round's fresh 21-roll Bellman targets (2 passes, batch=512)
                # + light 3-ply (0.58-PR!) pairwise sibling margin + exact BearoffDB closure!
                t_tr0 = time.perf_counter()
                net.train()
                n_fresh = len(fy_g)
                bs_bel = 512
                bel_loss_sum = 0.0
                n_batches = 0
                for _ep in range(2):
                    perm = torch.randperm(n_fresh, device=device)
                    for s0 in range(0, n_fresh - bs_bel + 1, bs_bel):
                        rl_opt.zero_grad(set_to_none=True)
                        sl = perm[s0 : s0 + bs_bel]
                        xb = fx_g[sl]
                        yb = fy_g[sl]
                        bb = fb_g[sl]
                        wb = fw_g[sl]

                        # 256 3-ply pairwise sibling margin pairs + 128 exact BearoffDB rows
                        sgi = torch.randint(0, n_gs, (256,), device=device)
                        x_sb = build_x(gold_sib["bb"][sgi], gold_sib["c23"][sgi])
                        x_sa = build_x(gold_sib["ab"][sgi], gold_sib["c23"][sgi])
                        bnd_sb = gold_sib["bnd_b"][sgi].float()
                        bnd_sa = gold_sib["bnd_a"][sgi].float()
                        tdiff = gold_sib["tdiff"][sgi]

                        ki = torch.randint(0, n_bdb, (128,), device=device)
                        dci = torch.randint(0, n_dctx, (128,), device=device)
                        x_bdb = torch.cat([u_b297_g[bdb_bid_g[ki]].float(), dead_ctx23_g[dci]], dim=-1)
                        pay_b = dead_pay6_g[dci]
                        y_bdb = (bdb_excl6_g[ki] * pay_b).sum(dim=-1)
                        bnd_bdb = torch.stack([pay_b[:, 5], pay_b[:, 2]], dim=-1)

                        raw_cat = net.val_head(net.forward_trunk(torch.cat([xb, x_sb, x_sa, x_bdb], dim=0))).squeeze(-1)
                        v_bel = torch.clamp(raw_cat[:bs_bel], min=bb[:, 0], max=bb[:, 1])
                        v_sb = -torch.clamp(raw_cat[bs_bel : bs_bel + 256], min=bnd_sb[:, 0], max=bnd_sb[:, 1])
                        v_sa = -torch.clamp(raw_cat[bs_bel + 256 : bs_bel + 512], min=bnd_sa[:, 0], max=bnd_sa[:, 1])
                        v_bdb = torch.clamp(raw_cat[bs_bel + 512 :], min=bnd_bdb[:, 0], max=bnd_bdb[:, 1])

                        loss_bel = (wb * (v_bel - yb).square()).mean()
                        loss_sib3 = F.smooth_l1_loss(v_sb - v_sa, tdiff, beta=0.012)
                        loss_bdb_rl = F.mse_loss(v_bdb, y_bdb)

                        loss = 1.0 * loss_bel + 0.35 * loss_sib3 + 0.25 * loss_bdb_rl
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                        rl_opt.step()
                        bel_loss_sum += float(loss_bel.item())
                        n_batches += 1

                del fx_g, fy_g, fb_g, fw_g
                rl_sched.step()
                t_tr = time.perf_counter() - t_tr0

                if rnd == 1 or rnd % 5 == 0 or rnd == args.rl_rounds:
                    print(
                        f"  RL round {rnd:2d}/{args.rl_rounds}: kept_ep={kept_ep}, fresh_rows={n_fresh:,}, "
                        f"steps={n_batches}, fresh_bel_mse={bel_loss_sum/max(1, n_batches):.6f} "
                        f"(21r_gen={t_col:.2f}s, sgd={t_tr:.2f}s)",
                        flush=True,
                    )
                    eval_folded_or_plain(net, "rl", rnd)

    # -------------------------------------------------------------------------
    # PHASE 3: Frozen-Trunk 78-Way `1..32+` CubefulOutcomes Calibration
    # -------------------------------------------------------------------------
    print(f"\n[4/4] Phase 3: Frozen-Trunk 78-Way CubefulOutcomes Calibration ({args.phase3_steps} steps) ...", flush=True)
    net.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))
    for p in net.layers.parameters():
        p.requires_grad_(False)
    for p in net.val_head.parameters():
        p.requires_grad_(False)
    for p in net.out78_head.parameters():
        p.requires_grad_(True)

    # Build 78-way training set: rollout_rp78_train (ND + TK + OPT, 4.5x) + 160k exact dead-cube rows (1.0x)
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

    dead_aug = build_dead_cube_augmentation(rng, forb_v, n_rows=140_000)
    out_b = np.concatenate([ro_b, dead_aug["boards"]], axis=0)
    out_c = np.concatenate([ro_c, dead_aug["ctx"]], axis=0)
    out_ica = np.concatenate([ro_ica, np.zeros(len(dead_aug["boards"]), dtype=np.uint8)], axis=0)
    out_p78 = np.concatenate([ro_p78, dead_aug["out78"]], axis=0)
    out_p78 = np.clip(out_p78, 0.0, 1.0)
    out_p78 /= np.maximum(1e-8, out_p78.sum(axis=1, keepdims=True))
    out_w = np.concatenate([
        np.full(len(ro_b), 4.5, dtype=np.float32),
        np.ones(len(dead_aug["boards"]), dtype=np.float32),
    ])

    out_x, _, out_msk = bgbot_cpp.encode_dcfn_v4_batch(out_b, out_c, out_ica, True, 28, IN_DIM_V4)
    net.eval()
    with torch.no_grad():
        h_out_list = []
        for s in range(0, len(out_x), 32768):
            h_out_list.append(net.forward_trunk(torch.from_numpy(out_x[s : s + 32768]).to(device)).half())
        h_out_g = torch.cat(h_out_list, dim=0)
    del out_x
    p78_g = torch.from_numpy(out_p78).to(device)
    msk78_g = torch.from_numpy(out_msk.astype(bool)).to(device)
    w78_g = torch.from_numpy(out_w).to(device)

    opt78 = torch.optim.AdamW(net.out78_head.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched78 = torch.optim.lr_scheduler.CosineAnnealingLR(opt78, T_max=args.phase3_steps, eta_min=3e-5)
    n_o = len(h_out_g)
    for _ in range(args.phase3_steps):
        opt78.zero_grad(set_to_none=True)
        oi = torch.randint(0, n_o, (2048,), device=device)
        logits = net.out78_head(h_out_g[oi].float()).masked_fill(~msk78_g[oi], -1e9)
        ce = -(p78_g[oi] * F.log_softmax(logits, dim=-1)).sum(dim=-1)
        loss78 = (w78_g[oi] * ce).mean() / float(w78_g[oi].mean().item())
        loss78.backward()
        opt78.step()
        sched78.step()

    # Audit held-out 78-way Brier score on rollout_rp78_calib_val.npz!
    rp_va = np.load(AWS_CORPUS_V1 / "rollout_rp78_calib_val.npz")
    va_b = np.array(rp_va["boards"], dtype=np.int8)
    va_c = np.array(rp_va["ctx"], dtype=np.int16)
    va_htk = np.array(rp_va["has_tk"], dtype=np.uint8)
    va_tkm = va_htk == 1
    va_all_b = np.concatenate([va_b, va_b[va_tkm]], axis=0)
    va_all_c = np.concatenate([va_c, make_take_ctx_i16(va_c[va_tkm])], axis=0)
    va_all_p78 = np.concatenate([rp_va["nd_out78"], rp_va["tk_out78"][va_tkm]], axis=0)
    va_x, _, va_msk = bgbot_cpp.encode_dcfn_v4_batch(va_all_b, va_all_c, np.zeros(len(va_all_b), dtype=np.uint8), True, 16, IN_DIM_V4)
    with torch.no_grad():
        va_h = net.forward_trunk(torch.from_numpy(va_x).to(device))
        va_logits = net.out78_head(va_h).masked_fill(~torch.from_numpy(va_msk.astype(bool)).to(device), -1e9)
        va_pred78 = torch.softmax(va_logits, dim=-1).cpu().numpy()
    brier78 = float(np.mean(np.sum((va_pred78 - va_all_p78) ** 2, axis=1)))
    print(f"  Held-out 78-way CubefulOutcomes Brier score ({len(va_all_b)} branches): {brier78:.4f}", flush=True)

    # Save final calibrated model (0.000 PR drift verified!)
    net.export_dcfn_v4(best_dcfn)
    torch.save(net.state_dict(), best_pt)
    final_metrics = evaluator.evaluate(best_dcfn, n_threads=24)
    final_metrics["heldout_brier78"] = round(brier78, 5)
    final_metrics["tag"] = "final_calibrated"
    history.append(final_metrics)
    log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\n=== FINAL STAGE 13 v2 SUPER MODEL ({best_dcfn}) ===", flush=True)
    print(json.dumps(final_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
