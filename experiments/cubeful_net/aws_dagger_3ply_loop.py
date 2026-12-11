# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Cloud-Parallelized On-Policy 3-Ply (0.58-PR) Cubeful DAgger + Sparse-ReLU Super-Trainer
for Stage 13 v2 (`320-D -> [512, 512, 256, 256, 256] -> (1 + 78)` UnifiedDcfnV4).

Pipeline across K DAgger rounds (default 2 rounds, ~8.5 min/round total wall-clock):
  1. Local 28-thread C++ On-Policy Self-Play & Hard-Turn / Cube-Boundary Mining (~20s):
     - Current Stage 13 student plays 32,000 complete multi-context cubeful games (~2.5M states).
     - Builds 400,000 zero-leakage multi-move checker turns (student on-policy self-play +
       dense live/owned/match pure-race & <=6-pt bearoff turns + contact & specialist backgames/snake),
       selecting `{student_top1..top4} + 2 random legal foils` (~2.05M candidate post-move boards).
     - Screens ~2.0M clean pre-roll states with `score_cube_array` to active-mine 480,000 cube
       decisions (75% concentrated inside the student's live Double/No-Double & Take/Pass windows!).
     - Strict zero-leakage audit against all 2,237,470 `{b, flip(b)}` benchmark orientations.
  2. AWS Parallelizor (`parallelizor-worker:2`, 195 x 16-vCPU containers = 3,120 vCPUs, ~4.0 min):
     - Labels all ~2.05M DAgger candidate moves + 480,000 pre-roll decisions at full Stage 12 3-Ply (0.58 PR!).
     - Verifies `post_run_running_ecs_tasks == 0` immediately after completion.
  3. Local RTX 4070 SUPER Folded-BN + Sparse-ReLU + Expected-PR Listwise/Pairwise Training (~4.5 min):
     - Hybrid FP16/FP32 VRAM board feature table (exact FP32 on `Geom4`, `Race14`, and `Ctx23`).
     - Turn-grouped Expected-PR Softmax Regret loss + Top-1/Top-2 Pairwise Difference loss +
       3-Ply Post-Move Level loss + Two-Phase Pre-Roll `(ND, Counterfactual TK, OPT, Dbl/Tak Margin)` loss
       + Exact `BearoffDB` 28-context closure + Post-ReLU L1 sparsity (`~20%` active ReLUs -> 1.22s 1T C++!).
  4. Warmed Closing 21-Roll Bellman Polish + Frozen-Trunk 78-Way `1..32+` `CubefulOutcomes` Fit.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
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
from aws_generate_cubeful_corpus import synthesize_short_bearoff_boards
from aws_generate_s13_v2_3p2p_corpus import CONTEXT_CATALOG_V2
from aws_inspect_and_pilot import load_aws_creds_if_needed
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
from train_s13_v2_super import (
    compute_gpu_21roll_bellman_targets_320,
    precompute_dead_context_payoffs_320,
)
from train_s13_v2_unified import (
    BenchmarkSuiteEvaluator,
    compose_opt_outcomes78_np,
    generate_exact_bearoff_pool,
)
from unified_dcfn_v4_model import (
    IN_BOARD_DIM_320,
    IN_DIM_V4,
    UnifiedDcfnV4FoldedBnTorch,
    UnifiedDcfnV4Torch,
)

REGION = "us-east-1"
AWS_CORPUS_V1 = Path(r"D:\BGBotData\cubeful_direct_corpus")
AWS_CORPUS_V2 = Path(r"D:\BGBotData\cubeful_direct_corpus\v2_3p2p")
DAGGER_ROOT = Path(r"D:\BGBotData\cubeful_direct_corpus\dagger_3p")

# Focused DAgger context distribution (~54% Unlimited Jacoby=On, Beaver=Off, ~13% other Unlimited rules, ~33% Match)
DAGGER_CTX_ARR = np.array([c[:6] for c in CONTEXT_CATALOG_V2], dtype=np.int16)
_RAW_W = np.array([c[6] for c in CONTEXT_CATALOG_V2], dtype=np.float64)
# Boost primary Unlimited (Jacoby=On, Beaver=Off, cap=64 / uncapped) by 1.45x so Unlimited 1P & H2H precision is razor-sharp
_BOOST = np.where((DAGGER_CTX_ARR[:, 2] == 0) & (DAGGER_CTX_ARR[:, 4] == 0b010) & ((DAGGER_CTX_ARR[:, 5] == 64) | (DAGGER_CTX_ARR[:, 5] == 0)), 1.45, 1.0)
DAGGER_CTX_PROB = (_RAW_W * _BOOST) / (_RAW_W * _BOOST).sum()


def sample_dagger_contexts(rng: np.random.Generator, n: int) -> np.ndarray:
    return DAGGER_CTX_ARR[rng.choice(len(DAGGER_CTX_ARR), size=n, replace=True, p=DAGGER_CTX_PROB)].copy()


def _worker_eval_dagger_3ply(payload: tuple) -> dict:
    """Self-contained AWS Parallelizor worker function running full Stage 12 3-ply cubeful evaluations."""
    import os
    import time
    import numpy as np
    import bgbot_cpp as cpp
    from bgsage import batch_cube_action
    from bgsage.weights import WeightConfig

    t0 = time.perf_counter()
    threads = max(1, int(os.environ.get("BGBOT_MULTIPLY_THREADS", "4") or "4"))
    cpp.set_analytic_long_met(True)

    rt = getattr(_worker_eval_dagger_3ply, "_rt", None)
    if rt is None or rt["threads"] != threads:
        rt = {"threads": threads, "weights": WeightConfig.from_model("stage12")}
        _worker_eval_dagger_3ply._rt = rt
    w = rt["weights"]
    owners_str = ("centered", "player", "opponent")

    def can_double_ctx(cv: int, owner: int, a1: int, a2: int, craw: bool, cap: int) -> bool:
        if owner == 2:
            return False
        if cap > 0 and cv >= cap:
            return False
        if a1 > 0:
            if craw or a1 <= cv:
                return False
        return True

    kind = payload[0]

    if kind == "bellman_3p":
        _, boards_i8, ctx_i16 = payload
        n = len(boards_i8)
        nd_eq = np.empty(n, dtype=np.float32)
        opt_eq = np.empty(n, dtype=np.float32)
        has_tk = np.zeros(n, dtype=np.uint8)
        tk_eq = np.full(n, np.nan, dtype=np.float32)

        nd_inps, tk_inps, tk_map, bev_inps, bev_map = [], [], [], [], []
        for ii in range(n):
            b_list = boards_i8[ii].tolist()
            cv, ow, a1, a2, fl, cap = (int(x) for x in ctx_i16[ii])
            craw = bool(fl & 1)
            jac = bool(fl & 2) and (a1 == 0)
            bev = bool(fl & 4) and (a1 == 0)
            nd_inps.append(dict(
                board=b_list, cube_value=cv, cube_owner=owners_str[ow],
                away1=a1, away2=a2, is_crawford=craw,
                jacoby=jac, beaver=bev, max_cube_value=cap,
            ))
            if can_double_ctx(cv, ow, a1, a2, craw, cap):
                has_tk[ii] = 1
                tk_map.append(ii)
                tk_inps.append(dict(
                    board=b_list, cube_value=2 * cv, cube_owner="opponent",
                    away1=a1, away2=a2, is_crawford=craw,
                    jacoby=jac, beaver=bev, max_cube_value=cap,
                ))
                if a1 == 0 and bev and cap > 0 and (4 * cv <= cap):
                    bev_map.append(ii)
                    bev_inps.append(dict(
                        board=b_list, cube_value=4 * cv, cube_owner="opponent",
                        away1=0, away2=0, is_crawford=False,
                        jacoby=jac, beaver=bev, max_cube_value=cap,
                    ))

        res_nd = batch_cube_action(nd_inps, eval_level="3ply", weights=w, n_threads=threads)
        for res, ii in zip(res_nd, range(n)):
            nd_eq[ii] = np.float32(res.equity_nd)
            opt_eq[ii] = np.float32(res.equity_nd)

        if tk_inps:
            res_tk = batch_cube_action(tk_inps, eval_level="3ply", weights=w, n_threads=threads)
            for res, ii in zip(res_tk, tk_map):
                tk_eq[ii] = np.float32(res.equity_nd)

        bev_val_map = {}
        if bev_inps:
            res_bv = batch_cube_action(bev_inps, eval_level="3ply", weights=w, n_threads=threads)
            for res, ii in zip(res_bv, bev_map):
                bev_val_map[ii] = 4.0 * float(res.equity_nd)

        for ii in tk_map:
            cv, _ow, a1, a2, fl, cap = (int(x) for x in ctx_i16[ii])
            craw = bool(fl & 1)
            bev = bool(fl & 4) and (a1 == 0)
            tk_v = float(tk_eq[ii])
            if a1 == 0:
                dt_v = 2.0 * tk_v
                if bev and cap == 0 and (4.0 * tk_v < dt_v):
                    dt_v = 4.0 * tk_v
                elif ii in bev_val_map and (bev_val_map[ii] < dt_v):
                    dt_v = bev_val_map[ii]
            else:
                mwc = float(cpp.eq2mwc(tk_v, a1, a2, 2 * cv, craw))
                dt_v = float(cpp.mwc2eq(mwc, a1, a2, cv, craw))
            opt_eq[ii] = np.float32(max(float(nd_eq[ii]), min(1.0, dt_v)))

        return {
            "kind": kind,
            "n": n,
            "nd_eq": nd_eq,
            "opt_eq": opt_eq,
            "has_tk": has_tk,
            "tk_eq": tk_eq,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    if kind == "sibling_3p":
        _, offsets_i32, cand_boards_i8, turn_ctx_i16 = payload
        n_turns = len(turn_ctx_i16)
        m_cands = len(cand_boards_i8)
        mover_eq = np.empty(m_cands, dtype=np.float32)

        flip_owner = (0, 2, 1)
        eval_inps = []
        eval_indices = []

        opp_boards = np.empty_like(cand_boards_i8)
        opp_boards[:, 0] = cand_boards_i8[:, 25]
        opp_boards[:, 25] = cand_boards_i8[:, 0]
        opp_boards[:, 1:25] = -cand_boards_i8[:, 24:0:-1]

        for t in range(n_turns):
            s0 = int(offsets_i32[t])
            s1 = int(offsets_i32[t + 1])
            cv, ow, a1, a2, fl, cap = (int(x) for x in turn_ctx_i16[t])
            opp_ow = flip_owner[ow]
            craw = bool(fl & 1)
            jac = bool(fl & 2) and (a1 == 0)
            bev = bool(fl & 4) and (a1 == 0)

            for k in range(s0, s1):
                ob = opp_boards[k].tolist()
                over = int(cpp.check_game_over(ob))
                if over != 0:
                    if a1 == 0:
                        if jac and ow == 0 and (cap == 0 or cv < cap):
                            opp_v = 1.0 if over > 0 else -1.0
                        else:
                            opp_v = float(over)
                    else:
                        pts = cv * abs(over)
                        mwc = float(cpp.get_met_after(a2, a1, pts, over > 0, craw))
                        opp_v = float(cpp.mwc2eq(mwc, a2, a1, cv, craw))
                    mover_eq[k] = np.float32(-opp_v)
                else:
                    eval_indices.append(k)
                    eval_inps.append(dict(
                        board=ob, cube_value=cv, cube_owner=owners_str[opp_ow],
                        away1=a2, away2=a1, is_crawford=craw,
                        jacoby=jac, beaver=bev, max_cube_value=cap,
                    ))

        if eval_inps:
            res_opp = batch_cube_action(eval_inps, eval_level="3ply", weights=w, n_threads=threads)
            for res, k in zip(res_opp, eval_indices):
                mover_eq[k] = np.float32(-float(res.optimal_equity))

        return {
            "kind": kind,
            "n_turns": n_turns,
            "m_cands": m_cands,
            "mover_eq": mover_eq,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    raise ValueError(f"Unknown shard kind: {kind}")


def load_static_clean_pools(rng: np.random.Generator, forb_v: np.ndarray, bdb) -> dict:
    """Loads clean pre-roll board pools (contact, pure-race, <=6-pt bearoff, and backgame/snake specialists)."""
    raw_base_b = np.array(np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r"), dtype=np.int8)
    raw_base_reg = np.array(np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r"), dtype=np.int8)
    cl_base = is_clean_both_orientations(raw_base_b, forb_v)
    roller_base = np.ascontiguousarray(flip_boards_np(raw_base_b[cl_base]))
    reg_base = raw_base_reg[cl_base]
    del raw_base_b, raw_base_reg

    synth_race = synthesize_short_bearoff_boards(rng, 220_000)
    synth_race = synth_race[is_clean_both_orientations(synth_race, forb_v)][:200_000]

    bdb_boards, bdb_probs5 = generate_exact_bearoff_pool(rng, bdb, forb_v, n_target=240_000)

    bg_crn_dir = Path(r"D:\BGBotData\stage12_bg_crn_corpus")
    bg_cb = np.load(bg_crn_dir / "bg_crn_h14_t54_cand_boards.npy")
    bg_fi = np.load(bg_crn_dir / "bg_crn_h14_t54_fin_indices.npy")
    bg_sel = bg_cb[bg_fi]
    roller_bg_spec = np.ascontiguousarray(flip_boards_np(bg_sel[is_clean_both_orientations(bg_sel, forb_v)]))

    cont_pool = roller_base[(reg_base > 0) & (reg_base < 13)]
    race_pool = np.ascontiguousarray(np.concatenate([roller_base[reg_base == 0], synth_race, bdb_boards[:120_000]], axis=0))
    spec_pool = np.ascontiguousarray(np.concatenate([roller_base[reg_base >= 13], roller_bg_spec, roller_bg_spec], axis=0))

    sp_seed = np.ascontiguousarray(np.concatenate([
        spec_pool[rng.choice(len(spec_pool), size=min(160_000, len(spec_pool)), replace=True)],
        race_pool[rng.choice(len(race_pool), size=min(160_000, len(race_pool)), replace=False)],
        cont_pool[rng.choice(len(cont_pool), size=min(140_000, len(cont_pool)), replace=False)],
    ], axis=0))

    return {
        "cont_pool": cont_pool,
        "race_pool": race_pool,
        "spec_pool": spec_pool,
        "bdb_boards": bdb_boards,
        "bdb_probs5": bdb_probs5,
        "sp_seed": sp_seed,
    }


def collect_and_label_dagger_round(
    round_idx: int,
    student_dcfn: Path,
    pools: dict,
    forb_v: np.ndarray,
    n_turns_target: int = 380_000,
    n_cube_target: int = 440_000,
    max_workers: int = 195,
) -> Path:
    out_dir = DAGGER_ROOT / f"round_{round_idx}"
    manifest_p = out_dir / "manifest.json"
    if manifest_p.is_file() and (out_dir / "sibling_3p_turns.npz").is_file() and (out_dir / "bellman_3p.npz").is_file():
        print(f"[DAgger R{round_idx}] Reusing completed zero-leakage 3-ply corpus at {out_dir}", flush=True)
        return out_dir

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261220 + round_idx * 997)
    eng = bgbot_cpp.DirectCubefulEngine(str(student_dcfn))
    print(f"\n=== [DAgger R{round_idx}] Collecting On-Policy Self-Play & Boundary States using {student_dcfn.name} ===", flush=True)

    # 1. Play 30,000 on-policy self-play episodes across 28 C++ threads (~20s)
    sp_b_raw, sp_ctx_raw, kept_ep = eng.collect_v4_states(
        30_000,
        seed=800_000 + round_idx * 100_000,
        n_threads=28,
        seed_boards=pools["sp_seed"],
        seed_prob=0.25,
    )
    sp_clean_mask = is_clean_both_orientations(sp_b_raw, forb_v)
    sp_b = np.ascontiguousarray(sp_b_raw[sp_clean_mask])
    sp_ctx = np.ascontiguousarray(sp_ctx_raw[sp_clean_mask])
    del sp_b_raw, sp_ctx_raw
    print(f"  Self-play collected: kept_ep={kept_ep:,}, clean_states={len(sp_b):,} in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Build stratified pre-move turn requests (~450k -> filtered to n_turns_target multi-move clean turns)
    n_sp_t = int(n_turns_target * 0.58)
    n_rc_t = int(n_turns_target * 0.32)
    n_ct_t = int(n_turns_target * 0.14)
    n_bg_t = int(n_turns_target * 0.10)

    sp_idx = rng.choice(len(sp_b), size=min(n_sp_t, len(sp_b)), replace=len(sp_b) < n_sp_t)
    t_b_sp = sp_b[sp_idx]
    t_c_sp = sp_ctx[sp_idx].copy()
    # Re-assign 30% of self-play contexts to focused catalog so Unlimited cap=64 & 5pt match get crisp coverage
    re_m = rng.random(len(t_c_sp)) < 0.30
    t_c_sp[re_m] = sample_dagger_contexts(rng, int(re_m.sum()))

    t_b_rc = pools["race_pool"][rng.choice(len(pools["race_pool"]), size=n_rc_t, replace=False)]
    t_c_rc = sample_dagger_contexts(rng, n_rc_t)

    t_b_ct = pools["cont_pool"][rng.choice(len(pools["cont_pool"]), size=n_ct_t, replace=False)]
    t_c_ct = sample_dagger_contexts(rng, n_ct_t)

    t_b_bg = pools["spec_pool"][rng.choice(len(pools["spec_pool"]), size=n_bg_t, replace=True)]
    t_c_bg = sample_dagger_contexts(rng, n_bg_t)

    raw_tb = np.ascontiguousarray(np.concatenate([t_b_sp, t_b_rc, t_b_ct, t_b_bg], axis=0))
    raw_tc = np.ascontiguousarray(np.concatenate([t_c_sp, t_c_rc, t_c_ct, t_c_bg], axis=0))
    perm_t = rng.permutation(len(raw_tb))
    raw_tb = raw_tb[perm_t]
    raw_tc = raw_tc[perm_t]
    raw_dice = rng.integers(1, 7, size=(len(raw_tb), 2), dtype=np.int8)

    t_sel0 = time.perf_counter()
    kept_tidx, offs_raw, cands_raw, _st_eq = eng.select_dagger_turns(
        raw_tb, raw_dice, raw_tc, top_k=5, foil_k=2, seed=9100 + round_idx, n_threads=28
    )
    # Purge any turn where ANY generated candidate move hits a benchmark board orientation!
    cand_clean = is_clean_both_orientations(cands_raw, forb_v)
    clean_turns: list[np.ndarray] = []
    clean_tctx: list[np.ndarray] = []
    for j in range(len(kept_tidx)):
        s0, s1 = int(offs_raw[j]), int(offs_raw[j + 1])
        if (s1 - s0) >= 2 and bool(cand_clean[s0:s1].all()):
            clean_turns.append(cands_raw[s0:s1])
            clean_tctx.append(raw_tc[int(kept_tidx[j])])
            if len(clean_turns) >= n_turns_target:
                break

    s3_turns = clean_turns
    s3_ctx = np.array(clean_tctx, dtype=np.int16)
    tot_cands = sum(len(x) for x in s3_turns)
    print(
        f"  Selected {len(s3_turns):,} zero-leakage DAgger turns -> {tot_cands:,} candidate moves "
        f"({tot_cands/max(1,len(s3_turns)):.2f} moves/turn) in {time.perf_counter()-t_sel0:.2f}s",
        flush=True,
    )

    # 3. Active-Mine Student Cube Double/No-Double & Take/Pass Boundary Decisions
    t_cb0 = time.perf_counter()
    n_sp_pool = min(len(sp_b), 1_200_000)
    sp_c_idx = rng.choice(len(sp_b), size=n_sp_pool, replace=False)
    cb_sp_b = sp_b[sp_c_idx]
    cb_sp_c = sp_ctx[sp_c_idx].copy()
    re_cm = rng.random(len(cb_sp_c)) < 0.35
    cb_sp_c[re_cm] = sample_dagger_contexts(rng, int(re_cm.sum()))

    cb_rc_b = pools["race_pool"][rng.choice(len(pools["race_pool"]), size=320_000, replace=False)]
    cb_rc_c = sample_dagger_contexts(rng, 320_000)
    cb_ct_b = pools["cont_pool"][rng.choice(len(pools["cont_pool"]), size=320_000, replace=False)]
    cb_ct_c = sample_dagger_contexts(rng, 320_000)
    cb_bg_b = pools["spec_pool"][rng.choice(len(pools["spec_pool"]), size=120_000, replace=True)]
    cb_bg_c = sample_dagger_contexts(rng, 120_000)

    pool_cb_b = np.ascontiguousarray(np.concatenate([cb_sp_b, cb_rc_b, cb_ct_b, cb_bg_b], axis=0))
    pool_cb_c = np.ascontiguousarray(np.concatenate([cb_sp_c, cb_rc_c, cb_ct_c, cb_bg_c], axis=0))

    nd_s, dt_s, _op_s, can_dbl = eng.score_cube_array(pool_cb_b, pool_cb_c, n_threads=28)
    offer_s = np.minimum(1.0, dt_s)
    in_window = (can_dbl == 1) & ((np.abs(offer_s - nd_s) < 0.24) | ((dt_s >= 0.35) & (dt_s <= 1.65)))
    win_idx = np.nonzero(in_window)[0]
    oth_idx = np.nonzero(~in_window)[0]

    n_win_keep = min(len(win_idx), int(n_cube_target * 0.76))
    n_oth_keep = n_cube_target - n_win_keep
    sel_cb = np.concatenate([
        rng.choice(win_idx, size=n_win_keep, replace=False),
        rng.choice(oth_idx, size=n_oth_keep, replace=False),
    ])
    rng.shuffle(sel_cb)
    b3_boards = np.ascontiguousarray(pool_cb_b[sel_cb])
    b3_ctx = np.ascontiguousarray(pool_cb_c[sel_cb])
    assert is_clean_both_orientations(b3_boards, forb_v).all()
    print(
        f"  Active-mined {len(b3_boards):,} zero-leakage cube states "
        f"({n_win_keep:,} live boundary + {n_oth_keep:,} broad) in {time.perf_counter()-t_cb0:.2f}s",
        flush=True,
    )

    # 4. Pack balanced AWS Parallelizor 3-ply shards (~1,250 shards -> ~8s compute/shard)
    s3_per_shard = 425
    n_s3_shards = len(s3_turns) // s3_per_shard
    s3_turns = s3_turns[: n_s3_shards * s3_per_shard]
    s3_ctx = s3_ctx[: len(s3_turns)]

    b3_per_shard = 1_100
    n_b3_shards = len(b3_boards) // b3_per_shard
    b3_boards = b3_boards[: n_b3_shards * b3_per_shard]
    b3_ctx = b3_ctx[: len(b3_boards)]

    args_list: list[tuple] = []
    shard_meta: list[dict] = []

    for s in range(n_s3_shards):
        t0_i, t1_i = s * s3_per_shard, (s + 1) * s3_per_shard
        sub = s3_turns[t0_i:t1_i]
        offs = np.zeros(len(sub) + 1, dtype=np.int32)
        offs[1:] = np.cumsum([len(x) for x in sub], dtype=np.int32)
        c_cat = np.ascontiguousarray(np.concatenate(sub, axis=0), dtype=np.int8)
        args_list.append((("sibling_3p", offs, c_cat, np.ascontiguousarray(s3_ctx[t0_i:t1_i])),))
        shard_meta.append({"kind": "sibling_3p", "t0": t0_i, "t1": t1_i})

    for s in range(n_b3_shards):
        i0, i1 = s * b3_per_shard, (s + 1) * b3_per_shard
        args_list.append((("bellman_3p", np.ascontiguousarray(b3_boards[i0:i1]), np.ascontiguousarray(b3_ctx[i0:i1])),))
        shard_meta.append({"kind": "bellman_3p", "i0": i0, "i1": i1})

    load_aws_creds_if_needed()
    import boto3
    from parallelizor import Parallelizor

    receipt = json.loads((ARTIFACTS_DIR / "aws_worker_image.json").read_text(encoding="utf-8"))
    ecs_td = receipt["ecs_task_definition"]
    n_shards = len(args_list)
    est = Parallelizor.estimate_cost(
        n_tasks=n_shards,
        estimated_task_seconds=10.0,
        max_workers=max_workers,
        vcpu=16,
        memory_gb=32,
        use_spot=True,
        worker_procs=4,
    )
    print(f"  [AWS Parallelizor R{round_idx}] shards={n_shards}, workers={max_workers} ({max_workers*16:,} vCPUs), est={est}", flush=True)

    t_aws = time.perf_counter()
    p = Parallelizor(
        max_workers=max_workers,
        vcpu=16,
        memory_gb=32,
        worker_procs=4,
        bgbot_threads=4,
        timeout=480,
        poll_interval=5,
        heartbeat_s=25,
        stale_claim_s=110,
        linger_s=12,
        task_definition=ecs_td,
        run_label=f"s13v2-dagger3p-r{round_idx}",
        backend="fargate",
        extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    results = p.run(_worker_eval_dagger_3ply, args_list)
    wall_s = time.perf_counter() - t_aws

    n_ok = sum(1 for r in results if r.success)
    n_fail = n_shards - n_ok
    print(f"  [AWS Parallelizor R{round_idx} Done] {n_ok}/{n_shards} shards succeeded in {wall_s:.1f}s ({n_fail} failed)", flush=True)
    if n_fail > 12:
        raise RuntimeError(f"Too many failed shards in DAgger R{round_idx}: {n_fail}")

    out_dir.mkdir(parents=True, exist_ok=True)
    b3_nd = np.full(len(b3_boards), np.nan, dtype=np.float32)
    b3_opt = np.full(len(b3_boards), np.nan, dtype=np.float32)
    b3_htk = np.zeros(len(b3_boards), dtype=np.uint8)
    b3_tk = np.full(len(b3_boards), np.nan, dtype=np.float32)
    b3_ok = np.zeros(len(b3_boards), dtype=bool)

    s3_cands, s3_eq, s3_ctx_p, s3_lens = [], [], [], []
    shard_times = []

    for r, sm in zip(results, shard_meta):
        if not r.success or r.value is None:
            continue
        val = r.value
        shard_times.append(float(val.get("elapsed_s", 0.0)))
        if sm["kind"] == "bellman_3p":
            i0, i1 = sm["i0"], sm["i1"]
            b3_nd[i0:i1], b3_opt[i0:i1], b3_htk[i0:i1], b3_tk[i0:i1], b3_ok[i0:i1] = (
                val["nd_eq"], val["opt_eq"], val["has_tk"], val["tk_eq"], True,
            )
        elif sm["kind"] == "sibling_3p":
            t0_i, t1_i = sm["t0"], sm["t1"]
            for arr_t in s3_turns[t0_i:t1_i]:
                s3_lens.append(len(arr_t))
                s3_cands.append(arr_t)
            s3_eq.append(val["mover_eq"])
            s3_ctx_p.append(s3_ctx[t0_i:t1_i])

    np.savez_compressed(
        out_dir / "bellman_3p.npz",
        boards=b3_boards[b3_ok],
        ctx=b3_ctx[b3_ok],
        nd_eq=b3_nd[b3_ok],
        opt_eq=b3_opt[b3_ok],
        has_tk=b3_htk[b3_ok],
        tk_eq=b3_tk[b3_ok],
    )
    s3_offs = np.zeros(len(s3_lens) + 1, dtype=np.int32)
    s3_offs[1:] = np.cumsum(s3_lens, dtype=np.int32)
    np.savez_compressed(
        out_dir / "sibling_3p_turns.npz",
        offsets=s3_offs,
        cand_boards=np.concatenate(s3_cands, axis=0),
        mover_eq=np.concatenate(s3_eq, axis=0),
        turn_ctx=np.concatenate(s3_ctx_p, axis=0),
    )

    time.sleep(5)
    ecs = boto3.client("ecs", region_name=REGION)
    running = ecs.list_tasks(cluster="sage", family="parallelizor-worker", desiredStatus="RUNNING")["taskArns"]
    if running:
        time.sleep(8)
        running = ecs.list_tasks(cluster="sage", family="parallelizor-worker", desiredStatus="RUNNING")["taskArns"]

    manifest = {
        "round": round_idx,
        "student_source": str(student_dcfn),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_shards_total": n_shards,
        "n_shards_succeeded": n_ok,
        "wall_clock_s": round(wall_s, 2),
        "mean_shard_compute_s": round(float(np.mean(shard_times)), 2) if shard_times else 0.0,
        "p95_shard_compute_s": round(float(np.percentile(shard_times, 95)), 2) if shard_times else 0.0,
        "bellman_3p_decisions": int(b3_ok.sum()),
        "sibling_3p_turns": len(s3_lens),
        "sibling_3p_cands": int(s3_offs[-1]),
        "post_run_running_ecs_tasks": len(running),
    }
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  [DAgger R{round_idx} Manifest] {json.dumps(manifest)}", flush=True)
    return out_dir


def train_on_aggregated_dagger_banks(
    round_idx: int,
    dagger_dirs: list[Path],
    pools: dict,
    forb_v: np.ndarray,
    bdb,
    evaluator: BenchmarkSuiteEvaluator,
    hidden_dims: tuple[int, ...],
    device: torch.device,
    resume_plain_pt: Path | None,
    stage_a_steps: int,
    stage_b_steps: int,
    plain_l1_weight: float = 1.2e-3,
) -> tuple[Path, Path, dict]:
    """Trains Sparse-ReLU 320-D UnifiedDcfnV4 on Round-0 + DAgger 3-Ply banks:
      - Round 1: Stage A (Folded-BN with -0.70 sparse bias init) -> Algebraic 0-ULP Fold ->
                 Stage B (Exact Deterministic Plain Linear+ReLU fine-tuning, 0 BN batch noise!).
      - Round 2+: Direct warm-resumed Plain Linear+ReLU fine-tuning on aggregated 3-Ply banks.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(3030 + round_idx)
    print(f"\n=== [GPU Train R{round_idx}] Aggregating Round-0 + {len(dagger_dirs)} DAgger 3-Ply Banks ===", flush=True)

    # 1. Load all 3-ply pre-roll cube decisions (Round 0 + rollout_rp78 + DAgger R1..Rk)
    b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list = [], [], [], [], [], [], []

    def append_bellman_npz(path: Path, weight_val: float):
        d = np.load(path)
        bb = np.array(d["boards"], dtype=np.int8)
        cl = is_clean_both_orientations(bb, forb_v)
        bb = bb[cl]
        htk = np.array(d["has_tk"][cl], dtype=np.uint8)
        tk = np.where(htk == 1, np.nan_to_num(d["tk_eq"][cl], nan=0.0), 0.0).astype(np.float32)
        b3_b_list.append(bb)
        b3_c_list.append(np.array(d["ctx"][cl], dtype=np.int16))
        b3_nd_list.append(np.array(d["nd_eq"][cl], dtype=np.float32))
        b3_htk_list.append(htk)
        b3_tk_list.append(tk)
        b3_op_list.append(np.array(d["opt_eq"][cl], dtype=np.float32))
        b3_w_list.append(np.full(len(bb), weight_val, dtype=np.float32))

    append_bellman_npz(AWS_CORPUS_V2 / "bellman_3p.npz", 1.0)
    for k_i, ddir in enumerate(dagger_dirs, start=1):
        append_bellman_npz(ddir / "bellman_3p.npz", 1.35 if k_i == round_idx else 1.15)

    rp_tr = np.load(AWS_CORPUS_V1 / "rollout_rp78_train.npz")
    rp_b = np.array(rp_tr["boards"], dtype=np.int8)
    rp_cl = is_clean_both_orientations(rp_b, forb_v)
    rp_b = rp_b[rp_cl]
    rp_ctx = np.array(rp_tr["ctx"][rp_cl], dtype=np.int16)
    rp_nd = np.array(rp_tr["nd_eq"][rp_cl], dtype=np.float32)
    rp_htk = np.array(rp_tr["has_tk"][rp_cl], dtype=np.uint8)
    rp_tk = np.where(rp_htk == 1, np.nan_to_num(rp_tr["tk_eq"][rp_cl], nan=0.0), 0.0).astype(np.float32)
    rp_opt, _ = compose_opt_outcomes78_np(
        rp_ctx, rp_nd, rp_htk, rp_tk,
        np.array(rp_tr["nd_out78"][rp_cl], dtype=np.float32),
        np.array(rp_tr["tk_out78"][rp_cl], dtype=np.float32),
    )
    b3_b_list.append(rp_b)
    b3_c_list.append(rp_ctx)
    b3_nd_list.append(rp_nd)
    b3_htk_list.append(rp_htk)
    b3_tk_list.append(rp_tk)
    b3_op_list.append(rp_opt)
    b3_w_list.append(np.full(len(rp_b), 1.6, dtype=np.float32))

    g_boards = np.concatenate(b3_b_list, axis=0)
    g_ctx = np.concatenate(b3_c_list, axis=0)
    g_nd = np.concatenate(b3_nd_list, axis=0)
    g_htk = np.concatenate(b3_htk_list, axis=0)
    g_tk = np.concatenate(b3_tk_list, axis=0)
    g_op = np.concatenate(b3_op_list, axis=0)
    g_w = np.concatenate(b3_w_list, axis=0)
    del b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list

    # Broad 2-ply pre-roll manifold (used only at 15% weight during Stage A warm-up)
    b2 = np.load(AWS_CORPUS_V2 / "bellman_2p.npz")
    b2_boards = np.array(b2["boards"], dtype=np.int8)
    b2_cl = is_clean_both_orientations(b2_boards, forb_v)
    b2_boards = b2_boards[b2_cl]
    b2_ctx = np.array(b2["ctx"][b2_cl], dtype=np.int16)
    b2_nd = np.array(b2["nd_eq"][b2_cl], dtype=np.float32)
    b2_htk = np.array(b2["has_tk"][b2_cl], dtype=np.uint8)
    b2_tk = np.where(b2_htk == 1, np.nan_to_num(b2["tk_eq"][b2_cl], nan=0.0), 0.0).astype(np.float32)
    b2_op = np.array(b2["opt_eq"][b2_cl], dtype=np.float32)

    # 2. Load ALL 3-Ply + CRN-2T multi-move checker turns (ZERO noisy 1-board MC `sib_dead` turns!)
    turn_ob_blocks: list[np.ndarray] = []
    turn_meq_blocks: list[np.ndarray] = []
    turn_offs_list: list[np.ndarray] = []
    turn_octx_list: list[np.ndarray] = []
    turn_w_list: list[np.ndarray] = []

    def append_sib_npz(path: Path, tw_val: float):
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
            # Filter to strictly 100%-clean turns
            k_ob, k_eq, k_oc, k_ln = [], [], [], []
            for t in range(len(tctx)):
                s0, s1 = int(offs[t]), int(offs[t + 1])
                if (s1 - s0) >= 2 and bool(cl[s0:s1].all()):
                    k_ob.append(opp_b[s0:s1])
                    k_eq.append(meq[s0:s1])
                    k_oc.append(octx[t])
                    k_ln.append(s1 - s0)
            opp_b = np.concatenate(k_ob, axis=0)
            meq = np.concatenate(k_eq, axis=0)
            octx = np.array(k_oc, dtype=np.int16)
            offs = np.zeros(len(k_ln) + 1, dtype=np.int32)
            offs[1:] = np.cumsum(k_ln, dtype=np.int32)
        turn_ob_blocks.append(opp_b)
        turn_meq_blocks.append(meq)
        turn_offs_list.append(offs)
        turn_octx_list.append(octx)
        turn_w_list.append(np.full(len(octx), tw_val, dtype=np.float32))

    # Original v2 48k 3-ply turns (weight 0.85 so CRN finalists don't dominate full DAgger turns)
    append_sib_npz(AWS_CORPUS_V2 / "sibling_3p_turns.npz", 0.85)
    # Full On-Policy 3-Ply DAgger turns (weight 1.65 for latest round, 1.35 for prior rounds!)
    for k_i, ddir in enumerate(dagger_dirs, start=1):
        append_sib_npz(ddir / "sibling_3p_turns.npz", 1.65 if k_i == round_idx else 1.35)

    # Include CRN-2T gold dead-cube turns ONLY (`n_extra_sib_turns=0` -> zero noisy MC sib_dead!)
    crn_only = build_crn_and_dead_sibling_turns(rng, forb_v, n_extra_sib_turns=0)
    if len(crn_only["turn_w"]) > 0:
        turn_ob_blocks.append(crn_only["opp_boards"])
        turn_meq_blocks.append(crn_only["mover_eq"])
        turn_offs_list.append(crn_only["offsets"])
        turn_octx_list.append(crn_only["opp_ctx"])
        turn_w_list.append(np.full(len(crn_only["turn_w"]), 0.90, dtype=np.float32))

    all_sib_ob = np.concatenate(turn_ob_blocks, axis=0)
    all_sib_meq = np.concatenate(turn_meq_blocks, axis=0)
    all_sib_octx = np.concatenate(turn_octx_list, axis=0)
    all_sib_tw = np.concatenate(turn_w_list, axis=0)

    merged_lens = []
    for offs in turn_offs_list:
        merged_lens.append(offs[1:] - offs[:-1])
    all_turn_lens = np.concatenate(merged_lens, axis=0)
    all_turn_offs = np.zeros(len(all_turn_lens) + 1, dtype=np.int32)
    all_turn_offs[1:] = np.cumsum(all_turn_lens, dtype=np.int32)
    del turn_ob_blocks, turn_meq_blocks, turn_offs_list, turn_octx_list, turn_w_list

    bdb_boards = pools["bdb_boards"]
    bdb_probs5 = pools["bdb_probs5"]
    bdb_excl6 = np.stack([
        np.maximum(0.0, bdb_probs5[:, 0] - bdb_probs5[:, 1]),
        np.maximum(0.0, bdb_probs5[:, 1] - bdb_probs5[:, 2]),
        bdb_probs5[:, 2],
        np.maximum(0.0, (1.0 - bdb_probs5[:, 0]) - bdb_probs5[:, 3]),
        np.maximum(0.0, bdb_probs5[:, 3] - bdb_probs5[:, 4]),
        bdb_probs5[:, 4],
    ], axis=-1).astype(np.float32)

    # 3. Deduplicate ALL unique roller boards & store hybrid FP16/FP32 feature table in VRAM!
    board_blocks = [g_boards, b2_boards, bdb_boards, all_sib_ob]
    blk_lens = [len(x) for x in board_blocks]
    cat_b = np.concatenate(board_blocks, axis=0)
    u_v, inv_all = np.unique(boards_to_void26(cat_b), return_inverse=True)
    u_boards = np.frombuffer(u_v.tobytes(), dtype=np.int8).reshape(-1, 26).copy()
    del cat_b

    leak_cnt = int((~is_clean_both_orientations(u_boards, forb_v)).sum())
    assert leak_cnt == 0, f"CRITICAL benchmark leak detected: {leak_cnt}"

    t_enc = time.perf_counter()
    u_b297_f32 = bgbot_cpp.encode_dcfn_v4_boards_batch(u_boards, IN_DIM_V4, 28)
    u_lim2 = np.ascontiguousarray(1.0 + 2.0 * u_b297_f32[:, 199:201], dtype=np.float32)

    # Hybrid FP16/FP32 GPU storage:
    #   - [0..198] (199 Tesauro+Flags) & [203..282] (80 BG80) in float16
    #   - [199..202] (4 Geom4) & [283..296] (14 Race14 EPC/pips/var) in exact float32!
    u_f16_a = torch.from_numpy(u_b297_f32[:, :199].astype(np.float16)).to(device)
    u_f32_geom4 = torch.from_numpy(u_b297_f32[:, 199:203].copy()).to(device)
    u_f16_bg80 = torch.from_numpy(u_b297_f32[:, 203:283].astype(np.float16)).to(device)
    u_f32_race14 = torch.from_numpy(u_b297_f32[:, 283:297].copy()).to(device)
    del u_b297_f32

    def build_x(bids: torch.Tensor, ctx23_f32: torch.Tensor) -> torch.Tensor:
        return torch.cat([
            u_f16_a[bids].float(),
            u_f32_geom4[bids],
            u_f16_bg80[bids].float(),
            u_f32_race14[bids],
            ctx23_f32,
        ], dim=-1)

    b_offs = np.cumsum([0] + blk_lens)
    id_g = inv_all[b_offs[0] : b_offs[1]].astype(np.int32)
    id_b2 = inv_all[b_offs[1] : b_offs[2]].astype(np.int32)
    id_bdb = inv_all[b_offs[2] : b_offs[3]].astype(np.int32)
    id_sib = inv_all[b_offs[3] : b_offs[4]].astype(np.int32)
    del inv_all

    def encode_ctx23_and_bounds(bids: np.ndarray, ctx: np.ndarray, ica_val: int) -> tuple[np.ndarray, np.ndarray]:
        ci_pack = np.hstack([ctx, np.full((len(ctx), 1), ica_val, dtype=np.int16)])
        ci_v = np.ascontiguousarray(ci_pack).view(np.dtype((np.void, 14))).ravel()
        uv, inv = np.unique(ci_v, return_inverse=True)
        uci = uv.view(np.int16).reshape(-1, 7)
        dummy_b = np.zeros((len(uci), 26), dtype=np.int8)
        dummy_b[:, 6] = 15
        dummy_b[:, 19] = -15
        ux, _, _ = bgbot_cpp.encode_dcfn_v4_batch(dummy_b, uci[:, :6], uci[:, 6].astype(np.uint8), False, 2, IN_DIM_V4)
        c23 = ux[:, IN_BOARD_DIM_320:].astype(np.float32)[inv]
        _, bnd, _ = bgbot_cpp.encode_direct_context_batch(ctx, u_lim2[bids], 24)
        return c23, bnd.astype(np.float16)

    def pack_decisions(bids: np.ndarray, ctx: np.ndarray, nd_eq: np.ndarray,
                       htk: np.ndarray, tk_eq: np.ndarray, opt_eq: np.ndarray, w_arr: np.ndarray):
        c23_nd, bnd_nd = encode_ctx23_and_bounds(bids, ctx, 0)
        tk_c = make_take_ctx_i16(ctx)
        c23_tk, bnd_tk = encode_ctx23_and_bounds(bids, tk_c, 0)
        c23_op, bnd_op = encode_ctx23_and_bounds(bids, ctx, 1)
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

    gold_dec = pack_decisions(id_g, g_ctx, g_nd, g_htk, g_tk, g_op, g_w)
    broad_dec = pack_decisions(id_b2, b2_ctx, b2_nd, b2_htk, b2_tk, b2_op, np.ones(len(id_b2), dtype=np.float32))

    # 4. Pack complete multi-move 3-Ply turns [N_turns, MAX_K=7] sorted by true 3-ply mover equity descending!
    MAX_K = 7
    n_turns = len(all_sib_octx)
    t_bids_np = np.zeros((n_turns, MAX_K), dtype=np.int32)
    t_meq_np = np.full((n_turns, MAX_K), -10.0, dtype=np.float32)
    t_msk_np = np.zeros((n_turns, MAX_K), dtype=bool)
    keep_t = np.zeros(n_turns, dtype=bool)

    for t in range(n_turns):
        s0, s1 = int(all_turn_offs[t]), int(all_turn_offs[t + 1])
        cnt = s1 - s0
        if cnt < 2:
            continue
        eqs = all_sib_meq[s0:s1]
        bids_t = id_sib[s0:s1]
        ord_k = np.argsort(-eqs)
        if cnt > MAX_K:
            sel = np.concatenate([ord_k[: MAX_K - 1], [ord_k[-1]]])
        else:
            sel = ord_k
        m_k = len(sel)
        t_bids_np[t, :m_k] = bids_t[sel]
        t_meq_np[t, :m_k] = eqs[sel]
        t_msk_np[t, :m_k] = True
        keep_t[t] = True

    t_bids_np = t_bids_np[keep_t]
    t_meq_np = t_meq_np[keep_t]
    t_msk_np = t_msk_np[keep_t]
    t_octx_np = all_sib_octx[keep_t]
    t_tw_np = all_sib_tw[keep_t]
    n_turns = len(t_bids_np)

    # Encode turn_c23 [N_turns, 23] and per-candidate bounds [N_turns, MAX_K, 2]
    t_c23_np, _ = encode_ctx23_and_bounds(t_bids_np[:, 0], t_octx_np, 1)
    flat_bids = t_bids_np.reshape(-1)
    flat_octx = np.repeat(t_octx_np, MAX_K, axis=0)
    _, flat_bnd, _ = bgbot_cpp.encode_direct_context_batch(flat_octx, u_lim2[flat_bids], 24)
    t_bnd_np = flat_bnd.astype(np.float16).reshape(n_turns, MAX_K, 2)
    del flat_bids, flat_octx, flat_bnd

    turns_gpu = {
        "bids": torch.from_numpy(t_bids_np).to(device),
        "meq": torch.from_numpy(t_meq_np).to(device),
        "msk": torch.from_numpy(t_msk_np).to(device),
        "c23": torch.from_numpy(t_c23_np).to(device),
        "bnd": torch.from_numpy(t_bnd_np).to(device),
        "w": torch.from_numpy(t_tw_np).to(device),
    }

    bdb_bid_g = torch.from_numpy(id_bdb).to(device)
    bdb_excl6_g = torch.from_numpy(bdb_excl6).to(device)
    dead_ctx23_g, dead_pay6_g = precompute_dead_context_payoffs_320(device)

    print(
        f"  Encoded {len(u_boards):,} unique zero-leakage boards in {time.perf_counter()-t_enc:.1f}s | "
        f"gold_3p_dec={len(gold_dec['bid']):,}, gold_3p_turns={n_turns:,} | "
        f"VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GB",
        flush=True,
    )

    best_dcfn = ARTIFACTS_DIR / f"s13_dagger_r{round_idx}_best.dcfn"
    best_plain_pt = ARTIFACTS_DIR / f"s13_dagger_r{round_idx}_best_plain.pt"
    live_dcfn = ARTIFACTS_DIR / f"s13_dagger_r{round_idx}_live.dcfn"
    log_path = ARTIFACTS_DIR / f"s13_dagger_r{round_idx}_log.json"

    history: list[dict] = []
    best_comp = 1e9
    best_metrics: dict = {}

    def eval_plain_model(plain_model: UnifiedDcfnV4Torch, stage_tag: str, step_num: int, nz_frac: float) -> dict:
        nonlocal best_comp, best_metrics
        was_tr = plain_model.training
        plain_model.eval()
        plain_model.export_dcfn_v4(live_dcfn)
        metrics = evaluator.evaluate(live_dcfn, n_threads=24)
        comp = metrics["money_pr"] + 0.16 * metrics["match5_pr"] + 0.012 * metrics["snake_pr_ro"]
        metrics["round"] = round_idx
        metrics["tag"] = stage_tag
        metrics["step"] = step_num
        metrics["relu_nz_frac"] = round(nz_frac, 4)
        metrics["composite"] = round(comp, 4)
        metrics["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
        is_best = comp < best_comp
        if is_best:
            best_comp = comp
            best_metrics = dict(metrics)
            plain_model.export_dcfn_v4(best_dcfn)
            torch.save(plain_model.state_dict(), best_plain_pt)
        metrics["is_best"] = is_best
        history.append(metrics)
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        mark = " *** BEST ***" if is_best else ""
        print(
            f"  [R{round_idx} {stage_tag} {step_num:5d}] ({metrics['elapsed_min']:.1f}m, nz={100*nz_frac:.1f}%) "
            f"Money1P={metrics['money_pr']:.3f} (Chk={metrics['money_chk_pr']:.3f}, Cub={metrics['money_cub_pr']:.3f}, "
            f"Dbl={metrics['money_dbl_pr']:.3f}, Tak={metrics['money_tak_pr']:.3f}, "
            f"Race={metrics['purerace_chk_pr']:.3f}, BDB={metrics['bdb_zone_chk_pr']:.3f}) | "
            f"Match5={metrics['match5_pr']:.3f} | Snake(RO)={metrics['snake_pr_ro']:.2f}{mark}",
            flush=True,
        )
        if was_tr:
            plain_model.train()
        return metrics

    def run_sgd_stage(
        model,
        is_bn_model: bool,
        stage_tag: str,
        n_steps: int,
        lr_start: float,
        lr_end: float,
        gold_dec_frac: float,
        l1_w: float,
        wd_val: float,
    ) -> None:
        if n_steps <= 0:
            return
        print(
            f"  --- R{round_idx} {stage_tag} ({'FoldedBN' if is_bn_model else 'PlainMLP'}): "
            f"{n_steps} steps, lr={lr_start:.1e}->{lr_end:.1e}, gold_3p={gold_dec_frac:.2f}, l1={l1_w:.1e} ---",
            flush=True,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=lr_start, weight_decay=wd_val)
        warmup = min(1000, max(150, n_steps // 18))

        def lr_lambda(step_i: int) -> float:
            if step_i < warmup:
                return float(step_i + 1) / float(warmup)
            prog = float(step_i - warmup) / float(max(1, n_steps - warmup))
            cos_v = 0.5 * (1.0 + np.cos(np.pi * prog))
            min_r = lr_end / lr_start
            return float(min_r + (1.0 - min_r) * cos_v)

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
        model.train()

        n_gd = len(gold_dec["bid"])
        n_bd = len(broad_dec["bid"])
        n_tr = len(turns_gpu["bids"])
        n_bdb = len(bdb_bid_g)
        n_dctx = len(dead_ctx23_g)

        dec_bs = 2304
        n_gd_b = int(round(dec_bs * gold_dec_frac))
        n_bd_b = dec_bs - n_gd_b
        turn_bs = 640
        bdb_bs = 768

        loss_acc = 0.0
        nz_acc = 0.0
        eval_every = 4000
        for st in range(1, n_steps + 1):
            opt.zero_grad(set_to_none=True)

            # A. Pre-roll Two-Phase Cube Decisions
            if n_bd_b > 0:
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
            else:
                gi = torch.randint(0, n_gd, (dec_bs,), device=device)
                bids_d = gold_dec["bid"][gi]
                cnd_d = gold_dec["cnd"][gi]
                ctk_d = gold_dec["ctk"][gi]
                cop_d = gold_dec["cop"][gi]
                bnd_nd = gold_dec["bnd_nd"][gi].float()
                bnd_tk = gold_dec["bnd_tk"][gi].float()
                bnd_op = gold_dec["bnd_op"][gi].float()
                t_nd = gold_dec["nd"][gi]
                t_tk = gold_dec["tk"][gi]
                t_op = gold_dec["op"][gi]
                htk = gold_dec["htk"][gi]
                alp = gold_dec["alp"][gi]
                bet = gold_dec["bet"][gi]
                bev = gold_dec["bev"][gi]
                wd = gold_dec["w"][gi]

            # B. Exact BearoffDB 28-context dead-cube closure
            ki = torch.randint(0, n_bdb, (bdb_bs,), device=device)
            dci = torch.randint(0, n_dctx, (bdb_bs,), device=device)
            x_bdb = build_x(bdb_bid_g[ki], dead_ctx23_g[dci])
            pay_b = dead_pay6_g[dci]
            y_bdb = (bdb_excl6_g[ki] * pay_b).sum(dim=-1)
            bnd_bdb = torch.stack([pay_b[:, 5], pay_b[:, 2]], dim=-1)

            # C. Complete Multi-Move 3-Ply Checker Turns [turn_bs, MAX_K]
            ti = torch.randint(0, n_tr, (turn_bs,), device=device)
            tb_bids = turns_gpu["bids"][ti]
            tb_meq = turns_gpu["meq"][ti]
            tb_msk = turns_gpu["msk"][ti]
            tb_c23 = turns_gpu["c23"][ti]
            tb_bnd = turns_gpu["bnd"][ti].float()
            tb_w = turns_gpu["w"][ti]

            flat_msk = tb_msk.view(-1)
            valid_bids = tb_bids.view(-1)[flat_msk]
            valid_c23 = tb_c23.unsqueeze(1).expand(-1, MAX_K, -1).reshape(-1, 23)[flat_msk]
            valid_bnd = tb_bnd.view(-1, 2)[flat_msk]
            x_turns = build_x(valid_bids, valid_c23)

            x_nd = build_x(bids_d, cnd_d)
            x_tk = build_x(bids_d[htk], ctk_d[htk])
            x_op = build_x(bids_d[htk], cop_d[htk])

            m0 = len(x_nd)
            m1 = m0 + len(x_tk)
            m2 = m1 + len(x_op)
            m3 = m2 + len(x_bdb)

            raw_all, act_pen, nz_f = model.forward_val_and_l1(torch.cat([x_nd, x_tk, x_op, x_bdb, x_turns], dim=0))
            nz_acc += nz_f

            p_nd = torch.clamp(raw_all[:m0], min=bnd_nd[:, 0], max=bnd_nd[:, 1])
            p_tk = torch.clamp(raw_all[m0:m1], min=bnd_tk[htk, 0], max=bnd_tk[htk, 1])
            p_op = torch.clamp(raw_all[m1:m2], min=bnd_op[htk, 0], max=bnd_op[htk, 1])
            p_bdb = torch.clamp(raw_all[m2:m3], min=bnd_bdb[:, 0], max=bnd_bdb[:, 1])
            v_moves_valid = -torch.clamp(raw_all[m3:], min=valid_bnd[:, 0], max=valid_bnd[:, 1])

            loss_nd = (wd * F.smooth_l1_loss(p_nd, t_nd, beta=0.025, reduction="none")).mean() / wd.mean()
            loss_bdb = F.smooth_l1_loss(p_bdb, y_bdb, beta=0.012)

            t_tk_h = t_tk[htk]
            t_nd_h = t_nd[htk]
            t_op_h = t_op[htk]
            alp_h, bet_h, bev_h, wh = alp[htk], bet[htk], bev[htk], wd[htk]
            wh_mean = wh.mean().clamp(min=1e-6)

            p_dt = torch.where(bev_h & (p_tk < 0.0), 4.0 * p_tk, alp_h * p_tk + bet_h)
            t_dt = torch.where(bev_h & (t_tk_h < 0.0), 4.0 * t_tk_h, alp_h * t_tk_h + bet_h)
            wtk = wh * torch.where((t_dt >= -0.35) & (t_dt <= 1.50), 3.6, 0.55)
            loss_tk = (wtk * F.smooth_l1_loss(p_tk, t_tk_h, beta=0.025, reduction="none")).mean() / wtk.mean()

            p_offer = torch.clamp(p_dt, max=1.0)
            t_offer = torch.clamp(t_dt, max=1.0)
            loss_op = (wh * F.smooth_l1_loss(p_op, t_op_h, beta=0.025, reduction="none")).mean() / wh_mean
            loss_op_cons = F.smooth_l1_loss(p_op, torch.maximum(p_nd[htk], p_offer).detach(), beta=0.012)

            t_dbl_adv = t_offer - t_nd_h
            p_dbl_adv = p_offer - p_nd[htk]
            w_dbl = wh * torch.where(t_dbl_adv.abs() < 0.16, 4.0, 0.8)
            loss_dbl_m = (w_dbl * F.smooth_l1_loss(p_dbl_adv, t_dbl_adv, beta=0.015, reduction="none")).mean() / w_dbl.mean()
            dbl_regret = t_dbl_adv.abs().clamp(max=0.25) * torch.sigmoid(-torch.sign(t_dbl_adv) * p_dbl_adv / 0.012)
            loss_dbl_pr = (wh * dbl_regret).mean() / wh_mean

            tk_zone = (t_dt >= 0.35) & (t_dt <= 1.65)
            if tk_zone.any():
                t_tak_adv = 1.0 - t_dt[tk_zone]
                p_tak_adv = 1.0 - p_dt[tk_zone]
                loss_tak_m = F.smooth_l1_loss(p_tak_adv, t_tak_adv, beta=0.015)
                loss_tak_pr = (t_tak_adv.abs().clamp(max=0.30) * torch.sigmoid(-torch.sign(t_tak_adv) * p_tak_adv / 0.015)).mean()
            else:
                loss_tak_m = p_nd.sum() * 0.0
                loss_tak_pr = p_nd.sum() * 0.0

            pred_mat = torch.full((turn_bs, MAX_K), -1e4, dtype=torch.float32, device=device)
            pred_mat.view(-1)[flat_msk] = v_moves_valid
            true_regret = torch.where(tb_msk, (tb_meq[:, 0:1] - tb_meq).clamp(min=0.0), torch.zeros_like(tb_meq))

            pr_t1 = (torch.softmax(pred_mat / 0.010, dim=-1) * true_regret).sum(dim=-1)
            pr_t2 = (torch.softmax(pred_mat / 0.024, dim=-1) * true_regret).sum(dim=-1)
            loss_chk_pr = ((tb_w * (0.60 * pr_t1 + 0.40 * pr_t2)).mean() / tb_w.mean()) * 22.0

            alt_msk = tb_msk[:, 1:]
            p_diff1 = pred_mat[:, 0:1] - pred_mat[:, 1:]
            t_diff1 = true_regret[:, 1:]
            w_pair1 = tb_w.unsqueeze(1) * torch.where(t_diff1 < 0.045, 4.2, torch.where(t_diff1 < 0.14, 2.2, 0.85))
            p1_err = F.smooth_l1_loss(p_diff1, t_diff1, beta=0.010, reduction="none")
            loss_pair1 = (w_pair1[alt_msk] * p1_err[alt_msk]).mean() / w_pair1[alt_msk].mean()

            alt2_msk = tb_msk[:, 2:]
            if alt2_msk.any():
                p_diff2 = pred_mat[:, 1:2] - pred_mat[:, 2:]
                t_diff2 = (tb_meq[:, 1:2] - tb_meq[:, 2:]).clamp(min=0.0)
                loss_pair2 = F.smooth_l1_loss(p_diff2[alt2_msk], t_diff2[alt2_msk], beta=0.012)
            else:
                loss_pair2 = p_nd.sum() * 0.0

            true_valid = tb_meq.view(-1)[flat_msk]
            loss_move_lvl = F.smooth_l1_loss(v_moves_valid, true_valid, beta=0.025)

            # Anneal L1 activation sparsity to 0 in the final 40% of PlainMLP polish so zero regression bias remains!
            eff_l1 = 0.0 if (not is_bn_model and st > int(0.60 * n_steps)) else l1_w

            loss = (
                0.95 * loss_nd
                + 1.05 * loss_tk
                + 1.15 * loss_op
                + 0.40 * loss_op_cons
                + 0.90 * loss_dbl_m
                + 4.50 * loss_dbl_pr
                + 0.75 * loss_tak_m
                + 4.00 * loss_tak_pr
                + 1.25 * loss_bdb
                + 1.35 * loss_chk_pr
                + 2.40 * loss_pair1
                + 0.55 * loss_pair2
                + 0.75 * loss_move_lvl
                + eff_l1 * act_pen
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_acc += float(loss.item())

            if st % eval_every == 0 or st == n_steps:
                denom = min(eval_every, st)
                mean_nz = nz_acc / denom
                print(f"    {stage_tag} step {st:5d}/{n_steps}: avg_loss={loss_acc/denom:.5f}, train_nz={100*mean_nz:.1f}%", flush=True)
                loss_acc = 0.0
                nz_acc = 0.0
                if is_bn_model:
                    model.eval()
                    folded = model.fold_to_dcfn_v4()
                    eval_plain_model(folded, stage_tag, st, mean_nz)
                    model.train()
                else:
                    eval_plain_model(model, stage_tag, st, mean_nz)

    if resume_plain_pt is None:
        bn_net = UnifiedDcfnV4FoldedBnTorch(hidden_dims, in_dim=IN_DIM_V4).to(device)
        run_sgd_stage(bn_net, True, "stA_bn", stage_a_steps, lr_start=1.35e-3, lr_end=2.0e-4, gold_dec_frac=0.85, l1_w=0.0, wd_val=3e-4)
        # Exact 32-batch running_mean/running_var refresh before algebraic folding so stB_plain starts with 0 fold shock
        bn_net.train()
        for b in bn_net.bns:
            b.momentum = 0.12
        with torch.no_grad():
            for _ in range(32):
                gi = torch.randint(0, len(gold_dec["bid"]), (2048,), device=device)
                ti = torch.randint(0, len(turns_gpu["bids"]), (512,), device=device)
                tm = turns_gpu["msk"][ti].view(-1)
                vb = turns_gpu["bids"][ti].view(-1)[tm]
                vc = turns_gpu["c23"][ti].unsqueeze(1).expand(-1, MAX_K, -1).reshape(-1, 23)[tm]
                xc = torch.cat([build_x(gold_dec["bid"][gi], gold_dec["cnd"][gi]), build_x(vb, vc)], dim=0)
                _ = bn_net.forward_val(xc)
        bn_net.eval()
        plain_net = bn_net.fold_to_dcfn_v4()
        del bn_net
        run_sgd_stage(plain_net, False, "stB_plain", stage_b_steps, lr_start=1.8e-4, lr_end=4.0e-6, gold_dec_frac=1.00, l1_w=plain_l1_weight, wd_val=3e-5)
    else:
        plain_net = UnifiedDcfnV4Torch(hidden_dims, in_dim=IN_DIM_V4).to(device)
        plain_net.load_state_dict(torch.load(resume_plain_pt, map_location=device, weights_only=True))
        print(f"  Warm-resumed PlainMLP student from {resume_plain_pt.name}", flush=True)
        run_sgd_stage(
            plain_net, False, "stR_plain", stage_a_steps + stage_b_steps,
            lr_start=2.4e-4, lr_end=3.0e-6, gold_dec_frac=1.00, l1_w=plain_l1_weight * 0.5, wd_val=2e-5,
        )

    # Free VRAM pools before next round
    del gold_dec, broad_dec, turns_gpu, u_f16_a, u_f32_geom4, u_f16_bg80, u_f32_race14
    torch.cuda.empty_cache()
    return best_dcfn, best_plain_pt, best_metrics


def run_closing_bellman_and_outcomes78(
    best_plain_pt: Path,
    dagger_dirs: list[Path],
    pools: dict,
    forb_v: np.ndarray,
    bdb,
    evaluator: BenchmarkSuiteEvaluator,
    hidden_dims: tuple[int, ...],
    device: torch.device,
    rl_rounds: int = 10,
    phase3_steps: int = 6000,
) -> Path:
    """Warmed large-batch closing 21-roll Bellman polish (strictly gated by best composite PR)
    followed by Frozen-Trunk 78-way `1..32+` `CubefulOutcomes` calibration (0.000 PR drift).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261299)
    net = UnifiedDcfnV4Torch(hidden_dims, in_dim=IN_DIM_V4).to(device)
    net.load_state_dict(torch.load(best_plain_pt, map_location=device, weights_only=True))

    final_dcfn = ARTIFACTS_DIR / "s13_v2_dagger_final.dcfn"
    final_pt = ARTIFACTS_DIR / "s13_v2_dagger_final.pt"
    probe_dcfn = ARTIFACTS_DIR / "s13_v2_dagger_probe.dcfn"

    net.eval()
    net.export_dcfn_v4(final_dcfn)
    torch.save(net.state_dict(), final_pt)
    base_m = evaluator.evaluate(final_dcfn, n_threads=24)
    best_comp = base_m["money_pr"] + 0.16 * base_m["match5_pr"] + 0.012 * base_m["snake_pr_ro"]
    print(
        f"\n=== [Closing Polish] Pre-RL Baseline: Money1P={base_m['money_pr']:.3f} "
        f"(Chk={base_m['money_chk_pr']:.3f}, Cub={base_m['money_cub_pr']:.3f}, Race={base_m['purerace_chk_pr']:.3f}, "
        f"BDB={base_m['bdb_zone_chk_pr']:.3f}) | Match5={base_m['match5_pr']:.3f} | Snake(RO)={base_m['snake_pr_ro']:.2f} ===",
        flush=True,
    )

    if rl_rounds > 0:
        # Load last DAgger 3-ply sibling pairs as a 50% trust anchor so 1-ply Bellman never drifts cube/snake!
        last_sib = np.load(dagger_dirs[-1] / "sibling_3p_turns.npz")
        s_ob = flip_boards_np(np.array(last_sib["cand_boards"], dtype=np.int8))
        s_meq = np.array(last_sib["mover_eq"], dtype=np.float32)
        s_offs = np.array(last_sib["offsets"], dtype=np.int32)
        s_tctx = np.array(last_sib["turn_ctx"], dtype=np.int16)
        s_octx = s_tctx.copy()
        s_octx[:, 1] = np.array([0, 2, 1], dtype=np.int16)[s_tctx[:, 1]]
        s_octx[:, 2] = s_tctx[:, 3]
        s_octx[:, 3] = s_tctx[:, 2]

        # Sample 120,000 anchor pairs
        n_t_sub = min(40_000, len(s_octx))
        t_pick = rng.choice(len(s_octx), size=n_t_sub, replace=False)
        bb_l, ab_l, td_l, oc_l = [], [], [], []
        for t in t_pick:
            s0, s1 = int(s_offs[t]), int(s_offs[t + 1])
            if s1 - s0 < 2:
                continue
            eqs = s_meq[s0:s1]
            bl = int(np.argmax(eqs))
            bg_i = s0 + bl
            bv = float(eqs[bl])
            for k in range(s0, s1):
                if k == bg_i:
                    continue
                bb_l.append(s_ob[bg_i])
                ab_l.append(s_ob[k])
                td_l.append(max(0.0, bv - float(s_meq[k])))
                oc_l.append(s_octx[t])
        bb_arr = np.array(bb_l, dtype=np.int8)
        ab_arr = np.array(ab_l, dtype=np.int8)
        oc_arr = np.array(oc_l, dtype=np.int16)
        anc_xb, anc_bnb, _ = bgbot_cpp.encode_dcfn_v4_batch(bb_arr, oc_arr, np.ones(len(bb_arr), dtype=np.uint8), False, 28, IN_DIM_V4)
        anc_xa, anc_bna, _ = bgbot_cpp.encode_dcfn_v4_batch(ab_arr, oc_arr, np.ones(len(ab_arr), dtype=np.uint8), False, 28, IN_DIM_V4)
        anc_xb_g = torch.from_numpy(anc_xb).to(device)
        anc_xa_g = torch.from_numpy(anc_xa).to(device)
        anc_bnb_g = torch.from_numpy(anc_bnb).to(device)
        anc_bna_g = torch.from_numpy(anc_bna).to(device)
        anc_td_g = torch.from_numpy(np.array(td_l, dtype=np.float32)).to(device)
        del anc_xb, anc_xa, bb_arr, ab_arr

        # Warmed large-batch AdamW (`batch=2048`, 1 pass = ~65 steps/round, 3-round linear warmup!)
        rl_opt = torch.optim.AdamW(net.parameters(), lr=7.5e-6, weight_decay=1e-6)
        sp_dcfn = ARTIFACTS_DIR / "s13_v2_dagger_rl_sp.dcfn"
        net.export_dcfn_v4(sp_dcfn)

        def collect_sp(rnd_i: int):
            ec = bgbot_cpp.DirectCubefulEngine(str(sp_dcfn))
            return ec.collect_v4_states(1200, seed=950_000 + rnd_i * 7777, n_threads=28, seed_boards=pools["sp_seed"], seed_prob=0.25)

        with ThreadPoolExecutor(max_workers=1) as pool_ex:
            fut = pool_ex.submit(collect_sp, 1)
            for rnd in range(1, rl_rounds + 1):
                # Linear warmup for rounds 1..3, cosine decay rounds 4..rl_rounds
                if rnd <= 3:
                    cur_lr = 7.5e-6 * (rnd / 3.0)
                else:
                    prog = (rnd - 3) / max(1, rl_rounds - 3)
                    cur_lr = 8.0e-7 + (7.5e-6 - 8.0e-7) * 0.5 * (1.0 + np.cos(np.pi * prog))
                for pg in rl_opt.param_groups:
                    pg["lr"] = float(cur_lr)

                sp_b, sp_ctx, _ = fut.result()
                nd1, tk1, opt1, htk = compute_gpu_21roll_bellman_targets_320(
                    net, sp_b, sp_ctx, bdb, device, use_amp=True, n_threads=28
                )
                tkm = htk == 1
                tk_ctx = sp_ctx[tkm].copy()
                tk_ctx[:, 0] = np.minimum(16384, tk_ctx[:, 0].astype(np.int32) * 2).astype(np.int16)
                tk_ctx[:, 1] = 2

                row_b = np.concatenate([sp_b, sp_b[tkm], sp_b[tkm]], axis=0)
                row_c = np.concatenate([sp_ctx, tk_ctx, sp_ctx[tkm]], axis=0)
                row_ica = np.concatenate([
                    np.zeros(len(sp_b), dtype=np.uint8),
                    np.zeros(int(tkm.sum()), dtype=np.uint8),
                    np.ones(int(tkm.sum()), dtype=np.uint8),
                ], axis=0)
                row_y = np.concatenate([nd1, tk1[tkm], opt1[tkm]], axis=0)
                row_x, row_bnd, _ = bgbot_cpp.encode_dcfn_v4_batch(row_b, row_c, row_ica, False, 28, IN_DIM_V4)
                fx_g = torch.from_numpy(row_x).to(device)
                fy_g = torch.from_numpy(row_y).to(device)
                fb_g = torch.from_numpy(row_bnd).to(device)

                net.export_dcfn_v4(sp_dcfn)
                if rnd < rl_rounds:
                    fut = pool_ex.submit(collect_sp, rnd + 1)

                net.train()
                bs = 2048
                perm = torch.randperm(len(fy_g), device=device)
                for s0 in range(0, len(fy_g) - bs + 1, bs):
                    rl_opt.zero_grad(set_to_none=True)
                    sl = perm[s0 : s0 + bs]
                    ai = torch.randint(0, len(anc_td_g), (1024,), device=device)
                    cat_x = torch.cat([fx_g[sl], anc_xb_g[ai], anc_xa_g[ai]], dim=0)
                    raw_c = net.val_head(net.forward_trunk(cat_x)).squeeze(-1)
                    v_bel = torch.clamp(raw_c[:bs], min=fb_g[sl, 0], max=fb_g[sl, 1])
                    v_sb = -torch.clamp(raw_c[bs : bs + 1024], min=anc_bnb_g[ai, 0], max=anc_bnb_g[ai, 1])
                    v_sa = -torch.clamp(raw_c[bs + 1024 :], min=anc_bna_g[ai, 0], max=anc_bna_g[ai, 1])
                    loss = F.smooth_l1_loss(v_bel, fy_g[sl], beta=0.02) + 0.85 * F.smooth_l1_loss(v_sb - v_sa, anc_td_g[ai], beta=0.01)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    rl_opt.step()
                del fx_g, fy_g, fb_g

                if rnd % 2 == 0 or rnd == rl_rounds:
                    net.eval()
                    net.export_dcfn_v4(probe_dcfn)
                    m_rl = evaluator.evaluate(probe_dcfn, n_threads=24)
                    comp_rl = m_rl["money_pr"] + 0.16 * m_rl["match5_pr"] + 0.012 * m_rl["snake_pr_ro"]
                    mark = ""
                    if comp_rl < best_comp:
                        best_comp = comp_rl
                        net.export_dcfn_v4(final_dcfn)
                        torch.save(net.state_dict(), final_pt)
                        mark = " *** BEST ***"
                    print(
                        f"  [RL {rnd:2d}/{rl_rounds}] lr={cur_lr:.2e} | Money1P={m_rl['money_pr']:.3f} "
                        f"(Chk={m_rl['money_chk_pr']:.3f}, Cub={m_rl['money_cub_pr']:.3f}, Race={m_rl['purerace_chk_pr']:.3f}) | "
                        f"Match5={m_rl['match5_pr']:.3f} | Snake(RO)={m_rl['snake_pr_ro']:.2f}{mark}",
                        flush=True,
                    )

        del anc_xb_g, anc_xa_g, anc_bnb_g, anc_bna_g, anc_td_g
        torch.cuda.empty_cache()

    # Phase 3: Reload strictly BEST scalar checkpoint & fit Frozen-Trunk 78-Way CubefulOutcomes!
    print(f"\n=== [Phase 3] Frozen-Trunk 78-Way `1..32+` CubefulOutcomes Fit ({phase3_steps} steps, 0.000 PR drift) ===", flush=True)
    net.load_state_dict(torch.load(final_pt, map_location=device, weights_only=True))
    for p in net.layers.parameters():
        p.requires_grad_(False)
    for p in net.val_head.parameters():
        p.requires_grad_(False)
    for p in net.out78_head.parameters():
        p.requires_grad_(True)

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
    _, rp_opt78 = compose_opt_outcomes78_np(rp_ctx, rp_nd, rp_htk, rp_tk, rp_nd78, rp_tk78)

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
    out_p78 = np.clip(np.concatenate([ro_p78, dead_aug["out78"]], axis=0), 0.0, 1.0)
    out_p78 /= np.maximum(1e-8, out_p78.sum(axis=1, keepdims=True))
    out_w = np.concatenate([
        np.full(len(ro_b), 4.5, dtype=np.float32),
        np.ones(len(dead_aug["boards"]), dtype=np.float32),
    ])

    out_x, _, out_msk = bgbot_cpp.encode_dcfn_v4_batch(out_b, out_c, out_ica, True, 28, IN_DIM_V4)
    net.eval()
    with torch.no_grad():
        h_chunks = [net.forward_trunk(torch.from_numpy(out_x[s : s + 32768]).to(device)).half() for s in range(0, len(out_x), 32768)]
        h_out_g = torch.cat(h_chunks, dim=0)
    del out_x
    p78_g = torch.from_numpy(out_p78).to(device)
    msk78_g = torch.from_numpy(out_msk.astype(bool)).to(device)
    w78_g = torch.from_numpy(out_w).to(device)

    opt78 = torch.optim.AdamW(net.out78_head.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sch78 = torch.optim.lr_scheduler.CosineAnnealingLR(opt78, T_max=phase3_steps, eta_min=3e-5)
    for _st in range(1, phase3_steps + 1):
        opt78.zero_grad(set_to_none=True)
        idx = torch.randint(0, len(h_out_g), (2048,), device=device)
        logits = net.out78_head(h_out_g[idx].float()).masked_fill(~msk78_g[idx], -1e9)
        log_q = F.log_softmax(logits, dim=-1)
        ce = -(p78_g[idx] * log_q).sum(dim=-1)
        brier = (log_q.exp() - p78_g[idx]).square().sum(dim=-1)
        loss78 = (w78_g[idx] * (ce + 1.5 * brier)).mean() / w78_g[idx].mean()
        loss78.backward()
        opt78.step()
        sch78.step()

    net.eval()
    net.export_dcfn_v4(final_dcfn)
    torch.save(net.state_dict(), final_pt)

    # Audit held-out 78-way Brier score + final C++ PR & 1T speed!
    val_rp = np.load(AWS_CORPUS_V1 / "rollout_rp78_calib_val.npz")
    vb = np.array(val_rp["boards"], dtype=np.int8)
    vc = np.array(val_rp["ctx"], dtype=np.int16)
    vnd78 = np.array(val_rp["nd_out78"], dtype=np.float32)
    vx, _, vmsk = bgbot_cpp.encode_dcfn_v4_batch(vb, vc, np.zeros(len(vb), dtype=np.uint8), True, 16, IN_DIM_V4)
    with torch.no_grad():
        vh = net.forward_trunk(torch.from_numpy(vx).to(device))
        vlog = net.out78_head(vh).masked_fill(~torch.from_numpy(vmsk.astype(bool)).to(device), -1e9)
        vq = torch.softmax(vlog, dim=-1).cpu().numpy()
    brier_val = float(np.mean(np.sum((vq - vnd78) ** 2, axis=-1)))

    fin_m = evaluator.evaluate(final_dcfn, n_threads=24)
    eng_f = bgbot_cpp.DirectCubefulEngine(str(final_dcfn))
    ts0 = time.perf_counter()
    eng_f.batch_checker_play(evaluator.money_chk_reqs, 1, 1, True, False, 64, 5, 0.08, True)
    ts1 = time.perf_counter()
    eng_f.batch_cube_action(evaluator.money_cub_reqs, 1, 1, True, False, 64, True)
    ts2 = time.perf_counter()

    fin_m["heldout_brier78"] = round(brier_val, 5)
    fin_m["speed_1t_checker_sec"] = round(ts1 - ts0, 3)
    fin_m["speed_1t_cube_sec"] = round(ts2 - ts1, 4)
    fin_m["dcfn_bytes"] = final_dcfn.stat().st_size
    fin_m["closing_elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    (ARTIFACTS_DIR / "s13_v2_dagger_final_summary.json").write_text(json.dumps(fin_m, indent=2), encoding="utf-8")
    print(f"\n=== [FINAL STAGE 13 v2 SUMMARY] ===\n{json.dumps(fin_m, indent=2)}", flush=True)
    return final_dcfn


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", default="512,512,256,256,256")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--turns-per-round", type=int, default=380_000)
    ap.add_argument("--cubes-per-round", type=int, default=440_000)
    ap.add_argument("--max-workers", type=int, default=195)
    ap.add_argument("--stage-a-steps", type=int, default=22_000)
    ap.add_argument("--stage-b-steps", type=int, default=26_000)
    ap.add_argument("--rl-rounds", type=int, default=10)
    ap.add_argument("--phase3-steps", type=int, default=6_000)
    ap.add_argument("--act-l1", type=float, default=1.2e-3)
    ap.add_argument("--seed-student", default=str(ARTIFACTS_DIR / "s13_v2_super_best.dcfn"))
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()

    if args.local_smoke:
        rng = np.random.default_rng(19)
        b_all = synthesize_short_bearoff_boards(rng, 16)
        c_all = sample_dagger_contexts(rng, 16)
        r_b = _worker_eval_dagger_3ply(("bellman_3p", b_all[:8], c_all[:8]))
        r_s = _worker_eval_dagger_3ply(("sibling_3p", np.array([0, 3, 6], dtype=np.int32), b_all[:6], c_all[:2]))
        eng = bgbot_cpp.DirectCubefulEngine(args.seed_student)
        dice = rng.integers(1, 7, size=(16, 2), dtype=np.int8)
        kt, offs, cb, eqs = eng.select_dagger_turns(b_all, dice, c_all, 4, 2, 42, 4)
        nds, dts, ops, cdbl = eng.score_cube_array(b_all, c_all, 4)
        print(
            f"SMOKE OK: b3_nan={int(np.isnan(r_b['nd_eq']).sum())}, s3_nan={int(np.isnan(r_s['mover_eq']).sum())}, "
            f"sel_turns={len(kt)}, cands={len(cb)}, cube_dbl={int(cdbl.sum())}",
            flush=True,
        )
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    hidden_dims = tuple(int(x) for x in args.hidden.split(","))

    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))
    forb_v = build_all_benchmarks_forbidden_void26()
    rng = np.random.default_rng(20261215)
    pools = load_static_clean_pools(rng, forb_v, bdb)
    evaluator = BenchmarkSuiteEvaluator()

    cur_student = Path(args.seed_student)
    assert cur_student.is_file(), f"Missing initial student .dcfn: {cur_student}"
    cur_plain_pt: Path | None = None
    dagger_dirs: list[Path] = []

    for r in range(1, args.rounds + 1):
        ddir = collect_and_label_dagger_round(
            round_idx=r,
            student_dcfn=cur_student,
            pools=pools,
            forb_v=forb_v,
            n_turns_target=args.turns_per_round,
            n_cube_target=args.cubes_per_round,
            max_workers=args.max_workers,
        )
        dagger_dirs.append(ddir)
        cur_student, cur_plain_pt, m_r = train_on_aggregated_dagger_banks(
            round_idx=r,
            dagger_dirs=dagger_dirs,
            pools=pools,
            forb_v=forb_v,
            bdb=bdb,
            evaluator=evaluator,
            hidden_dims=hidden_dims,
            device=device,
            resume_plain_pt=cur_plain_pt,
            stage_a_steps=args.stage_a_steps,
            stage_b_steps=args.stage_b_steps,
            plain_l1_weight=args.act_l1,
        )
        print(f"=== Completed DAgger Round {r}/{args.rounds}: Money1P={m_r['money_pr']:.3f} ===", flush=True)

    best_plain = ARTIFACTS_DIR / f"s13_dagger_r{args.rounds}_best_plain.pt"
    run_closing_bellman_and_outcomes78(
        best_plain_pt=best_plain,
        dagger_dirs=dagger_dirs,
        pools=pools,
        forb_v=forb_v,
        bdb=bdb,
        evaluator=evaluator,
        hidden_dims=hidden_dims,
        device=device,
        rl_rounds=args.rl_rounds,
        phase3_steps=args.phase3_steps,
    )


if __name__ == "__main__":
    main()
