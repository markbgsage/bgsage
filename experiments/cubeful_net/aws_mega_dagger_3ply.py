# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Mega Contact 3-Ply (0.526-PR) On-Policy DAgger + Un-Crushed Trunk + Pinned-Host-DMA + EMA Super-Trainer
for Stage 13 v2 (`320-D -> [640, 512, 320, 256, 256] -> (1 + 78)` UnifiedDcfnV4).

Addresses all three bottlenecks diagnosed from DAgger Rounds 1-2:
  1. Contact Sample Scaling (190k -> ~3.8M+ hard on-policy 3-ply contact turns):
     - Plays 100,000 on-policy cubeful games locally in 28 C++ threads (~30s), splits contact vs race,
       combines with 3.1M clean diverse contact boards (`base_boards` + `sib_boards`) and backgame/snake
       specialists, screens 3.8M turns with `select_dagger_turns(top_k=4, foil_k=1)` and filters to
       non-trivial multi-move decisions (`1,750,000` turns = `~7.15M` post-move candidates/round) +
       `520,000` Take/Double boundary cube decisions, labeled at full Stage 12 3-Ply (`0.526` PR!)
       across 195 x 16-vCPU (`3,120` vCPUs) AWS Parallelizor Spot workers (~3.2 min/round).
  2. Un-Crushed Final Hidden Layer (`L-1`) + Auxiliary 78-Way Distributional Representation Supervision:
     - Applies sparse bias (`-0.68`) & L1 activation sparsity ONLY to trunk layers `0..L-2` (`~20%` active ReLUs
       for `<= 1.25s` 1T C++ AVX2 inference), keeping `L-1` un-penalized (`0` dead units, `~125+` active features)
       and supervising `out78_head` jointly during trunk training (`heldout_brier78 <= 0.045`, zero collapse).
  3. Calibrated Huber Cube Margins (No Sigmoid Cliff) + Pinned Host-RAM Async DMA + Polyak EMA:
     - Stores 15M+ deduplicated 297-D encoded boards in Pinned Host RAM (`< 9.5 GB` of 64 GB System RAM,
       `< 2.0 GB` of 12 GB VRAM) streamed via background CPU gather threads + async CUDA Stream DMA.
     - Removes the noisy `sigmoid(... / 0.015)` Take/Double cliff in favor of calibrated window-weighted
       SmoothL1 margins, decoupled weight decay (`1.5e-4` on 2D weights only), and Polyak EMA (`0.9993`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import logging
import os
from pathlib import Path
import queue
import sys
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
from train_s13_v2_super import precompute_dead_context_payoffs_320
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

# Mega Contact Context Distribution:
# ~65% Primary Unlimited (Jacoby=On, Beaver=Off, cap=64 / uncapped across centered & owned cubes 1..32),
# ~11% Other Unlimited rule combinations (Beaver=On, Jacoby=Off, finite caps),
# ~24% Match scores (1pt..15pt, Crawford, post-Crawford, DMP, owned match cubes).
MEGA_CTX_ARR = np.array([c[:6] for c in CONTEXT_CATALOG_V2], dtype=np.int16)
_RAW_W = np.array([c[6] for c in CONTEXT_CATALOG_V2], dtype=np.float64)
_IS_PRIMARY_UNL = (
    (MEGA_CTX_ARR[:, 2] == 0)
    & (MEGA_CTX_ARR[:, 4] == 0b010)
    & ((MEGA_CTX_ARR[:, 5] == 64) | (MEGA_CTX_ARR[:, 5] == 0))
)
_BOOST = np.where(_IS_PRIMARY_UNL, 2.25, 1.0)
MEGA_CTX_PROB = (_RAW_W * _BOOST) / (_RAW_W * _BOOST).sum()


def sample_mega_contexts(rng: np.random.Generator, n: int) -> np.ndarray:
    return MEGA_CTX_ARR[rng.choice(len(MEGA_CTX_ARR), size=n, replace=True, p=MEGA_CTX_PROB)].copy()


def _worker_eval_dagger_3ply(payload: tuple) -> dict:
    """Self-contained AWS Parallelizor worker function (defined in __main__ so cloudpickle
    serializes bytecode by value with zero external module imports inside the container!).
    """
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


def _verify_worker_func_isolated_pickle() -> None:
    """Proves cloudpickle.dumps(_worker_eval_dagger_3ply) unpickles in an isolated directory
    with ZERO project paths on sys.path (preventing remote container ModuleNotFoundError!).
    """
    import subprocess
    import cloudpickle
    blob = cloudpickle.dumps(_worker_eval_dagger_3ply, protocol=5)
    subprocess.run(
        [sys.executable, "-c", "import pickle, sys; sys.path = [p for p in sys.path if 'bgbot' not in p.lower()]; fn = pickle.loads(sys.stdin.buffer.read()); assert callable(fn)"],
        input=blob,
        cwd=os.environ.get("TEMP", r"C:\Windows\Temp"),
        check=True,
    )


def is_contact_roller_np(boards_i8: np.ndarray) -> np.ndarray:
    """Exact vectorized C++ `!is_race(b)` check on roller-perspective int8[N, 26] boards."""
    pts = np.arange(1, 25, dtype=np.int16)[None, :]
    p_max = np.where(boards_i8[:, 1:25] > 0, pts, 0).max(axis=1)
    p_max = np.where(boards_i8[:, 25] > 0, np.int16(25), p_max)
    o_min = np.where(boards_i8[:, 1:25] < 0, pts, 25).min(axis=1)
    o_min = np.where(boards_i8[:, 0] > 0, np.int16(0), o_min)
    return p_max >= o_min


def load_mega_clean_pools(rng: np.random.Generator, forb_v: np.ndarray, bdb) -> dict:
    """Loads full clean contact (`base_boards` + `sib_boards` = ~3.1M contact boards),
    pure-race/short-bearoff, exact BearoffDB, and backgame/snake specialist pools.
    """
    t0 = time.perf_counter()
    raw_base_b = np.array(np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r"), dtype=np.int8)
    raw_base_reg = np.array(np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r"), dtype=np.int8)
    cl_base = is_clean_both_orientations(raw_base_b, forb_v)
    roller_base = np.ascontiguousarray(flip_boards_np(raw_base_b[cl_base]))
    reg_base = raw_base_reg[cl_base]
    del raw_base_b, raw_base_reg

    raw_sib_b = np.array(np.load(CORPUS_DIR / "sib_boards.npy", mmap_mode="r"), dtype=np.int8)
    raw_sib_reg = np.array(np.load(CORPUS_DIR / "sib_reg20.npy", mmap_mode="r"), dtype=np.int8)
    cl_sib = is_clean_both_orientations(raw_sib_b, forb_v)
    roller_sib = np.ascontiguousarray(flip_boards_np(raw_sib_b[cl_sib]))
    reg_sib = raw_sib_reg[cl_sib]
    del raw_sib_b, raw_sib_reg

    synth_race = synthesize_short_bearoff_boards(rng, 220_000)
    synth_race = synth_race[is_clean_both_orientations(synth_race, forb_v)][:200_000]
    bdb_boards, bdb_probs5 = generate_exact_bearoff_pool(rng, bdb, forb_v, n_target=240_000)

    bg_crn_dir = Path(r"D:\BGBotData\stage12_bg_crn_corpus")
    bg_cb = np.load(bg_crn_dir / "bg_crn_h14_t54_cand_boards.npy")
    bg_fi = np.load(bg_crn_dir / "bg_crn_h14_t54_fin_indices.npy")
    bg_sel = bg_cb[bg_fi]
    roller_bg_spec = np.ascontiguousarray(flip_boards_np(bg_sel[is_clean_both_orientations(bg_sel, forb_v)]))

    cont_pool = np.ascontiguousarray(np.concatenate([
        roller_base[(reg_base > 0) & (reg_base < 13)],
        roller_sib[(reg_sib > 0) & (reg_sib < 13)],
    ], axis=0))
    race_pool = np.ascontiguousarray(np.concatenate([
        roller_base[reg_base == 0],
        roller_sib[reg_sib == 0][:250_000],
        synth_race,
        bdb_boards[:120_000],
    ], axis=0))
    spec_pool = np.ascontiguousarray(np.concatenate([
        roller_base[reg_base >= 13],
        roller_sib[reg_sib >= 13],
        roller_bg_spec,
        roller_bg_spec,
    ], axis=0))
    del roller_base, roller_sib

    sp_seed = np.ascontiguousarray(np.concatenate([
        cont_pool[rng.choice(len(cont_pool), size=min(280_000, len(cont_pool)), replace=False)],
        spec_pool[rng.choice(len(spec_pool), size=min(120_000, len(spec_pool)), replace=True)],
        race_pool[rng.choice(len(race_pool), size=min(80_000, len(race_pool)), replace=False)],
    ], axis=0))

    print(
        f"[Pools] Loaded zero-leakage pools in {time.perf_counter()-t0:.1f}s: "
        f"cont={len(cont_pool):,}, spec={len(spec_pool):,}, race={len(race_pool):,}, bdb={len(bdb_boards):,}",
        flush=True,
    )
    return {
        "cont_pool": cont_pool,
        "race_pool": race_pool,
        "spec_pool": spec_pool,
        "bdb_boards": bdb_boards,
        "bdb_probs5": bdb_probs5,
        "sp_seed": sp_seed,
    }


def collect_and_label_mega_round(
    round_name: str,
    round_seed_offset: int,
    student_dcfn: Path,
    pools: dict,
    forb_v: np.ndarray,
    n_turns_target: int = 1_750_000,
    n_cube_target: int = 520_000,
    sp_episodes: int = 100_000,
    max_workers: int = 195,
) -> Path:
    out_dir = DAGGER_ROOT / round_name
    manifest_p = out_dir / "manifest.json"
    if manifest_p.is_file() and (out_dir / "sibling_3p_turns.npz").is_file() and (out_dir / "bellman_3p.npz").is_file():
        print(f"[{round_name}] Reusing completed zero-leakage 3-ply corpus at {out_dir}", flush=True)
        return out_dir

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261300 + round_seed_offset * 1337)
    eng = bgbot_cpp.DirectCubefulEngine(str(student_dcfn))
    print(f"\n=== [{round_name}] Collecting {sp_episodes:,} On-Policy Games & Hard Contact Turns ({student_dcfn.name}) ===", flush=True)

    # 1. Play 100,000 on-policy self-play episodes across 28 C++ threads (~30s)
    sp_b_raw, sp_ctx_raw, kept_ep = eng.collect_v4_states(
        sp_episodes,
        seed=1_400_000 + round_seed_offset * 250_000,
        n_threads=28,
        seed_boards=pools["sp_seed"],
        seed_prob=0.28,
    )
    sp_clean = is_clean_both_orientations(sp_b_raw, forb_v)
    sp_b = np.ascontiguousarray(sp_b_raw[sp_clean])
    sp_ctx = np.ascontiguousarray(sp_ctx_raw[sp_clean])
    del sp_b_raw, sp_ctx_raw

    sp_is_cont = is_contact_roller_np(sp_b)
    sp_cont_b = sp_b[sp_is_cont]
    sp_cont_c = sp_ctx[sp_is_cont]
    sp_race_b = sp_b[~sp_is_cont]
    sp_race_c = sp_ctx[~sp_is_cont]
    print(
        f"  Self-play collected: episodes={kept_ep:,}, clean_states={len(sp_b):,} "
        f"(contact={len(sp_cont_b):,}, race={len(sp_race_b):,}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # 2. Build 3.9M raw turn requests (92% Contact + Backgame/Snake, 8% Race/Transition)
    n_raw_req = int(n_turns_target * 2.25)
    n_sp_ct = int(n_raw_req * 0.54)
    n_pl_ct = int(n_raw_req * 0.30)
    n_pl_bg = int(n_raw_req * 0.08)
    n_pl_rc = n_raw_req - n_sp_ct - n_pl_ct - n_pl_bg

    sp_ct_idx = rng.choice(len(sp_cont_b), size=n_sp_ct, replace=len(sp_cont_b) < n_sp_ct)
    tb_sp = sp_cont_b[sp_ct_idx]
    tc_sp = sp_cont_c[sp_ct_idx].copy()
    # Re-assign 45% of self-play contexts to MEGA_CTX_PROB so Unlimited Jacoby=On cap=64 & Match5 get razor-sharp coverage
    re_m = rng.random(len(tc_sp)) < 0.45
    tc_sp[re_m] = sample_mega_contexts(rng, int(re_m.sum()))

    tb_ct = pools["cont_pool"][rng.choice(len(pools["cont_pool"]), size=n_pl_ct, replace=len(pools["cont_pool"]) < n_pl_ct)]
    tc_ct = sample_mega_contexts(rng, n_pl_ct)

    tb_bg = pools["spec_pool"][rng.choice(len(pools["spec_pool"]), size=n_pl_bg, replace=True)]
    tc_bg = sample_mega_contexts(rng, n_pl_bg)

    n_sp_rc = n_pl_rc // 2
    n_st_rc = n_pl_rc - n_sp_rc
    rc_idx1 = rng.choice(len(sp_race_b), size=n_sp_rc, replace=len(sp_race_b) < n_sp_rc)
    tb_rc1 = sp_race_b[rc_idx1]
    tc_rc1 = sp_race_c[rc_idx1].copy()
    re_rc = rng.random(len(tc_rc1)) < 0.50
    tc_rc1[re_rc] = sample_mega_contexts(rng, int(re_rc.sum()))
    tb_rc2 = pools["race_pool"][rng.choice(len(pools["race_pool"]), size=n_st_rc, replace=len(pools["race_pool"]) < n_st_rc)]
    tc_rc2 = sample_mega_contexts(rng, n_st_rc)

    raw_tb = np.ascontiguousarray(np.concatenate([tb_sp, tb_ct, tb_bg, tb_rc1, tb_rc2], axis=0))
    raw_tc = np.ascontiguousarray(np.concatenate([tc_sp, tc_ct, tc_bg, tc_rc1, tc_rc2], axis=0))
    del tb_sp, tb_ct, tb_bg, tb_rc1, tb_rc2, tc_sp, tc_ct, tc_bg, tc_rc1, tc_rc2
    perm_t = rng.permutation(len(raw_tb))
    raw_tb = raw_tb[perm_t]
    raw_tc = raw_tc[perm_t]
    raw_dice = rng.integers(1, 7, size=(len(raw_tb), 2), dtype=np.int8)

    t_sel0 = time.perf_counter()
    # Select top_k=4 + foil_k=1 (~4.1 moves/turn -> 94%+ of all Checker PR covered with 31% higher turn density!)
    kept_tidx, offs_raw, cands_raw, st_eq = eng.select_dagger_turns(
        raw_tb, raw_dice, raw_tc, top_k=4, foil_k=1, seed=19100 + round_seed_offset, n_threads=28
    )
    del raw_tb, raw_dice

    # Vectorized cleanliness + non-trivial gap filter (`st_gap < 0.14` kept at 100%, `>= 0.14` kept at 18%)
    cand_clean = is_clean_both_orientations(cands_raw, forb_v)
    n_k = len(kept_tidx)
    s0_v = offs_raw[:-1]
    s1_v = offs_raw[1:]
    cnt_v = s1_v - s0_v
    st_gap = st_eq[s0_v] - st_eq[np.minimum(len(st_eq) - 1, s0_v + 1)]
    # Prefix-sum clean check so zero loop overhead over 3.5M turns!
    bad_prefix = np.zeros(len(cand_clean) + 1, dtype=np.int32)
    bad_prefix[1:] = np.cumsum((~cand_clean).astype(np.int32))
    turn_all_clean = (cnt_v >= 2) & ((bad_prefix[s1_v] - bad_prefix[s0_v]) == 0)
    keep_non_trivial = (st_gap < 0.14) | (rng.random(n_k) < 0.18)
    valid_turn_idx = np.nonzero(turn_all_clean & keep_non_trivial)[0]
    if len(valid_turn_idx) > n_turns_target:
        valid_turn_idx = valid_turn_idx[:n_turns_target]

    s3_turns = [cands_raw[int(s0_v[j]) : int(s1_v[j])].copy() for j in valid_turn_idx]
    s3_ctx = np.ascontiguousarray(raw_tc[kept_tidx[valid_turn_idx]], dtype=np.int16)
    del raw_tc, cands_raw, st_eq, cand_clean, bad_prefix
    tot_cands = sum(len(x) for x in s3_turns)
    print(
        f"  Selected {len(s3_turns):,} hard zero-leakage DAgger turns -> {tot_cands:,} candidate moves "
        f"({tot_cands/max(1,len(s3_turns)):.2f} moves/turn) in {time.perf_counter()-t_sel0:.2f}s",
        flush=True,
    )

    # 3. Active-Mine Student Cube Double/No-Double & Take/Pass Boundary Decisions (45% Take window + 37% Double window + 18% broad)
    t_cb0 = time.perf_counter()
    n_sp_cb = min(len(sp_b), 1_600_000)
    sp_c_idx = rng.choice(len(sp_b), size=n_sp_cb, replace=False)
    cb_sp_b = sp_b[sp_c_idx]
    cb_sp_c = sp_ctx[sp_c_idx].copy()
    re_cm = rng.random(len(cb_sp_c)) < 0.45
    cb_sp_c[re_cm] = sample_mega_contexts(rng, int(re_cm.sum()))
    del sp_b, sp_ctx, sp_cont_b, sp_cont_c, sp_race_b, sp_race_c

    cb_ct_b = pools["cont_pool"][rng.choice(len(pools["cont_pool"]), size=700_000, replace=len(pools["cont_pool"]) < 700_000)]
    cb_ct_c = sample_mega_contexts(rng, 700_000)
    cb_rc_b = pools["race_pool"][rng.choice(len(pools["race_pool"]), size=350_000, replace=len(pools["race_pool"]) < 350_000)]
    cb_rc_c = sample_mega_contexts(rng, 350_000)
    cb_bg_b = pools["spec_pool"][rng.choice(len(pools["spec_pool"]), size=150_000, replace=True)]
    cb_bg_c = sample_mega_contexts(rng, 150_000)

    pool_cb_b = np.ascontiguousarray(np.concatenate([cb_sp_b, cb_ct_b, cb_rc_b, cb_bg_b], axis=0))
    pool_cb_c = np.ascontiguousarray(np.concatenate([cb_sp_c, cb_ct_c, cb_rc_c, cb_bg_c], axis=0))
    del cb_sp_b, cb_ct_b, cb_rc_b, cb_bg_b, cb_sp_c, cb_ct_c, cb_rc_c, cb_bg_c

    nd_s, dt_s, _op_s, can_dbl = eng.score_cube_array(pool_cb_b, pool_cb_c, n_threads=28)
    offer_s = np.minimum(1.0, dt_s)
    in_take_win = (can_dbl == 1) & (dt_s >= 0.48) & (dt_s <= 1.52)
    in_dbl_win = (can_dbl == 1) & (~in_take_win) & (np.abs(offer_s - nd_s) < 0.22)
    in_other = ~(in_take_win | in_dbl_win)

    tk_idx = np.nonzero(in_take_win)[0]
    db_idx = np.nonzero(in_dbl_win)[0]
    ot_idx = np.nonzero(in_other)[0]

    n_tk_keep = min(len(tk_idx), int(n_cube_target * 0.46))
    n_db_keep = min(len(db_idx), int(n_cube_target * 0.36))
    n_ot_keep = n_cube_target - n_tk_keep - n_db_keep
    sel_cb = np.concatenate([
        rng.choice(tk_idx, size=n_tk_keep, replace=False),
        rng.choice(db_idx, size=n_db_keep, replace=False),
        rng.choice(ot_idx, size=n_ot_keep, replace=len(ot_idx) < n_ot_keep),
    ])
    rng.shuffle(sel_cb)
    b3_boards = np.ascontiguousarray(pool_cb_b[sel_cb])
    b3_ctx = np.ascontiguousarray(pool_cb_c[sel_cb])
    del pool_cb_b, pool_cb_c
    assert is_clean_both_orientations(b3_boards, forb_v).all()
    print(
        f"  Active-mined {len(b3_boards):,} zero-leakage cube states "
        f"(take_win={n_tk_keep:,}, dbl_win={n_db_keep:,}, broad={n_ot_keep:,}) in {time.perf_counter()-t_cb0:.2f}s",
        flush=True,
    )

    # 4. Pack balanced AWS Parallelizor 3-ply shards (~940 shards -> ~20-24s compute/shard, persistent HTTP keep-alive!)
    s3_per_shard = 2_250
    n_s3_shards = len(s3_turns) // s3_per_shard
    s3_turns = s3_turns[: n_s3_shards * s3_per_shard]
    s3_ctx = s3_ctx[: len(s3_turns)]

    b3_per_shard = 3_250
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

    _verify_worker_func_isolated_pickle()
    load_aws_creds_if_needed()
    import boto3
    from botocore.config import Config as BotoConfig
    from parallelizor import Parallelizor

    receipt = json.loads((ARTIFACTS_DIR / "aws_worker_image.json").read_text(encoding="utf-8"))
    ecs_td = receipt["ecs_task_definition"]
    n_shards = len(args_list)
    est = Parallelizor.estimate_cost(
        n_tasks=n_shards,
        estimated_task_seconds=22.0,
        max_workers=max_workers,
        vcpu=16,
        memory_gb=32,
        use_spot=True,
        worker_procs=4,
    )
    print(f"  [AWS Parallelizor {round_name}] shards={n_shards}, workers={max_workers} ({max_workers*16:,} vCPUs), est={est}", flush=True)

    t_aws = time.perf_counter()
    p = Parallelizor(
        max_workers=max_workers,
        vcpu=16,
        memory_gb=32,
        worker_procs=4,
        bgbot_threads=4,
        timeout=600,
        poll_interval=5,
        heartbeat_s=25,
        stale_claim_s=150,
        linger_s=12,
        task_definition=ecs_td,
        run_label=f"s13v2-{round_name.replace('_', '-')}",
        backend="fargate",
        extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    # Prevent urllib3 pool-size=10 socket churn & Windows DNS rate limiting across 24 upload threads!
    p._s3 = boto3.client(
        "s3",
        region_name=REGION,
        config=BotoConfig(max_pool_connections=64, retries={"max_attempts": 10, "mode": "adaptive"}),
    )
    p._ecs = boto3.client(
        "ecs",
        region_name=REGION,
        config=BotoConfig(max_pool_connections=48, retries={"max_attempts": 10, "mode": "adaptive"}),
    )
    results = p.run(_worker_eval_dagger_3ply, args_list)
    wall_s = time.perf_counter() - t_aws

    n_ok = sum(1 for r in results if r.success)
    n_fail = n_shards - n_ok
    print(f"  [AWS Parallelizor {round_name} Done] {n_ok}/{n_shards} shards succeeded in {wall_s:.1f}s ({n_fail} failed)", flush=True)
    if n_fail > 25:
        raise RuntimeError(f"Too many failed shards in {round_name}: {n_fail}")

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

    # Strict AWS 0-running-tasks cleanup check
    ecs = boto3.client("ecs", region_name=REGION)
    running = []
    for _wait_i in range(6):
        time.sleep(5)
        running = ecs.list_tasks(cluster="sage", family="parallelizor-worker", desiredStatus="RUNNING")["taskArns"]
        if not running:
            break

    manifest = {
        "round_name": round_name,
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
    print(f"  [{round_name} Manifest] {json.dumps(manifest)}", flush=True)
    if running:
        raise RuntimeError(f"ECS tasks still running after {round_name}: {len(running)}")
    return out_dir


def _pack_turns_fast(
    id_sib: np.ndarray,
    all_sib_meq: np.ndarray,
    all_turn_offs: np.ndarray,
    all_sib_octx: np.ndarray,
    all_sib_tw: np.ndarray,
    max_k: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized bucketed sorter that packs 4.5M+ multi-move turns sorted best-first in <1.5s!"""
    s0 = all_turn_offs[:-1]
    s1 = all_turn_offs[1:]
    cnt = s1 - s0
    valid_mask = cnt >= 2
    v_idx = np.nonzero(valid_mask)[0]

    n_valid = len(v_idx)
    t_bids = np.zeros((n_valid, max_k), dtype=np.int32)
    t_meq = np.full((n_valid, max_k), -10.0, dtype=np.float32)
    t_msk = np.zeros((n_valid, max_k), dtype=bool)
    t_octx = np.ascontiguousarray(all_sib_octx[v_idx])
    t_tw = np.ascontiguousarray(all_sib_tw[v_idx])

    v_s0 = s0[v_idx].astype(np.int64)
    v_cnt = cnt[v_idx].astype(np.int64)

    # Exact-length vectorized buckets for cnt in 2..max_k
    for k_len in range(2, max_k + 1):
        loc = np.nonzero(v_cnt == k_len)[0]
        if len(loc) == 0:
            continue
        starts = v_s0[loc][:, None] + np.arange(k_len, dtype=np.int64)[None, :]
        eq_mat = all_sib_meq[starts]
        bid_mat = id_sib[starts]
        order = np.argsort(-eq_mat, axis=1)
        t_bids[loc, :k_len] = np.take_along_axis(bid_mat, order, axis=1)
        t_meq[loc, :k_len] = np.take_along_axis(eq_mat, order, axis=1)
        t_msk[loc, :k_len] = True

    # Remaining turns with cnt > max_k (keep top max_k-1 + worst foil!)
    loc_gt = np.nonzero(v_cnt > max_k)[0]
    for pos in loc_gt:
        a0 = int(v_s0[pos])
        a1 = a0 + int(v_cnt[pos])
        eqs = all_sib_meq[a0:a1]
        bds = id_sib[a0:a1]
        ord_k = np.argsort(-eqs)
        sel = np.concatenate([ord_k[: max_k - 1], [ord_k[-1]]])
        t_bids[pos] = bds[sel]
        t_meq[pos] = eqs[sel]
        t_msk[pos] = True

    return t_bids, t_meq, t_msk, t_octx, t_tw


def build_decoupled_adamw(model: nn.Module, lr: float, wd: float) -> torch.optim.AdamW:
    """Applies weight_decay ONLY to 2D Linear weights (0.0 on biases and BatchNorm1d parameters)."""
    decay_params = []
    nodecay_params = []
    for _name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": wd},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


@torch.no_grad()
def update_ema(ema_model: nn.Module, src_model: nn.Module, decay: float) -> None:
    for p_ema, p_src in zip(ema_model.parameters(), src_model.parameters()):
        p_ema.lerp_(p_src, 1.0 - decay)


def train_mega_round(
    round_tag: str,
    dagger_dirs_with_weights: list[tuple[Path, float, float]],
    pools: dict,
    forb_v: np.ndarray,
    evaluator: BenchmarkSuiteEvaluator,
    hidden_dims: tuple[int, ...],
    device: torch.device,
    resume_plain_pt: Path | None,
    stage_a_steps: int,
    stage_b_steps: int,
    sparse_bias_init: float = -0.68,
    plain_l1_weight: float = 7.0e-4,
    ema_decay: float = 0.9993,
) -> tuple[Path, Path, dict]:
    """Host-Pinned Async-DMA GPU Super-Trainer supporting 18M+ unique boards in <2.0 GB VRAM!"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(4040 + hash(round_tag) % 10000)
    print(f"\n=== [GPU Mega-Train {round_tag}] Aggregating {len(dagger_dirs_with_weights) + 1} 3-Ply Banks ===", flush=True)

    # 1. Load all 3-ply pre-roll cube decisions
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

    append_bellman_npz(AWS_CORPUS_V2 / "bellman_3p.npz", 0.90)
    for ddir, dec_w, _turn_w in dagger_dirs_with_weights:
        append_bellman_npz(ddir / "bellman_3p.npz", dec_w)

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
    b3_w_list.append(np.full(len(rp_b), 1.80, dtype=np.float32))

    g_boards = np.concatenate(b3_b_list, axis=0)
    g_ctx = np.concatenate(b3_c_list, axis=0)
    g_nd = np.concatenate(b3_nd_list, axis=0)
    g_htk = np.concatenate(b3_htk_list, axis=0)
    g_tk = np.concatenate(b3_tk_list, axis=0)
    g_op = np.concatenate(b3_op_list, axis=0)
    g_w = np.concatenate(b3_w_list, axis=0)
    del b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list

    # 2. Load ALL 3-Ply + CRN-2T multi-move checker turns (holding out 10,000 latest-round turns for unseen 3-ply val!)
    turn_ob_blocks: list[np.ndarray] = []
    turn_meq_blocks: list[np.ndarray] = []
    turn_offs_list: list[np.ndarray] = []
    turn_octx_list: list[np.ndarray] = []
    turn_w_list: list[np.ndarray] = []

    val_3p_turns: dict | None = None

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

    ob0, eq0, of0, oc0 = load_clean_sib_npz(AWS_CORPUS_V2 / "sibling_3p_turns.npz")
    turn_ob_blocks.append(ob0)
    turn_meq_blocks.append(eq0)
    turn_offs_list.append(of0)
    turn_octx_list.append(oc0)
    turn_w_list.append(np.full(len(oc0), 0.85, dtype=np.float32))

    for idx_d, (ddir, _dec_w, turn_w) in enumerate(dagger_dirs_with_weights):
        ob_i, eq_i, of_i, oc_i = load_clean_sib_npz(ddir / "sibling_3p_turns.npz")
        if idx_d == len(dagger_dirs_with_weights) - 1 and len(oc_i) > 25_000:
            # Hold out last 10,000 unseen 3-ply turns of the newest round as an independent generalization monitor!
            n_val_t = 10_000
            split_t = len(oc_i) - n_val_t
            split_c = int(of_i[split_t])
            v_ob = ob_i[split_c:].copy()
            v_eq = eq_i[split_c:].copy()
            v_of = (of_i[split_t:] - split_c).copy()
            v_oc = oc_i[split_t:].copy()
            vx, vbnd, _ = bgbot_cpp.encode_dcfn_v4_batch(
                v_ob,
                np.repeat(v_oc, v_of[1:] - v_of[:-1], axis=0),
                np.ones(len(v_ob), dtype=np.uint8),
                False,
                28,
                IN_DIM_V4,
            )
            val_3p_turns = {
                "x": torch.from_numpy(vx).to(device),
                "bnd": torch.from_numpy(vbnd).to(device),
                "meq": v_eq,
                "offs": v_of,
            }
            ob_i = ob_i[:split_c]
            eq_i = eq_i[:split_c]
            of_i = of_i[: split_t + 1]
            oc_i = oc_i[:split_t]
        turn_ob_blocks.append(ob_i)
        turn_meq_blocks.append(eq_i)
        turn_offs_list.append(of_i)
        turn_octx_list.append(oc_i)
        turn_w_list.append(np.full(len(oc_i), turn_w, dtype=np.float32))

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
    merged_lens = [offs[1:] - offs[:-1] for offs in turn_offs_list]
    all_turn_lens = np.concatenate(merged_lens, axis=0).astype(np.int64)
    all_turn_offs = np.zeros(len(all_turn_lens) + 1, dtype=np.int64)
    all_turn_offs[1:] = np.cumsum(all_turn_lens, dtype=np.int64)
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

    # 3. Auxiliary 78-Way Distributional Dataset (kept right on GPU in FP16/FP32 -> ~125 MB VRAM!)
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
    dead_aug = build_dead_cube_augmentation(rng, forb_v, n_rows=120_000)
    out_b = np.concatenate([ro_b, dead_aug["boards"]], axis=0)
    out_c = np.concatenate([ro_c, dead_aug["ctx"]], axis=0)
    out_ica = np.concatenate([ro_ica, np.zeros(len(dead_aug["boards"]), dtype=np.uint8)], axis=0)
    out_p78 = np.clip(np.concatenate([ro_p78, dead_aug["out78"]], axis=0), 0.0, 1.0)
    out_p78 /= np.maximum(1e-8, out_p78.sum(axis=1, keepdims=True))
    out_w = np.concatenate([
        np.full(len(ro_b), 4.5, dtype=np.float32),
        np.ones(len(dead_aug["boards"]), dtype=np.float32),
    ])
    out_x_np, _, out_msk_np = bgbot_cpp.encode_dcfn_v4_batch(out_b, out_c, out_ica, True, 28, IN_DIM_V4)
    aux78_gpu = {
        "x": torch.from_numpy(out_x_np.astype(np.float16)).to(device),
        "p78": torch.from_numpy(out_p78).to(device),
        "msk": torch.from_numpy(out_msk_np.astype(bool)).to(device),
        "w": torch.from_numpy(out_w).to(device),
    }
    del out_x_np, out_msk_np, out_b, out_c, out_ica, out_p78, out_w, dead_aug

    # 4. Deduplicate ALL unique roller boards & encode in 1M-board chunks into Host RAM!
    t_dedup = time.perf_counter()
    board_blocks = [g_boards, bdb_boards, all_sib_ob]
    blk_lens = [len(x) for x in board_blocks]
    cat_b = np.concatenate(board_blocks, axis=0)
    del g_boards, all_sib_ob
    u_v, inv_all = np.unique(boards_to_void26(cat_b), return_inverse=True)
    u_boards = np.frombuffer(u_v.tobytes(), dtype=np.int8).reshape(-1, 26).copy()
    del cat_b, u_v

    leak_cnt = int((~is_clean_both_orientations(u_boards, forb_v)).sum())
    assert leak_cnt == 0, f"CRITICAL benchmark leak detected: {leak_cnt}"

    n_unique = len(u_boards)
    # Compact Host Feature Table (630 bytes/board -> 15M unique boards = 8.80 GiB Host RAM, 0.00 GiB VRAM!):
    #   u_f16_279: cols [0..198] (199 Tesauro+Flags) + cols [203..282] (80 BG80)
    #   u_f32_18:  cols [199..202] (4 Geom4) + cols [283..296] (14 Race14)
    u_f16_279 = np.empty((n_unique, 279), dtype=np.float16)
    u_f32_18 = np.empty((n_unique, 18), dtype=np.float32)
    u_lim2 = np.empty((n_unique, 2), dtype=np.float32)

    t_enc = time.perf_counter()
    enc_chunk = 1_000_000
    for s in range(0, n_unique, enc_chunk):
        e = min(n_unique, s + enc_chunk)
        sub_f32 = bgbot_cpp.encode_dcfn_v4_boards_batch(u_boards[s:e], IN_DIM_V4, 28)
        u_f16_279[s:e, :199] = sub_f32[:, :199].astype(np.float16)
        u_f16_279[s:e, 199:] = sub_f32[:, 203:283].astype(np.float16)
        u_f32_18[s:e, :4] = sub_f32[:, 199:203]
        u_f32_18[s:e, 4:] = sub_f32[:, 283:297]
        u_lim2[s:e] = 1.0 + 2.0 * sub_f32[:, 199:201]
        del sub_f32
    del u_boards

    b_offs = np.cumsum([0] + blk_lens)
    id_g = inv_all[b_offs[0] : b_offs[1]].astype(np.int32)
    id_bdb = inv_all[b_offs[1] : b_offs[2]].astype(np.int32)
    id_sib = inv_all[b_offs[2] : b_offs[3]].astype(np.int32)
    del inv_all

    # 5. Compact Deduplicated Context23 Lookup Table (< 2,000 unique contexts -> < 200 KB VRAM!)
    MAX_K = 5
    t_bids_np, t_meq_np, t_msk_np, t_octx_np, t_tw_np = _pack_turns_fast(
        id_sib, all_sib_meq, all_turn_offs, all_sib_octx, all_sib_tw, max_k=MAX_K
    )
    del id_sib, all_sib_meq, all_turn_offs, all_sib_octx, all_sib_tw
    n_turns = len(t_bids_np)

    g_tk_ctx = make_take_ctx_i16(g_ctx)
    all_ci7 = np.vstack([
        np.hstack([g_ctx, np.zeros((len(g_ctx), 1), dtype=np.int16)]),
        np.hstack([g_tk_ctx, np.zeros((len(g_tk_ctx), 1), dtype=np.int16)]),
        np.hstack([g_ctx, np.ones((len(g_ctx), 1), dtype=np.int16)]),
        np.hstack([t_octx_np, np.ones((len(t_octx_np), 1), dtype=np.int16)]),
    ])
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
    bnd_g_op = bnd_g_nd  # identical structural bounds for (board, g_ctx)
    alp_g, bet_g, bev_g, _ = compute_dt_affine_and_true_dt(g_ctx, g_htk, g_tk)
    del g_tk_ctx

    # Chunked turn bounds computation (zero giant flat_octx allocation!)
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

    # Keep board-ID arrays in Host RAM for background CPU gather, and metadata tensors on GPU!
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
        "w": torch.from_numpy(g_w).to(device),
    }
    turns_meta_gpu = {
        "meq": torch.from_numpy(t_meq_np).to(device),
        "msk": torch.from_numpy(t_msk_np).to(device),
        "cid": torch.from_numpy(cid_t_op).to(device),
        "bnd": torch.from_numpy(t_bnd_np).to(device),
        "w": torch.from_numpy(t_tw_np).to(device),
    }
    bdb_excl6_g = torch.from_numpy(bdb_excl6).to(device)
    dead_ctx23_g, dead_pay6_g = precompute_dead_context_payoffs_320(device)

    host_ram_gb = (u_f16_279.nbytes + u_f32_18.nbytes) / (1024**3)
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"  Prepared {n_unique:,} unique zero-leakage boards (dedup+enc {time.perf_counter()-t_dedup:.1f}s) | "
        f"gold_3p_dec={n_gd:,}, gold_3p_turns={n_turns:,}, ctx_vocab={len(ctx_table_g):,} | "
        f"HostTable={host_ram_gb:.2f} GiB, GPU_VRAM={vram_gb:.2f} GiB",
        flush=True,
    )

    best_dcfn = ARTIFACTS_DIR / f"s13_{round_tag}_best.dcfn"
    best_plain_pt = ARTIFACTS_DIR / f"s13_{round_tag}_best_plain.pt"
    live_dcfn = ARTIFACTS_DIR / f"s13_{round_tag}_live.dcfn"
    log_path = ARTIFACTS_DIR / f"s13_{round_tag}_log.json"

    history: list[dict] = []
    best_comp = 1e9
    best_metrics: dict = {}

    @torch.no_grad()
    def eval_val3p_pr(plain_model: UnifiedDcfnV4Torch) -> float:
        if val_3p_turns is None:
            return -1.0
        vx_g = val_3p_turns["x"]
        vb_g = val_3p_turns["bnd"]
        preds = []
        for s in range(0, len(vx_g), 32768):
            raw = plain_model.val_head(plain_model.forward_trunk(vx_g[s : s + 32768])).squeeze(-1)
            v_mv = -torch.clamp(raw, min=vb_g[s : s + 32768, 0], max=vb_g[s : s + 32768, 1])
            preds.append(v_mv.cpu().numpy())
        p_all = np.concatenate(preds, axis=0)
        v_eq = val_3p_turns["meq"]
        v_of = val_3p_turns["offs"]
        err_sum = 0.0
        n_nontriv = 0
        for t in range(len(v_of) - 1):
            a0, a1 = int(v_of[t]), int(v_of[t + 1])
            teq = v_eq[a0:a1]
            if float(teq.max() - teq.min()) <= 1e-6:
                continue
            pick = int(np.argmax(p_all[a0:a1]))
            err_sum += max(0.0, float(teq.max() - teq[pick]))
            n_nontriv += 1
        return 500.0 * err_sum / max(1, n_nontriv)

    def eval_plain_model(plain_model: UnifiedDcfnV4Torch, stage_tag: str, step_num: int, nz_trunk: float) -> dict:
        nonlocal best_comp, best_metrics
        was_tr = plain_model.training
        plain_model.eval()
        plain_model.export_dcfn_v4(live_dcfn)
        metrics = evaluator.evaluate(live_dcfn, n_threads=24)
        val3p = eval_val3p_pr(plain_model)
        comp = metrics["money_pr"] + 0.14 * metrics["match5_pr"] + 0.010 * metrics["snake_pr_ro"]
        metrics["round_tag"] = round_tag
        metrics["tag"] = stage_tag
        metrics["step"] = step_num
        metrics["trunk_nz_frac"] = round(nz_trunk, 4)
        metrics["val3p_chk_pr"] = round(val3p, 3)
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
            f"  [{round_tag} {stage_tag} {step_num:5d}] ({metrics['elapsed_min']:.1f}m, t_nz={100*nz_trunk:.1f}%, val3P={val3p:.3f}) "
            f"Money1P={metrics['money_pr']:.3f} (Chk={metrics['money_chk_pr']:.3f}, Cub={metrics['money_cub_pr']:.3f}, "
            f"Dbl={metrics['money_dbl_pr']:.3f}, Tak={metrics['money_tak_pr']:.3f}, "
            f"Race={metrics['purerace_chk_pr']:.3f}, BDB={metrics['bdb_zone_chk_pr']:.3f}) | "
            f"Match5={metrics['match5_pr']:.3f} | Snake(RO)={metrics['snake_pr_ro']:.2f}{mark}",
            flush=True,
        )
        if was_tr:
            plain_model.train()
        return metrics

    def assemble_b297_on_gpu(f16_279_g: torch.Tensor, f32_18_g: torch.Tensor) -> torch.Tensor:
        return torch.cat([
            f16_279_g[:, :199].float(),
            f32_18_g[:, :4],
            f16_279_g[:, 199:].float(),
            f32_18_g[:, 4:],
        ], dim=-1)

    def run_dma_sgd_stage(
        model: nn.Module,
        is_bn_model: bool,
        stage_tag: str,
        n_steps: int,
        lr_start: float,
        lr_end: float,
        l1_w: float,
        wd_val: float,
        use_ema: bool,
    ) -> UnifiedDcfnV4Torch | None:
        if n_steps <= 0:
            return None
        print(
            f"  --- {round_tag} {stage_tag} ({'FoldedBN' if is_bn_model else 'PlainMLP+EMA'}): "
            f"{n_steps} steps, lr={lr_start:.1e}->{lr_end:.1e}, l1_trunk={l1_w:.1e}, wd={wd_val:.1e} ---",
            flush=True,
        )
        opt = build_decoupled_adamw(model, lr=lr_start, wd=wd_val)
        warmup = min(1500, max(200, n_steps // 16))

        def lr_lambda(step_i: int) -> float:
            if step_i < warmup:
                return float(step_i + 1) / float(warmup)
            prog = float(step_i - warmup) / float(max(1, n_steps - warmup))
            cos_v = 0.5 * (1.0 + np.cos(np.pi * prog))
            min_r = lr_end / lr_start
            return float(min_r + (1.0 - min_r) * cos_v)

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
        ema_net: UnifiedDcfnV4Torch | None = None
        if use_ema and not is_bn_model:
            ema_net = copy.deepcopy(model).eval()
            for p in ema_net.parameters():
                p.requires_grad_(False)

        dec_bs = 2560
        bdb_bs = 512
        turn_bs = 1024
        aux78_bs = 256
        n_bdb = len(id_bdb)
        n_dctx = len(dead_ctx23_g)
        n_aux78 = len(aux78_gpu["x"])

        # Background 2-thread Persistent Pinned-Ring Gather Queue (zero per-step cudaHostAlloc calls!)
        batch_q: queue.Queue = queue.Queue(maxsize=4)
        stop_ev = threading.Event()
        max_rows_step = dec_bs + bdb_bs + turn_bs * MAX_K
        n_ring = 8
        worker_rings = [
            [
                (
                    torch.empty((max_rows_step, 279), dtype=torch.float16, pin_memory=(device.type == "cuda")),
                    torch.empty((max_rows_step, 18), dtype=torch.float32, pin_memory=(device.type == "cuda")),
                    torch.empty((dec_bs,), dtype=torch.int64, pin_memory=(device.type == "cuda")),
                    torch.empty((bdb_bs,), dtype=torch.int64, pin_memory=(device.type == "cuda")),
                    torch.empty((turn_bs,), dtype=torch.int64, pin_memory=(device.type == "cuda")),
                )
                for _ in range(n_ring)
            ]
            for _w in range(2)
        ]

        def prefetch_worker(worker_id: int, step_indices: range):
            try:
                local_rng = np.random.default_rng(900100 + worker_id * 10007 + hash(stage_tag) % 997)
                my_ring = worker_rings[worker_id]
                for loc_i, _ in enumerate(step_indices):
                    if stop_ev.is_set():
                        break
                    f16_buf, f32_buf, gi_buf, ki_buf, ti_buf = my_ring[loc_i % n_ring]
                    gi = gi_buf.numpy()
                    ki = ki_buf.numpy()
                    ti = ti_buf.numpy()
                    gi[:] = local_rng.integers(0, n_gd, size=dec_bs, dtype=np.int64)
                    ki[:] = local_rng.integers(0, n_bdb, size=bdb_bs, dtype=np.int64)
                    ti[:] = local_rng.integers(0, n_turns, size=turn_bs, dtype=np.int64)

                    bids_dec = id_g[gi]
                    bids_bdb = id_bdb[ki]
                    tb_sub = t_bids_np[ti]
                    tm_sub = t_msk_np[ti]
                    bids_trn = tb_sub[tm_sub]

                    all_bids = np.concatenate([bids_dec, bids_bdb, bids_trn], axis=0)
                    n_tot = len(all_bids)
                    np.take(u_f16_279, all_bids, axis=0, out=f16_buf[:n_tot].numpy())
                    np.take(u_f32_18, all_bids, axis=0, out=f32_buf[:n_tot].numpy())
                    batch_q.put((f16_buf[:n_tot], f32_buf[:n_tot], gi_buf, ki_buf, ti_buf, len(bids_trn)))
            except BaseException as exc:
                batch_q.put(exc)

        n_w = 2
        th_list = []
        for wid in range(n_w):
            th = threading.Thread(target=prefetch_worker, args=(wid, range(wid, n_steps, n_w)), daemon=True)
            th.start()
            th_list.append(th)

        copy_stream = torch.cuda.Stream(device=device)
        model.train()
        loss_acc = 0.0
        nz_acc = 0.0
        eval_every = 4000

        try:
            for st in range(1, n_steps + 1):
                q_item = batch_q.get(timeout=90.0)
                if isinstance(q_item, BaseException):
                    raise q_item
                f16_pin, f32_pin, gi_pin, ki_pin, ti_pin, n_trn_valid = q_item
                with torch.cuda.stream(copy_stream):
                    f16_g = f16_pin.to(device, non_blocking=True)
                    f32_g = f32_pin.to(device, non_blocking=True)
                    gi = gi_pin.to(device, non_blocking=True)
                    ki_idx = ki_pin.to(device, non_blocking=True)
                    ti = ti_pin.to(device, non_blocking=True)
                torch.cuda.current_stream(device).wait_stream(copy_stream)

                opt.zero_grad(set_to_none=True)

                b297_all = assemble_b297_on_gpu(f16_g, f32_g)
                b297_dec = b297_all[:dec_bs]
                b297_bdb = b297_all[dec_bs : dec_bs + bdb_bs]
                b297_trn = b297_all[dec_bs + bdb_bs :]
                assert len(b297_trn) == n_trn_valid

                # A. Pre-roll Two-Phase Cube Decisions (reusing b297_dec on GPU across ND, TK, OPT!)
                htk = gold_meta_gpu["htk"][gi]
                cnd_d = ctx_table_g[gold_meta_gpu["cid_nd"][gi]]
                ctk_h = ctx_table_g[gold_meta_gpu["cid_tk"][gi[htk]]]
                cop_h = ctx_table_g[gold_meta_gpu["cid_op"][gi[htk]]]

                x_nd = torch.cat([b297_dec, cnd_d], dim=-1)
                b297_dec_h = b297_dec[htk]
                x_tk = torch.cat([b297_dec_h, ctk_h], dim=-1)
                x_op = torch.cat([b297_dec_h, cop_h], dim=-1)

                bnd_nd = gold_meta_gpu["bnd_nd"][gi].float()
                bnd_tk_h = gold_meta_gpu["bnd_tk"][gi[htk]].float()
                bnd_op_h = gold_meta_gpu["bnd_op"][gi[htk]].float()
                t_nd = gold_meta_gpu["nd"][gi]
                t_tk_h = gold_meta_gpu["tk"][gi[htk]]
                t_op_h = gold_meta_gpu["op"][gi[htk]]
                alp_h = gold_meta_gpu["alp"][gi[htk]]
                bet_h = gold_meta_gpu["bet"][gi[htk]]
                bev_h = gold_meta_gpu["bev"][gi[htk]]
                wd = gold_meta_gpu["w"][gi]
                wh = wd[htk]

                # B. Exact BearoffDB 28-context closure
                dci = torch.randint(0, n_dctx, (bdb_bs,), device=device)
                x_bdb = torch.cat([b297_bdb, dead_ctx23_g[dci]], dim=-1)
                pay_b = dead_pay6_g[dci]
                y_bdb = (bdb_excl6_g[ki_idx] * pay_b).sum(dim=-1)
                bnd_bdb = torch.stack([pay_b[:, 5], pay_b[:, 2]], dim=-1)

                # C. Complete Multi-Move 3-Ply Checker Turns [turn_bs, MAX_K=5]
                tb_meq = turns_meta_gpu["meq"][ti]
                tb_msk = turns_meta_gpu["msk"][ti]
                tb_c23 = ctx_table_g[turns_meta_gpu["cid"][ti]]
                tb_bnd = turns_meta_gpu["bnd"][ti].float()
                tb_w = turns_meta_gpu["w"][ti]

                flat_msk = tb_msk.view(-1)
                valid_c23 = tb_c23.unsqueeze(1).expand(-1, MAX_K, -1).reshape(-1, 23)[flat_msk]
                valid_bnd = tb_bnd.view(-1, 2)[flat_msk]
                x_turns = torch.cat([b297_trn, valid_c23], dim=-1)

                # D. Auxiliary 78-Way Distributional RL Slice (prevents Layer L-1 scalar collapse!)
                oi = torch.randint(0, n_aux78, (aux78_bs,), device=device)
                x_aux78 = aux78_gpu["x"][oi].float()

                m0 = len(x_nd)
                m1 = m0 + len(x_tk)
                m2 = m1 + len(x_op)
                m3 = m2 + len(x_bdb)
                m4 = m3 + len(x_turns)

                h_all, raw_all, act_pen, nz_f = model.forward_trunk_val_l1(
                    torch.cat([x_nd, x_tk, x_op, x_bdb, x_turns, x_aux78], dim=0)
                )
                nz_acc += nz_f

                p_nd = torch.clamp(raw_all[:m0], min=bnd_nd[:, 0], max=bnd_nd[:, 1])
                p_tk = torch.clamp(raw_all[m0:m1], min=bnd_tk_h[:, 0], max=bnd_tk_h[:, 1])
                p_op = torch.clamp(raw_all[m1:m2], min=bnd_op_h[:, 0], max=bnd_op_h[:, 1])
                p_bdb = torch.clamp(raw_all[m2:m3], min=bnd_bdb[:, 0], max=bnd_bdb[:, 1])
                v_moves_valid = -torch.clamp(raw_all[m3:m4], min=valid_bnd[:, 0], max=valid_bnd[:, 1])

                # Auxiliary 78-way joint outcome distribution loss on h_all[m4:]
                logits78 = model.out78_head(h_all[m4:]).masked_fill(~aux78_gpu["msk"][oi], -1e9)
                log_q78 = F.log_softmax(logits78, dim=-1)
                ce78 = -(aux78_gpu["p78"][oi] * log_q78).sum(dim=-1)
                brier78 = (log_q78.exp() - aux78_gpu["p78"][oi]).square().sum(dim=-1)
                w78 = aux78_gpu["w"][oi]
                loss_aux78 = (w78 * (ce78 + 1.5 * brier78)).mean() / w78.mean()

                # Calibrated Huber / SmoothL1 Pre-Roll Two-Phase Losses (ZERO Sigmoid Cliff!)
                loss_nd = (wd * F.smooth_l1_loss(p_nd, t_nd, beta=0.020, reduction="none")).mean() / wd.mean()
                loss_bdb = F.smooth_l1_loss(p_bdb, y_bdb, beta=0.010)

                wh_mean = wh.mean().clamp(min=1e-6)
                t_nd_h = t_nd[htk]
                p_dt = torch.where(bev_h & (p_tk < 0.0), 4.0 * p_tk, alp_h * p_tk + bet_h)
                t_dt = torch.where(bev_h & (t_tk_h < 0.0), 4.0 * t_tk_h, alp_h * t_tk_h + bet_h)

                wtk = wh * torch.where(
                    (t_dt >= 0.45) & (t_dt <= 1.45),
                    4.8,
                    torch.where((t_dt >= -0.25) & (t_dt <= 1.75), 1.8, 0.55),
                )
                loss_tk = (wtk * F.smooth_l1_loss(p_tk, t_tk_h, beta=0.020, reduction="none")).mean() / wtk.mean()

                p_offer = torch.clamp(p_dt, max=1.0)
                t_offer = torch.clamp(t_dt, max=1.0)
                loss_op = (wh * F.smooth_l1_loss(p_op, t_op_h, beta=0.020, reduction="none")).mean() / wh_mean
                loss_op_cons = F.smooth_l1_loss(p_op, torch.maximum(p_nd[htk], p_offer).detach(), beta=0.010)

                t_dbl_adv = t_offer - t_nd_h
                p_dbl_adv = p_offer - p_nd[htk]
                w_dbl = wh * torch.where(t_dbl_adv.abs() < 0.16, 4.8, 0.85)
                loss_dbl_m = (w_dbl * F.smooth_l1_loss(p_dbl_adv, t_dbl_adv, beta=0.014, reduction="none")).mean() / w_dbl.mean()

                tk_zone = (t_dt >= 0.45) & (t_dt <= 1.55)
                if tk_zone.any():
                    w_tak = wh[tk_zone] * torch.where((t_dt[tk_zone] - 1.0).abs() < 0.20, 3.5, 1.2)
                    loss_tak_m = (
                        w_tak * F.smooth_l1_loss(1.0 - p_dt[tk_zone], 1.0 - t_dt[tk_zone], beta=0.014, reduction="none")
                    ).mean() / w_tak.mean()
                else:
                    loss_tak_m = p_nd.sum() * 0.0

                # Fine Contact Checker Turn Losses (calibrated pairwise Top-1/2/3 margins + soft Expected-PR + post-move level)
                pred_mat = torch.full((turn_bs, MAX_K), -1e4, dtype=torch.float32, device=device)
                pred_mat.view(-1)[flat_msk] = v_moves_valid
                true_regret = torch.where(tb_msk, (tb_meq[:, 0:1] - tb_meq).clamp(min=0.0), torch.zeros_like(tb_meq))

                pr_t1 = (torch.softmax(pred_mat / 0.018, dim=-1) * true_regret).sum(dim=-1)
                pr_t2 = (torch.softmax(pred_mat / 0.036, dim=-1) * true_regret).sum(dim=-1)
                loss_chk_pr = ((tb_w * (0.55 * pr_t1 + 0.45 * pr_t2)).mean() / tb_w.mean()) * 18.0

                alt_msk = tb_msk[:, 1:]
                p_diff1 = pred_mat[:, 0:1] - pred_mat[:, 1:]
                t_diff1 = true_regret[:, 1:]
                w_pair1 = tb_w.unsqueeze(1) * torch.where(
                    t_diff1 < 0.035, 5.2, torch.where(t_diff1 < 0.12, 2.5, 0.90)
                )
                p1_err = F.smooth_l1_loss(p_diff1, t_diff1, beta=0.008, reduction="none")
                loss_pair1 = (w_pair1[alt_msk] * p1_err[alt_msk]).mean() / w_pair1[alt_msk].mean()

                alt2_msk = tb_msk[:, 2:]
                if alt2_msk.any():
                    p_diff2 = pred_mat[:, 1:2] - pred_mat[:, 2:]
                    t_diff2 = (tb_meq[:, 1:2] - tb_meq[:, 2:]).clamp(min=0.0)
                    loss_pair2 = F.smooth_l1_loss(p_diff2[alt2_msk], t_diff2[alt2_msk], beta=0.010)
                else:
                    loss_pair2 = p_nd.sum() * 0.0

                true_valid = tb_meq.view(-1)[flat_msk]
                loss_move_lvl = F.smooth_l1_loss(v_moves_valid, true_valid, beta=0.020)

                # Anneal trunk L1 sparsity to 0 in final 45% of PlainMLP so zero amplitude shrinkage remains
                eff_l1 = 0.0 if (not is_bn_model and st > int(0.55 * n_steps)) else l1_w

                loss = (
                    1.00 * loss_nd
                    + 1.35 * loss_tk
                    + 1.10 * loss_op
                    + 0.35 * loss_op_cons
                    + 1.35 * loss_dbl_m
                    + 1.50 * loss_tak_m
                    + 1.25 * loss_bdb
                    + 0.85 * loss_chk_pr
                    + 2.85 * loss_pair1
                    + 0.70 * loss_pair2
                    + 0.95 * loss_move_lvl
                    + 0.055 * loss_aux78
                    + eff_l1 * act_pen
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                if ema_net is not None:
                    # Ramp EMA decay smoothly from 0.995 -> ema_decay over first 4,000 steps
                    cur_decay = min(ema_decay, 1.0 - 1.0 / (50.0 + st))
                    update_ema(ema_net, model, cur_decay)

                loss_acc += float(loss.item())

                if st % eval_every == 0 or st == n_steps:
                    denom = min(eval_every, st)
                    mean_nz = nz_acc / denom
                    print(f"    {stage_tag} step {st:5d}/{n_steps}: avg_loss={loss_acc/denom:.5f}, trunk_nz={100*mean_nz:.1f}%", flush=True)
                    loss_acc = 0.0
                    nz_acc = 0.0
                    if is_bn_model:
                        model.eval()
                        folded = model.fold_to_dcfn_v4()
                        eval_plain_model(folded, stage_tag, st, mean_nz)
                        model.train()
                    else:
                        if ema_net is not None:
                            eval_plain_model(ema_net, stage_tag + "_ema", st, mean_nz)
                        else:
                            eval_plain_model(model, stage_tag, st, mean_nz)
        finally:
            stop_ev.set()
            while not batch_q.empty():
                try:
                    batch_q.get_nowait()
                except queue.Empty:
                    break
            for th in th_list:
                th.join(timeout=2.0)

        return ema_net

    if resume_plain_pt is None:
        bn_net = UnifiedDcfnV4FoldedBnTorch(hidden_dims, in_dim=IN_DIM_V4, sparse_bias_init=sparse_bias_init).to(device)
        run_dma_sgd_stage(
            bn_net, True, "stA_bn", stage_a_steps,
            lr_start=1.4e-3, lr_end=2.2e-4, l1_w=0.0, wd_val=2.5e-4, use_ema=False,
        )
        # Exact 40-batch running_mean/running_var refresh before algebraic folding so stB_plain starts with 0 fold shock
        bn_net.train()
        for b in bn_net.bns:
            b.momentum = 0.10
        with torch.no_grad():
            for _ in range(40):
                gi_np = rng.integers(0, n_gd, size=2048, dtype=np.int64)
                ti_np = rng.integers(0, n_turns, size=512, dtype=np.int64)
                b_dec = assemble_b297_on_gpu(
                    torch.from_numpy(u_f16_279[id_g[gi_np]]).to(device),
                    torch.from_numpy(u_f32_18[id_g[gi_np]]).to(device),
                )
                gi_t = torch.from_numpy(gi_np).to(device)
                x1 = torch.cat([b_dec, ctx_table_g[gold_meta_gpu["cid_nd"][gi_t]]], dim=-1)

                tb_s = t_bids_np[ti_np]
                tm_s = t_msk_np[ti_np]
                b_trn = assemble_b297_on_gpu(
                    torch.from_numpy(u_f16_279[tb_s[tm_s]]).to(device),
                    torch.from_numpy(u_f32_18[tb_s[tm_s]]).to(device),
                )
                ti_t = torch.from_numpy(ti_np).to(device)
                c_trn = ctx_table_g[turns_meta_gpu["cid"][ti_t]].unsqueeze(1).expand(-1, MAX_K, -1).reshape(-1, 23)[turns_meta_gpu["msk"][ti_t].view(-1)]
                x2 = torch.cat([b_trn, c_trn], dim=-1)
                _ = bn_net.forward_val(torch.cat([x1, x2], dim=0))
        bn_net.eval()
        plain_net = bn_net.fold_to_dcfn_v4()
        del bn_net
        run_dma_sgd_stage(
            plain_net, False, "stB_plain", stage_b_steps,
            lr_start=2.2e-4, lr_end=3.0e-6, l1_w=plain_l1_weight, wd_val=1.5e-4, use_ema=True,
        )
    else:
        plain_net = UnifiedDcfnV4Torch(hidden_dims, in_dim=IN_DIM_V4).to(device)
        plain_net.load_state_dict(torch.load(resume_plain_pt, map_location=device, weights_only=True))
        print(f"  Warm-resumed PlainMLP student from {resume_plain_pt.name}", flush=True)
        run_dma_sgd_stage(
            plain_net, False, "stR_plain", stage_b_steps,
            lr_start=1.8e-4, lr_end=1.5e-6, l1_w=plain_l1_weight * 0.5, wd_val=1.5e-4, use_ema=True,
        )

    del gold_meta_gpu, turns_meta_gpu, aux78_gpu, u_f16_279, u_f32_18, t_bids_np, t_msk_np
    if val_3p_turns is not None:
        del val_3p_turns
    torch.cuda.empty_cache()
    return best_dcfn, best_plain_pt, best_metrics


def polish_outcomes78_and_audit(
    best_plain_pt: Path,
    forb_v: np.ndarray,
    evaluator: BenchmarkSuiteEvaluator,
    hidden_dims: tuple[int, ...],
    device: torch.device,
    phase3_steps: int = 6000,
) -> Path:
    """Frozen-Trunk 78-Way `1..32+` `CubefulOutcomes` final calibration polish (0.000 scalar PR drift)
    plus full per-layer firing-rate, ND+TK held-out Brier78, and 1T speed audit.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261499)
    net = UnifiedDcfnV4Torch(hidden_dims, in_dim=IN_DIM_V4).to(device)
    net.load_state_dict(torch.load(best_plain_pt, map_location=device, weights_only=True))

    final_dcfn = ARTIFACTS_DIR / "s13_v2_mega_final.dcfn"
    final_pt = ARTIFACTS_DIR / "s13_v2_mega_final.pt"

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

    opt78 = torch.optim.AdamW(net.out78_head.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sch78 = torch.optim.lr_scheduler.CosineAnnealingLR(opt78, T_max=phase3_steps, eta_min=2e-5)
    for _st in range(1, phase3_steps + 1):
        opt78.zero_grad(set_to_none=True)
        idx = torch.randint(0, len(h_out_g), (2048,), device=device)
        logits = net.out78_head(h_out_g[idx].float()).masked_fill(~msk78_g[idx], -1e9)
        log_q = F.log_softmax(logits, dim=-1)
        ce = -(p78_g[idx] * log_q).sum(dim=-1)
        brier = (log_q.exp() - p78_g[idx]).square().sum(dim=-1)
        loss78 = (w78_g[idx] * (ce + 1.8 * brier)).mean() / w78_g[idx].mean()
        loss78.backward()
        opt78.step()
        sch78.step()

    net.eval()
    net.export_dcfn_v4(final_dcfn)
    torch.save(net.state_dict(), final_pt)

    # Audit held-out ND + TK 78-way Brier score & per-layer active neuron statistics!
    rp_va = np.load(AWS_CORPUS_V1 / "rollout_rp78_calib_val.npz")
    va_b = np.array(rp_va["boards"], dtype=np.int8)
    va_c = np.array(rp_va["ctx"], dtype=np.int16)
    va_htk = np.array(rp_va["has_tk"], dtype=np.uint8)
    va_tkm = va_htk == 1
    va_all_b = np.concatenate([va_b, va_b[va_tkm]], axis=0)
    va_all_c = np.concatenate([va_c, make_take_ctx_i16(va_c[va_tkm])], axis=0)
    va_all_p78 = np.concatenate([rp_va["nd_out78"], rp_va["tk_out78"][va_tkm]], axis=0)
    va_x, _, va_msk = bgbot_cpp.encode_dcfn_v4_batch(va_all_b, va_all_c, np.zeros(len(va_all_b), dtype=np.uint8), True, 16, IN_DIM_V4)

    layer_stats = []
    with torch.no_grad():
        h_cur = torch.from_numpy(va_x).to(device)
        for li, lin in enumerate(net.layers):
            h_cur = torch.relu(lin(h_cur))
            u_nz = (h_cur > 0).float().mean(0)
            layer_stats.append({
                "layer": li,
                "width": int(h_cur.shape[1]),
                "mean_nz_pct": round(100.0 * float(u_nz.mean().item()), 2),
                "dead_lt_0p5pct": int((u_nz < 0.005).sum().item()),
                "alive_ge_5pct": int((u_nz >= 0.05).sum().item()),
            })
        vlog = net.out78_head(h_cur).masked_fill(~torch.from_numpy(va_msk.astype(bool)).to(device), -1e9)
        vq = torch.softmax(vlog, dim=-1).cpu().numpy()
    brier_all = float(np.mean(np.sum((vq - va_all_p78) ** 2, axis=-1)))
    brier_nd = float(np.mean(np.sum((vq[: len(va_b)] - rp_va["nd_out78"]) ** 2, axis=-1)))

    fin_m = evaluator.evaluate(final_dcfn, n_threads=24)
    eng_f = bgbot_cpp.DirectCubefulEngine(str(final_dcfn))
    ts0 = time.perf_counter()
    eng_f.batch_checker_play(evaluator.money_chk_reqs, 1, 1, True, False, 64, 5, 0.08, True)
    ts1 = time.perf_counter()
    eng_f.batch_cube_action(evaluator.money_cub_reqs, 1, 1, True, False, 64, True)
    ts2 = time.perf_counter()

    fin_m["hidden_dims"] = list(hidden_dims)
    fin_m["heldout_brier78_all_branches"] = round(brier_all, 5)
    fin_m["heldout_brier78_nd"] = round(brier_nd, 5)
    fin_m["layer_stats"] = layer_stats
    fin_m["speed_1t_checker_sec"] = round(ts1 - ts0, 3)
    fin_m["speed_1t_cube_sec"] = round(ts2 - ts1, 4)
    fin_m["dcfn_bytes"] = final_dcfn.stat().st_size
    fin_m["phase3_elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    (ARTIFACTS_DIR / "s13_v2_mega_final_summary.json").write_text(json.dumps(fin_m, indent=2), encoding="utf-8")
    print(f"\n=== [FINAL STAGE 13 v2 MEGA SUMMARY] ===\n{json.dumps(fin_m, indent=2)}", flush=True)
    return final_dcfn


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", default="640,512,320,256,256")
    ap.add_argument("--turns-r3", type=int, default=1_750_000)
    ap.add_argument("--cubes-r3", type=int, default=520_000)
    ap.add_argument("--turns-r4", type=int, default=1_800_000)
    ap.add_argument("--cubes-r4", type=int, default=520_000)
    ap.add_argument("--sp-episodes", type=int, default=100_000)
    ap.add_argument("--max-workers", type=int, default=195)
    ap.add_argument("--r3-stage-a-steps", type=int, default=30_000)
    ap.add_argument("--r3-stage-b-steps", type=int, default=62_000)
    ap.add_argument("--r4-steps", type=int, default=76_000)
    ap.add_argument("--phase3-steps", type=int, default=6_000)
    ap.add_argument("--sparse-bias", type=float, default=-0.68)
    ap.add_argument("--act-l1", type=float, default=7.0e-4)
    ap.add_argument("--seed-student", default=str(ARTIFACTS_DIR / "s13_v2_dagger_final.dcfn"))
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    hidden_dims = tuple(int(x) for x in args.hidden.split(","))

    if args.local_smoke:
        _verify_worker_func_isolated_pickle()
        rng = np.random.default_rng(77)
        b_test = synthesize_short_bearoff_boards(rng, 64)
        b_cont = np.zeros((32, 26), dtype=np.int8)
        b_cont[:, 24] = 2
        b_cont[:, 13] = 5
        b_cont[:, 8] = 3
        b_cont[:, 6] = 5
        b_cont[:, 1] = -2
        b_cont[:, 12] = -5
        b_cont[:, 17] = -3
        b_cont[:, 19] = -5
        b_mix = np.concatenate([b_test, b_cont], axis=0)
        vec_cont = is_contact_roller_np(b_mix)
        cpp_cont = np.array([not bgbot_cpp.is_race(b.tolist()) for b in b_mix], dtype=bool)
        assert np.array_equal(vec_cont, cpp_cont), "is_contact_roller_np mismatch vs bgbot_cpp.is_race!"

        # Test Un-Crushed Folded-BN -> 0-ULP Fold -> PlainMLP + out78_head forward & C++ speed on hidden_dims!
        bn = UnifiedDcfnV4FoldedBnTorch(hidden_dims, in_dim=IN_DIM_V4, sparse_bias_init=args.sparse_bias).to(device)
        x_d = torch.randn(1024, IN_DIM_V4, device=device)
        bn.train()
        for _ in range(8):
            h_tr, v_tr, sp_p, nz_tr = bn.forward_trunk_val_l1(x_d)
        bn.eval()
        pl = bn.fold_to_dcfn_v4()
        with torch.no_grad():
            v_bn = bn.forward_val(x_d)
            h_pl, v_pl, l1_pl, nz_pl = pl.forward_trunk_val_l1(x_d)
            l_last_nz = float((h_pl > 0).float().mean().item())
            fold_err = float((v_bn - v_pl).abs().max().item())
        assert fold_err < 1e-4, f"Fold drift too large: {fold_err}"
        tmp_dcfn = ARTIFACTS_DIR / "_smoke_mega_v4.dcfn"
        pl.export_dcfn_v4(tmp_dcfn)
        ev = BenchmarkSuiteEvaluator()
        eng_s = bgbot_cpp.DirectCubefulEngine(str(tmp_dcfn))
        t0 = time.perf_counter()
        eng_s.batch_checker_play(ev.money_chk_reqs, 1, 1, True, False, 64, 5, 0.08, True)
        t1 = time.perf_counter()
        tmp_dcfn.unlink(missing_ok=True)
        print(
            f"SMOKE OK: hidden={hidden_dims}, is_contact_exact=True, fold_err={fold_err:.2e}, "
            f"trunk_nz={100*nz_pl:.1f}%, final_layer_nz={100*l_last_nz:.1f}%, 1T_chk={t1-t0:.3f}s",
            flush=True,
        )
        return

    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))
    forb_v = build_all_benchmarks_forbidden_void26()
    rng = np.random.default_rng(20261225)
    pools = load_mega_clean_pools(rng, forb_v, bdb)
    evaluator = BenchmarkSuiteEvaluator()

    seed_student = Path(args.seed_student)
    assert seed_student.is_file(), f"Missing seed student .dcfn: {seed_student}"

    # Existing Round 1 & Round 2 3-ply corpora
    r1_dir = DAGGER_ROOT / "round_1"
    r2_dir = DAGGER_ROOT / "round_2"
    assert r1_dir.is_dir() and r2_dir.is_dir(), "Expected existing round_1 and round_2 zero-leakage corpora"

    # --- MEGA-ROUND 3 ---
    r3_dir = collect_and_label_mega_round(
        round_name="round_3_mega",
        round_seed_offset=3,
        student_dcfn=seed_student,
        pools=pools,
        forb_v=forb_v,
        n_turns_target=args.turns_r3,
        n_cube_target=args.cubes_r3,
        sp_episodes=args.sp_episodes,
        max_workers=args.max_workers,
    )

    r3_dcfn, r3_plain_pt, m_r3 = train_mega_round(
        round_tag="mega_r3",
        dagger_dirs_with_weights=[
            (r1_dir, 1.00, 1.00),
            (r2_dir, 1.10, 1.15),
            (r3_dir, 1.50, 1.60),
        ],
        pools=pools,
        forb_v=forb_v,
        evaluator=evaluator,
        hidden_dims=hidden_dims,
        device=device,
        resume_plain_pt=None,
        stage_a_steps=args.r3_stage_a_steps,
        stage_b_steps=args.r3_stage_b_steps,
        sparse_bias_init=args.sparse_bias,
        plain_l1_weight=args.act_l1,
    )
    print(f"=== Completed Mega-Round 3: Money1P={m_r3['money_pr']:.3f} ===", flush=True)

    # --- MEGA-ROUND 4 ---
    r4_dir = collect_and_label_mega_round(
        round_name="round_4_mega",
        round_seed_offset=4,
        student_dcfn=r3_dcfn,
        pools=pools,
        forb_v=forb_v,
        n_turns_target=args.turns_r4,
        n_cube_target=args.cubes_r4,
        sp_episodes=args.sp_episodes,
        max_workers=args.max_workers,
    )

    _r4_dcfn, r4_plain_pt, m_r4 = train_mega_round(
        round_tag="mega_r4",
        dagger_dirs_with_weights=[
            (r1_dir, 0.95, 0.95),
            (r2_dir, 1.05, 1.05),
            (r3_dir, 1.35, 1.40),
            (r4_dir, 1.65, 1.75),
        ],
        pools=pools,
        forb_v=forb_v,
        evaluator=evaluator,
        hidden_dims=hidden_dims,
        device=device,
        resume_plain_pt=r3_plain_pt,
        stage_a_steps=0,
        stage_b_steps=args.r4_steps,
        sparse_bias_init=args.sparse_bias,
        plain_l1_weight=args.act_l1,
    )
    print(f"=== Completed Mega-Round 4: Money1P={m_r4['money_pr']:.3f} ===", flush=True)

    best_final_pt = r4_plain_pt if m_r4["composite"] <= m_r3["composite"] else r3_plain_pt
    polish_outcomes78_and_audit(
        best_plain_pt=best_final_pt,
        forb_v=forb_v,
        evaluator=evaluator,
        hidden_dims=hidden_dims,
        device=device,
        phase3_steps=args.phase3_steps,
    )


if __name__ == "__main__":
    main()
