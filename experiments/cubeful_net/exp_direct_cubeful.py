#!/usr/bin/env python3
"""Train & Benchmark Probability-Free DirectCubefulEngine (PureDirectCF, .dcfn) on Existing Data.

Trains and evaluates PureDirectCF (which computes and returns ZERO cubeless probabilities
and uses ZERO BearoffDB or Janowski formulas at runtime) under strict {b, flip(b)} zero
benchmark leakage across:
  1. PureDirectCF_Pop4k       : Trained ONLY on the 4,000 existing true cubeful rollout boards (93k rows)
  2. PureDirectCF_ClampedTake : Broad zero-leakage corpus + Stage-12-style clamped min(1, DT) Take loss
  3. PureDirectCF_Full        : Broad zero-leakage corpus + window-focused unclamped Take/Double loss + CRN sibling consistency
  4. PureDirectCF_Canon1P     : PureDirectCF_Full evaluated with canonical post-move 1P routing vs parent-pinned 1P

Benchmarks all variants alongside Stage 12 (Janowski & Prod 2-Nets) on:
  - 20,000 held-out 5-setting cubeful rollouts (money_on, money_off, match_2_4, match_5_3, match_3_7)
  - All 7 official PR suites (money_17.5k with Contact vs Race/Bearoff split, match5pt_18.3k,
    pasko_2.6k, containment, massive_bg, snake_broad, 21_backgame)
  - Long-match (>25-away) scores (Legacy_Clamp25 vs Analytic_Probit inside PureDirectCF).
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from common_utils import (
    ARTIFACTS_DIR,
    CORPUS_DIR,
    MAIN_BGSAGE,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
    load_benchmark_file,
    native,
    read_jsonl_gz,
    resolve_bgsage_path,
)
from bgsage import batch_cube_action
from bgsage.weights import WeightConfigPair
from direct_cubeful_model import (
    DirectCubefulTorch,
    score_direct_benchmark,
    structural_bounds_py,
    universal_payoff_psi20,
)
from exp2_train_and_eval_pcdovn import exact_outcome_fast
from pcdovn_model import DATA_POP, DEVICE, FC_DIR, FLIP_OWNER_STR, MF_DIR, RT_DIR, outcome_limits_fast

torch.set_num_threads(4)


# Universal 64-context pool spanning all unlimited rules and match lengths/scores (1a..28a)
UNIVERSAL_CONTEXT_POOL = [
    # Unlimited contexts: (owner, cv, a1, a2, craw, jac, bev, cap, off, slp)
    ("centered", 1, 0, 0, False, True,  True,  0),
    ("centered", 1, 0, 0, False, True,  False, 0),
    ("centered", 1, 0, 0, False, False, False, 0),
    ("centered", 1, 0, 0, False, False, True,  0),
    ("player",   2, 0, 0, False, True,  True,  0),
    ("player",   2, 0, 0, False, False, False, 0),
    ("opponent", 2, 0, 0, False, True,  True,  0),
    ("opponent", 2, 0, 0, False, False, False, 0),
    ("player",   4, 0, 0, False, False, True,  0),
    ("opponent", 4, 0, 0, False, False, False, 0),
    ("centered", 1, 0, 0, False, True,  True,  2),
    ("centered", 1, 0, 0, False, False, False, 4),
    ("player",   2, 0, 0, False, False, True,  4),
    ("player",   2, 0, 0, False, False, True,  8),
    ("opponent", 2, 0, 0, False, False, False, 4),
    ("player",   4, 0, 0, False, False, False, 4),  # dead at cap!
    # Match contexts (5pt, 7pt, 11pt, 15pt, 25pt+, Crawford, Post-Crawford, DMP, redoubles)
    ("centered", 1, 1, 1, False, False, False, 0),
    ("centered", 1, 2, 2, False, False, False, 0),
    ("centered", 1, 2, 3, False, False, False, 0),
    ("centered", 1, 3, 2, False, False, False, 0),
    ("centered", 1, 2, 4, False, False, False, 0),
    ("centered", 1, 4, 2, False, False, False, 0),
    ("centered", 1, 2, 5, False, False, False, 0),
    ("centered", 1, 5, 2, False, False, False, 0),
    ("centered", 1, 3, 3, False, False, False, 0),
    ("centered", 1, 3, 4, False, False, False, 0),
    ("centered", 1, 4, 3, False, False, False, 0),
    ("centered", 1, 3, 5, False, False, False, 0),
    ("centered", 1, 5, 3, False, False, False, 0),
    ("centered", 1, 4, 4, False, False, False, 0),
    ("centered", 1, 4, 5, False, False, False, 0),
    ("centered", 1, 5, 4, False, False, False, 0),
    ("centered", 1, 5, 5, False, False, False, 0),
    ("centered", 1, 3, 7, False, False, False, 0),
    ("centered", 1, 7, 3, False, False, False, 0),
    ("centered", 1, 6, 9, False, False, False, 0),
    ("centered", 1, 9, 6, False, False, False, 0),
    ("centered", 1, 11, 11, False, False, False, 0),
    ("centered", 1, 15, 9, False, False, False, 0),
    ("centered", 1, 28, 28, False, False, False, 0),
    # Match Crawford & Post-Crawford
    ("centered", 1, 1, 2, True,  False, False, 0),
    ("centered", 1, 2, 1, True,  False, False, 0),
    ("centered", 1, 1, 4, True,  False, False, 0),
    ("centered", 1, 4, 1, True,  False, False, 0),
    ("centered", 1, 1, 3, False, False, False, 0),
    ("centered", 1, 3, 1, False, False, False, 0),
    ("centered", 1, 1, 5, False, False, False, 0),
    ("centered", 1, 5, 1, False, False, False, 0),
    # Match Owned Cubes (cv=2, cv=4)
    ("player",   2, 3, 4, False, False, False, 0),
    ("opponent", 2, 3, 4, False, False, False, 0),
    ("player",   2, 4, 3, False, False, False, 0),
    ("opponent", 2, 4, 3, False, False, False, 0),
    ("player",   2, 4, 5, False, False, False, 0),
    ("opponent", 2, 4, 5, False, False, False, 0),
    ("player",   2, 5, 4, False, False, False, 0),
    ("opponent", 2, 5, 4, False, False, False, 0),
    ("player",   2, 5, 5, False, False, False, 0),
    ("opponent", 2, 5, 5, False, False, False, 0),
    ("player",   2, 3, 5, False, False, False, 0),
    ("opponent", 2, 5, 3, False, False, False, 0),
    ("player",   2, 6, 7, False, False, False, 0),
    ("opponent", 2, 7, 6, False, False, False, 0),
    ("player",   4, 7, 7, False, False, False, 0),
    ("opponent", 4, 7, 7, False, False, False, 0),
]


def stake_map_params(cv: int, a1: int, a2: int, craw: bool) -> tuple[float, float]:
    if a1 <= 0 or a2 <= 0:
        return (0.0, 2.0)
    mwc0 = native.eq2mwc(0.0, a1, a2, 2 * cv, craw)
    off = float(native.mwc2eq(mwc0, a1, a2, cv, craw))
    mwc1 = native.eq2mwc(1.0, a1, a2, 2 * cv, craw)
    slp = float(native.mwc2eq(mwc1, a1, a2, cv, craw)) - off
    return (off, slp)


def build_pop_direct_records(split: str, rows: list[dict], w12: WeightConfigPair, offset_idx: int = 0) -> list[tuple]:
    """Builds true cubeful rollout supervision records for DirectCubefulTorch."""
    row_by_id = {r["id"]: i for i, r in enumerate(rows)}
    ul_labels = {r["id"]: r for r in read_jsonl_gz(DATA_POP / split / "labels/labels.jsonl.gz")}
    fc_rows = read_jsonl_gz(FC_DIR / f"{split}.jsonl.gz")
    pmap = {p["id"]: p for p in fc_rows if p["scenario"] == "money_on"}

    # Get 1P baseline cubeless only offline to cancel rollout dice noise (control variate: cl_1p + (cf_ro - cl_ro))
    inps_1p = [dict(board=r["board"], cube_value=1, cube_owner="centered") for r in rows]
    res_1p = batch_cube_action(inps_1p, weights=w12, cube_vig="branch_net", n_threads=6)
    cl_1p = np.array([float(c.cubeless_equity) for c in res_1p], dtype=np.float32)
    p5_1p = np.array(
        [[c.probs.win, c.probs.gammon_win, c.probs.backgammon_win, c.probs.gammon_loss, c.probs.backgammon_loss] for c in res_1p],
        dtype=np.float32,
    )
    meta = [outcome_limits_fast(r["board"]) for r in rows]
    ex_aw = [exact_outcome_fast(r["board"], meta[i][2], meta[i][3]) for i, r in enumerate(rows)]

    recs = []
    ul_nd_cv = {}
    ul_tk_cv = {}

    for i, r in enumerate(rows):
        if ex_aw[i] != 0:
            continue
        lab = ul_labels[r["id"]]
        mw, ml = meta[i][0], meta[i][1]
        cv, ow = int(r["cube_value"]), r["owner"]
        jac, bev = bool(r["jacoby"]), bool(r["beaver"])

        psi_nd, _, can_p = universal_payoff_psi20(ow, cv, 0, 0, False, jac, bev, 0)
        lo_nd, hi_nd = structural_bounds_py(mw, ml, ow, cv, 0, 0, False, jac, 0)
        psi_tk, _, _ = universal_payoff_psi20("opponent", 2 * cv, 0, 0, False, False, bev, 0)
        lo_tk, hi_tk = structural_bounds_py(mw, ml, "opponent", 2 * cv, 0, 0, False, False, 0)

        # Control-variate denoised rollout ND & Take
        jac_act = jac and ow == "centered"
        cl_nd_1p = float(2.0 * p5_1p[i, 0] - 1.0) if jac_act else float(cl_1p[i])
        cl_ro = float(lab["target_cl"])
        # Note: target_cl in DATA_POP is full cubeless (or centered Jacoby cubeless when jac_act):
        # Use raw rollout equity_nd & equity_dt directly with gentle 0.5 control-variate smoothing
        y_nd = float(np.clip(float(lab["equity_nd"]) - 0.5 * (cl_ro - cl_nd_1p), lo_nd, hi_nd))
        tk_ro = float(lab["equity_dt"]) * 0.5 if (can_p and lab.get("equity_dt") is not None) else 0.0
        y_tk = float(np.clip(tk_ro - 0.5 * (cl_ro - float(cl_1p[i])), lo_tk, hi_tk)) if can_p else 0.0
        dt_eff = (min(2.0 * y_tk, 4.0 * y_tk) if bev else 2.0 * y_tk) if can_p else y_nd
        y_cf = max(y_nd, min(1.0, dt_eff)) if can_p else y_nd
        ul_nd_cv[i] = y_nd
        ul_tk_cv[i] = y_tk
        recs.append((
            offset_idx + i, psi_nd, lo_nd, hi_nd, psi_tk, lo_tk, hi_tk,
            y_nd, y_tk, y_cf, can_p, bev, 0.0, 2.0, 4.0
        ))

    m_list = [(p, False) for p in fc_rows if p["scenario"] != "money_on"]
    ex_path = MF_DIR / f"{split}_extra.jsonl.gz"
    if ex_path.exists():
        m_list.extend((p, True) for p in read_jsonl_gz(ex_path))

    for target, is_ex in m_list:
        i = row_by_id[target["id"]]
        if ex_aw[i] != 0 or i not in ul_nd_cv:
            continue
        r = rows[i]
        base = pmap[r["id"]]
        cv, ow = int(r["cube_value"]), r["owner"]
        mw, ml = meta[i][0], meta[i][1]

        if (not is_ex) and target["scenario"] == "money_off":
            a1, a2, jac, bev = 0, 0, False, False
            off, slp = 0.0, 2.0
            wt = 2.5
        else:
            a1, a2 = (int(target["away1"]), int(target["away2"])) if is_ex else tuple(map(int, target["scenario"].split("_")[1:]))
            jac, bev = False, False
            off, slp = stake_map_params(cv, a1, a2, False)
            wt = 1.6

        psi_nd, _, can_p = universal_payoff_psi20(ow, cv, a1, a2, False, jac, bev, 0)
        lo_nd, hi_nd = structural_bounds_py(mw, ml, ow, cv, a1, a2, False, jac, 0)
        psi_tk, _, _ = universal_payoff_psi20("opponent", 2 * cv, a1, a2, False, False, bev, 0)
        lo_tk, hi_tk = structural_bounds_py(mw, ml, "opponent", 2 * cv, a1, a2, False, False, 0)

        s11_nd_base = float(base["roll21"]["nd"])
        s11_tk_base = float(base["roll21"]["dt"]) * 0.5
        if is_ex and "roll_target_nd" in target:
            y_nd = ul_nd_cv[i] + (float(target["roll_target_nd"]) - float(target["roll_ref_nd"]))
            y_tk = ul_tk_cv[i] + (float(target["roll_target_dt"]) - float(target["roll_ref_dt"]))
        elif is_ex:
            y_nd = float(target["nd"]) + (ul_nd_cv[i] - float(base["static"]["nd"]))
            y_tk = float(target["dt"]) + (ul_tk_cv[i] - float(base["static"]["dt"]) * 0.5)
        else:
            y_nd = ul_nd_cv[i] + (float(target["roll21"]["nd"]) - s11_nd_base)
            raw_tk = (float(target["roll21"]["dt"]) - off) / max(1e-6, slp)
            y_tk = ul_tk_cv[i] + (raw_tk - s11_tk_base)

        y_nd = float(np.clip(y_nd, lo_nd, hi_nd))
        y_tk = float(np.clip(y_tk, lo_tk, hi_tk))
        dt_r = off + slp * y_tk
        y_cf = max(y_nd, min(1.0, dt_r)) if can_p else y_nd
        recs.append((
            offset_idx + i, psi_nd, lo_nd, hi_nd, psi_tk, lo_tk, hi_tk,
            y_nd, y_tk, y_cf, can_p, bev, off, slp, wt
        ))

    return recs


def build_broad_zero_leakage_corpus(forb_v: np.ndarray, w12: WeightConfigPair, offset_idx: int):
    """Builds broad zero-leakage multi-context cubeful targets + 2-ply Bellman targets + CRN sibling pairs
    from existing stage12_gen2_corpus (contact + pure race/bearoff), so PureDirectCF learns all board
    structures, bearoffs, and scores without using cubeless probabilities or BearoffDB at runtime!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261215)
    base_b = np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r")
    base_reg20 = np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r")
    sib_b = np.load(CORPUS_DIR / "sib_boards.npy", mmap_mode="r")
    sib_reg20 = np.load(CORPUS_DIR / "sib_reg20.npy", mmap_mode="r")

    # 1. Stratified 240,000 contact boards across all 20 specialist regimes + 80,000 pure-race/bearoff boards
    picked_post = []
    for h in range(20):
        h_idx = np.flatnonzero(base_reg20 == h)
        take_n = min(len(h_idx), 15000 if h < 13 else 20000)
        if take_n > 0:
            sub = np.array(base_b[rng.choice(h_idx, size=take_n, replace=False)], dtype=np.int8)
            sub = sub[is_clean_both_orientations(sub, forb_v)]
            picked_post.append(sub[:12000 if h < 13 else 16000])

    rc_idx = np.flatnonzero(sib_reg20 < 0)
    sub_rc = np.array(sib_b[rng.choice(rc_idx, size=min(len(rc_idx), 110000), replace=False)], dtype=np.int8)
    sub_rc = sub_rc[is_clean_both_orientations(sub_rc, forb_v)][:80000]
    picked_post.append(sub_rc)

    # Also add 5,000 boards evaluated at 2-ply Bellman cubeful across all 20 specialist heads + race!
    p2_list = [arr[:220] for arr in picked_post[:20]] + [sub_rc[:600]]
    p2_post = np.concatenate(p2_list, axis=0)

    broad_post = np.concatenate(picked_post, axis=0)
    broad_roller = flip_boards_np(broad_post)
    n_broad = len(broad_roller)
    print(f"  Sampled {n_broad:,d} zero-leakage broad boards (20-head contact + 80k race/bearoff) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Extract probability-free latents in C++ across 6 threads (~0.6s!)
    t_lat = time.perf_counter()
    xc_b, xr_b, bc_b, br_b, rc_b = native.extract_direct_latents_batch(w12.paths[0], w12.paths[1], broad_post, 6)
    print(f"  Extracted C++ probability-free latents for {n_broad:,d} boards in {time.perf_counter()-t_lat:.2f}s", flush=True)

    # Assign 2 diverse contexts from UNIVERSAL_CONTEXT_POOL to each board (or 2-ply Bellman for first 5,000!)
    # Group by (jac, bev) so C++ batch_cube_action evaluates 600k+ contexts in ~16 seconds!
    t_ev = time.perf_counter()
    meta_b = [outcome_limits_fast(broad_roller[i]) for i in range(n_broad)]
    ex_b = [exact_outcome_fast(broad_roller[i], meta_b[i][2], meta_b[i][3]) for i in range(n_broad)]

    n_ctx_pool = len(UNIVERSAL_CONTEXT_POOL)
    by_jb_1p = defaultdict(list)
    req_specs_1p = []

    for pass_k in (0, 1):
        for i in range(n_broad):
            if ex_b[i] != 0:
                continue
            # Pass 0: standard unlimited / common match; Pass 1: diverse universal pool
            if pass_k == 0:
                c_idx = (i % 10) if (i % 3 != 0) else (16 + (i % (n_ctx_pool - 16)))
            else:
                c_idx = (i * 17 + 7) % n_ctx_pool
            ow, cv, a1, a2, craw, jac, bev, cap = UNIVERSAL_CONTEXT_POOL[c_idx]
            inp = dict(board=broad_roller[i].tolist(), cube_value=cv, cube_owner=ow)
            if a1 > 0:
                inp.update(away1=a1, away2=a2, is_crawford=craw)
            if cap > 0:
                inp["max_cube_value"] = cap
            slot_id = len(req_specs_1p)
            req_specs_1p.append((i, ow, cv, a1, a2, craw, jac, bev, cap))
            by_jb_1p[(jac, bev)].append((slot_id, inp))

    outs_1p = [None] * len(req_specs_1p)
    for (ju, bu), items in by_jb_1p.items():
        idxs = [x[0] for x in items]
        inps = [x[1] for x in items]
        res = batch_cube_action(inps, eval_level="1ply", weights=w12, cube_vig="branch_net", n_threads=6, jacoby=ju, beaver=bu)
        for sl, co in zip(idxs, res):
            outs_1p[sl] = co

    broad_recs = []
    for (i, ow, cv, a1, a2, craw, jac, bev, cap), co in zip(req_specs_1p, outs_1p):
        mw, ml = meta_b[i][0], meta_b[i][1]
        psi_nd, _, can_p = universal_payoff_psi20(ow, cv, a1, a2, craw, jac, bev, cap)
        lo_nd, hi_nd = structural_bounds_py(mw, ml, ow, cv, a1, a2, craw, jac, cap)
        psi_tk, _, _ = universal_payoff_psi20("opponent", 2 * cv, a1, a2, craw, False, bev, cap)
        lo_tk, hi_tk = structural_bounds_py(mw, ml, "opponent", 2 * cv, a1, a2, craw, False, cap)
        off, slp = stake_map_params(cv, a1, a2, craw)

        y_nd = float(np.clip(float(co.equity_nd), lo_nd, hi_nd))
        if can_p:
            raw_dt = float(co.equity_dt)
            if a1 == 0 and a2 == 0:
                tk_u = (raw_dt * 0.25) if bool(co.is_beaver) else (raw_dt * 0.5)
            else:
                tk_u = (raw_dt - off) / max(1e-6, slp)
            y_tk = float(np.clip(tk_u, lo_tk, hi_tk))
        else:
            y_tk = 0.0
        y_cf = float(co.optimal_equity)
        has_bev = bool(a1 == 0 and bev and can_p and (cap == 0 or cv <= cap // 4))
        broad_recs.append((
            offset_idx + i, psi_nd, lo_nd, hi_nd, psi_tk, lo_tk, hi_tk,
            y_nd, y_tk, y_cf, can_p, has_bev, off, slp, 1.0
        ))

    # 2. Evaluate 5,000 stratified boards at 2-ply Bellman cubeful across match & unlimited contexts!
    p2_roller = flip_boards_np(p2_post)
    xc_2p, xr_2p, bc_2p, br_2p, rc_2p = native.extract_direct_latents_batch(w12.paths[0], w12.paths[1], p2_post, 6)
    meta_2p = [outcome_limits_fast(p2_roller[i]) for i in range(len(p2_roller))]
    ex_2p = [exact_outcome_fast(p2_roller[i], meta_2p[i][2], meta_2p[i][3]) for i in range(len(p2_roller))]
    off_2p = offset_idx + n_broad

    inps_2p_m, specs_2p_m = [], []
    inps_2p_u, specs_2p_u = [], []
    for i in range(len(p2_roller)):
        if ex_2p[i] != 0:
            continue
        ow_m, cv_m, a1_m, a2_m, cr_m, _, _, _ = UNIVERSAL_CONTEXT_POOL[16 + (i % (n_ctx_pool - 16))]
        inps_2p_m.append(dict(board=p2_roller[i].tolist(), cube_value=cv_m, cube_owner=ow_m, away1=a1_m, away2=a2_m, is_crawford=cr_m))
        specs_2p_m.append((i, ow_m, cv_m, a1_m, a2_m, cr_m))

        ow_u = ("centered", "player", "opponent")[i % 3]
        cv_u = 1 if ow_u == "centered" else 2
        inps_2p_u.append(dict(board=p2_roller[i].tolist(), cube_value=cv_u, cube_owner=ow_u))
        specs_2p_u.append((i, ow_u, cv_u))

    res_2p_m = batch_cube_action(inps_2p_m, eval_level="2ply", weights=w12, cube_vig="branch_net", n_threads=6)
    res_2p_u = batch_cube_action(inps_2p_u, eval_level="2ply", weights=w12, cube_vig="branch_net", n_threads=6, jacoby=True, beaver=True)

    bellman_recs = []
    for (i, ow, cv, a1, a2, craw), co in zip(specs_2p_m, res_2p_m):
        mw, ml = meta_2p[i][0], meta_2p[i][1]
        psi_nd, _, can_p = universal_payoff_psi20(ow, cv, a1, a2, craw, False, False, 0)
        lo_nd, hi_nd = structural_bounds_py(mw, ml, ow, cv, a1, a2, craw, False, 0)
        psi_tk, _, _ = universal_payoff_psi20("opponent", 2 * cv, a1, a2, craw, False, False, 0)
        lo_tk, hi_tk = structural_bounds_py(mw, ml, "opponent", 2 * cv, a1, a2, craw, False, 0)
        off, slp = stake_map_params(cv, a1, a2, craw)
        y_nd = float(np.clip(float(co.equity_nd), lo_nd, hi_nd))
        y_tk = float(np.clip((float(co.equity_dt) - off) / max(1e-6, slp), lo_tk, hi_tk)) if can_p else 0.0
        bellman_recs.append((
            off_2p + i, psi_nd, lo_nd, hi_nd, psi_tk, lo_tk, hi_tk,
            y_nd, y_tk, float(co.optimal_equity), can_p, False, off, slp, 2.5
        ))

    for (i, ow, cv), co in zip(specs_2p_u, res_2p_u):
        mw, ml = meta_2p[i][0], meta_2p[i][1]
        psi_nd, _, can_p = universal_payoff_psi20(ow, cv, 0, 0, False, True, True, 0)
        lo_nd, hi_nd = structural_bounds_py(mw, ml, ow, cv, 0, 0, False, True, 0)
        psi_tk, _, _ = universal_payoff_psi20("opponent", 2 * cv, 0, 0, False, False, True, 0)
        lo_tk, hi_tk = structural_bounds_py(mw, ml, "opponent", 2 * cv, 0, 0, False, False, 0)
        y_nd = float(np.clip(float(co.equity_nd), lo_nd, hi_nd))
        raw_dt = float(co.equity_dt)
        tk_u = (raw_dt * 0.25) if bool(co.is_beaver) else (raw_dt * 0.5)
        y_tk = float(np.clip(tk_u, lo_tk, hi_tk)) if can_p else 0.0
        bellman_recs.append((
            off_2p + i, psi_nd, lo_nd, hi_nd, psi_tk, lo_tk, hi_tk,
            y_nd, y_tk, float(co.optimal_equity), can_p, can_p, 0.0, 2.0, 2.5
        ))

    print(
        f"  Built {len(broad_recs):,d} broad multi-context targets + {len(bellman_recs):,d} 2-ply Bellman targets in {time.perf_counter()-t_ev:.1f}s",
        flush=True,
    )

    # 3. Assemble zero-leakage CRN sibling pairs (from crn_2t) for intra-turn cubeful ranking consistency!
    t_sib = time.perf_counter()
    crn_cidx = np.load(CORPUS_DIR / "crn_2t_cand_indices.npy")
    crn_offs = np.load(CORPUS_DIR / "crn_2t_offsets.npy")
    crn_boards_post = np.array(sib_b[crn_cidx], dtype=np.int8)
    crn_clean = is_clean_both_orientations(crn_boards_post, forb_v)
    crn_roller = flip_boards_np(crn_boards_post)
    xc_s, xr_s, bc_s, br_s, rc_s = native.extract_direct_latents_batch(w12.paths[0], w12.paths[1], crn_boards_post, 6)

    # Evaluate cubeful optimal roller value on crn_roller under 2 contexts (centered money_on & 3a-4a match!)
    crn_inps_u = [dict(board=crn_roller[k].tolist(), cube_value=1, cube_owner="centered") for k in range(len(crn_roller))]
    crn_inps_m = [dict(board=crn_roller[k].tolist(), cube_value=1, cube_owner="centered", away1=3, away2=4) for k in range(len(crn_roller))]
    crn_res_u = batch_cube_action(crn_inps_u, weights=w12, cube_vig="branch_net", n_threads=6, jacoby=True, beaver=True)
    crn_res_m = batch_cube_action(crn_inps_m, weights=w12, cube_vig="branch_net", n_threads=6)
    # Blend 2T-72 CRN cubeless difference + cubeful vig difference so sibling targets have true 2T-72 CRN signal!
    crn_probs = np.load(CORPUS_DIR / "crn_2t_probs.npy")
    crn_cl_2t = (2.0 * crn_probs[:, 0] - 1.0 + crn_probs[:, 1] - crn_probs[:, 3] + crn_probs[:, 2] - crn_probs[:, 4]).astype(np.float32)
    # Mover equity = -roller.optimal_equity; incorporate 2T-72 CRN delta over 1P cubeless!
    crn_1p_cl_mover = -np.array([float(c.cubeless_equity) for c in crn_res_u], dtype=np.float32)
    crn_2t_delta_mover = np.clip(crn_cl_2t - crn_1p_cl_mover, -0.25, 0.25)
    # Roller optimal target with 2T-72 CRN correction:
    opt_rol_u = np.array([float(c.optimal_equity) for c in crn_res_u], dtype=np.float32) - crn_2t_delta_mover
    opt_rol_m = np.array([float(c.optimal_equity) for c in crn_res_m], dtype=np.float32) - 0.75 * crn_2t_delta_mover

    meta_s = [outcome_limits_fast(crn_roller[k]) for k in range(len(crn_roller))]
    ex_s = [exact_outcome_fast(crn_roller[k], meta_s[k][2], meta_s[k][3]) for k in range(len(crn_roller))]
    off_sib = off_2p + len(p2_roller)

    sib_pairs = []  # (idx_a, idx_b, is_match_ctx, diff_opt_roller, lo_nd_a, hi_nd_a, lo_tk_a, hi_tk_a, lo_nd_b, hi_nd_b, lo_tk_b, hi_tk_b)
    for t in range(len(crn_offs) - 1):
        s, e = int(crn_offs[t]), int(crn_offs[t + 1])
        if e - s < 2 or not np.all(crn_clean[s:e]):
            continue
        valid = [k for k in range(s, e) if ex_s[k] == 0]
        if len(valid) < 2:
            continue
        use_m = (t % 2 == 1)
        for a_i in range(len(valid)):
            for b_i in range(a_i + 1, len(valid)):
                ka, kb = valid[a_i], valid[b_i]
                d_opt = float(opt_rol_m[ka] - opt_rol_m[kb]) if use_m else float(opt_rol_u[ka] - opt_rol_u[kb])
                mwa, mla = meta_s[ka][0], meta_s[ka][1]
                mwb, mlb = meta_s[kb][0], meta_s[kb][1]
                if not use_m:
                    lna, hna = -1.0, 1.0
                    lta, hta = -float(mla), float(mwa)
                    lnb, hnb = -1.0, 1.0
                    ltb, htb = -float(mlb), float(mwb)
                else:
                    lna, hna = structural_bounds_py(mwa, mla, "centered", 1, 3, 4, False, False, 0)
                    lta, hta = structural_bounds_py(mwa, mla, "opponent", 2, 3, 4, False, False, 0)
                    lnb, hnb = structural_bounds_py(mwb, mlb, "centered", 1, 3, 4, False, False, 0)
                    ltb, htb = structural_bounds_py(mwb, mlb, "opponent", 2, 3, 4, False, False, 0)
                sib_pairs.append((off_sib + ka, off_sib + kb, use_m, d_opt, lna, hna, lta, hta, lnb, hnb, ltb, htb))

    print(f"  Assembled {len(sib_pairs):,d} zero-leakage 2T-72 CRN cubeful sibling pairs in {time.perf_counter()-t_sib:.1f}s", flush=True)

    xc_cat = np.concatenate([xc_b, xc_2p, xc_s], axis=0)
    xr_cat = np.concatenate([xr_b, xr_2p, xr_s], axis=0)
    bc_cat = np.concatenate([bc_b, bc_2p, bc_s], axis=0)
    br_cat = np.concatenate([br_b, br_2p, br_s], axis=0)
    rc_cat = np.concatenate([rc_b, rc_2p, rc_s], axis=0)
    return (xc_cat, xr_cat, bc_cat, br_cat, rc_cat), broad_recs, bellman_recs, sib_pairs


def pack_direct_recs_gpu(recs: list[tuple]):
    return dict(
        bi=torch.tensor([x[0] for x in recs], dtype=torch.long, device=DEVICE),
        p_nd=torch.tensor([x[1] for x in recs], dtype=torch.float32, device=DEVICE),
        lo_nd=torch.tensor([x[2] for x in recs], dtype=torch.float32, device=DEVICE),
        hi_nd=torch.tensor([x[3] for x in recs], dtype=torch.float32, device=DEVICE),
        p_tk=torch.tensor([x[4] for x in recs], dtype=torch.float32, device=DEVICE),
        lo_tk=torch.tensor([x[5] for x in recs], dtype=torch.float32, device=DEVICE),
        hi_tk=torch.tensor([x[6] for x in recs], dtype=torch.float32, device=DEVICE),
        y_nd=torch.tensor([x[7] for x in recs], dtype=torch.float32, device=DEVICE),
        y_tk=torch.tensor([x[8] for x in recs], dtype=torch.float32, device=DEVICE),
        y_cf=torch.tensor([x[9] for x in recs], dtype=torch.float32, device=DEVICE),
        can=torch.tensor([x[10] for x in recs], dtype=torch.bool, device=DEVICE),
        bev=torch.tensor([x[11] for x in recs], dtype=torch.bool, device=DEVICE),
        off=torch.tensor([x[12] for x in recs], dtype=torch.float32, device=DEVICE),
        slp=torch.tensor([x[13] for x in recs], dtype=torch.float32, device=DEVICE),
        wt=torch.tensor([x[14] for x in recs], dtype=torch.float32, device=DEVICE),
    )


def pack_sib_gpu(sib_pairs: list[tuple]):
    psi_u_nd, _, _ = universal_payoff_psi20("centered", 1, 0, 0, False, True, True, 0)
    psi_u_tk, _, _ = universal_payoff_psi20("opponent", 2, 0, 0, False, False, True, 0)
    psi_m_nd, _, _ = universal_payoff_psi20("centered", 1, 3, 4, False, False, False, 0)
    psi_m_tk, _, _ = universal_payoff_psi20("opponent", 2, 3, 4, False, False, False, 0)
    off_m, slp_m = stake_map_params(1, 3, 4, False)

    use_m = np.array([x[2] for x in sib_pairs], dtype=bool)
    p_nd = np.where(use_m[:, None], np.array(psi_m_nd, np.float32)[None, :], np.array(psi_u_nd, np.float32)[None, :])
    p_tk = np.where(use_m[:, None], np.array(psi_m_tk, np.float32)[None, :], np.array(psi_u_tk, np.float32)[None, :])
    off = np.where(use_m, off_m, 0.0).astype(np.float32)
    slp = np.where(use_m, slp_m, 2.0).astype(np.float32)

    return dict(
        ia=torch.tensor([x[0] for x in sib_pairs], dtype=torch.long, device=DEVICE),
        ib=torch.tensor([x[1] for x in sib_pairs], dtype=torch.long, device=DEVICE),
        bev=torch.tensor(~use_m, dtype=torch.bool, device=DEVICE),
        d_opt=torch.tensor([x[3] for x in sib_pairs], dtype=torch.float32, device=DEVICE),
        p_nd=torch.from_numpy(p_nd).to(DEVICE),
        p_tk=torch.from_numpy(p_tk).to(DEVICE),
        off=torch.from_numpy(off).to(DEVICE),
        slp=torch.from_numpy(slp).to(DEVICE),
        lna=torch.tensor([x[4] for x in sib_pairs], dtype=torch.float32, device=DEVICE),
        hna=torch.tensor([x[5] for x in sib_pairs], dtype=torch.float32, device=DEVICE),
        lta=torch.tensor([x[6] for x in sib_pairs], dtype=torch.float32, device=DEVICE),
        hta=torch.tensor([x[7] for x in sib_pairs], dtype=torch.float32, device=DEVICE),
        lnb=torch.tensor([x[8] for x in sib_pairs], dtype=torch.float32, device=DEVICE),
        hnb=torch.tensor([x[9] for x in sib_pairs], dtype=torch.float32, device=DEVICE),
        ltb=torch.tensor([x[10] for x in sib_pairs], dtype=torch.float32, device=DEVICE),
        htb=torch.tensor([x[11] for x in sib_pairs], dtype=torch.float32, device=DEVICE),
    )


def compute_batch_loss(
    mod: DirectCubefulTorch,
    feats_g: dict,
    rec_g: dict,
    ix: torch.Tensor,
    *,
    clamped_take_loss: bool,
) -> torch.Tensor:
    bi = rec_g["bi"][ix]
    rc_m = feats_g["rc"][bi]
    phi_c, phi_r = mod.build_phi(
        feats_g["xc"][bi], feats_g["xr"][bi], feats_g["bc"][bi], feats_g["br"][bi], rc_m
    )
    nd_p = mod.eval_branch(phi_c, phi_r, rc_m, rec_g["p_nd"][ix], rec_g["lo_nd"][ix], rec_g["hi_nd"][ix])
    tk_p = mod.eval_branch(phi_c, phi_r, rc_m, rec_g["p_tk"][ix], rec_g["lo_tk"][ix], rec_g["hi_tk"][ix])

    dt_o = rec_g["off"][ix] + rec_g["slp"][ix] * tk_p
    dt_e = torch.where(rec_g["bev"][ix], torch.minimum(dt_o, 2.0 * dt_o), dt_o)
    cf_p = torch.where(rec_g["can"][ix], torch.maximum(nd_p, dt_e.clamp(max=1.0)), nd_p)

    l_cf = F.huber_loss(cf_p, rec_g["y_cf"][ix], delta=0.10, reduction="none")
    if clamped_take_loss:
        l_nd = 0.20 * (nd_p - rec_g["y_nd"][ix]).square()
        l_tk = torch.where(rec_g["can"][ix], 0.15 * (tk_p - rec_g["y_tk"][ix]).square(), torch.zeros_like(l_cf))
        return (rec_g["wt"][ix] * (l_cf + l_nd + l_tk)).mean()

    # Window-focused unclamped Take + ND + Optimal CF loss:
    # Full sharp supervision across the actionable Take window [-0.5, +1.45] around DP = +1.0,
    # and gentle 0.25 tail supervision beyond +1.45 so extreme cashed positions don't steal kink capacity!
    dt_to = rec_g["off"][ix] + rec_g["slp"][ix] * rec_g["y_tk"][ix]
    l_nd = F.huber_loss(nd_p, rec_g["y_nd"][ix], delta=0.10, reduction="none")
    w_take = torch.where(
        (dt_to - 1.0).abs() < 0.35,
        torch.full_like(dt_to, 1.8),
        torch.where(dt_to > 1.45, torch.full_like(dt_to, 0.25), torch.full_like(dt_to, 0.85)),
    )
    w_dbl = ((dt_to.clamp(max=1.0) - rec_g["y_nd"][ix]).abs() < 0.15).float() * 0.7 + 1.0
    l_dt = torch.where(
        rec_g["can"][ix],
        w_take * F.huber_loss(dt_o, dt_to, delta=0.12, reduction="none"),
        torch.zeros_like(l_cf),
    )
    return (rec_g["wt"][ix] * (w_dbl * l_cf + 0.55 * w_dbl * l_nd + 0.55 * l_dt)).mean()


def compute_sib_loss(mod: DirectCubefulTorch, feats_g: dict, sib_g: dict, pix: torch.Tensor) -> torch.Tensor:
    ia, ib = sib_g["ia"][pix], sib_g["ib"][pix]
    rca, rcb = feats_g["rc"][ia], feats_g["rc"][ib]
    pca, pra = mod.build_phi(feats_g["xc"][ia], feats_g["xr"][ia], feats_g["bc"][ia], feats_g["br"][ia], rca)
    pcb, prb = mod.build_phi(feats_g["xc"][ib], feats_g["xr"][ib], feats_g["bc"][ib], feats_g["br"][ib], rcb)

    p_nd, p_tk = sib_g["p_nd"][pix], sib_g["p_tk"][pix]
    nda = mod.eval_branch(pca, pra, rca, p_nd, sib_g["lna"][pix], sib_g["hna"][pix])
    tka = mod.eval_branch(pca, pra, rca, p_tk, sib_g["lta"][pix], sib_g["hta"][pix])
    ndb = mod.eval_branch(pcb, prb, rcb, p_nd, sib_g["lnb"][pix], sib_g["hnb"][pix])
    tkb = mod.eval_branch(pcb, prb, rcb, p_tk, sib_g["ltb"][pix], sib_g["htb"][pix])

    dta = sib_g["off"][pix] + sib_g["slp"][pix] * tka
    dtb = sib_g["off"][pix] + sib_g["slp"][pix] * tkb
    dta = torch.where(sib_g["bev"][pix], torch.minimum(dta, 2.0 * dta), dta)
    dtb = torch.where(sib_g["bev"][pix], torch.minimum(dtb, 2.0 * dtb), dtb)
    cfa = torch.maximum(nda, dta.clamp(max=1.0))
    cfb = torch.maximum(ndb, dtb.clamp(max=1.0))
    return F.huber_loss(cfa - cfb, sib_g["d_opt"][pix], delta=0.05)


def eval_val_crit(mod: DirectCubefulTorch, va_feats_g: dict, va_g: dict) -> float:
    mod.eval()
    with torch.no_grad():
        bi = va_g["bi"]
        rc_m = va_feats_g["rc"][bi]
        pc, pr = mod.build_phi(
            va_feats_g["xc"][bi], va_feats_g["xr"][bi], va_feats_g["bc"][bi], va_feats_g["br"][bi], rc_m
        )
        nd_p = mod.eval_branch(pc, pr, rc_m, va_g["p_nd"], va_g["lo_nd"], va_g["hi_nd"])
        tk_p = mod.eval_branch(pc, pr, rc_m, va_g["p_tk"], va_g["lo_tk"], va_g["hi_tk"])
        dt_o = va_g["off"] + va_g["slp"] * tk_p
        dt_e = torch.where(va_g["bev"], torch.minimum(dt_o, 2.0 * dt_o), dt_o)
        cf_p = torch.where(va_g["can"], torch.maximum(nd_p, dt_e.clamp(max=1.0)), nd_p)
        dt_to = va_g["off"] + va_g["slp"] * va_g["y_tk"]
        m_win = va_g["can"] & (dt_to < 1.50)
        return float(
            torch.sqrt(((cf_p - va_g["y_cf"]).square() * va_g["wt"]).mean())
            + 0.30 * torch.sqrt(((dt_o[m_win] - dt_to[m_win]).square()).mean())
        )


def score_5setting_rollouts_mixed(
    s12_models: list[tuple[str, WeightConfigPair, str]],
    direct_models: list[tuple[str, object]],
) -> dict:
    te_rows = read_jsonl_gz(DATA_POP / "test/draw.jsonl.gz")
    test_bench = read_jsonl_gz(MAIN_BGSAGE / "experiments/cube_vig/artifacts/cube_vig_population_large/test/benchmark.jsonl.gz")
    state_key_by_id = {r["id"]: r["state_key"] for r in test_bench}
    test_labels_on = {r["id"]: r for r in read_jsonl_gz(DATA_POP / "test/labels/labels.jsonl.gz")}
    plan_rows = read_jsonl_gz(RT_DIR / "plan.jsonl.gz")
    batch_rows = read_jsonl_gz(RT_DIR / "batches.jsonl.gz")
    plan_by_key = {(r["state"], r["scenario"], r["rep"]): r for r in plan_rows}
    grouped_rt = defaultdict(list)
    for b in batch_rows:
        pl = plan_by_key[(b["state"], b["scenario"], b["rep"])]
        grouped_rt[(b["state"], b["scenario"])].append((pl["can_offer"], b["payload"]))
    pooled_rt = {}
    for (st, scen), items in grouped_rt.items():
        legal = bool(items[0][0])
        parts = [x[1] for x in items]
        nd = float(np.mean([p["nd"] for p in parts]))
        dt = float(np.mean([p["dt"] for p in parts])) if legal else None
        offer = legal and (min(1.0, dt) > nd)
        cf = min(1.0, dt) if offer else nd
        pooled_rt[(st, scen)] = dict(cf=cf, nd=nd, dt=dt, double=offer, legal=legal)

    print("\n=== PURE-DIRECT-CF vs STAGE 12: HELD-OUT 5-SETTING ROLLOUT SUITE (20,000 EVALS) ===", flush=True)
    print(f"{'Setting':10s} | {'Model':26s} | {'CF_RMSE':>8s} | {'ND_RMSE':>8s} | {'DT_RMSE':>8s} | {'DblDis':>9s} | {'TakDis':>9s}", flush=True)
    print("-" * 98, flush=True)

    ro_results = defaultdict(dict)
    for scen, a1, a2, jac, bev in [
        ("money_on",  0, 0, True,  True),
        ("money_off", 0, 0, False, False),
        ("match_2_4", 2, 4, False, False),
        ("match_5_3", 5, 3, False, False),
        ("match_3_7", 3, 7, False, False),
    ]:
        refs, inps = [], []
        for r in te_rows:
            cv, ow = int(r["cube_value"]), r["owner"]
            inp = dict(board=r["board"], cube_value=cv, cube_owner=ow)
            if a1 > 0:
                inp.update(away1=a1, away2=a2, is_crawford=False)
            inps.append(inp)
            if scen == "money_on":
                lab = test_labels_on[r["id"]]
                legal = ow != "opponent"
                dt_raw = float(lab["equity_dt"]) if (legal and lab.get("equity_dt") is not None) else None
                eff_dt = min(dt_raw, 2.0 * dt_raw) if (dt_raw is not None and bev) else dt_raw
                nd_v = float(lab["equity_nd"])
                cf_v = float(lab["target_cf"])
                refs.append(dict(cf=cf_v, nd=nd_v, dt=eff_dt, double=(legal and eff_dt is not None and min(1.0, eff_dt) > nd_v), legal=legal))
            else:
                refs.append(pooled_rt[(state_key_by_id[r["id"]], scen)])

        cf_t = np.array([r["cf"] for r in refs])
        nd_t = np.array([r["nd"] for r in refs])
        leg = np.array([r["legal"] and r["dt"] is not None for r in refs])
        dt_t = np.array([r["dt"] if (r["legal"] and r["dt"] is not None) else 0.0 for r in refs])
        ref_dbl = np.array([r["double"] for r in refs])
        ref_tak = dt_t <= 1.0

        def record_outs(mname: str, outs):
            cf_p = np.array([float(c.optimal_equity) for c in outs])
            nd_p = np.array([float(c.equity_nd) for c in outs])
            dt_p = np.array([float(c.equity_dt) for c in outs])
            dbl_p = np.array([bool(c.should_double) for c in outs])
            tak_p = np.array([bool(c.should_take) for c in outs])
            cr = float(np.sqrt(np.mean((cf_p - cf_t) ** 2)))
            nr = float(np.sqrt(np.mean((nd_p - nd_t) ** 2)))
            dr = float(np.sqrt(np.mean((dt_p[leg] - dt_t[leg]) ** 2)))
            dd = int((dbl_p[leg] != ref_dbl[leg]).sum())
            td = int((tak_p[leg] != ref_tak[leg]).sum())
            n_leg = int(leg.sum())
            ro_results[scen][mname] = dict(cf_rmse=cr, nd_rmse=nr, dt_rmse=dr, dbl_dis=dd, tak_dis=td, n_legal=n_leg)
            print(f"{scen:10s} | {mname:26s} | {cr:8.5f} | {nr:8.5f} | {dr:8.5f} | {dd:4d}/{n_leg:4d} | {td:4d}/{n_leg:4d}", flush=True)

        for mname, wcfg, vig_mode in s12_models:
            outs = batch_cube_action(inps, weights=wcfg, cube_vig=vig_mode, n_threads=6, jacoby=jac, beaver=bev)
            record_outs(mname, outs)

        for mname, eng in direct_models:
            outs = eng.batch_cube_action(inps, n_plies=1, n_threads=6, jacoby=jac, beaver=bev)
            record_outs(mname, outs)

    return dict(ro_results)


def run_long_match_direct(eng) -> dict:
    print("\n=== LONG-MATCH SCORES BEYOND 25-AWAY IN PURE-DIRECT-CF (LEGACY CLAMP vs ANALYTIC MET) ===", flush=True)
    money_decs = load_benchmark_file(resolve_bgsage_path("data/money_benchmark/benchmark.json.gz"))
    chk_sample = [d for d in money_decs if d["kind"] == "checker" and len(d["moves"]) >= 3][:300]
    cub_sample = [d for d in money_decs if d["kind"] == "cube" and d["cube_owner"] == "centered"][:200]

    out = {}
    for score_tag, a1, a2, craw in [
        ("28a_28a_sym",  28, 28, False),
        ("26a_20a_asym", 26, 20, False),
        ("20a_26a_asym", 20, 26, False),
        ("1a_28a_pcraw",  1, 28, False),
    ]:
        native.set_analytic_long_met(True)
        eng.clear_search_cache()
        chk_inps = [dict(board=d["board"], die1=d["dice"][0], die2=d["dice"][1], cube_value=1, cube_owner="centered", away1=a1, away2=a2, is_crawford=craw) for d in chk_sample]
        cub_inps = [dict(board=d["board"], cube_value=1, cube_owner="centered", away1=a1, away2=a2, is_crawford=craw) for d in cub_sample]
        ref_chk = eng.batch_checker_play(chk_inps, n_plies=2, n_threads=6, jacoby=False, beaver=False)
        ref_cub = eng.batch_cube_action(cub_inps, n_plies=2, n_threads=6, jacoby=False, beaver=False)

        row = {}
        for mode_name, flag in [("Legacy_Clamp25", False), ("Analytic_Probit", True)]:
            native.set_analytic_long_met(flag)
            p_chk = eng.batch_checker_play(chk_inps, n_plies=1, n_threads=6, jacoby=False, beaver=False)
            p_cub = eng.batch_cube_action(cub_inps, n_plies=1, n_threads=6, jacoby=False, beaver=False)
            chk_agree = sum(tuple(a[0].board) == tuple(b[0].board) for a, b in zip(p_chk, ref_chk))
            zero_spread = sum((max(m.equity for m in a) - min(m.equity for m in a)) < 1e-6 for a in p_chk)
            dbl_agree = sum(bool(a.should_double) == bool(b.should_double) for a, b in zip(p_cub, ref_cub))
            tak_agree = sum(bool(a.should_take) == bool(b.should_take) for a, b in zip(p_cub, ref_cub))
            row[mode_name] = dict(
                chk_agree_pct=100.0 * chk_agree / len(chk_sample),
                zero_spread_turns=int(zero_spread),
                dbl_agree_pct=100.0 * dbl_agree / len(cub_sample),
                tak_agree_pct=100.0 * tak_agree / len(cub_sample),
            )
            print(
                f"  {score_tag:14s} | {mode_name:15s} | ChkAgree={row[mode_name]['chk_agree_pct']:5.1f}% "
                f"(ZeroSpread={zero_spread:3d}/300) | DblAgree={row[mode_name]['dbl_agree_pct']:5.1f}% | TakAgree={row[mode_name]['tak_agree_pct']:5.1f}%",
                flush=True,
            )
        out[score_tag] = row
    native.set_analytic_long_met(True)
    return out


def main():
    print("=== TRAINING & BENCHMARKING PROBABILITY-FREE PURE-DIRECT-CF (.dcfn) ===", flush=True)
    t_start = time.perf_counter()
    native.set_analytic_long_met(True)
    forb_v = build_all_benchmarks_forbidden_void26()
    w12 = WeightConfigPair.from_model("stage12")

    # 1. Extract DATA_POP train & validation probability-free latents + rollout records
    tr_rows = read_jsonl_gz(DATA_POP / "train/draw.jsonl.gz")
    va_rows = read_jsonl_gz(DATA_POP / "validation/draw.jsonl.gz")
    tr_post = flip_boards_np(np.array([r["board"] for r in tr_rows], dtype=np.int8))
    va_post = flip_boards_np(np.array([r["board"] for r in va_rows], dtype=np.int8))

    xc_tr0, xr_tr0, bc_tr0, br_tr0, rc_tr0 = native.extract_direct_latents_batch(w12.paths[0], w12.paths[1], tr_post, 6)
    xc_va0, xr_va0, bc_va0, br_va0, rc_va0 = native.extract_direct_latents_batch(w12.paths[0], w12.paths[1], va_post, 6)

    pop_tr_recs = build_pop_direct_records("train", tr_rows, w12, offset_idx=0)
    pop_va_recs = build_pop_direct_records("validation", va_rows, w12, offset_idx=0)
    print(f"  Loaded {len(pop_tr_recs):,d} true cubeful rollout train records & {len(pop_va_recs):,d} val records", flush=True)

    # 2. Build broad zero-leakage multi-context + 2-ply Bellman + 2T-72 CRN sibling datasets
    (xc_br, xr_br, bc_br, br_br, rc_br), broad_recs, bellman_recs, sib_pairs = build_broad_zero_leakage_corpus(
        forb_v, w12, offset_idx=len(tr_rows)
    )

    xc_all = np.concatenate([xc_tr0, xc_br], axis=0)
    xr_all = np.concatenate([xr_tr0, xr_br], axis=0)
    bc_all = np.concatenate([bc_tr0, bc_br], axis=0)
    br_all = np.concatenate([br_tr0, br_br], axis=0)
    rc_all = np.concatenate([rc_tr0, rc_br], axis=0).astype(bool)

    cont_mask = ~rc_all
    race_mask = rc_all
    mean_c = xc_all[cont_mask].mean(axis=0).astype(np.float32)
    inv_std_c = (1.0 / np.maximum(xc_all[cont_mask].std(axis=0), 0.02)).astype(np.float32)
    mean_r = xr_all[race_mask].mean(axis=0).astype(np.float32)
    inv_std_r = (1.0 / np.maximum(xr_all[race_mask].std(axis=0), 0.02)).astype(np.float32)

    # Pretrain ct_fc[0..7] on 200k base_roll21 multi-horizon jump volatility targets!
    t_vol = time.perf_counter()
    base_b = np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r")
    base_r21 = np.load(CORPUS_DIR / "base_roll21.npy", mmap_mode="r")
    rng = np.random.default_rng(909)
    v_idx = np.sort(rng.choice(len(base_b), size=220000, replace=False))
    vb = np.array(base_b[v_idx], dtype=np.int8)
    vkeep = is_clean_both_orientations(vb, forb_v)
    vb = vb[vkeep][:200000]
    vr21 = np.array(base_r21[v_idx][vkeep][:200000], dtype=np.float32)
    xc_v, _, _, _, _ = native.extract_direct_latents_batch(w12.paths[0], w12.paths[1], vb, 6)
    w21 = np.array([1] * 6 + [2] * 15, dtype=np.float32) / 36.0
    m21 = (vr21 * w21[None, :]).sum(axis=1)
    s21 = np.sqrt(np.maximum(((vr21 - m21[:, None]) ** 2 * w21[None, :]).sum(axis=1), 0.0))
    vol8 = np.column_stack([
        s21,
        np.quantile(vr21, 0.85, axis=1).astype(np.float32) - m21,
        m21 - np.quantile(vr21, 0.15, axis=1).astype(np.float32),
        ((vr21 >= 0.95).astype(np.float32) * w21[None, :]).sum(axis=1),
        ((vr21 <= -0.95).astype(np.float32) * w21[None, :]).sum(axis=1),
        ((vr21 - m21[:, None] > 0.30).astype(np.float32) * w21[None, :]).sum(axis=1),
        ((m21[:, None] - vr21 > 0.30).astype(np.float32) * w21[None, :]).sum(axis=1),
        np.clip((((vr21 - m21[:, None]) ** 3 * w21[None, :]).sum(axis=1)) / np.maximum(s21 ** 3, 1e-4), -3.0, 3.0) * 0.25,
    ]).astype(np.float32)

    vol_init_mod = DirectCubefulTorch(mean_c, inv_std_c, mean_r, inv_std_r).to(DEVICE)
    vol_head = nn.Linear(24, 8).to(DEVICE)
    opt_vh = torch.optim.AdamW(list(vol_init_mod.ct_fc.parameters()) + list(vol_head.parameters()), lr=3.5e-3, weight_decay=1e-4)
    xc_vg = torch.from_numpy(xc_v).to(DEVICE)
    v8_vg = torch.from_numpy(vol8).to(DEVICE)
    for _ in range(10):
        for ix in torch.randperm(len(xc_vg), device=DEVICE).split(2048):
            zt = F.relu(vol_init_mod.ct_fc((xc_vg[ix] - vol_init_mod.mean_c) * vol_init_mod.inv_std_c))
            loss_v = F.mse_loss(vol_head(zt), v8_vg[ix])
            opt_vh.zero_grad(set_to_none=True); loss_v.backward(); opt_vh.step()
    ct_init_sd = {k: v.detach().cpu().clone() for k, v in vol_init_mod.ct_fc.state_dict().items()}
    del xc_vg, v8_vg, xc_v
    print(f"  Initialized 24-D Contact Tactical/Volatility Projector in {time.perf_counter()-t_vol:.1f}s", flush=True)

    # Pack GPU feature & record tensors
    feats_g = dict(
        xc=torch.from_numpy(xc_all).to(DEVICE),
        xr=torch.from_numpy(xr_all).to(DEVICE),
        bc=torch.from_numpy(bc_all).to(DEVICE),
        br=torch.from_numpy(br_all).to(DEVICE),
        rc=torch.from_numpy(rc_all).to(DEVICE),
    )
    va_feats_g = dict(
        xc=torch.from_numpy(xc_va0).to(DEVICE),
        xr=torch.from_numpy(xr_va0).to(DEVICE),
        bc=torch.from_numpy(bc_va0).to(DEVICE),
        br=torch.from_numpy(br_va0).to(DEVICE),
        rc=torch.from_numpy(rc_va0.astype(bool)).to(DEVICE),
    )
    pop_g = pack_direct_recs_gpu(pop_tr_recs)
    va_g = pack_direct_recs_gpu(pop_va_recs)
    stage1_g = pack_direct_recs_gpu(broad_recs + bellman_recs)
    stage2_g = pack_direct_recs_gpu(pop_tr_recs + bellman_recs)
    sib_g = pack_sib_gpu(sib_pairs)

    # --- Train Variant 1: PureDirectCF_Pop4k (4,000 rollout boards ONLY, answering Question 4!) ---
    print("\n  [Train 1/3] Training PureDirectCF_Pop4k (4,000 rollout boards only)...", flush=True)
    t1 = time.perf_counter()
    torch.manual_seed(202601)
    mod_pop4k = DirectCubefulTorch(mean_c, inv_std_c, mean_r, inv_std_r).to(DEVICE)
    opt_p4 = torch.optim.AdamW(mod_pop4k.parameters(), lr=1.8e-3, weight_decay=5e-4)
    best_v4, best_sd4 = 1e9, None
    for ep in range(1, 29):
        if ep == 18:
            for pg in opt_p4.param_groups:
                pg["lr"] *= 0.3
        mod_pop4k.train()
        for ix in torch.randperm(len(pop_g["bi"]), device=DEVICE).split(512):
            loss = compute_batch_loss(mod_pop4k, feats_g, pop_g, ix, clamped_take_loss=False)
            opt_p4.zero_grad(set_to_none=True); loss.backward(); opt_p4.step()
        if ep % 4 == 0 or ep == 28:
            vc = eval_val_crit(mod_pop4k, va_feats_g, va_g)
            if vc < best_v4:
                best_v4 = vc
                best_sd4 = {k: v.detach().cpu().clone() for k, v in mod_pop4k.state_dict().items()}
    mod_pop4k.load_state_dict(best_sd4)
    dcfn_pop4k = mod_pop4k.export_to_dcfn(ARTIFACTS_DIR / "puredirect_pop4k.dcfn", canonical_1ply=False)
    print(f"  Saved {dcfn_pop4k.name} in {time.perf_counter()-t1:.1f}s (val_crit={best_v4:.5f})", flush=True)

    # Helper to train full zero-leakage 2-stage PureDirectCF (Stage 1 broad + CRN siblings -> Stage 2 rollouts + Bellman + CRN siblings)
    def train_two_stage_direct(*, clamped_take: bool, out_name: str) -> tuple[DirectCubefulTorch, Path]:
        t_m = time.perf_counter()
        torch.manual_seed(202602)
        mod = DirectCubefulTorch(mean_c, inv_std_c, mean_r, inv_std_r).to(DEVICE)
        mod.ct_fc.load_state_dict(ct_init_sd)
        opt = torch.optim.AdamW(mod.parameters(), lr=2.2e-3, weight_decay=2e-4)

        # Stage 1: 10 epochs over 630k broad multi-context + Bellman records + 115k CRN sibling pairs
        for ep in range(1, 11):
            if ep == 7:
                for pg in opt.param_groups:
                    pg["lr"] = 9e-4
            mod.train()
            b_chunks = torch.randperm(len(stage1_g["bi"]), device=DEVICE).split(2048)
            s_chunks = torch.randperm(len(sib_g["ia"]), device=DEVICE).chunk(len(b_chunks))
            for b_ix, s_ix in zip(b_chunks, s_chunks):
                l_val = compute_batch_loss(mod, feats_g, stage1_g, b_ix, clamped_take_loss=clamped_take)
                l_sib = compute_sib_loss(mod, feats_g, sib_g, s_ix) * 3.5
                loss = l_val + l_sib
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

        # Stage 2: 14 epochs co-training on True Cubeful Rollouts + 2-Ply Bellman + Broad Anchor + CRN Siblings
        for pg in opt.param_groups:
            pg["lr"] = 5e-4
        best_vc = eval_val_crit(mod, va_feats_g, va_g)
        best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        for ep in range(1, 15):
            if ep == 9:
                for pg in opt.param_groups:
                    pg["lr"] = 1.8e-4
            mod.train()
            r_chunks = torch.randperm(len(stage2_g["bi"]), device=DEVICE).split(1024)
            br_sub = torch.randperm(len(stage1_g["bi"]), device=DEVICE)[: len(r_chunks) * 2048].chunk(len(r_chunks))
            s_chunks = torch.randperm(len(sib_g["ia"]), device=DEVICE).chunk(len(r_chunks))
            for r_ix, b_ix, s_ix in zip(r_chunks, br_sub, s_chunks):
                l_ro = compute_batch_loss(mod, feats_g, stage2_g, r_ix, clamped_take_loss=clamped_take) * 0.55
                l_anchor = compute_batch_loss(mod, feats_g, stage1_g, b_ix, clamped_take_loss=clamped_take) * 1.15
                l_sib = compute_sib_loss(mod, feats_g, sib_g, s_ix) * 6.0
                loss = l_ro + l_anchor + l_sib
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            if ep % 2 == 0:
                vc = eval_val_crit(mod, va_feats_g, va_g)
                if vc < best_vc:
                    best_vc = vc
                    best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        mod.load_state_dict(best_sd)
        p_out = mod.export_to_dcfn(ARTIFACTS_DIR / out_name, canonical_1ply=False)
        print(f"  Saved {p_out.name} in {time.perf_counter()-t_m:.1f}s (val_crit={best_vc:.5f})", flush=True)
        return mod, p_out

    print("  [Train 2/3] Training PureDirectCF_ClampedTake (Stage-12-style clamped Take loss)...", flush=True)
    mod_clamp, dcfn_clamp = train_two_stage_direct(clamped_take=True, out_name="puredirect_clamped_take.dcfn")

    print("  [Train 3/3] Training PureDirectCF_Full (Unclamped Window Take/Double loss + CRN Sibling Consistency)...", flush=True)
    mod_full, dcfn_full = train_two_stage_direct(clamped_take=False, out_name="puredirect_full.dcfn")
    dcfn_canon = mod_full.export_to_dcfn(ARTIFACTS_DIR / "puredirect_canon1p.dcfn", canonical_1ply=True)

    # Instantiate C++ AVX2 DirectCubefulEngines (ZERO cubeless probabilities!)
    eng_pop4k = native.DirectCubefulEngine(w12.paths[0], w12.paths[1], str(dcfn_pop4k))
    eng_clamp = native.DirectCubefulEngine(w12.paths[0], w12.paths[1], str(dcfn_clamp))
    eng_full = native.DirectCubefulEngine(w12.paths[0], w12.paths[1], str(dcfn_full))
    eng_canon = native.DirectCubefulEngine(w12.paths[0], w12.paths[1], str(dcfn_canon))

    # Strict Parity + Zero-Probability Gate on 128 validation positions!
    val_inps = [dict(board=va_rows[i]["board"], cube_value=int(va_rows[i]["cube_value"]), cube_owner=va_rows[i]["owner"]) for i in range(128)]
    cpp_cds = eng_full.batch_cube_action(val_inps, n_plies=1, n_threads=2, jacoby=True, beaver=True)
    assert not hasattr(cpp_cds[0], "probs") and not hasattr(cpp_cds[0], "cubeless_equity")
    with torch.no_grad():
        mod_full.eval()
        pc, pr = mod_full.build_phi(
            va_feats_g["xc"][:128], va_feats_g["xr"][:128], va_feats_g["bc"][:128], va_feats_g["br"][:128], va_feats_g["rc"][:128]
        )
        diffs = []
        for i in range(128):
            r = va_rows[i]
            mw, ml, po, oo, _, _, _ = outcome_limits_fast(r["board"])
            if exact_outcome_fast(r["board"], po, oo) != 0:
                continue
            p_nd, _, _ = universal_payoff_psi20(r["owner"], int(r["cube_value"]), 0, 0, False, True, True, 0)
            lo, hi = structural_bounds_py(mw, ml, r["owner"], int(r["cube_value"]), 0, 0, False, True, 0)
            py_v = float(mod_full.eval_branch(
                pc[i : i + 1], pr[i : i + 1], va_feats_g["rc"][i : i + 1],
                torch.tensor([p_nd], dtype=torch.float32, device=DEVICE),
                torch.tensor([lo], dtype=torch.float32, device=DEVICE),
                torch.tensor([hi], dtype=torch.float32, device=DEVICE),
            )[0].cpu())
            diffs.append(abs(py_v - float(cpp_cds[i].equity_nd)))
    max_parity_diff = max(diffs)
    print(f"\n  [Parity & Zero-Prob Gate] Max |PyTorch - C++ AVX2| ND diff = {max_parity_diff:.7f}; probs_returned=False", flush=True)
    assert max_parity_diff < 1e-5

    # 3. Held-Out 5-Setting Rollout Suite (20,000 evaluations)
    s12_list = [
        ("Stage12_Janowski",   w12, "janowski"),
        ("Stage12_Prod_2Nets", w12, "branch_net"),
    ]
    direct_list = [
        ("PureDirectCF_Pop4k",       eng_pop4k),
        ("PureDirectCF_ClampedTake", eng_clamp),
        ("PureDirectCF_Canon1P",     eng_canon),
        ("PureDirectCF_Full",        eng_full),
    ]
    ro_summary = score_5setting_rollouts_mixed(s12_list, direct_list)

    # 4. Official 1-Ply PR & Wall-Clock Speed Across All 7 Benchmark Suites!
    from common_utils import score_exact_benchmark

    suites = [
        ("money_17.5k",    load_benchmark_file(resolve_bgsage_path("data/money_benchmark/benchmark.json.gz")), False),
        ("match5pt_18.3k", load_benchmark_file(resolve_bgsage_path("data/match_benchmark/5pt/benchmark.json.gz")), True),
        ("pasko_2.6k",     load_benchmark_file(resolve_bgsage_path("data/pasko_money_benchmark/benchmark.json.gz")), False),
        ("containment",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/containment rollout.jsonl")), False),
        ("massive_bg",     load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/massive backgame rollout.jsonl")), False),
        ("snake_broad",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/snake broad rollout.jsonl")), False),
        ("21_backgame",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/21 backgame rollout.jsonl")), False),
    ]

    print("\n=== OFFICIAL 1-PLY PR & WALL-CLOCK BENCHMARKS (PURE-DIRECT-CF ZERO-PROB vs STAGE 12) ===", flush=True)
    print(f"{'Suite':15s} | {'Engine':26s} | {'TotPR':>6s} | {'ChkPR':>6s} | {'CF!=CL':>6s} | {'CubePR':>6s} | {'DblPR':>6s} | {'TakPR':>6s} | {'Blund':>5s} | {'Time':>5s}", flush=True)
    print("-" * 114, flush=True)

    pr_summary = defaultdict(dict)
    for sname, sdecs, is_m in suites:
        for mname, wcfg, vig_mode in s12_list:
            r = score_exact_benchmark(sdecs, wcfg, level="1ply", vig=vig_mode, is_match=is_m, n_threads=6)
            pr_summary[sname][mname] = r
            print(
                f"{sname:15s} | {mname:26s} | {r['total_pr']:6.3f} | {r['checker_pr']:6.3f} | {r['checker_div_pr']:6.3f} | "
                f"{r['cube_pr']:6.3f} | {r['double_pr']:6.3f} | {r['take_pr']:6.3f} | {r['blunders']:5d} | {r['elapsed_s']:4.2f}s",
                flush=True,
            )
        for mname, eng in direct_list:
            r = score_direct_benchmark(sdecs, eng, n_plies=1, is_match=is_m, n_threads=6)
            pr_summary[sname][mname] = r
            print(
                f"{sname:15s} | {mname:26s} | {r['total_pr']:6.3f} | {r['checker_pr']:6.3f} | {r['checker_div_pr']:6.3f} | "
                f"{r['cube_pr']:6.3f} | {r['double_pr']:6.3f} | {r['take_pr']:6.3f} | {r['blunders']:5d} | {r['elapsed_s']:4.2f}s",
                flush=True,
            )
            if sname in ("money_17.5k", "match5pt_18.3k") and mname == "PureDirectCF_Full":
                print(
                    f"                  └─ [No-BearoffDB Split] Contact ChkPR={r['checker_contact_pr']:.3f} ({r['counts']['contact']} decs) | "
                    f"Pure-Race/Bearoff ChkPR={r['checker_race_pr']:.3f} ({r['counts']['race']} decs)",
                    flush=True,
                )

    # 5. Long-Match (>25-away) Analytic MET vs Legacy Clamping inside PureDirectCF
    long_met_summary = run_long_match_direct(eng_full)

    out_all = dict(
        parity_max_diff=max_parity_diff,
        probs_returned=False,
        rollout_5setting=ro_summary,
        official_1p_pr=dict(pr_summary),
        long_match_met=long_met_summary,
        total_elapsed_s=time.perf_counter() - t_start,
    )
    out_p = ARTIFACTS_DIR / "exp_puredirect_1p_results.json"
    out_p.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\nSaved PureDirectCF 1P results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
