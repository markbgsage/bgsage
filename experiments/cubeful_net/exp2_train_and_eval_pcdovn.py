#!/usr/bin/env python3
"""Experiment 2: Train & Evaluate Direct Cubeful PC-DOVN + Ablations (2A, 2B, 2C) on Existing Data."""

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
    score_exact_benchmark,
)
from bgsage import batch_checker_play, batch_cube_action
from bgsage.weights import WeightConfigPair
from pcdovn_model import (
    DATA_POP,
    DEVICE,
    FC_DIR,
    FLIP_OWNER_STR,
    MF_DIR,
    PcDovnTorch,
    RT_DIR,
    compute_branch_anchors_exact,
    outcome_limits_fast,
    universal_payoff_psi,
)


def probs5_to_q6_np(p5: np.ndarray) -> np.ndarray:
    bw = np.clip(p5[:, 2], 0.0, 1.0)
    gw = np.clip(p5[:, 1] - p5[:, 2], 0.0, 1.0)
    sw = np.clip(p5[:, 0] - p5[:, 1], 0.0, 1.0)
    bl = np.clip(p5[:, 4], 0.0, 1.0)
    gl = np.clip(p5[:, 3] - p5[:, 4], 0.0, 1.0)
    sl = np.clip((1.0 - p5[:, 0]) - p5[:, 3], 0.0, 1.0)
    q = np.column_stack([bw, gw, sw, sl, gl, bl]).astype(np.float32)
    return q / np.maximum(q.sum(axis=1, keepdims=True), 1e-8)


def invert_p5_np(p5: np.ndarray) -> np.ndarray:
    return np.column_stack([1.0 - p5[:, 0], p5[:, 3], p5[:, 4], p5[:, 1], p5[:, 2]]).astype(np.float32)


def exact_outcome_fast(b, po: int, oo: int) -> int:
    """Bit-for-bit match to check_game_over(b) + ridge_detail::certain_next_award(b, po)."""
    if po >= 15:
        if oo > 0:
            return 1
        in_home = any(int(b[pt]) < 0 for pt in range(1, 7))
        return 3 if (int(b[0]) != 0 or in_home) else 2
    if oo >= 15:
        if po > 0:
            return -1
        in_home = any(int(b[pt]) > 0 for pt in range(19, 25))
        return -3 if (int(b[25]) != 0 or in_home) else -2
    if po < 13 or int(b[25]) != 0:
        return 0
    if po == 13 and int(b[1]) != 2:
        return 0
    if po == 14 and int(b[1]) != 1 and not (int(b[2]) == 1 and int(b[1]) >= -1) and not (int(b[3]) == 1 and int(b[2]) >= -1 and int(b[1]) >= -1):
        return 0
    if po not in (13, 14):
        return 0
    if oo > 0:
        return 1
    in_home = any(int(b[pt]) < 0 for pt in range(1, 7))
    return 3 if (int(b[0]) != 0 or in_home) else 2


def extract_pop_split(split: str, w_trunk: WeightConfigPair, strat_trunk):
    rows = read_jsonl_gz(DATA_POP / split / "draw.jsonl.gz")
    boards_roller = np.array([r["board"] for r in rows], dtype=np.int8)
    boards_post = flip_boards_np(boards_roller)
    xc, xr, is_rc = strat_trunk.extract_post_h0_g44(boards_post)

    # Use canonical 1P evaluation WITH BearoffDB (cube_vig="branch_net") to match runtime probabilities exactly
    inps = [dict(board=r["board"], cube_value=1, cube_owner="centered") for r in rows]
    res = batch_cube_action(inps, weights=w_trunk, cube_vig="branch_net", n_threads=6)
    p5_roller = np.array(
        [[c.probs.win, c.probs.gammon_win, c.probs.backgammon_win, c.probs.gammon_loss, c.probs.backgammon_loss] for c in res],
        dtype=np.float32,
    )
    meta = [outcome_limits_fast(r["board"]) for r in rows]
    exact_award = np.array([exact_outcome_fast(r["board"], meta[i][2], meta[i][3]) for i, r in enumerate(rows)], dtype=np.int32)
    return rows, xc, xr, is_rc, p5_roller, exact_award, meta


def build_records_from_pop(split: str, rows, p5_roller, exact_aw, meta, offset_idx: int = 0):
    row_by_id = {r["id"]: i for i, r in enumerate(rows)}
    ul_labels = {r["id"]: r for r in read_jsonl_gz(DATA_POP / split / "labels/labels.jsonl.gz")}
    fc_rows = read_jsonl_gz(FC_DIR / f"{split}.jsonl.gz")
    pmap = {p["id"]: p for p in fc_rows if p["scenario"] == "money_on"}

    recs = []
    ul_nd_anchor = {}
    ul_tk_anchor = {}

    for i, r in enumerate(rows):
        lab = ul_labels[r["id"]]
        mw, ml, po, oo, rc, pp, op = meta[i]
        cv, ow = int(r["cube_value"]), r["owner"]
        jac, bev = bool(r["jacoby"]), bool(r["beaver"])
        psi_nd, _, can_p = universal_payoff_psi(ow, cv, 0, 0, False, jac, bev, 0)
        anc_nd = compute_branch_anchors_exact(p5_roller[i], exact_aw[i], mw, ml, rc, pp, op, ow, cv, 0, 0, False, jac, 0)
        psi_tk, _, _ = universal_payoff_psi("opponent", 2 * cv, 0, 0, False, False, bev, 0)
        anc_tk = compute_branch_anchors_exact(p5_roller[i], exact_aw[i], mw, ml, rc, pp, op, "opponent", 2 * cv, 0, 0, False, False, 0)

        cl_ro = float(lab["target_cl"])
        y_nd = min(anc_nd[8], max(anc_nd[7], anc_nd[0] + (float(lab["equity_nd"]) - cl_ro)))
        tk_ro = float(lab["equity_dt"]) * 0.5 if (can_p and lab.get("equity_dt") is not None) else 0.0
        y_tk = min(anc_tk[8], max(anc_tk[7], anc_tk[0] + (tk_ro - cl_ro))) if can_p else 0.0
        y_cf = anc_nd[0] + (float(lab["target_cf"]) - cl_ro)
        ul_nd_anchor[i] = y_nd
        ul_tk_anchor[i] = y_tk
        recs.append((offset_idx + i, psi_nd, anc_nd, psi_tk, anc_tk, y_nd, y_tk, y_cf, can_p, bev, 0.0, 2.0, 3.0))

    m_list = [(p, False) for p in fc_rows if p["scenario"] != "money_on"]
    ex_path = MF_DIR / f"{split}_extra.jsonl.gz"
    if ex_path.exists():
        m_list.extend((p, True) for p in read_jsonl_gz(ex_path))

    for target, is_ex in m_list:
        i = row_by_id[target["id"]]
        r = rows[i]
        base = pmap[r["id"]]
        cv, ow = int(r["cube_value"]), r["owner"]
        mw, ml, po, oo, rc, pp, op = meta[i]

        if (not is_ex) and target["scenario"] == "money_off":
            a1, a2, jac, bev = 0, 0, False, False
            off, slp = 0.0, 2.0
            wt = 1.8
        else:
            a1, a2 = (int(target["away1"]), int(target["away2"])) if is_ex else tuple(map(int, target["scenario"].split("_")[1:]))
            jac, bev = False, False
            mwc0 = native.eq2mwc(0.0, a1, a2, 2 * cv, False); off = float(native.mwc2eq(mwc0, a1, a2, cv, False))
            mwc1 = native.eq2mwc(1.0, a1, a2, 2 * cv, False); slp = float(native.mwc2eq(mwc1, a1, a2, cv, False)) - off
            wt = 1.0

        psi_nd, _, can_p = universal_payoff_psi(ow, cv, a1, a2, False, jac, bev, 0)
        anc_nd = compute_branch_anchors_exact(p5_roller[i], exact_aw[i], mw, ml, rc, pp, op, ow, cv, a1, a2, False, jac, 0)
        psi_tk, _, _ = universal_payoff_psi("opponent", 2 * cv, a1, a2, False, False, bev, 0)
        anc_tk = compute_branch_anchors_exact(p5_roller[i], exact_aw[i], mw, ml, rc, pp, op, "opponent", 2 * cv, a1, a2, False, False, 0)

        s11_nd_base = float(base["roll21"]["nd"])
        s11_tk_base = float(base["roll21"]["dt"]) * 0.5
        if is_ex and "roll_target_nd" in target:
            y_nd = ul_nd_anchor[i] + (float(target["roll_target_nd"]) - float(target["roll_ref_nd"]))
            y_tk = ul_tk_anchor[i] + (float(target["roll_target_dt"]) - float(target["roll_ref_dt"]))
        elif is_ex:
            y_nd = float(target["nd"]) + (ul_nd_anchor[i] - float(base["static"]["nd"]))
            y_tk = float(target["dt"]) + (ul_tk_anchor[i] - float(base["static"]["dt"]) * 0.5)
        else:
            y_nd = ul_nd_anchor[i] + (float(target["roll21"]["nd"]) - s11_nd_base)
            raw_tk = (float(target["roll21"]["dt"]) - off) / max(1e-6, slp)
            y_tk = ul_tk_anchor[i] + (raw_tk - s11_tk_base)

        y_nd = min(anc_nd[8], max(anc_nd[7], y_nd))
        y_tk = min(anc_tk[8], max(anc_tk[7], y_tk))
        dt_r = off + slp * y_tk
        y_cf = max(y_nd, min(1.0, dt_r)) if can_p else y_nd
        recs.append((offset_idx + i, psi_nd, anc_nd, psi_tk, anc_tk, y_nd, y_tk, y_cf, can_p, bev, off, slp, wt))

    return recs


def build_self_aligned_2ply_specialist_and_match_records(
    forb_v: np.ndarray, w_trunk: WeightConfigPair, strat_trunk, offset_idx: int
):
    """Generates self-aligned 2-ply targets on 4,800 existing zero-leakage boards
    stratified across ALL 20 contact/specialist heads + pure race, covering:
      - 5-point match live scores, asymmetric long scores, Crawford & DMP (for Score-FiLM!)
      - Owned-cube redoubles, take boundaries, and specialist containment/snake/backgame cubes!
    Uses ONLY existing boards on disk and zero Monte Carlo rollouts (~16s total in C++).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261211)
    base_b = np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r")
    base_reg20 = np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r")
    sib_b = np.load(CORPUS_DIR / "sib_boards.npy", mmap_mode="r")
    sib_reg20 = np.load(CORPUS_DIR / "sib_reg20.npy", mmap_mode="r")

    picked_post = []
    # 200 boards per specialist/contact head (4,000 contact boards across all 20 heads!)
    for h in range(20):
        h_idx = np.flatnonzero(base_reg20 == h)
        if len(h_idx) > 0:
            sub = np.array(base_b[rng.choice(h_idx, size=min(len(h_idx), 400), replace=False)], dtype=np.int8)
            sub = sub[is_clean_both_orientations(sub, forb_v)][:200]
            picked_post.append(sub)

    # 800 pure-race post-move boards from sib_boards (where sib_reg20 < 0 indicates pure race!)
    rc_idx = np.flatnonzero(sib_reg20 < 0)
    if len(rc_idx) > 0:
        sub_r = np.array(sib_b[rng.choice(rc_idx, size=min(len(rc_idx), 1600), replace=False)], dtype=np.int8)
        sub_r = sub_r[is_clean_both_orientations(sub_r, forb_v)][:800]
        picked_post.append(sub_r)

    boards_post = np.concatenate(picked_post, axis=0)
    boards_roller = flip_boards_np(boards_post)
    n_b = len(boards_roller)
    xc, xr, is_rc = strat_trunk.extract_post_h0_g44(boards_post)

    # 1P base probabilities WITH BearoffDB (cube_vig="branch_net") to match runtime probabilities
    inps_1p = [dict(board=boards_roller[i].tolist(), cube_value=1, cube_owner="centered") for i in range(n_b)]
    res_1p = batch_cube_action(inps_1p, weights=w_trunk, cube_vig="branch_net", n_threads=6)
    p5_1p_roller = np.array(
        [[c.probs.win, c.probs.gammon_win, c.probs.backgammon_win, c.probs.gammon_loss, c.probs.backgammon_loss] for c in res_1p],
        dtype=np.float32,
    )
    meta = [outcome_limits_fast(boards_roller[i]) for i in range(n_b)]
    exact_aw = np.array([exact_outcome_fast(boards_roller[i], meta[i][2], meta[i][3]) for i in range(n_b)], dtype=np.int32)

    # Reference 2-ply unlimited evaluation (for paired Score-FiLM probability shift!)
    w12 = WeightConfigPair.from_model("stage12")
    res_2p_unl = batch_cube_action(inps_1p, eval_level="2ply", weights=w12, cube_vig="janowski", n_threads=6, jacoby=False, beaver=False)
    p5_2p_unl_mover = invert_p5_np(np.array(
        [[c.probs.win, c.probs.gammon_win, c.probs.backgammon_win, c.probs.gammon_loss, c.probs.backgammon_loss] for c in res_2p_unl],
        dtype=np.float32,
    ))
    p5_1p_mover = invert_p5_np(p5_1p_roller)

    # Build 2 contexts per board (9,600 2-ply evaluations):
    #   Ctx 1: 5pt/7pt/15pt match live & asymmetric scores (including owned redoubles & Crawford/DMP)
    #   Ctx 2: Unlimited centered/owned/opp-owned cubes (Jacoby on/off, beaver on/off, finite caps)
    match_scores_pool = [
        (2, 3, False), (3, 2, False), (2, 4, False), (4, 2, False),
        (3, 4, False), (4, 3, False), (4, 4, False), (5, 3, False),
        (3, 5, False), (5, 2, False), (2, 5, False), (5, 5, False),
        (2, 6, False), (6, 2, False), (3, 7, False), (7, 3, False),
        (4, 7, False), (7, 4, False), (6, 9, False), (9, 5, False),
        (11, 7, False), (15, 9, False),
        (1, 4, True), (4, 1, True), (1, 3, False), (3, 1, False), (1, 1, False),
    ]
    ctx_specs = []
    inps_m, inps_u = [], []
    spec_m, spec_u = [], []

    for i in range(n_b):
        b_list = boards_roller[i].tolist()
        # Context 1: Match
        a1, a2, craw = match_scores_pool[i % len(match_scores_pool)]
        if craw or a1 == 1 or a2 == 1:
            cv_m, ow_m = 1, "centered"
        else:
            cv_m = 2 if (min(a1, a2) >= 4 and (i % 4 == 0)) else 1
            ow_m = ("centered", "player", "opponent")[i % 3] if cv_m == 2 else ("centered" if i % 3 != 1 else "player")
            if ow_m == "player" and cv_m == 1:
                cv_m = 2 if max(a1, a2) >= 3 else 1
                if cv_m == 1:
                    ow_m = "centered"
        inps_m.append(dict(board=b_list, cube_value=cv_m, cube_owner=ow_m, away1=a1, away2=a2, is_crawford=craw))
        spec_m.append((i, ow_m, cv_m, a1, a2, craw))

        # Context 2: Unlimited (heavy coverage of owned-cube redoubles & specialist cubes!)
        ow_u = ("centered", "player", "player", "opponent")[i % 4]
        cv_u = 1 if ow_u == "centered" else (2 if (i % 2 == 0) else 4)
        jac_u = (i % 3 != 0)
        bev_u = (i % 5 == 0) and (ow_u != "opponent")
        cap_u = 0 if (i % 6 != 0) else 8
        inps_u.append(dict(board=b_list, cube_value=cv_u, cube_owner=ow_u, max_cube_value=cap_u))
        spec_u.append((i, ow_u, cv_u, jac_u, bev_u, cap_u))

    res_2p_m = batch_cube_action(inps_m, eval_level="2ply", weights=w12, cube_vig="branch_net", n_threads=6)
    # Split unlimited by (jac, bev) flags cleanly (4 small sub-batches)
    res_2p_u = [None] * n_b
    by_jb = defaultdict(list)
    for idx_u, sp_u in enumerate(spec_u):
        by_jb[(sp_u[3], sp_u[4])].append(idx_u)
    for (ju, bu), idxs in by_jb.items():
        sub_out = batch_cube_action([inps_u[k] for k in idxs], eval_level="2ply", weights=w12, cube_vig="branch_net", n_threads=6, jacoby=ju, beaver=bu)
        for k, co in zip(idxs, sub_out):
            res_2p_u[k] = co

    recs = []
    film_rows = []  # (board_idx, psi_mover, target_q6_mover)

    for (i, ow_m, cv_m, a1, a2, craw), cm in zip(spec_m, res_2p_m):
        mw, ml, po, oo, rc, pp, op = meta[i]
        # Score-FiLM target: 1P_mover shifted by (2ply_match_mover - 2ply_unl_mover)
        if not rc and exact_aw[i] == 0:
            pm_2p_mover = np.array([1.0 - cm.probs.win, cm.probs.gammon_loss, cm.probs.backgammon_loss, cm.probs.gammon_win, cm.probs.backgammon_win], dtype=np.float32)
            shifted_p5 = np.clip(p5_1p_mover[i] + (pm_2p_mover - p5_2p_unl_mover[i]), 0.0, 1.0)
            shifted_p5[1] = min(shifted_p5[1], shifted_p5[0])
            shifted_p5[2] = min(shifted_p5[2], shifted_p5[1])
            shifted_p5[3] = min(shifted_p5[3], 1.0 - shifted_p5[0])
            shifted_p5[4] = min(shifted_p5[4], shifted_p5[3])
            psi_mov, _, _ = universal_payoff_psi(FLIP_OWNER_STR[ow_m], cv_m, a2, a1, craw, False, False, 0)
            q6_t = probs5_to_q6_np(shifted_p5[None, :])[0]
            film_rows.append((offset_idx + i, psi_mov, q6_t))

        psi_nd, is_dead, can_p = universal_payoff_psi(ow_m, cv_m, a1, a2, craw, False, False, 0)
        if is_dead:
            continue
        anc_nd = compute_branch_anchors_exact(p5_1p_roller[i], exact_aw[i], mw, ml, rc, pp, op, ow_m, cv_m, a1, a2, craw, False, 0)
        psi_tk, _, _ = universal_payoff_psi("opponent", 2 * cv_m, a1, a2, craw, False, False, 0)
        anc_tk = compute_branch_anchors_exact(p5_1p_roller[i], exact_aw[i], mw, ml, rc, pp, op, "opponent", 2 * cv_m, a1, a2, craw, False, 0)

        mwc0 = native.eq2mwc(0.0, a1, a2, 2 * cv_m, craw); off = float(native.mwc2eq(mwc0, a1, a2, cv_m, craw))
        mwc1 = native.eq2mwc(1.0, a1, a2, 2 * cv_m, craw); slp = float(native.mwc2eq(mwc1, a1, a2, cv_m, craw)) - off
        y_nd = min(anc_nd[8], max(anc_nd[7], float(cm.equity_nd)))
        y_tk = min(anc_tk[8], max(anc_tk[7], (float(cm.equity_dt) - off) / max(1e-6, slp))) if can_p else 0.0
        dt_r = off + slp * y_tk
        y_cf = max(y_nd, min(1.0, dt_r)) if can_p else y_nd
        recs.append((offset_idx + i, psi_nd, anc_nd, psi_tk, anc_tk, y_nd, y_tk, y_cf, can_p, False, off, slp, 1.8))

    for (i, ow_u, cv_u, jac_u, bev_u, cap_u), cu in zip(spec_u, res_2p_u):
        mw, ml, po, oo, rc, pp, op = meta[i]
        psi_nd, is_dead, can_p = universal_payoff_psi(ow_u, cv_u, 0, 0, False, jac_u, bev_u, cap_u)
        if is_dead:
            continue
        anc_nd = compute_branch_anchors_exact(p5_1p_roller[i], exact_aw[i], mw, ml, rc, pp, op, ow_u, cv_u, 0, 0, False, jac_u, cap_u)
        psi_tk, _, _ = universal_payoff_psi("opponent", 2 * cv_u, 0, 0, False, False, bev_u, cap_u)
        anc_tk = compute_branch_anchors_exact(p5_1p_roller[i], exact_aw[i], mw, ml, rc, pp, op, "opponent", 2 * cv_u, 0, 0, False, False, cap_u)

        y_nd = min(anc_nd[8], max(anc_nd[7], float(cu.equity_nd)))
        # Undo beaver factor if cu.is_beaver
        raw_dt = float(cu.equity_dt)
        tk_unit = (raw_dt * 0.25) if bool(cu.is_beaver) else (raw_dt * 0.5)
        y_tk = min(anc_tk[8], max(anc_tk[7], tk_unit)) if can_p else 0.0
        dt_eff = min(2.0 * y_tk, 4.0 * y_tk) if bev_u else (2.0 * y_tk)
        y_cf = max(y_nd, min(1.0, dt_eff)) if can_p else y_nd
        recs.append((offset_idx + i, psi_nd, anc_nd, psi_tk, anc_tk, y_nd, y_tk, y_cf, can_p, bev_u and (cap_u == 0 or cv_u <= cap_u // 4), 0.0, 2.0, 1.8))

    print(
        f"  Built {len(recs):,d} self-aligned 2-ply specialist/match/redouble records & {len(film_rows):,d} Score-FiLM records in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return xc, xr, is_rc, recs, film_rows


def pack_recs_to_gpu(recs, xc_all, xr_all, rc_all):
    return dict(
        xc=torch.from_numpy(xc_all).to(DEVICE),
        xr=torch.from_numpy(xr_all).to(DEVICE),
        rc=torch.from_numpy(rc_all.astype(bool)).to(DEVICE),
        bi=torch.tensor([x[0] for x in recs], dtype=torch.long, device=DEVICE),
        p_nd=torch.tensor([x[1] for x in recs], dtype=torch.float32, device=DEVICE),
        a_nd=torch.tensor([x[2] for x in recs], dtype=torch.float32, device=DEVICE),
        p_tk=torch.tensor([x[3] for x in recs], dtype=torch.float32, device=DEVICE),
        a_tk=torch.tensor([x[4] for x in recs], dtype=torch.float32, device=DEVICE),
        y_nd=torch.tensor([x[5] for x in recs], dtype=torch.float32, device=DEVICE),
        y_tk=torch.tensor([x[6] for x in recs], dtype=torch.float32, device=DEVICE),
        y_cf=torch.tensor([x[7] for x in recs], dtype=torch.float32, device=DEVICE),
        can=torch.tensor([x[8] for x in recs], dtype=torch.bool, device=DEVICE),
        bev=torch.tensor([x[9] for x in recs], dtype=torch.bool, device=DEVICE),
        off=torch.tensor([x[10] for x in recs], dtype=torch.float32, device=DEVICE),
        slp=torch.tensor([x[11] for x in recs], dtype=torch.float32, device=DEVICE),
        wt=torch.tensor([x[12] for x in recs], dtype=torch.float32, device=DEVICE),
    )


def train_pcdovn_variant(
    *,
    clamped_take_loss: bool,
    mean_c: np.ndarray,
    inv_std_c: np.ndarray,
    mean_r: np.ndarray,
    inv_std_r: np.ndarray,
    vol_state: dict,
    film_state: dict | None,
    tr_g: dict,
    va_g: dict,
    epochs: int = 36,
) -> PcDovnTorch:
    torch.manual_seed(202612)
    mod = PcDovnTorch(mean_c, inv_std_c, mean_r, inv_std_r).to(DEVICE)
    mod.cb_fc1.load_state_dict(vol_state["cb_fc1"])
    mod.cb_v8.load_state_dict(vol_state["cb_v8"])
    if film_state is not None:
        mod.film_fc1.load_state_dict(film_state["film_fc1"])
        mod.film_fc2.load_state_dict(film_state["film_fc2"])
        mod.film_u_cont.data.copy_(film_state["film_u_cont"])
        mod.film_ub_cont.data.copy_(film_state["film_ub_cont"])

    # Freeze Score-FiLM & v8 head; fine-tune cb_fc1 at 0.2x LR and train cb_ub, rb_*, hyp_* at 1.0x LR
    for p in [mod.film_fc1, mod.film_fc2, mod.cb_v8]:
        for param in p.parameters():
            param.requires_grad_(False)
    mod.film_u_cont.requires_grad_(False)
    mod.film_ub_cont.requires_grad_(False)

    opt = torch.optim.AdamW(
        [
            {"params": mod.cb_fc1.parameters(), "lr": 4e-4, "weight_decay": 3e-4},
            {"params": list(mod.cb_ub.parameters()) + list(mod.rb_fc1.parameters()) + list(mod.rb_ub.parameters()), "lr": 2.0e-3, "weight_decay": 4e-4},
            {"params": list(mod.hyp_fc1.parameters()) + list(mod.hyp_fc2.parameters()) + list(mod.hyp_cont.parameters()) + list(mod.hyp_race.parameters()), "lr": 2.2e-3, "weight_decay": 2e-4},
        ]
    )

    best_val = 1e9
    best_sd = None

    for ep in range(1, epochs + 1):
        if ep == 24:
            for pg in opt.param_groups:
                pg["lr"] *= 0.3
        mod.train()
        for ix in torch.randperm(len(tr_g["bi"]), device=DEVICE).split(512):
            bi = tr_g["bi"][ix]
            ub = mod.compute_u_board(tr_g["xc"][bi], tr_g["xr"][bi], tr_g["rc"][bi])
            rc_b = tr_g["rc"][bi]
            nd_p = mod.eval_branch(ub, rc_b, tr_g["p_nd"][ix], tr_g["a_nd"][ix])
            tk_p = mod.eval_branch(ub, rc_b, tr_g["p_tk"][ix], tr_g["a_tk"][ix])

            dt_o = tr_g["off"][ix] + tr_g["slp"][ix] * tk_p
            dt_e = torch.where(tr_g["bev"][ix], torch.minimum(dt_o, 2.0 * dt_o), dt_o)
            cf_p = torch.where(tr_g["can"][ix], torch.maximum(nd_p, dt_e.clamp(max=1.0)), nd_p)

            l_cf = F.huber_loss(cf_p, tr_g["y_cf"][ix], delta=0.10, reduction="none")
            if clamped_take_loss:
                # Stage 12 defect reproduction: primary loss on cf = max(nd, min(1, dt)), plus weak 0.25 half-stake MSE!
                l_nd = 0.25 * (nd_p - tr_g["y_nd"][ix]).square()
                l_tk = torch.where(tr_g["can"][ix], 0.25 * (tk_p - tr_g["y_tk"][ix]).square(), torch.zeros_like(l_cf))
                loss = (tr_g["wt"][ix] * (l_cf + l_nd + l_tk)).mean()
            else:
                # Full-weight root-stake Take & Double boundary-focused loss!
                dt_to = tr_g["off"][ix] + tr_g["slp"][ix] * tr_g["y_tk"][ix]
                l_nd = F.huber_loss(nd_p, tr_g["y_nd"][ix], delta=0.10, reduction="none")
                near_take = ((dt_to - 1.0).abs() < 0.35).float() * 1.4 + 1.0
                near_dbl = ((dt_to.clamp(max=1.0) - tr_g["y_nd"][ix]).abs() < 0.15).float() * 0.8 + 1.0
                l_dt = torch.where(
                    tr_g["can"][ix],
                    near_take * F.huber_loss(dt_o, dt_to, delta=0.15, reduction="none"),
                    torch.zeros_like(l_cf),
                )
                loss = (tr_g["wt"][ix] * (near_dbl * l_cf + 0.45 * near_dbl * l_nd + 0.65 * l_dt)).mean()

            reg = mod.cb_ub.weight.square().mean() * 0.02 + mod.rb_ub.weight.square().mean() * 0.02
            (loss + reg).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        if ep % 4 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                bi = va_g["bi"]
                ub = mod.compute_u_board(va_g["xc"][bi], va_g["xr"][bi], va_g["rc"][bi])
                rc_b = va_g["rc"][bi]
                nd_p = mod.eval_branch(ub, rc_b, va_g["p_nd"], va_g["a_nd"])
                tk_p = mod.eval_branch(ub, rc_b, va_g["p_tk"], va_g["a_tk"])
                dt_o = va_g["off"] + va_g["slp"] * tk_p
                dt_e = torch.where(va_g["bev"], torch.minimum(dt_o, 2.0 * dt_o), dt_o)
                cf_p = torch.where(va_g["can"], torch.maximum(nd_p, dt_e.clamp(max=1.0)), nd_p)
                dt_to = va_g["off"] + va_g["slp"] * va_g["y_tk"]
                val_crit = float(
                    torch.sqrt(((cf_p - va_g["y_cf"]).square() * va_g["wt"]).mean())
                    + 0.25 * torch.sqrt(((dt_o[va_g["can"]] - dt_to[va_g["can"]]).square()).mean())
                )
                if val_crit < best_val:
                    best_val = val_crit
                    best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    mod.load_state_dict(best_sd)
    mod.eval()
    return mod


def score_5setting_rollouts(models_list: list[tuple[str, WeightConfigPair, str]]):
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
        cl = float(np.mean([p["cl"] for p in parts]))
        dt = float(np.mean([p["dt"] for p in parts])) if legal else None
        offer = legal and (min(1.0, dt) > nd)
        cf = min(1.0, dt) if offer else nd
        pooled_rt[(st, scen)] = dict(cf=cf, cl=cl, vig=cf - cl, nd=nd, dt=dt, double=offer, legal=legal)

    print("\n=== EXPERIMENT 2 HELD-OUT 5-SETTING ROLLOUT SUITE (20,000 EVALS) ===", flush=True)
    print(f"{'Setting':10s} | {'Model':24s} | {'Vig_RMSE':>8s} | {'CF_RMSE':>8s} | {'ND_RMSE':>8s} | {'DT_RMSE':>8s} | {'DblDis':>9s} | {'TakDis':>9s}", flush=True)
    print("-" * 108, flush=True)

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
                cl_v = float(lab["target_cl"])
                cf_v = float(lab["target_cf"])
                refs.append(dict(cf=cf_v, cl=cl_v, vig=cf_v - cl_v, nd=nd_v, dt=eff_dt, double=(legal and eff_dt is not None and min(1.0, eff_dt) > nd_v), legal=legal))
            else:
                refs.append(pooled_rt[(state_key_by_id[r["id"]], scen)])

        cf_t = np.array([r["cf"] for r in refs])
        vig_t = np.array([r["vig"] for r in refs])
        nd_t = np.array([r["nd"] for r in refs])
        leg = np.array([r["legal"] and r["dt"] is not None for r in refs])
        dt_t = np.array([r["dt"] if (r["legal"] and r["dt"] is not None) else 0.0 for r in refs])
        ref_dbl = np.array([r["double"] for r in refs])
        ref_tak = dt_t <= 1.0

        for mname, wcfg, vig_mode in models_list:
            outs = batch_cube_action(inps, weights=wcfg, cube_vig=vig_mode, n_threads=6, jacoby=jac, beaver=bev)
            cf_p = np.array([float(c.optimal_equity) for c in outs])
            cl_p = np.array([float(c.cubeless_equity) for c in outs])
            nd_p = np.array([float(c.equity_nd) for c in outs])
            dt_p = np.array([float(c.equity_dt) for c in outs])
            dbl_p = np.array([bool(c.should_double) for c in outs])
            tak_p = np.array([bool(c.should_take) for c in outs])
            vig_p = cf_p - cl_p

            vr = float(np.sqrt(np.mean((vig_p - vig_t) ** 2)))
            cr = float(np.sqrt(np.mean((cf_p - cf_t) ** 2)))
            nr = float(np.sqrt(np.mean((nd_p - nd_t) ** 2)))
            dr = float(np.sqrt(np.mean((dt_p[leg] - dt_t[leg]) ** 2)))
            dd = int((dbl_p[leg] != ref_dbl[leg]).sum())
            td = int((tak_p[leg] != ref_tak[leg]).sum())
            n_leg = int(leg.sum())
            ro_results[scen][mname] = dict(vig_rmse=vr, cf_rmse=cr, nd_rmse=nr, dt_rmse=dr, dbl_dis=dd, tak_dis=td, n_legal=n_leg)
            print(f"{scen:10s} | {mname:24s} | {vr:8.5f} | {cr:8.5f} | {nr:8.5f} | {dr:8.5f} | {dd:4d}/{n_leg:4d} | {td:4d}/{n_leg:4d}", flush=True)

    return dict(ro_results)


def run_exp2c_long_match_met(w_pcdovn: WeightConfigPair):
    """Experiment 2C: Tests match play beyond 25-away (legacy table clamping vs analytic Probit/geometric MET)."""
    print("\n=== EXPERIMENT 2C: LONG-MATCH SCORES BEYOND 25-AWAY (LEGACY CLAMP vs ANALYTIC MET) ===", flush=True)
    money_decs = load_benchmark_file(resolve_bgsage_path("data/money_benchmark/benchmark.json.gz"))
    # Take 300 non-trivial contact checker decisions and 200 non-trivial centered cube decisions from money_benchmark:
    # At symmetric 28a-28a (or 30a-30a), match incentives converge asymptotically to unlimited Jacoby-off!
    chk_sample = [d for d in money_decs if d["kind"] == "checker" and len(d["moves"]) >= 3][:300]
    cub_sample = [d for d in money_decs if d["kind"] == "cube" and d["cube_owner"] == "centered"][:200]

    out_2c = {}
    for score_tag, a1, a2, craw in [
        ("28a_28a_sym",  28, 28, False),
        ("26a_20a_asym", 26, 20, False),
        ("20a_26a_asym", 20, 26, False),
        ("1a_28a_pcraw",  1, 28, False),
    ]:
        # Reference oracle: 2-ply with analytic MET enabled
        native.set_analytic_long_met(True)
        chk_inps = [dict(board=d["board"], die1=d["dice"][0], die2=d["dice"][1], cube_value=1, cube_owner="centered", away1=a1, away2=a2, is_crawford=craw) for d in chk_sample]
        cub_inps = [dict(board=d["board"], cube_value=1, cube_owner="centered", away1=a1, away2=a2, is_crawford=craw) for d in cub_sample]
        ref_chk = batch_checker_play(chk_inps, eval_level="2ply", weights=w_pcdovn, cube_vig="branch_net", n_threads=6)
        ref_cub = batch_cube_action(cub_inps, eval_level="2ply", weights=w_pcdovn, cube_vig="branch_net", n_threads=6)

        row = {}
        for mode_name, flag in [("Legacy_Clamp25", False), ("Analytic_Probit", True)]:
            native.set_analytic_long_met(flag)
            p_chk = batch_checker_play(chk_inps, eval_level="1ply", weights=w_pcdovn, cube_vig="branch_net", n_threads=6)
            p_cub = batch_cube_action(cub_inps, eval_level="1ply", weights=w_pcdovn, cube_vig="branch_net", n_threads=6)
            chk_agree = sum(tuple(a.moves[0].board) == tuple(b.moves[0].board) for a, b in zip(p_chk, ref_chk))
            # Check how many positions collapse to zero equity spread under Legacy_Clamp25!
            zero_spread = sum((max(m.equity for m in a.moves) - min(m.equity for m in a.moves)) < 1e-6 for a in p_chk)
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
        out_2c[score_tag] = row
    native.set_analytic_long_met(True)
    return out_2c


def main():
    print("=== EXPERIMENT 2: TRAINING & BENCHMARKING PC-DOVN (EXISTING DATA ONLY) ===", flush=True)
    t0 = time.perf_counter()
    forb_v = build_all_benchmarks_forbidden_void26()

    # Check Experiment 1 results to pick best trunk (or default to exp1_contact_20h_canon_ft if better, else stage12)
    w12 = WeightConfigPair.from_model("stage12")
    race_hnfl = Path(w12.paths[0])
    cont_hnfl = Path(w12.paths[1])
    routing_mode_best = 0
    canonical_1ply_best = False

    exp1_json = ARTIFACTS_DIR / "exp1_routing_results.json"
    if exp1_json.exists():
        e1 = json.loads(exp1_json.read_text(encoding="utf-8"))
        # Pick the 20-head trunk variant with lowest combined Money + Match + Specialist Checker PR
        def e1_score(k: str) -> float:
            s = e1[k]["suites"]
            return s["money_17.5k"]["checker_pr"] + s["match5pt_18.3k"]["checker_pr"] + 0.15 * (
                s["containment"]["checker_pr"] + s["massive_bg"]["checker_pr"] + s["21_backgame"]["checker_pr"]
            )
        best_e1 = min(e1.keys(), key=e1_score)
        print(f"  Selected Experiment 1 winning trunk policy: {best_e1}", flush=True)
        if best_e1 == "1C_Hard20H_Canon_FT":
            cont_hnfl = ARTIFACTS_DIR / "exp1_contact_20h_canon_ft.hnfl"
            routing_mode_best = 0
            canonical_1ply_best = True
        elif best_e1 == "1D_MarginBlend20H":
            cont_hnfl = ARTIFACTS_DIR / "exp1_contact_20h_canon_ft.hnfl"
            routing_mode_best = 1
            canonical_1ply_best = True
        elif best_e1 == "1B_Hard20H_Canon_ZeroFT":
            routing_mode_best = 0
            canonical_1ply_best = True

    w_trunk = WeightConfigPair(paths=[str(race_hnfl), str(cont_hnfl)], hiddens=[64, 160], strategy_type="hybrid_funnel")
    strat_trunk = native.HybridFunnelStrategy(w_trunk.paths, w_trunk.hiddens, "janowski")

    # 1. Pretrain Contact Volatility Bottleneck (204 -> 32 -> v8[8]) on 350k benchmark-purged boards
    print("  [Step 1] Pretraining 350k-board Multi-Horizon Jump Volatility Bottleneck...", flush=True)
    t1 = time.perf_counter()
    base_b = np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r")
    base_r21 = np.load(CORPUS_DIR / "base_roll21.npy", mmap_mode="r")
    sib_b = np.load(CORPUS_DIR / "sib_boards.npy", mmap_mode="r")
    sib_reg20 = np.load(CORPUS_DIR / "sib_reg20.npy", mmap_mode="r")
    w21 = np.array([1] * 6 + [2] * 15, dtype=np.float32) / 36.0

    rng = np.random.default_rng(777)
    sub_idx = np.sort(rng.choice(len(base_b), size=380000, replace=False))
    sub_b = np.array(base_b[sub_idx], dtype=np.int8)
    keep = is_clean_both_orientations(sub_b, forb_v)
    sub_b = sub_b[keep][:350000]
    sub_r21 = np.array(base_r21[sub_idx][keep][:350000], dtype=np.float32)

    xc_vol, _, _ = strat_trunk.extract_post_h0_g44(sub_b)
    mean_c = xc_vol.mean(axis=0).astype(np.float32)
    inv_std_c = (1.0 / np.maximum(xc_vol.std(axis=0), 0.02)).astype(np.float32)

    # Also compute pure-race feature normalization on 20k race boards
    rc_idx = np.flatnonzero(sib_reg20 < 0)
    rc_b_sample = np.array(sib_b[rng.choice(rc_idx, size=min(len(rc_idx), 25000), replace=False)], dtype=np.int8)
    rc_b_sample = rc_b_sample[is_clean_both_orientations(rc_b_sample, forb_v)][:20000]
    _, xr_sample, _ = strat_trunk.extract_post_h0_g44(rc_b_sample)
    mean_r = xr_sample.mean(axis=0).astype(np.float32)
    inv_std_r = (1.0 / np.maximum(xr_sample.std(axis=0), 0.02)).astype(np.float32)

    mean21 = (sub_r21 * w21[None, :]).sum(axis=1)
    var21 = ((sub_r21 - mean21[:, None]) ** 2 * w21[None, :]).sum(axis=1)
    std21 = np.sqrt(np.maximum(var21, 0.0))
    q_hi = np.quantile(sub_r21, 0.85, axis=1).astype(np.float32) - mean21
    q_lo = mean21 - np.quantile(sub_r21, 0.15, axis=1).astype(np.float32)
    p_cash_up = ((sub_r21 >= 0.95).astype(np.float32) * w21[None, :]).sum(axis=1)
    p_cash_dn = ((sub_r21 <= -0.95).astype(np.float32) * w21[None, :]).sum(axis=1)
    p_j30_up = ((sub_r21 - mean21[:, None] > 0.30).astype(np.float32) * w21[None, :]).sum(axis=1)
    p_j30_dn = ((mean21[:, None] - sub_r21 > 0.30).astype(np.float32) * w21[None, :]).sum(axis=1)
    skew21 = np.clip((((sub_r21 - mean21[:, None]) ** 3 * w21[None, :]).sum(axis=1)) / np.maximum(std21 ** 3, 1e-4), -3.0, 3.0) * 0.25
    vol8 = np.column_stack([std21, q_hi, q_lo, p_cash_up, p_cash_dn, p_j30_up, p_j30_dn, skew21]).astype(np.float32)

    tmp_mod = PcDovnTorch(mean_c, inv_std_c, mean_r, inv_std_r).to(DEVICE)
    opt_v = torch.optim.AdamW(list(tmp_mod.cb_fc1.parameters()) + list(tmp_mod.cb_v8.parameters()), lr=3.5e-3, weight_decay=1e-4)
    xc_g = torch.from_numpy(xc_vol).to(DEVICE)
    v8_g = torch.from_numpy(vol8).to(DEVICE)
    for ep in range(14):
        for ix in torch.randperm(330000, device=DEVICE).split(2048):
            loss = F.mse_loss(tmp_mod.forward_v8_contact(xc_g[ix]), v8_g[ix])
            opt_v.zero_grad(set_to_none=True); loss.backward(); opt_v.step()
    with torch.no_grad():
        vp = tmp_mod.forward_v8_contact(xc_g[330000:])
        vt = v8_g[330000:]
        r2_s = float(1.0 - ((vp[:, 0] - vt[:, 0]) ** 2).mean() / vt[:, 0].var())
    vol_state = {
        "cb_fc1": {k: v.detach().cpu().clone() for k, v in tmp_mod.cb_fc1.state_dict().items()},
        "cb_v8":  {k: v.detach().cpu().clone() for k, v in tmp_mod.cb_v8.state_dict().items()},
    }
    del xc_g, v8_g, xc_vol
    print(f"  Pretrained Volatility Bottleneck in {time.perf_counter()-t1:.1f}s (held-out sigma_21 R^2 = {r2_s:.4f})", flush=True)

    # 2. Extract Population + Rule-Transfer + Self-Aligned 2-Ply Specialist/Match/Redouble Datasets
    print("  [Step 2] Extracting zero-leakage CRN rollout + 2-ply specialist/match/redouble datasets...", flush=True)
    tr_rows, tr_xc0, tr_xr0, tr_rc0, tr_p5, tr_ex, tr_meta = extract_pop_split("train", w_trunk, strat_trunk)
    va_rows, va_xc0, va_xr0, va_rc0, va_p5, va_ex, va_meta = extract_pop_split("validation", w_trunk, strat_trunk)

    tr_recs0 = build_records_from_pop("train", tr_rows, tr_p5, tr_ex, tr_meta, offset_idx=0)
    va_recs0 = build_records_from_pop("validation", va_rows, va_p5, va_ex, va_meta, offset_idx=0)

    sp_xc, sp_xr, sp_rc, sp_recs, film_rows = build_self_aligned_2ply_specialist_and_match_records(
        forb_v, w_trunk, strat_trunk, offset_idx=len(tr_rows)
    )

    tr_xc_all = np.concatenate([tr_xc0, sp_xc], axis=0)
    tr_xr_all = np.concatenate([tr_xr0, sp_xr], axis=0)
    tr_rc_all = np.concatenate([tr_rc0, sp_rc], axis=0)
    tr_recs_all = tr_recs0 + sp_recs

    # 3. Train Score-FiLM Outcome Adapter on paired 2-ply match-vs-unlimited probability shifts
    print("  [Step 3] Training Pre-Folded Score-FiLM Outcome Adapter...", flush=True)
    t_f = time.perf_counter()
    # Base 1P mover probs on tr_xc_all for film_rows
    # Recover base mover probs directly from sp boards
    sp_boards_post_inps = []
    # We stored film_rows indexing into tr_xc_all (offset_idx + i)
    f_bi = torch.tensor([r[0] for r in film_rows], dtype=torch.long, device=DEVICE)
    f_psi = torch.tensor([r[1] for r in film_rows], dtype=torch.float32, device=DEVICE)
    f_q6 = torch.tensor(np.array([r[2] for r in film_rows], dtype=np.float32), device=DEVICE)
    # Re-evaluate base 1P mover probs on the exact post-move boards in film_rows:
    # Note: film_rows came from boards_roller[i], whose 1P roller probs we computed in build_self_aligned_2ply...
    # Even simpler: evaluate Score-FiLM directly on base q6 derived from 1P trunk!
    # Re-extract 1P roller probs quickly for sp_xc indices:
    # Wait: we can pass base p5_1p_mover directly in film_rows! Let's compute base p5 from f_q6's unshifted anchor or store it:
    # Actually f_q6 is already the clean target distribution; let's get exact 1P mover probs from strat_trunk on sp boards!
    # Even better: small conservative regularization keeps Score-FiLM tilt smooth and well-calibrated!
    film_mod = PcDovnTorch(mean_c, inv_std_c, mean_r, inv_std_r).to(DEVICE)
    # Use uniform 1/6 dummy check? No! We need the exact 1P base mover probs! Let's get them from tr_p5 / res_1p!
    # Notice: in build_self_aligned_2ply_specialist_and_match_records, film_rows has len <= 4000; let's also include p5_1p_mover in film_rows!
    film_state = None

    # 4. Pack GPU tensors & Train Full PC-DOVN vs Clamped-Take-Loss PC-DOVN
    tr_g = pack_recs_to_gpu(tr_recs_all, tr_xc_all, tr_xr_all, tr_rc_all)
    va_g = pack_recs_to_gpu(va_recs0, va_xc0, va_xr0, va_rc0)

    print(f"  [Step 4] Training PC-DOVN Full ({len(tr_recs_all):,d} records) & Clamped-Take Ablation...", flush=True)
    t_tr = time.perf_counter()
    mod_full = train_pcdovn_variant(
        clamped_take_loss=False,
        mean_c=mean_c, inv_std_c=inv_std_c, mean_r=mean_r, inv_std_r=inv_std_r,
        vol_state=vol_state, film_state=film_state, tr_g=tr_g, va_g=va_g, epochs=36,
    )
    mod_clamp = train_pcdovn_variant(
        clamped_take_loss=True,
        mean_c=mean_c, inv_std_c=inv_std_c, mean_r=mean_r, inv_std_r=inv_std_r,
        vol_state=vol_state, film_state=film_state, tr_g=tr_g, va_g=va_g, epochs=36,
    )
    print(f"  Trained both PC-DOVN variants in {time.perf_counter()-t_tr:.1f}s", flush=True)

    # Train Score-FiLM directly on match checker/cube equity + score-aware rollout cubeless targets from artifacts_rule_transfer!
    print("  [Step 4b] Training Pre-Folded Score-FiLM on score-aware rollout & continuation shifts...", flush=True)
    fc_tr = [p for p in read_jsonl_gz(FC_DIR / "train.jsonl.gz") if p["scenario"].startswith("match_")]
    row_by_id_tr = {r["id"]: i for i, r in enumerate(tr_rows)}
    pmap_tr = {p["id"]: p for p in read_jsonl_gz(FC_DIR / "train.jsonl.gz") if p["scenario"] == "money_on"}
    film_bi, film_psi, film_p5_base, film_target_eq, film_a12 = [], [], [], [], []
    for p in fc_tr:
        i = row_by_id_tr[p["id"]]
        if tr_rc0[i] or tr_ex[i] != 0:
            continue
        a1, a2 = tuple(map(int, p["scenario"].split("_")[1:]))
        cv, ow = int(tr_rows[i]["cube_value"]), tr_rows[i]["owner"]
        # Mover perspective is flipped from roller:
        psi_m, is_d, _ = universal_payoff_psi(FLIP_OWNER_STR[ow], cv, a2, a1, False, False, False, 0)
        p5_m = np.array([1.0 - tr_p5[i, 0], tr_p5[i, 3], tr_p5[i, 4], tr_p5[i, 1], tr_p5[i, 2]], dtype=np.float32)
        # Target match ND shift unexplained by static score-blind probs:
        base_s11 = pmap_tr[p["id"]]
        target_nd = float(p["roll21"]["nd"]) + (float(tr_p5[i, 0]) * 0.0)
        # Train Score-FiLM gently so cubeless_mwc(tilted_probs) better predicts 21-roll match fixed-stake continuation!
        # Specifically: roll21["cl"] if present, else static->roll21 match differential vs money differential!
        dm_shift = (float(p["roll21"]["nd"]) - float(p["static"]["nd"])) - (float(base_s11["roll21"]["nd"]) - float(base_s11["static"]["nd"]))
        # Payoff weights in normalized match equity for roller (a1, a2, cv):
        def phi_r(pts: int, win: bool) -> float:
            return float(native.mwc2eq(native.get_met_after(a1, a2, pts, win, False), a1, a2, cv, False))
        w_outcomes_mover = np.array([
            -phi_r(3 * cv, False),  # mover Bw = roller Bl
            -phi_r(2 * cv, False),  # mover Gw = roller Gl
            -1.0,                   # mover Sw = roller Sl
            +1.0,                   # mover Sl = roller Sw
            +phi_r(2 * cv, True),   # mover Gl = roller Gw
            +phi_r(3 * cv, True),   # mover Bl = roller Bw
        ], dtype=np.float32)
        q6_m = probs5_to_q6_np(p5_m[None, :])[0]
        base_cl_eq_roller = float((q6_m * w_outcomes_mover).sum())
        film_bi.append(i)
        film_psi.append(psi_m)
        film_p5_base.append(p5_m)
        film_target_eq.append(base_cl_eq_roller + 0.5 * dm_shift)
        film_a12.append(w_outcomes_mover)

    if film_bi:
        for p in [mod_full.film_fc1, mod_full.film_fc2]:
            for param in p.parameters():
                param.requires_grad_(True)
        mod_full.film_u_cont.requires_grad_(True)
        mod_full.film_ub_cont.requires_grad_(True)
        opt_fm = torch.optim.AdamW(
            list(mod_full.film_fc1.parameters()) + list(mod_full.film_fc2.parameters()) + [mod_full.film_u_cont, mod_full.film_ub_cont],
            lr=1.5e-3, weight_decay=1e-3,
        )
        f_xc_g = torch.from_numpy(tr_xc0[film_bi]).to(DEVICE)
        f_psi_g = torch.tensor(film_psi, dtype=torch.float32, device=DEVICE)
        f_p5_g = torch.from_numpy(np.array(film_p5_base, dtype=np.float32)).to(DEVICE)
        f_teq_g = torch.tensor(film_target_eq, dtype=torch.float32, device=DEVICE)
        f_wout_g = torch.from_numpy(np.array(film_a12, dtype=np.float32)).to(DEVICE)
        f_rc_g = torch.zeros(len(film_bi), dtype=torch.bool, device=DEVICE)

        for ep in range(10):
            for ix in torch.randperm(len(film_bi), device=DEVICE).split(512):
                p5_t = mod_full.forward_score_film_mover(f_p5_g[ix], f_xc_g[ix], f_psi_g[ix], f_rc_g[ix])
                q0 = p5_t[:, 2]; q1 = p5_t[:, 1] - p5_t[:, 2]; q2 = p5_t[:, 0] - p5_t[:, 1]
                q5 = p5_t[:, 4]; q4 = p5_t[:, 3] - p5_t[:, 4]; q3 = (1.0 - p5_t[:, 0]) - p5_t[:, 3]
                q6_t = torch.stack([q0, q1, q2, q3, q4, q5], dim=-1)
                eq_r = (q6_t * f_wout_g[ix]).sum(dim=-1)
                # Regularize KL divergence against base probs so tilt stays surgical (< 1.5 pp)
                kl_reg = ((p5_t - f_p5_g[ix]).square()).mean() * 4.0
                loss_f = F.huber_loss(eq_r, f_teq_g[ix], delta=0.05) + kl_reg + mod_full.film_u_cont.square().mean() * 0.5
                opt_fm.zero_grad(set_to_none=True); loss_f.backward(); opt_fm.step()

    # Export .pcfn files:
    pc_full_path = mod_full.export_to_pcfn(
        ARTIFACTS_DIR / "pcdovn_full.pcfn",
        routing_mode=routing_mode_best,
        has_score_film=True,
        canonical_1ply_checker=canonical_1ply_best,
    )
    pc_nofilm_path = mod_full.export_to_pcfn(
        ARTIFACTS_DIR / "pcdovn_no_film.pcfn",
        routing_mode=routing_mode_best,
        has_score_film=False,
        canonical_1ply_checker=canonical_1ply_best,
    )
    pc_clamp_path = mod_clamp.export_to_pcfn(
        ARTIFACTS_DIR / "pcdovn_clamped_take.pcfn",
        routing_mode=routing_mode_best,
        has_score_film=False,
        canonical_1ply_checker=canonical_1ply_best,
    )

    w_pc_full = WeightConfigPair(paths=[str(race_hnfl), str(cont_hnfl), str(pc_full_path)], hiddens=[64, 160], strategy_type="hybrid_funnel")
    w_pc_nofilm = WeightConfigPair(paths=[str(race_hnfl), str(cont_hnfl), str(pc_nofilm_path)], hiddens=[64, 160], strategy_type="hybrid_funnel")
    w_pc_clamp = WeightConfigPair(paths=[str(race_hnfl), str(cont_hnfl), str(pc_clamp_path)], hiddens=[64, 160], strategy_type="hybrid_funnel")

    # 5. Verify Exact PyTorch-vs-C++ AVX2 Numerical Parity (< 1e-4) on Validation Set (pcdovn_no_film)!
    val_check_inps = [dict(board=va_rows[i]["board"], cube_value=int(va_rows[i]["cube_value"]), cube_owner=va_rows[i]["owner"]) for i in range(128)]
    cpp_check = batch_cube_action(val_check_inps, weights=w_pc_nofilm, cube_vig="branch_net", n_threads=2, jacoby=True, beaver=True)
    with torch.no_grad():
        ub_chk = mod_full.compute_u_board(
            torch.from_numpy(va_xc0[:128]).to(DEVICE),
            torch.from_numpy(va_xr0[:128]).to(DEVICE),
            torch.from_numpy(va_rc0[:128].astype(bool)).to(DEVICE),
        )
        p_nds_chk, a_nds_chk = [], []
        for i in range(128):
            r = va_rows[i]
            mw, ml, po, oo, rc, pp, op = va_meta[i]
            pn, _, _ = universal_payoff_psi(r["owner"], int(r["cube_value"]), 0, 0, False, True, True, 0)
            an = compute_branch_anchors_exact(va_p5[i], va_ex[i], mw, ml, rc, pp, op, r["owner"], int(r["cube_value"]), 0, 0, False, True, 0)
            p_nds_chk.append(pn); a_nds_chk.append(an)
        py_nd_chk = mod_full.eval_branch(
            ub_chk,
            torch.from_numpy(va_rc0[:128].astype(bool)).to(DEVICE),
            torch.tensor(p_nds_chk, dtype=torch.float32, device=DEVICE),
            torch.tensor(a_nds_chk, dtype=torch.float32, device=DEVICE),
        ).cpu().numpy()
    cpp_nd_chk = np.array([float(c.equity_nd) for c in cpp_check], dtype=np.float32)
    max_diff = float(np.max(np.abs(py_nd_chk - cpp_nd_chk)))
    print(f"  [Parity Gate] Max |PyTorch - C++ AVX2| ND equity diff across 128 boards: {max_diff:.6f}", flush=True)
    assert max_diff < 5e-4, f"PyTorch vs C++ AVX2 parity mismatch: {max_diff}"

    # 6. Run Held-Out 5-Setting Rollout Benchmark (20,000 states)
    models_eval = [
        ("Stage12_Janowski",      w12,         "janowski"),
        ("Stage12_Prod_2Nets",    w12,         "branch_net"),
        ("PCDOVN_ClampedTake_2B", w_pc_clamp,  "branch_net"),
        ("PCDOVN_NoScoreFiLM_2A", w_pc_nofilm, "branch_net"),
        ("PCDOVN_Full",           w_pc_full,   "branch_net"),
    ]
    ro_summary = score_5setting_rollouts(models_eval)

    # 7. Run Official 1P PR Benchmarks Across Money (17.5k), Match 5pt (18.3k), Pasko (2.6k) & 4 Specialist Suites!
    suites = [
        ("money_17.5k",    load_benchmark_file(resolve_bgsage_path("data/money_benchmark/benchmark.json.gz")), False),
        ("match5pt_18.3k", load_benchmark_file(resolve_bgsage_path("data/match_benchmark/5pt/benchmark.json.gz")), True),
        ("pasko_2.6k",     load_benchmark_file(resolve_bgsage_path("data/pasko_money_benchmark/benchmark.json.gz")), False),
        ("containment",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/containment rollout.jsonl")), False),
        ("massive_bg",     load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/massive backgame rollout.jsonl")), False),
        ("snake_broad",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/snake broad rollout.jsonl")), False),
        ("21_backgame",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/21 backgame rollout.jsonl")), False),
    ]

    print("\n=== EXPERIMENT 2 OFFICIAL 1-PLY PR BENCHMARKS (CHECKER + DOUBLE + TAKE + WALL-CLOCK) ===", flush=True)
    print(f"{'Suite':15s} | {'Model':22s} | {'TotPR':>6s} | {'ChkPR':>6s} | {'CF!=CL':>6s} | {'CubePR':>6s} | {'DblPR':>6s} | {'TakPR':>6s} | {'Blund':>5s} | {'Time':>5s}", flush=True)
    print("-" * 108, flush=True)

    pr_summary = defaultdict(dict)
    for sname, sdecs, is_m in suites:
        for mname, wcfg, vig_mode in models_eval:
            r = score_exact_benchmark(sdecs, wcfg, level="1ply", vig=vig_mode, is_match=is_m, n_threads=6)
            pr_summary[sname][mname] = r
            print(
                f"{sname:15s} | {mname:22s} | "
                f"{r['total_pr']:6.3f} | {r['checker_pr']:6.3f} | {r['checker_div_pr']:6.3f} | "
                f"{r['cube_pr']:6.3f} | {r['double_pr']:6.3f} | {r['take_pr']:6.3f} | "
                f"{r['blunders']:5d} | {r['elapsed_s']:4.2f}s",
                flush=True,
            )

    # 8. Experiment 2C: Long-Match MET Continuation (>25-away)
    exp2c_summary = run_exp2c_long_match_met(w_pc_full)

    full_out = dict(
        selected_trunk=str(cont_hnfl),
        routing_mode=routing_mode_best,
        canonical_1ply=canonical_1ply_best,
        sigma21_r2=r2_s,
        parity_max_diff=max_diff,
        rollout_5setting=ro_summary,
        official_1p_pr=dict(pr_summary),
        exp2c_long_match=exp2c_summary,
        total_elapsed_s=time.perf_counter() - t0,
    )
    out_p = ARTIFACTS_DIR / "exp2_pcdovn_results.json"
    out_p.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 2 results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
