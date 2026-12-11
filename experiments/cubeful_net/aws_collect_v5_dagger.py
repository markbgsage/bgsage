# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Collects Rounds 5 & 6 of On-Policy DCFN v5 3-Ply (`0.526`-PR Teacher) Contact & Take-Window DAgger
on AWS Parallelizor (`195 x 16-vCPU = 3,120 vCPUs`), with strict zero-leakage verification and
try/finally 0-running-ECS-task guarantee.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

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
    for bd in (WT_BGSAGE / "build_worktree", WT_BGSAGE / "build"):
        if bd.is_dir():
            os.add_dll_directory(str(bd))

import bgbot_cpp
from aws_inspect_and_pilot import load_aws_creds_if_needed
from aws_mega_dagger_3ply import (
    DAGGER_ROOT,
    REGION,
    is_contact_roller_np,
    load_mega_clean_pools,
    sample_mega_contexts,
)
from common_utils import (
    ARTIFACTS_DIR,
    build_all_benchmarks_forbidden_void26,
    is_clean_both_orientations,
    resolve_bgsage_path,
)


def _worker_eval_dagger_3ply_v5(payload: tuple) -> dict:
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

    rt = getattr(_worker_eval_dagger_3ply_v5, "_rt", None)
    if rt is None or rt["threads"] != threads:
        rt = {"threads": threads, "weights": WeightConfig.from_model("stage12")}
        _worker_eval_dagger_3ply_v5._rt = rt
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


def verify_isolated_pickle() -> None:
    import cloudpickle
    blob = cloudpickle.dumps(_worker_eval_dagger_3ply_v5, protocol=5)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import pickle, sys; sys.path = [p for p in sys.path if 'bgbot' not in p.lower()]; fn = pickle.loads(sys.stdin.buffer.read()); assert callable(fn)",
        ],
        input=blob,
        cwd=os.environ.get("TEMP", r"C:\Windows\Temp"),
        check=True,
    )


def force_zero_ecs_tasks() -> int:
    load_aws_creds_if_needed()
    import boto3
    ecs = boto3.client("ecs", region_name=REGION)
    running = []
    for wait_i in range(8):
        running = ecs.list_tasks(cluster="sage", family="parallelizor-worker", desiredStatus="RUNNING")["taskArns"]
        if not running:
            return 0
        if wait_i >= 3:
            for arn in running:
                try:
                    ecs.stop_task(cluster="sage", task=arn, reason="aws_collect_v5_dagger cleanup")
                except Exception:
                    pass
        time.sleep(5)
    running = ecs.list_tasks(cluster="sage", family="parallelizor-worker", desiredStatus="RUNNING")["taskArns"]
    return len(running)


def sample_h2h_focused_contexts(rng: np.random.Generator, n: int) -> np.ndarray:
    """High-density standard unlimited context sampler (`jacoby=True, beaver=False, max_cube_value=64`):
      - 64% centered cube=1 (`[1, 0, 0, 0, 2, 64]` — starting state of unlimited H2H games)
      - 12% player owns cube 2 or 4 (`[2|4, 1, 0, 0, 2, 64]`)
      - 14% opponent owns cube 2 or 4 (`[2|4, 2, 0, 0, 2, 64]`)
      - 10% universal `sample_mega_contexts` (match 1..25a, Crawford, DMP, beaver, jacoby=off, caps)
    """
    out = np.empty((n, 6), dtype=np.int16)
    u = rng.random(n)
    m_cen = u < 0.64
    m_ply = (u >= 0.64) & (u < 0.76)
    m_opp = (u >= 0.76) & (u < 0.90)
    m_meg = ~(m_cen | m_ply | m_opp)

    out[m_cen] = np.array([1, 0, 0, 0, 2, 64], dtype=np.int16)
    n_p = int(m_ply.sum())
    if n_p > 0:
        cv_p = np.where(rng.random(n_p) < 0.78, 2, 4).astype(np.int16)
        out[m_ply] = np.column_stack([cv_p, np.ones(n_p, dtype=np.int16), np.zeros((n_p, 2), dtype=np.int16), np.full(n_p, 2, dtype=np.int16), np.full(n_p, 64, dtype=np.int16)])
    n_o = int(m_opp.sum())
    if n_o > 0:
        cv_o = np.where(rng.random(n_o) < 0.78, 2, 4).astype(np.int16)
        out[m_opp] = np.column_stack([cv_o, np.full(n_o, 2, dtype=np.int16), np.zeros((n_o, 2), dtype=np.int16), np.full(n_o, 2, dtype=np.int16), np.full(n_o, 64, dtype=np.int16)])
    n_m = int(m_meg.sum())
    if n_m > 0:
        out[m_meg] = sample_mega_contexts(rng, n_m)
    return out


def collect_v5_round(
    round_name: str,
    round_seed_offset: int,
    student_dcfn: Path,
    pools: dict,
    forb_v: np.ndarray,
    n_turns_target: int = 1_900_000,
    n_cube_target: int = 620_000,
    sp_episodes: int = 125_000,
    max_workers: int = 195,
    top_k: int = 4,
    foil_k: int = 1,
    tight_take_frac: float = 0.34,
    unl_focused: bool = False,
) -> Path:
    out_dir = DAGGER_ROOT / round_name
    manifest_p = out_dir / "manifest.json"
    if manifest_p.is_file() and (out_dir / "sibling_3p_turns.npz").is_file() and (out_dir / "bellman_3p.npz").is_file():
        print(f"[{round_name}] Reusing completed zero-leakage 3-ply corpus at {out_dir}", flush=True)
        return out_dir

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261500 + round_seed_offset * 1777)
    eng = bgbot_cpp.DirectCubefulEngine(str(student_dcfn))
    assert eng.is_v5(), f"Expected DCFN v5 student, got {student_dcfn}"
    print(f"\n=== [{round_name}] Collecting {sp_episodes:,} On-Policy v5 Games & Hard Contact Turns ({student_dcfn.name}) ===", flush=True)

    # 1. Play 125,000 on-policy DCFN v5 self-play episodes across 28 C++ threads
    sp_b_raw, sp_ctx_raw, kept_ep = eng.collect_v4_states(
        sp_episodes,
        seed=3_400_000 + round_seed_offset * 350_000,
        n_threads=28,
        seed_boards=pools["sp_seed"],
        seed_prob=0.32,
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
        f"  v5 Self-play collected: episodes={kept_ep:,}, clean_states={len(sp_b):,} "
        f"(contact={len(sp_cont_b):,}, race={len(sp_race_b):,}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # 2. Build 4.35M raw turn requests (93% Contact + Priming/Attacking/Anchoring/Backgame, 7% Race/Transition)
    n_raw_req = int(n_turns_target * 2.30)
    n_sp_ct = int(n_raw_req * 0.56)
    n_pl_ct = int(n_raw_req * 0.29)
    n_pl_bg = int(n_raw_req * 0.08)
    n_pl_rc = n_raw_req - n_sp_ct - n_pl_ct - n_pl_bg

    ctx_fn = sample_h2h_focused_contexts if unl_focused else sample_mega_contexts
    sp_ct_idx = rng.choice(len(sp_cont_b), size=n_sp_ct, replace=len(sp_cont_b) < n_sp_ct)
    tb_sp = sp_cont_b[sp_ct_idx]
    tc_sp = sp_cont_c[sp_ct_idx].copy()
    re_m = rng.random(len(tc_sp)) < (0.76 if unl_focused else 0.48)
    tc_sp[re_m] = ctx_fn(rng, int(re_m.sum()))

    tb_ct = pools["cont_pool"][rng.choice(len(pools["cont_pool"]), size=n_pl_ct, replace=len(pools["cont_pool"]) < n_pl_ct)]
    tc_ct = ctx_fn(rng, n_pl_ct)

    tb_bg = pools["spec_pool"][rng.choice(len(pools["spec_pool"]), size=n_pl_bg, replace=True)]
    tc_bg = ctx_fn(rng, n_pl_bg)

    n_sp_rc = n_pl_rc // 2
    n_st_rc = n_pl_rc - n_sp_rc
    rc_idx1 = rng.choice(len(sp_race_b), size=n_sp_rc, replace=len(sp_race_b) < n_sp_rc)
    tb_rc1 = sp_race_b[rc_idx1]
    tc_rc1 = sp_race_c[rc_idx1].copy()
    re_rc = rng.random(len(tc_rc1)) < (0.76 if unl_focused else 0.50)
    tc_rc1[re_rc] = ctx_fn(rng, int(re_rc.sum()))
    tb_rc2 = pools["race_pool"][rng.choice(len(pools["race_pool"]), size=n_st_rc, replace=len(pools["race_pool"]) < n_st_rc)]
    tc_rc2 = ctx_fn(rng, n_st_rc)

    raw_tb = np.ascontiguousarray(np.concatenate([tb_sp, tb_ct, tb_bg, tb_rc1, tb_rc2], axis=0))
    raw_tc = np.ascontiguousarray(np.concatenate([tc_sp, tc_ct, tc_bg, tc_rc1, tc_rc2], axis=0))
    del tb_sp, tb_ct, tb_bg, tb_rc1, tb_rc2, tc_sp, tc_ct, tc_bg, tc_rc1, tc_rc2
    perm_t = rng.permutation(len(raw_tb))
    raw_tb = raw_tb[perm_t]
    raw_tc = raw_tc[perm_t]
    raw_dice = rng.integers(1, 7, size=(len(raw_tb), 2), dtype=np.int8)

    t_sel0 = time.perf_counter()
    kept_tidx, offs_raw, cands_raw, st_eq = eng.select_dagger_turns(
        raw_tb, raw_dice, raw_tc, top_k=top_k, foil_k=foil_k, seed=29100 + round_seed_offset, n_threads=28
    )
    del raw_tb, raw_dice

    cand_clean = is_clean_both_orientations(cands_raw, forb_v)
    n_k = len(kept_tidx)
    s0_v = offs_raw[:-1]
    s1_v = offs_raw[1:]
    cnt_v = s1_v - s0_v
    st_gap = st_eq[s0_v] - st_eq[np.minimum(len(st_eq) - 1, s0_v + 1)]
    bad_prefix = np.zeros(len(cand_clean) + 1, dtype=np.int32)
    bad_prefix[1:] = np.cumsum((~cand_clean).astype(np.int32))
    turn_all_clean = (cnt_v >= 2) & ((bad_prefix[s1_v] - bad_prefix[s0_v]) == 0)
    gap_thr = 0.095 if unl_focused else 0.12
    keep_non_trivial = (st_gap < gap_thr) | (rng.random(n_k) < 0.14)
    valid_turn_idx = np.nonzero(turn_all_clean & keep_non_trivial)[0]
    if len(valid_turn_idx) > n_turns_target:
        valid_turn_idx = valid_turn_idx[:n_turns_target]

    s3_turns = [cands_raw[int(s0_v[j]) : int(s1_v[j])].copy() for j in valid_turn_idx]
    s3_ctx = np.ascontiguousarray(raw_tc[kept_tidx[valid_turn_idx]], dtype=np.int16)
    del raw_tc, cands_raw, st_eq, cand_clean, bad_prefix
    tot_cands = sum(len(x) for x in s3_turns)
    print(
        f"  Selected {len(s3_turns):,} hard zero-leakage v5 DAgger turns -> {tot_cands:,} candidate moves "
        f"({tot_cands/max(1,len(s3_turns)):.2f} moves/turn) in {time.perf_counter()-t_sel0:.2f}s",
        flush=True,
    )

    # 3. Active-Mine v5 Cube Take/Pass & Double/No-Double Boundary Decisions (52% Take window, 34% Double window, 14% broad)
    t_cb0 = time.perf_counter()
    n_sp_cb = min(len(sp_b), 2_000_000)
    sp_c_idx = rng.choice(len(sp_b), size=n_sp_cb, replace=False)
    cb_sp_b = sp_b[sp_c_idx]
    cb_sp_c = sp_ctx[sp_c_idx].copy()
    re_cm = rng.random(len(cb_sp_c)) < (0.76 if unl_focused else 0.48)
    cb_sp_c[re_cm] = ctx_fn(rng, int(re_cm.sum()))
    del sp_b, sp_ctx, sp_cont_b, sp_cont_c, sp_race_b, sp_race_c

    cb_ct_b = pools["cont_pool"][rng.choice(len(pools["cont_pool"]), size=900_000, replace=len(pools["cont_pool"]) < 900_000)]
    cb_ct_c = ctx_fn(rng, 900_000)
    cb_rc_b = pools["race_pool"][rng.choice(len(pools["race_pool"]), size=350_000, replace=len(pools["race_pool"]) < 350_000)]
    cb_rc_c = ctx_fn(rng, 350_000)
    cb_bg_b = pools["spec_pool"][rng.choice(len(pools["spec_pool"]), size=180_000, replace=True)]
    cb_bg_c = ctx_fn(rng, 180_000)

    pool_cb_b = np.ascontiguousarray(np.concatenate([cb_sp_b, cb_ct_b, cb_rc_b, cb_bg_b], axis=0))
    pool_cb_c = np.ascontiguousarray(np.concatenate([cb_sp_c, cb_ct_c, cb_rc_c, cb_bg_c], axis=0))
    del cb_sp_b, cb_ct_b, cb_rc_b, cb_bg_b, cb_sp_c, cb_ct_c, cb_rc_c, cb_bg_c

    nd_s, dt_s, _op_s, can_dbl = eng.score_cube_array(pool_cb_b, pool_cb_c, n_threads=28)
    offer_s = np.minimum(1.0, dt_s)
    in_tight_take = (can_dbl == 1) & (dt_s >= 0.72) & (dt_s <= 1.28)
    in_wide_take = (can_dbl == 1) & (~in_tight_take) & (dt_s >= 0.48) & (dt_s <= 1.52)
    in_dbl_win = (can_dbl == 1) & (~(in_tight_take | in_wide_take)) & (np.abs(offer_s - nd_s) < 0.20)
    in_other = ~(in_tight_take | in_wide_take | in_dbl_win)

    ttk_idx = np.nonzero(in_tight_take)[0]
    wtk_idx = np.nonzero(in_wide_take)[0]
    db_idx = np.nonzero(in_dbl_win)[0]
    ot_idx = np.nonzero(in_other)[0]

    n_ttk_keep = min(len(ttk_idx), int(n_cube_target * tight_take_frac))
    n_wtk_keep = min(len(wtk_idx), int(n_cube_target * 0.18))
    n_db_keep = min(len(db_idx), int(n_cube_target * (0.68 - tight_take_frac)))
    n_ot_keep = n_cube_target - n_ttk_keep - n_wtk_keep - n_db_keep
    sel_cb = np.concatenate([
        rng.choice(ttk_idx, size=n_ttk_keep, replace=False),
        rng.choice(wtk_idx, size=n_wtk_keep, replace=False),
        rng.choice(db_idx, size=n_db_keep, replace=False),
        rng.choice(ot_idx, size=n_ot_keep, replace=len(ot_idx) < n_ot_keep),
    ])
    rng.shuffle(sel_cb)
    b3_boards = np.ascontiguousarray(pool_cb_b[sel_cb])
    b3_ctx = np.ascontiguousarray(pool_cb_c[sel_cb])
    del pool_cb_b, pool_cb_c
    assert is_clean_both_orientations(b3_boards, forb_v).all()
    print(
        f"  Active-mined {len(b3_boards):,} zero-leakage v5 cube states "
        f"(tight_take={n_ttk_keep:,}, wide_take={n_wtk_keep:,}, dbl_win={n_db_keep:,}, broad={n_ot_keep:,}) "
        f"in {time.perf_counter()-t_cb0:.2f}s",
        flush=True,
    )

    # 4. Pack balanced AWS Parallelizor 3-ply shards
    s3_per_shard = 1_900 if top_k >= 5 else 2_250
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

    verify_isolated_pickle()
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
        run_label=f"s13v5-{round_name.replace('_', '-')}",
        backend="fargate",
        extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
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

    try:
        results = p.run(_worker_eval_dagger_3ply_v5, args_list)
    finally:
        rem_ecs = force_zero_ecs_tasks()
        print(f"  [{round_name} AWS Cleanup] running_ecs_tasks={rem_ecs}", flush=True)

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

    rem_after = force_zero_ecs_tasks()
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
        "post_run_running_ecs_tasks": rem_after,
    }
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  [{round_name} Manifest] {json.dumps(manifest)}", flush=True)
    if rem_after != 0:
        raise RuntimeError(f"ECS tasks still running after {round_name}: {rem_after}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--student",
        default=str(ARTIFACTS_DIR / "s13_v5_resreglu_23m_cl6.dcfn"),
    )
    ap.add_argument("--max-workers", type=int, default=195)
    ap.add_argument("--round78", action="store_true")
    ap.add_argument("--round910", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    verify_isolated_pickle()
    student_p = Path(args.student)
    assert student_p.is_file(), f"Missing student model: {student_p}"

    forb_v = build_all_benchmarks_forbidden_void26()
    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))
    rng = np.random.default_rng(20261238 if args.round910 else (20261228 if args.round78 else 20261218))
    pools = load_mega_clean_pools(rng, forb_v, bdb)

    try:
        if args.round910:
            collect_v5_round(
                "round_9_v5_coupled_unl",
                round_seed_offset=9,
                student_dcfn=student_p,
                pools=pools,
                forb_v=forb_v,
                n_turns_target=1_850_000,
                n_cube_target=750_000,
                sp_episodes=145_000,
                max_workers=args.max_workers,
                top_k=5,
                foil_k=1,
                tight_take_frac=0.44,
                unl_focused=True,
            )
            collect_v5_round(
                "round_10_v5_coupled_unl",
                round_seed_offset=10,
                student_dcfn=student_p,
                pools=pools,
                forb_v=forb_v,
                n_turns_target=1_850_000,
                n_cube_target=750_000,
                sp_episodes=145_000,
                max_workers=args.max_workers,
                top_k=5,
                foil_k=1,
                tight_take_frac=0.44,
                unl_focused=True,
            )
        elif args.round78:
            collect_v5_round(
                "round_7_v5_fused640",
                round_seed_offset=7,
                student_dcfn=student_p,
                pools=pools,
                forb_v=forb_v,
                n_turns_target=1_850_000,
                n_cube_target=750_000,
                sp_episodes=140_000,
                max_workers=args.max_workers,
                top_k=5,
                foil_k=1,
                tight_take_frac=0.42,
            )
            collect_v5_round(
                "round_8_v5_fused640",
                round_seed_offset=8,
                student_dcfn=student_p,
                pools=pools,
                forb_v=forb_v,
                n_turns_target=1_850_000,
                n_cube_target=750_000,
                sp_episodes=140_000,
                max_workers=args.max_workers,
                top_k=5,
                foil_k=1,
                tight_take_frac=0.42,
            )
        else:
            collect_v5_round(
                "round_5_v5_mega",
                round_seed_offset=5,
                student_dcfn=student_p,
                pools=pools,
                forb_v=forb_v,
                n_turns_target=1_900_000,
                n_cube_target=620_000,
                sp_episodes=125_000,
                max_workers=args.max_workers,
            )
            collect_v5_round(
                "round_6_v5_mega",
                round_seed_offset=6,
                student_dcfn=student_p,
                pools=pools,
                forb_v=forb_v,
                n_turns_target=1_900_000,
                n_cube_target=620_000,
                sp_episodes=125_000,
                max_workers=args.max_workers,
            )
    finally:
        rem = force_zero_ecs_tasks()
        print(f"\n[FINAL AWS CLEANUP] running_ecs_tasks={rem} (elapsed={(time.perf_counter()-t0)/60.0:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
