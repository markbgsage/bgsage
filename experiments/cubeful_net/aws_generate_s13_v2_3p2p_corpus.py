# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""High-precision zero-leakage 3-Ply & 2-Ply pre-roll cubeful Bellman + Sibling corpus generator
on AWS Parallelizor (`parallelizor-worker:2`, 195 x 16-vCPU containers = 3,120 vCPUs).

Fixes the post-move perspective skew in v1 `bellman_2p3p.npz` by flipping all post-move corpus
boards (`roller_b = flip(post_b)`) and mixing freshly-hit candidate move endpoints (`flip(sib_boards)`),
exact/short pure-race & bearoff boards, and specialist backgame/snake/containment/massive positions:
  1. `bellman_3p`: 704,000 full 3-ply (`0.58`-PR!) Two-Phase `(ND, Counterfactual TK, OPT)` decisions
     (~1.83M Two-Phase rows)
  2. `sibling_3p`: 48,000 complete 3-ply (`0.58`-PR!) cubeful intra-turn checker sibling turns
     (prioritizing hard `crn_2t` disagreement turns & `stage12_bg_crn` specialist backgame/snake turns)
  3. `bellman_2p`: 2,100,000 full 2-ply Two-Phase `(ND, Counterfactual TK, OPT)` decisions
     (~5.45M Two-Phase rows covering the entire zero-leakage board manifold)
  4. `sibling_2p`: 112,000 complete 2-ply cubeful intra-turn checker sibling turns (~800k candidate moves)

Strict zero-leakage guarantee:
  Every single board and sibling candidate board is verified against `build_all_benchmarks_forbidden_void26()`
  (2,237,470 benchmark board orientations) in BOTH `{b, flip(b)}` orientations before staging.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[2]
ARTIFACTS_DIR = EXP_DIR / "artifacts"
OUT_DIR = Path(r"D:\BGBotData\cubeful_direct_corpus\v2_3p2p")

sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(WORKTREE_ROOT))

from aws_generate_cubeful_corpus import synthesize_short_bearoff_boards  # noqa: E402
from aws_inspect_and_pilot import load_aws_creds_if_needed  # noqa: E402
from common_utils import (  # noqa: E402
    CORPUS_DIR,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
)

REGION = "us-east-1"

# Context encoding: int16[6] = [cube_value, owner_code, away1, away2, flags, max_cube_value]
# owner_code: 0 = centered, 1 = player, 2 = opponent
# flags: bit0 = is_crawford, bit1 = jacoby, bit2 = beaver
CONTEXT_CATALOG_V2: list[tuple[int, int, int, int, int, int, float]] = [
    # --- Primary Unlimited: Jacoby=On, Beaver=Off (matches money_benchmark & PureTD H2H!) ---
    (1, 0, 0, 0, 0b010, 64, 14.0),  # Centered 1, Jacoby=On, Beaver=Off, cap=64
    (1, 0, 0, 0, 0b010, 0,  8.0),   # Centered 1, Jacoby=On, Beaver=Off, uncapped
    (2, 1, 0, 0, 0b010, 64, 7.5),   # Player owns 2-cube, Jacoby=On, Beaver=Off, cap=64
    (2, 2, 0, 0, 0b010, 64, 7.5),   # Opponent owns 2-cube, Jacoby=On, Beaver=Off, cap=64
    (4, 1, 0, 0, 0b010, 64, 3.0),   # Player owns 4-cube, cap=64
    (4, 2, 0, 0, 0b010, 64, 3.0),   # Opponent owns 4-cube, cap=64
    (8, 1, 0, 0, 0b010, 64, 1.5),   # Player owns 8-cube, cap=64
    (16, 2, 0, 0, 0b010, 64, 1.0),  # Opponent owns 16-cube, cap=64
    (32, 1, 0, 0, 0b010, 64, 1.0),  # Player owns 32-cube, cap=64 (1 redouble from cap!)
    # --- Other Unlimited rule combinations (Beaver=On, Jacoby=Off, finite caps) ---
    (1, 0, 0, 0, 0b110, 0,  5.0),   # Unlimited Jacoby=On, Beaver=On (matches snake benchmark!)
    (2, 1, 0, 0, 0b110, 0,  2.5),   # Player owns 2, Jacoby=On, Beaver=On
    (2, 2, 0, 0, 0b110, 0,  2.5),   # Opponent owns 2, Jacoby=On, Beaver=On
    (1, 0, 0, 0, 0b000, 0,  3.0),   # Unlimited Jacoby=Off, Beaver=Off
    (1, 0, 0, 0, 0b100, 0,  2.0),   # Unlimited Jacoby=Off, Beaver=On
    (1, 0, 0, 0, 0b010, 2,  1.2),   # Unlimited capped max_cube=2
    (2, 1, 0, 0, 0b010, 4,  1.2),   # Player owns 2, max_cube=4
    (2, 1, 0, 0, 0b110, 4,  1.0),   # Player owns 2, max_cube=4, beaver=On
    (2, 1, 0, 0, 0b010, 2,  1.2),   # Dead capped unlimited cube (2 == cap=2)
    (4, 2, 0, 0, 0b010, 4,  1.0),   # Dead capped unlimited cube (4 == cap=4)
    # --- Short / tactical match scores (1pt..5pt) ---
    (1, 0, 1, 1, 0b001, 0,  2.5),   # DMP (1a-1a)
    (1, 0, 2, 2, 0b000, 0,  2.8),   # 2a-2a
    (1, 0, 2, 3, 0b000, 0,  2.4),   # 2a-3a
    (1, 0, 3, 2, 0b000, 0,  2.4),   # 3a-2a
    (1, 0, 2, 4, 0b000, 0,  2.4),   # 2a-4a
    (1, 0, 4, 2, 0b000, 0,  2.4),   # 4a-2a
    (1, 0, 2, 5, 0b000, 0,  2.0),   # 2a-5a
    (1, 0, 5, 2, 0b000, 0,  2.0),   # 5a-2a
    (1, 0, 3, 3, 0b000, 0,  2.2),   # 3a-3a
    (1, 0, 3, 4, 0b000, 0,  2.4),   # 3a-4a
    (1, 0, 4, 3, 0b000, 0,  2.4),   # 4a-3a
    (1, 0, 3, 5, 0b000, 0,  2.2),   # 3a-5a
    (1, 0, 5, 3, 0b000, 0,  2.2),   # 5a-3a
    (1, 0, 4, 4, 0b000, 0,  2.0),   # 4a-4a
    (1, 0, 4, 5, 0b000, 0,  2.2),   # 4a-5a
    (1, 0, 5, 4, 0b000, 0,  2.2),   # 5a-4a
    (1, 0, 5, 5, 0b000, 0,  2.2),   # 5a-5a
    # --- Crawford & Post-Crawford ---
    (1, 0, 1, 2, 0b001, 0,  1.6),   # 1a-2a Crawford
    (1, 0, 2, 1, 0b001, 0,  1.6),   # 2a-1a Crawford
    (1, 0, 1, 3, 0b001, 0,  1.4),   # 1a-3a Crawford
    (1, 0, 3, 1, 0b001, 0,  1.4),   # 3a-1a Crawford
    (1, 0, 1, 4, 0b001, 0,  1.4),   # 1a-4a Crawford
    (1, 0, 4, 1, 0b001, 0,  1.4),   # 4a-1a Crawford
    (1, 0, 1, 5, 0b001, 0,  1.4),   # 1a-5a Crawford
    (1, 0, 5, 1, 0b001, 0,  1.4),   # 5a-1a Crawford
    (1, 0, 2, 1, 0b000, 0,  1.8),   # 2a-1a Post-Crawford
    (1, 0, 1, 2, 0b000, 0,  1.4),   # 1a-2a Post-Crawford
    (1, 0, 3, 1, 0b000, 0,  1.8),   # 3a-1a Post-Crawford
    (1, 0, 1, 3, 0b000, 0,  1.4),   # 1a-3a Post-Crawford
    (1, 0, 4, 1, 0b000, 0,  1.8),   # 4a-1a Post-Crawford
    (1, 0, 1, 5, 0b000, 0,  1.4),   # 1a-5a Post-Crawford
    (1, 0, 5, 1, 0b000, 0,  1.8),   # 5a-1a Post-Crawford
    # --- Owned cubes in 5pt..11pt matches ---
    (2, 1, 2, 3, 0b000, 0,  1.5),
    (2, 2, 3, 2, 0b000, 0,  1.5),
    (2, 1, 3, 4, 0b000, 0,  1.8),
    (2, 2, 3, 4, 0b000, 0,  1.8),
    (2, 1, 4, 3, 0b000, 0,  1.8),
    (2, 2, 4, 3, 0b000, 0,  1.8),
    (2, 1, 4, 5, 0b000, 0,  1.8),
    (2, 2, 5, 4, 0b000, 0,  1.8),
    (2, 1, 5, 5, 0b000, 0,  1.8),
    (2, 2, 5, 5, 0b000, 0,  1.8),
    (2, 1, 3, 5, 0b000, 0,  1.6),
    (2, 1, 5, 3, 0b000, 0,  1.6),
    (4, 1, 5, 5, 0b000, 0,  1.2),
    (4, 1, 5, 7, 0b000, 0,  1.4),
    (4, 2, 7, 5, 0b000, 0,  1.4),
    # --- Medium, Long & >25-away Matches ---
    (1, 0, 2, 7, 0b000, 0,  1.4),
    (1, 0, 7, 2, 0b000, 0,  1.4),
    (1, 0, 6, 9, 0b000, 0,  1.4),
    (1, 0, 9, 6, 0b000, 0,  1.4),
    (1, 0, 7, 7, 0b000, 0,  1.5),
    (2, 1, 7, 9, 0b000, 0,  1.4),
    (1, 0, 11, 11, 0b000, 0, 1.4),
    (1, 0, 15, 13, 0b000, 0, 1.3),
    (1, 0, 21, 18, 0b000, 0, 1.1),
    (1, 0, 28, 28, 0b000, 0, 1.1),
    (2, 1, 30, 27, 0b000, 0, 1.0),
]


def sample_contexts_v2(rng: np.random.Generator, n: int) -> np.ndarray:
    arr = np.array([c[:6] for c in CONTEXT_CATALOG_V2], dtype=np.int16)
    w = np.array([c[6] for c in CONTEXT_CATALOG_V2], dtype=np.float64)
    w /= w.sum()
    return arr[rng.choice(len(arr), size=n, replace=True, p=w)]


def _worker_eval_shard_v2(payload: tuple) -> dict:
    """Self-contained AWS Parallelizor worker function running Stage 12 3-ply & 2-ply cubeful evaluations."""
    import os
    import time
    import numpy as np
    import bgbot_cpp as cpp
    from bgsage import batch_cube_action
    from bgsage.weights import WeightConfig

    t0 = time.perf_counter()
    threads = max(1, int(os.environ.get("BGBOT_MULTIPLY_THREADS", "4") or "4"))
    cpp.set_analytic_long_met(True)

    rt = getattr(_worker_eval_shard_v2, "_rt", None)
    if rt is None or rt["threads"] != threads:
        rt = {"threads": threads, "weights": WeightConfig.from_model("stage12")}
        _worker_eval_shard_v2._rt = rt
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

    if kind in ("bellman_3p", "bellman_2p"):
        _, boards_i8, ctx_i16 = payload
        lvl_name = "3ply" if kind == "bellman_3p" else "2ply"
        n = len(boards_i8)
        nd_eq = np.empty(n, dtype=np.float32)
        opt_eq = np.empty(n, dtype=np.float32)
        has_tk = np.zeros(n, dtype=np.uint8)
        tk_eq = np.full(n, np.nan, dtype=np.float32)

        nd_inps = []
        tk_inps = []
        tk_map = []
        bev_inps = []
        bev_map = []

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
                # Explicit capped beaver branch if legal!
                if a1 == 0 and bev and cap > 0 and (4 * cv <= cap):
                    bev_map.append(ii)
                    bev_inps.append(dict(
                        board=b_list, cube_value=4 * cv, cube_owner="opponent",
                        away1=0, away2=0, is_crawford=False,
                        jacoby=jac, beaver=bev, max_cube_value=cap,
                    ))

        res_nd = batch_cube_action(nd_inps, eval_level=lvl_name, weights=w, n_threads=threads)
        for res, ii in zip(res_nd, range(n)):
            nd_eq[ii] = np.float32(res.equity_nd)
            opt_eq[ii] = np.float32(res.equity_nd)

        if tk_inps:
            res_tk = batch_cube_action(tk_inps, eval_level=lvl_name, weights=w, n_threads=threads)
            for res, ii in zip(res_tk, tk_map):
                tk_eq[ii] = np.float32(res.equity_nd)

        bev_val_map = {}
        if bev_inps:
            res_bv = batch_cube_action(bev_inps, eval_level=lvl_name, weights=w, n_threads=threads)
            for res, ii in zip(res_bv, bev_map):
                bev_val_map[ii] = 4.0 * float(res.equity_nd)

        # Algebraically self-consistent OPT = max(ND, min(1, DT(TK))) from full unpruned ND & TK!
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

    elif kind in ("sibling_3p", "sibling_2p"):
        _, offsets_i32, cand_boards_i8, turn_ctx_i16 = payload
        lvl_name = "3ply" if kind == "sibling_3p" else "2ply"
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
            res_opp = batch_cube_action(eval_inps, eval_level=lvl_name, weights=w, n_threads=threads)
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


def build_v2_zero_leakage_plan(seed: int = 20261211) -> tuple[list[tuple], dict]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    print("[Plan 1/5] Building strict zero-leakage forbidden {b, flip(b)} set ...", flush=True)
    forb_v = build_all_benchmarks_forbidden_void26()
    print(f"           Forbidden benchmark board orientations: {len(forb_v):,}", flush=True)

    print("[Plan 2/5] Loading & FLIPPING stage12_gen2_corpus + sib_boards + backgame specialists to pre-roll roller view ...", flush=True)
    raw_base_b = np.array(np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r"), dtype=np.int8)
    raw_base_reg = np.array(np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r"), dtype=np.int8)
    cl_base = is_clean_both_orientations(raw_base_b, forb_v)
    roller_base_b = np.ascontiguousarray(flip_boards_np(raw_base_b[cl_base]))
    reg_base = raw_base_reg[cl_base]
    del raw_base_b, raw_base_reg

    # Sample 380,000 flipped candidate move endpoints from sib_boards.npy so freshly-hit bar-entry positions
    # (`roller_b[25] > 0` against open/semi-open home boards) match real 1-ply post-move evaluation!
    sib_mm = np.load(CORPUS_DIR / "sib_boards.npy", mmap_mode="r")
    sib_sel = rng.choice(len(sib_mm), size=min(440_000, len(sib_mm)), replace=False)
    sib_sub = np.array(sib_mm[np.sort(sib_sel)], dtype=np.int8)
    sib_sub = sib_sub[is_clean_both_orientations(sib_sub, forb_v)][:380_000]
    roller_sib_b = np.ascontiguousarray(flip_boards_np(sib_sub))
    del sib_sub

    # Synthesize 220,000 pure-race & <=6-pt bearoff boards (already valid non-contact roller boards)
    synth_race = synthesize_short_bearoff_boards(rng, 240_000)
    synth_race = synth_race[is_clean_both_orientations(synth_race, forb_v)][:220_000]

    # Specialist backgame / snake / containment finalist boards
    bg_crn_dir = Path(r"D:\BGBotData\stage12_bg_crn_corpus")
    bg_cb = np.load(bg_crn_dir / "bg_crn_h14_t54_cand_boards.npy")
    bg_fi = np.load(bg_crn_dir / "bg_crn_h14_t54_fin_indices.npy")
    bg_fo = np.load(bg_crn_dir / "bg_crn_h14_t54_fin_offsets.npy")
    bg_sel = bg_cb[bg_fi]
    bg_cl_fin = is_clean_both_orientations(bg_sel, forb_v)
    roller_bg_spec = np.ascontiguousarray(flip_boards_np(bg_sel[bg_cl_fin]))

    spec_corpus_b = roller_base_b[reg_base >= 13]
    race_corpus_b = roller_base_b[reg_base == 0]
    cont_corpus_b = roller_base_b[(reg_base > 0) & (reg_base < 13)]
    all_race_pool = np.concatenate([race_corpus_b, synth_race], axis=0)
    all_spec_pool = np.concatenate([spec_corpus_b, roller_bg_spec, roller_bg_spec], axis=0)

    print(
        f"           Clean pre-roll pools: cont={len(cont_corpus_b):,}, spec={len(all_spec_pool):,}, "
        f"race+bdb={len(all_race_pool):,}, fresh_sib={len(roller_sib_b):,} "
        f"(roller_on_bar rate: base={100*(roller_base_b[:,25]>0).mean():.1f}%, sib={100*(roller_sib_b[:,25]>0).mean():.1f}%)",
        flush=True,
    )

    # 1. Family B3: 440 shards x 1,600 = 704,000 full 3-ply Bellman decisions!
    # Stratified: 310k contact + 180k fresh sib endpoints + 114k race/bearoff + 100k specialist backgames/snake!
    n_b3_shards = 440
    b3_per_shard = 1_600
    n_b3 = n_b3_shards * b3_per_shard  # 704,000
    b3_parts = [
        cont_corpus_b[rng.choice(len(cont_corpus_b), size=310_000, replace=False)],
        roller_sib_b[rng.choice(len(roller_sib_b), size=180_000, replace=False)],
        all_race_pool[rng.choice(len(all_race_pool), size=114_000, replace=False)],
        all_spec_pool[rng.choice(len(all_spec_pool), size=100_000, replace=True)],
    ]
    b3_boards = np.concatenate(b3_parts, axis=0)[rng.permutation(n_b3)]
    b3_ctx = sample_contexts_v2(rng, n_b3)

    # 2. Family B2: 140 shards x 15,000 = 2,100,000 full 2-ply Bellman decisions!
    n_b2_shards = 140
    b2_per_shard = 15_000
    n_b2 = n_b2_shards * b2_per_shard  # 2,100,000
    b2_parts = [
        cont_corpus_b[rng.choice(len(cont_corpus_b), size=1_150_000, replace=False)],
        roller_sib_b[rng.choice(len(roller_sib_b), size=350_000, replace=False)],
        all_race_pool[rng.choice(len(all_race_pool), size=380_000, replace=False)],
        all_spec_pool[rng.choice(len(all_spec_pool), size=220_000, replace=False if len(all_spec_pool) >= 220_000 else True)],
    ]
    b2_boards = np.concatenate(b2_parts, axis=0)[rng.permutation(n_b2)]
    b2_ctx = sample_contexts_v2(rng, n_b2)

    # 3. Family S3 (48,000 3-ply cubeful sibling turns) & S2 (108,000 2-ply cubeful sibling turns)
    print("[Plan 3/5] Building zero-leakage 3-ply & 2-ply sibling turns ...", flush=True)
    s3_turns: list[np.ndarray] = []

    # Include all ~5,900 zero-leakage specialist backgame/snake finalist turns in 3-ply cubeful!
    for t in range(len(bg_fo) - 1):
        s0, s1 = int(bg_fo[t]), int(bg_fo[t + 1])
        if 2 <= (s1 - s0) <= 12 and bool(bg_cl_fin[s0:s1].all()):
            s3_turns.append(np.array(bg_sel[s0:s1], dtype=np.int8))

    # Include ~33,000 hard disagreement CRN-2T finalist turns in 3-ply cubeful!
    crn_offs = np.load(CORPUS_DIR / "crn_2t_offsets.npy")
    crn_cidx = np.load(CORPUS_DIR / "crn_2t_cand_indices.npy")
    crn_tids = np.load(CORPUS_DIR / "crn_2t_turn_ids.npy")
    crn_post_all = np.array(sib_mm[crn_cidx], dtype=np.int8)
    crn_cl = is_clean_both_orientations(crn_post_all, forb_v)
    for t in range(len(crn_offs) - 1):
        s0, s1 = int(crn_offs[t]), int(crn_offs[t + 1])
        if 2 <= (s1 - s0) <= 10 and bool(crn_cl[s0:s1].all()):
            s3_turns.append(crn_post_all[s0:s1])

    # Top up s3_turns to 48,000 and build 108,000 s2_turns from sib_boards.npy (pruning >8-move turns to top-6 + 2 foils)
    turn_offsets = np.load(CORPUS_DIR / "turn_offsets.npy")
    sib_probs_mm = np.load(CORPUS_DIR / "sib_probs.npy", mmap_mode="r")
    n_all_turns = len(turn_offsets) - 1
    non_crn = np.ones(n_all_turns, dtype=bool)
    non_crn[crn_tids[crn_tids < n_all_turns]] = False
    avail_tids = rng.permutation(np.nonzero(non_crn)[0])

    need_extra_turns = (48_000 - len(s3_turns)) + 108_000
    scan_tids = np.sort(avail_tids[: min(len(avail_tids), need_extra_turns + 25_000)])
    st_arr = np.array([int(turn_offsets[t]) for t in scan_tids], dtype=np.int64)
    en_arr = np.array([int(turn_offsets[t + 1]) for t in scan_tids], dtype=np.int64)
    v_len = (en_arr - st_arr) >= 2
    st_arr, en_arr = st_arr[v_len], en_arr[v_len]

    flat_idxs = np.concatenate([np.arange(s0, s1, dtype=np.int64) for s0, s1 in zip(st_arr, en_arr)], axis=0)
    sub_post = np.array(sib_mm[flat_idxs], dtype=np.int8)
    sub_p5 = np.array(sib_probs_mm[flat_idxs], dtype=np.float32)
    sub_cl = is_clean_both_orientations(sub_post, forb_v)

    extra_turns: list[np.ndarray] = []
    cur = 0
    for s0, s1 in zip(st_arr, en_arr):
        cnt = int(s1 - s0)
        c0, c1 = cur, cur + cnt
        cur = c1
        if not bool(sub_cl[c0:c1].all()):
            continue
        b_t = sub_post[c0:c1]
        if cnt > 8:
            p5 = sub_p5[c0:c1]
            eq_approx = 2.0 * p5[:, 0] - 1.0 + p5[:, 1] + p5[:, 2] - p5[:, 3] - p5[:, 4]
            ord_k = np.argsort(-eq_approx)
            keep = np.concatenate([ord_k[:6], rng.choice(ord_k[6:], size=2, replace=False)])
            b_t = b_t[keep]
        extra_turns.append(b_t)
        if len(extra_turns) >= need_extra_turns:
            break

    rng.shuffle(extra_turns)
    n_topup = max(0, 48_000 - len(s3_turns))
    s3_turns.extend(extra_turns[:n_topup])
    s2_turns = extra_turns[n_topup : n_topup + 108_000]
    rng.shuffle(s3_turns)

    n_s3_shards = 192
    s3_per_shard = len(s3_turns) // n_s3_shards
    s3_turns = s3_turns[: n_s3_shards * s3_per_shard]
    s3_ctx = sample_contexts_v2(rng, len(s3_turns))

    n_s2_shards = 90
    s2_per_shard = len(s2_turns) // n_s2_shards
    s2_turns = s2_turns[: n_s2_shards * s2_per_shard]
    s2_ctx = sample_contexts_v2(rng, len(s2_turns))

    # Double-check 0 benchmark overlaps across all packed arrays!
    assert is_clean_both_orientations(b3_boards, forb_v).all()
    assert is_clean_both_orientations(b2_boards, forb_v).all()
    print(
        f"[Plan 4/5] Zero-leakage audit PASSED! b3={len(b3_boards):,}, b2={len(b2_boards):,}, "
        f"s3_turns={len(s3_turns):,}, s2_turns={len(s2_turns):,}",
        flush=True,
    )

    # Pack shards: 3-ply shards FIRST so longest compute units never sit at the tail!
    args_list: list[tuple] = []
    shard_meta: list[dict] = []

    for s in range(n_b3_shards):
        i0, i1 = s * b3_per_shard, (s + 1) * b3_per_shard
        args_list.append((("bellman_3p", np.ascontiguousarray(b3_boards[i0:i1]), np.ascontiguousarray(b3_ctx[i0:i1])),))
        shard_meta.append({"kind": "bellman_3p", "i0": i0, "i1": i1})

    for s in range(n_s3_shards):
        t0_i, t1_i = s * s3_per_shard, (s + 1) * s3_per_shard
        sub = s3_turns[t0_i:t1_i]
        offs = np.zeros(len(sub) + 1, dtype=np.int32)
        offs[1:] = np.cumsum([len(x) for x in sub], dtype=np.int32)
        c_cat = np.ascontiguousarray(np.concatenate(sub, axis=0), dtype=np.int8)
        args_list.append((("sibling_3p", offs, c_cat, np.ascontiguousarray(s3_ctx[t0_i:t1_i])),))
        shard_meta.append({"kind": "sibling_3p", "t0": t0_i, "t1": t1_i})

    for s in range(n_b2_shards):
        i0, i1 = s * b2_per_shard, (s + 1) * b2_per_shard
        args_list.append((("bellman_2p", np.ascontiguousarray(b2_boards[i0:i1]), np.ascontiguousarray(b2_ctx[i0:i1])),))
        shard_meta.append({"kind": "bellman_2p", "i0": i0, "i1": i1})

    for s in range(n_s2_shards):
        t0_i, t1_i = s * s2_per_shard, (s + 1) * s2_per_shard
        sub = s2_turns[t0_i:t1_i]
        offs = np.zeros(len(sub) + 1, dtype=np.int32)
        offs[1:] = np.cumsum([len(x) for x in sub], dtype=np.int32)
        c_cat = np.ascontiguousarray(np.concatenate(sub, axis=0), dtype=np.int8)
        args_list.append((("sibling_2p", offs, c_cat, np.ascontiguousarray(s2_ctx[t0_i:t1_i])),))
        shard_meta.append({"kind": "sibling_2p", "t0": t0_i, "t1": t1_i})

    print(f"[Plan 5/5] Packed {len(args_list)} shards in {time.perf_counter()-t0:.1f}s", flush=True)
    return args_list, {
        "b3_boards": b3_boards,
        "b3_ctx": b3_ctx,
        "b2_boards": b2_boards,
        "b2_ctx": b2_ctx,
        "s3_turns": s3_turns,
        "s3_ctx": s3_ctx,
        "s2_turns": s2_turns,
        "s2_ctx": s2_ctx,
        "shard_meta": shard_meta,
    }


def run_aws(max_workers: int = 195) -> None:
    load_aws_creds_if_needed()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    import boto3
    from parallelizor import Parallelizor

    receipt = json.loads((ARTIFACTS_DIR / "aws_worker_image.json").read_text(encoding="utf-8"))
    ecs_td = receipt["ecs_task_definition"]

    args_list, loc = build_v2_zero_leakage_plan(seed=20261211)
    n_shards = len(args_list)

    est = Parallelizor.estimate_cost(
        n_tasks=n_shards,
        estimated_task_seconds=18.0,
        max_workers=max_workers,
        vcpu=16,
        memory_gb=32,
        use_spot=True,
        worker_procs=4,
    )
    print(f"\n[Parallelizor v2_3p2p] shards={n_shards}, workers={max_workers} ({max_workers*16:,} vCPUs), est={est}\n", flush=True)

    t_run = time.perf_counter()
    p = Parallelizor(
        max_workers=max_workers,
        vcpu=16,
        memory_gb=32,
        worker_procs=4,
        bgbot_threads=4,
        timeout=480,
        poll_interval=6,
        heartbeat_s=25,
        stale_claim_s=110,
        linger_s=15,
        task_definition=ecs_td,
        run_label="s13v2-3p2p-corpus",
        backend="fargate",
        extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    results = p.run(_worker_eval_shard_v2, args_list)
    wall_s = time.perf_counter() - t_run

    n_ok = sum(1 for r in results if r.success)
    n_fail = n_shards - n_ok
    print(f"\n[Parallelizor Finished] {n_ok}/{n_shards} shards succeeded in {wall_s:.1f}s ({n_fail} failed)", flush=True)
    if n_fail > 8:
        raise RuntimeError(f"Too many failed shards: {n_fail}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def alloc_bm(n):
        return (
            np.full(n, np.nan, dtype=np.float32),
            np.full(n, np.nan, dtype=np.float32),
            np.zeros(n, dtype=np.uint8),
            np.full(n, np.nan, dtype=np.float32),
            np.zeros(n, dtype=bool),
        )

    b3_nd, b3_opt, b3_htk, b3_tk, b3_ok = alloc_bm(len(loc["b3_boards"]))
    b2_nd, b2_opt, b2_htk, b2_tk, b2_ok = alloc_bm(len(loc["b2_boards"]))
    s3_cands, s3_eq, s3_ctx_p, s3_lens = [], [], [], []
    s2_cands, s2_eq, s2_ctx_p, s2_lens = [], [], [], []
    shard_times = []

    for r, sm in zip(results, loc["shard_meta"]):
        if not r.success or r.value is None:
            continue
        val = r.value
        shard_times.append(float(val.get("elapsed_s", 0.0)))
        k = sm["kind"]
        if k == "bellman_3p":
            i0, i1 = sm["i0"], sm["i1"]
            b3_nd[i0:i1], b3_opt[i0:i1], b3_htk[i0:i1], b3_tk[i0:i1], b3_ok[i0:i1] = (
                val["nd_eq"], val["opt_eq"], val["has_tk"], val["tk_eq"], True,
            )
        elif k == "bellman_2p":
            i0, i1 = sm["i0"], sm["i1"]
            b2_nd[i0:i1], b2_opt[i0:i1], b2_htk[i0:i1], b2_tk[i0:i1], b2_ok[i0:i1] = (
                val["nd_eq"], val["opt_eq"], val["has_tk"], val["tk_eq"], True,
            )
        elif k == "sibling_3p":
            t0_i, t1_i = sm["t0"], sm["t1"]
            for arr_t in loc["s3_turns"][t0_i:t1_i]:
                s3_lens.append(len(arr_t))
                s3_cands.append(arr_t)
            s3_eq.append(val["mover_eq"])
            s3_ctx_p.append(loc["s3_ctx"][t0_i:t1_i])
        elif k == "sibling_2p":
            t0_i, t1_i = sm["t0"], sm["t1"]
            for arr_t in loc["s2_turns"][t0_i:t1_i]:
                s2_lens.append(len(arr_t))
                s2_cands.append(arr_t)
            s2_eq.append(val["mover_eq"])
            s2_ctx_p.append(loc["s2_ctx"][t0_i:t1_i])

    np.savez_compressed(
        OUT_DIR / "bellman_3p.npz",
        boards=loc["b3_boards"][b3_ok],
        ctx=loc["b3_ctx"][b3_ok],
        nd_eq=b3_nd[b3_ok],
        opt_eq=b3_opt[b3_ok],
        has_tk=b3_htk[b3_ok],
        tk_eq=b3_tk[b3_ok],
    )
    np.savez_compressed(
        OUT_DIR / "bellman_2p.npz",
        boards=loc["b2_boards"][b2_ok],
        ctx=loc["b2_ctx"][b2_ok],
        nd_eq=b2_nd[b2_ok],
        opt_eq=b2_opt[b2_ok],
        has_tk=b2_htk[b2_ok],
        tk_eq=b2_tk[b2_ok],
    )

    s3_offs = np.zeros(len(s3_lens) + 1, dtype=np.int32)
    s3_offs[1:] = np.cumsum(s3_lens, dtype=np.int32)
    np.savez_compressed(
        OUT_DIR / "sibling_3p_turns.npz",
        offsets=s3_offs,
        cand_boards=np.concatenate(s3_cands, axis=0),
        mover_eq=np.concatenate(s3_eq, axis=0),
        turn_ctx=np.concatenate(s3_ctx_p, axis=0),
    )

    s2_offs = np.zeros(len(s2_lens) + 1, dtype=np.int32)
    s2_offs[1:] = np.cumsum(s2_lens, dtype=np.int32)
    np.savez_compressed(
        OUT_DIR / "sibling_2p_turns.npz",
        offsets=s2_offs,
        cand_boards=np.concatenate(s2_cands, axis=0),
        mover_eq=np.concatenate(s2_eq, axis=0),
        turn_ctx=np.concatenate(s2_ctx_p, axis=0),
    )

    time.sleep(5)
    ecs = boto3.client("ecs", region_name=REGION)
    running = ecs.list_tasks(cluster="sage", family="parallelizor-worker", desiredStatus="RUNNING")["taskArns"]

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ecs_task_definition": ecs_td,
        "max_workers": max_workers,
        "total_vcpus_requested": max_workers * 16,
        "n_shards_total": n_shards,
        "n_shards_succeeded": n_ok,
        "wall_clock_s": round(wall_s, 2),
        "mean_shard_compute_s": round(float(np.mean(shard_times)), 2) if shard_times else 0.0,
        "p95_shard_compute_s": round(float(np.percentile(shard_times, 95)), 2) if shard_times else 0.0,
        "bellman_3p_decisions": int(b3_ok.sum()),
        "bellman_2p_decisions": int(b2_ok.sum()),
        "sibling_3p_turns": len(s3_lens),
        "sibling_3p_cands": int(s3_offs[-1]),
        "sibling_2p_turns": len(s2_lens),
        "sibling_2p_cands": int(s2_offs[-1]),
        "post_run_running_ecs_tasks": len(running),
        "output_dir": str(OUT_DIR),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-workers", type=int, default=195)
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()
    if args.local_smoke:
        load_aws_creds_if_needed()
        rng = np.random.default_rng(11)
        all_ctx = np.array([c[:6] for c in CONTEXT_CATALOG_V2], dtype=np.int16)
        b_all = synthesize_short_bearoff_boards(rng, len(all_ctx))
        r_b3 = _worker_eval_shard_v2(("bellman_3p", b_all[:16], all_ctx[:16]))
        r_b2 = _worker_eval_shard_v2(("bellman_2p", b_all, all_ctx))
        r_s3 = _worker_eval_shard_v2(("sibling_3p", np.array([0, 2, 4], dtype=np.int32), b_all[:4], all_ctx[:2]))
        print(
            f"SMOKE OK ({len(all_ctx)} contexts): b3_nan={int(np.isnan(r_b3['nd_eq']).sum())}, "
            f"b2_nan={int(np.isnan(r_b2['nd_eq']).sum())}, s3_nan={int(np.isnan(r_s3['mover_eq']).sum())}"
        )
    else:
        run_aws(max_workers=args.max_workers)
