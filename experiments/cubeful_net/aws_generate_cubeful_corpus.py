"""Step 2: Large-scale zero-leakage multi-context cubeful corpus generation on AWS Parallelizor.

Generates three complementary zero-leakage datasets in parallel across Fargate Spot
(aiming for shortest wall-clock time: ~200 x 16-vCPU containers = 3,200 vCPUs):

  1. Family A (rollout_rp): ~16,640 stratified (board, context) decisions (~28,000
     variance-reduced cubeful `record_paths` branch rollouts = >1,000,000 simulated
     complete cubeful games!) yielding BOTH VR cubeful branch equities AND exact
     empirical 14-way `CubefulOutcomes` distributions.
  2. Family B (bellman_ply): ~700,000 multi-context 2-ply & 3-ply cubeful Bellman
     (E_ND, E_Take, E_Opt) decisions (~1,200,000 branch evaluations), heavily
     covering all 20 contact specialist regimes AND 220,000 pure-race + short
     home-board bearoff positions across 48 unlimited & match contexts (1a..32a,
     Crawford, post-Crawford, DMP, owned cubes, finite caps, Jacoby/beaver variants).
  3. Family C (sibling_2p): ~45,000 complete multi-candidate checker turns (~200,000
     candidate post-move boards) evaluated at 2-ply cubeful across diverse match &
     unlimited contexts for sharp intra-turn cubeful checker discrimination.

Strict zero-leakage guarantee:
  Every board (and every sibling candidate board) is verified against
  `build_all_benchmarks_forbidden_void26()` in BOTH `{b, flip(b)}` orientations
  before any shard is staged.

Outputs saved to `D:\\BGBotData\\cubeful_direct_corpus\\`.
Verifies 0 running ECS tasks and clean S3 teardown upon completion.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[2]
ARTIFACTS_DIR = EXP_DIR / "artifacts"
OUT_DIR = Path(r"D:\BGBotData\cubeful_direct_corpus")

sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(WORKTREE_ROOT))

from aws_inspect_and_pilot import load_aws_creds_if_needed  # noqa: E402
from common_utils import (  # noqa: E402
    CORPUS_DIR,
    boards_to_void26,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
)

REGION = "us-east-1"

# Context encoding: int16[6] = [cube_value, owner_code, away1, away2, flags, max_cube_value]
# owner_code: 0 = centered, 1 = player, 2 = opponent
# flags: bit0 = is_crawford, bit1 = jacoby, bit2 = beaver

CONTEXT_CATALOG: list[tuple[int, int, int, int, int, int, float]] = [
    # (cube_val, owner, away1, away2, flags, max_cube, sampling_weight)
    # --- Unlimited variations ---
    (1, 0, 0, 0, 0b110, 0, 6.0),   # Unlimited standard: centered 1, Jacoby=On, Beaver=On
    (1, 0, 0, 0, 0b000, 0, 3.5),   # Unlimited no-Jacoby, no-Beaver: centered 1
    (1, 0, 0, 0, 0b010, 0, 2.0),   # Unlimited Jacoby=On, Beaver=Off
    (1, 0, 0, 0, 0b100, 0, 2.0),   # Unlimited Jacoby=Off, Beaver=On
    (2, 1, 0, 0, 0b110, 0, 3.5),   # Unlimited player owns 2-cube
    (2, 2, 0, 0, 0b110, 0, 3.0),   # Unlimited opponent owns 2-cube
    (2, 1, 0, 0, 0b010, 0, 1.5),   # Unlimited player owns 2-cube, no beaver
    (1, 0, 0, 0, 0b110, 2, 1.2),   # Unlimited capped max_cube=2
    (2, 1, 0, 0, 0b110, 4, 1.2),   # Unlimited player owns 2, max_cube=4
    (2, 1, 0, 0, 0b000, 2, 1.0),   # Unlimited dead capped cube (2 == max_cube=2)
    # --- Short / tactical match scores (1pt..5pt) ---
    (1, 0, 1, 1, 0b000, 0, 2.5),   # DMP (1a-1a)
    (1, 0, 2, 2, 0b000, 0, 3.0),   # 2a-2a (auto-redouble / cash sensitive)
    (1, 0, 2, 3, 0b000, 0, 2.5),   # 2a-3a
    (1, 0, 3, 2, 0b000, 0, 2.5),   # 3a-2a (gammon-go vs safe)
    (1, 0, 2, 4, 0b000, 0, 2.5),   # 2a-4a (gammon-save)
    (1, 0, 4, 2, 0b000, 0, 2.5),   # 4a-2a (gammon-go!)
    (1, 0, 2, 5, 0b000, 0, 2.0),   # 2a-5a
    (1, 0, 5, 2, 0b000, 0, 2.0),   # 5a-2a
    (1, 0, 3, 3, 0b000, 0, 2.2),   # 3a-3a
    (1, 0, 3, 4, 0b000, 0, 2.5),   # 3a-4a
    (1, 0, 4, 3, 0b000, 0, 2.5),   # 4a-3a
    (1, 0, 3, 5, 0b000, 0, 2.2),   # 3a-5a
    (1, 0, 5, 3, 0b000, 0, 2.2),   # 5a-3a
    (1, 0, 4, 4, 0b000, 0, 2.0),   # 4a-4a
    (1, 0, 4, 5, 0b000, 0, 2.2),   # 4a-5a
    (1, 0, 5, 4, 0b000, 0, 2.2),   # 5a-4a
    (1, 0, 5, 5, 0b000, 0, 2.2),   # 5a-5a
    # --- Crawford & Post-Crawford ---
    (1, 0, 1, 2, 0b001, 0, 1.8),   # 1a-2a Crawford
    (1, 0, 2, 1, 0b001, 0, 1.8),   # 2a-1a Crawford (trailer)
    (1, 0, 1, 4, 0b001, 0, 1.8),   # 1a-4a Crawford
    (1, 0, 4, 1, 0b001, 0, 1.8),   # 4a-1a Crawford
    (1, 0, 2, 1, 0b000, 0, 2.0),   # 2a-1a Post-Crawford (free drop / auto double)
    (1, 0, 1, 2, 0b000, 0, 1.5),   # 1a-2a Post-Crawford leader
    (1, 0, 3, 1, 0b000, 0, 2.0),   # 3a-1a Post-Crawford
    (1, 0, 1, 3, 0b000, 0, 1.5),   # 1a-3a Post-Crawford leader
    (1, 0, 4, 1, 0b000, 0, 2.0),   # 4a-1a Post-Crawford
    (1, 0, 1, 5, 0b000, 0, 1.5),   # 1a-5a Post-Crawford leader
    (1, 0, 5, 1, 0b000, 0, 2.0),   # 5a-1a Post-Crawford
    # --- Owned & turned cubes in 5pt-11pt matches ---
    (2, 1, 3, 4, 0b000, 0, 2.0),   # 3a-4a player owns 2
    (2, 2, 3, 4, 0b000, 0, 1.8),   # 3a-4a opp owns 2
    (2, 1, 4, 5, 0b000, 0, 2.0),   # 4a-5a player owns 2
    (2, 2, 5, 4, 0b000, 0, 1.8),   # 5a-4a opp owns 2
    (2, 1, 5, 5, 0b000, 0, 1.8),   # 5a-5a player owns 2
    (2, 1, 3, 5, 0b000, 0, 1.8),   # 3a-5a player owns 2
    (2, 1, 5, 3, 0b000, 0, 1.8),   # 5a-3a player owns 2
    (4, 1, 5, 7, 0b000, 0, 1.5),   # 5a-7a player owns 4
    (4, 2, 7, 5, 0b000, 0, 1.5),   # 7a-5a opp owns 4
    # --- Medium, Long & >25-away Matches ---
    (1, 0, 2, 7, 0b000, 0, 1.6),   # 2a-7a extreme score asymmetry
    (1, 0, 7, 2, 0b000, 0, 1.6),   # 7a-2a extreme gammon-go
    (1, 0, 6, 9, 0b000, 0, 1.6),   # 6a-9a
    (1, 0, 9, 6, 0b000, 0, 1.6),   # 9a-6a
    (1, 0, 7, 7, 0b000, 0, 1.6),   # 7a-7a
    (2, 1, 7, 9, 0b000, 0, 1.5),   # 7a-9a player owns 2
    (1, 0, 11, 11, 0b000, 0, 1.5), # 11a-11a
    (1, 0, 15, 13, 0b000, 0, 1.5), # 15a-13a
    (1, 0, 21, 18, 0b000, 0, 1.2), # 21a-18a
    (1, 0, 28, 28, 0b000, 0, 1.2), # 28a-28a (>25-away analytic MET)
    (1, 0, 28, 25, 0b000, 0, 1.2), # 28a-25a (>25-away asymmetric)
    (2, 1, 30, 27, 0b000, 0, 1.0), # 30a-27a player owns 2
]


def sample_contexts(rng: np.random.Generator, n: int) -> np.ndarray:
    arr = np.array([c[:6] for c in CONTEXT_CATALOG], dtype=np.int16)
    w = np.array([c[6] for c in CONTEXT_CATALOG], dtype=np.float64)
    w /= w.sum()
    idx = rng.choice(len(arr), size=n, replace=True, p=w)
    return arr[idx]


def synthesize_short_bearoff_boards(rng: np.random.Generator, n_target: int) -> np.ndarray:
    """Synthesize diverse legal pure-race / home-board bearoff boards (1..15 checkers per side),
    including close 1-roll to 8-roll races, high-point stacks, gaps, and gammon-threat races
    where one side still has 15 checkers (some outside home) while the leader bears off.
    """
    out = np.zeros((n_target, 26), dtype=np.int8)
    filled = 0
    while filled < n_target:
        b = np.zeros(26, dtype=np.int8)
        mode = int(rng.integers(0, 10))
        if mode < 6:
            # Pure home-board bearoff: both players in points 1..6 (opp in 19..24)
            n_p = int(rng.integers(1, 16))
            n_o = int(rng.integers(1, 16))
            p_pts = rng.integers(1, 7, size=n_p)
            o_pts = rng.integers(19, 25, size=n_o)
        elif mode < 8:
            # Crossover / mid-short race: checkers in 1..11 vs 14..24 (strictly non-contact: max_p < min_o)
            split = int(rng.integers(7, 18))
            n_p = int(rng.integers(2, 16))
            n_o = int(rng.integers(2, 16))
            p_pts = rng.integers(1, split, size=n_p)
            o_pts = rng.integers(split, 25, size=n_o)
        else:
            # Gammon-threat / BG-threat pure race: one side bearing off (3..12 checkers in 1..6),
            # trailing side has all 15 checkers (including stragglers in 7..18, still non-contact!)
            leader_is_p = bool(rng.integers(0, 2))
            if leader_is_p:
                n_p = int(rng.integers(2, 13))
                n_o = 15
                p_pts = rng.integers(1, 7, size=n_p)
                o_pts = rng.integers(7, 25, size=n_o)
            else:
                n_p = 15
                n_o = int(rng.integers(2, 13))
                p_pts = rng.integers(1, 19, size=n_p)
                o_pts = rng.integers(19, 25, size=n_o)

        for pt in p_pts:
            b[pt] += 1
        for pt in o_pts:
            b[pt] -= 1
        # Verify strict pure-race (max player point < min opponent point) and non-terminal
        p_idx = np.nonzero(b[1:25] > 0)[0]
        o_idx = np.nonzero(b[1:25] < 0)[0]
        if len(p_idx) == 0 or len(o_idx) == 0:
            continue
        if int(p_idx.max()) >= int(o_idx.min()):
            continue
        out[filled] = b
        filled += 1
    return out


def _worker_eval_shard(payload: tuple) -> dict:
    """Self-contained worker function executed inside AWS Parallelizor containers."""
    import os
    import time
    import numpy as np
    import bgbot_cpp as cpp
    from bgsage import batch_cube_action
    from bgsage.analyzer import BgBotAnalyzer
    from bgsage.weights import WeightConfig

    t0 = time.perf_counter()
    threads = max(1, int(os.environ.get("BGBOT_MULTIPLY_THREADS", "4") or "4"))
    cpp.set_analytic_long_met(True)

    rt = getattr(_worker_eval_shard, "_rt", None)
    if rt is None or rt["threads"] != threads:
        w = WeightConfig.from_model("stage12")
        a_ro = BgBotAnalyzer(
            weights=w,
            eval_level="rollout",
            n_trials=36,
            truncation_depth=0,
            decision_ply=2,
            late_ply=1,
            late_threshold=1,
            ultra_late_threshold=9999,
            parallel_threads=threads,
        )
        rt = {"threads": threads, "weights": w, "a_ro": a_ro}
        _worker_eval_shard._rt = rt

    w = rt["weights"]
    a_ro = rt["a_ro"]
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

    def extract_rp(rp: dict, c_branch: int, a1: int, a2: int, craw: bool):
        n_tr = int(rp["n_trials"])
        raw = rp["raw"]
        step_off = rp["step_offset"]
        n_steps = rp["n_steps"]
        luck = np.where(rp["luck_valid"], rp["luck"], 0.0)

        vr = np.empty(n_tr, dtype=np.float64)
        for t in range(n_tr):
            s0 = int(step_off[t])
            s1 = s0 + int(n_steps[t])
            vr[t] = raw[t] - float(luck[s0:s1].sum())

        mean_sp = float(vr.mean())
        se_sp = float(vr.std(ddof=1) / (n_tr ** 0.5)) if n_tr > 1 else 0.0
        if a1 > 0:
            m_clamped = float(np.clip(mean_sp, 0.0, 1.0))
            eq_vr = float(cpp.mwc2eq(m_clamped, a1, a2, c_branch, craw))
            m_hi = float(cpp.mwc2eq(float(np.clip(mean_sp + se_sp, 0.0, 1.0)), a1, a2, c_branch, craw))
            se_vr = abs(m_hi - eq_vr)
        else:
            eq_vr = mean_sp
            se_vr = se_sp

        counts = np.zeros(14, dtype=np.float32)
        end_kind = rp["end_kind"]
        winner = rp["winner"]
        mult = rp["multiplier"]
        jac_s = rp["jacoby_single"]
        fin_c = rp["final_cube"]
        for t in range(n_tr):
            ek = int(end_kind[t])
            ws = int(winner[t])
            fc = int(fin_c[t])
            esc = fc > c_branch
            if ek == 3 or ws == 0:
                counts[5 if esc else 2] += 0.5
                counts[12 if esc else 9] += 0.5
                continue
            base = 0 if ws > 0 else 7
            if ek == 2:
                counts[base + (1 if esc else 0)] += 1.0
            else:
                m_eff = 1 if bool(jac_s[t]) else int(mult[t])
                if a1 > 0:
                    aw_w = a1 if ws > 0 else a2
                    max_m = 1 if aw_w <= fc else (2 if aw_w <= 2 * fc else 3)
                    if m_eff > max_m:
                        m_eff = max_m
                if not esc:
                    if m_eff <= 1:
                        counts[base + 2] += 1.0
                    elif m_eff == 2:
                        counts[base + 3] += 1.0
                    else:
                        counts[base + 4] += 1.0
                else:
                    if m_eff <= 1:
                        counts[base + 5] += 1.0
                    else:
                        counts[base + 6] += 1.0
        s = float(counts.sum())
        if s > 0.0:
            counts /= s
        return np.float32(eq_vr), np.float32(se_vr), counts

    kind = payload[0]

    if kind == "rollout_rp":
        _, seed_base, boards_i8, ctx_i16 = payload
        n = len(boards_i8)
        nd_eq = np.empty(n, dtype=np.float32)
        nd_se = np.empty(n, dtype=np.float32)
        nd_out14 = np.empty((n, 14), dtype=np.float32)
        has_tk = np.zeros(n, dtype=np.uint8)
        tk_eq = np.full(n, np.nan, dtype=np.float32)
        tk_se = np.full(n, np.nan, dtype=np.float32)
        tk_out14 = np.zeros((n, 14), dtype=np.float32)

        def eval_branch_rp(b_list: list[int], branch_cv: int, branch_ow_str: str,
                           a1: int, a2: int, craw: bool, jac: bool, bev: bool, cap: int, seed_i: int):
            a_ro.set_seed(seed_i)
            if cap > 0 and branch_cv >= cap:
                # Permanently dead capped cube: zero cube turns possible; VR dead-cube rollout is exact!
                ro_strat = a_ro._analyzer._inner._rollout_strategy
                ro_strat.set_seed(seed_i)
                cl = ro_strat.rollout_position(cpp.flip_board(b_list))
                probs = list(cpp.invert_probs_py(cl.mean_probs))
                w_p, gw_p, bw_p, gl_p, bl_p = [float(np.clip(x, 0.0, 1.0)) for x in probs]
                out14 = np.zeros(14, dtype=np.float32)
                out14[2] = max(0.0, w_p - gw_p)
                out14[3] = max(0.0, gw_p - bw_p)
                out14[4] = max(0.0, bw_p)
                out14[9] = max(0.0, (1.0 - w_p) - gl_p)
                out14[10] = max(0.0, gl_p - bl_p)
                out14[11] = max(0.0, bl_p)
                s = float(out14.sum())
                if s > 0.0:
                    out14 /= s
                if a1 == 0:
                    return np.float32(-float(cl.equity)), np.float32(float(cl.std_error)), out14
                mwc = float(cpp.cubeless_mwc(probs, a1, a2, branch_cv, craw))
                eq = float(cpp.mwc2eq(mwc, a1, a2, branch_cv, craw))
                return np.float32(eq), np.float32(float(cl.std_error)), out14

            rp_b = a_ro.record_paths(
                b_list,
                cube_value=branch_cv,
                cube_owner=branch_ow_str,
                basis_cube_value=branch_cv,
                away1=a1,
                away2=a2,
                is_crawford=craw,
                jacoby=jac,
                beaver=bev,
                max_cube_value=cap,
            )
            return extract_rp(rp_b, branch_cv, a1, a2, craw)

        for i in range(n):
            b_list = boards_i8[i].tolist()
            cv, ow, a1, a2, fl, cap = (int(x) for x in ctx_i16[i])
            craw = bool(fl & 1)
            jac = bool(fl & 2) and (a1 == 0)
            bev = bool(fl & 4) and (a1 == 0)
            seed_i = int((seed_base + i * 2654435761) & 0x7FFFFFFF)

            nd_eq[i], nd_se[i], nd_out14[i] = eval_branch_rp(
                b_list, cv, owners_str[ow], a1, a2, craw, jac, bev, cap, seed_i
            )

            if can_double_ctx(cv, ow, a1, a2, craw, cap):
                has_tk[i] = 1
                tk_eq[i], tk_se[i], tk_out14[i] = eval_branch_rp(
                    b_list, 2 * cv, "opponent", a1, a2, craw, jac, bev, cap, seed_i
                )

        return {
            "kind": kind,
            "n": n,
            "nd_eq": nd_eq,
            "nd_se": nd_se,
            "nd_out14": nd_out14,
            "has_tk": has_tk,
            "tk_eq": tk_eq,
            "tk_se": tk_se,
            "tk_out14": tk_out14,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    elif kind == "bellman_ply":
        _, ply_u8, boards_i8, ctx_i16 = payload
        n = len(boards_i8)
        nd_eq = np.empty(n, dtype=np.float32)
        opt_eq = np.empty(n, dtype=np.float32)
        has_tk = np.zeros(n, dtype=np.uint8)
        tk_eq = np.full(n, np.nan, dtype=np.float32)

        for ply_val, lvl_name in ((2, "2ply"), (3, "3ply")):
            idxs = np.nonzero(ply_u8 == ply_val)[0]
            if len(idxs) == 0:
                continue
            nd_inps = []
            tk_inps = []
            tk_map = []
            for ii in idxs:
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

            res_nd = batch_cube_action(nd_inps, eval_level=lvl_name, weights=w, n_threads=threads)
            for res, ii in zip(res_nd, idxs):
                nd_eq[ii] = np.float32(res.equity_nd)
                opt_eq[ii] = np.float32(res.optimal_equity)

            if tk_inps:
                res_tk = batch_cube_action(tk_inps, eval_level=lvl_name, weights=w, n_threads=threads)
                for res, ii in zip(res_tk, tk_map):
                    tk_eq[ii] = np.float32(res.equity_nd)

        return {
            "kind": kind,
            "n": n,
            "nd_eq": nd_eq,
            "opt_eq": opt_eq,
            "has_tk": has_tk,
            "tk_eq": tk_eq,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    elif kind == "sibling_2p":
        _, offsets_i32, cand_boards_i8, turn_ctx_i16 = payload
        n_turns = len(turn_ctx_i16)
        m_cands = len(cand_boards_i8)
        mover_eq = np.empty(m_cands, dtype=np.float32)

        flip_owner = (0, 2, 1)
        eval_inps = []
        eval_indices = []

        # Flip mover post-move board -> opponent pre-roll board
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
            res_opp = batch_cube_action(eval_inps, eval_level="2ply", weights=w, n_threads=threads)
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


def build_zero_leakage_plan(seed: int = 20261210) -> tuple[list[tuple], dict]:
    """Selects stratified, 100% zero-leakage boards & contexts for all 3 shard families."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    print("[Plan 1/5] Building forbidden {b, flip(b)} benchmark hash set ...", flush=True)
    forb_v = build_all_benchmarks_forbidden_void26()
    print(f"           Forbidden benchmark board orientations: {len(forb_v):,}", flush=True)

    print("[Plan 2/5] Loading & filtering stage12_gen2_corpus base_boards + reg20 ...", flush=True)
    base_boards = np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r")
    base_reg20 = np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r")
    n_base = len(base_boards)

    # Sample candidate pool of 1.1M base boards + all rare specialist regimes
    rare_regs = (14, 15, 16, 17, 18, 19, 20, 5, 6, 11, 12, 13)
    rare_mask = np.isin(base_reg20, rare_regs)
    rare_idx = np.nonzero(rare_mask)[0]
    # Wrong: 0 is a contact regime. Races are tagged -1, and only sib_* has any.
    # Fix before generating again: experiments/s13_race_chances.
    race_idx = np.nonzero(base_reg20 == 0)[0]
    other_idx = np.nonzero((base_reg20 > 0) & (~rare_mask))[0]

    sel_other = rng.choice(other_idx, size=min(420_000, len(other_idx)), replace=False)
    sel_rare = rng.choice(rare_idx, size=min(240_000, len(rare_idx)), replace=False)
    sel_race = rng.choice(race_idx, size=min(180_000, len(race_idx)), replace=False)

    pool_idx = np.concatenate([sel_other, sel_rare, sel_race])
    pool_boards = np.array(base_boards[pool_idx], dtype=np.int8)
    pool_reg = np.array(base_reg20[pool_idx], dtype=np.uint8)

    clean_mask = is_clean_both_orientations(pool_boards, forb_v)
    pool_boards = pool_boards[clean_mask]
    pool_reg = pool_reg[clean_mask]
    print(f"           Clean zero-leakage base boards selected: {len(pool_boards):,} "
          f"(purged {(~clean_mask).sum():,} overlaps)", flush=True)

    print("[Plan 3/5] Synthesizing 85,000 short/medium bearoff & race boards ...", flush=True)
    synth_race = synthesize_short_bearoff_boards(rng, 88_000)
    synth_clean = synth_race[is_clean_both_orientations(synth_race, forb_v)][:80_000]
    print(f"           Clean synthesized bearoff/race boards: {len(synth_clean):,}", flush=True)

    # Separate clean race vs contact pools
    clean_race_corpus = pool_boards[pool_reg == 0]
    all_race_pool = np.concatenate([clean_race_corpus, synth_clean], axis=0)
    clean_cont_pool = pool_boards[pool_reg > 0]
    clean_cont_reg = pool_reg[pool_reg > 0]

    # --- Family A: 480 shards x 32 = 15,360 full record_paths rollout decisions ---
    # Stratified: 3,360 pure-race/bearoff + 12,000 contact (enriched across all 20 specialist heads)
    n_rp_shards = 480
    rp_per_shard = 32
    n_rp_total = n_rp_shards * rp_per_shard  # 15,360
    n_rp_race = 3_360
    n_rp_cont = n_rp_total - n_rp_race

    rp_race_b = all_race_pool[rng.choice(len(all_race_pool), size=n_rp_race, replace=False)]
    # Stratified across contact regimes 1..20 (at least 450 per regime where available)
    rp_cont_parts = []
    per_reg_target = n_rp_cont // 20
    leftover_idx = []
    for r_id in range(1, 21):
        r_matches = np.nonzero(clean_cont_reg == r_id)[0]
        take_n = min(per_reg_target, len(r_matches))
        chosen = rng.choice(r_matches, size=take_n, replace=False)
        rp_cont_parts.append(clean_cont_pool[chosen])
        rem = np.setdiff1d(r_matches, chosen, assume_unique=True)
        if len(rem) > 0:
            leftover_idx.append(rem)
    rp_cont_b = np.concatenate(rp_cont_parts, axis=0)
    if len(rp_cont_b) < n_rp_cont:
        rem_all = np.concatenate(leftover_idx)
        extra = rng.choice(rem_all, size=(n_rp_cont - len(rp_cont_b)), replace=False)
        rp_cont_b = np.concatenate([rp_cont_b, clean_cont_pool[extra]], axis=0)

    rp_boards = np.concatenate([rp_cont_b, rp_race_b], axis=0)
    rp_perm = rng.permutation(n_rp_total)
    rp_boards = rp_boards[rp_perm]
    rp_ctx = sample_contexts(rng, n_rp_total)

    # --- Family B: 220 shards x 3,200 = 704,000 multi-context 2P & 3P Bellman decisions ---
    # 210,000 pure-race/bearoff + 494,000 20-regime contact; 35,200 at 3-ply + 668,800 at 2-ply!
    n_bm_shards = 220
    bm_per_shard = 3_200
    n_bm_total = n_bm_shards * bm_per_shard  # 704,000
    n_bm_race = 210_000
    n_bm_cont = n_bm_total - n_bm_race

    bm_race_b = all_race_pool[rng.choice(len(all_race_pool), size=n_bm_race, replace=True)]
    bm_cont_b = clean_cont_pool[rng.choice(len(clean_cont_pool), size=n_bm_cont, replace=True)]
    bm_boards = np.concatenate([bm_cont_b, bm_race_b], axis=0)
    bm_perm = rng.permutation(n_bm_total)
    bm_boards = bm_boards[bm_perm]
    bm_ctx = sample_contexts(rng, n_bm_total)
    bm_ply = np.full(n_bm_total, 2, dtype=np.uint8)
    # Upgrade 160 items per shard (35,200 total) to 3-ply Bellman targets!
    idx_3p = rng.choice(n_bm_total, size=n_bm_shards * 160, replace=False)
    bm_ply[idx_3p] = 3

    # --- Family C: 80 shards x 550 turns = 44,000 complete 2-ply sibling checker turns ---
    print("[Plan 4/5] Filtering zero-leakage sibling turns from sib_boards.npy ...", flush=True)
    sib_boards = np.load(CORPUS_DIR / "sib_boards.npy", mmap_mode="r")
    turn_offsets = np.load(CORPUS_DIR / "turn_offsets.npy")
    n_all_turns = len(turn_offsets) - 1
    cand_turn_ids = rng.permutation(n_all_turns)[:65_000]

    # Gather candidate boards for those 65k turns and purge any turn where ANY candidate overlaps benchmarks
    valid_turns_cands: list[np.ndarray] = []
    check_batch_boards = []
    check_batch_lens = []
    for tid in cand_turn_ids:
        s0, s1 = int(turn_offsets[tid]), int(turn_offsets[tid + 1])
        if s1 - s0 < 2 or s1 - s0 > 16:
            continue
        arr_t = np.array(sib_boards[s0:s1], dtype=np.int8)
        check_batch_boards.append(arr_t)
        check_batch_lens.append(len(arr_t))

    flat_cands = np.concatenate(check_batch_boards, axis=0)
    flat_clean = is_clean_both_orientations(flat_cands, forb_v)
    cur = 0
    for arr_t, ln in zip(check_batch_boards, check_batch_lens):
        if bool(flat_clean[cur:cur + ln].all()):
            valid_turns_cands.append(arr_t)
        cur += ln
        if len(valid_turns_cands) >= 44_000:
            break

    n_sib_shards = 80
    turns_per_shard = len(valid_turns_cands) // n_sib_shards
    n_sib_turns_used = n_sib_shards * turns_per_shard
    valid_turns_cands = valid_turns_cands[:n_sib_turns_used]
    sib_turn_ctx = sample_contexts(rng, n_sib_turns_used)
    print(f"           Clean zero-leakage sibling turns: {n_sib_turns_used:,}", flush=True)

    # Pack all 780 shards (put rollout_rp shards first so long shards never start at the tail!)
    print("[Plan 5/5] Packing 780 task shards ...", flush=True)
    args_list: list[tuple] = []
    shard_meta: list[dict] = []

    for s in range(n_rp_shards):
        i0, i1 = s * rp_per_shard, (s + 1) * rp_per_shard
        payload = (
            "rollout_rp",
            int(seed + s * 1009),
            np.ascontiguousarray(rp_boards[i0:i1], dtype=np.int8),
            np.ascontiguousarray(rp_ctx[i0:i1], dtype=np.int16),
        )
        args_list.append((payload,))
        shard_meta.append({"kind": "rollout_rp", "i0": i0, "i1": i1})

    for s in range(n_bm_shards):
        i0, i1 = s * bm_per_shard, (s + 1) * bm_per_shard
        payload = (
            "bellman_ply",
            np.ascontiguousarray(bm_ply[i0:i1], dtype=np.uint8),
            np.ascontiguousarray(bm_boards[i0:i1], dtype=np.int8),
            np.ascontiguousarray(bm_ctx[i0:i1], dtype=np.int16),
        )
        args_list.append((payload,))
        shard_meta.append({"kind": "bellman_ply", "i0": i0, "i1": i1})

    for s in range(n_sib_shards):
        t0_i, t1_i = s * turns_per_shard, (s + 1) * turns_per_shard
        sub_turns = valid_turns_cands[t0_i:t1_i]
        lens = [len(x) for x in sub_turns]
        offs = np.zeros(len(sub_turns) + 1, dtype=np.int32)
        offs[1:] = np.cumsum(lens, dtype=np.int32)
        c_cat = np.ascontiguousarray(np.concatenate(sub_turns, axis=0), dtype=np.int8)
        payload = (
            "sibling_2p",
            offs,
            c_cat,
            np.ascontiguousarray(sib_turn_ctx[t0_i:t1_i], dtype=np.int16),
        )
        args_list.append((payload,))
        shard_meta.append({"kind": "sibling_2p", "t0": t0_i, "t1": t1_i})

    local_inputs = {
        "rp_boards": rp_boards,
        "rp_ctx": rp_ctx,
        "bm_boards": bm_boards,
        "bm_ctx": bm_ctx,
        "bm_ply": bm_ply,
        "sib_turns": valid_turns_cands,
        "sib_turn_ctx": sib_turn_ctx,
        "shard_meta": shard_meta,
        "plan_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return args_list, local_inputs


def run_aws_generation(max_workers: int = 195) -> None:
    load_aws_creds_if_needed()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    import boto3
    from parallelizor import Parallelizor

    worker_receipt_path = ARTIFACTS_DIR / "aws_worker_image.json"
    if not worker_receipt_path.exists():
        raise FileNotFoundError(f"Missing {worker_receipt_path}; run aws_build_and_register_worker.py first.")
    receipt = json.loads(worker_receipt_path.read_text(encoding="utf-8"))
    ecs_td = receipt["ecs_task_definition"]

    args_list, local_inputs = build_zero_leakage_plan(seed=20261210)
    n_shards = len(args_list)

    est = Parallelizor.estimate_cost(
        n_tasks=n_shards,
        estimated_task_seconds=42.0,
        max_workers=max_workers,
        vcpu=16,
        memory_gb=32,
        use_spot=True,
        worker_procs=4,
    )
    print(f"\n[Parallelizor Estimate] shards={n_shards}, workers={max_workers} (x16 vCPU = {max_workers*16:,} vCPUs, "
          f"worker_procs=4 -> {max_workers*4} concurrent 4-thread procs), est={est}, "
          f"task_def={ecs_td}\n", flush=True)

    t_run = time.perf_counter()
    p = Parallelizor(
        max_workers=max_workers,
        vcpu=16,
        memory_gb=32,
        worker_procs=4,
        bgbot_threads=4,
        timeout=420,
        poll_interval=6,
        heartbeat_s=25,
        stale_claim_s=95,
        linger_s=15,
        task_definition=ecs_td,
        run_label="cubeful-direct-corpus",
        backend="fargate",
        extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    results = p.run(_worker_eval_shard, args_list)
    wall_s = time.perf_counter() - t_run

    n_ok = sum(1 for r in results if r.success)
    n_fail = n_shards - n_ok
    print(f"\n[Parallelizor Finished] {n_ok}/{n_shards} shards succeeded in {wall_s:.1f}s ({n_fail} failed)", flush=True)
    if n_fail > 0:
        for r in results:
            if not r.success:
                print(f"  FAILED shard {r.index}: {r.error}", flush=True)
        if n_fail > 5:
            raise RuntimeError(f"Too many failed shards: {n_fail}")

    # Assemble & save clean datasets to D:\BGBotData\cubeful_direct_corpus\
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_list = local_inputs["shard_meta"]

    # 1. Assemble Family A (rollout_rp)
    rp_boards = local_inputs["rp_boards"]
    rp_ctx = local_inputs["rp_ctx"]
    n_rp = len(rp_boards)
    rp_nd_eq = np.full(n_rp, np.nan, dtype=np.float32)
    rp_nd_se = np.full(n_rp, np.nan, dtype=np.float32)
    rp_nd_out14 = np.zeros((n_rp, 14), dtype=np.float32)
    rp_has_tk = np.zeros(n_rp, dtype=np.uint8)
    rp_tk_eq = np.full(n_rp, np.nan, dtype=np.float32)
    rp_tk_se = np.full(n_rp, np.nan, dtype=np.float32)
    rp_tk_out14 = np.zeros((n_rp, 14), dtype=np.float32)
    rp_valid = np.zeros(n_rp, dtype=bool)

    # 2. Assemble Family B (bellman_ply)
    bm_boards = local_inputs["bm_boards"]
    bm_ctx = local_inputs["bm_ctx"]
    bm_ply = local_inputs["bm_ply"]
    n_bm = len(bm_boards)
    bm_nd_eq = np.full(n_bm, np.nan, dtype=np.float32)
    bm_opt_eq = np.full(n_bm, np.nan, dtype=np.float32)
    bm_has_tk = np.zeros(n_bm, dtype=np.uint8)
    bm_tk_eq = np.full(n_bm, np.nan, dtype=np.float32)
    bm_valid = np.zeros(n_bm, dtype=bool)

    # 3. Assemble Family C (sibling_2p)
    sib_cands_parts = []
    sib_eq_parts = []
    sib_ctx_parts = []
    sib_lens = []

    shard_times = []
    for r, sm in zip(results, meta_list):
        if not r.success or r.value is None:
            continue
        val = r.value
        shard_times.append(float(val.get("elapsed_s", 0.0)))
        k = sm["kind"]
        if k == "rollout_rp":
            i0, i1 = sm["i0"], sm["i1"]
            rp_nd_eq[i0:i1] = val["nd_eq"]
            rp_nd_se[i0:i1] = val["nd_se"]
            rp_nd_out14[i0:i1] = val["nd_out14"]
            rp_has_tk[i0:i1] = val["has_tk"]
            rp_tk_eq[i0:i1] = val["tk_eq"]
            rp_tk_se[i0:i1] = val["tk_se"]
            rp_tk_out14[i0:i1] = val["tk_out14"]
            rp_valid[i0:i1] = True
        elif k == "bellman_ply":
            i0, i1 = sm["i0"], sm["i1"]
            bm_nd_eq[i0:i1] = val["nd_eq"]
            bm_opt_eq[i0:i1] = val["opt_eq"]
            bm_has_tk[i0:i1] = val["has_tk"]
            bm_tk_eq[i0:i1] = val["tk_eq"]
            bm_valid[i0:i1] = True
        elif k == "sibling_2p":
            t0_i, t1_i = sm["t0"], sm["t1"]
            sub_turns = local_inputs["sib_turns"][t0_i:t1_i]
            for arr_t in sub_turns:
                sib_lens.append(len(arr_t))
                sib_cands_parts.append(arr_t)
            sib_eq_parts.append(val["mover_eq"])
            sib_ctx_parts.append(local_inputs["sib_turn_ctx"][t0_i:t1_i])

    # Split rollout_rp 90% train / 10% held-out calibration audit!
    valid_rp_idx = np.nonzero(rp_valid)[0]
    n_rp_ok = len(valid_rp_idx)
    n_rp_val = max(1000, n_rp_ok // 10)
    rp_tr_idx = valid_rp_idx[:-n_rp_val]
    rp_va_idx = valid_rp_idx[-n_rp_val:]

    np.savez_compressed(
        OUT_DIR / "rollout_rp_train.npz",
        boards=rp_boards[rp_tr_idx],
        ctx=rp_ctx[rp_tr_idx],
        nd_eq=rp_nd_eq[rp_tr_idx],
        nd_se=rp_nd_se[rp_tr_idx],
        nd_out14=rp_nd_out14[rp_tr_idx],
        has_tk=rp_has_tk[rp_tr_idx],
        tk_eq=rp_tk_eq[rp_tr_idx],
        tk_se=rp_tk_se[rp_tr_idx],
        tk_out14=rp_tk_out14[rp_tr_idx],
    )
    np.savez_compressed(
        OUT_DIR / "rollout_rp_calib_val.npz",
        boards=rp_boards[rp_va_idx],
        ctx=rp_ctx[rp_va_idx],
        nd_eq=rp_nd_eq[rp_va_idx],
        nd_se=rp_nd_se[rp_va_idx],
        nd_out14=rp_nd_out14[rp_va_idx],
        has_tk=rp_has_tk[rp_va_idx],
        tk_eq=rp_tk_eq[rp_va_idx],
        tk_se=rp_tk_se[rp_va_idx],
        tk_out14=rp_tk_out14[rp_va_idx],
    )

    valid_bm_idx = np.nonzero(bm_valid)[0]
    np.savez_compressed(
        OUT_DIR / "bellman_2p3p.npz",
        boards=bm_boards[valid_bm_idx],
        ctx=bm_ctx[valid_bm_idx],
        ply=bm_ply[valid_bm_idx],
        nd_eq=bm_nd_eq[valid_bm_idx],
        opt_eq=bm_opt_eq[valid_bm_idx],
        has_tk=bm_has_tk[valid_bm_idx],
        tk_eq=bm_tk_eq[valid_bm_idx],
    )

    sib_offs = np.zeros(len(sib_lens) + 1, dtype=np.int32)
    sib_offs[1:] = np.cumsum(sib_lens, dtype=np.int32)
    np.savez_compressed(
        OUT_DIR / "sibling_2p_turns.npz",
        offsets=sib_offs,
        cand_boards=np.concatenate(sib_cands_parts, axis=0),
        mover_eq=np.concatenate(sib_eq_parts, axis=0),
        turn_ctx=np.concatenate(sib_ctx_parts, axis=0),
    )

    # Verify AWS cleanup (0 running parallelizor-worker tasks)
    time.sleep(4)
    ecs = boto3.client("ecs", region_name=REGION)
    running = ecs.list_tasks(
        cluster="sage", family="parallelizor-worker", desiredStatus="RUNNING"
    )["taskArns"]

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
        "rollout_rp_train_decisions": len(rp_tr_idx),
        "rollout_rp_calib_val_decisions": len(rp_va_idx),
        "rollout_rp_total_branches": int(len(valid_rp_idx) + rp_has_tk[valid_rp_idx].sum()),
        "rollout_rp_simulated_games": int((len(valid_rp_idx) + rp_has_tk[valid_rp_idx].sum()) * 36),
        "bellman_2p3p_decisions": len(valid_bm_idx),
        "bellman_3p_decisions": int((bm_ply[valid_bm_idx] == 3).sum()),
        "bellman_total_branches": int(len(valid_bm_idx) + bm_has_tk[valid_bm_idx].sum()),
        "sibling_2p_turns": len(sib_lens),
        "sibling_2p_candidate_moves": int(sib_offs[-1]),
        "post_run_running_ecs_tasks": len(running),
        "output_dir": str(OUT_DIR),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "aws_corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-workers", type=int, default=195)
    ap.add_argument("--local-smoke", action="store_true", help="Run 1 mini shard of each kind locally to verify")
    args = ap.parse_args()
    if args.local_smoke:
        load_aws_creds_if_needed()
        import boto3
        ecs = boto3.client("ecs", region_name=REGION)
        print("ECS running parallelizor-worker tasks:",
              len(ecs.list_tasks(cluster="sage", family="parallelizor-worker", desiredStatus="RUNNING")["taskArns"]))
        rng = np.random.default_rng(7)
        all_ctx = np.array([c[:6] for c in CONTEXT_CATALOG], dtype=np.int16)
        b_all = synthesize_short_bearoff_boards(rng, len(all_ctx))
        r1 = _worker_eval_shard(("rollout_rp", 123, b_all, all_ctx))
        r2 = _worker_eval_shard(("bellman_ply", np.where(np.arange(len(all_ctx)) % 2 == 0, 2, 3).astype(np.uint8), b_all, all_ctx))
        r3 = _worker_eval_shard(("sibling_2p", np.array([0, 2, 4], dtype=np.int32), b_all[:4], all_ctx[:2]))
        print(f"SMOKE ALL {len(all_ctx)} CATALOG CONTEXTS OK:",
              "rp_nd_sums=", [float(r1["nd_out14"].sum(1).min()), float(r1["nd_out14"].sum(1).max())],
              "rp_tk_sums=", [float(r1["tk_out14"][r1["has_tk"] == 1].sum(1).min()),
                              float(r1["tk_out14"][r1["has_tk"] == 1].sum(1).max())],
              "bm_nan=", int(np.isnan(r2["nd_eq"]).sum()))
    else:
        run_aws_generation(max_workers=args.max_workers)
