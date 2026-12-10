#!/usr/bin/env python3
"""Phase 3 Targeted 2T Common-Random-Number (CRN) Sibling-Turn Calibration for Stage 12's
Dedicated Backgame Specialist (`HNF2` Block 1):

1. Loads the winning Phase-2 `SharedMultiHeadHybridFunnelNet` checkpoint (`.pt` + `.hnfl`) from
   `train_stage12_backgame_specialist.py` (Block 0 `std13` stays 100% frozen & verbatim!).
2. Mines ~6,400 hard zero-leakage multi-move turns across all complex backgame regimes:
     - ~1,600 Snake turns (`root_pinned` [18], including prime-stepping vs holding vs breaking!)
     - ~1,350 Massive backgame turns (7+ checkers back / triple-anchor timing & release dilemmas)
     - ~950 Containment & `bg_p3` turns (escaper/container prime & blot-hitting dilemmas)
     - ~2,500 Classic Backgame turns balanced across all 10 anchor pairs (`21..54`)!
   Prioritizes turns where `stage11r3`, `Phase-2 HNF2`, and `2-ply expectimax` disagree on `#1`
   or have razor-thin Top-3 margins (`< 0.045` eq), strictly checking BOTH orientations of the
   pre-roll board AND every legal candidate move against `forbidden_v` (`0` benchmark leaks!).
3. Evaluates Top-3 finalists per turn (~19,000 boards) with 32-thread C++ `2T-54` Common-Random-Number
   rollouts (`truncation_depth=7, decision_ply=2, truncation_ply=2, late_ply=1` + exact `BearoffDB`,
   using the strong Phase-2 `HNF2` model as the trial player!) and evaluates all remaining legal
   foil moves (`Move 4..K`) with C++ `2-ply expectimax`, caching the corpus to
   `d:\\BGBotData\\stage12_bg_crn_corpus`!
4. Jointly calibrates `backgame_net_` with:
     - Shift-invariant Plackett-Luce Expected-PR + close-rival pairwise differential Huber/hinge loss
       on BOTH `1-ply` parent-head routing (including cross-boundary pure-race exits against
       `sl_s12_purerace.hnfl`!) AND `2-ply` canonical-head routing (honoring `Snake [18]` root-pinning!),
     - Full-completion `5,184/10,368`-path Sage rollout cardinal anchor (`BackgammonLoss`),
     - Frozen `skip.fc.bias` + L2 proximal trust region toward Phase-2 weights so cube ND/DT/DP &
       gammon calibration remain 100% locked to full-game rollouts!
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
MODELS_OUT = EXP_DIR / "models"
BG_CRN_DIR = Path(r"d:\BGBotData\stage12_bg_crn_corpus")

for p in (EXP_DIR, EXP_DIR / "build", BGSAGE_ROOT / "build", BGSAGE_ROOT / "python", BGSAGE_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

if sys.platform == "win32":
    cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64"
    if os.path.isdir(cuda_bin):
        os.add_dll_directory(cuda_bin)
    if (BGSAGE_ROOT / "build").is_dir():
        os.add_dll_directory(str(BGSAGE_ROOT / "build"))

import bgbot_cpp as native
import nn_arch_micro
from bgsage.weights import WeightConfig, WeightConfigPair
from evaluate_full_suite import load_money_entries
from models_torch import BackgammonLoss, probs5_equity, probs5_to_outcomes6
from rrnn_export import SharedMultiHeadHybridFunnelNet, export_hnf2
from run_stage_a_shootout import equity_np
from train_stage12_backgame_specialist import (
    ALL_13,
    PILE_CONTAIN_CORE,
    PILE_DEEP_TRAIN,
    PILE_DOUBLE_TRAIN,
    PILE_MASSIVE_CORE,
    PILE_MIDDLE_TRAIN,
    PILE_P3_EXIT,
    PILE_PASKO_GATED,
    PILE_SNAKE_CORE,
    build_joint_routing_and_weights,
    build_strict_backgame_and_general_forbidden_void26,
    evaluate_full_backgame_and_money,
    flip_boards_np,
    load_all_backgame_benchmarks,
    load_backgame_specialist_corpus,
    print_summary_row,
    sanitize_probs5_np,
)
from train_stage_b_full import DEVICE, boards_to_void26, find_data_file

MAX_PACK_MOVES = 12


def logits6_to_equity(logits6: torch.Tensor) -> torch.Tensor:
    p = F.softmax(logits6, dim=-1)
    return 3.0 * p[:, 0] + 2.0 * p[:, 1] + p[:, 2] - p[:, 3] - 2.0 * p[:, 4] - 3.0 * p[:, 5]


def mine_or_load_hard_backgame_crn_corpus(
    corpus: dict[str, np.ndarray],
    forbidden_v: np.ndarray,
    race_hnfl: Path,
    p2_hnf2: Path,
    n_heads: int,
    n_trials: int = 54,
    force_rebuild: bool = False,
) -> dict[str, np.ndarray]:
    BG_CRN_DIR.mkdir(parents=True, exist_ok=True)
    manifest_p = BG_CRN_DIR / f"bg_crn_h{n_heads}_t{n_trials}_manifest.json"
    prefix = f"bg_crn_h{n_heads}_t{n_trials}"

    if manifest_p.is_file() and not force_rebuild:
        meta = json.loads(manifest_p.read_text(encoding="utf-8"))
        print(
            f"  [Cache Hit] Loaded {meta['n_finalists']:,d} cached 2T-{meta['n_trials']} CRN backgame boards "
            f"across {meta['n_turns']:,d} hard turns (median SE={meta['median_se']:.4f})!",
            flush=True,
        )
        return {
            "cand_boards": np.load(BG_CRN_DIR / f"{prefix}_cand_boards.npy"),
            "turn_offsets": np.load(BG_CRN_DIR / f"{prefix}_turn_offsets.npy"),
            "parent_c_heads": np.load(BG_CRN_DIR / f"{prefix}_parent_c_heads.npy"),
            "cand_c_heads": np.load(BG_CRN_DIR / f"{prefix}_cand_c_heads.npy"),
            "cand_is_race": np.load(BG_CRN_DIR / f"{prefix}_cand_is_race.npy"),
            "cand_fixed_eq": np.load(BG_CRN_DIR / f"{prefix}_cand_fixed_eq.npy"),
            "cand_2p_probs": np.load(BG_CRN_DIR / f"{prefix}_cand_2p_probs.npy"),
            "fin_indices": np.load(BG_CRN_DIR / f"{prefix}_fin_indices.npy"),
            "fin_offsets": np.load(BG_CRN_DIR / f"{prefix}_fin_offsets.npy"),
            "fin_crn_probs": np.load(BG_CRN_DIR / f"{prefix}_fin_crn_probs.npy"),
            "fin_crn_se": np.load(BG_CRN_DIR / f"{prefix}_fin_crn_se.npy"),
        }

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261231)
    boards_all = corpus["boards"]
    piles_all = corpus["pile_mask"]

    # Sample ~24,000 pre-roll candidate turns across all backgame families, then filter to the ~6,400 hardest!
    # Target quotas per family:
    #   Snake (18): 1,600 | Massive (19): 1,350 | Containment (17): 650 | bg_p3 (16): 300 | Classic (21..54): 2,500
    raw_pre_list: list[np.ndarray] = []
    for mask_bits, n_draw in [
        (PILE_SNAKE_CORE, 3600),
        (PILE_MASSIVE_CORE, 3100),
        (PILE_CONTAIN_CORE, 1900),
        (PILE_P3_EXIT | PILE_PASKO_GATED, 1500),
        (PILE_DEEP_TRAIN, 2400),
        (PILE_MIDDLE_TRAIN, 3100),
        (PILE_DOUBLE_TRAIN, 2200),
    ]:
        pool = np.flatnonzero((piles_all & mask_bits) != 0)
        if len(pool) == 0:
            continue
        take = min(n_draw, len(pool))
        sel = rng.choice(pool, size=take, replace=False)
        raw_pre_list.append(flip_boards_np(boards_all[sel]))

    pre_pool = np.ascontiguousarray(np.concatenate(raw_pre_list, axis=0))
    # Deduplicate pre-roll boards and verify zero leakage
    v_pre = boards_to_void26(pre_pool).copy()
    _, u_idx = np.unique(v_pre, return_index=True)
    rng.shuffle(u_idx)
    pre_pool = np.ascontiguousarray(pre_pool[u_idx])

    pre_reg6 = nn_arch_micro.classify_regime6_batch(pre_pool)
    pre_c_head = (
        nn_arch_micro.classify_regime27_batch(pre_pool)
        if n_heads == 14
        else nn_arch_micro.classify_regime20_batch(pre_pool)
    )
    valid_pre = (pre_reg6 >= 0) & (pre_c_head >= 13)
    pre_pool = np.ascontiguousarray(pre_pool[valid_pre])
    pre_c_head = pre_c_head[valid_pre]

    # Roll dice and collect legal multi-move turns, then check forbidden_v ONCE vectorized (0.03s vs 20m!)
    d1_arr = rng.integers(1, 7, size=len(pre_pool))
    d2_arr = rng.integers(1, 7, size=len(pre_pool))

    raw_turn_cands: list[np.ndarray] = []
    raw_turn_par: list[int] = []
    raw_offs = [0]
    for i in range(len(pre_pool)):
        ms = native.possible_moves(pre_pool[i].tolist(), int(d1_arr[i]), int(d2_arr[i]))
        if len(ms) < 2:
            continue
        arr = np.array(ms, dtype=np.int8)
        raw_turn_cands.append(arr)
        raw_turn_par.append(int(pre_c_head[i]))
        raw_offs.append(raw_offs[-1] + len(arr))

    all_raw = np.ascontiguousarray(np.concatenate(raw_turn_cands, axis=0))
    vf_all = boards_to_void26(all_raw).copy()
    vr_all = boards_to_void26(np.ascontiguousarray(flip_boards_np(all_raw))).copy()
    n_forb = len(forbidden_v)
    pf = np.minimum(np.searchsorted(forbidden_v, vf_all), n_forb - 1)
    pr = np.minimum(np.searchsorted(forbidden_v, vr_all), n_forb - 1)
    bad_cand = (forbidden_v[pf] == vf_all) | (forbidden_v[pr] == vr_all)

    turn_cands_list: list[np.ndarray] = []
    turn_par_head: list[int] = []
    for t_i, arr in enumerate(raw_turn_cands):
        if not bad_cand[raw_offs[t_i] : raw_offs[t_i + 1]].any():
            turn_cands_list.append(arr)
            turn_par_head.append(raw_turn_par[t_i])
    del all_raw, vf_all, vr_all, bad_cand, raw_turn_cands

    n_cand_turns = len(turn_cands_list)
    offs_all = np.zeros(n_cand_turns + 1, dtype=np.int32)
    for t_i, arr in enumerate(turn_cands_list):
        offs_all[t_i + 1] = offs_all[t_i] + len(arr)
    flat_cands = np.ascontiguousarray(np.concatenate(turn_cands_list, axis=0))
    par_heads_all = np.array(turn_par_head, dtype=np.int16)
    print(
        f"  Generated {n_cand_turns:,d} clean multi-move backgame turns ({len(flat_cands):,d} candidate boards) "
        f"in {time.perf_counter() - t0:.2f}s. Scoring 1P S11R3 + 1P HNF2 + 2P HNF2 to mine hardest turns...",
        flush=True,
    )

    # Score all candidate boards with 1P S11R3, 1P Phase-2 HNF2, and 2P Expectimax Phase-2 HNF2!
    w_s11r3 = WeightConfig.from_model("stage11r3")
    bearoff_fp = find_data_file("bearoff_1sided.db")
    bearoff_str = str(bearoff_fp) if bearoff_fp is not None else ""

    eq_s11 = equity_np(
        sanitize_probs5_np(
            nn_arch_micro.eval_phased_probs_batch(
                flat_cands, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
            ),
            flat_cands,
        )
    )
    eq_1p = equity_np(
        sanitize_probs5_np(
            nn_arch_micro.eval_hybrid_probs_batch(flat_cands, str(race_hnfl), str(p2_hnf2)),
            flat_cands,
        )
    )
    p_2p = sanitize_probs5_np(
        nn_arch_micro.eval_2ply_expectimax_batch(flat_cands, str(race_hnfl), str(p2_hnf2), bearoff_str)[0],
        flat_cands,
    )
    eq_2p = equity_np(p_2p)

    # Score hardness of each turn: huge bonus if 1P HNF2 disagrees with 2P HNF2 or S11R3 on best move,
    # plus bonus for narrow Top-2 / Top-3 2P gap!
    hardness = np.zeros(n_cand_turns, dtype=np.float32)
    for t_i in range(n_cand_turns):
        s, e = int(offs_all[t_i]), int(offs_all[t_i + 1])
        b_1p = int(np.argmax(eq_1p[s:e]))
        b_2p = int(np.argmax(eq_2p[s:e]))
        b_11 = int(np.argmax(eq_s11[s:e]))
        e2_sub = eq_2p[s:e]
        top2 = np.partition(e2_sub, -2)[-2:]
        gap12 = float(top2[1] - top2[0])
        dis_2p = float(e2_sub[b_2p] - e2_sub[b_1p]) if b_1p != b_2p else 0.0
        dis_11 = 0.035 if b_1p != b_11 else 0.0
        hardness[t_i] = 4.0 * dis_2p + dis_11 + float(np.exp(-gap12 / 0.030)) * 0.12

    # Quota selection across specialist heads so every backgame family gets rich CRN calibration!
    if n_heads == 14:
        quotas = {
            18: 1600,  # Snake
            19: 1350,  # Massive
            17: 650,   # Containment
            16: 300,   # bg_p3
            13: 260, 20: 260, 21: 260,               # Deep: 21, 31, 32
            14: 420, 22: 260, 23: 400, 24: 400,      # Middle: extra CRN turns on 41, 51, 52!
            15: 250, 25: 250, 26: 250,               # Double: 43, 53, 54
        }
    else:
        quotas = {
            18: 1600,
            19: 1350,
            17: 650,
            16: 300,
            13: 850,
            14: 850,
            15: 800,
        }

    chosen_turns: list[int] = []
    for c_h, q in quotas.items():
        t_pool = np.flatnonzero(par_heads_all == c_h)
        if len(t_pool) == 0:
            continue
        ord_h = np.argsort(-hardness[t_pool])
        take = min(q, len(t_pool))
        chosen_turns.extend(t_pool[ord_h[:take]].tolist())

    chosen_turns.sort()
    M = len(chosen_turns)
    sub_cands_list: list[np.ndarray] = []
    sub_p2_list: list[np.ndarray] = []
    sub_offs = np.zeros(M + 1, dtype=np.int32)
    sub_par_h = np.zeros(M, dtype=np.int16)

    fin_indices_list: list[int] = []
    fin_offs = np.zeros(M + 1, dtype=np.int32)

    for g, t_i in enumerate(chosen_turns):
        s, e = int(offs_all[t_i]), int(offs_all[t_i + 1])
        m = e - s
        c_arr = flat_cands[s:e]
        p2_arr = p_2p[s:e]
        e1_sub = eq_1p[s:e]
        e2_sub = eq_2p[s:e]
        e11_sub = eq_s11[s:e]

        # Pick Top-3 finalists: always include argmax(2P), argmax(1P HNF2), argmax(1P S11R3), filled by top 2P!
        must: list[int] = []
        for idx_loc in [int(np.argmax(e2_sub)), int(np.argmax(e1_sub)), int(np.argmax(e11_sub))]:
            if idx_loc not in must:
                must.append(idx_loc)
        for idx_loc in np.argsort(-e2_sub):
            if len(must) >= min(3, m):
                break
            if int(idx_loc) not in must:
                must.append(int(idx_loc))
        must = must[: min(3, m)]

        base_idx = int(sub_offs[g])
        sub_cands_list.append(c_arr)
        sub_p2_list.append(p2_arr)
        sub_offs[g + 1] = base_idx + m
        sub_par_h[g] = par_heads_all[t_i]

        for loc in must:
            fin_indices_list.append(base_idx + loc)
        fin_offs[g + 1] = len(fin_indices_list)

    cand_boards = np.ascontiguousarray(np.concatenate(sub_cands_list, axis=0))
    cand_2p_probs = np.ascontiguousarray(np.concatenate(sub_p2_list, axis=0))
    fin_indices = np.array(fin_indices_list, dtype=np.int32)
    fin_boards = np.ascontiguousarray(cand_boards[fin_indices])

    # Precompute fixed 1P equities for PureRace (`reg6 < 0`) OR Standard Contact (`c_head < 13`)
    # because BOTH Block 0 (`std13`) and `sl_s12_purerace.hnfl` stay 100% frozen during calibration!
    cand_reg6 = nn_arch_micro.classify_regime6_batch(cand_boards)
    cand_is_race = cand_reg6 < 0
    cand_c_heads = (
        nn_arch_micro.classify_regime27_batch(cand_boards)
        if n_heads == 14
        else nn_arch_micro.classify_regime20_batch(cand_boards)
    )
    cand_c_heads = np.where(cand_is_race, -1, cand_c_heads).astype(np.int16)
    cand_fixed_eq = equity_np(
        sanitize_probs5_np(
            nn_arch_micro.eval_hybrid_probs_batch(cand_boards, str(race_hnfl), str(p2_hnf2)),
            cand_boards,
        )
    ).astype(np.float32)

    print(
        f"  Running 32-thread C++ 2T-{n_trials} CRN rollouts on {len(fin_boards):,d} finalists "
        f"across {M:,d} hard backgame/snake/massive/containment turns...",
        flush=True,
    )
    t_ro = time.perf_counter()
    fin_crn_probs_raw, fin_crn_se = nn_arch_micro.eval_2t_crn_groups_batch(
        fin_boards,
        fin_offs,
        str(race_hnfl),
        str(p2_hnf2),
        bearoff_str,
        n_trials=n_trials,
        truncation_depth=7,
        decision_ply=2,
        truncation_ply=2,
        late_ply=1,
        late_threshold=1,
        base_seed=20261231,
    )
    fin_crn_probs = sanitize_probs5_np(fin_crn_probs_raw, fin_boards)
    dt_ro = time.perf_counter() - t_ro
    med_se = float(np.median(fin_crn_se))
    print(
        f"  Finished {len(fin_boards):,d} 2T-{n_trials} CRN rollouts in {dt_ro:.1f}s "
        f"({len(fin_boards) / max(1e-6, dt_ro):.1f} boards/s, median SE={med_se:.4f})!",
        flush=True,
    )

    np.save(BG_CRN_DIR / f"{prefix}_cand_boards.npy", cand_boards)
    np.save(BG_CRN_DIR / f"{prefix}_turn_offsets.npy", sub_offs)
    np.save(BG_CRN_DIR / f"{prefix}_parent_c_heads.npy", sub_par_h)
    np.save(BG_CRN_DIR / f"{prefix}_cand_c_heads.npy", cand_c_heads)
    np.save(BG_CRN_DIR / f"{prefix}_cand_is_race.npy", cand_is_race)
    np.save(BG_CRN_DIR / f"{prefix}_cand_fixed_eq.npy", cand_fixed_eq)
    np.save(BG_CRN_DIR / f"{prefix}_cand_2p_probs.npy", cand_2p_probs)
    np.save(BG_CRN_DIR / f"{prefix}_fin_indices.npy", fin_indices)
    np.save(BG_CRN_DIR / f"{prefix}_fin_offsets.npy", fin_offs)
    np.save(BG_CRN_DIR / f"{prefix}_fin_crn_probs.npy", fin_crn_probs)
    np.save(BG_CRN_DIR / f"{prefix}_fin_crn_se.npy", fin_crn_se)

    manifest_p.write_text(
        json.dumps(
            {
                "n_turns": int(M),
                "n_cand_boards": int(len(cand_boards)),
                "n_finalists": int(len(fin_boards)),
                "n_trials": int(n_trials),
                "elapsed_s": round(dt_ro, 2),
                "median_se": round(med_se, 5),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "cand_boards": cand_boards,
        "turn_offsets": sub_offs,
        "parent_c_heads": sub_par_h,
        "cand_c_heads": cand_c_heads,
        "cand_is_race": cand_is_race,
        "cand_fixed_eq": cand_fixed_eq,
        "cand_2p_probs": cand_2p_probs,
        "fin_indices": fin_indices,
        "fin_offsets": fin_offs,
        "fin_crn_probs": fin_crn_probs,
        "fin_crn_se": fin_crn_se,
    }


def pack_backgame_crn_turns_gpu(crn: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    offs = crn["turn_offsets"]
    par_h = crn["parent_c_heads"]
    c_heads = crn["cand_c_heads"]
    is_race = crn["cand_is_race"]
    fixed_eq = crn["cand_fixed_eq"]
    eq_2p = equity_np(crn["cand_2p_probs"]).astype(np.float32)

    fin_idx = crn["fin_indices"]
    fin_offs = crn["fin_offsets"]
    fin_eq = equity_np(crn["fin_crn_probs"]).astype(np.float32)

    M = len(offs) - 1
    cand_mat = np.zeros((M, MAX_PACK_MOVES), dtype=np.int32)
    valid_mat = np.zeros((M, MAX_PACK_MOVES), dtype=np.bool_)
    is2t_mat = np.zeros((M, MAX_PACK_MOVES), dtype=np.bool_)
    true_eq_mat = np.full((M, MAX_PACK_MOVES), -1e9, dtype=np.float32)
    turn_w_arr = np.ones(M, dtype=np.float32)

    for g in range(M):
        s, e = int(offs[g]), int(offs[g + 1])
        fs, fe = int(fin_offs[g]), int(fin_offs[g + 1])
        f_idx = fin_idx[fs:fe]
        f_eq = fin_eq[fs:fe]
        k_fin = len(f_idx)

        cand_mat[g, :k_fin] = f_idx
        valid_mat[g, :k_fin] = True
        is2t_mat[g, :k_fin] = True
        true_eq_mat[g, :k_fin] = f_eq

        # Extra priority on Snake (18), Massive (19), and single-deep Middle (41, 51, 52) turns!
        ph = int(par_h[g])
        if ph == 18:
            turn_w_arr[g] = 1.85
        elif ph in (19, 14, 23, 24):
            turn_w_arr[g] = 1.45

        f_set = set(int(x) for x in f_idx)
        rem = [idx for idx in range(s, e) if idx not in f_set]
        if rem:
            rem_arr = np.array(rem, dtype=np.int32)
            rem_e2 = eq_2p[rem_arr]
            ord_r = np.argsort(-rem_e2)
            cap = MAX_PACK_MOVES - k_fin
            if len(rem_arr) > cap:
                n_hi = max(1, cap - 2)
                n_lo = cap - n_hi
                sel_r = np.concatenate([ord_r[:n_hi], ord_r[-n_lo:]]) if n_lo > 0 else ord_r[:n_hi]
                rem_arr = rem_arr[sel_r]
                rem_e2 = eq_2p[rem_arr]

            shift = float(np.mean(f_eq - eq_2p[f_idx]))
            min_fin = float(np.min(f_eq))
            aligned = np.minimum(rem_e2 + shift, min_fin - 0.012)
            kr = len(rem_arr)
            cand_mat[g, k_fin : k_fin + kr] = rem_arr
            valid_mat[g, k_fin : k_fin + kr] = True
            true_eq_mat[g, k_fin : k_fin + kr] = aligned

    # Precompute 1-ply head & 2-ply head for every slot [M, MAX_PACK_MOVES]:
    #   - At 1-ply checker play (`evaluate_1ply_candidates_with_canonical`):
    #       if `is_race[cand]`: uses fixed PureRace net (`head_1p = -1`)
    #       else: uses `parent_c_head` (`>= 13` -> `local_head = parent_c_head - 13`)!
    #   - At 2-ply+ (`canon` leaf):
    #       if `parent_c_head == 18` (root-pinned Snake!): contact leaves ALSO use `18` (`local_head = 5`)!
    #       elif `c_heads[cand] >= 13`: uses `c_heads[cand] - 13`
    #       else: uses fixed PureRace or Block 0 `std13` (`head_2p = -1`, `fixed_eq`)!
    c_is_race_mat = is_race[cand_mat]
    c_ch_mat = c_heads[cand_mat]
    par_mat = np.broadcast_to(par_h[:, None], cand_mat.shape)

    head1p_loc = np.where((~c_is_race_mat) & (par_mat >= 13), par_mat - 13, -1).astype(np.int64)
    canon_eff = np.where((~c_is_race_mat) & (par_mat == 18), 18, c_ch_mat)
    head2p_loc = np.where((~c_is_race_mat) & (canon_eff >= 13), canon_eff - 13, -1).astype(np.int64)

    return {
        "cand_idx": torch.from_numpy(cand_mat).to(DEVICE),
        "valid": torch.from_numpy(valid_mat).to(DEVICE),
        "is_2t": torch.from_numpy(is2t_mat).to(DEVICE),
        "head1p_loc": torch.from_numpy(head1p_loc).to(DEVICE),
        "head2p_loc": torch.from_numpy(head2p_loc).to(DEVICE),
        "fixed_eq": torch.from_numpy(fixed_eq[cand_mat]).to(DEVICE),
        "true_eq": torch.from_numpy(true_eq_mat).to(DEVICE),
        "turn_w": torch.from_numpy(turn_w_arr).to(DEVICE),
    }


def compute_weighted_crn_regret_loss(
    pred_eq_mat: torch.Tensor,
    true_eq_mat: torch.Tensor,
    valid_mat: torch.Tensor,
    is2t_mat: torch.Tensor,
    turn_w: torch.Tensor,
) -> torch.Tensor:
    """Shift-invariant Expected-PR + Close-Rival Pairwise Differential Huber/Hinge Loss."""
    neg_inf = torch.full_like(pred_eq_mat, -1e9)
    true_masked = torch.where(valid_mat, true_eq_mat, neg_inf)
    best_true, best_idx = true_masked.max(dim=-1, keepdim=True)
    regret = (best_true - true_eq_mat).clamp(min=0.0) * valid_mat.float()

    pred_masked = torch.where(valid_mat, pred_eq_mat, neg_inf)
    p_sharp = F.softmax(pred_masked / 0.015, dim=-1)
    p_broad = F.softmax(pred_masked / 0.050, dim=-1)
    turn_epr = 15.0 * (p_sharp * regret).sum(dim=-1) + 8.0 * (p_broad * regret).sum(dim=-1)
    expected_pr = (turn_epr * turn_w).sum() / turn_w.sum().clamp(min=1.0)

    pred_best = pred_eq_mat.gather(1, best_idx)
    pred_delta = pred_best - pred_eq_mat
    true_delta = regret

    w_pair = (
        turn_w.unsqueeze(1)
        * (1.0 + 3.5 * is2t_mat.float())
        * (1.0 + 3.5 * torch.exp(-true_delta / 0.035))
        * valid_mat.float()
    )
    diff_err = F.smooth_l1_loss(pred_delta, true_delta, reduction="none", beta=0.008)
    margin_target = torch.minimum(0.55 * true_delta, torch.full_like(true_delta, 0.016))
    hinge = F.relu(margin_target - pred_delta) * (1.0 + 16.0 * true_delta)
    pair_loss = 6.5 * ((diff_err + hinge) * w_pair).sum() / w_pair.sum().clamp(min=1.0)
    return expected_pr + pair_loss


def calibrate_specialist_crn(
    model: SharedMultiHeadHybridFunnelNet,
    crn_r28_gpu: torch.Tensor,
    crn_g_gpu: torch.Tensor,
    pack: dict[str, torch.Tensor],
    base_r28_gpu: torch.Tensor,
    base_g_gpu: torch.Tensor,
    base_q6_gpu: torch.Tensor,
    base_eq_gpu: torch.Tensor,
    base_lh_gpu: torch.Tensor,
    base_jw_gpu: torch.Tensor,
    v1_backup: Path,
    race_hnfl: Path,
    suites: dict,
    money_entries: list,
    ref_s11: dict,
    out_best_hnf2: Path,
    epochs: int = 12,
    turn_batch: int = 256,
    lr_heads: float = 1.6e-4,
    lr_stem: float = 2.5e-5,
    prox_l2: float = 1.5e-3,
    classic_only_frozen_stem: bool = False,
    label: str = "",
) -> dict:
    t0 = time.perf_counter()
    model = model.to(DEVICE)
    n_heads = int(model.n_heads)
    card_loss_fn = BackgammonLoss(eq_mse_weight=1.15, eq_l1_weight=0.25)
    classic_locs = {0, 1, 2, 7, 8, 9, 10, 11, 12, 13} if n_heads == 14 else {0, 1, 2}

    # Snapshot Phase-2 parameters for proximal L2 trust region; freeze BatchNorm + skip.fc.bias!
    # When `classic_only_frozen_stem=True`, ALSO freeze the shared backgame stem and the long-horizon
    # full-completion specialists (`bg_p3`, `Containment=3.62`, `Snake=12.41`, `Massive=3.57`) so 7-ply
    # truncated 2T rollouts sharpen ONLY the 2-anchor classic backgame heads without truncation drift!
    init_params: dict[str, torch.Tensor] = {}
    stem_p, head_p = [], []
    for pname, p in model.named_parameters():
        if "bn" in pname or pname.endswith("skip.fc.bias"):
            p.requires_grad_(False)
            continue
        if classic_only_frozen_stem:
            if not pname.startswith("experts."):
                p.requires_grad_(False)
                continue
            exp_idx = int(pname.split(".")[1])
            if exp_idx not in classic_locs:
                p.requires_grad_(False)
                continue
        init_params[pname] = p.detach().clone()
        if pname.startswith("experts."):
            head_p.append(p)
        else:
            stem_p.append(p)

    def set_frozen_bn_train() -> None:
        model.train()
        model.stem_bn.eval()
        for exp in model.experts:
            for m in exp.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()

    def live_h0(rx: torch.Tensor, gx: torch.Tensor) -> torch.Tensor:
        acc = model.stem_bn(model.embed(rx.long()) + model.glob_fc(gx))
        u0, v0 = acc.chunk(2, dim=-1)
        return F.relu(u0) * v0

    def route_local_experts(h0: torch.Tensor, loc_heads: torch.Tensor) -> torch.Tensor:
        out = torch.empty((len(h0), 6), dtype=h0.dtype, device=h0.device)
        for k in range(n_heads):
            pos = torch.nonzero(loc_heads == k, as_tuple=False).squeeze(1)
            if pos.numel() > 0:
                out[pos] = model.experts[k].forward_from_h0(h0[pos])
        return out

    param_groups = [{"params": head_p, "lr": lr_heads, "weight_decay": 2e-5}]
    if stem_p:
        param_groups.append({"params": stem_p, "lr": lr_stem, "weight_decay": 1e-6})
    opt = torch.optim.AdamW(param_groups)
    n_turns = len(pack["cand_idx"])
    steps_ep = max(1, (n_turns + turn_batch - 1) // turn_batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * steps_ep, eta_min=lr_heads * 0.05
    )

    # Evaluate epoch 0 (Phase-2 baseline)
    model.eval()
    export_hnf2(v1_backup, model, out_best_hnf2)
    w_best = WeightConfigPair(
        paths=[str(race_hnfl), str(out_best_hnf2)], hiddens=[64, 160], strategy_type="hybrid_funnel"
    )
    best_res = evaluate_full_backgame_and_money(w_best, suites, money_entries)
    best_score = (
        0.55 * best_res["pooled_all_13"]["pr_ro"]
        + 0.20 * best_res["categories"]["snake"]["pr_ro"]
        + 0.15 * best_res["categories"]["massive backgame"]["pr_ro"]
        + 0.10 * best_res["pooled_classic_10"]["pr_ro"]
    )
    print(f"    [{label} ep 0/{epochs} Pre-CRN]", flush=True)
    print_summary_row(f"{label}_ep0", best_res, ref_s11)

    active_base = torch.nonzero((base_lh_gpu >= 0) & (base_jw_gpu > 0), as_tuple=False).squeeze(1)
    n_base = len(active_base)
    tmp_hnf2 = out_best_hnf2.with_name(out_best_hnf2.stem + "_tmp.hnfl")

    for ep in range(1, epochs + 1):
        set_frozen_bn_train()
        t_perm = torch.randperm(n_turns, device=DEVICE)
        ep_reg = 0.0
        ep_card = 0.0
        nb = 0

        for s in range(0, n_turns, turn_batch):
            ts = t_perm[s : s + turn_batch]
            if len(ts) < 16:
                continue

            c_mat = pack["cand_idx"][ts]
            v_mat = pack["valid"][ts]
            i2t_mat = pack["is_2t"][ts]
            h1_mat = pack["head1p_loc"][ts]
            h2_mat = pack["head2p_loc"][ts]
            feq_mat = pack["fixed_eq"][ts]
            teq_mat = pack["true_eq"][ts]
            tw_vec = pack["turn_w"][ts]

            need_bg = v_mat & ((h1_mat >= 0) | (h2_mat >= 0))
            flat_pos = torch.nonzero(need_bg.reshape(-1), as_tuple=False).squeeze(1)
            if flat_pos.numel() < 16:
                continue

            opt.zero_grad(set_to_none=True)
            flat_cidx = c_mat.reshape(-1)[flat_pos].long()
            h0_sub = live_h0(crn_r28_gpu[flat_cidx], crn_g_gpu[flat_cidx].float())

            # 1-ply parent-routed equities
            pred_1p_mat = feq_mat.clone()
            h1_sub = h1_mat.reshape(-1)[flat_pos]
            m1_act = h1_sub >= 0
            if m1_act.any():
                pos1 = torch.nonzero(m1_act, as_tuple=False).squeeze(1)
                eq1 = logits6_to_equity(route_local_experts(h0_sub[pos1], h1_sub[pos1]))
                pred_1p_mat.reshape(-1)[flat_pos[pos1]] = eq1

            # 2-ply canonical/root-pinned equities
            pred_2p_mat = feq_mat.clone()
            h2_sub = h2_mat.reshape(-1)[flat_pos]
            m2_act = h2_sub >= 0
            if m2_act.any():
                pos2 = torch.nonzero(m2_act, as_tuple=False).squeeze(1)
                eq2 = logits6_to_equity(route_local_experts(h0_sub[pos2], h2_sub[pos2]))
                pred_2p_mat.reshape(-1)[flat_pos[pos2]] = eq2

            l_reg = 0.65 * compute_weighted_crn_regret_loss(
                pred_1p_mat, teq_mat, v_mat, i2t_mat, tw_vec
            ) + 0.35 * compute_weighted_crn_regret_loss(
                pred_2p_mat, teq_mat, v_mat, i2t_mat, tw_vec
            )

            # Full-completion 5,184/10,368-path Sage rollout cardinal anchor
            b_sel = active_base[torch.randint(0, n_base, (6144,), device=DEVICE)]
            h0_base = live_h0(base_r28_gpu[b_sel], base_g_gpu[b_sel].float())
            logits_base = route_local_experts(h0_base, base_lh_gpu[b_sel])
            l_card = card_loss_fn(
                logits_base, base_q6_gpu[b_sel].float(), base_eq_gpu[b_sel], base_jw_gpu[b_sel]
            )

            # Proximal L2 trust region toward Phase-2 weights
            l_prox = torch.tensor(0.0, device=DEVICE)
            for pname, p in model.named_parameters():
                if p.requires_grad and pname in init_params:
                    diff = p - init_params[pname]
                    l_prox = l_prox + (diff * diff).mean()

            loss = 0.70 * l_reg + 1.20 * l_card + prox_l2 * l_prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()

            ep_reg += float(l_reg.detach())
            ep_card += float(l_card.detach())
            nb += 1

        if classic_only_frozen_stem or ep in (2, 4, 6, 8, 10, epochs):
            model.eval()
            export_hnf2(v1_backup, model, tmp_hnf2)
            w_cand = WeightConfigPair(
                paths=[str(race_hnfl), str(tmp_hnf2)], hiddens=[64, 160], strategy_type="hybrid_funnel"
            )
            res = evaluate_full_backgame_and_money(w_cand, suites, money_entries)
            score = (
                0.55 * res["pooled_all_13"]["pr_ro"]
                + 0.20 * res["categories"]["snake"]["pr_ro"]
                + 0.15 * res["categories"]["massive backgame"]["pr_ro"]
                + 0.10 * res["pooled_classic_10"]["pr_ro"]
            )
            tag_ep = f"{label}_ep{ep}"
            if score < best_score and res["money_1ply"]["total_pr"] <= best_res["money_1ply"]["total_pr"] + 0.015:
                best_score = score
                best_res = res
                out_best_hnf2.write_bytes(tmp_hnf2.read_bytes())
                tag_ep += " *BEST*"
            print(
                f"    [{label} ep {ep:2d}/{epochs}] reg={ep_reg/max(1,nb):.4f} card={ep_card/max(1,nb):.4f} "
                f"| elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            print_summary_row(tag_ep, res, ref_s11)
            deltas = [
                f"{c.split()[0]}:{res['categories'][c]['pr_ro']:.2f}({res['categories'][c]['pr_ro'] - ref_s11['categories'][c]['pr_ro']:+.2f})"
                for c in ALL_13
            ]
            print("      Per-cat: " + " | ".join(deltas), flush=True)

    if tmp_hnf2.exists():
        tmp_hnf2.unlink()
    for p in model.parameters():
        p.requires_grad_(True)
    model.eval()
    return best_res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True, help="Winning Phase-2 model tag in models/")
    ap.add_argument("--trials", type=int, default=54)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr-heads", type=float, default=1.6e-4)
    ap.add_argument("--prox-l2", type=float, default=1.5e-3)
    ap.add_argument("--classic-only-frozen-stem", action="store_true")
    ap.add_argument("--rebuild-crn", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    v1_backup = MODELS_OUT / "sl_s12_contact_20h_v1_backup.hnfl"
    pt_path = MODELS_OUT / f"{args.tag}.pt"
    p2_hnf2 = MODELS_OUT / f"{args.tag}.hnfl"
    assert pt_path.is_file() and p2_hnf2.is_file(), f"Missing Phase-2 artifacts for {args.tag}"

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    ng = int(ckpt["n_globals"])
    sp = int(ckpt["stem_pairs"])
    bt = int(ckpt["bottleneck"])
    nb = int(ckpt["n_blocks"])
    nh = int(ckpt["n_heads"])

    model = SharedMultiHeadHybridFunnelNet(
        n_globals=ng, stem_pairs=sp, bottleneck=bt, n_blocks=nb, n_heads=nh
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    print(f"=== Phase 3 Targeted 2T-{args.trials} CRN Calibration for {args.tag} (BG{ng}, {nh}H, B={bt}) ===", flush=True)
    forbidden_v = build_strict_backgame_and_general_forbidden_void26()
    corpus = load_backgame_specialist_corpus(forbidden_v, race_hnfl)
    suites = load_all_backgame_benchmarks()
    money_entries = load_money_entries()

    ref_s11 = evaluate_full_backgame_and_money(WeightConfig.from_model("stage11r3"), suites, money_entries)
    print_summary_row("stage11r3 (Ref)", ref_s11, ref_s11)

    crn = mine_or_load_hard_backgame_crn_corpus(
        corpus, forbidden_v, race_hnfl, p2_hnf2, n_heads=nh, n_trials=args.trials, force_rebuild=args.rebuild_crn
    )
    pack = pack_backgame_crn_turns_gpu(crn)

    # Encode CRN turn candidates + base rollout corpus
    crn_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(crn["cand_boards"])).to(DEVICE)
    crn_g_np = (
        nn_arch_micro.encode_bg112_batch(crn["cand_boards"])
        if ng == 112
        else nn_arch_micro.encode_bg80_batch(crn["cand_boards"])
    )
    crn_g = torch.from_numpy(crn_g_np).half().to(DEVICE)
    del crn_g_np

    base_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(corpus["boards"])).to(DEVICE)
    base_g_np = (
        nn_arch_micro.encode_bg112_batch(corpus["boards"])
        if ng == 112
        else nn_arch_micro.encode_bg80_batch(corpus["boards"])
    )
    base_g = torch.from_numpy(base_g_np).half().to(DEVICE)
    del base_g_np

    p_t = torch.from_numpy(corpus["probs"]).to(DEVICE)
    base_q6 = probs5_to_outcomes6(p_t).half()
    base_eq = probs5_equity(p_t)
    del p_t

    lh_np, _, jw_np = build_joint_routing_and_weights(
        corpus["reg20"], corpus["reg27"], corpus["pair27"], corpus["pair20"], corpus["pile_mask"], nh
    )
    base_lh = torch.from_numpy(lh_np).to(DEVICE)
    base_jw = torch.from_numpy(jw_np).to(DEVICE)

    out_cal = MODELS_OUT / f"{args.tag}_cal2t.hnfl"
    best_res = calibrate_specialist_crn(
        model=model,
        crn_r28_gpu=crn_r28,
        crn_g_gpu=crn_g,
        pack=pack,
        base_r28_gpu=base_r28,
        base_g_gpu=base_g,
        base_q6_gpu=base_q6,
        base_eq_gpu=base_eq,
        base_lh_gpu=base_lh,
        base_jw_gpu=base_jw,
        v1_backup=v1_backup,
        race_hnfl=race_hnfl,
        suites=suites,
        money_entries=money_entries,
        ref_s11=ref_s11,
        out_best_hnf2=out_cal,
        epochs=args.epochs,
        lr_heads=args.lr_heads,
        prox_l2=args.prox_l2,
        classic_only_frozen_stem=args.classic_only_frozen_stem,
        label=f"{args.tag}_cal2t",
    )

    out_rep = EXP_DIR / "artifacts" / f"{args.tag}_cal2t_report.json"
    out_rep.write_text(json.dumps({"tag": args.tag, "best_cal2t": best_res, "stage11r3": ref_s11}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved calibrated HNF2 to {out_cal} and report to {out_rep}", flush=True)


if __name__ == "__main__":
    main()
