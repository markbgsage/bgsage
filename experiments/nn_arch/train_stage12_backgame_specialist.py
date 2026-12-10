#!/usr/bin/env python3
"""Stage 12 Dedicated Backgame Specialist Dual-Stem (`HNF2`) Training Pipeline:

Solves all five compounding root causes behind Stage 12 v1's backgame/snake/massive gap
without touching a single floating-point weight of Standard Contact (`Heads 0..12`, 96.9%
of general play):
  1. Preserves Block 0 (`std13`, `EXT56, S=160, B=24, 2b`) 100% verbatim in `.hnfl` (`HNF2`),
     guaranteeing zero speed regression across `1P..3T` and preserving `money_benchmark` strength.
  2. Dedicates 100% of Block 1 (`backgame_net_`'s 808-table + `BG80`/`BG112` tactical stem and
     `B=32/48/64, 2b` heads) exclusively to Backgame / Massive / Containment / Snake (`Heads >= 13`).
  3. Eliminates dataset cannibalization via a multi-membership `pile_mask` + underlying
     `anchor_pair_head27` decoder (recovering the 62% of `bg_deep` and 38% of `bg_middle` rows
     previously stolen by `Massive`, keeping `Massive` on `massive x4 + massive-nbhd x1`,
     keeping `Containment` on `family x4 + exit + general-s11v2 x1`, and keeping `Snake` 100%
     pure on `10,368`-path averaged `broad + s11r2` snake + snake-exit rollouts with zero
     normal-contact blitz dilution!).
  4. Trains Block 1 via a 3-stage curriculum:
       (a) 12-epoch Unified Warm-Start across ~1.85M clean backgame-family + sibling boards,
       (b) 34-epoch End-to-End Joint Multi-Head Stem + Specialist Heads training (including
           exit-boundary routing so the stem learns dedicated channels per family),
       (c) 22-epoch Per-Head Boundary-Aware Recipe Specialization on precomputed `h0`.
  5. Evaluates every candidate on ALL 13 canonical rollout-grade backgame benchmarks (`PR(RO)`),
     `Paskogammon`, `Positions XG gets wrong`, AND `money_benchmark` (`1P` & `2P` PR + wall-clock)!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import gzip
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
MODELS_OUT = EXP_DIR / "models"
DROPBOX_BGSAGE = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage")
MAIN_BG_BENCH = DROPBOX_BGSAGE / "backgame_ref_positions" / "benchmark"
WORKTREE_BG_BENCH = BGSAGE_ROOT / "backgame_ref_positions" / "benchmark"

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
import score_backgame_pr as sp_mod
from benchmark_money import BLUNDER_THRESHOLD, PR_MULTIPLIER, SageBot
from bgsage import BgBotAnalyzer
from bgsage.weights import WeightConfig, WeightConfigPair
from evaluate_full_suite import load_money_entries, score_money_in_memory
from models_torch import BackgammonLoss, probs5_equity, probs5_to_outcomes6
from rrnn_export import (
    FunnelExpertBranch,
    HybridNNUEFunnelNet,
    SharedMultiHeadHybridFunnelNet,
    export_hnf2,
)
from run_stage_a_shootout import clamp_probs_to_boards_np
from train_stage_b_full import DEVICE, boards_to_void26, find_data_file

# Pile membership bitmask flags (non-cannibalizing multi-tag preservation)
PILE_SNAKE_CORE = 1 << 0
PILE_SNAKE_EXIT = 1 << 1
PILE_SNAKE_CONT_EXIT = 1 << 2
PILE_CONTAIN_CORE = 1 << 3
PILE_CONTAIN_EXIT = 1 << 4
PILE_CONTAIN_GEN = 1 << 5
PILE_MASSIVE_CORE = 1 << 6
PILE_MASSIVE_EXIT = 1 << 7
PILE_MASSIVE_NBHD = 1 << 8
PILE_DEEP_TRAIN = 1 << 9
PILE_DEEP_EXIT = 1 << 10
PILE_MIDDLE_TRAIN = 1 << 11
PILE_MIDDLE_EXIT = 1 << 12
PILE_DOUBLE_TRAIN = 1 << 13
PILE_DOUBLE_EXIT = 1 << 14
PILE_P3_EXIT = 1 << 15
PILE_PASKO_GATED = 1 << 16
PILE_PASKO_EXTRA = 1 << 17
PILE_SIBLING_EXP = 1 << 18

CLASSIC_10 = [
    "21 backgame", "31 backgame", "32 backgame",
    "41 backgame", "42 backgame", "51 backgame", "52 backgame",
    "43 backgame", "53 backgame", "54 backgame",
]
FAMILIES_3 = ["containment", "massive backgame", "snake"]
ALL_13 = CLASSIC_10 + FAMILIES_3

HEAD14_NAMES = [
    "00(13):21_bg",     "01(14):41_bg",     "02(15):43_bg",     "03(16):bg_p3",
    "04(17):contain",   "05(18):snake",     "06(19):massive",   "07(20):31_bg",
    "08(21):32_bg",     "09(22):42_bg",     "10(23):51_bg",     "11(24):52_bg",
    "12(25):53_bg",     "13(26):54_bg",
]
HEAD7_NAMES = [
    "00(13):bg_deep",   "01(14):bg_middle", "02(15):bg_double", "03(16):bg_p3",
    "04(17):contain",   "05(18):snake",     "06(19):massive",
]


def flip_boards_np(b: np.ndarray) -> np.ndarray:
    fl = np.empty_like(b)
    fl[:, 0] = b[:, 25]
    fl[:, 25] = b[:, 0]
    fl[:, 1:25] = -b[:, 24:0:-1]
    return fl


def sanitize_probs5_np(p: np.ndarray, boards: np.ndarray) -> np.ndarray:
    out = np.clip(p.astype(np.float32, copy=True), 0.0, 1.0)
    out = clamp_probs_to_boards_np(out, boards)
    out[:, 1] = np.minimum(out[:, 1], out[:, 0])
    out[:, 2] = np.minimum(out[:, 2], out[:, 1])
    out[:, 3] = np.minimum(out[:, 3], 1.0 - out[:, 0])
    out[:, 4] = np.minimum(out[:, 4], out[:, 3])
    return np.clip(out, 0.0, 1.0)


def build_strict_backgame_and_general_forbidden_void26() -> np.ndarray:
    """Exclude {b, flip(b)} of EVERY pre-move board AND EVERY candidate move board across:
      - ALL .jsonl files in worktree + Dropbox backgame_ref_positions/benchmark/ (all 13 canonical
        rollouts, s11v2 twins, snake r2b, snake broad, s11play, Positions XG gets wrong, etc.)
      - money_benchmark, pasko_money_benchmark, match_benchmark (pre-move + all candidate moves)
      - All *-benchmark*-rollout binary datasets
      - Held-out cube-vig rollout test positions
    """
    t0 = time.perf_counter()
    chunks: list[np.ndarray] = []
    n_sources = 0

    def add_board_list(blist: list[list[int]]) -> None:
        nonlocal n_sources
        if not blist:
            return
        arr = np.array(blist, dtype=np.int8)
        chunks.append(arr)
        chunks.append(flip_boards_np(arr))
        n_sources += 1

    # 1. All .jsonl files in both backgame benchmark folders (excluding .batches.jsonl metadata)
    for bdir in (WORKTREE_BG_BENCH, MAIN_BG_BENCH):
        if not bdir.is_dir():
            continue
        for jf in sorted(bdir.glob("*.jsonl")):
            if jf.name.endswith(".batches.jsonl"):
                continue
            blist: list[list[int]] = []
            with jf.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if "board" in row and len(row["board"]) == 26:
                        blist.append(row["board"])
                    for mv in row.get("moves", ()):
                        if "board" in mv and len(mv["board"]) == 26:
                            blist.append(mv["board"])
            add_board_list(blist)

    # 2. money_benchmark, pasko_money_benchmark, match_benchmark (pre-move + candidate moves)
    for rel in (
        Path("money_benchmark") / "benchmark.json.gz",
        Path("pasko_money_benchmark") / "benchmark.json.gz",
        Path("match_benchmark") / "5pt" / "benchmark.json.gz",
    ):
        for root in (BGSAGE_ROOT / "data", DROPBOX_BGSAGE / "data"):
            gz = root / rel
            if gz.is_file():
                with gzip.open(gz, "rt", encoding="utf-8") as f:
                    doc = json.load(f)
                blist = []
                decisions = doc.get("decisions", [])
                if not decisions and "games" in doc:
                    for gm in doc["games"]:
                        decisions.extend(gm.get("decisions", []))
                for d in decisions:
                    if "board" in d and len(d["board"]) == 26:
                        blist.append(d["board"])
                    for mv in d.get("moves", ()):
                        if "board" in mv and len(mv["board"]) == 26:
                            blist.append(mv["board"])
                add_board_list(blist)
                break

    # 3. All *-benchmark*-rollout binary sets in worktree + Dropbox data
    seen_rollout: set[str] = set()
    for root in (BGSAGE_ROOT / "data", DROPBOX_BGSAGE / "data"):
        if not root.is_dir():
            continue
        for bf in sorted(root.glob("*benchmark*rollout*")):
            if not bf.is_file() or bf.name in seen_rollout or bf.name.endswith(".s8"):
                continue
            seen_rollout.add(bf.name)
            b, _ = nn_arch_micro.load_rollout_train_fast(str(bf))
            chunks.append(b)
            chunks.append(flip_boards_np(b))
            n_sources += 1

    # 4. Cube-vig held-out rollout test draw
    cv_test = BGSAGE_ROOT / "experiments" / "cube_vig" / "artifacts" / "cube_vig_population_bounded_refresh" / "test" / "draw.jsonl.gz"
    if cv_test.is_file():
        with gzip.open(cv_test, "rt", encoding="utf-8-sig") as f:
            blist = [json.loads(line)["board"] for line in f if line.strip()]
        add_board_list(blist)

    all_b = np.ascontiguousarray(np.concatenate(chunks, axis=0))
    uniq_v = np.unique(boards_to_void26(all_b))
    print(
        f"Built strict zero-leakage index: {len(uniq_v):,d} forbidden board orientations "
        f"across {n_sources} benchmark files in {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )
    return uniq_v


def compute_underlying_anchor_pair_head27(boards: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized O(N) computation of each board's underlying 2+ anchor backgame head:
      - `pair_h27`: int8 in {13, 20, 21, 14, 22, 23, 24, 15, 25, 26} (or -1 if not a 2+ anchor holder behind in pips)
      - `pair_h20`: int8 in {13 (deep), 14 (middle), 15 (double)} (or -1)
    Even when `massive_category` (`19`) overrides `reg27`, `pair_h27` preserves the exact
    underlying anchor pair (`21..54`) so massive deep/middle/double rows are never cannibalized!
    """
    n = len(boards)
    b = boards.astype(np.int16)
    idx = np.arange(1, 25, dtype=np.int16)
    p_pos = np.maximum(b[:, 1:25], 0)
    o_pos = np.maximum(-b[:, 1:25], 0)
    p_pips = b[:, 25] * 25 + (p_pos * idx[None, :]).sum(axis=1)
    o_pips = b[:, 0] * 25 + (o_pos * (25 - idx)[None, :]).sum(axis=1)

    # Holder is whichever side has >= 2 anchors in opponent's home AND trails in pips
    # Player anchors in opp home: points 24..19 -> depths d=1..6 (pt = 25 - d)
    p_anc = np.stack([b[:, 25 - d] >= 2 for d in range(1, 7)], axis=1)  # [N, 6] for d=1..6
    o_anc = np.stack([b[:, d] <= -2 for d in range(1, 7)], axis=1)      # [N, 6] for d=1..6
    p_cnt = p_anc.sum(axis=1)
    o_cnt = o_anc.sum(axis=1)

    p_hold = (p_cnt >= 2) & (p_pips > o_pips)
    o_hold = (~p_hold) & (o_cnt >= 2) & (o_pips > p_pips)
    anc = np.where(p_hold[:, None], p_anc, np.where(o_hold[:, None], o_anc, False))
    cnt = anc.sum(axis=1)
    valid = cnt >= 2

    # Build 6-bit mask (bit 0..5 -> depth 1..6) -> lookup table of size 64
    lut27 = np.full(64, -1, dtype=np.int8)
    lut20 = np.full(64, -1, dtype=np.int8)
    for mask6 in range(64):
        ds = [d + 1 for d in range(6) if (mask6 & (1 << d))]
        if len(ds) < 2:
            continue
        d1, d2 = ds[0], ds[1]
        if d1 == 1 and d2 == 2:
            h27 = 13
        elif d1 == 1 and d2 == 3:
            h27 = 20
        elif d1 == 2 and d2 == 3:
            h27 = 21
        elif d1 == 1 and d2 == 4:
            h27 = 14
        elif d1 == 2 and d2 == 4:
            h27 = 22
        elif d1 == 1 and d2 in (5, 6):
            h27 = 23
        elif d1 == 2 and d2 in (5, 6):
            h27 = 24
        elif d1 == 3 and d2 in (4, 6):
            h27 = 15
        elif d1 == 3 and d2 == 5:
            h27 = 25
        else:
            h27 = 26
        lut27[mask6] = h27

        deep_c = sum(1 for d in ds if d <= 3)
        if deep_c >= 2:
            lut20[mask6] = 13
        elif len(ds) == 2 and ds[0] >= 3:
            lut20[mask6] = 15
        else:
            lut20[mask6] = 14

    weights6 = (1 << np.arange(6, dtype=np.int32))[None, :]
    m6 = (anc.astype(np.int32) * weights6).sum(axis=1)
    pair_h27 = np.where(valid, lut27[m6], np.int8(-1)).astype(np.int8)
    pair_h20 = np.where(valid, lut20[m6], np.int8(-1)).astype(np.int8)
    return pair_h27, pair_h20


def load_averaged_pair(primary_name: str, secondary_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load `primary_name`, and for any board also present in `secondary_name` (e.g. two independent
    5,184-path S11R2 rollouts of the 22k snake + 25.9k snake-exit boards), average their rollout
    targets into a variance-reduced 10,368-path target!
    """
    fp1 = find_data_file(primary_name)
    assert fp1 is not None, f"Missing {primary_name}"
    b1, p1 = nn_arch_micro.load_rollout_train_fast(str(fp1))
    p1 = sanitize_probs5_np(p1, b1)

    fp2 = find_data_file(secondary_name)
    if fp2 is None:
        return b1, p1
    b2, p2 = nn_arch_micro.load_rollout_train_fast(str(fp2))
    p2 = sanitize_probs5_np(p2, b2)

    v1 = boards_to_void26(b1)
    v2 = boards_to_void26(b2)
    order2 = np.argsort(v2)
    v2_sorted = v2[order2]
    pos = np.searchsorted(v2_sorted, v1)
    pos_clamped = np.minimum(pos, len(v2_sorted) - 1)
    matched = v2_sorted[pos_clamped] == v1
    if matched.any():
        idx2 = order2[pos_clamped[matched]]
        p1[matched] = 0.5 * (p1[matched] + p2[idx2])
    # Append any rows in b2 not in b1
    extra = ~np.isin(v2, v1)
    if extra.any():
        b1 = np.concatenate([b1, b2[extra]], axis=0)
        p1 = np.concatenate([p1, p2[extra]], axis=0)
    return b1, p1


def generate_backgame_sibling_exploration(
    seed_boards: np.ndarray,
    seed_piles: np.ndarray,
    forbidden_v: np.ndarray,
    existing_v_sorted: np.ndarray,
    race_hnfl: Path,
    seed: int = 20261230,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate ~260k zero-leakage off-policy legal sibling candidate moves specifically from
    Snake, Massive, Containment, and Classic Backgame pre-roll positions, labeled by our 3-way
    orthogonal super-teacher (`0.40 * S11R3 + 0.35 * cont_v2_strong_20h_b64 + 0.25 * s12_prox2t_s256_b48`),
    and tagged with `PILE_SIBLING_EXP` + parent exit pile affinity!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Sample balanced pre-roll seeds across Snake, Massive, Containment, and Classic Backgames
    groups = [
        (PILE_SNAKE_CORE, 7000, PILE_SNAKE_EXIT),
        (PILE_MASSIVE_CORE, 7000, PILE_MASSIVE_EXIT),
        (PILE_CONTAIN_CORE, 6000, PILE_CONTAIN_EXIT),
        (PILE_DEEP_TRAIN, 7500, PILE_DEEP_EXIT),
        (PILE_MIDDLE_TRAIN, 7500, PILE_MIDDLE_EXIT),
        (PILE_DOUBLE_TRAIN, 6000, PILE_DOUBLE_EXIT),
    ]
    cand_chunks: list[np.ndarray] = []
    flag_chunks: list[np.ndarray] = []

    for src_flag, n_rolls, sib_exit_flag in groups:
        pool = np.flatnonzero((seed_piles & src_flag) != 0)
        if len(pool) == 0:
            continue
        take = min(n_rolls, len(pool))
        chosen = rng.choice(pool, size=take, replace=False)
        pre_boards = flip_boards_np(seed_boards[chosen])
        d1 = rng.integers(1, 7, size=take)
        d2 = rng.integers(1, 7, size=take)
        local_cands: list[list[int]] = []
        for i in range(take):
            ms = native.possible_moves(pre_boards[i].tolist(), int(d1[i]), int(d2[i]))
            if len(ms) >= 2:
                local_cands.extend(ms)
        if local_cands:
            arr = np.array(local_cands, dtype=np.int8)
            reg6 = nn_arch_micro.classify_regime6_batch(arr)
            arr = arr[reg6 >= 0]
            if len(arr) > 0:
                cand_chunks.append(arr)
                flag_chunks.append(
                    np.full(len(arr), PILE_SIBLING_EXP | sib_exit_flag, dtype=np.uint32)
                )

    raw_b = np.ascontiguousarray(np.concatenate(cand_chunks, axis=0))
    raw_f = np.concatenate(flag_chunks, axis=0)

    # Strict zero-leakage check in BOTH orientations + exclude boards already in pure Sage rollouts!
    v_fwd = boards_to_void26(raw_b).copy()
    v_rev = boards_to_void26(np.ascontiguousarray(flip_boards_np(raw_b))).copy()
    clean = (~np.isin(v_fwd, forbidden_v)) & (~np.isin(v_rev, forbidden_v))
    pos_ex = np.searchsorted(existing_v_sorted, v_fwd)
    pos_ex_c = np.minimum(pos_ex, len(existing_v_sorted) - 1)
    not_in_sage = existing_v_sorted[pos_ex_c] != v_fwd
    keep = clean & not_in_sage
    raw_b = np.ascontiguousarray(raw_b[keep])
    raw_f = raw_f[keep]

    # Deduplicate sibling boards while OR-merging their exit flags
    v_sub = boards_to_void26(raw_b).copy()
    order = np.argsort(v_sub)
    v_s = v_sub[order]
    b_s = raw_b[order]
    f_s = raw_f[order]
    diff = np.empty(len(v_s), dtype=bool)
    diff[0] = True
    diff[1:] = v_s[1:] != v_s[:-1]
    starts = np.flatnonzero(diff)
    merged_f = np.bitwise_or.reduceat(f_s, starts)
    sib_b = np.ascontiguousarray(b_s[starts])
    sib_f = merged_f.astype(np.uint32)

    # Label with 3-way orthogonal super-teacher
    w_s11r3 = WeightConfig.from_model("stage11r3")
    t_b64 = MODELS_OUT / "cont_v2_strong_20h_s160_b64_2b.hnfl"
    t_prox = MODELS_OUT / "s12_prox2t_s256_b48_2b.hnfl"
    assert t_b64.exists() and t_prox.exists(), "Missing orthogonal teacher .hnfl files"

    p_s11 = sanitize_probs5_np(
        nn_arch_micro.eval_phased_probs_batch(
            sib_b, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
        ),
        sib_b,
    )
    p_b64 = sanitize_probs5_np(
        nn_arch_micro.eval_hybrid_probs_batch(sib_b, str(race_hnfl), str(t_b64)), sib_b
    )
    p_prox = sanitize_probs5_np(
        nn_arch_micro.eval_hybrid_probs_batch(sib_b, str(race_hnfl), str(t_prox)), sib_b
    )
    sib_p = sanitize_probs5_np(0.40 * p_s11 + 0.35 * p_b64 + 0.25 * p_prox, sib_b)
    print(
        f"  Generated & super-teacher-labeled {len(sib_b):,d} unique zero-leakage backgame/snake "
        f"sibling moves in {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )
    return sib_b, sib_p, sib_f


def load_backgame_specialist_corpus(
    forbidden_v: np.ndarray,
    race_hnfl: Path,
) -> dict[str, np.ndarray]:
    """Load all clean Sage backgame-family + exit + Pasko rollout files, preserving multi-pile
    membership via `pile_mask` (zero cannibalization!) and strict two-orientation zero-leakage!
    """
    t0 = time.perf_counter()
    b_chunks: list[np.ndarray] = []
    p_chunks: list[np.ndarray] = []
    f_chunks: list[np.ndarray] = []
    prio_chunks: list[np.ndarray] = []

    def add_chunk(b_raw: np.ndarray, p_raw: np.ndarray, flag: int, priority: int, tag: str) -> None:
        reg6 = nn_arch_micro.classify_regime6_batch(b_raw)
        m_cont = reg6 >= 0
        b_c, p_c = np.ascontiguousarray(b_raw[m_cont]), p_raw[m_cont]
        if len(b_c) == 0:
            return
        v_f = boards_to_void26(b_c).copy()
        v_r = boards_to_void26(np.ascontiguousarray(flip_boards_np(b_c))).copy()
        keep = (~np.isin(v_f, forbidden_v)) & (~np.isin(v_r, forbidden_v))
        b_k = np.ascontiguousarray(b_c[keep])
        p_k = sanitize_probs5_np(p_c[keep], b_k)
        excl = len(b_c) - len(b_k)
        b_chunks.append(b_k)
        p_chunks.append(p_k)
        f_chunks.append(np.full(len(b_k), flag, dtype=np.uint32))
        prio_chunks.append(np.full(len(b_k), priority, dtype=np.int16))
        print(f"  + {tag:46s}: {len(b_k):8,d} clean rows (excl {excl:,d})", flush=True)

    # 1. 10,368-path averaged S11R2 Snake & Snake-Exit rollouts (priority 0 = highest!)
    b_sn, p_sn = load_averaged_pair("s11-bg-snake-broad-rollout", "s11-bg-snake-s11r2-rollout")
    add_chunk(b_sn, p_sn, PILE_SNAKE_CORE, 0, "snake-broad + snake-s11r2 (avg 10.3k paths)")

    b_sne, p_sne = load_averaged_pair("s11-bg-snake-exit1-broad-rollout", "s11-bg-snake-exit1-s11r2-rollout")
    add_chunk(b_sne, p_sne, PILE_SNAKE_EXIT, 0, "snake-exit1-broad + s11r2 (avg 10.3k paths)")

    # 2. All S11v2 / S11 backgame-family, containment, massive, and Pasko rollout piles
    ordered_specs = [
        ("s11-bg-containment-snakeexit-rollout", PILE_SNAKE_CONT_EXIT, 1),
        ("s11-bg-containment-s11v2-rollout", PILE_CONTAIN_CORE, 1),
        ("s11-bg-containment-pile-s11v2-rollout", PILE_CONTAIN_CORE, 1),
        ("s11-bg-containment-exit-s11v2-rollout", PILE_CONTAIN_EXIT, 1),
        ("s11-bg-containment-general-s11v2-rollout", PILE_CONTAIN_GEN, 2),
        ("s11-bg-massive-s11v2-rollout", PILE_MASSIVE_CORE, 1),
        ("s11-bg-massive-exit-s11v2-rollout", PILE_MASSIVE_EXIT, 1),
        ("s11-bg-massive-nbhd-s11v2-rollout", PILE_MASSIVE_NBHD, 2),
        ("s11-bg-deep-train-s11v2-rollout", PILE_DEEP_TRAIN, 1),
        ("s11-bg-deep-exit-s11v2-rollout", PILE_DEEP_EXIT, 1),
        ("s11-bg-middle-train-s11v2-rollout", PILE_MIDDLE_TRAIN, 1),
        ("s11-bg-middle-exit-s11v2-rollout", PILE_MIDDLE_EXIT, 1),
        ("s11-bg-double-train-s11v2-rollout", PILE_DOUBLE_TRAIN, 1),
        ("s11-bg-double-exit-s11v2-rollout", PILE_DOUBLE_EXIT, 1),
        ("s11-bg-p3-exit-s11v2-rollout", PILE_P3_EXIT, 1),
        ("pasko-gated-player-backgame-train-rollout", PILE_PASKO_GATED, 3),
        ("pasko-gated-opponent-backgame-train-rollout", PILE_PASKO_GATED, 3),
        ("pasko-gated-remainder-backgame-train-rollout", PILE_PASKO_GATED, 3),
        ("pasko-player-backgame-train-rollout", PILE_PASKO_EXTRA, 4),
        ("pasko-opponent-backgame-train-rollout", PILE_PASKO_EXTRA, 4),
        ("pasko-train-rollout", PILE_PASKO_EXTRA, 4),
        ("player-backgame-train-rollout", PILE_PASKO_EXTRA, 4),
        ("opponent-backgame-train-rollout", PILE_PASKO_EXTRA, 4),
    ]
    for fname, flag, prio in ordered_specs:
        fp = find_data_file(fname)
        if fp is None:
            print(f"  [skip missing] {fname}", flush=True)
            continue
        b_i, p_i = nn_arch_micro.load_rollout_train_fast(str(fp))
        add_chunk(b_i, p_i, flag, prio, fname)

    cat_b = np.ascontiguousarray(np.concatenate(b_chunks, axis=0))
    cat_p = np.ascontiguousarray(np.concatenate(p_chunks, axis=0))
    cat_f = np.concatenate(f_chunks, axis=0)
    cat_pr = np.concatenate(prio_chunks, axis=0)

    # Sort by (void26, priority) so first row in each group has highest-priority rollout target,
    # while `bitwise_or.reduceat` preserves EVERY pile membership bit across all files!
    v_all = boards_to_void26(cat_b).copy()
    order = np.lexsort((cat_pr, v_all))
    v_s = v_all[order]
    diff = np.empty(len(v_s), dtype=bool)
    diff[0] = True
    diff[1:] = v_s[1:] != v_s[:-1]
    starts = np.flatnonzero(diff)

    uniq_b = np.ascontiguousarray(cat_b[order[starts]])
    uniq_p = np.ascontiguousarray(cat_p[order[starts]])
    uniq_f = np.bitwise_or.reduceat(cat_f[order], starts).astype(np.uint32)
    uniq_v_sorted = v_s[starts].copy()
    del cat_b, cat_p, cat_f, cat_pr, v_all, order

    # Add targeted off-policy backgame/snake/massive/containment sibling move exploration
    sib_b, sib_p, sib_f = generate_backgame_sibling_exploration(
        uniq_b, uniq_f, forbidden_v, uniq_v_sorted, race_hnfl
    )
    all_b = np.ascontiguousarray(np.concatenate([uniq_b, sib_b], axis=0))
    all_p = np.ascontiguousarray(np.concatenate([uniq_p, sib_p], axis=0))
    all_f = np.ascontiguousarray(np.concatenate([uniq_f, sib_f], axis=0))

    # Ironclad runtime zero-leakage assertion in BOTH orientations!
    leak_fwd = np.isin(boards_to_void26(all_b), forbidden_v).sum()
    leak_rev = np.isin(boards_to_void26(np.ascontiguousarray(flip_boards_np(all_b))), forbidden_v).sum()
    assert leak_fwd == 0 and leak_rev == 0, f"Benchmark leakage detected: fwd={leak_fwd}, rev={leak_rev}"

    reg20 = nn_arch_micro.classify_regime20_batch(all_b)
    reg27 = nn_arch_micro.classify_regime27_batch(all_b)
    pair27, pair20 = compute_underlying_anchor_pair_head27(all_b)

    print(
        f"  => Assembled {len(all_b):,d} zero-leakage specialist boards ({len(uniq_b):,d} pure Sage rollouts + "
        f"{len(sib_b):,d} targeted siblings) in {time.perf_counter() - t0:.2f}s [0 benchmark leaks].",
        flush=True,
    )
    return {
        "boards": all_b,
        "probs": all_p,
        "pile_mask": all_f,
        "reg20": reg20,
        "reg27": reg27,
        "pair27": pair27,
        "pair20": pair20,
    }


def build_joint_routing_and_weights(
    reg20: np.ndarray,
    reg27: np.ndarray,
    pair27: np.ndarray,
    pair20: np.ndarray,
    pile_mask: np.ndarray,
    n_heads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign each board a primary `local_head` (`0..n_heads-1`, or `-1` if pure general ctx)
    and balanced stem/joint weights so Snake, Containment, Massive, bg_p3, and all 10 Classic
    Backgame pairs each receive strong dedicated stem capacity!
    """
    is_sib = (pile_mask & PILE_SIBLING_EXP) != 0
    reg = reg27 if n_heads == 14 else reg20
    pair_h = pair27 if n_heads == 14 else pair20

    # Primary head for in-regime rows (reg >= 13 -> reg - 13)
    lh = np.where(reg >= 13, reg - 13, -1).astype(np.int64)

    # Route out-of-regime exit-pile rows directly to their parent specialist head during joint stem training!
    out_reg = lh < 0
    snake_ex = out_reg & ((pile_mask & (PILE_SNAKE_CORE | PILE_SNAKE_EXIT | PILE_SNAKE_CONT_EXIT)) != 0)
    lh = np.where(snake_ex, 5, lh)  # local_head 5 == contact_head 18 (Snake)

    mass_ex = (lh < 0) & ((pile_mask & PILE_MASSIVE_EXIT) != 0)
    lh = np.where(mass_ex, 6, lh)   # local_head 6 == contact_head 19 (Massive)

    cont_ex = (lh < 0) & ((pile_mask & PILE_CONTAIN_EXIT) != 0)
    lh = np.where(cont_ex, 4, lh)   # local_head 4 == contact_head 17 (Containment)

    p3_ex = (lh < 0) & ((pile_mask & PILE_P3_EXIT) != 0)
    lh = np.where(p3_ex, 3, lh)     # local_head 3 == contact_head 16 (bg_p3)

    # Classic exit piles with identifiable underlying anchor pair (or fallback to 21/41/43)
    has_pair = (lh < 0) & (pair_h >= 13)
    lh = np.where(has_pair, pair_h - 13, lh)
    lh = np.where((lh < 0) & ((pile_mask & PILE_DEEP_EXIT) != 0), 0, lh)
    lh = np.where((lh < 0) & ((pile_mask & PILE_MIDDLE_EXIT) != 0), 1, lh)
    lh = np.where((lh < 0) & ((pile_mask & PILE_DOUBLE_EXIT) != 0), 2, lh)

    # Balanced unified warm-start & joint multi-head weights (upweighting rare & high-leverage families!)
    w_base = np.where(is_sib, 0.42, 1.00).astype(np.float32)
    fam_boost = np.ones(len(reg), dtype=np.float32)
    fam_boost = np.where(lh == 5, 4.20, fam_boost)  # Snake (~110k -> ~460k effective weight!)
    fam_boost = np.where(lh == 6, 1.90, fam_boost)  # Massive
    fam_boost = np.where(lh == 4, 1.65, fam_boost)  # Containment
    fam_boost = np.where(lh == 3, 2.80, fam_boost)  # bg_p3
    if n_heads == 14:
        # Balance the 10 individual anchor-pair heads so rarer pairs (32, 43, 53, 54) get rich stem features
        for h_loc in (0, 1, 2, 7, 8, 9, 10, 11, 12, 13):
            cnt_h = max(1, int(((lh == h_loc) & (~is_sib)).sum()))
            scale_h = float(np.clip((55000.0 / cnt_h) ** 0.45, 1.25, 3.40))
            fam_boost = np.where(lh == h_loc, scale_h, fam_boost)
    else:
        fam_boost = np.where(np.isin(lh, [0, 1, 2]), 1.75, fam_boost)

    # Rows that are still lh < 0 (general Pasko / nbhd normal contact) get light 0.45 warm-start weight
    warm_w = (w_base * np.where(lh >= 0, fam_boost, 0.45)).astype(np.float32)
    joint_w = (w_base * np.where(lh >= 0, fam_boost, 0.0)).astype(np.float32)
    return lh, warm_w, joint_w


def build_head_recipe_indices_and_weights(
    local_head: int,
    n_heads: int,
    reg20: np.ndarray,
    reg27: np.ndarray,
    pair27: np.ndarray,
    pair20: np.ndarray,
    pile_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct the exact non-cannibalized training index & sample weights for one specialist head!"""
    c_head = 13 + local_head
    is_sib = (pile_mask & PILE_SIBLING_EXP) != 0
    sib_mult = np.where(is_sib, 0.35, 1.00).astype(np.float32)
    w = np.zeros(len(reg20), dtype=np.float32)

    if c_head == 18:  # SNAKE (root-pinned [18]: ZERO random normal-contact blitz dilution!)
        m_core = (reg27 == 18) | ((pile_mask & PILE_SNAKE_CORE) != 0)
        m_exit = (~m_core) & ((pile_mask & PILE_SNAKE_EXIT) != 0)
        m_cexit = (~m_core) & (~m_exit) & ((pile_mask & PILE_SNAKE_CONT_EXIT) != 0)
        m_warm = (~m_core) & (~m_exit) & (~m_cexit) & ((pile_mask & PILE_CONTAIN_CORE) != 0) & (~is_sib)
        w = np.where(m_core, 5.50 * sib_mult, w)
        w = np.where(m_exit, 3.80 * sib_mult, w)
        w = np.where(m_cexit, 2.20 * sib_mult, w)
        w = np.where(m_warm, 0.35, w)

    elif c_head == 17:  # CONTAINMENT (S11R2 family x4 + exit + general-s11v2 x1 recipe)
        m_core = ((reg27 == 17) & ((pile_mask & PILE_CONTAIN_GEN) == 0)) | ((pile_mask & PILE_CONTAIN_CORE) != 0)
        m_exit = (~m_core) & ((pile_mask & PILE_CONTAIN_EXIT) != 0)
        m_gen = (~m_core) & (~m_exit) & (((pile_mask & PILE_CONTAIN_GEN) != 0) | (reg27 == 17))
        m_snex = (~m_core) & (~m_exit) & (~m_gen) & ((pile_mask & PILE_SNAKE_CONT_EXIT) != 0)
        w = np.where(m_core, 5.00 * sib_mult, w)
        w = np.where(m_exit, 3.00 * sib_mult, w)
        w = np.where(m_gen, 1.25 * sib_mult, w)
        w = np.where(m_snex, 0.55 * sib_mult, w)

    elif c_head == 19:  # MASSIVE BACKGAME (S11R2 massive x4 + exit + massive-nbhd x1 recipe)
        m_core = (reg27 == 19) | ((pile_mask & PILE_MASSIVE_CORE) != 0)
        m_exit = (~m_core) & ((pile_mask & PILE_MASSIVE_EXIT) != 0)
        m_nbhd = (~m_core) & (~m_exit) & ((pile_mask & PILE_MASSIVE_NBHD) != 0)
        m_pasko = (~m_core) & (~m_exit) & (~m_nbhd) & ((pile_mask & PILE_PASKO_GATED) != 0) & (pair20 >= 13)
        w = np.where(m_core, 5.00 * sib_mult, w)
        w = np.where(m_exit, 3.10 * sib_mult, w)
        w = np.where(m_nbhd, 1.25 * sib_mult, w)
        w = np.where(m_pasko, 0.60, w)

    elif c_head == 16:  # BG_P3 (early containment / 1-anchor or non-standard timing backgame)
        m_core = reg27 == 16
        m_exit = (~m_core) & ((pile_mask & PILE_P3_EXIT) != 0)
        m_bg = (~m_core) & (~m_exit) & (
            ((pile_mask & (PILE_DEEP_TRAIN | PILE_MIDDLE_TRAIN | PILE_DOUBLE_TRAIN | PILE_PASKO_GATED)) != 0)
        )
        w = np.where(m_core, 5.50 * sib_mult, w)
        w = np.where(m_exit, 3.50 * sib_mult, w)
        w = np.where(m_bg, 0.55 * sib_mult, w)

    elif n_heads == 7:
        # 3 Classic Category Heads: 13=DEEP, 14=MIDDLE, 15=DOUBLE (recovering ALL massive-cannibalized rows!)
        cat_train_flag = {13: PILE_DEEP_TRAIN, 14: PILE_MIDDLE_TRAIN, 15: PILE_DOUBLE_TRAIN}[c_head]
        cat_exit_flag = {13: PILE_DEEP_EXIT, 14: PILE_MIDDLE_EXIT, 15: PILE_DOUBLE_EXIT}[c_head]
        m_exact = (reg20 == c_head) | (((pile_mask & cat_train_flag) != 0) & (pair20 == c_head) & (reg20 != 19))
        m_mass_same = (~m_exact) & (pair20 == c_head) & (reg20 == 19)
        m_exit = (~m_exact) & (~m_mass_same) & ((pile_mask & cat_exit_flag) != 0)
        m_other_bg = (~m_exact) & (~m_mass_same) & (~m_exit) & (
            (pair20 >= 13) | ((pile_mask & (PILE_PASKO_GATED | PILE_PASKO_EXTRA)) != 0)
        )
        w = np.where(m_exact, 5.50 * sib_mult, w)
        w = np.where(m_mass_same, 2.40 * sib_mult, w)
        w = np.where(m_exit, 3.20 * sib_mult, w)
        w = np.where(m_other_bg, 0.35 * sib_mult, w)

    else:
        # 10 Dedicated Anchor-Pair Heads (21, 31, 32, 41, 42, 51, 52, 43, 53, 54)!
        if c_head in (13, 20, 21):
            trio_cat, exit_flag = 13, PILE_DEEP_EXIT
        elif c_head in (14, 22, 23, 24):
            trio_cat, exit_flag = 14, PILE_MIDDLE_EXIT
        else:
            trio_cat, exit_flag = 15, PILE_DOUBLE_EXIT

        m_exact = reg27 == c_head
        # Recover exact-anchor-pair massive rows (62% of deep, 38% of middle!)
        m_mass_pair = (~m_exact) & (pair27 == c_head)
        # Same-trio sibling anchor pairs + dedicated category exit pile
        m_trio = (~m_exact) & (~m_mass_pair) & ((pair20 == trio_cat) | (reg20 == trio_cat))
        m_exit = (~m_exact) & (~m_mass_pair) & (~m_trio) & ((pile_mask & exit_flag) != 0)
        m_broad = (~m_exact) & (~m_mass_pair) & (~m_trio) & (~m_exit) & (
            (pair20 >= 13) | ((pile_mask & PILE_PASKO_GATED) != 0)
        )

        w = np.where(m_exact, 6.50 * sib_mult, w)
        w = np.where(m_mass_pair, 2.80 * sib_mult, w)
        w = np.where(m_trio, 1.15 * sib_mult, w)
        w = np.where(m_exit, 2.60 * sib_mult, w)
        w = np.where(m_broad, 0.25 * sib_mult, w)

    idx = np.flatnonzero(w > 0.0)
    return idx.astype(np.int64), w[idx].astype(np.float32)


@torch.no_grad()
def compute_h0_fp16(model: nn.Module, r28_gpu: torch.Tensor, g_gpu: torch.Tensor) -> torch.Tensor:
    model.eval()
    n = len(r28_gpu)
    sp = int(model.stem_pairs)
    h0 = torch.empty((n, sp), dtype=torch.float16, device=DEVICE)
    for s in range(0, n, 32768):
        e = min(n, s + 32768)
        acc = model.embed(r28_gpu[s:e].long()) + model.glob_fc(g_gpu[s:e].float())
        acc = model.stem_bn(acc)
        u0, v0 = acc.chunk(2, dim=-1)
        h0[s:e] = (torch.relu(u0) * v0).half()
    return h0


def train_specialist_3stage(
    n_globals: int,
    stem_pairs: int,
    stem_bt: int,
    head_bt: int,
    n_blocks: int,
    n_heads: int,
    r28_gpu: torch.Tensor,
    g_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    corpus: dict[str, np.ndarray],
    warm_epochs: int = 12,
    joint_epochs: int = 34,
    spec_epochs: int = 22,
    seed: int = 20261230,
    label: str = "",
) -> SharedMultiHeadHybridFunnelNet:
    """3-Stage Dedicated Backgame Specialist Training:
      Stage A (warm_epochs):  Unified warm-start across all clean backgame-family + sibling rows.
      Stage B (joint_epochs): End-to-End Joint Multi-Head Stem + Specialist Heads training so the
                              808-table + BG80/BG112 stem learns dedicated channels per family!
      Stage C (spec_epochs):  Per-head non-cannibalized boundary-aware recipe fine-tuning on `h0`.
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    lh_np, warm_w_np, joint_w_np = build_joint_routing_and_weights(
        corpus["reg20"], corpus["reg27"], corpus["pair27"], corpus["pair20"], corpus["pile_mask"], n_heads
    )

    # --- Stage A: Unified Warm-Start ---
    u_mod = HybridNNUEFunnelNet(
        n_globals=n_globals, stem_pairs=stem_pairs, bottleneck=stem_bt, n_blocks=n_blocks
    ).to(DEVICE)
    warm_w_gpu = torch.from_numpy(warm_w_np).to(DEVICE)
    loss_fn = BackgammonLoss(eq_mse_weight=1.10, eq_l1_weight=0.25)

    n_all = len(r28_gpu)
    bs_warm = 8192
    embed_p, other_p = [], []
    for pname, p in u_mod.named_parameters():
        if "embed" in pname or "bn" in pname or "bias" in pname:
            embed_p.append(p)
        else:
            other_p.append(p)
    opt_w = torch.optim.AdamW(
        [{"params": other_p, "weight_decay": 4e-5}, {"params": embed_p, "weight_decay": 1e-6}],
        lr=3.0e-3,
    )
    sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_w, T_max=warm_epochs * ((n_all + bs_warm - 1) // bs_warm), eta_min=4e-4
    )
    for ep in range(1, warm_epochs + 1):
        u_mod.train()
        perm = torch.randperm(n_all, device=DEVICE)
        for s in range(0, n_all, bs_warm):
            idx = perm[s : s + bs_warm]
            if len(idx) < 128:
                continue
            opt_w.zero_grad(set_to_none=True)
            logits = u_mod(r28_gpu[idx], g_gpu[idx].float())
            loss = loss_fn(logits, q6_gpu[idx].float(), eq_gpu[idx], warm_w_gpu[idx])
            loss.backward()
            opt_w.step()
            sched_w.step()
    u_mod.eval()
    del warm_w_gpu

    # --- Stage B: End-to-End Joint Multi-Head Stem + Specialist Heads ---
    if head_bt == stem_bt:
        multi = SharedMultiHeadHybridFunnelNet.from_unified(u_mod, n_heads=n_heads).to(DEVICE)
    else:
        # Warm-start a target-width unified branch for 8 epochs before cloning into n_heads
        h0_tmp = compute_h0_fp16(u_mod, r28_gpu, g_gpu)
        u_br = FunnelExpertBranch(stem_pairs, bottleneck=head_bt, n_blocks=n_blocks).to(DEVICE)
        opt_b = torch.optim.AdamW(u_br.parameters(), lr=2.8e-3, weight_decay=4e-5)
        jw_tmp = torch.from_numpy(np.maximum(joint_w_np, 0.25)).to(DEVICE)
        for _ in range(8):
            u_br.train()
            perm = torch.randperm(n_all, device=DEVICE)
            for s in range(0, n_all, bs_warm):
                idx = perm[s : s + bs_warm]
                if len(idx) < 128:
                    continue
                opt_b.zero_grad(set_to_none=True)
                loss = loss_fn(u_br.forward_from_h0(h0_tmp[idx].float()), q6_gpu[idx].float(), eq_gpu[idx], jw_tmp[idx])
                loss.backward()
                opt_b.step()
        u_br.eval()
        del h0_tmp, jw_tmp
        multi = SharedMultiHeadHybridFunnelNet(
            n_globals=n_globals, stem_pairs=stem_pairs, bottleneck=head_bt, n_blocks=n_blocks, n_heads=n_heads
        ).to(DEVICE)
        multi.embed.load_state_dict(u_mod.embed.state_dict())
        multi.glob_fc.load_state_dict(u_mod.glob_fc.state_dict())
        multi.stem_bn.load_state_dict(u_mod.stem_bn.state_dict())
        for k in range(n_heads):
            multi.experts[k] = copy.deepcopy(u_br)
    del u_mod

    active_np = np.flatnonzero((lh_np >= 0) & (joint_w_np > 0.0))
    act_idx_gpu = torch.from_numpy(active_np).to(DEVICE)
    act_lh_gpu = torch.from_numpy(lh_np[active_np]).to(DEVICE)
    act_jw_gpu = torch.from_numpy(joint_w_np[active_np]).to(DEVICE)
    n_act = len(act_idx_gpu)

    bs_joint = 8192
    emb_p, oth_p = [], []
    for pname, p in multi.named_parameters():
        if "embed" in pname or "bn" in pname or "bias" in pname:
            emb_p.append(p)
        else:
            oth_p.append(p)
    opt_j = torch.optim.AdamW(
        [{"params": oth_p, "weight_decay": 4e-5}, {"params": emb_p, "weight_decay": 1e-6}],
        lr=2.4e-3,
    )
    steps_j = (n_act + bs_joint - 1) // bs_joint
    sched_j = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_j, T_max=joint_epochs * steps_j, eta_min=6e-5
    )

    for ep in range(1, joint_epochs + 1):
        multi.train()
        perm = torch.randperm(n_act, device=DEVICE)
        ep_loss = 0.0
        nb = 0
        for s in range(0, n_act, bs_joint):
            ps = perm[s : s + bs_joint]
            if len(ps) < 256:
                continue
            ri = act_idx_gpu[ps]
            hi = act_lh_gpu[ps]
            wi = act_jw_gpu[ps]

            opt_j.zero_grad(set_to_none=True)
            acc = multi.stem_bn(multi.embed(r28_gpu[ri].long()) + multi.glob_fc(g_gpu[ri].float()))
            u0, v0 = acc.chunk(2, dim=-1)
            h0_b = torch.relu(u0) * v0

            logits = torch.empty((len(ps), 6), dtype=h0_b.dtype, device=DEVICE)
            for k in range(n_heads):
                m_k = hi == k
                cnt_k = int(m_k.sum().item())
                if cnt_k >= 2:
                    logits[m_k] = multi.experts[k].forward_from_h0(h0_b[m_k])
                elif cnt_k == 1:
                    multi.experts[k].eval()
                    logits[m_k] = multi.experts[k].forward_from_h0(h0_b[m_k])
                    multi.experts[k].train()

            loss = loss_fn(logits, q6_gpu[ri].float(), eq_gpu[ri], wi)
            loss.backward()
            opt_j.step()
            sched_j.step()
            ep_loss += float(loss.detach())
            nb += 1
        if ep in (1, 12, 24, joint_epochs):
            print(
                f"    [{label} Joint-MH] ep {ep:2d}/{joint_epochs} | loss={ep_loss / max(1, nb):.4f} "
                f"| elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    del act_idx_gpu, act_lh_gpu, act_jw_gpu

    # --- Stage C: Per-Head Non-Cannibalized Boundary-Aware Recipe Specialization ---
    multi.eval()
    h0_all = compute_h0_fp16(multi, r28_gpu, g_gpu)
    hnames = HEAD14_NAMES if n_heads == 14 else HEAD7_NAMES

    for k in range(n_heads):
        branch = multi.experts[k]
        sub_idx_np, sub_w_np = build_head_recipe_indices_and_weights(
            k, n_heads, corpus["reg20"], corpus["reg27"], corpus["pair27"], corpus["pair20"], corpus["pile_mask"]
        )
        sub_idx = torch.from_numpy(sub_idx_np).to(DEVICE)
        sub_w = torch.from_numpy(sub_w_np).to(DEVICE)
        n_sub = len(sub_idx)
        bs_h = 2048 if n_sub < 220000 else 4096
        lr_h = 6.5e-4
        opt_h = torch.optim.AdamW(branch.parameters(), lr=lr_h, weight_decay=4e-5)
        steps_h = max(1, (n_sub + bs_h - 1) // bs_h)
        sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_h, T_max=spec_epochs * steps_h, eta_min=lr_h * 0.04
        )

        for _ in range(spec_epochs):
            branch.train()
            perm = torch.randperm(n_sub, device=DEVICE)
            for s in range(0, n_sub, bs_h):
                ps = perm[s : s + bs_h]
                if len(ps) < 32:
                    continue
                ri = sub_idx[ps]
                opt_h.zero_grad(set_to_none=True)
                logits = branch.forward_from_h0(h0_all[ri].float())
                loss = loss_fn(logits, q6_gpu[ri].float(), eq_gpu[ri], sub_w[ps])
                loss.backward()
                opt_h.step()
                sched_h.step()
        branch.eval()
        print(f"      -> Specialized {hnames[k]:16s} on {n_sub:8,d} recipe rows", flush=True)

    del h0_all
    torch.cuda.empty_cache()
    multi.eval()
    print(f"    [{label}] Completed 3-stage training in {time.perf_counter() - t0:.1f}s!", flush=True)
    return multi


# ============================================================================
# Fast 16-Thread Canonical Rollout-Grade Backgame + Pasko + XGWrong Scorer
# ============================================================================

def load_all_backgame_benchmarks() -> dict[str, list[dict]]:
    suites: dict[str, list[dict]] = {}
    for cat in ALL_13:
        p = MAIN_BG_BENCH / f"{cat} rollout.jsonl"
        suites[cat] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    xg_p = MAIN_BG_BENCH / "Positions XG gets wrong rollout.jsonl"
    if xg_p.is_file():
        suites["xg_wrong"] = [json.loads(line) for line in xg_p.read_text(encoding="utf-8").splitlines() if line.strip()]

    for root in (BGSAGE_ROOT / "data", DROPBOX_BGSAGE / "data"):
        pk = root / "pasko_money_benchmark" / "benchmark.json.gz"
        if pk.is_file():
            with gzip.open(pk, "rt", encoding="utf-8") as f:
                doc = json.load(f)
            decs = doc.get("decisions", [])
            if not decs and "games" in doc:
                for gm in doc["games"]:
                    decs.extend(gm.get("decisions", []))
            suites["pasko_money"] = decs
            break
    return suites


def score_rows_16t(weights, rows: list[dict], eval_level: str = "1ply", is_money_schema: bool = False) -> dict:
    tls = threading.local()

    def get_an() -> BgBotAnalyzer:
        an = getattr(tls, "an", None)
        if an is None:
            an = BgBotAnalyzer(weights=weights, eval_level=eval_level, cubeful=True, parallel_threads=0)
            tls.an = an
        return an

    def eval_chunk(chunk: list[dict]) -> tuple[float, int, int, float, int, int]:
        an = get_an()
        chk_err = cube_err = 0.0
        chk_n = cube_n = chk_bl = cube_bl = 0
        for entry in chunk:
            if entry["kind"] == "checker":
                d1, d2 = entry["dice"]
                res = an.checker_play(
                    entry["board"], d1, d2,
                    cube_value=entry["cube_value"],
                    cube_owner=entry["cube_owner"],
                    jacoby=bool(entry.get("jacoby", True)),
                    beaver=bool(entry.get("beaver", True)),
                )
                if not res.moves:
                    continue
                chosen = tuple(res.moves[0].board)
                ref = {tuple(m["board"]): m for m in entry["moves"]}
                picked = ref.get(chosen)
                if picked is None:
                    continue
                if is_money_schema:
                    # In pasko_money_benchmark, rollout-graded moves have eval_level == "Rollout" (or all if unlabelled)
                    ev_lvl = picked.get("eval_level", "Rollout")
                    if ev_lvl != "Rollout":
                        continue
                else:
                    if picked.get("eval_level") != "Rollout":
                        continue
                best_eq = max(m["equity"] for m in entry["moves"]) if is_money_schema else entry["moves"][0]["equity"]
                err = max(0.0, best_eq - picked["equity"])
                chk_n += 1
                chk_err += err
                chk_bl += int(err > BLUNDER_THRESHOLD)
            else:
                if is_money_schema:
                    if entry.get("eval_level", "Rollout") != "Rollout":
                        continue
                    owner = entry["cube_owner"]
                    has_double = owner in ("centered", "player")
                    has_take = has_double
                else:
                    has_double, has_take = sp_mod.cube_subdecisions(entry)
                if not (has_double or has_take):
                    continue
                nd, dt, dp = entry["equity_nd"], entry["equity_dt"], entry["equity_dp"]
                act = an.cube_action(
                    entry["board"],
                    cube_value=entry["cube_value"],
                    cube_owner=entry["cube_owner"],
                    jacoby=bool(entry.get("jacoby", True)),
                    beaver=bool(entry.get("beaver", True)),
                )
                if has_double:
                    if is_money_schema and bool(entry.get("beaver", True)) and entry["cube_owner"] in ("centered", "player"):
                        db = entry.get("equity_db", 2.0 * dt)
                        eff_dt = min(dt, db)
                    else:
                        eff_dt = dt
                    opt = max(nd, min(eff_dt, dp))
                    actual = min(eff_dt, dp) if act.should_double else nd
                    err = max(0.0, opt - actual)
                    cube_n += 1
                    cube_err += err
                    cube_bl += int(err > BLUNDER_THRESHOLD)
                if has_take:
                    if is_money_schema and bool(entry.get("beaver", True)):
                        db = entry.get("equity_db", 2.0 * dt)
                        eff_dt = min(dt, db)
                    else:
                        eff_dt = dt
                    opt = min(eff_dt, dp)
                    actual = eff_dt if act.should_take else dp
                    err = max(0.0, actual - opt)
                    cube_n += 1
                    cube_err += err
                    cube_bl += int(err > BLUNDER_THRESHOLD)
        return chk_err, chk_n, chk_bl, cube_err, cube_n, cube_bl

    n_workers = 16
    step = max(1, (len(rows) + n_workers - 1) // n_workers)
    slices = [rows[i : i + step] for i in range(0, len(rows), step)]
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(eval_chunk, slices))

    ce = sum(p[0] for p in parts)
    cn = sum(p[1] for p in parts)
    cbl = sum(p[2] for p in parts)
    ue = sum(p[3] for p in parts)
    un = sum(p[4] for p in parts)
    ubl = sum(p[5] for p in parts)
    tot_n = cn + un
    return {
        "n_ro": tot_n,
        "pr_ro": round((ce + ue) / tot_n * PR_MULTIPLIER, 3) if tot_n else 0.0,
        "chk_pr_ro": round(ce / cn * PR_MULTIPLIER, 3) if cn else 0.0,
        "cube_pr": round(ue / un * PR_MULTIPLIER, 3) if un else 0.0,
        "blunders": cbl + ubl,
        "_raw": (ce, cn, cbl, ue, un, ubl),
    }


def pool_raw_stats(items: list[dict]) -> dict:
    ce = sum(d["_raw"][0] for d in items)
    cn = sum(d["_raw"][1] for d in items)
    cbl = sum(d["_raw"][2] for d in items)
    ue = sum(d["_raw"][3] for d in items)
    un = sum(d["_raw"][4] for d in items)
    ubl = sum(d["_raw"][5] for d in items)
    tot = cn + un
    return {
        "n_ro": tot,
        "pr_ro": round((ce + ue) / tot * PR_MULTIPLIER, 3) if tot else 0.0,
        "chk_pr_ro": round(ce / cn * PR_MULTIPLIER, 3) if cn else 0.0,
        "cube_pr": round(ue / un * PR_MULTIPLIER, 3) if un else 0.0,
        "blunders": cbl + ubl,
    }


def evaluate_full_backgame_and_money(weights, suites: dict[str, list[dict]], money_entries: list) -> dict:
    t0 = time.perf_counter()
    cat_res = {cat: score_rows_16t(weights, suites[cat], "1ply", False) for cat in ALL_13}
    pooled_classic = pool_raw_stats([cat_res[c] for c in CLASSIC_10])
    pooled_fam3 = pool_raw_stats([cat_res[c] for c in FAMILIES_3])
    pooled_all13 = pool_raw_stats([cat_res[c] for c in ALL_13])

    extra = {}
    if "xg_wrong" in suites:
        extra["xg_wrong"] = score_rows_16t(weights, suites["xg_wrong"], "1ply", False)
    if "pasko_money" in suites:
        bot_pk = SageBot(eval_level="1ply", weights=weights, parallel_threads=1)
        m_pk, _ = score_money_in_memory(bot_pk, suites["pasko_money"], n_threads=16)
        extra["pasko_money_all"] = round(m_pk["total_pr"], 3)

    # Money benchmark 1P & 2P with production branch_net cube vig!
    bot1 = SageBot(eval_level="1ply", weights=weights, parallel_threads=1)
    _ = score_money_in_memory(bot1, money_entries[:128], n_threads=16)
    m1, dt1 = score_money_in_memory(bot1, money_entries, n_threads=16)

    bot2 = SageBot(eval_level="2ply", weights=weights, parallel_threads=1)
    _ = score_money_in_memory(bot2, money_entries[:32], n_threads=16)
    m2, dt2 = score_money_in_memory(bot2, money_entries, n_threads=16)

    clean_cats = {k: {kk: vv for kk, vv in v.items() if kk != "_raw"} for k, v in cat_res.items()}
    if "xg_wrong" in extra:
        extra["xg_wrong"] = {kk: vv for kk, vv in extra["xg_wrong"].items() if kk != "_raw"}

    return {
        "eval_wall_s": round(time.perf_counter() - t0, 2),
        "pooled_all_13": pooled_all13,
        "pooled_classic_10": pooled_classic,
        "pooled_families_3": pooled_fam3,
        "categories": clean_cats,
        "extra": extra,
        "money_1ply": {
            "total_pr": round(m1["total_pr"], 3),
            "checker_pr": round(m1["checker_pr"], 3),
            "cube_pr": round(m1["cube_pr"], 3),
            "blunders": m1["blunders"]["total"],
            "elapsed_16t_s": round(dt1, 3),
            "by_plan": {k: round(v["pr"], 2) for k, v in m1["by_game_plan"].items()},
        },
        "money_2ply": {
            "total_pr": round(m2["total_pr"], 3),
            "checker_pr": round(m2["checker_pr"], 3),
            "cube_pr": round(m2["cube_pr"], 3),
            "blunders": m2["blunders"]["total"],
            "elapsed_16t_s": round(dt2, 3),
        },
    }


def print_summary_row(tag: str, res: dict, ref_s11: dict) -> None:
    p13 = res["pooled_all_13"]["pr_ro"]
    p10 = res["pooled_classic_10"]["pr_ro"]
    ct = res["categories"]["containment"]["pr_ro"]
    ms = res["categories"]["massive backgame"]["pr_ro"]
    sn = res["categories"]["snake"]["pr_ro"]
    xg = res["extra"].get("xg_wrong", {}).get("pr_ro", 0.0)
    pk = res["extra"].get("pasko_money_all", 0.0)
    m1 = res["money_1ply"]
    m2 = res["money_2ply"]
    d13 = p13 - ref_s11["pooled_all_13"]["pr_ro"]
    print(
        f"  [{tag:24s}] All13={p13:5.2f} ({d13:+5.2f} vs S11R3) | Classic10={p10:4.2f} | "
        f"Cont={ct:4.2f} Mass={ms:4.2f} Snake={sn:5.2f} | Pasko={pk:4.2f} XGW={xg:4.2f} | "
        f"Money1P={m1['total_pr']:5.3f} ({m1['elapsed_16t_s']:.2f}s) 2P={m2['total_pr']:5.3f} ({m2['elapsed_16t_s']:.2f}s)",
        flush=True,
    )


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "artifacts").mkdir(parents=True, exist_ok=True)

    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    v1_backup = MODELS_OUT / "sl_s12_contact_20h_v1_backup.hnfl"
    assert race_hnfl.exists() and v1_backup.exists(), "Missing race or v1 backup contact .hnfl"

    print("=== Stage 12 Dedicated Backgame Specialist Dual-Stem (HNF2) Shootout ===", flush=True)
    forbidden_v = build_strict_backgame_and_general_forbidden_void26()
    corpus = load_backgame_specialist_corpus(forbidden_v, race_hnfl)

    suites = load_all_backgame_benchmarks()
    money_entries = load_money_entries()

    print("\n--- Scoring Reference Baselines (stage11r3 & stage12_v1) ---", flush=True)
    w_s11r3 = WeightConfig.from_model("stage11r3")
    w_s12_v1 = WeightConfigPair(
        paths=[str(race_hnfl), str(v1_backup)], hiddens=[64, 160], strategy_type="hybrid_funnel"
    )
    ref_s11 = evaluate_full_backgame_and_money(w_s11r3, suites, money_entries)
    ref_v1 = evaluate_full_backgame_and_money(w_s12_v1, suites, money_entries)
    print_summary_row("stage11r3 (Ref)", ref_s11, ref_s11)
    print_summary_row("stage12_v1 (Before)", ref_v1, ref_s11)

    print("\n--- Encoding RAW28 + BG80 + BG112 on Specialist Corpus ---", flush=True)
    t_enc = time.perf_counter()
    r28_np = nn_arch_micro.encode_raw28_batch(corpus["boards"])
    bg80_np = nn_arch_micro.encode_bg80_batch(corpus["boards"])
    bg112_np = nn_arch_micro.encode_bg112_batch(corpus["boards"])
    print(f"  Encoded {len(r28_np):,d} boards (RAW28 + BG80 + BG112) in {time.perf_counter() - t_enc:.2f}s!", flush=True)

    r28_gpu = torch.from_numpy(r28_np).to(DEVICE)
    p_t = torch.from_numpy(corpus["probs"]).to(DEVICE)
    q6_gpu = probs5_to_outcomes6(p_t).half()
    eq_gpu = probs5_equity(p_t)
    del p_t, r28_np

    # Candidate grid: test BG80 (O(1) ultra-fast globals) & BG112 (21-roll constructive + backgame/snake globals)
    # across 7-head (<= 3.80 MB total!) and 14-head (dedicated head per classic backgame 21..54!)
    candidate_specs = [
        # (tag, n_globals, g_np, stem_pairs, stem_bt, head_bt, n_blocks, n_heads)
        ("hnf2_bg80_7h_s160_b48",   80,  bg80_np,  160, 48, 48, 2,  7),
        ("hnf2_bg80_14h_s160_b32",  80,  bg80_np,  160, 48, 32, 2, 14),
        ("hnf2_bg80_14h_s160_b48",  80,  bg80_np,  160, 48, 48, 2, 14),
        ("hnf2_bg112_7h_s160_b48",  112, bg112_np, 160, 48, 48, 2,  7),
        ("hnf2_bg112_14h_s160_b32", 112, bg112_np, 160, 48, 32, 2, 14),
        ("hnf2_bg112_14h_s160_b48", 112, bg112_np, 160, 48, 48, 2, 14),
        ("hnf2_bg112_14h_s160_b64", 112, bg112_np, 160, 64, 64, 2, 14),
    ]

    report = {
        "n_specialist_corpus": int(len(corpus["boards"])),
        "stage11r3": ref_s11,
        "stage12_v1": ref_v1,
        "candidates": {},
    }

    cur_g_dim = -1
    g_gpu = None
    for tag, ng, g_arr, sp, sbt, hbt, nb, nh in candidate_specs:
        if ng != cur_g_dim:
            del g_gpu
            torch.cuda.empty_cache()
            g_gpu = torch.from_numpy(g_arr).half().to(DEVICE)
            cur_g_dim = ng

        print(f"\n=== Training {tag} (BG{ng}, S={sp}, B={hbt}, {nb}b, {nh} specialist heads) ===", flush=True)
        model = train_specialist_3stage(
            n_globals=ng,
            stem_pairs=sp,
            stem_bt=sbt,
            head_bt=hbt,
            n_blocks=nb,
            n_heads=nh,
            r28_gpu=r28_gpu,
            g_gpu=g_gpu,
            q6_gpu=q6_gpu,
            eq_gpu=eq_gpu,
            corpus=corpus,
            warm_epochs=12,
            joint_epochs=34,
            spec_epochs=22,
            seed=20261230,
            label=tag,
        )

        # Save PyTorch checkpoint for Phase-3 2T-72 CRN calibration + export HNF2 .hnfl
        pt_path = MODELS_OUT / f"{tag}.pt"
        torch.save(
            {
                "n_globals": ng,
                "stem_pairs": sp,
                "bottleneck": hbt,
                "n_blocks": nb,
                "n_heads": nh,
                "state_dict": model.cpu().state_dict(),
            },
            pt_path,
        )
        hnf2_path = export_hnf2(v1_backup, model, MODELS_OUT / f"{tag}.hnfl")
        total_mb = (race_hnfl.stat().st_size + hnf2_path.stat().st_size) / (1024.0 * 1024.0)

        w_cand = WeightConfigPair(
            paths=[str(race_hnfl), str(hnf2_path)], hiddens=[64, 160], strategy_type="hybrid_funnel"
        )
        res = evaluate_full_backgame_and_money(w_cand, suites, money_entries)
        res["hnf2_bytes"] = int(hnf2_path.stat().st_size)
        res["total_stage12_bytes"] = int(race_hnfl.stat().st_size + hnf2_path.stat().st_size)
        res["total_stage12_mb"] = round(total_mb, 3)
        report["candidates"][tag] = res

        print_summary_row(f"{tag} ({total_mb:.2f}MB)", res, ref_s11)
        # Print detailed per-category delta vs S11R3
        deltas = [
            f"{c.split()[0]}:{res['categories'][c]['pr_ro']:.2f}({res['categories'][c]['pr_ro'] - ref_s11['categories'][c]['pr_ro']:+.2f})"
            for c in ALL_13
        ]
        print("    Per-cat PR(RO) (diff vs S11R3): " + " | ".join(deltas), flush=True)

    out_json = EXP_DIR / "artifacts" / "stage12_backgame_specialist_shootout.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete shootout report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
