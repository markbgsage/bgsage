# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Harvest 72,000 strictly zero-leakage deep-backgame checker turns for AWS truncated-CRN rollouts.

Heavily focused on the highest-PR regimes (especially snake_trapped = 36 PR, snake_holder,
containment, massive) with guaranteed zero overlap with any benchmark board (root OR any legal child
in either orientation!).

Output: D:\\BGBotData\\cubeful_deep_bg_corpus\\seeds_deep_bg_trunc72k.npz
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
WT_BGSAGE = EXP_DIR.parent.parent
MAIN_DATA = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage\data")
LOCAL_DATA = WT_BGSAGE / "data"
OUT_DIR = Path(r"D:\BGBotData\cubeful_deep_bg_corpus")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [
    str(WT_BGSAGE / "build_worktree"),
    str(WT_BGSAGE / "build"),
    str(WT_BGSAGE / "python"),
    str(WT_BGSAGE / "scripts"),
    str(EXP_DIR),
]
if sys.platform == "win32":
    cuda = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64"
    if os.path.isdir(cuda):
        os.add_dll_directory(cuda)
    os.add_dll_directory(str(WT_BGSAGE / "build_worktree"))

import bgbot_cpp
from common_utils import (
    boards_to_void26,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
)
from harvest_deep_bg_seeds import DEEP_CHECKER_CONTEXTS, dedupe_and_filter, sample_ctxs


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261213)
    print("[1/3] Building strict zero-leakage forbidden benchmark set ...", flush=True)
    forbidden_v = build_all_benchmarks_forbidden_void26()
    n_f = len(forbidden_v)
    print(f"      Forbidden board-orientations: {n_f:,} ({time.perf_counter() - t0:.1f}s)", flush=True)

    print("\n[2/3] Loading & deduplicating source pools ...", flush=True)
    b_sn, _ = dedupe_and_filter(
        [
            "s11-bg-snake-broad-rollout",
            "s11-bg-snake-s11r2-rollout",
            "s11-bg-snake-data",
            "snake-train-broad-data",
            "s11-bg-snakeb-data",
            "s11-bg-snake-exit1-broad-rollout",
            "s11-bg-snake-exit1-s11r2-rollout",
        ],
        forbidden_v, rng, allow_flip_augment=True,
    )
    b_co, _ = dedupe_and_filter(
        [
            "s11-bg-containment-general-rollout",
            "s11-bg-containment-general-wide-rollout",
            "s11-bg-containment-rollout",
            "s11-bg-containment-pile-rollout",
            "s11-bg-containment-snakeexit-rollout",
        ],
        forbidden_v, rng, allow_flip_augment=True,
    )
    b_ma, _ = dedupe_and_filter(
        [
            "s11-bg-massive-s11v2-rollout",
            "s11-bg-massive-nbhd-s11v2-rollout",
        ],
        forbidden_v, rng, allow_flip_augment=True,
    )

    # Classify into EXACT C++ DCFN v6.3 specs 29..34 using bgbot_cpp.encode_dcfn_v63_boards_batch!
    buckets = [[] for _ in range(6)]
    for name, B, cap in [("snake", b_sn, 260000), ("containment", b_co, 260000), ("massive", b_ma, 260000)]:
        sub = B[: min(len(B), cap)]
        _, sp = bgbot_cpp.encode_dcfn_v63_boards_batch(sub, None, 24)
        for loc in range(6):
            sel = sub[sp == (29 + loc)]
            if len(sel) > 0:
                buckets[loc].append(sel)
        cnts = [int((sp == (29 + loc)).sum()) for loc in range(6)]
        print(f"  {name:12s} (scanned {len(sub):,}) -> specs 29..34 counts = {cnts}", flush=True)

    B_bkt = []
    for loc in range(6):
        arr = np.concatenate(buckets[loc], axis=0)
        # Deduplicate across pools
        v = boards_to_void26(arr)
        _, idx = np.unique(v, return_index=True)
        arr = arr[idx]
        arr = arr[rng.permutation(len(arr))]
        B_bkt.append(arr)
    print("  Unique zero-leakage roots per spec 29..34:", [len(x) for x in B_bkt], flush=True)

    # Harvest 72,000 turns: heavily focused on snake_trapped (15k) & snake_holder (15k)!
    targets = [
        (0, 10000),  # 29: cont_escaper
        (1, 12000),  # 30: cont_container
        (2, 15000),  # 31: snake_trapped (highest PR!)
        (3, 15000),  # 32: snake_holder
        (4,  8000),  # 33: massive_frontrunner
        (5, 12000),  # 34: massive_backgamer
    ]

    ALL_21 = [(d1, d2) for d1 in range(1, 7) for d2 in range(1, d1 + 1)]
    W_21 = np.array([1.0 if d1 == d2 else 2.0 for d1, d2 in ALL_21], dtype=np.float64)
    W_21 /= W_21.sum()

    def is_clean_fast(c_np: np.ndarray) -> bool:
        vf = boards_to_void26(c_np)
        vr = boards_to_void26(flip_boards_np(c_np))
        i1 = np.searchsorted(forbidden_v, vf)
        if np.any((i1 < n_f) & (forbidden_v[np.minimum(i1, n_f - 1)] == vf)):
            return False
        i2 = np.searchsorted(forbidden_v, vr)
        if np.any((i2 < n_f) & (forbidden_v[np.minimum(i2, n_f - 1)] == vr)):
            return False
        return True

    print("\n[3/3] Sampling 72,000 non-trivial turns (strict child zero-leakage + cross-boundary enrichment) ...", flush=True)
    chk_b, chk_d, chk_fam, chk_role, chk_cross = [], [], [], [], []
    for loc, want in targets:
        fam = loc // 2
        role = loc % 2
        pool = B_bkt[loc]
        avail = len(pool)
        got = 0
        got_cross = 0
        idx = 0
        wraps = 0
        while got < want and wraps < 3:
            if idx >= avail:
                idx = 0
                wraps += 1
                continue
            b_arr = pool[idx]
            idx += 1
            bl = b_arr.tolist()
            if int(bgbot_cpp.check_game_over(bl)) != 0:
                continue
            chosen_roll = None
            is_cross = False
            for _att in range(2):
                d1, d2 = ALL_21[int(rng.choice(21, p=W_21))]
                cands = bgbot_cpp.possible_moves(bl, d1, d2)
                if len(cands) < 2:
                    continue
                c_np = np.array(cands, dtype=np.int8)
                if not is_clean_fast(c_np):
                    continue
                # Quick C++ spec check for boundary crossing (stay in same family vs exit!)
                _, csp = bgbot_cpp.encode_dcfn_v63_boards_batch(flip_boards_np(c_np), None, 1)
                same_lo, same_hi = 29 + fam * 2, 29 + fam * 2 + 2
                has_stay = bool(np.any((csp >= same_lo) & (csp < same_hi)))
                has_exit = bool(np.any((csp < same_lo) | (csp >= same_hi)))
                chosen_roll = (d1, d2)
                is_cross = has_stay and has_exit
                if is_cross:
                    break
            if chosen_roll is None:
                continue
            chk_b.append(b_arr)
            chk_d.append(chosen_roll)
            chk_fam.append(fam)
            chk_role.append(role)
            chk_cross.append(1 if is_cross else 0)
            got += 1
            got_cross += int(is_cross)
        print(f"  spec {29+loc} (fam={fam}, role={role}): got={got:5d} turns (cross-boundary={got_cross:4d}, {100.0*got_cross/max(1,got):.1f}%)", flush=True)

    chk_boards = np.array(chk_b, dtype=np.int8)
    chk_dice = np.array(chk_d, dtype=np.int8)
    chk_fam_a = np.array(chk_fam, dtype=np.uint8)
    chk_role_a = np.array(chk_role, dtype=np.uint8)
    chk_cross_a = np.array(chk_cross, dtype=np.uint8)
    chk_ctx = sample_ctxs(rng, DEEP_CHECKER_CONTEXTS, len(chk_boards))

    perm = rng.permutation(len(chk_boards))
    chk_boards = chk_boards[perm]
    chk_dice = chk_dice[perm]
    chk_fam_a = chk_fam_a[perm]
    chk_role_a = chk_role_a[perm]
    chk_cross_a = chk_cross_a[perm]
    chk_ctx = chk_ctx[perm]

    assert is_clean_both_orientations(chk_boards, forbidden_v).all(), "LEAKAGE DETECTED!"

    out_path = OUT_DIR / "seeds_deep_bg_trunc72k.npz"
    np.savez_compressed(
        out_path,
        chk_boards=chk_boards,
        chk_dice=chk_dice,
        chk_fam=chk_fam_a,
        chk_role=chk_role_a,
        chk_has_cross=chk_cross_a,
        chk_ctx=chk_ctx,
    )
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(chk_boards):,} turns)", flush=True)


if __name__ == "__main__":
    main()
