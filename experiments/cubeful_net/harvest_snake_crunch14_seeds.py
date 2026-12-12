# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Harvest 36,000 strictly zero-leakage extreme-crunch snake turns (`crunch14_holder` + mixed-boundary).

Targets the exact 64.3% snake error hotspot (`root_sp == 32` with `opp_123 >= 14`, which was 47-51% of
the `snake` / `snake broad` benchmarks but only 3.0% of `deep_bg_checker_trunc72k.npz`), plus mixed
boundary-exit turns (`spec 31 <-> specs 15/21/27`)!

Output: D:\\BGBotData\\cubeful_deep_bg_corpus\\seeds_snake_crunch14_36k.npz
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
WT_BGSAGE = EXP_DIR.parent.parent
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
    rng = np.random.default_rng(20261215)
    print("[1/4] Building strict zero-leakage forbidden benchmark set ...", flush=True)
    forbidden_v = build_all_benchmarks_forbidden_void26()
    n_f = len(forbidden_v)
    print(f"      Forbidden board-orientations: {n_f:,} ({time.perf_counter() - t0:.1f}s)", flush=True)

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

    print("\n[2/4] Loading all clean snake disk pools ...", flush=True)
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
    _, sp = bgbot_cpp.encode_dcfn_v63_boards_batch(b_sn, None, 24)
    opp_123 = np.maximum(-b_sn[:, 22], 0) + np.maximum(-b_sn[:, 23], 0) + np.maximum(-b_sn[:, 24], 0)
    mov_123 = np.maximum(b_sn[:, 1], 0) + np.maximum(b_sn[:, 2], 0) + np.maximum(b_sn[:, 3], 0)

    c14_h_disk = b_sn[(sp == 32) & (opp_123 >= 14)]
    c1213_h_disk = b_sn[(sp == 32) & (opp_123 >= 12) & (opp_123 <= 13)]
    c11_seeds = b_sn[(sp == 32) & (opp_123 >= 11)]
    c12_t_disk = b_sn[(sp == 31) & (mov_123 >= 12)]
    print(
        f"  Disk pools: c14_H={len(c14_h_disk):,}, c12_13_H={len(c1213_h_disk):,}, "
        f"c11+_seeds={len(c11_seeds):,}, c12+_T={len(c12_t_disk):,}",
        flush=True,
    )

    # [3/4] Play short fast 1P roll-forwards from clean c11+ snake seeds to synthesize 25,000+ fresh c14_H boards!
    print("\n[3/4] Generating fresh zero-leakage crunch14_holder boards via fast 1P roll-forwards ...", flush=True)
    eng = bgbot_cpp.DirectCubefulEngine(str(WT_BGSAGE / "models" / "sl_s13_cubeful.dcfn"))
    ALL_21 = [(d1, d2) for d1 in range(1, 7) for d2 in range(1, d1 + 1)]
    W_21 = np.array([1.0 if d1 == d2 else 2.0 for d1, d2 in ALL_21], dtype=np.float64)
    W_21 /= W_21.sum()

    # Track seen boards as raw bytes to guarantee uniqueness
    seen = {row.tobytes() for row in c14_h_disk}
    gen_c14_h = []
    # Also exclude existing trunc72k roots so all 36k are brand-new!
    old_npz = np.load(OUT_DIR / "seeds_deep_bg_trunc72k.npz")
    old_seen = {row.tobytes() for row in old_npz["chk_boards"]}

    # Batched 1P roll-forward from 20,000 clean c11+ seeds (up to 14 plies each)
    n_start = min(22000, len(c11_seeds))
    perm_s = rng.permutation(len(c11_seeds))[:n_start]
    cur_b = c11_seeds[perm_s].copy()
    t_rf = time.perf_counter()
    for ply in range(16):
        if len(cur_b) == 0 or len(gen_c14_h) >= 24000:
            break
        r_idx = rng.choice(21, size=len(cur_b), p=W_21)
        reqs = []
        for i in range(len(cur_b)):
            d1, d2 = ALL_21[int(r_idx[i])]
            reqs.append(dict(
                board=cur_b[i].tolist(), die1=d1, die2=d2,
                cube_value=1, cube_owner="centered", away1=0, away2=0,
                is_crawford=False, jacoby=True, beaver=True, max_cube_value=0,
            ))
        # Batch 1P checker play (16 threads — ~35k pos/s!)
        next_b = np.empty_like(cur_b)
        alive = np.ones(len(cur_b), dtype=bool)
        for s in range(0, len(reqs), 4096):
            res = eng.batch_checker_play(reqs[s:s+4096], 1, 16, False)
            for j, mvs in enumerate(res):
                if mvs:
                    # Slight diversity: 12% pick 2nd-best move when close to widen state coverage!
                    pick_i = 1 if (len(mvs) >= 2 and rng.random() < 0.12 and (mvs[0].equity - mvs[1].equity) < 0.08) else 0
                    nb = mvs[pick_i].board
                    if int(bgbot_cpp.check_game_over(nb)) == 0:
                        next_b[s + j] = nb
                    else:
                        alive[s + j] = False
                else:
                    next_b[s + j] = cur_b[s + j]
        # Flip to opponent's turn
        cur_b = flip_boards_np(next_b[alive])
        if len(cur_b) == 0:
            break
        _, csp = bgbot_cpp.encode_dcfn_v63_boards_batch(cur_b, None, 24)
        # Keep only boards still in snake (sp 31 or 32)
        in_snk = (csp == 31) | (csp == 32)
        cur_b = cur_b[in_snk]
        csp = csp[in_snk]
        if len(cur_b) == 0:
            break
        o123 = np.maximum(-cur_b[:, 22], 0) + np.maximum(-cur_b[:, 23], 0) + np.maximum(-cur_b[:, 24], 0)
        cand_mask = (csp == 32) & (o123 >= 14)
        if np.any(cand_mask):
            cands_b = cur_b[cand_mask]
            clean_m = is_clean_both_orientations(cands_b, forbidden_v)
            for row in cands_b[clean_m]:
                kb = row.tobytes()
                if kb not in seen and kb not in old_seen:
                    seen.add(kb)
                    gen_c14_h.append(row.copy())
        if ply % 4 == 3 or len(gen_c14_h) >= 24000:
            print(f"    ply {ply+1:2d}: active={len(cur_b):5d}, collected_c14_H={len(gen_c14_h):5d} ({time.perf_counter()-t_rf:.1f}s)", flush=True)

    # Combine disk + roll-forward c14_H (excluding old_seen)
    disk_c14_fresh = np.array([r for r in c14_h_disk if r.tobytes() not in old_seen], dtype=np.int8)
    pool_c14_h = np.concatenate([disk_c14_fresh, np.array(gen_c14_h, dtype=np.int8)], axis=0) if gen_c14_h else disk_c14_fresh
    pool_c1213_h = np.array([r for r in c1213_h_disk if r.tobytes() not in old_seen], dtype=np.int8)
    pool_c12_t = np.array([r for r in c12_t_disk if r.tobytes() not in old_seen], dtype=np.int8)
    pool_c14_h = pool_c14_h[rng.permutation(len(pool_c14_h))]
    pool_c1213_h = pool_c1213_h[rng.permutation(len(pool_c1213_h))]
    pool_c12_t = pool_c12_t[rng.permutation(len(pool_c12_t))]
    print(f"  Fresh unique pools: c14_H={len(pool_c14_h):,}, c12_13_H={len(pool_c1213_h):,}, c12+_T={len(pool_c12_t):,}", flush=True)

    # [4/4] Sample 36,000 non-trivial turns with strict child zero-leakage + strong mixed-boundary enrichment!
    print("\n[4/4] Sampling 36,000 turns (strict child zero-leakage + mixed-boundary enrichment) ...", flush=True)
    targets = [
        ("c14_holder",    pool_c14_h,   1, 20000, 4),
        ("c12_13_holder", pool_c1213_h, 1, 10000, 4),
        ("c12+_trapped",  pool_c12_t,   0,  6000, 2),
    ]
    chk_b, chk_d, chk_fam, chk_role, chk_cross = [], [], [], [], []
    for label, pool, role, want, n_att in targets:
        avail = len(pool)
        got = got_cross = idx = wraps = 0
        while got < want and wraps < 4:
            if idx >= avail:
                idx = 0; wraps += 1; continue
            b_arr = pool[idx]; idx += 1
            bl = b_arr.tolist()
            if int(bgbot_cpp.check_game_over(bl)) != 0:
                continue
            chosen_roll = None
            is_cross = False
            for _ in range(n_att):
                d1, d2 = ALL_21[int(rng.choice(21, p=W_21))]
                cands = bgbot_cpp.possible_moves(bl, d1, d2)
                if len(cands) < 2:
                    continue
                c_np = np.array(cands, dtype=np.int8)
                if not is_clean_fast(c_np):
                    continue
                _, csp = bgbot_cpp.encode_dcfn_v63_boards_batch(flip_boards_np(c_np), None, 1)
                has_stay = bool(np.any((csp >= 29) & (csp < 35)))
                has_exit = bool(np.any((csp < 29) | (csp >= 35)))
                chosen_roll = (d1, d2)
                is_cross = has_stay and has_exit
                if is_cross:
                    break
            if chosen_roll is None:
                continue
            chk_b.append(b_arr)
            chk_d.append(chosen_roll)
            chk_fam.append(1)  # snake family
            chk_role.append(role)
            chk_cross.append(1 if is_cross else 0)
            got += 1; got_cross += int(is_cross)
        print(f"  {label:14s}: got={got:5d} turns (mixed-boundary={got_cross:5d}, {100.0*got_cross/max(1,got):.1f}%)", flush=True)

    chk_boards = np.array(chk_b, dtype=np.int8)
    chk_dice = np.array(chk_d, dtype=np.int8)
    chk_fam_a = np.array(chk_fam, dtype=np.uint8)
    chk_role_a = np.array(chk_role, dtype=np.uint8)
    chk_cross_a = np.array(chk_cross, dtype=np.uint8)
    chk_ctx = sample_ctxs(rng, DEEP_CHECKER_CONTEXTS, len(chk_boards))

    perm = rng.permutation(len(chk_boards))
    chk_boards = chk_boards[perm]; chk_dice = chk_dice[perm]
    chk_fam_a = chk_fam_a[perm]; chk_role_a = chk_role_a[perm]
    chk_cross_a = chk_cross_a[perm]; chk_ctx = chk_ctx[perm]

    assert is_clean_both_orientations(chk_boards, forbidden_v).all(), "LEAKAGE DETECTED!"
    out_path = OUT_DIR / "seeds_snake_crunch14_36k.npz"
    np.savez_compressed(
        out_path,
        chk_boards=chk_boards,
        chk_dice=chk_dice,
        chk_fam=chk_fam_a,
        chk_role=chk_role_a,
        chk_has_cross=chk_cross_a,
        chk_ctx=chk_ctx,
    )
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s -> {out_path} ({out_path.stat().st_size/1e6:.2f} MB, {len(chk_boards):,} turns)", flush=True)


if __name__ == "__main__":
    main()
