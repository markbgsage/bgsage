"""Harvest strictly zero-leakage deep backgame + exit1 seeds for AWS cubeful VR rollouts.

Outputs to D:\\BGBotData\\cubeful_deep_bg_corpus\\seeds_deep_bg.npz:
  - Cube decision roots (60,000 boards):
      * 20,000 snake (narrow + broad), stratified 60% snake_holder / 40% snake_trapped
      * 20,000 containment, stratified 60% container / 40% escaper
      * 15,000 massive backgame, stratified 60% backgamer / 40% frontrunner
      *  5,000 exit1 boards (snake_exit1 + containment_snakeexit + massive_exit)
      Each with stratified cubeful context (cv, owner, a1, a2, flags, cap) AND exact
      5,184-path cubeless rollout probs5 where available (for read-only cl6 head).
  - Checker turn CRN roots (36,000 turns = board + die1 + die2 + ctx):
      * 15,000 snake (narrow + broad), 65% snake_holder / 35% snake_trapped
      * 12,000 containment, 65% container / 35% escaper
      *  9,000 massive backgame, 60% backgamer / 40% frontrunner
      Biased toward non-trivial rolls (>=2 legal moves) AND enriched for boundary-crossing
      turns (turns that have BOTH in-regime and exit1 legal candidate moves!).

Strict zero-leakage guarantee:
  Every harvested board (and for checker turns, EVERY legal child move!) is checked in
  BOTH orientations against `build_all_benchmarks_forbidden_void26()`.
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
    os.add_dll_directory(str(WT_BGSAGE / "build"))

import bgbot_cpp
from backgame_benchmark import (
    _containment,
    _containment_p1_escaper,
    _flip,
    _massive,
    _massive_p1_holder,
    _snake,
    _snake_p1_prime,
)
from common_utils import (
    boards_to_void26,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
)


def resolve_data_file(name: str) -> Path | None:
    for root in (MAIN_DATA, LOCAL_DATA, Path(r"D:\BGBotData\snake-broad")):
        p = root / name
        if p.is_file():
            return p
    return None


def load_board_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load 26-int boards (+ optional 5-float cubeless probs if rollout file)."""
    boards = []
    probs = []
    has_p = False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 26:
                continue
            try:
                b = [int(x) for x in parts[:26]]
            except ValueError:
                continue
            boards.append(b)
            if len(parts) >= 31:
                try:
                    probs.append([float(x) for x in parts[26:31]])
                    has_p = True
                except ValueError:
                    probs.append([np.nan] * 5)
            else:
                probs.append([np.nan] * 5)
    if not boards:
        return np.zeros((0, 26), dtype=np.int8), np.zeros((0, 5), dtype=np.float32)
    b_arr = np.array(boards, dtype=np.int8)
    p_arr = np.array(probs, dtype=np.float32) if has_p else np.full((len(boards), 5), np.nan, dtype=np.float32)
    return b_arr, p_arr


def classify_deep_family_and_role(b_list: list[int]) -> tuple[int, int]:
    """Returns (family, role):
      family: 0=containment, 1=snake, 2=massive, -1=other
      role:   0=escaper/trapped/frontrunner (ahead/escaping),
              1=container/snake_holder/backgamer (behind/defending)
    """
    b = tuple(b_list)
    if _snake(b):
        p1_holds = _snake_p1_prime(b)
        p2_holds = _snake_p1_prime(_flip(b))
        if p1_holds and not p2_holds:
            return 1, 1  # snake_holder
        if p2_holds and not p1_holds:
            return 1, 0  # snake_trapped
        p1_pips = sum(b[i] * i for i in range(1, 26) if b[i] > 0)
        p2_pips = sum((-b[i]) * (25 - i) for i in range(1, 25) if b[i] < 0) + b[0] * 25
        return 1, (1 if p1_pips > p2_pips else 0)
    if _containment(b):
        p1_esc = _containment_p1_escaper(b)
        p2_esc = _containment_p1_escaper(_flip(b))
        if p1_esc and not p2_esc:
            return 0, 0  # escaper
        if p2_esc and not p1_esc:
            return 0, 1  # container
        p1_pips = sum(b[i] * i for i in range(1, 26) if b[i] > 0)
        p2_pips = sum((-b[i]) * (25 - i) for i in range(1, 25) if b[i] < 0) + b[0] * 25
        return 0, (1 if p1_pips > p2_pips else 0)
    if _massive(b):
        p1_bg = _massive_p1_holder(b)
        p2_bg = _massive_p1_holder(_flip(b))
        if p1_bg and not p2_bg:
            return 2, 1  # backgamer
        if p2_bg and not p1_bg:
            return 2, 0  # frontrunner
        p1_pips = sum(b[i] * i for i in range(1, 26) if b[i] > 0)
        p2_pips = sum((-b[i]) * (25 - i) for i in range(1, 25) if b[i] < 0) + b[0] * 25
        return 2, (1 if p1_pips > p2_pips else 0)
    return -1, 0


# Deep-backgame cubeful context catalog: (cv, owner, a1, a2, flags, cap, weight)
# flags: bit0=is_crawford, bit1=jacoby, bit2=beaver
DEEP_CUBE_CONTEXTS = [
    # Unlimited centered 1-cube (most critical for backgame benchmarks & live games!)
    (1, 0, 0, 0, 0b110, 0, 34.0),   # Jacoby + Beaver ON
    (1, 0, 0, 0, 0b010, 0, 14.0),   # Jacoby ON, Beaver OFF
    (1, 0, 0, 0, 0b000, 0,  4.0),   # Jacoby OFF, Beaver OFF
    # Unlimited owned 2-cube (crucial for DT/recube pricing!)
    (2, 1, 0, 0, 0b110, 0, 14.0),   # Player owns 2, Beaver ON
    (2, 2, 0, 0, 0b110, 0, 10.0),   # Opp owns 2, Beaver ON
    (2, 1, 0, 0, 0b010, 0,  4.0),   # Player owns 2, Beaver OFF
    (2, 2, 0, 0, 0b010, 0,  4.0),   # Opp owns 2, Beaver OFF
    # Unlimited 4-cube (recube / beaver states!)
    (4, 1, 0, 0, 0b110, 0,  3.5),
    (4, 2, 0, 0, 0b110, 0,  2.5),
    # Match contexts (5pt, 7pt, 9pt, Gammon-Go/Gammon-Save!)
    (1, 0, 5, 5, 0b000, 0,  2.0),
    (1, 0, 3, 5, 0b000, 0,  1.5),
    (1, 0, 5, 3, 0b000, 0,  1.5),
    (1, 0, 7, 5, 0b000, 0,  1.5),
    (1, 0, 2, 4, 0b000, 0,  1.0),
    (1, 0, 4, 2, 0b000, 0,  1.0),
    (2, 1, 5, 5, 0b000, 0,  1.0),
    (2, 2, 5, 5, 0b000, 0,  0.5),
]

# Checker contexts (concentrated on unlimited cv=1/2 + key match scores)
DEEP_CHECKER_CONTEXTS = [
    (1, 0, 0, 0, 0b110, 0, 45.0),
    (1, 0, 0, 0, 0b010, 0, 12.0),
    (2, 1, 0, 0, 0b110, 0, 14.0),
    (2, 2, 0, 0, 0b110, 0, 14.0),
    (4, 1, 0, 0, 0b110, 0,  3.0),
    (4, 2, 0, 0, 0b110, 0,  2.0),
    (1, 0, 5, 5, 0b000, 0,  4.0),
    (1, 0, 3, 5, 0b000, 0,  2.0),
    (1, 0, 5, 3, 0b000, 0,  2.0),
    (2, 1, 5, 5, 0b000, 0,  2.0),
]


def sample_ctxs(rng: np.random.Generator, catalog: list[tuple], n: int) -> np.ndarray:
    arr = np.array([c[:6] for c in catalog], dtype=np.int16)
    w = np.array([c[6] for c in catalog], dtype=np.float64)
    w /= w.sum()
    return arr[rng.choice(len(arr), size=n, replace=True, p=w)]


def dedupe_and_filter(
    files: list[str],
    forbidden_v: np.ndarray,
    rng: np.random.Generator,
    allow_flip_augment: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    b_all, p_all = [], []
    for fn in files:
        fp = resolve_data_file(fn)
        if fp is None:
            print(f"  [WARN] missing {fn}", flush=True)
            continue
        b, p = load_board_file(fp)
        if len(b) == 0:
            continue
        print(f"  loaded {fn:42s}: {len(b):7d} rows", flush=True)
        b_all.append(b)
        p_all.append(p)
    if not b_all:
        return np.zeros((0, 26), dtype=np.int8), np.zeros((0, 5), dtype=np.float32)

    B = np.concatenate(b_all, axis=0)
    P = np.concatenate(p_all, axis=0)
    # Deduplicate physical boards (preferring rows with valid rollout probs!)
    has_p = ~np.isnan(P[:, 0])
    order = np.argsort(~has_p, kind="stable")
    B, P = B[order], P[order]
    v = boards_to_void26(B)
    _, first_idx = np.unique(v, return_index=True)
    first_idx.sort()
    B, P = B[first_idx], P[first_idx]

    # Strict zero-leakage filter in BOTH orientations!
    clean = is_clean_both_orientations(B, forbidden_v)
    n_drop = int((~clean).sum())
    B, P = B[clean], P[clean]
    print(f"  -> unique={len(B) + n_drop:,}, dropped_leakage={n_drop:,}, clean={len(B):,}", flush=True)

    # Also randomly include flipped orientation for boards if needed?
    # Note: flipping swaps who is on roll (and maps probs [w,gw,bgw,gl,bgl] -> [1-w,gl,bgl,gw,bgw])!
    if allow_flip_augment:
        Bf = flip_boards_np(B)
        Pf = np.empty_like(P)
        Pf[:, 0] = 1.0 - P[:, 0]
        Pf[:, 1] = P[:, 3]
        Pf[:, 2] = P[:, 4]
        Pf[:, 3] = P[:, 1]
        Pf[:, 4] = P[:, 2]
        # Combine & dedupe so both roles (defender on roll AND attacker on roll!) are richly represented!
        B2 = np.concatenate([B, Bf], axis=0)
        P2 = np.concatenate([P, Pf], axis=0)
        v2 = boards_to_void26(B2)
        _, idx2 = np.unique(v2, return_index=True)
        idx2.sort()
        B, P = B2[idx2], P2[idx2]
        # Re-verify zero leakage (flip of clean-both is guaranteed clean, assert!)
        assert is_clean_both_orientations(B, forbidden_v).all()

    perm = rng.permutation(len(B))
    return B[perm], P[perm]


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261212)
    print("[1/4] Building strict zero-leakage forbidden benchmark set ...", flush=True)
    forbidden_v = build_all_benchmarks_forbidden_void26()
    print(f"      Forbidden board-orientations: {len(forbidden_v):,} ({time.perf_counter() - t0:.1f}s)", flush=True)

    print("\n[2/4] Loading & filtering source pools ...", flush=True)
    print("  -- Snake pool --", flush=True)
    b_sn, p_sn = dedupe_and_filter(
        ["s11-bg-snake-broad-rollout", "s11-bg-snake-s11r2-rollout", "s11-bg-snake-data", "snake-train-broad-data", "s11-bg-snakeb-data"],
        forbidden_v, rng, allow_flip_augment=True,
    )
    print("  -- Containment pool --", flush=True)
    b_co, p_co = dedupe_and_filter(
        ["s11-bg-containment-general-rollout", "s11-bg-containment-rollout", "s11-bg-containment-pile-rollout"],
        forbidden_v, rng, allow_flip_augment=True,
    )
    print("  -- Massive pool --", flush=True)
    b_ma, p_ma = dedupe_and_filter(
        ["s11-bg-massive-s11v2-rollout", "s11-bg-massive-nbhd-s11v2-rollout"],
        forbidden_v, rng, allow_flip_augment=True,
    )
    print("  -- Exit1 pool --", flush=True)
    b_ex, p_ex = dedupe_and_filter(
        ["s11-bg-snake-exit1-broad-rollout", "s11-bg-snake-exit1-s11r2-rollout", "s11-bg-containment-snakeexit-rollout", "s11-bg-massive-exit-s11v2-rollout"],
        forbidden_v, rng, allow_flip_augment=False,
    )

    print("\n[3/4] Stratifying into 6 role buckets (0=cont_esc, 1=cont_con, 2=snk_trp, 3=snk_hld, 4=mas_frt, 5=mas_bg) ...", flush=True)
    buckets_b = [[] for _ in range(6)]
    buckets_p = [[] for _ in range(6)]
    for name, B, P, target_fam, cap_scan in [
        ("snake", b_sn, p_sn, 1, 140000),
        ("containment", b_co, p_co, 0, 140000),
        ("massive", b_ma, p_ma, 2, 120000),
    ]:
        n_scan = min(len(B), cap_scan)
        for i in range(n_scan):
            bl = B[i].tolist()
            if int(bgbot_cpp.check_game_over(bl)) != 0:
                continue
            fam, role = classify_deep_family_and_role(bl)
            if fam == target_fam:
                bidx = fam * 2 + role
                buckets_b[bidx].append(B[i])
                buckets_p[bidx].append(P[i])
        print(f"  {name:12s}: scanned={n_scan:,} -> role0={len(buckets_b[target_fam*2]):,}, role1={len(buckets_b[target_fam*2+1]):,}", flush=True)

    # Convert buckets to arrays
    B_bkt = [np.array(x, dtype=np.int8) for x in buckets_b]
    P_bkt = [np.array(x, dtype=np.float32) for x in buckets_p]

    # --- Sample 60,000 Cube Decision Roots ---
    cube_targets = [
        (0,  8000),  # cont_escaper
        (1, 12000),  # cont_container
        (2,  8000),  # snake_trapped
        (3, 12000),  # snake_holder
        (4,  6000),  # massive_frontrunner
        (5,  9000),  # massive_backgamer
    ]
    cube_b_list, cube_p_list, cube_fam_list, cube_role_list = [], [], [], []
    used_for_cube = [set() for _ in range(6)]
    for bidx, want in cube_targets:
        avail = len(B_bkt[bidx])
        take = min(avail, want)
        cube_b_list.append(B_bkt[bidx][:take])
        cube_p_list.append(P_bkt[bidx][:take])
        cube_fam_list.append(np.full(take, bidx // 2, dtype=np.uint8))
        cube_role_list.append(np.full(take, bidx % 2, dtype=np.uint8))
        used_for_cube[bidx] = set(range(take))

    # Add 5,000 exit1 boards for standalone exit calibration
    ex_take = min(len(b_ex), 5000)
    cube_b_list.append(b_ex[:ex_take])
    cube_p_list.append(p_ex[:ex_take])
    cube_fam_list.append(np.full(ex_take, 3, dtype=np.uint8))  # 3 = exit1
    cube_role_list.append(np.zeros(ex_take, dtype=np.uint8))

    cube_boards = np.concatenate(cube_b_list, axis=0)
    cube_probs5 = np.concatenate(cube_p_list, axis=0)
    cube_fam = np.concatenate(cube_fam_list, axis=0)
    cube_role = np.concatenate(cube_role_list, axis=0)
    cube_ctx = sample_ctxs(rng, DEEP_CUBE_CONTEXTS, len(cube_boards))
    # Shuffle cube dataset
    cperm = rng.permutation(len(cube_boards))
    cube_boards = cube_boards[cperm]
    cube_probs5 = cube_probs5[cperm]
    cube_fam = cube_fam[cperm]
    cube_role = cube_role[cperm]
    cube_ctx = cube_ctx[cperm]
    print(f"\n  Cube roots harvested: {len(cube_boards):,}", flush=True)

    # --- Sample 36,000 Checker Turn CRN Roots (disjoint from cube roots where possible, enriching cross-boundary turns!) ---
    print("\n[4/4] Harvesting 36,000 Checker Turn CRN roots (with boundary-crossing enrichment) ...", flush=True)
    # 21 distinct rolls weighted by true probability (doubles=1, non-doubles=2)
    ALL_21 = [(d1, d2) for d1 in range(1, 7) for d2 in range(1, d1 + 1)]
    W_21 = np.array([1.0 if d1 == d2 else 2.0 for d1, d2 in ALL_21], dtype=np.float64)
    W_21 /= W_21.sum()

    chk_targets = [
        (0, 4200),  # cont_escaper
        (1, 7800),  # cont_container
        (2, 5250),  # snake_trapped
        (3, 9750),  # snake_holder
        (4, 3600),  # massive_frontrunner
        (5, 5400),  # massive_backgamer
    ]
    def is_clean_fast(c_np: np.ndarray) -> bool:
        vf = boards_to_void26(c_np)
        vr = boards_to_void26(flip_boards_np(c_np))
        n_f = len(forbidden_v)
        i1 = np.searchsorted(forbidden_v, vf)
        if np.any((i1 < n_f) & (forbidden_v[np.minimum(i1, n_f - 1)] == vf)):
            return False
        i2 = np.searchsorted(forbidden_v, vr)
        if np.any((i2 < n_f) & (forbidden_v[np.minimum(i2, n_f - 1)] == vr)):
            return False
        return True

    chk_b, chk_d, chk_fam, chk_role, chk_has_cross = [], [], [], [], []
    for bidx, want in chk_targets:
        fam = bidx // 2
        role = bidx % 2
        avail = len(B_bkt[bidx])
        # Start after cube slice so checker & cube roots are maximally diverse!
        start_idx = min(len(used_for_cube[bidx]), max(0, avail - want * 2))
        got = 0
        got_cross = 0
        idx = start_idx
        wraps = 0
        while got < want and wraps < 2:
            if idx >= avail:
                idx = 0
                wraps += 1
                continue
            b_arr = B_bkt[bidx][idx]
            idx += 1
            bl = b_arr.tolist()
            # Try up to 3 rolls to find a non-trivial turn (>=2 moves); prefer boundary-crossing turns!
            chosen_roll = None
            is_cross_turn = False
            for _attempt in range(3):
                r_i = int(rng.choice(21, p=W_21))
                d1, d2 = ALL_21[r_i]
                cands = bgbot_cpp.possible_moves(bl, d1, d2)
                if len(cands) < 2:
                    continue
                # Strict zero-leakage check on ALL legal children (O(log N) searchsorted)!
                c_np = np.array(cands, dtype=np.int8)
                if not is_clean_fast(c_np):
                    continue
                # Check if any candidate exits the root family (boundary-crossing turn!)
                has_stay = False
                has_exit = False
                for cb in cands:
                    cf, _ = classify_deep_family_and_role(cb)
                    if cf == fam:
                        has_stay = True
                    else:
                        has_exit = True
                    if has_stay and has_exit:
                        break
                chosen_roll = (d1, d2)
                is_cross_turn = (has_stay and has_exit)
                if is_cross_turn:
                    break
            if chosen_roll is None:
                continue
            chk_b.append(b_arr)
            chk_d.append(chosen_roll)
            chk_fam.append(fam)
            chk_role.append(role)
            chk_has_cross.append(1 if is_cross_turn else 0)
            got += 1
            got_cross += int(is_cross_turn)
        print(f"  bucket {bidx} (fam={fam}, role={role}): got={got:5d} turns (boundary-crossing={got_cross:4d}, {100.0*got_cross/max(1,got):.1f}%)", flush=True)

    chk_boards = np.array(chk_b, dtype=np.int8)
    chk_dice = np.array(chk_d, dtype=np.int8)
    chk_fam_a = np.array(chk_fam, dtype=np.uint8)
    chk_role_a = np.array(chk_role, dtype=np.uint8)
    chk_cross_a = np.array(chk_has_cross, dtype=np.uint8)
    chk_ctx = sample_ctxs(rng, DEEP_CHECKER_CONTEXTS, len(chk_boards))

    kperm = rng.permutation(len(chk_boards))
    chk_boards = chk_boards[kperm]
    chk_dice = chk_dice[kperm]
    chk_fam_a = chk_fam_a[kperm]
    chk_role_a = chk_role_a[kperm]
    chk_cross_a = chk_cross_a[kperm]
    chk_ctx = chk_ctx[kperm]

    # Final airtight leakage assertion!
    assert is_clean_both_orientations(cube_boards, forbidden_v).all(), "LEAKAGE IN CUBE BOARDS!"
    assert is_clean_both_orientations(chk_boards, forbidden_v).all(), "LEAKAGE IN CHECKER BOARDS!"

    out_path = OUT_DIR / "seeds_deep_bg.npz"
    np.savez_compressed(
        out_path,
        cube_boards=cube_boards,
        cube_probs5=cube_probs5,
        cube_fam=cube_fam,
        cube_role=cube_role,
        cube_ctx=cube_ctx,
        chk_boards=chk_boards,
        chk_dice=chk_dice,
        chk_fam=chk_fam_a,
        chk_role=chk_role_a,
        chk_has_cross=chk_cross_a,
        chk_ctx=chk_ctx,
    )
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(f"  Zero-leakage verified: 0 overlaps with all {len(forbidden_v):,} benchmark board-orientations!", flush=True)


if __name__ == "__main__":
    main()
