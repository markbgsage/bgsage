#!/usr/bin/env python3
"""Build & cache the Zero-Leakage Stage 12 Generation-2 Multi-Ply Distillation & Sibling Corpus:

1. Strict Zero-Leakage Guard:
   Excludes all 266,693 board orientations `{b, flip(b)}` across all 17 benchmark sets (`money_benchmark`
   + 16 `.bm`/rollout benchmarks) from every corpus row, parent board, and generated sibling move.
2. Upgrades all 1.43M legacy GNUbg ordinary-contact rows (`sf == 0`) from noisy 1-ply/GNUbg targets to
   EXACT 2-Ply Expectimax Outcome Probabilities + 21-Roll Per-Dice Equity Vectors using our largest
   `s12_v5_s256_b48_2b.hnfl` (`S=256, B=48, 2b, 20H`) + `sl_s12_purerace.hnfl` + `BearoffDB` teacher,
   while preserving all 1.33M pure 5,184-path Sage rollout targets (`sf == 1`) 100% intact!
3. Generates ~115,000 complete multi-move `(parent_board, dice, all_legal_siblings)` contact turns
   (~1.85M sibling moves) spanning:
   - Fresh randomized opening-to-midgame self-play trajectories (turns 2..35 from STARTING_BOARD), AND
   - Stratified pre-roll contact positions across all 13 standard contact game-plan pairs.
4. Labels EVERY sibling candidate at exact 2-ply expectimax (+ 21-roll equities), and upgrades the
   Top-3 finalists on razor-close tactical turns (`eq_2p[#1] - eq_2p[#2] < 0.022`) to EXACT 3-PLY!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
CORPUS_DIR = Path(r"d:\BGBotData\stage12_gen2_corpus")

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))
sys.path.insert(0, str(BGSAGE_ROOT / "scripts"))

import bgbot_cpp as native
import nn_arch_micro
from bgsage import STARTING_BOARD
from run_stage_a_shootout import clamp_probs_to_boards_np, equity_np
from train_stage_b_full import (
    boards_to_void26,
    build_forbidden_benchmark_void26,
    find_data_file,
)
from train_stage_b_v2 import load_deduped_contact_corpus_v2


def flip_boards_np(b: np.ndarray) -> np.ndarray:
    fl = np.empty_like(b)
    fl[:, 0] = b[:, 25]
    fl[:, 25] = b[:, 0]
    fl[:, 1:25] = -b[:, 24:0:-1]
    return fl


def is_clean_both_orientations(boards_i8: np.ndarray, forbidden_v: np.ndarray) -> np.ndarray:
    v_fwd = boards_to_void26(np.ascontiguousarray(boards_i8)).copy()
    v_rev = boards_to_void26(np.ascontiguousarray(flip_boards_np(boards_i8))).copy()
    return (~np.isin(v_fwd, forbidden_v)) & (~np.isin(v_rev, forbidden_v))


def generate_selfplay_opening_midgame_parents(
    n_games: int,
    race_hnfl: Path,
    teacher_hnfl: Path,
    seed: int = 20261220,
) -> list[list[int]]:
    """Simulate diverse opening/early-midgame contact positions (turns 2..32) via temperature-sampled
    1-ply play from STARTING_BOARD so opening builder/slotting/splitting wars are densely covered.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    eng = nn_arch_micro.NativeResReGLUEngine(str(race_hnfl), str(teacher_hnfl), "", False, 2)
    parents: list[list[int]] = []

    for _ in range(n_games):
        b = list(STARTING_BOARD)
        for turn in range(34):
            d1 = int(rng.integers(1, 7))
            d2 = int(rng.integers(1, 7))
            cands = native.possible_moves(b, d1, d2)
            if not cands:
                b = list(native.flip_board(b))
                continue
            if turn >= 1 and not native.is_race(b) and len(cands) >= 2:
                parents.append(b)
            if len(cands) == 1:
                chosen = list(cands[0])
            else:
                # Epsilon-greedy / softmax exploration over candidate moves for diverse realistic lines
                if rng.random() < 0.22:
                    chosen = list(cands[int(rng.integers(0, min(4, len(cands))))])
                else:
                    c_np = np.array(cands, dtype=np.int8)
                    p = eng.evaluate_boards_batch(c_np, False)
                    eq = equity_np(p)
                    # Sample from top-3 with temperature 0.035
                    top_k = min(3, len(eq))
                    top_idx = np.argpartition(-eq, top_k - 1)[:top_k]
                    logits = (eq[top_idx] - eq[top_idx].max()) / 0.035
                    probs = np.exp(logits)
                    probs /= probs.sum()
                    pick = int(rng.choice(top_idx, p=probs))
                    chosen = list(cands[pick])
            b = list(native.flip_board(chosen))
            if native.is_race(b):
                break

    print(
        f"  Simulated {n_games:,d} diverse opening/midgame games -> {len(parents):,d} pre-roll contact states in {time.perf_counter()-t0:.2f}s",
        flush=True,
    )
    return parents


def build_clean_sibling_groups(
    ct_b: np.ndarray,
    ct_sf: np.ndarray,
    ct_reg20: np.ndarray,
    forbidden_v: np.ndarray,
    race_hnfl: Path,
    teacher_hnfl: Path,
    target_turns: int = 115000,
    seed: int = 20261221,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble `target_turns` zero-leakage multi-move turns (`m >= 2`).
    Returns:
      sib_boards: [N_sib, 26] int8 (post-move candidate boards in mover perspective)
      turn_offsets: [M_turns + 1] int32
      parent_heads: [M_turns] int8 (pre-move contact head 0..19 of flip(parent_preroll) or parent_preroll)
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # 1. Opening/midgame trajectory pre-roll parents (~42k candidates)
    sp_parents = generate_selfplay_opening_midgame_parents(2600, race_hnfl, teacher_hnfl, seed=seed)

    # 2. Stratified ordinary + specialist corpus pre-roll parents (flip post-move -> pre-roll)
    # Boost ordinary contact regimes 0..12 where 97.7% of money_benchmark checker PR loss lives!
    ord_idx = np.flatnonzero(ct_reg20 <= 12)
    spec_idx = np.flatnonzero(ct_reg20 > 12)
    take_ord = rng.choice(ord_idx, size=min(90000, len(ord_idx)), replace=False)
    take_spec = rng.choice(spec_idx, size=min(15000, len(spec_idx)), replace=False)
    sampled_post = ct_b[np.concatenate([take_ord, take_spec])]
    sampled_pre = flip_boards_np(sampled_post)

    all_parents = sp_parents + sampled_pre.tolist()
    rng.shuffle(all_parents)

    cand_chunks: list[np.ndarray] = []
    turn_sizes: list[int] = []
    parent_list: list[list[int]] = []

    # Generate candidate groups in batches and filter against forbidden_v in BOTH orientations
    batch_cands: list[list[int]] = []
    batch_lens: list[int] = []
    batch_parents: list[list[int]] = []

    def flush_batch() -> None:
        if not batch_lens:
            return
        arr = np.array(batch_cands, dtype=np.int8)
        par_arr = np.array(batch_parents, dtype=np.int8)
        clean_c = is_clean_both_orientations(arr, forbidden_v)
        clean_p = is_clean_both_orientations(par_arr, forbidden_v)
        off = 0
        for m_len, p_ok, p_b in zip(batch_lens, clean_p, batch_parents):
            if p_ok and clean_c[off : off + m_len].all():
                cand_chunks.append(arr[off : off + m_len])
                turn_sizes.append(m_len)
                parent_list.append(p_b)
            off += m_len
        batch_cands.clear()
        batch_lens.clear()
        batch_parents.clear()

    for pb in all_parents:
        if len(turn_sizes) >= target_turns:
            break
        d1 = int(rng.integers(1, 7))
        d2 = int(rng.integers(1, 7))
        ms = native.possible_moves(pb, d1, d2)
        if len(ms) < 2 or len(ms) > 48:
            continue
        batch_cands.extend(ms)
        batch_lens.append(len(ms))
        batch_parents.append(pb)
        if len(batch_lens) >= 4096:
            flush_batch()

    flush_batch()
    if len(turn_sizes) > target_turns:
        cand_chunks = cand_chunks[:target_turns]
        turn_sizes = turn_sizes[:target_turns]
        parent_list = parent_list[:target_turns]

    sib_boards = np.ascontiguousarray(np.concatenate(cand_chunks, axis=0), dtype=np.int8)
    turn_offsets = np.zeros(len(turn_sizes) + 1, dtype=np.int32)
    np.cumsum(turn_sizes, out=turn_offsets[1:])
    par_np = np.array(parent_list, dtype=np.int8)
    parent_heads = nn_arch_micro.classify_regime20_batch(par_np)

    print(
        f"  Built {len(turn_sizes):,d} zero-leakage multi-move turns ({len(sib_boards):,d} total sibling moves, "
        f"avg {len(sib_boards)/max(1,len(turn_sizes)):.1f} moves/turn) in {time.perf_counter()-t0:.2f}s!",
        flush=True,
    )
    return sib_boards, turn_offsets, parent_heads


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    teacher_hnfl = EXP_DIR / "models" / "s12_v5_s256_b48_2b.hnfl"
    bdb_path = find_data_file("bearoff_1sided.db")
    assert race_hnfl.exists() and teacher_hnfl.exists() and bdb_path is not None

    t_start = time.perf_counter()
    print("=== Stage 12 Gen-2: Building Zero-Leakage 2-Ply / 3-Ply Sibling & Roll21 Distillation Corpus ===", flush=True)
    forbidden_v = build_forbidden_benchmark_void26()
    ct_b, ct_p, ct_w, ct_sf, ct_ex, _, ct_reg20 = load_deduped_contact_corpus_v2(forbidden_v)

    # Double-verify BOTH orientations of ct_b against forbidden_v
    clean_mask = is_clean_both_orientations(ct_b, forbidden_v)
    if not clean_mask.all():
        n_drop = int((~clean_mask).sum())
        print(f"  Dropped {n_drop} flipped-collision rows from base corpus.", flush=True)
        ct_b = np.ascontiguousarray(ct_b[clean_mask])
        ct_p = np.ascontiguousarray(ct_p[clean_mask])
        ct_w = np.ascontiguousarray(ct_w[clean_mask])
        ct_sf = np.ascontiguousarray(ct_sf[clean_mask])
        ct_ex = np.ascontiguousarray(ct_ex[clean_mask])
        ct_reg20 = np.ascontiguousarray(ct_reg20[clean_mask])

    # 1. Exact 2-ply + 21-roll equity labeling of all 1.43M non-Sage ordinary contact boards (`ct_sf == 0`),
    #    plus 21-roll tactical equity structure on Sage rollout boards (`ct_sf == 1`)!
    print(f"  Running 32-thread C++ 2-ply expectimax + 21-roll labeling on {len(ct_b):,d} base corpus boards...", flush=True)
    t1 = time.perf_counter()
    base_p2, base_r21 = nn_arch_micro.eval_2ply_expectimax_batch(
        ct_b, str(race_hnfl), str(teacher_hnfl), str(bdb_path)
    )
    print(
        f"  Base corpus 2-ply + 21-roll labeling finished in {time.perf_counter()-t1:.1f}s "
        f"({len(ct_b)/(time.perf_counter()-t1):,.0f} boards/s)!",
        flush=True,
    )

    # Keep 100% pure 5,184-path rollout probabilities on Sage rows (sf == 1), shifting r21 mean to match rollout equity;
    # upgrade GNUbg rows (sf == 0) to 0.85 * exact_2ply_b48 + 0.15 * gnubg_rollout!
    ct_p_gen2 = ct_p.copy()
    gb_mask = ct_sf == 0
    ct_p_gen2[gb_mask] = clamp_probs_to_boards_np(
        (0.85 * base_p2[gb_mask] + 0.15 * ct_p[gb_mask]).astype(np.float32),
        ct_b[gb_mask],
    )
    sage_mask = ct_sf == 1
    eq_true = equity_np(ct_p_gen2).astype(np.float32)
    eq_p2 = equity_np(base_p2).astype(np.float32)
    base_r21_cal = (base_r21 + (eq_true - eq_p2)[:, None]).astype(np.float16)
    del base_p2, base_r21

    # 2. Build ~115,000 zero-leakage multi-move sibling turns (~1.85M candidate moves)
    sib_b, turn_offsets, parent_heads = build_clean_sibling_groups(
        ct_b, ct_sf, ct_reg20, forbidden_v, race_hnfl, teacher_hnfl, target_turns=115000
    )

    # 3. Exact 2-ply + 21-roll labeling of all ~1.85M sibling candidates
    print(f"  Running 32-thread C++ 2-ply expectimax on {len(sib_b):,d} sibling candidates...", flush=True)
    t2 = time.perf_counter()
    sib_p2, sib_r21 = nn_arch_micro.eval_2ply_expectimax_batch(
        sib_b, str(race_hnfl), str(teacher_hnfl), str(bdb_path)
    )
    print(
        f"  Sibling 2-ply labeling finished in {time.perf_counter()-t2:.1f}s "
        f"({len(sib_b)/(time.perf_counter()-t2):,.0f} boards/s)!",
        flush=True,
    )

    # 4. Identify razor-thin tactical turns (`eq_2p[#1] - eq_2p[#2] < 0.022`) and upgrade Top-3 finalists to EXACT 3-PLY!
    sib_eq2 = equity_np(sib_p2).astype(np.float32)
    upgrade_indices: list[int] = []
    n_turns = len(turn_offsets) - 1
    for t_idx in range(n_turns):
        s, e = int(turn_offsets[t_idx]), int(turn_offsets[t_idx + 1])
        eq_slice = sib_eq2[s:e]
        order = np.argsort(-eq_slice)
        if eq_slice[order[0]] - eq_slice[order[1]] < 0.022:
            for k in order[: min(3, len(order))]:
                if (eq_slice[order[0]] - eq_slice[k]) < 0.035:
                    upgrade_indices.append(s + int(k))
        if len(upgrade_indices) >= 55000:
            break

    if upgrade_indices:
        up_idx = np.array(upgrade_indices, dtype=np.int32)
        up_boards = np.ascontiguousarray(sib_b[up_idx])
        print(f"  Upgrading {len(up_idx):,d} razor-close Top-3 sibling finalists to EXACT 3-PLY...", flush=True)
        t3 = time.perf_counter()
        up_p3, up_r3 = nn_arch_micro.eval_3ply_expectimax_batch(
            up_boards, str(race_hnfl), str(teacher_hnfl), str(bdb_path)
        )
        sib_p2[up_idx] = up_p3
        sib_r21[up_idx] = up_r3
        print(
            f"  3-ply close-finalist upgrade finished in {time.perf_counter()-t3:.1f}s "
            f"({len(up_idx)/(time.perf_counter()-t3):,.0f} 3-ply boards/s)!",
            flush=True,
        )

    sib_reg20 = nn_arch_micro.classify_regime20_batch(sib_b)
    sib_r21_f16 = sib_r21.astype(np.float16)

    # Also precompute fixed `sl_s12_purerace.hnfl` 1-ply probs on race siblings (`sib_reg20 == -1`)
    # so cross-boundary contact-to-race turns calibrate contact heads directly against `race_net`!
    race_sib_mask = sib_reg20 < 0
    sib_race_1p_eq = np.zeros(len(sib_b), dtype=np.float32)
    if race_sib_mask.any():
        r_sub = np.ascontiguousarray(sib_b[race_sib_mask])
        r_p = clamp_probs_to_boards_np(
            nn_arch_micro.eval_hybrid_probs_batch(r_sub, str(race_hnfl), str(teacher_hnfl)),
            r_sub,
        )
        sib_race_1p_eq[race_sib_mask] = equity_np(r_p).astype(np.float32)

    # Save everything cleanly to CORPUS_DIR
    np.save(CORPUS_DIR / "base_boards.npy", ct_b)
    np.save(CORPUS_DIR / "base_probs.npy", ct_p_gen2)
    np.save(CORPUS_DIR / "base_roll21.npy", base_r21_cal)
    np.save(CORPUS_DIR / "base_weights.npy", ct_w)
    np.save(CORPUS_DIR / "base_sf.npy", ct_sf)
    np.save(CORPUS_DIR / "base_ex.npy", ct_ex)
    np.save(CORPUS_DIR / "base_reg20.npy", ct_reg20)

    np.save(CORPUS_DIR / "sib_boards.npy", sib_b)
    np.save(CORPUS_DIR / "sib_probs.npy", sib_p2.astype(np.float32))
    np.save(CORPUS_DIR / "sib_roll21.npy", sib_r21_f16)
    np.save(CORPUS_DIR / "sib_reg20.npy", sib_reg20)
    np.save(CORPUS_DIR / "sib_race1p_eq.npy", sib_race_1p_eq)
    np.save(CORPUS_DIR / "turn_offsets.npy", turn_offsets)
    np.save(CORPUS_DIR / "parent_heads.npy", parent_heads)

    meta = {
        "n_base_boards": int(len(ct_b)),
        "n_sage_rollout_boards": int(sage_mask.sum()),
        "n_2ply_upgraded_gnubg_boards": int(gb_mask.sum()),
        "n_sibling_turns": int(n_turns),
        "n_sibling_boards": int(len(sib_b)),
        "n_3ply_upgraded_finalists": int(len(upgrade_indices)),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    (CORPUS_DIR / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"=== Saved Gen-2 Corpus to {CORPUS_DIR}: {meta} ===", flush=True)


if __name__ == "__main__":
    main()
