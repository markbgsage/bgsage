# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""AWS Parallelizor Generator for Ultra-Low-Variance Truncated CRN Checker Rollouts (72k turns).

Uses S13 v6.2 truncated VR CRN rollouts (default h=5, n_trials=144, dply=1, leaf_ply=1, medSE=0.0076!)
on 3,120 vCPUs (parallelizor-worker:cubeful-20261212).
  - 72,000 zero-leakage deep-BG turns (30k snake, 22k containment, 20k massive)
  - Up to max_k=6 diverse candidates per turn (top-4 by 2P + forced best stay & best exit!)
  - ~10x lower noise than full-game RO-36 (SE 0.0076 vs 0.075) AND 100% scale-aligned with frozen specs 0..28!

Output: D:\\BGBotData\\cubeful_deep_bg_corpus\\deep_bg_checker_trunc72k.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[2]
ARTIFACTS_DIR = EXP_DIR / "artifacts"
OUT_DIR = Path(r"D:\BGBotData\cubeful_deep_bg_corpus")

sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(WORKTREE_ROOT))

from aws_inspect_and_pilot import load_aws_creds_if_needed  # noqa: E402


def _worker_trunc_crn_shard(payload: tuple) -> dict:
    """Runs S13 v6.2 truncated CRN VR cubeful checker rollouts on a shard of deep-BG turns."""
    import time as _time
    import numpy as _np
    import bgbot_cpp as cpp
    from bgsage.weights import WeightConfigPair

    t0 = _time.perf_counter()
    cpp.set_analytic_long_met(True)
    w13 = WeightConfigPair.from_model("stage13")
    eng = cpp.DirectCubefulEngine(w13.weight_paths_list[0])
    owners = ("centered", "player", "opponent")

    shard_idx, seed_base, boards_i8, dice_i8, fam_u8, ctx_i16, n_trials, trunc_depth, dply, leaf_ply, max_k = payload
    n = len(boards_i8)

    def _flip_b(b):
        return [b[25]] + [-b[25 - i] for i in range(1, 25)] + [b[0]]

    def _p1_is_snake(b):
        pm = 0
        for pt in range(13, 25):
            if b[pt] >= 2:
                pm |= (1 << (pt - 13))
        if ((pm & (pm >> 1)) & ((pm & (pm >> 1)) >> 2)) == 0:
            return False
        p_min = 25
        for pt in range(13, 25):
            if b[pt] >= 2:
                p_min = pt
                break
        if b[0] > 0:
            return True
        for pt in range(1, p_min):
            if b[pt] < 0:
                return True
        return False

    def _p1_is_containment(b):
        p1_on = sum(b[i] for i in range(1, 26) if b[i] > 0)
        if 15 - p1_on < 6 or p1_on == 0:
            return False
        max_p1 = max((i for i in range(1, 26) if b[i] > 0), default=0)
        p2_pts = [i for i in range(0, 25) if (b[0] > 0 if i == 0 else b[i] < 0)]
        if not p2_pts or max_p1 <= min(p2_pts):
            return False
        return sum(-b[i] for i in range(7, 25) if b[i] < 0) >= 4

    def _p1_is_massive(b):
        p1_anc = sum(1 for i in range(19, 25) if b[i] >= 2)
        if p1_anc < 2:
            return False
        p1_pips = sum(b[i] * i for i in range(1, 26) if b[i] > 0)
        p2_pips = sum((-b[i]) * (25 - i) for i in range(1, 25) if b[i] < 0) + b[0] * 25
        return p1_pips > p2_pips + 30

    def in_same_fam(b, fam: int) -> bool:
        bf = _flip_b(b)
        if fam == 1:
            return _p1_is_snake(b) or _p1_is_snake(bf)
        if fam == 0:
            return _p1_is_containment(b) or _p1_is_containment(bf)
        if fam == 2:
            return _p1_is_massive(b) or _p1_is_massive(bf)
        return False

    turn_offsets = _np.zeros(n + 1, dtype=_np.int32)
    cand_boards_all: list[list[int]] = []
    cand_eq_all: list[float] = []
    cand_se_all: list[float] = []
    cand_is_exit_all: list[int] = []

    for i in range(n):
        bl = boards_i8[i].tolist()
        d1 = int(dice_i8[i, 0])
        d2 = int(dice_i8[i, 1])
        fam = int(fam_u8[i])
        cv = int(ctx_i16[i, 0])
        ow = int(ctx_i16[i, 1])
        a1 = int(ctx_i16[i, 2])
        a2 = int(ctx_i16[i, 3])
        fl = int(ctx_i16[i, 4])
        cap = int(ctx_i16[i, 5])
        is_m = (a1 > 0) or (a2 > 0)
        craw = bool(fl & 1)
        jac = False if is_m else bool(fl & 2)
        bev = False if is_m else bool(fl & 4)

        # Fast 2-ply screen + 1-ply hard-negative screen (captures 1P's exact blunders + 2P top + stay & exit!)
        rows_2p, _ = eng.checker_play_fast(
            bl, d1, d2, cv, owners[ow], a1, a2, craw, jac, bev, cap,
            2, 12, 0.30, None, 4,
        )
        if len(rows_2p) < 2:
            turn_offsets[i + 1] = len(cand_boards_all)
            continue
        rows_1p, _ = eng.checker_play_fast(
            bl, d1, d2, cv, owners[ow], a1, a2, craw, jac, bev, cap,
            1, 4, 0.20, None, 4,
        )

        selected = []
        seen_t = set()

        def add_mv(mb):
            t = tuple(mb)
            if t not in seen_t and len(selected) < max_k:
                seen_t.add(t)
                selected.append(mb)

        for r in rows_2p[:3]:
            add_mv(r[0])
        for r in rows_1p[:2]:
            add_mv(r[0])
        best_stay = None
        best_exit = None
        for r in rows_2p:
            mb = r[0]
            same = in_same_fam(mb, fam)
            if same and best_stay is None:
                best_stay = mb
            elif (not same) and best_exit is None:
                best_exit = mb
            if best_stay is not None and best_exit is not None:
                break
        if best_stay is not None:
            add_mv(best_stay)
        if best_exit is not None:
            add_mv(best_exit)
        for r in rows_2p[3:]:
            if len(selected) >= max_k:
                break
            add_mv(r[0])

        req = dict(
            board=bl, die1=d1, die2=d2,
            cube_value=cv, cube_owner=owners[ow],
            away1=a1, away2=a2, is_crawford=craw,
            jacoby=jac, beaver=bev, max_cube_value=cap,
        )
        mvs = eng.batch_rollout_checker(
            [req],
            level_code=1,
            n_trials_override=int(n_trials),
            n_threads=4,
            jacoby=jac,
            beaver=bev,
            seed=int(seed_base + shard_idx * 100003 + i * 97),
            max_cube_value=cap,
            filter_max_moves=2,
            filter_threshold=0.0,
            truncation_depth=int(trunc_depth),
            decision_ply=int(dply),
            late_ply=int(dply),
            late_threshold=20,
            truncation_ply=int(leaf_ply),
            force_boards=selected,
        )[0]

        for mv in mvs:
            if int(mv.eval_ply) != 0:
                continue
            mb = list(mv.board)
            cand_boards_all.append(mb)
            cand_eq_all.append(float(mv.equity))
            cand_se_all.append(float(mv.std_error))
            cand_is_exit_all.append(0 if in_same_fam(mb, fam) else 1)
        turn_offsets[i + 1] = len(cand_boards_all)

    return {
        "shard_idx": shard_idx,
        "turn_offsets": turn_offsets,
        "cand_boards": _np.array(cand_boards_all, dtype=_np.int8) if cand_boards_all else _np.zeros((0, 26), dtype=_np.int8),
        "cand_eq": _np.array(cand_eq_all, dtype=_np.float32),
        "cand_se": _np.array(cand_se_all, dtype=_np.float32),
        "cand_is_exit": _np.array(cand_is_exit_all, dtype=_np.uint8),
        "elapsed_s": _time.perf_counter() - t0,
    }


def main():
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=Path, default=OUT_DIR / "seeds_deep_bg_trunc72k.npz")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "deep_bg_checker_trunc72k.npz")
    parser.add_argument("--n-trials", type=int, default=144)
    parser.add_argument("--trunc-depth", type=int, default=5)
    parser.add_argument("--dply", type=int, default=1)
    parser.add_argument("--leaf-ply", type=int, default=1)
    parser.add_argument("--max-k", type=int, default=6)
    parser.add_argument("--shard-size", type=int, default=100)
    parser.add_argument("--max-workers", type=int, default=195)
    args = parser.parse_args()

    load_aws_creds_if_needed()
    from parallelizor import Parallelizor

    receipt = json.loads((ARTIFACTS_DIR / "aws_worker_image_v62.json").read_text(encoding="utf-8"))
    td_ref = receipt["ecs_task_definition"]
    print(f"Using AWS worker task definition: {td_ref} ({receipt['tag']})", flush=True)

    seeds = np.load(args.seeds)
    chk_boards = seeds["chk_boards"]
    chk_dice = seeds["chk_dice"]
    chk_fam = seeds["chk_fam"]
    chk_role = seeds["chk_role"]
    chk_has_cross = seeds["chk_has_cross"]
    chk_ctx = seeds["chk_ctx"]

    n_k = len(chk_boards)
    n_sh = (n_k + args.shard_size - 1) // args.shard_size
    args_list = []
    meta = []
    for s in range(n_sh):
        a, b = s * args.shard_size, min(n_k, (s + 1) * args.shard_size)
        payload = (
            s,
            2026121301,
            np.ascontiguousarray(chk_boards[a:b], dtype=np.int8),
            np.ascontiguousarray(chk_dice[a:b], dtype=np.int8),
            np.ascontiguousarray(chk_fam[a:b], dtype=np.uint8),
            np.ascontiguousarray(chk_ctx[a:b], dtype=np.int16),
            args.n_trials,
            args.trunc_depth,
            args.dply,
            args.leaf_ply,
            args.max_k,
        )
        args_list.append((payload,))
        meta.append((a, b))

    nw = min(max(1, (n_sh + 3) // 4), args.max_workers)
    pz = Parallelizor(
        max_workers=nw,
        vcpu=16,
        memory_gb=32,
        worker_procs=4,
        bgbot_threads=4,
        timeout=360,
        poll_interval=5,
        heartbeat_s=25,
        stale_claim_s=120,
        linger_s=10,
        task_definition=td_ref,
        run_label="deep-bg-trunc-crn-72k",
        backend="fargate",
        extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )

    t0 = time.perf_counter()
    print(
        f"\n[TRUNC-CRN] Launching {n_sh} shards ({n_k:,} turns, h={args.trunc_depth}, t={args.n_trials}, "
        f"d{args.dply}/l{args.leaf_ply}, max_k={args.max_k}, max_workers={nw} x 16 vCPU) ...",
        flush=True,
    )
    res_list = pz.run(_worker_trunc_crn_shard, args_list)
    dt_s = time.perf_counter() - t0
    n_ok = sum(1 for r in res_list if r.success and r.value is not None)
    print(f"[TRUNC-CRN] {n_ok}/{n_sh} shards succeeded in {dt_s:.1f}s wall", flush=True)
    if n_ok < n_sh - max(2, n_sh // 50):
        for r in res_list:
            if not r.success:
                print("  SAMPLE ERROR:", r.error, flush=True)
                break
        raise RuntimeError(f"Too many failed shards: {n_sh - n_ok}")

    ok_b, ok_d, ok_f, ok_r, ok_x, ok_c = [], [], [], [], [], []
    all_off = [0]
    cb_l, ce_l, cs_l, cx_l = [], [], [], []
    cursor = 0
    w_times = []
    for r, (a, b) in zip(res_list, meta):
        if not r.success or r.value is None:
            continue
        v = r.value
        w_times.append(float(v["elapsed_s"]))
        ok_b.append(chk_boards[a:b])
        ok_d.append(chk_dice[a:b])
        ok_f.append(chk_fam[a:b])
        ok_r.append(chk_role[a:b])
        ok_x.append(chk_has_cross[a:b])
        ok_c.append(chk_ctx[a:b])
        loc_off = v["turn_offsets"]
        for j in range(1, len(loc_off)):
            all_off.append(cursor + int(loc_off[j]))
        cursor += int(loc_off[-1])
        if len(v["cand_boards"]) > 0:
            cb_l.append(v["cand_boards"])
            ce_l.append(v["cand_eq"])
            cs_l.append(v["cand_se"])
            cx_l.append(v["cand_is_exit"])

    turn_offsets = np.array(all_off, dtype=np.int32)
    cand_boards = np.concatenate(cb_l, axis=0)
    cand_eq = np.concatenate(ce_l, axis=0)
    cand_se = np.concatenate(cs_l, axis=0)
    cand_is_exit = np.concatenate(cx_l, axis=0)
    avg_w = float(np.mean(w_times)) if w_times else 0.0
    print(
        f"[TRUNC-CRN] Valid turns={len(turn_offsets)-1:,}/{n_k:,} ({len(cand_boards):,} cands, "
        f"exit1={int(cand_is_exit.sum()):,}, med_se={float(np.median(cand_se)):.4f}, avg_shard={avg_w:.1f}s)",
        flush=True,
    )

    np.savez_compressed(
        args.out,
        boards=np.concatenate(ok_b, axis=0),
        dice=np.concatenate(ok_d, axis=0),
        fam=np.concatenate(ok_f, axis=0),
        role=np.concatenate(ok_r, axis=0),
        has_cross=np.concatenate(ok_x, axis=0),
        ctx=np.concatenate(ok_c, axis=0),
        turn_offsets=turn_offsets,
        cand_boards=cand_boards,
        cand_eq=cand_eq,
        cand_se=cand_se,
        cand_is_exit=cand_is_exit,
    )
    print(f"[TRUNC-CRN] Saved -> {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
