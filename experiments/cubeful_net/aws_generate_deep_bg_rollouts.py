"""AWS Parallelizor Generator for Deep Backgame + Exit1 Cubeful VR Rollout Corpus.

Runs Stage 13 (DCFN v6.2, dply=2) VR cubeful rollouts across 2,400-2,880 vCPUs on
AWS Fargate Spot (parallelizor-worker:cubeful-20261212):
  1. Cube decision shards (60,000 roots -> 300 shards of 200):
     Exact fused ND + DT VR cubeful rollouts (n_trials=36, dply=2) + exact 78-way outcomes.
     Also preserves source 5,184-path cubeless rollout probs5 where present.
  2. Checker turn CRN shards (36,000 turns -> 360 shards of 100):
     Selects top-4 candidates (union of S13 2P top-3 + forced best stay-in-regime &
     best exit1 boundary-crossing move whenever both exist!) and runs Common Random
     Numbers (CRN) VR cubeful rollouts (n_trials=36, dply=2) across all selected moves!

Outputs:
  D:\\BGBotData\\cubeful_deep_bg_corpus\\deep_bg_cube_ro.npz
  D:\\BGBotData\\cubeful_deep_bg_corpus\\deep_bg_checker_crn_ro.npz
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

REGION = "us-east-1"


def _worker_cube_ro_shard(payload: tuple) -> dict:
    """Runs fused S13 v6.2 dply=2 VR cubeful cube rollouts on a shard of deep-BG boards."""
    import time as _time
    import numpy as _np
    import bgbot_cpp as cpp
    from bgsage.weights import WeightConfigPair

    t0 = _time.perf_counter()
    cpp.set_analytic_long_met(True)
    w13 = WeightConfigPair.from_model("stage13")
    eng = cpp.DirectCubefulEngine(w13.weight_paths_list[0])
    owners = ("centered", "player", "opponent")

    shard_idx, seed_base, boards_i8, ctx_i16, n_trials, dply = payload
    n = len(boards_i8)

    nd_eq = _np.empty(n, dtype=_np.float32)
    nd_se = _np.empty(n, dtype=_np.float32)
    nd_out78 = _np.empty((n, 78), dtype=_np.float32)
    has_dt = _np.zeros(n, dtype=_np.uint8)
    dt_eq = _np.full(n, _np.nan, dtype=_np.float32)
    dt_se = _np.full(n, _np.nan, dtype=_np.float32)
    dt_out78 = _np.zeros((n, 78), dtype=_np.float32)
    is_beaver = _np.zeros(n, dtype=_np.uint8)

    # Group by (jacoby, beaver, max_cube) so batch_rollout_cube gets exact rule flags
    groups: dict[tuple[bool, bool, int], list[int]] = {}
    for i in range(n):
        fl = int(ctx_i16[i, 4])
        a1 = int(ctx_i16[i, 2])
        a2 = int(ctx_i16[i, 3])
        is_m = (a1 > 0) or (a2 > 0)
        jac = False if is_m else bool(fl & 2)
        bev = False if is_m else bool(fl & 4)
        cap = int(ctx_i16[i, 5])
        groups.setdefault((jac, bev, cap), []).append(i)

    for (jac, bev, cap), idxs in groups.items():
        reqs = []
        for idx in idxs:
            cv = int(ctx_i16[idx, 0])
            ow = int(ctx_i16[idx, 1])
            a1 = int(ctx_i16[idx, 2])
            a2 = int(ctx_i16[idx, 3])
            craw = bool(int(ctx_i16[idx, 4]) & 1)
            reqs.append(dict(
                board=boards_i8[idx].tolist(),
                cube_value=cv,
                cube_owner=owners[ow],
                away1=a1,
                away2=a2,
                is_crawford=craw,
                jacoby=jac,
                beaver=bev,
                max_cube_value=cap,
            ))
        res_list = eng.batch_rollout_cube(
            reqs,
            level_code=0,
            n_trials_override=int(n_trials),
            n_threads=4,
            jacoby=jac,
            beaver=bev,
            seed=int(seed_base + shard_idx * 100003 + (1 if jac else 0) * 17 + (1 if bev else 0) * 31),
            max_cube_value=cap,
            truncation_depth=0,
            decision_ply=int(dply),
            late_ply=int(dply),
        )
        for idx, cd in zip(idxs, res_list):
            nd_eq[idx] = float(cd.equity_nd)
            nd_se[idx] = float(cd.equity_nd_se)
            nd_out78[idx] = _np.asarray(cd.outcomes_nd.probs78, dtype=_np.float32)
            ow = int(ctx_i16[idx, 1])
            cv = int(ctx_i16[idx, 0])
            a1 = int(ctx_i16[idx, 2])
            craw = bool(int(ctx_i16[idx, 4]) & 1)
            can_d = (ow != 2) and (cap == 0 or cv < cap) and (a1 == 0 or (not craw and a1 > cv))
            if can_d and _np.isfinite(float(cd.equity_dt)):
                has_dt[idx] = 1
                dt_eq[idx] = float(cd.equity_dt)
                dt_se[idx] = float(cd.equity_dt_se)
                dt_out78[idx] = _np.asarray(cd.outcomes_dt.probs78, dtype=_np.float32)
                is_beaver[idx] = 1 if bool(cd.is_beaver) else 0

    return {
        "shard_idx": shard_idx,
        "nd_eq": nd_eq,
        "nd_se": nd_se,
        "nd_out78": nd_out78,
        "has_dt": has_dt,
        "dt_eq": dt_eq,
        "dt_se": dt_se,
        "dt_out78": dt_out78,
        "is_beaver": is_beaver,
        "elapsed_s": _time.perf_counter() - t0,
    }


def _worker_checker_crn_shard(payload: tuple) -> dict:
    """Runs S13 v6.2 dply=2 CRN VR cubeful checker rollouts on top-K + stay/exit candidates."""
    import time as _time
    import numpy as _np
    import bgbot_cpp as cpp
    from bgsage.weights import WeightConfigPair

    t0 = _time.perf_counter()
    cpp.set_analytic_long_met(True)
    w13 = WeightConfigPair.from_model("stage13")
    eng = cpp.DirectCubefulEngine(w13.weight_paths_list[0])
    owners = ("centered", "player", "opponent")

    shard_idx, seed_base, boards_i8, dice_i8, fam_u8, ctx_i16, n_trials, dply, max_k = payload
    n = len(boards_i8)

    # Lightweight pure-Python family check matching backgame_benchmark predicates
    def _flip_b(b):
        return [b[25]] + [-b[25 - i] for i in range(1, 25)] + [b[0]]

    def _p1_is_snake(b):
        # 4+ contiguous points in 13..24 (p1's outer/opp home) trapping >=1 opp checker behind
        pm = 0
        for pt in range(13, 25):
            if b[pt] >= 2:
                pm |= (1 << (pt - 13))
        if ((pm & (pm >> 1)) & ((pm & (pm >> 1)) >> 2)) == 0:
            return False
        # check any opp checker ahead of prime (opp moves 1->24, trapped means opp idx < prime start)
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

        # Quick 2-ply screen with S13 v6.2 to select top candidates + forced best stay & exit!
        rows_2p, _ = eng.checker_play_fast(
            bl, d1, d2, cv, owners[ow], a1, a2, craw, jac, bev, cap,
            2, 10, 0.25, None, 4,
        )
        if len(rows_2p) < 2:
            turn_offsets[i + 1] = len(cand_boards_all)
            continue

        # Build diverse forced candidate set up to max_k (always including top-2, best stay, best exit!)
        selected = []
        seen_t = set()

        def add_mv(mb):
            t = tuple(mb)
            if t not in seen_t and len(selected) < max_k:
                seen_t.add(t)
                selected.append(mb)

        # Top-2 by 2P
        for r in rows_2p[:2]:
            add_mv(r[0])
        # Best stay-in-family and best exit-family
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
        # Fill remaining slots up to max_k with next best 2P moves
        for r in rows_2p[2:]:
            if len(selected) >= max_k:
                break
            add_mv(r[0])

        req = dict(
            board=bl,
            die1=d1,
            die2=d2,
            cube_value=cv,
            cube_owner=owners[ow],
            away1=a1,
            away2=a2,
            is_crawford=craw,
            jacoby=jac,
            beaver=bev,
            max_cube_value=cap,
        )
        mvs = eng.batch_rollout_checker(
            [req],
            level_code=0,
            n_trials_override=int(n_trials),
            n_threads=4,
            jacoby=jac,
            beaver=bev,
            seed=int(seed_base + shard_idx * 100003 + i * 97),
            max_cube_value=cap,
            filter_max_moves=int(max_k),
            filter_threshold=10.0,
            truncation_depth=0,
            decision_ply=int(dply),
            late_ply=int(dply),
            force_boards=selected,
        )[0]

        sel_set = {tuple(x) for x in selected}
        for mv in mvs:
            mb = list(mv.board)
            if tuple(mb) not in sel_set:
                continue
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
    parser.add_argument("--mode", choices=["both", "cube", "checker", "pilot"], default="both")
    parser.add_argument("--n-trials", type=int, default=36)
    parser.add_argument("--dply", type=int, default=2)
    parser.add_argument("--max-k", type=int, default=4)
    parser.add_argument("--max-workers", type=int, default=195)
    args = parser.parse_args()

    load_aws_creds_if_needed()
    from parallelizor import Parallelizor

    receipt = json.loads((ARTIFACTS_DIR / "aws_worker_image_v62.json").read_text(encoding="utf-8"))
    td_ref = receipt["ecs_task_definition"]
    print(f"Using AWS worker task definition: {td_ref} ({receipt['tag']})", flush=True)

    seeds = np.load(OUT_DIR / "seeds_deep_bg.npz")
    cube_boards = seeds["cube_boards"]
    cube_probs5 = seeds["cube_probs5"]
    cube_fam = seeds["cube_fam"]
    cube_role = seeds["cube_role"]
    cube_ctx = seeds["cube_ctx"]

    chk_boards = seeds["chk_boards"]
    chk_dice = seeds["chk_dice"]
    chk_fam = seeds["chk_fam"]
    chk_role = seeds["chk_role"]
    chk_has_cross = seeds["chk_has_cross"]
    chk_ctx = seeds["chk_ctx"]

    if args.mode == "pilot":
        cube_boards = cube_boards[:40]
        cube_probs5 = cube_probs5[:40]
        cube_fam = cube_fam[:40]
        cube_role = cube_role[:40]
        cube_ctx = cube_ctx[:40]
        chk_boards = chk_boards[:20]
        chk_dice = chk_dice[:20]
        chk_fam = chk_fam[:20]
        chk_role = chk_role[:20]
        chk_has_cross = chk_has_cross[:20]
        chk_ctx = chk_ctx[:20]

    def make_pz(n_shards: int, label: str, timeout_s: int = 360) -> Parallelizor:
        nw = min(max(1, (n_shards + 3) // 4), args.max_workers)
        return Parallelizor(
            max_workers=nw,
            vcpu=16,
            memory_gb=32,
            worker_procs=4,
            bgbot_threads=4,
            timeout=timeout_s,
            poll_interval=5,
            heartbeat_s=25,
            stale_claim_s=120,
            linger_s=10,
            task_definition=td_ref,
            run_label=label,
            backend="fargate",
            extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )

    # --- 1. Cube Decision VR Rollouts ---
    if args.mode in ("both", "cube", "pilot"):
        shard_sz = 10 if args.mode == "pilot" else 80
        n_c = len(cube_boards)
        n_sh = (n_c + shard_sz - 1) // shard_sz
        args_list = []
        meta = []
        for s in range(n_sh):
            a, b = s * shard_sz, min(n_c, (s + 1) * shard_sz)
            payload = (
                s,
                2026121201,
                np.ascontiguousarray(cube_boards[a:b], dtype=np.int8),
                np.ascontiguousarray(cube_ctx[a:b], dtype=np.int16),
                args.n_trials,
                args.dply,
            )
            args_list.append((payload,))
            meta.append((a, b))

        t0 = time.perf_counter()
        pz = make_pz(n_sh, "deep-bg-cube-ro", timeout_s=420)
        print(f"\n[CUBE] Launching {n_sh} shards ({n_c:,} boards, n_trials={args.n_trials}, dply={args.dply}, max_workers={pz.max_workers} x 16 vCPU) ...", flush=True)
        res_list = pz.run(_worker_cube_ro_shard, args_list)
        dt_s = time.perf_counter() - t0
        n_ok = sum(1 for r in res_list if r.success and r.value is not None)
        print(f"[CUBE] {n_ok}/{n_sh} shards succeeded in {dt_s:.1f}s wall", flush=True)
        if n_ok < n_sh - max(2, n_sh // 50):
            for r in res_list:
                if not r.success:
                    print("  SAMPLE ERROR:", r.error, flush=True)
                    break
            raise RuntimeError(f"Too many failed cube shards: {n_sh - n_ok}")

        nd_eq = np.full(n_c, np.nan, dtype=np.float32)
        nd_se = np.full(n_c, np.nan, dtype=np.float32)
        nd_out78 = np.zeros((n_c, 78), dtype=np.float32)
        has_dt = np.zeros(n_c, dtype=np.uint8)
        dt_eq = np.full(n_c, np.nan, dtype=np.float32)
        dt_se = np.full(n_c, np.nan, dtype=np.float32)
        dt_out78 = np.zeros((n_c, 78), dtype=np.float32)
        is_beaver = np.zeros(n_c, dtype=np.uint8)
        valid = np.zeros(n_c, dtype=bool)
        w_times = []
        for r, (a, b) in zip(res_list, meta):
            if not r.success or r.value is None:
                continue
            v = r.value
            w_times.append(float(v["elapsed_s"]))
            nd_eq[a:b] = v["nd_eq"]
            nd_se[a:b] = v["nd_se"]
            nd_out78[a:b] = v["nd_out78"]
            has_dt[a:b] = v["has_dt"]
            dt_eq[a:b] = v["dt_eq"]
            dt_se[a:b] = v["dt_se"]
            dt_out78[a:b] = v["dt_out78"]
            is_beaver[a:b] = v["is_beaver"]
            valid[a:b] = True

        ok = np.nonzero(valid)[0]
        avg_w = float(np.mean(w_times)) if w_times else 0.0
        print(f"[CUBE] Valid={len(ok):,}/{n_c:,} (avg shard={avg_w:.1f}s, mean_nd_se={float(np.nanmean(nd_se[ok])):.4f}, dt_valid={int(has_dt[ok].sum()):,}, beavers={int(is_beaver[ok].sum()):,})", flush=True)

        if args.mode != "pilot":
            c_out = OUT_DIR / "deep_bg_cube_ro.npz"
            np.savez_compressed(
                c_out,
                boards=cube_boards[ok],
                probs5=cube_probs5[ok],
                fam=cube_fam[ok],
                role=cube_role[ok],
                ctx=cube_ctx[ok],
                nd_eq=nd_eq[ok],
                nd_se=nd_se[ok],
                nd_out78=nd_out78[ok],
                has_dt=has_dt[ok],
                dt_eq=dt_eq[ok],
                dt_se=dt_se[ok],
                dt_out78=dt_out78[ok],
                is_beaver=is_beaver[ok],
            )
            print(f"[CUBE] Saved -> {c_out} ({c_out.stat().st_size / 1e6:.2f} MB)", flush=True)

    # --- 2. Checker Turn CRN VR Rollouts ---
    if args.mode in ("both", "checker", "pilot"):
        shard_sz = 5 if args.mode == "pilot" else 50
        n_k = len(chk_boards)
        n_sh = (n_k + shard_sz - 1) // shard_sz
        args_list = []
        meta = []
        for s in range(n_sh):
            a, b = s * shard_sz, min(n_k, (s + 1) * shard_sz)
            payload = (
                s,
                2026121299,
                np.ascontiguousarray(chk_boards[a:b], dtype=np.int8),
                np.ascontiguousarray(chk_dice[a:b], dtype=np.int8),
                np.ascontiguousarray(chk_fam[a:b], dtype=np.uint8),
                np.ascontiguousarray(chk_ctx[a:b], dtype=np.int16),
                args.n_trials,
                args.dply,
                args.max_k,
            )
            args_list.append((payload,))
            meta.append((a, b))

        t0 = time.perf_counter()
        pz = make_pz(n_sh, "deep-bg-checker-crn-ro", timeout_s=480)
        print(f"\n[CHECKER] Launching {n_sh} shards ({n_k:,} turns, max_k={args.max_k}, n_trials={args.n_trials}, dply={args.dply}, max_workers={pz.max_workers} x 16 vCPU) ...", flush=True)
        res_list = pz.run(_worker_checker_crn_shard, args_list)
        dt_s = time.perf_counter() - t0
        n_ok = sum(1 for r in res_list if r.success and r.value is not None)
        print(f"[CHECKER] {n_ok}/{n_sh} shards succeeded in {dt_s:.1f}s wall", flush=True)
        if n_ok < n_sh - max(2, n_sh // 50):
            for r in res_list:
                if not r.success:
                    print("  SAMPLE ERROR:", r.error, flush=True)
                    break
            raise RuntimeError(f"Too many failed checker shards: {n_sh - n_ok}")

        # Stitch variable-length turn offsets cleanly (keeping only succeeded shards!)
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
        print(f"[CHECKER] Valid turns={len(turn_offsets)-1:,}/{n_k:,} ({len(cand_boards):,} CRN candidate rollouts, exit1={int(cand_is_exit.sum()):,}, avg shard={avg_w:.1f}s)", flush=True)

        if args.mode != "pilot":
            k_out = OUT_DIR / "deep_bg_checker_crn_ro.npz"
            np.savez_compressed(
                k_out,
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
            print(f"[CHECKER] Saved -> {k_out} ({k_out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
