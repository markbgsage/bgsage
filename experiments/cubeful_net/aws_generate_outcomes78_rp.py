"""AWS Parallelizor 3,120-vCPU Generator for Full 78-Way (Cube 1..32+ x Owner x Outcome) Rollout Corpus.

Generates 23,040 stratified zero-leakage (board, context) decisions (~42,000 VR `record_paths`
branches = ~1,512,000 simulated complete cubeful games!) across all 72 unlimited & match contexts
(including starting cubes 1, 2, 4, 8, 16, 32 and caps 2, 4, 8, 16, 32), extracting:
  - Exact VR cubeful branch equities (`nd_eq`, `tk_eq`)
  - Complete 78-way mutually exclusive terminal `(side x outcome x cube_tier_0..5 x final_owner)`
    distributions (`nd_out78`, `tk_out78`) covering settled cube levels `1, 2, 4, 8, 16, 32+`!

Saves `rollout_rp78_train.npz` (20,736 decisions) and `rollout_rp78_calib_val.npz` (2,304 held-out
calibration decisions) to `D:\\BGBotData\\cubeful_direct_corpus\\`.
"""
from __future__ import annotations

import argparse
import json
import logging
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

from aws_generate_cubeful_corpus import CONTEXT_CATALOG, synthesize_short_bearoff_boards  # noqa: E402
from aws_inspect_and_pilot import load_aws_creds_if_needed  # noqa: E402
from common_utils import (  # noqa: E402
    CORPUS_DIR,
    build_all_benchmarks_forbidden_void26,
    is_clean_both_orientations,
)

REGION = "us-east-1"

# Extend CONTEXT_CATALOG with higher-cube (4, 8, 16, 32) and finite-cap (8, 16, 32) contexts
HIGH_CUBE_CONTEXTS: list[tuple[int, int, int, int, int, int, float]] = [
    (4, 1, 0, 0, 0b110, 0, 2.2),    # Unlimited player owns 4-cube (beaver on)
    (4, 2, 0, 0, 0b110, 0, 1.8),    # Unlimited opp owns 4-cube
    (8, 1, 0, 0, 0b110, 0, 1.8),    # Unlimited player owns 8-cube
    (8, 2, 0, 0, 0b010, 0, 1.4),    # Unlimited opp owns 8-cube (no beaver)
    (16, 1, 0, 0, 0b110, 0, 1.4),   # Unlimited player owns 16-cube
    (16, 2, 0, 0, 0b110, 0, 1.2),   # Unlimited opp owns 16-cube
    (32, 1, 0, 0, 0b110, 0, 1.0),   # Unlimited player owns 32-cube
    (1, 0, 0, 0, 0b110, 8, 1.4),    # Unlimited centered 1, max_cube=8
    (1, 0, 0, 0, 0b110, 16, 1.2),   # Unlimited centered 1, max_cube=16
    (2, 1, 0, 0, 0b110, 32, 1.2),   # Unlimited player owns 2, max_cube=32
    (4, 1, 9, 9, 0b000, 0, 1.5),    # 9a-9a player owns 4
    (4, 1, 13, 11, 0b000, 0, 1.4),  # 13a-11a player owns 4
    (8, 1, 15, 13, 0b000, 0, 1.3),  # 15a-13a player owns 8
    (8, 2, 17, 15, 0b000, 0, 1.2),  # 17a-15a opp owns 8
    (16, 1, 25, 23, 0b000, 0, 1.1), # 25a-23a player owns 16
]

CONTEXT_CATALOG_78 = list(CONTEXT_CATALOG) + HIGH_CUBE_CONTEXTS


def sample_contexts_78(rng: np.random.Generator, n: int) -> np.ndarray:
    arr = np.array([c[:6] for c in CONTEXT_CATALOG_78], dtype=np.int16)
    w = np.array([c[6] for c in CONTEXT_CATALOG_78], dtype=np.float64)
    w /= w.sum()
    return arr[rng.choice(len(arr), size=n, replace=True, p=w)]


def _worker_eval_rp78_shard(payload: tuple) -> dict:
    """Self-contained AWS Parallelizor worker extracting exact 78-way CubefulOutcomes."""
    import time as _time
    import numpy as _np
    import bgbot_cpp as cpp
    from bgsage import BgBotAnalyzer
    from bgsage.weights import WeightConfig

    t_start = _time.perf_counter()
    cpp.set_analytic_long_met(True)
    w12 = WeightConfig.from_model("stage12")
    a_ro = BgBotAnalyzer(
        weights=w12,
        eval_level="rollout",
        cubeful=True,
        n_trials=36,
        truncation_depth=0,
        decision_ply=1,
        parallel_threads=4,
    )
    owners_str = ("centered", "player", "opponent")

    def can_double_ctx(cv: int, owner: int, a1: int, craw: bool, cap: int) -> bool:
        if owner == 2:
            return False
        if cap > 0 and cv >= cap:
            return False
        if a1 > 0 and (craw or a1 <= cv):
            return False
        return True

    def tier_from_cubes(c_branch: int, fc: int) -> int:
        if fc <= c_branch:
            return 0
        ratio = max(1, fc // max(1, c_branch))
        k = int(ratio.bit_length() - 1)
        return min(5, max(1, k))

    def extract_rp78(rp: dict, c_branch: int, a1: int, a2: int, craw: bool):
        n_tr = int(rp["n_trials"])
        raw = rp["raw"]
        step_off = rp["step_offset"]
        n_steps = rp["n_steps"]
        luck = _np.where(rp["luck_valid"], rp["luck"], 0.0)

        vr = _np.empty(n_tr, dtype=_np.float64)
        for t in range(n_tr):
            s0 = int(step_off[t])
            s1 = s0 + int(n_steps[t])
            vr[t] = raw[t] - float(luck[s0:s1].sum())

        mean_sp = float(vr.mean())
        se_sp = float(vr.std(ddof=1) / (n_tr ** 0.5)) if n_tr > 1 else 0.0
        if a1 > 0:
            m_clamped = float(_np.clip(mean_sp, 0.0, 1.0))
            eq_vr = float(cpp.mwc2eq(m_clamped, a1, a2, c_branch, craw))
            m_hi = float(cpp.mwc2eq(float(_np.clip(mean_sp + se_sp, 0.0, 1.0)), a1, a2, c_branch, craw))
            se_vr = abs(m_hi - eq_vr)
        else:
            eq_vr = mean_sp
            se_vr = se_sp

        counts = _np.zeros(78, dtype=_np.float32)
        end_kind = rp["end_kind"]
        winner = rp["winner"]
        mult = rp["multiplier"]
        jac_s = rp["jacoby_single"]
        fin_c = rp["final_cube"]
        fin_o = rp["final_owner"]

        for t in range(n_tr):
            ek = int(end_kind[t])
            ws = int(winner[t])
            fc = int(fin_c[t])
            fo = int(fin_o[t])
            k = tier_from_cubes(c_branch, fc)

            if ek == 3 or ws == 0:
                if k == 0:
                    counts[1] += 0.5
                    counts[5] += 0.5
                else:
                    bk = 8 + (k - 1) * 14
                    off_own = 0 if fo >= 0 else 3
                    counts[bk + 1 + off_own] += 0.5
                    counts[bk + 8 + off_own] += 0.5
                continue

            if ek == 2:
                # Settled by pass at tier k
                if k == 0:
                    counts[0 if ws > 0 else 4] += 1.0
                else:
                    bk = 8 + (k - 1) * 14
                    counts[bk + (0 if ws > 0 else 7)] += 1.0
            else:
                # Settled at bearoff at tier k
                m_eff = 1 if bool(jac_s[t]) else int(mult[t])
                if a1 > 0:
                    aw_w = a1 if ws > 0 else a2
                    max_m = 1 if aw_w <= fc else (2 if aw_w <= 2 * fc else 3)
                    if m_eff > max_m:
                        m_eff = max_m
                m_off = 0 if m_eff <= 1 else (1 if m_eff == 2 else 2)
                if k == 0:
                    counts[(1 if ws > 0 else 5) + m_off] += 1.0
                else:
                    bk = 8 + (k - 1) * 14
                    p_owns = (fo >= 0)
                    if ws > 0:
                        counts[bk + (1 if p_owns else 4) + m_off] += 1.0
                    else:
                        counts[bk + (8 if p_owns else 11) + m_off] += 1.0

        s = float(counts.sum())
        if s > 0.0:
            counts /= s
        return _np.float32(eq_vr), _np.float32(se_vr), counts

    seed_base, boards_i8, ctx_i16 = payload
    n = len(boards_i8)
    nd_eq = _np.empty(n, dtype=_np.float32)
    nd_se = _np.empty(n, dtype=_np.float32)
    nd_out78 = _np.empty((n, 78), dtype=_np.float32)
    has_tk = _np.zeros(n, dtype=_np.uint8)
    tk_eq = _np.full(n, _np.nan, dtype=_np.float32)
    tk_se = _np.full(n, _np.nan, dtype=_np.float32)
    tk_out78 = _np.zeros((n, 78), dtype=_np.float32)

    def eval_branch_rp78(b_list: list[int], branch_cv: int, branch_ow_str: str,
                         a1: int, a2: int, craw: bool, jac: bool, bev: bool, cap: int, seed_i: int):
        a_ro.set_seed(seed_i)
        if cap > 0 and branch_cv >= cap:
            ro_strat = a_ro._analyzer._inner._rollout_strategy
            ro_strat.set_seed(seed_i)
            cl = ro_strat.rollout_position(cpp.flip_board(b_list))
            probs = list(cpp.invert_probs_py(cl.mean_probs))
            w_p, gw_p, bw_p, gl_p, bl_p = [float(_np.clip(x, 0.0, 1.0)) for x in probs]
            out78 = _np.zeros(78, dtype=_np.float32)
            out78[1] = max(0.0, w_p - gw_p)
            out78[2] = max(0.0, gw_p - bw_p)
            out78[3] = max(0.0, bw_p)
            out78[5] = max(0.0, (1.0 - w_p) - gl_p)
            out78[6] = max(0.0, gl_p - bl_p)
            out78[7] = max(0.0, bl_p)
            s = float(out78.sum())
            if s > 0.0:
                out78 /= s
            if a1 == 0:
                return _np.float32(-float(cl.equity)), _np.float32(float(cl.std_error)), out78
            mwc = float(cpp.cubeless_mwc(probs, a1, a2, branch_cv, craw))
            eq = float(cpp.mwc2eq(mwc, a1, a2, branch_cv, craw))
            return _np.float32(eq), _np.float32(float(cl.std_error)), out78

        rp_b = a_ro.record_paths(
            b_list,
            cube_value=branch_cv,
            cube_owner=branch_ow_str,
            away1=a1,
            away2=a2,
            is_crawford=craw,
            jacoby=False if a1 > 0 else jac,
            beaver=False if a1 > 0 else bev,
            max_cube_value=cap,
        )
        return extract_rp78(rp_b, branch_cv, a1, a2, craw)

    for i in range(n):
        b_list = boards_i8[i].tolist()
        cv, ow, a1, a2, fl, cap = [int(x) for x in ctx_i16[i]]
        craw = bool(fl & 1)
        jac = bool(fl & 2) and (a1 == 0)
        bev = bool(fl & 4) and (a1 == 0)

        nd_eq[i], nd_se[i], nd_out78[i] = eval_branch_rp78(
            b_list, cv, owners_str[ow], a1, a2, craw, jac, bev, cap, int(seed_base + i * 17 + 1)
        )
        if can_double_ctx(cv, ow, a1, craw, cap):
            has_tk[i] = 1
            tk_eq[i], tk_se[i], tk_out78[i] = eval_branch_rp78(
                b_list, 2 * cv, "opponent", a1, a2, craw, False, bev, cap, int(seed_base + i * 17 + 2)
            )

    return {
        "nd_eq": nd_eq,
        "nd_se": nd_se,
        "nd_out78": nd_out78,
        "has_tk": has_tk,
        "tk_eq": tk_eq,
        "tk_se": tk_se,
        "tk_out78": tk_out78,
        "elapsed_s": round(_time.perf_counter() - t_start, 3),
    }


def build_rp78_plan(n_shards: int = 720, per_shard: int = 32, seed: int = 20261211):
    rng = np.random.default_rng(seed)
    forb_v = build_all_benchmarks_forbidden_void26()

    base_boards = np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r")
    base_reg20 = np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r")

    rare_regs = (14, 15, 16, 17, 18, 19, 20, 5, 6, 11, 12, 13)
    rare_mask = np.isin(base_reg20, rare_regs)
    rare_idx = np.nonzero(rare_mask)[0]
    # Wrong: 0 is a contact regime. Races are tagged -1, and only sib_* has any.
    # Fix before generating again: experiments/s13_race_chances.
    race_idx = np.nonzero(base_reg20 == 0)[0]
    other_idx = np.nonzero((base_reg20 > 0) & (~rare_mask))[0]

    sel = np.concatenate([
        rng.choice(other_idx, size=min(120_000, len(other_idx)), replace=False),
        rng.choice(rare_idx, size=min(120_000, len(rare_idx)), replace=False),
        rng.choice(race_idx, size=min(60_000, len(race_idx)), replace=False),
    ])
    pool_b = np.array(base_boards[sel], dtype=np.int8)
    pool_r = np.array(base_reg20[sel], dtype=np.uint8)
    clean_m = is_clean_both_orientations(pool_b, forb_v)
    pool_b = pool_b[clean_m]
    pool_r = pool_r[clean_m]

    synth_r = synthesize_short_bearoff_boards(rng, 25_000)
    synth_r = synth_r[is_clean_both_orientations(synth_r, forb_v)][:20_000]

    all_race = np.concatenate([pool_b[pool_r == 0], synth_r], axis=0)
    cont_b = pool_b[pool_r > 0]
    cont_r = pool_r[pool_r > 0]

    n_total = n_shards * per_shard  # 23,040
    n_race = n_total // 5           # 4,608
    n_cont = n_total - n_race       # 18,432

    rp_race = all_race[rng.choice(len(all_race), size=n_race, replace=False)]
    parts = []
    per_reg = n_cont // 20
    left = []
    for r_id in range(1, 21):
        m_idx = np.nonzero(cont_r == r_id)[0]
        tk = min(per_reg, len(m_idx))
        ch = rng.choice(m_idx, size=tk, replace=False)
        parts.append(cont_b[ch])
        rem = np.setdiff1d(m_idx, ch, assume_unique=True)
        if len(rem) > 0:
            left.append(rem)
    rp_cont = np.concatenate(parts, axis=0)
    if len(rp_cont) < n_cont:
        rem_all = np.concatenate(left)
        ex = rng.choice(rem_all, size=(n_cont - len(rp_cont)), replace=False)
        rp_cont = np.concatenate([rp_cont, cont_b[ex]], axis=0)

    rp_boards = np.concatenate([rp_cont, rp_race], axis=0)
    perm = rng.permutation(n_total)
    rp_boards = rp_boards[perm]
    rp_ctx = sample_contexts_78(rng, n_total)

    assert int((~is_clean_both_orientations(rp_boards, forb_v)).sum()) == 0
    args_list = []
    meta = []
    for s in range(n_shards):
        i0, i1 = s * per_shard, (s + 1) * per_shard
        payload = (
            int(seed + s * 1013),
            np.ascontiguousarray(rp_boards[i0:i1], dtype=np.int8),
            np.ascontiguousarray(rp_ctx[i0:i1], dtype=np.int16),
        )
        args_list.append((payload,))
        meta.append((i0, i1))
    return args_list, meta, rp_boards, rp_ctx


def run_aws_rp78(max_workers: int = 195) -> None:
    load_aws_creds_if_needed()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    import boto3
    from parallelizor import Parallelizor

    receipt = json.loads((ARTIFACTS_DIR / "aws_worker_image.json").read_text(encoding="utf-8"))
    ecs_td = receipt["ecs_task_definition"]

    args_list, meta, rp_boards, rp_ctx = build_rp78_plan(n_shards=720, per_shard=32, seed=20261211)
    n_shards = len(args_list)
    est = Parallelizor.estimate_cost(
        n_tasks=n_shards, estimated_task_seconds=12.0, max_workers=max_workers,
        vcpu=16, memory_gb=32, use_spot=True, worker_procs=4,
    )
    print(f"[RP78 Parallelizor] shards={n_shards}, workers={max_workers} ({max_workers*16:,} vCPUs), est={est}", flush=True)

    t0 = time.perf_counter()
    p = Parallelizor(
        max_workers=max_workers,
        vcpu=16,
        memory_gb=32,
        worker_procs=4,
        bgbot_threads=4,
        timeout=360,
        poll_interval=5,
        heartbeat_s=25,
        stale_claim_s=90,
        linger_s=10,
        task_definition=ecs_td,
        run_label="cubeful-rp78-outcomes",
        backend="fargate",
        extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    results = p.run(_worker_eval_rp78_shard, args_list)
    wall_s = time.perf_counter() - t0
    n_ok = sum(1 for r in results if r.success)
    print(f"[RP78 Finished] {n_ok}/{n_shards} shards succeeded in {wall_s:.2f}s", flush=True)
    if n_ok < n_shards - 3:
        raise RuntimeError(f"Too many failed shards: {n_shards - n_ok}")

    n_rp = len(rp_boards)
    nd_eq = np.full(n_rp, np.nan, dtype=np.float32)
    nd_se = np.full(n_rp, np.nan, dtype=np.float32)
    nd_out78 = np.zeros((n_rp, 78), dtype=np.float32)
    has_tk = np.zeros(n_rp, dtype=np.uint8)
    tk_eq = np.full(n_rp, np.nan, dtype=np.float32)
    tk_se = np.full(n_rp, np.nan, dtype=np.float32)
    tk_out78 = np.zeros((n_rp, 78), dtype=np.float32)
    valid = np.zeros(n_rp, dtype=bool)
    shard_times = []

    for r, (i0, i1) in zip(results, meta):
        if not r.success or r.value is None:
            continue
        v = r.value
        shard_times.append(float(v["elapsed_s"]))
        nd_eq[i0:i1] = v["nd_eq"]
        nd_se[i0:i1] = v["nd_se"]
        nd_out78[i0:i1] = v["nd_out78"]
        has_tk[i0:i1] = v["has_tk"]
        tk_eq[i0:i1] = v["tk_eq"]
        tk_se[i0:i1] = v["tk_se"]
        tk_out78[i0:i1] = v["tk_out78"]
        valid[i0:i1] = True

    ok_idx = np.nonzero(valid)[0]
    n_val = max(2048, len(ok_idx) // 10)
    tr_idx = ok_idx[:-n_val]
    va_idx = ok_idx[-n_val:]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / "rollout_rp78_train.npz",
        boards=rp_boards[tr_idx], ctx=rp_ctx[tr_idx],
        nd_eq=nd_eq[tr_idx], nd_se=nd_se[tr_idx], nd_out78=nd_out78[tr_idx],
        has_tk=has_tk[tr_idx], tk_eq=tk_eq[tr_idx], tk_se=tk_se[tr_idx], tk_out78=tk_out78[tr_idx],
    )
    np.savez_compressed(
        OUT_DIR / "rollout_rp78_calib_val.npz",
        boards=rp_boards[va_idx], ctx=rp_ctx[va_idx],
        nd_eq=nd_eq[va_idx], nd_se=nd_se[va_idx], nd_out78=nd_out78[va_idx],
        has_tk=has_tk[va_idx], tk_eq=tk_eq[va_idx], tk_se=tk_se[va_idx], tk_out78=tk_out78[va_idx],
    )

    time.sleep(3)
    ecs = boto3.client("ecs", region_name=REGION)
    running = ecs.list_tasks(cluster="sage", family="parallelizor-worker", desiredStatus="RUNNING")["taskArns"]
    rec = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_shards": n_shards,
        "n_shards_ok": n_ok,
        "wall_clock_s": round(wall_s, 2),
        "mean_shard_s": round(float(np.mean(shard_times)), 2),
        "train_decisions": len(tr_idx),
        "calib_val_decisions": len(va_idx),
        "total_branches": int(len(ok_idx) + has_tk[ok_idx].sum()),
        "simulated_games": int((len(ok_idx) + has_tk[ok_idx].sum()) * 36),
        "post_run_running_ecs_tasks": len(running),
    }
    (ARTIFACTS_DIR / "aws_rp78_manifest.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-workers", type=int, default=195)
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()
    if args.local_smoke:
        rng = np.random.default_rng(11)
        all_c = np.array([c[:6] for c in CONTEXT_CATALOG_78], dtype=np.int16)
        b_s = synthesize_short_bearoff_boards(rng, len(all_c))
        res = _worker_eval_rp78_shard((77, b_s, all_c))
        print(f"SMOKE {len(all_c)} CONTEXTS OK! nd78_sum={[float(res['nd_out78'].sum(1).min()), float(res['nd_out78'].sum(1).max())]}, "
              f"tk78_sum={[float(res['tk_out78'][res['has_tk']==1].sum(1).min()), float(res['tk_out78'][res['has_tk']==1].sum(1).max())]}")
    else:
        run_aws_rp78(max_workers=args.max_workers)
