#!/usr/bin/env python3
"""Experiment 3: Multi-Ply (2P, 3P, 4P) & Truncated Rollout (1T, 2T) Shootout Across All Engines.

Compares accuracy AND wall-clock calculation time across evaluation levels (2P, 3P, 4P, 1T, 2T) for:
  1. Stage12_Janowski   : Traditional cubeless NN + Janowski cl2cf
  2. Stage12_Prod_2Nets : Stage 12 production cubeless NN + 2-net cube vig (falls back to Janowski in 2T)
  3. PCDOVN_Hybrid      : Hybrid probability-anchored OptionSpline16 (.pcfn)
  4. PureDirectCF_Full  : 100% probability-free, BearoffDB-free, Janowski-free DirectCubefulEngine (.dcfn),
                          propagating ONLY scalar float cubeful equities across 2P-4P and 1T-2T,
                          tested across all 4 ND/DT checker-trajectory bifurcation policies:
                            0 = SharedND
                            1 = BifurcateTop (depth-1 root roll bifurcation only)
                            3 = BifurcateMargin (margin = 0.005 equity regret gate)
                            2 = BifurcateAll (unconditional bifurcation at all plies)
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from common_utils import (
    ARTIFACTS_DIR,
    MAIN_BGSAGE,
    load_benchmark_file,
    native,
    read_jsonl_gz,
    resolve_bgsage_path,
    score_exact_benchmark,
)
from bgsage import BgBotAnalyzer
from bgsage.weights import WeightConfigPair
from direct_cubeful_model import score_direct_benchmark
from pcdovn_model import DATA_POP, RT_DIR


def load_engines():
    w12 = WeightConfigPair.from_model("stage12")
    pc_path = ARTIFACTS_DIR / "pcdovn_no_film.pcfn"
    w_pc = WeightConfigPair(
        paths=[w12.paths[0], w12.paths[1], str(pc_path)],
        hiddens=[64, 160],
        strategy_type="hybrid_funnel",
    )
    dcfn_full = ARTIFACTS_DIR / "puredirect_full.dcfn"
    assert dcfn_full.exists(), f"Missing {dcfn_full}; run exp_direct_cubeful.py first!"
    eng_direct = native.DirectCubefulEngine(w12.paths[0], w12.paths[1], str(dcfn_full))
    return w12, w_pc, eng_direct


def run_truncated_rollout_shootout(w12: WeightConfigPair, w_pc: WeightConfigPair, eng_direct) -> dict:
    """Evaluates 1T (72 trials, trunc-5) and 2T (360 trials, trunc-7) against held-out full
    cubeful rollouts on close cube decisions in match_2_4 and match_5_3.
    """
    te_rows = read_jsonl_gz(DATA_POP / "test/draw.jsonl.gz")
    test_bench = read_jsonl_gz(MAIN_BGSAGE / "experiments/cube_vig/artifacts/cube_vig_population_large/test/benchmark.jsonl.gz")
    state_key_by_id = {r["id"]: r["state_key"] for r in test_bench}
    plan_rows = read_jsonl_gz(RT_DIR / "plan.jsonl.gz")
    batch_rows = read_jsonl_gz(RT_DIR / "batches.jsonl.gz")
    plan_by_key = {(r["state"], r["scenario"], r["rep"]): r for r in plan_rows}
    grouped_rt = defaultdict(list)
    for b in batch_rows:
        pl = plan_by_key[(b["state"], b["scenario"], b["rep"])]
        grouped_rt[(b["state"], b["scenario"])].append((pl["can_offer"], b["payload"]))
    pooled_rt = {}
    for (st, scen), items in grouped_rt.items():
        legal = bool(items[0][0])
        parts = [x[1] for x in items]
        nd = float(np.mean([p["nd"] for p in parts]))
        dt = float(np.mean([p["dt"] for p in parts])) if legal else None
        offer = legal and (min(1.0, dt) > nd)
        cf = min(1.0, dt) if offer else nd
        pooled_rt[(st, scen)] = dict(cf=cf, nd=nd, dt=dt, double=offer, legal=legal)

    print("\n=== EXPERIMENT 3C: 1T & 2T TRUNCATED ROLLOUTS ON HELD-OUT MATCH ROLLOUTS (CLOSE CUBES) ===", flush=True)
    print(f"{'Scenario':10s} | {'Level':5s} | {'Engine':26s} | {'CF_RMSE':>8s} | {'ND_RMSE':>8s} | {'DT_RMSE':>8s} | {'DblDis':>7s} | {'TakDis':>7s} | {'Time':>6s}", flush=True)
    print("-" * 108, flush=True)

    out_3c = defaultdict(dict)
    for scen, a1, a2 in [("match_2_4", 2, 4), ("match_5_3", 5, 3)]:
        cands = []
        for r in te_rows:
            ref = pooled_rt[(state_key_by_id[r["id"]], scen)]
            if not ref["legal"] or ref["dt"] is None:
                continue
            gap = abs(min(1.0, ref["dt"]) - ref["nd"])
            if gap < 0.25:
                cands.append((gap, r, ref))
        cands.sort(key=lambda x: x[0])
        chosen = cands[:60]

        cf_t = np.array([x[2]["cf"] for x in chosen])
        nd_t = np.array([x[2]["nd"] for x in chosen])
        dt_t = np.array([x[2]["dt"] for x in chosen])
        dbl_t = np.array([x[2]["double"] for x in chosen])
        tak_t = dt_t <= 1.0
        inps_direct = [
            dict(board=r["board"], cube_value=int(r["cube_value"]), cube_owner=r["owner"], away1=a1, away2=a2, is_crawford=False)
            for _, r, _ in chosen
        ]

        for lvl in ["1T", "2T"]:
            eval_lvl = "truncated1" if lvl == "1T" else "truncated2"
            lvl_code = 1 if lvl == "1T" else 2

            def record_ro(ename: str, cds, el: float):
                cf_p = np.array([float(c.optimal_equity) for c in cds])
                nd_p = np.array([float(c.equity_nd) for c in cds])
                dt_p = np.array([float(c.equity_dt) for c in cds])
                dbl_p = np.array([bool(c.should_double) for c in cds])
                tak_p = np.array([bool(c.should_take) for c in cds])
                res_d = dict(
                    cf_rmse=float(np.sqrt(np.mean((cf_p - cf_t) ** 2))),
                    nd_rmse=float(np.sqrt(np.mean((nd_p - nd_t) ** 2))),
                    dt_rmse=float(np.sqrt(np.mean((dt_p - dt_t) ** 2))),
                    dbl_dis=int((dbl_p != dbl_t).sum()),
                    tak_dis=int((tak_p != tak_t).sum()),
                    n=len(chosen),
                    elapsed_s=el,
                )
                out_3c[f"{scen}_{lvl}"][ename] = res_d
                print(
                    f"{scen:10s} | {lvl:5s} | {ename:26s} | "
                    f"{res_d['cf_rmse']:8.5f} | {res_d['nd_rmse']:8.5f} | {res_d['dt_rmse']:8.5f} | "
                    f"{res_d['dbl_dis']:3d}/{len(chosen):3d} | {res_d['tak_dis']:3d}/{len(chosen):3d} | {el:5.2f}s",
                    flush=True,
                )

            for ename, wcfg, vig_mode in [
                ("Stage12_Prod_2Nets", w12,  "branch_net"),
                ("PCDOVN_Hybrid",      w_pc, "branch_net"),
            ]:
                t0 = time.perf_counter()
                an = BgBotAnalyzer(eval_level=eval_lvl, weights=wcfg, cube_vig=vig_mode, parallel_threads=6)
                cds = [
                    an.cube_action(
                        board=r["board"],
                        cube_value=int(r["cube_value"]),
                        cube_owner=r["owner"],
                        away1=a1,
                        away2=a2,
                        is_crawford=False,
                    )
                    for _, r, _ in chosen
                ]
                record_ro(ename, cds, time.perf_counter() - t0)

            # Probability-free PureDirectCF truncated rollout (parallelized across 6 C++ workers!)
            eng_direct.set_bifurcation_policy(0, 0.005)
            eng_direct.clear_search_cache()
            t0 = time.perf_counter()
            cds_dir = eng_direct.batch_rollout_cube(
                inps_direct, level_code=lvl_code, n_trials_override=0, n_threads=6, jacoby=False, beaver=False, seed=42
            )
            record_ro("PureDirectCF_ZeroProb", cds_dir, time.perf_counter() - t0)

    return dict(out_3c)


def main():
    native.set_analytic_long_met(True)
    w12, w_pc, eng_direct = load_engines()
    money_decs = load_benchmark_file(resolve_bgsage_path("data/money_benchmark/benchmark.json.gz"))
    match_decs = load_benchmark_file(resolve_bgsage_path("data/match_benchmark/5pt/benchmark.json.gz"))

    # Stratified 20% slices for 2-ply (3,659 match decs & 3,507 unlimited decs)
    match_20pct = match_decs[::5]
    money_20pct = money_decs[::5]

    print("=== EXPERIMENT 3A: 2-PLY MULTI-PLY PR & WALL-CLOCK + ND/DT BIFURCATION POLICIES ===", flush=True)
    print(f"{'Dataset':15s} | {'Engine / Policy':26s} | {'TotPR':>6s} | {'ChkPR':>6s} | {'CubePR':>6s} | {'DblPR':>6s} | {'TakPR':>6s} | {'Blund':>5s} | {'Time(s)':>7s}", flush=True)
    print("-" * 108, flush=True)

    res_2p = defaultdict(dict)
    for dname, dslice, is_m in [
        ("match5pt_20pct", match_20pct, True),
        ("money_20pct",    money_20pct, False),
    ]:
        for cname, wcfg, vig_mode, pol, marg in [
            ("Stage12_Janowski",      w12,  "janowski",   0, 0.003),
            ("Stage12_Prod_2Nets",    w12,  "branch_net", 0, 0.003),
            ("PCDOVN_Hybrid_Pol0",    w_pc, "branch_net", 0, 0.003),
            ("PCDOVN_Hybrid_BifTop",  w_pc, "branch_net", 1, 0.003),
        ]:
            native.set_nply_bifurcation_policy(pol, marg)
            if hasattr(native, "clear_cubeful_eval_cache"):
                native.clear_cubeful_eval_cache()
            r = score_exact_benchmark(dslice, wcfg, level="2ply", vig=vig_mode, is_match=is_m, n_threads=6)
            res_2p[dname][cname] = r
            print(
                f"{dname:15s} | {cname:26s} | "
                f"{r['total_pr']:6.3f} | {r['checker_pr']:6.3f} | {r['cube_pr']:6.3f} | "
                f"{r['double_pr']:6.3f} | {r['take_pr']:6.3f} | {r['blunders']:5d} | {r['elapsed_s']:6.2f}s",
                flush=True,
            )

        for cname, pol, marg in [
            ("PureDirectCF_Pol0_Shared", 0, 0.005),
            ("PureDirectCF_Pol1_BifTop", 1, 0.005),
            ("PureDirectCF_Pol3_Marg005", 3, 0.005),
            ("PureDirectCF_Pol2_BifAll", 2, 0.005),
        ]:
            eng_direct.set_bifurcation_policy(pol, marg)
            eng_direct.clear_search_cache()
            r = score_direct_benchmark(dslice, eng_direct, n_plies=2, is_match=is_m, n_threads=6)
            res_2p[dname][cname] = r
            print(
                f"{dname:15s} | {cname:26s} | "
                f"{r['total_pr']:6.3f} | {r['checker_pr']:6.3f} | {r['cube_pr']:6.3f} | "
                f"{r['double_pr']:6.3f} | {r['take_pr']:6.3f} | {r['blunders']:5d} | {r['elapsed_s']:6.2f}s",
                flush=True,
            )

    # Experiment 3B: 3-Ply & 4-Ply Depth Scaling & Bifurcation Pareto
    match_3p_slice = [d for d in match_20pct if d["kind"] == "cube"] + [d for d in match_20pct if d["kind"] == "checker"][:250]
    money_3p_cubes = [d for d in money_decs if d["kind"] == "cube" and d["cube_owner"] != "opponent"][::4]
    match_4p_cubes = [d for d in match_20pct if d["kind"] == "cube" and not d.get("is_crawford", False)][:160]

    print("\n=== EXPERIMENT 3B: 3-PLY & 4-PLY DEPTH SCALING & BIFURCATION PARETO ===", flush=True)
    print(f"{'Dataset_Level':17s} | {'Engine / Policy':26s} | {'TotPR':>6s} | {'CubePR':>6s} | {'DblPR':>6s} | {'TakPR':>6s} | {'Blund':>5s} | {'Time(s)':>7s}", flush=True)
    print("-" * 102, flush=True)

    res_deep = defaultdict(dict)
    for tag, dslice, n_p, lvl_str, is_m in [
        ("match5pt_3ply",   match_3p_slice, 3, "3ply", True),
        ("money_cube_3ply", money_3p_cubes, 3, "3ply", False),
        ("match_cube_4ply", match_4p_cubes, 4, "4ply", True),
    ]:
        for cname, wcfg, vig_mode, pol, marg in [
            ("Stage12_Janowski",   w12,  "janowski",   0, 0.003),
            ("Stage12_Prod_2Nets", w12,  "branch_net", 0, 0.003),
            ("PCDOVN_Hybrid_Pol0", w_pc, "branch_net", 0, 0.003),
        ]:
            native.set_nply_bifurcation_policy(pol, marg)
            if hasattr(native, "clear_cubeful_eval_cache"):
                native.clear_cubeful_eval_cache()
            r = score_exact_benchmark(dslice, wcfg, level=lvl_str, vig=vig_mode, is_match=is_m, n_threads=6)
            res_deep[tag][cname] = r
            print(
                f"{tag:17s} | {cname:26s} | "
                f"{r['total_pr']:6.3f} | {r['cube_pr']:6.3f} | "
                f"{r['double_pr']:6.3f} | {r['take_pr']:6.3f} | {r['blunders']:5d} | {r['elapsed_s']:6.2f}s",
                flush=True,
            )

        for cname, pol, marg in [
            ("PureDirectCF_Pol0_Shared",  0, 0.005),
            ("PureDirectCF_Pol1_BifTop",  1, 0.005),
            ("PureDirectCF_Pol3_Marg005", 3, 0.005),
            ("PureDirectCF_Pol2_BifAll",  2, 0.005),
        ]:
            eng_direct.set_bifurcation_policy(pol, marg)
            eng_direct.clear_search_cache()
            r = score_direct_benchmark(dslice, eng_direct, n_plies=n_p, is_match=is_m, n_threads=6)
            res_deep[tag][cname] = r
            print(
                f"{tag:17s} | {cname:26s} | "
                f"{r['total_pr']:6.3f} | {r['cube_pr']:6.3f} | "
                f"{r['double_pr']:6.3f} | {r['take_pr']:6.3f} | {r['blunders']:5d} | {r['elapsed_s']:6.2f}s",
                flush=True,
            )

    native.set_nply_bifurcation_policy(0, 0.003)
    eng_direct.set_bifurcation_policy(0, 0.005)

    # Experiment 3C: 1T and 2T Truncated Rollouts
    res_rollout = run_truncated_rollout_shootout(w12, w_pc, eng_direct)

    out_all = dict(exp3a_2ply=dict(res_2p), exp3b_deep_ply=dict(res_deep), exp3c_truncated_rollout=res_rollout)
    out_p = ARTIFACTS_DIR / "exp3_search_rollout_results.json"
    out_p.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 3 results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
