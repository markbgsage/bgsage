"""Step 5: Comprehensive Benchmark & 78-Way (Cube 1..32+) CubefulOutcomes Calibration Audit Across All Levels (1P, 2P, 3P, 4P, 1T, 2T).

Evaluates our end-to-end trained, 100% pure-neural, zero-BearoffDB, zero-cubeless-probability
`DirectCubefulEngine` v3 (`PureDirectCF_v3_E2E`, 78-way Cube 1..32+ outcomes) against Stage 12
(`Stage12_Janowski` & `Stage12_Prod_2Nets`):

  1. 78-Way CubefulOutcomes Calibration Audit (`2,304` held-out `record_paths` rollout decisions = ~4,130 branches = ~148,680 games)
     covering settled cube levels `1, 2, 4, 8, 16, 32+`, final cube ownership (`centered`, `player`, `opponent`),
     expected final cube E[C], and game outcomes + Intuitive 1..32+ Analytics Showcase.
  2. Held-Out 5-Setting Rollout Suite (`20,000` evaluations across `money_on`, `money_off`, `match_2_4`, `match_5_3`, `match_3_7`).
  3. All 8 Official 1P PR & Wall-Clock Suites (`47,190` decisions: `money_17.5k` with Contact vs Pure-Race/Bearoff split,
     `match5pt_18.3k` with Contact vs Pure-Race/Bearoff split, `pasko_2.6k`, `snake` [with PR & PR(RO)],
     `snake_broad` [with PR & PR(RO)], `21_backgame`, `containment`, `massive_bg`).
  4. Multi-Ply (2P, 3P, 4P) & Truncated Rollout (1T, 2T) Accuracy & Wall-Clock Speed Shootout.
  5. Long-Match (>25-away) Analytic MET Evaluation.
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

from common_utils import (  # noqa: E402
    ARTIFACTS_DIR,
    MAIN_BGSAGE,
    load_benchmark_file,
    native,
    read_jsonl_gz,
    resolve_bgsage_path,
    score_exact_benchmark,
)
from bgsage import BgBotAnalyzer  # noqa: E402
from bgsage.direct_cubeful import CUBE_LABELS, IntuitiveCubefulAnalytics  # noqa: E402
from bgsage.weights import WeightConfigPair  # noqa: E402
from direct_cubeful_v2_model import OUTCOME78_NAMES, score_direct_v2_benchmark  # noqa: E402
from exp_direct_cubeful import run_long_match_direct, score_5setting_rollouts_mixed  # noqa: E402
from pcdovn_model import DATA_POP, RT_DIR  # noqa: E402

AWS_CORPUS_DIR = Path(r"D:\BGBotData\cubeful_direct_corpus")


def _base_cube_slot(cv: int) -> int:
    if cv <= 1:
        return 0
    if cv <= 2:
        return 1
    if cv <= 4:
        return 2
    if cv <= 8:
        return 3
    if cv <= 16:
        return 4
    return 5


def _p78_to_abs_cube_and_owner(p78: np.ndarray, start_cv: np.ndarray, start_ow: np.ndarray) -> dict[str, np.ndarray]:
    """Projects [N, 78] relative-tier joint outcomes onto exact absolute cube {1,2,4,8,16,32+},
    final cube ownership {centered, player, opponent}, E[Cube], and game outcome marginals.
    """
    n = len(p78)
    base_slots = np.array([_base_cube_slot(int(c)) for c in start_cv], dtype=np.int32)

    rel_tier = np.zeros((n, 6), dtype=np.float64)
    rel_tier[:, 0] = p78[:, :8].sum(axis=1)
    for k in range(1, 6):
        b = 8 + (k - 1) * 14
        rel_tier[:, k] = p78[:, b : b + 14].sum(axis=1)

    abs_cube = np.zeros((n, 6), dtype=np.float64)
    for k in range(6):
        slots_k = np.minimum(5, base_slots + k)
        np.add.at(abs_cube, (np.arange(n), slots_k), rel_tier[:, k])

    own_ctr = np.where(start_ow == 0, rel_tier[:, 0], 0.0)
    own_ply = np.where(start_ow == 1, rel_tier[:, 0], 0.0).copy()
    own_opp = np.where(start_ow == 2, rel_tier[:, 0], 0.0).copy()
    for k in range(1, 6):
        b = 8 + (k - 1) * 14
        own_ply += p78[:, b + 0] + p78[:, b + 1 : b + 4].sum(axis=1) + p78[:, b + 8 : b + 11].sum(axis=1)
        own_opp += p78[:, b + 7] + p78[:, b + 4 : b + 7].sum(axis=1) + p78[:, b + 11 : b + 14].sum(axis=1)

    cube_vals = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0], dtype=np.float64)
    exp_cube = (abs_cube * cube_vals[None, :]).sum(axis=1)
    exp_turns = (rel_tier * np.arange(6, dtype=np.float64)[None, :]).sum(axis=1)

    win_pass = p78[:, 0].copy()
    loss_pass = p78[:, 4].copy()
    win_single = p78[:, 1].copy()
    win_gam_only = p78[:, 2].copy()
    win_bg = p78[:, 3].copy()
    loss_single = p78[:, 5].copy()
    loss_gam_only = p78[:, 6].copy()
    loss_bg = p78[:, 7].copy()
    for k in range(1, 6):
        b = 8 + (k - 1) * 14
        win_pass += p78[:, b + 0]
        loss_pass += p78[:, b + 7]
        win_single += p78[:, b + 1] + p78[:, b + 4]
        win_gam_only += p78[:, b + 2] + p78[:, b + 5]
        win_bg += p78[:, b + 3] + p78[:, b + 6]
        loss_single += p78[:, b + 8] + p78[:, b + 11]
        loss_gam_only += p78[:, b + 9] + p78[:, b + 12]
        loss_bg += p78[:, b + 10] + p78[:, b + 13]

    win_tot = win_pass + win_single + win_gam_only + win_bg
    loss_tot = loss_pass + loss_single + loss_gam_only + loss_bg
    return {
        "cube_1": abs_cube[:, 0],
        "cube_2": abs_cube[:, 1],
        "cube_4": abs_cube[:, 2],
        "cube_8": abs_cube[:, 3],
        "cube_16": abs_cube[:, 4],
        "cube_32+": abs_cube[:, 5],
        "cube_ge_4": abs_cube[:, 2:].sum(axis=1),
        "cube_ge_8": abs_cube[:, 3:].sum(axis=1),
        "cube_ge_16": abs_cube[:, 4:].sum(axis=1),
        "expected_final_cube": exp_cube,
        "expected_cube_turns": exp_turns,
        "final_owner_centered": own_ctr,
        "final_owner_player": own_ply,
        "final_owner_opponent": own_opp,
        "win_total": win_tot,
        "win_by_pass": win_pass,
        "win_at_bearoff": win_tot - win_pass,
        "loss_by_pass": loss_pass,
        "loss_at_bearoff": loss_tot - loss_pass,
        "realized_gammon_win": win_gam_only + win_bg,
        "realized_bg_win": win_bg,
        "realized_gammon_loss": loss_gam_only + loss_bg,
        "realized_bg_loss": loss_bg,
    }


def audit_cubeful_outcomes_calibration(eng) -> dict:
    """Evaluates predicted 78-way (Cube 1..32+) CubefulOutcomes vs empirical Monte-Carlo record_paths
    frequencies on the 2,304 held-out validation rollout decisions (~4,130 branches = ~148,680 simulated games).
    """
    print("\n=== PART 1: 78-WAY (CUBE 1..32+) CUBEFUL OUTCOMES CALIBRATION AUDIT (2,304 HELD-OUT DECISIONS / ~149K GAMES) ===", flush=True)
    va = np.load(AWS_CORPUS_DIR / "rollout_rp78_calib_val.npz")
    boards = va["boards"]
    ctx = va["ctx"]
    nd_out78_true = va["nd_out78"]
    has_tk = va["has_tk"]
    tk_out78_true = va["tk_out78"]
    nd_eq_true = va["nd_eq"]
    tk_eq_true = va["tk_eq"]

    owners_str = ("centered", "player", "opponent")
    inps_nd = []
    inps_tk = []
    tk_idx = []
    start_cvs = []
    start_ows = []
    for i in range(len(boards)):
        cv, ow, a1, a2, fl, cap = [int(x) for x in ctx[i]]
        b_l = boards[i].tolist()
        craw = bool(fl & 1)
        jac = bool(fl & 2) and (a1 == 0)
        bev = bool(fl & 4) and (a1 == 0)
        inps_nd.append(dict(
            board=b_l, cube_value=cv, cube_owner=owners_str[ow],
            away1=a1, away2=a2, is_crawford=craw, jacoby=jac, beaver=bev, max_cube_value=cap,
        ))
        start_cvs.append(cv)
        start_ows.append(ow)
        if has_tk[i] == 1:
            tk_idx.append(i)
            inps_tk.append(dict(
                board=b_l, cube_value=2 * cv, cube_owner="opponent",
                away1=a1, away2=a2, is_crawford=craw, jacoby=False, beaver=bev, max_cube_value=cap,
            ))

    cds_nd = eng.batch_cube_action(inps_nd, n_plies=1, n_threads=8)
    cds_tk = eng.batch_cube_action(inps_tk, n_plies=1, n_threads=8) if inps_tk else []

    pred_p78_list = [np.array(c.outcomes_nd.probs78, dtype=np.float64) for c in cds_nd]
    true_p78_list = [nd_out78_true[i].astype(np.float64) for i in range(len(boards))]
    pred_eq_list = [float(c.equity_nd) for c in cds_nd]
    true_eq_list = [float(nd_eq_true[i]) for i in range(len(boards))]

    for c_tk, ii in zip(cds_tk, tk_idx):
        cv_tk = 2 * int(ctx[ii, 0])
        pred_p78_list.append(np.array(c_tk.outcomes_nd.probs78, dtype=np.float64))
        true_p78_list.append(tk_out78_true[ii].astype(np.float64))
        pred_eq_list.append(float(c_tk.equity_nd))
        true_eq_list.append(float(tk_eq_true[ii]))
        start_cvs.append(cv_tk)
        start_ows.append(2)

    P_pred = np.stack(pred_p78_list, axis=0)
    P_true = np.stack(true_p78_list, axis=0)
    eq_pred = np.array(pred_eq_list)
    eq_true = np.array(true_eq_list)
    scv_arr = np.array(start_cvs, dtype=np.int32)
    sow_arr = np.array(start_ows, dtype=np.int32)

    # Verify exact 78-way probability simplex invariant
    max_sum_err = float(np.max(np.abs(P_pred.sum(axis=1) - 1.0)))
    min_prob = float(np.min(P_pred))
    assert max_sum_err < 1e-5 and min_prob >= 0.0

    eps = 1e-7
    kl_per_row = np.sum(P_true * (np.log(np.clip(P_true, eps, 1.0)) - np.log(np.clip(P_pred, eps, 1.0))), axis=1)
    brier_78 = float(np.mean(np.sum((P_pred - P_true) ** 2, axis=1)))
    eq_mae = float(np.mean(np.abs(eq_pred - eq_true)))
    eq_rmse = float(np.sqrt(np.mean((eq_pred - eq_true) ** 2)))

    m_pred = _p78_to_abs_cube_and_owner(P_pred, scv_arr, sow_arr)
    m_true = _p78_to_abs_cube_and_owner(P_true, scv_arr, sow_arr)

    # Also verify exact C++ cube_probs / expected_final_cube match Python projection on ND branches!
    cpp_c6 = np.array([c.outcomes_nd.cube_probs for c in cds_nd], dtype=np.float64)
    py_c6 = np.stack([m_pred[f"cube_{lbl}"][: len(cds_nd)] for lbl in CUBE_LABELS], axis=1)
    assert float(np.max(np.abs(cpp_c6 - py_c6))) < 1e-5, "C++ vs Python cube_probs mismatch!"

    print(f"  Branches audited: {len(P_pred):,} (~{len(P_pred)*36:,} simulated games) | "
          f"Branch Eq MAE={eq_mae:.4f} RMSE={eq_rmse:.4f} | 78-Way KL={float(kl_per_row.mean()):.4f} | Brier78={brier_78:.4f}",
          flush=True)
    print(f"  {'Outcome / Cube Metric':24s} | {'Mean Pred':>10s} | {'Mean MC':>10s} | {'Bias':>9s} | {'Corr(r)':>8s}", flush=True)
    print("  " + "-" * 73, flush=True)

    macro_stats = {}
    for gname in m_pred:
        gp = m_pred[gname]
        gt = m_true[gname]
        mp = float(gp.mean())
        mt = float(gt.mean())
        bias = mp - mt
        corr = float(np.corrcoef(gp, gt)[0, 1]) if np.std(gt) > 1e-6 and np.std(gp) > 1e-6 else 1.0
        macro_stats[gname] = {
            "mean_pred": round(mp, 5),
            "mean_mc": round(mt, 5),
            "bias": round(bias, 5),
            "corr": round(corr, 4),
        }
        is_scalar = gname in ("expected_final_cube", "expected_cube_turns")
        if is_scalar:
            print(f"  {gname:24s} | {mp:10.4f} | {mt:10.4f} | {bias:+9.4f} | {corr:8.4f}", flush=True)
        else:
            print(f"  {gname:24s} | {mp*100:9.2f}% | {mt*100:9.2f}% | {bias*100:+8.2f}% | {corr:8.4f}", flush=True)

    # Showcase 7 canonical positions across 1..32+ cube levels
    start_b = [0, 2,0,0,0,0,-5, 0,-3,0,0,0,5, -5,0,0,0,3,0, 5,0,0,0,0,-2, 0]
    blitz_b = [1, -2,2,2,3,2,3, 0,0,0,0,0,2, -3,0,0,0,0,0, 1,-3,-3,-3,-2,0, 0]
    bear_b  = [0, 0,1,2,1,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,-1,-1,-2,-1,0, 0]

    showcase_specs = [
        ("Opening_Unlimited_JacobyOn",   start_b, 1, "centered", 0,  0,  False, True,  True),
        ("Opening_Unlimited_JacobyOff",  start_b, 1, "centered", 0,  0,  False, False, False),
        ("Unlimited_PlayerOwns4_Beaver", start_b, 4, "player",   0,  0,  False, False, True),
        ("LongMatch_25a23a_PlayerOwns8", start_b, 8, "player",   25, 23, False, False, False),
        ("Opening_Match_4a2a_GammonGo",  start_b, 1, "centered", 4,  2,  False, False, False),
        ("Blitz_DoubleWindow_Unlimited", blitz_b, 1, "centered", 0,  0,  False, True,  True),
        ("ShortBearoff_4v5_NoBearoffDB", bear_b,  1, "centered", 3,  3,  False, False, False),
    ]
    showcase = {}
    print("\n  --- Intuitive 1..32+ CubefulOutcomes Showcase (2P) ---", flush=True)
    for label, bd, cv, ow, a1, a2, cr, jac, bev in showcase_specs:
        cd1 = eng.cube_action(bd, cv, ow, a1, a2, cr, jac, bev, 0, 1)
        cd2 = eng.cube_action(bd, cv, ow, a1, a2, cr, jac, bev, 0, 2)
        an_opt = IntuitiveCubefulAnalytics.from_cpp(cd2.outcomes_optimal)
        showcase[label] = {
            "1P_eq": {"nd": round(float(cd1.equity_nd), 4), "dt": round(float(cd1.equity_dt), 4), "opt": round(float(cd1.optimal_equity), 4)},
            "2P_eq": {"nd": round(float(cd2.equity_nd), 4), "dt": round(float(cd2.equity_dt), 4), "opt": round(float(cd2.optimal_equity), 4)},
            "should_double_2P": bool(cd2.should_double),
            "should_take_2P": bool(cd2.should_take),
            "expected_final_cube_2P": round(an_opt.expected_final_cube, 4),
            "cube_probs_2P": {lbl: round(an_opt.cube_probs[k], 4) for k, lbl in enumerate(CUBE_LABELS)},
            "final_owner_2P": {
                "centered": round(an_opt.final_owner_centered, 4),
                "player": round(an_opt.final_owner_player, 4),
                "opponent": round(an_opt.final_owner_opponent, 4),
            },
            "formatted_summary_2P": an_opt.format_summary(),
        }
        c_str = " ".join(f"{lbl}:{an_opt.cube_probs[k]*100:4.1f}%" for k, lbl in enumerate(CUBE_LABELS))
        print(
            f"  {label:30s} | 2P ND={cd2.equity_nd:+.3f} DT={cd2.equity_dt:+.3f} Dbl={cd2.should_double!s:5s} | "
            f"E[C]={an_opt.expected_final_cube:5.2f} | [{c_str}]",
            flush=True,
        )

    print("\n  --- Full Formatted Table Sample (`Unlimited_PlayerOwns4_Beaver`, 2P) ---", flush=True)
    print(showcase["Unlimited_PlayerOwns4_Beaver"]["formatted_summary_2P"], flush=True)

    return {
        "n_branches": len(P_pred),
        "branch_eq_mae": round(eq_mae, 5),
        "branch_eq_rmse": round(eq_rmse, 5),
        "kl_78": round(float(kl_per_row.mean()), 5),
        "brier_78": round(brier_78, 5),
        "max_simplex_sum_err": max_sum_err,
        "per_class_mean_pred": {OUTCOME78_NAMES[k]: round(float(P_pred[:, k].mean()), 5) for k in range(78)},
        "per_class_mean_mc": {OUTCOME78_NAMES[k]: round(float(P_true[:, k].mean()), 5) for k in range(78)},
        "macro_calibration": macro_stats,
        "showcase": showcase,
    }


def run_truncated_rollout_comparison(w12: WeightConfigPair, eng_v3) -> dict:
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

    print("\n=== PART 4C: 1T & 2T TRUNCATED ROLLOUTS ON HELD-OUT MATCH ROLLOUTS (CLOSE CUBES) ===", flush=True)
    print(f"{'Scenario':10s} | {'Level':5s} | {'Engine':26s} | {'CF_RMSE':>8s} | {'ND_RMSE':>8s} | {'DT_RMSE':>8s} | {'DblDis':>7s} | {'TakDis':>7s} | {'Time':>6s}", flush=True)
    print("-" * 108, flush=True)

    out_ro = defaultdict(dict)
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

            def rec(ename: str, cds, el: float):
                cf_p = np.array([float(c.optimal_equity) for c in cds])
                nd_p = np.array([float(c.equity_nd) for c in cds])
                dt_p = np.array([float(c.equity_dt) for c in cds])
                dbl_p = np.array([bool(c.should_double) for c in cds])
                tak_p = np.array([bool(c.should_take) for c in cds])
                res_d = dict(
                    cf_rmse=round(float(np.sqrt(np.mean((cf_p - cf_t) ** 2))), 5),
                    nd_rmse=round(float(np.sqrt(np.mean((nd_p - nd_t) ** 2))), 5),
                    dt_rmse=round(float(np.sqrt(np.mean((dt_p - dt_t) ** 2))), 5),
                    dbl_dis=int((dbl_p != dbl_t).sum()),
                    tak_dis=int((tak_p != tak_t).sum()),
                    n=len(chosen),
                    elapsed_s=round(el, 3),
                )
                out_ro[f"{scen}_{lvl}"][ename] = res_d
                print(
                    f"{scen:10s} | {lvl:5s} | {ename:26s} | "
                    f"{res_d['cf_rmse']:8.5f} | {res_d['nd_rmse']:8.5f} | {res_d['dt_rmse']:8.5f} | "
                    f"{res_d['dbl_dis']:3d}/{len(chosen):3d} | {res_d['tak_dis']:3d}/{len(chosen):3d} | {el:5.2f}s",
                    flush=True,
                )

            t0 = time.perf_counter()
            an = BgBotAnalyzer(eval_level=eval_lvl, weights=w12, cube_vig="branch_net", parallel_threads=6)
            cds_s12 = [
                an.cube_action(
                    board=r["board"], cube_value=int(r["cube_value"]), cube_owner=r["owner"],
                    away1=a1, away2=a2, is_crawford=False,
                )
                for _, r, _ in chosen
            ]
            rec("Stage12_Prod_2Nets", cds_s12, time.perf_counter() - t0)

            eng_v3.set_bifurcation_policy(1, 0.005)
            eng_v3.clear_search_cache()
            t0 = time.perf_counter()
            cds_v3 = eng_v3.batch_rollout_cube(
                inps_direct, level_code=lvl_code, n_trials_override=0, n_threads=6, jacoby=False, beaver=False, seed=42,
            )
            rec("PureDirectCF_v3_E2E", cds_v3, time.perf_counter() - t0)

    return dict(out_ro)


def main() -> None:
    t_all = time.perf_counter()
    native.set_analytic_long_met(True)

    w12 = WeightConfigPair.from_model("stage12")
    race_v3 = ARTIFACTS_DIR / "direct_v2_race.hnfl"
    cont_v3 = ARTIFACTS_DIR / "direct_v2_contact.hnfl"
    dcfn_v3 = ARTIFACTS_DIR / "direct_v2_cubeful.dcfn"
    assert race_v3.exists() and cont_v3.exists() and dcfn_v3.exists(), "Run train_e2e_direct_cubeful.py first!"

    eng_v3 = native.DirectCubefulEngine(str(race_v3), str(cont_v3), str(dcfn_v3))
    eng_v3.set_bifurcation_policy(1, 0.005)  # Default Policy 1: BifurcateTop

    # Verify strict zero-cubeless-probability invariant & 78-way cube 1..32+ outputs on C++ objects
    sample_cd = eng_v3.cube_action([0, 2,0,0,0,0,-5, 0,-3,0,0,0,5, -5,0,0,0,3,0, 5,0,0,0,0,-2, 0])
    assert not hasattr(sample_cd, "probs") and not hasattr(sample_cd, "cubeless_equity")
    assert hasattr(sample_cd, "outcomes_nd") and len(sample_cd.outcomes_optimal.probs78) == 78
    assert len(sample_cd.outcomes_optimal.cube_probs) == 6

    # 1. 78-Way (Cube 1..32+) CubefulOutcomes Calibration & Showcase
    calib_res = audit_cubeful_outcomes_calibration(eng_v3)

    # 2. Held-Out 5-Setting Rollout Suite (20,000 evaluations)
    s12_list = [
        ("Stage12_Janowski",   w12, "janowski"),
        ("Stage12_Prod_2Nets", w12, "branch_net"),
    ]
    direct_list = [
        ("PureDirectCF_v3_E2E", eng_v3),
    ]
    ro_5set = score_5setting_rollouts_mixed(s12_list, direct_list)

    # 3. Official 1-Ply PR & Wall-Clock Across All 8 Suites (47,190 decisions, including `snake`!)
    money_decs = load_benchmark_file(resolve_bgsage_path("data/money_benchmark/benchmark.json.gz"))
    match_decs = load_benchmark_file(resolve_bgsage_path("data/match_benchmark/5pt/benchmark.json.gz"))
    suites = [
        ("money_17.5k",    money_decs, False),
        ("match5pt_18.3k", match_decs, True),
        ("pasko_2.6k",     load_benchmark_file(resolve_bgsage_path("data/pasko_money_benchmark/benchmark.json.gz")), False),
        ("snake",          load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/snake rollout.jsonl")), False),
        ("snake_broad",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/snake broad rollout.jsonl")), False),
        ("21_backgame",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/21 backgame rollout.jsonl")), False),
        ("containment",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/containment rollout.jsonl")), False),
        ("massive_bg",     load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/massive backgame rollout.jsonl")), False),
    ]

    print("\n=== PART 3: OFFICIAL 1-PLY PR & WALL-CLOCK ACROSS ALL 8 SUITES (PURE NEURAL NO-BEAROFFDB vs STAGE 12) ===", flush=True)
    print(f"{'Suite':15s} | {'Engine':24s} | {'TotPR':>6s} | {'PR(RO)':>6s} | {'ChkPR':>6s} | {'ContPR':>6s} | {'RacePR':>6s} | {'CubePR':>6s} | {'Blund':>5s} | {'Time':>5s}", flush=True)
    print("-" * 124, flush=True)

    pr_1p = defaultdict(dict)
    for sname, sdecs, is_m in suites:
        for mname, wcfg, vig_mode in s12_list:
            r = score_exact_benchmark(sdecs, wcfg, level="1ply", vig=vig_mode, is_match=is_m, n_threads=6)
            pr_1p[sname][mname] = r
            ro_s = f"{r['pr_rollout_graded']:6.2f}" if r.get("pr_rollout_graded") is not None else "  -   "
            print(
                f"{sname:15s} | {mname:24s} | {r['total_pr']:6.3f} | {ro_s:>6s} | {r['checker_pr']:6.3f} | "
                f"{'  -   ':>6s} | {'  -   ':>6s} | "
                f"{(r['cube_pr'] or 0.0):6.3f} | "
                f"{r['blunders']:5d} | {r['elapsed_s']:4.2f}s",
                flush=True,
            )
        for cname, canon_flag in [("PureDirectCF_v3_E2E", True), ("PureDirectCF_v3_Parent1P", False)]:
            if not canon_flag and sname not in ("money_17.5k", "match5pt_18.3k"):
                continue
            eng_v3.set_canonical_1ply(canon_flag)
            r = score_direct_v2_benchmark(sdecs, eng_v3, level="1P", is_match=is_m, n_threads=6)
            pr_1p[sname][cname] = r
            ro_s = f"{r['pr_rollout_graded']:6.2f}" if r.get("pr_rollout_graded") is not None else "  -   "
            c_str = f"{r['checker_contact_pr']:6.3f}" if r["checker_contact_pr"] is not None else "  -   "
            r_str = f"{r['checker_race_pr']:6.3f}" if r["checker_race_pr"] is not None else "  -   "
            print(
                f"{sname:15s} | {cname:24s} | {r['total_pr']:6.3f} | {ro_s:>6s} | {r['checker_pr']:6.3f} | "
                f"{c_str:>6s} | {r_str:>6s} | "
                f"{(r['cube_pr'] or 0.0):6.3f} | "
                f"{r['blunders']:5d} | {r['elapsed_s']:4.2f}s",
                flush=True,
            )
    eng_v3.set_canonical_1ply(True)

    # 4A. 2-Ply Multi-Ply PR & Wall-Clock (20% stratified slices: 3,659 match & 3,507 unlimited)
    match_20pct = match_decs[::5]
    money_20pct = money_decs[::5]

    print("\n=== PART 4A: 2-PLY MULTI-PLY PR & WALL-CLOCK (PURE NEURAL NO-BEAROFFDB vs STAGE 12) ===", flush=True)
    print(f"{'Dataset':15s} | {'Engine':24s} | {'TotPR':>6s} | {'ChkPR':>6s} | {'ContPR':>6s} | {'RacePR':>6s} | {'CubePR':>6s} | {'Blund':>5s} | {'Time(s)':>7s}", flush=True)
    print("-" * 112, flush=True)

    pr_2p = defaultdict(dict)
    for dname, dslice, is_m in [("match5pt_20pct", match_20pct, True), ("money_20pct", money_20pct, False)]:
        for cname, wcfg, vig_mode in s12_list:
            native.set_nply_bifurcation_policy(0, 0.003)
            r = score_exact_benchmark(dslice, wcfg, level="2ply", vig=vig_mode, is_match=is_m, n_threads=6)
            pr_2p[dname][cname] = r
            print(
                f"{dname:15s} | {cname:24s} | {r['total_pr']:6.3f} | {r['checker_pr']:6.3f} | "
                f"{'  -   ':>6s} | {'  -   ':>6s} | {r['cube_pr']:6.3f} | {r['blunders']:5d} | {r['elapsed_s']:6.2f}s",
                flush=True,
            )
        for pol_name, pol in [("PureDirectCF_v3_BifTop", 1), ("PureDirectCF_v3_Shared", 0)]:
            eng_v3.set_bifurcation_policy(pol, 0.005)
            r = score_direct_v2_benchmark(dslice, eng_v3, level="2P", is_match=is_m, n_threads=6)
            pr_2p[dname][pol_name] = r
            c_str = f"{r['checker_contact_pr']:6.3f}" if r["checker_contact_pr"] is not None else "  -   "
            r_str = f"{r['checker_race_pr']:6.3f}" if r["checker_race_pr"] is not None else "  -   "
            print(
                f"{dname:15s} | {pol_name:24s} | {r['total_pr']:6.3f} | {r['checker_pr']:6.3f} | "
                f"{c_str:>6s} | {r_str:>6s} | {r['cube_pr']:6.3f} | {r['blunders']:5d} | {r['elapsed_s']:6.2f}s",
                flush=True,
            )
    eng_v3.set_bifurcation_policy(1, 0.005)

    # 4B. 3-Ply & 4-Ply Multi-Ply PR & Wall-Clock
    match_3p_slice = [d for d in match_20pct if d["kind"] == "cube"] + [d for d in match_20pct if d["kind"] == "checker"][:250]
    money_3p_cubes = [d for d in money_decs if d["kind"] == "cube" and d["cube_owner"] != "opponent"][::4]
    match_4p_cubes = [d for d in match_20pct if d["kind"] == "cube" and not d.get("is_crawford", False)][:160]

    print("\n=== PART 4B: 3-PLY & 4-PLY MULTI-PLY PR & WALL-CLOCK ===", flush=True)
    print(f"{'Dataset_Level':17s} | {'Engine':24s} | {'TotPR':>6s} | {'CubePR':>6s} | {'DblPR':>6s} | {'TakPR':>6s} | {'Blund':>5s} | {'Time(s)':>7s}", flush=True)
    print("-" * 102, flush=True)

    pr_deep = defaultdict(dict)
    for tag, dslice, lvl_s12, lvl_v3, is_m in [
        ("match5pt_3ply",   match_3p_slice, "3ply", "3P", True),
        ("money_cube_3ply", money_3p_cubes, "3ply", "3P", False),
        ("match_cube_4ply", match_4p_cubes, "4ply", "4P", True),
    ]:
        for cname, wcfg, vig_mode in s12_list:
            r = score_exact_benchmark(dslice, wcfg, level=lvl_s12, vig=vig_mode, is_match=is_m, n_threads=6)
            pr_deep[tag][cname] = r
            print(
                f"{tag:17s} | {cname:24s} | {r['total_pr']:6.3f} | {r['cube_pr']:6.3f} | "
                f"{r['double_pr']:6.3f} | {r['take_pr']:6.3f} | {r['blunders']:5d} | {r['elapsed_s']:6.2f}s",
                flush=True,
            )
        eng_v3.set_bifurcation_policy(1, 0.005)
        r = score_direct_v2_benchmark(dslice, eng_v3, level=lvl_v3, is_match=is_m, n_threads=6)
        pr_deep[tag]["PureDirectCF_v3_E2E"] = r
        print(
            f"{tag:17s} | {'PureDirectCF_v3_E2E':24s} | {r['total_pr']:6.3f} | {r['cube_pr']:6.3f} | "
            f"{r['double_pr']:6.3f} | {r['take_pr']:6.3f} | {r['blunders']:5d} | {r['elapsed_s']:6.2f}s",
            flush=True,
        )

    # 4C. 1T & 2T Truncated Rollout Comparison
    ro_1t2t = run_truncated_rollout_comparison(w12, eng_v3)

    # 5. Long-Match (>25-away) Analytic MET Evaluation
    long_met = run_long_match_direct(eng_v3)

    all_results = {
        "cubeful_outcomes_calibration": calib_res,
        "rollout_5setting_20k": ro_5set,
        "official_1p_pr": dict(pr_1p),
        "multiply_2p_pr": dict(pr_2p),
        "multiply_3p_4p_pr": dict(pr_deep),
        "truncated_rollout_1t_2t": ro_1t2t,
        "long_match_met": long_met,
        "total_eval_wall_s": round(time.perf_counter() - t_all, 2),
    }
    out_p = ARTIFACTS_DIR / "eval_e2e_v3_comprehensive.json"
    out_p.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved comprehensive v3 (78-way Cube 1..32+) benchmark & calibration report -> {out_p} ({all_results['total_eval_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
