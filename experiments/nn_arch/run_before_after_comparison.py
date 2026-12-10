#!/usr/bin/env python3
"""Comprehensive Paired Before-vs-After Evaluation Suite for Round 2 Optimizations:
  - Next Step 1: Batched N-ply candidate evaluation hook in `cube_eval.cpp::eval_each_impl`
    + zero-allocation `MultiPlyStrategy` pre-move stem cache + 12x faster single-pass regime router
    + fused single-YMM skip/out logit accumulation & AVX2 `exp256_ps` softmax.
  - Next Step 2: 12 new O(1) backgame/containment tactical globals (`CONTACT44_GLOBALS`:
    exact spare timing, backbone, backg, backg1, contain, acontain; ~15 ns, zero 21-roll loops)
    + active-BN 6-head and 20-head specialization with dedicated s11v2 exit-pile calibration.
  - Next Step 3: Native promotion of `.hnfl` Pure-Race (`HybridNNUENet`) directly into
    `bgsage/cpp/` (`BackgameAwarePairStrategy` slot 0 + `cube_eval.cpp::eval_groups_pair`),
    tested with both `Race_Fast` (S=96, B=32, 1b) and L2-resident `Race_Turbo` (S=64, B=16, 1b)
    / `Race_Ultra` (S=64, B=16, 0b).

Saves full structured comparison JSON to `artifacts/round2_before_after_results.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
MODELS_DIR = EXP_DIR / "models"

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))
sys.path.insert(0, str(BGSAGE_ROOT / "scripts"))

import bgbot_cpp
import nn_arch_micro
from benchmark_money import SageBot
from bgsage.weights import PRODUCTION_MODEL, WeightConfig, WeightConfigPair
from evaluate_full_suite import (
    NativeExperimentBot,
    evaluate_s11r3_on_boards,
    find_data_file,
    load_money_entries,
    score_money_in_memory,
    score_position_er,
)
from run_baseline import sample_decisions
from run_stage_a_shootout import load_benchmark_with_meta, score_rollout_benchmark


def timed_min_bm_phased(bm, paths, hiddens, n_threads: int, n_plies: int, reps: int = 3) -> dict:
    best = None
    for _ in range(reps):
        r = nn_arch_micro.score_bm_phased(bm, paths, hiddens, n_threads, n_plies)
        if best is None or r["elapsed_s"] < best["elapsed_s"]:
            best = r
    return best


def timed_min_bm_exp(eng, bm, n_threads: int, n_plies: int, reps: int = 3) -> dict:
    best = None
    for _ in range(reps):
        r = eng.score_bm(bm, n_threads, n_plies)
        if best is None or r["elapsed_s"] < best["elapsed_s"]:
            best = r
    return best


def main() -> None:
    print("=== Round 2 Full Paired Before-vs-After CPU Speed & Accuracy Evaluation ===", flush=True)
    before_r1 = json.loads((EXP_DIR / "artifacts" / "full_suite_round1_before.json").read_text(encoding="utf-8"))

    bearoff_fp = find_data_file("bearoff_1sided.db")
    bearoff_str = str(bearoff_fp) if bearoff_fp is not None else ""

    w_s11 = WeightConfig.from_model(PRODUCTION_MODEL)
    s11_paths = list(w_s11.weight_paths_list)
    s11_hiddens = list(w_s11.hidden_sizes_list)
    s11_kb = sum(Path(p).stat().st_size for p in set(s11_paths)) / 1024.0

    race_ultra = str(MODELS_DIR / "race_ultra_s64_b16_0b.hnfl")
    race_turbo = str(MODELS_DIR / "race_turbo_s64_b16_1b.hnfl")
    race_fast = str(MODELS_DIR / "race_fast_s96_b32_1b.hnfl")
    race_acc = str(MODELS_DIR / "race_acc_s128_b32_1b.hnfl")

    s11_prom_ultra_paths = [race_ultra] + s11_paths[1:]
    s11_prom_turbo_paths = [race_turbo] + s11_paths[1:]
    s11_prom_fast_paths = [race_fast] + s11_paths[1:]

    w_prom_turbo = WeightConfigPair(
        paths=s11_prom_turbo_paths, hiddens=s11_hiddens, strategy_type=w_s11.strategy_type
    )
    w_prom_fast = WeightConfigPair(
        paths=s11_prom_fast_paths, hiddens=s11_hiddens, strategy_type=w_s11.strategy_type
    )

    results: dict = {
        "round1_before_reference": {
            "money_1ply": before_r1.get("money_benchmark_1ply", {}),
            "money_2ply": before_r1.get("money_benchmark_2ply", {}),
            "specialist_rollouts": before_r1.get("specialist_rollout_benchmarks", {}),
            "gnubg_bm_1ply": before_r1.get("gnubg_bm_1ply", {}),
            "gnubg_bm_2ply_sub10": before_r1.get("gnubg_bm_2ply_sub10", {}),
            "micro": before_r1.get("micro", {}),
        },
        "promoted_purerace": {},
        "micro": {},
        "specialist_rollouts": {},
        "gnubg_bm_1ply": {},
        "gnubg_bm_2ply_sub10": {},
        "money_1ply": {},
        "money_2ply": {},
    }

    # =========================================================================
    # 1. Single-Core C++ Micro-Timings + Promoted Pure-Race Micro & .bm Check
    # =========================================================================
    print("\n--- 1. Single-Core C++ Micro-Timings & Promoted Native Pure-Race ---", flush=True)
    c_boards, c_dice, r_boards, r_dice = sample_decisions()
    _ = nn_arch_micro.profile_s11_components(s11_paths, s11_hiddens, c_boards[:100], c_dice[:100], r_boards[:100], r_dice[:100], 5)
    m_s11 = nn_arch_micro.profile_s11_components(s11_paths, s11_hiddens, c_boards, c_dice, r_boards, r_dice, 25)
    m_prom_ultra = nn_arch_micro.profile_s11_components(s11_prom_ultra_paths, s11_hiddens, c_boards[:200], c_dice[:200], r_boards, r_dice, 25)
    m_prom_turbo = nn_arch_micro.profile_s11_components(s11_prom_turbo_paths, s11_hiddens, c_boards[:200], c_dice[:200], r_boards, r_dice, 25)
    m_prom_fast = nn_arch_micro.profile_s11_components(s11_prom_fast_paths, s11_hiddens, c_boards[:200], c_dice[:200], r_boards, r_dice, 25)

    results["micro"]["S11R3"] = {"disk_kb": round(s11_kb, 1), **{k: round(float(v), 1) for k, v in m_s11.items()}}
    results["micro"]["S11R3_Promoted_Race_Ultra"] = {"race_sibling_per_cand_ns": round(float(m_prom_ultra["s11_race_sibling_per_cand_ns"]), 1)}
    results["micro"]["S11R3_Promoted_Race_Turbo"] = {"race_sibling_per_cand_ns": round(float(m_prom_turbo["s11_race_sibling_per_cand_ns"]), 1)}
    results["micro"]["S11R3_Promoted_Race_Fast"] = {"race_sibling_per_cand_ns": round(float(m_prom_fast["s11_race_sibling_per_cand_ns"]), 1)}
    print(
        f"  [PureRace Sibling ns/cand] S11R3={m_s11['s11_race_sibling_per_cand_ns']:.1f}ns | "
        f"Promoted_Race_Ultra(S64,B16,0b)={m_prom_ultra['s11_race_sibling_per_cand_ns']:.1f}ns | "
        f"Promoted_Race_Turbo(S64,B16,1b)={m_prom_turbo['s11_race_sibling_per_cand_ns']:.1f}ns | "
        f"Promoted_Race_Fast(S96,B32,1b)={m_prom_fast['s11_race_sibling_per_cand_ns']:.1f}ns",
        flush=True,
    )

    # Engine specs to compare: Round 1 weights on NEW C++ engine vs Round 2 v2 (CONTACT44) weights!
    core_models = [
        # (name, race_hnfl, cont_hnfl)
        ("Turbo_6H_R1_NewCPP",   race_fast,  str(MODELS_DIR / "cont_turbo_6h_s96_b32_1b.hnfl")),
        ("Sweet_6H_R1_NewCPP",   race_fast,  str(MODELS_DIR / "cont_sweet_6h_s160_b32_2b.hnfl")),
        ("Strong_6H_R1_NewCPP",  race_acc,   str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl")),
        ("Strong_20H_R1_NewCPP", race_acc,   str(MODELS_DIR / "cont_strong_20h_s160_b64_2b.hnfl")),
        ("Turbo_v2_6H",          race_turbo, str(MODELS_DIR / "cont_v2_turbo_6h_s96_b32_1b.hnfl")),
        ("Sweet_v2_6H",          race_turbo, str(MODELS_DIR / "cont_v2_sweet_6h_s160_b32_2b.hnfl")),
        ("Sweet_v2_20H",         race_turbo, str(MODELS_DIR / "cont_v2_sweet_20h_s160_b32_2b.hnfl")),
        ("Strong_v2_6H",         race_acc,   str(MODELS_DIR / "cont_v2_strong_6h_s160_b64_2b.hnfl")),
        ("Strong_v2_20H",        race_acc,   str(MODELS_DIR / "cont_v2_strong_20h_s160_b64_2b.hnfl")),
    ]

    engines_jan: dict[str, tuple[nn_arch_micro.NativeResReGLUEngine, float]] = {}
    for name, rf, cf in core_models:
        kb = round((Path(rf).stat().st_size + Path(cf).stat().st_size) / 1024.0, 1)
        eng = nn_arch_micro.NativeResReGLUEngine(rf, cf, bearoff_str, False, 0)
        engines_jan[name] = (eng, kb)
        pm = eng.profile_micro(c_boards, c_dice, r_boards, r_dice, 25)
        results["micro"][name] = {"disk_kb": kb, **{k: round(float(v), 1) for k, v in pm.items()}}
        sp_c = m_s11["s11_contact_sibling_per_cand_ns"] / max(pm["contact_sibling_per_cand_ns"], 1e-6)
        print(
            f"  [{name:22s}] disk={kb:6.1f}KB | cont_sib={pm['contact_sibling_per_cand_ns']:5.1f}ns ({sp_c:.2f}x) | "
            f"race_sib={pm['race_sibling_per_cand_ns']:5.1f}ns",
            flush=True,
        )

    # =========================================================================
    # 2. Held-Out Sage 5,184-Path Rollout Specialist Benchmarks
    # =========================================================================
    print("\n--- 2. Held-Out Sage 5,184-Path Rollout Specialist Benchmarks ---", flush=True)
    pr_bm_b, pr_bm_p, pr_bm_meta = load_benchmark_with_meta("s11-purerace-benchmark")
    ar_bm_b, ar_bm_p, ar_bm_meta = load_benchmark_with_meta("s11-att-race-benchmark")
    extra_ro_bms = {}
    for bname, fname in [
        ("bg_deep_s11v2", "s11-bg-deep-benchmark-s11v2-rollout"),
        ("bg_middle_s11v2", "s11-bg-middle-benchmark-s11v2-rollout"),
        ("bg_double_s11v2", "s11-bg-double-benchmark-s11v2-rollout"),
        ("player_bg", "player-backgame-benchmark-rollout"),
        ("opponent_bg", "opponent-backgame-benchmark-rollout"),
        ("pasko_bg", "pasko-benchmark-rollout"),
    ]:
        fp = find_data_file(fname)
        if fp is not None:
            extra_ro_bms[bname] = nn_arch_micro.load_rollout_train_fast(str(fp))

    def eval_specialist_all(label: str, eval_fn) -> dict:
        res = {
            "purerace_20k": score_rollout_benchmark(eval_fn(pr_bm_b), pr_bm_b, pr_bm_p, pr_bm_meta),
            "att_race_20k": score_rollout_benchmark(eval_fn(ar_bm_b), ar_bm_b, ar_bm_p, ar_bm_meta),
        }
        for bname, (bb, bp) in extra_ro_bms.items():
            res[bname] = round(score_position_er(eval_fn(bb), bb, bp), 2)
        print(
            f"  [{label:24s}] PR={res['purerace_20k']['er']:4.2f} (DL={res['purerace_20k']['decision_loss_x1000']:.3f}) | "
            f"AttRace={res['att_race_20k']['er']:5.2f} | "
            f"Deep={res['bg_deep_s11v2']:5.2f} Mid={res['bg_middle_s11v2']:5.2f} "
            f"Dbl={res['bg_double_s11v2']:5.2f} Pasko={res['pasko_bg']:5.2f}",
            flush=True,
        )
        return res

    s11_strat = bgbot_cpp.create_strategy(w_s11.strategy_type, s11_paths, s11_hiddens)
    s11_prom_turbo_strat = bgbot_cpp.create_strategy(w_s11.strategy_type, s11_prom_turbo_paths, s11_hiddens)
    s11_prom_fast_strat = bgbot_cpp.create_strategy(w_s11.strategy_type, s11_prom_fast_paths, s11_hiddens)

    results["specialist_rollouts"]["S11R3"] = eval_specialist_all(
        "S11R3", lambda b: evaluate_s11r3_on_boards(b, s11_strat)
    )
    results["specialist_rollouts"]["S11R3_Promoted_Race_Turbo"] = eval_specialist_all(
        "S11R3+Promoted_Turbo", lambda b: evaluate_s11r3_on_boards(b, s11_prom_turbo_strat)
    )
    results["specialist_rollouts"]["S11R3_Promoted_Race_Fast"] = eval_specialist_all(
        "S11R3+Promoted_Fast", lambda b: evaluate_s11r3_on_boards(b, s11_prom_fast_strat)
    )
    for name, (eng, _) in engines_jan.items():
        results["specialist_rollouts"][name] = eval_specialist_all(
            name, lambda b, e=eng: e.evaluate_boards_batch(b, False)
        )

    # =========================================================================
    # 3. GNUbg .bm Decision Benchmarks (1-Ply 16T/1T & 2-Ply sub10)
    # =========================================================================
    print("\n--- 3a. GNUbg .bm 1-Ply Decision Benchmarks (Pure C++ 16T & 1T) ---", flush=True)
    bm_names = ["contact", "crashed", "purerace", "racing", "attacking", "priming", "anchoring"]
    loaded_bms = {bn: nn_arch_micro.load_bm_fast(str(find_data_file(f"{bn}.bm")), 1) for bn in bm_names}

    for label, p_list in [
        ("S11R3", s11_paths),
        ("S11R3_Promoted_Race_Ultra", s11_prom_ultra_paths),
        ("S11R3_Promoted_Race_Turbo", s11_prom_turbo_paths),
        ("S11R3_Promoted_Race_Fast", s11_prom_fast_paths),
    ]:
        results["gnubg_bm_1ply"][label] = {}
        bns = bm_names if label == "S11R3" else ["purerace"]
        for bn in bns:
            r16 = timed_min_bm_phased(loaded_bms[bn], p_list, s11_hiddens, 16, 1, reps=3)
            r1 = timed_min_bm_phased(loaded_bms[bn], p_list, s11_hiddens, 1, 1, reps=2) if bn in ("contact", "crashed", "purerace") else r16
            results["gnubg_bm_1ply"][label][bn] = {
                "er": round(r16["er"], 3),
                "t16_s": round(r16["elapsed_s"], 4),
                "t1_s": round(r1["elapsed_s"], 4),
            }
        pr_d = results["gnubg_bm_1ply"][label]["purerace"]
        print(f"  [{label:26s}] purerace 1-ply ER={pr_d['er']:.2f} (16T={pr_d['t16_s']:.4f}s, 1T={pr_d['t1_s']:.3f}s)", flush=True)

    s11_bm = results["gnubg_bm_1ply"]["S11R3"]
    print(
        f"  [S11R3 Full .bm 1-ply      ] contact={s11_bm['contact']['er']:.2f} ({s11_bm['contact']['t16_s']:.4f}s 16T / {s11_bm['contact']['t1_s']:.3f}s 1T) | "
        f"crashed={s11_bm['crashed']['er']:.2f} | attacking={s11_bm['attacking']['er']:.2f} | priming={s11_bm['priming']['er']:.2f} | anchoring={s11_bm['anchoring']['er']:.2f}",
        flush=True,
    )

    for name, (eng, _) in engines_jan.items():
        results["gnubg_bm_1ply"][name] = {}
        for bn, bm_obj in loaded_bms.items():
            r16 = timed_min_bm_exp(eng, bm_obj, 16, 1, reps=3)
            r1 = timed_min_bm_exp(eng, bm_obj, 1, 1, reps=2) if bn in ("contact", "crashed", "purerace") else r16
            results["gnubg_bm_1ply"][name][bn] = {
                "er": round(r16["er"], 3),
                "t16_s": round(r16["elapsed_s"], 4),
                "t1_s": round(r1["elapsed_s"], 4),
            }
        d = results["gnubg_bm_1ply"][name]
        sp16 = s11_bm["contact"]["t16_s"] / max(d["contact"]["t16_s"], 1e-6)
        sp1 = s11_bm["contact"]["t1_s"] / max(d["contact"]["t1_s"], 1e-6)
        print(
            f"  [{name:26s}] contact={d['contact']['er']:5.2f} ({d['contact']['t16_s']:.4f}s={sp16:.2f}x 16T / {d['contact']['t1_s']:.3f}s={sp1:.2f}x 1T) | "
            f"crashed={d['crashed']['er']:5.2f} | purerace={d['purerace']['er']:4.2f} ({d['purerace']['t16_s']:.4f}s)",
            flush=True,
        )

    print("\n--- 3b. GNUbg .bm 2-Ply Search Benchmark (step=10 subsample, 16T Pure C++) ---", flush=True)
    bm_c10 = nn_arch_micro.load_bm_fast(str(find_data_file("contact.bm")), 10)
    bm_r10 = nn_arch_micro.load_bm_fast(str(find_data_file("purerace.bm")), 10)
    s11_c2 = timed_min_bm_phased(bm_c10, s11_paths, s11_hiddens, 16, 2, reps=2)
    s11_r2 = timed_min_bm_phased(bm_r10, s11_paths, s11_hiddens, 16, 2, reps=2)
    results["gnubg_bm_2ply_sub10"]["S11R3"] = {
        "contact_er": round(s11_c2["er"], 3), "contact_s": round(s11_c2["elapsed_s"], 4),
        "purerace_er": round(s11_r2["er"], 3), "purerace_s": round(s11_r2["elapsed_s"], 4),
    }
    print(f"  [S11R3 2-ply               ] contact ER={s11_c2['er']:5.2f} ({s11_c2['elapsed_s']:.3f}s) | purerace ER={s11_r2['er']:4.2f} ({s11_r2['elapsed_s']:.3f}s)", flush=True)

    for label, p_list in [
        ("S11R3_Promoted_Race_Ultra", s11_prom_ultra_paths),
        ("S11R3_Promoted_Race_Turbo", s11_prom_turbo_paths),
        ("S11R3_Promoted_Race_Fast", s11_prom_fast_paths),
    ]:
        pr2 = timed_min_bm_phased(bm_r10, p_list, s11_hiddens, 16, 2, reps=2)
        results["gnubg_bm_2ply_sub10"][label] = {
            "purerace_er": round(pr2["er"], 3), "purerace_s": round(pr2["elapsed_s"], 4),
        }
        print(f"  [{label:26s}] purerace 2-ply (no BearoffDB) ER={pr2['er']:4.2f} ({pr2['elapsed_s']:.3f}s)", flush=True)

    for name, (eng, _) in engines_jan.items():
        ec2 = timed_min_bm_exp(eng, bm_c10, 16, 2, reps=2)
        er2 = timed_min_bm_exp(eng, bm_r10, 16, 2, reps=2)
        sp2 = s11_c2["elapsed_s"] / max(ec2["elapsed_s"], 1e-6)
        results["gnubg_bm_2ply_sub10"][name] = {
            "contact_er": round(ec2["er"], 3), "contact_s": round(ec2["elapsed_s"], 4), "contact_speedup": round(sp2, 2),
            "purerace_er": round(er2["er"], 3), "purerace_s": round(er2["elapsed_s"], 4),
        }
        print(
            f"  [{name:26s}] contact ER={ec2['er']:5.2f} ({ec2['elapsed_s']:.3f}s = {sp2:.2f}x!) | "
            f"purerace ER={er2['er']:4.2f} ({er2['elapsed_s']:.3f}s)",
            flush=True,
        )

    # =========================================================================
    # 4. Full-Game money_benchmark (17,535 Cubeful Decisions, 1-Ply & 2-Ply, 16T)
    # =========================================================================
    print("\n--- 4a. Full-Game money_benchmark (17,535 Cubeful Decisions, 1-Ply, 16T) ---", flush=True)
    money_entries = load_money_entries()

    def record_money(bucket: str, label: str, bot, ref_t: float | None = None) -> float:
        warm_n = 200 if bucket == "money_1ply" else 64
        _ = score_money_in_memory(bot, money_entries[:warm_n], n_threads=16)
        m, dt = score_money_in_memory(bot, money_entries, n_threads=16)
        sp = (ref_t / max(dt, 1e-6)) if ref_t is not None else 1.0
        results[bucket][label] = {
            "total_pr": round(m["total_pr"], 3),
            "checker_pr": round(m["checker_pr"], 3),
            "cube_pr": round(m["cube_pr"], 3),
            "blunders": m["blunders"]["total"],
            "elapsed_16t_s": round(dt, 3),
            "speedup_vs_s11r3": round(sp, 2),
            "by_plan": {k: round(v["pr"], 2) for k, v in m["by_game_plan"].items()},
        }
        print(
            f"  [{label:27s}] Total PR={m['total_pr']:5.2f} "
            f"(Checker={m['checker_pr']:5.2f}, Cube={m['cube_pr']:5.2f}, Blund={m['blunders']['total']:3d}) | "
            f"16T={dt:6.3f}s ({sp:.2f}x) | plans={results[bucket][label]['by_plan']}",
            flush=True,
        )
        return dt

    s11_t1 = record_money("money_1ply", "S11R3", SageBot(eval_level="1ply", parallel_threads=1))
    record_money("money_1ply", "S11R3_Promoted_Race_Turbo", SageBot(eval_level="1ply", weights=w_prom_turbo, parallel_threads=1), s11_t1)
    record_money("money_1ply", "S11R3_Promoted_Race_Fast", SageBot(eval_level="1ply", weights=w_prom_fast, parallel_threads=1), s11_t1)

    # 1-ply Pareto configurations (vig_code: 1=Ridge, 2=BranchNet)
    specs_1p = [
        ("Turbo_6H_R1_Ridge",     race_fast,  str(MODELS_DIR / "cont_turbo_6h_s96_b32_1b.hnfl"),        1),
        ("Turbo_v2_6H_Ridge",     race_turbo, str(MODELS_DIR / "cont_v2_turbo_6h_s96_b32_1b.hnfl"),     1),
        ("Sweet_6H_R1_Ridge",     race_fast,  str(MODELS_DIR / "cont_sweet_6h_s160_b32_2b.hnfl"),       1),
        ("Sweet_6H_R1_Branch",    race_fast,  str(MODELS_DIR / "cont_sweet_6h_s160_b32_2b.hnfl"),       2),
        ("Sweet_v2_6H_Ridge",     race_turbo, str(MODELS_DIR / "cont_v2_sweet_6h_s160_b32_2b.hnfl"),    1),
        ("Sweet_v2_6H_Branch",    race_turbo, str(MODELS_DIR / "cont_v2_sweet_6h_s160_b32_2b.hnfl"),    2),
        ("Sweet_v2_20H_Ridge",    race_turbo, str(MODELS_DIR / "cont_v2_sweet_20h_s160_b32_2b.hnfl"),   1),
        ("Sweet_v2_20H_Branch",   race_turbo, str(MODELS_DIR / "cont_v2_sweet_20h_s160_b32_2b.hnfl"),   2),
        ("Strong_6H_R1_Branch",   race_acc,   str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl"),      2),
        ("Strong_v2_6H_Ridge",    race_acc,   str(MODELS_DIR / "cont_v2_strong_6h_s160_b64_2b.hnfl"),   1),
        ("Strong_v2_6H_Branch",   race_acc,   str(MODELS_DIR / "cont_v2_strong_6h_s160_b64_2b.hnfl"),   2),
        ("Strong_v2_20H_Ridge",   race_acc,   str(MODELS_DIR / "cont_v2_strong_20h_s160_b64_2b.hnfl"),  1),
        ("Strong_v2_20H_Branch",  race_acc,   str(MODELS_DIR / "cont_v2_strong_20h_s160_b64_2b.hnfl"),  2),
    ]
    for label, rf, cf, vc in specs_1p:
        eng = nn_arch_micro.NativeResReGLUEngine(rf, cf, bearoff_str, False, vc)
        record_money("money_1ply", label, NativeExperimentBot(eng, n_plies=1), s11_t1)

    print("\n--- 4b. Full-Game money_benchmark (17,535 Cubeful Decisions, 2-Ply, 16T) ---", flush=True)
    s11_t2 = record_money("money_2ply", "S11R3", SageBot(eval_level="2ply", parallel_threads=1))
    record_money("money_2ply", "S11R3_Promoted_Race_Fast", SageBot(eval_level="2ply", weights=w_prom_fast, parallel_threads=1), s11_t2)

    # 2-ply Pareto configurations (vig_code: 0=Janowski, 1=Ridge)
    specs_2p = [
        # Round 1 weights on NEW Step 1 C++ engine (isolates pure Step 1 C++ search speedup!)
        ("Turbo_6H_R1_Janowski",   race_fast,  str(MODELS_DIR / "cont_turbo_6h_s96_b32_1b.hnfl"),       0),
        ("Sweet_6H_R1_Janowski",   race_fast,  str(MODELS_DIR / "cont_sweet_6h_s160_b32_2b.hnfl"),      0),
        ("Strong_6H_R1_Janowski",  race_acc,   str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl"),     0),
        ("Strong_6H_R1_Ridge",     race_acc,   str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl"),     1),
        # Round 2 v2 (CONTACT44_GLOBALS) models on NEW Step 1 C++ engine (full Before -> After!)
        ("Turbo_v2_6H_Janowski",   race_turbo, str(MODELS_DIR / "cont_v2_turbo_6h_s96_b32_1b.hnfl"),    0),
        ("Sweet_v2_6H_Janowski",   race_turbo, str(MODELS_DIR / "cont_v2_sweet_6h_s160_b32_2b.hnfl"),   0),
        ("Sweet_v2_6H_Ridge",      race_turbo, str(MODELS_DIR / "cont_v2_sweet_6h_s160_b32_2b.hnfl"),   1),
        ("Sweet_v2_20H_Janowski",  race_turbo, str(MODELS_DIR / "cont_v2_sweet_20h_s160_b32_2b.hnfl"),  0),
        ("Sweet_v2_20H_Ridge",     race_turbo, str(MODELS_DIR / "cont_v2_sweet_20h_s160_b32_2b.hnfl"),  1),
        ("Strong_v2_6H_Janowski",  race_acc,   str(MODELS_DIR / "cont_v2_strong_6h_s160_b64_2b.hnfl"),  0),
        ("Strong_v2_6H_Ridge",     race_acc,   str(MODELS_DIR / "cont_v2_strong_6h_s160_b64_2b.hnfl"),  1),
        ("Strong_v2_20H_Janowski", race_acc,   str(MODELS_DIR / "cont_v2_strong_20h_s160_b64_2b.hnfl"), 0),
        ("Strong_v2_20H_Ridge",    race_acc,   str(MODELS_DIR / "cont_v2_strong_20h_s160_b64_2b.hnfl"), 1),
    ]
    for label, rf, cf, vc in specs_2p:
        eng = nn_arch_micro.NativeResReGLUEngine(rf, cf, bearoff_str, False, vc)
        record_money("money_2ply", label, NativeExperimentBot(eng, n_plies=2), s11_t2)

    out_path = EXP_DIR / "artifacts" / "round2_before_after_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete Before-vs-After results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
