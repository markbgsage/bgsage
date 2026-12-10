#!/usr/bin/env python3
"""Re-score money_benchmark (1-ply & 2-ply, 17,535 cubeful decisions) with
lightweight Ridge / Janowski cube vig (avoiding 244-feature compute_extended_contact_inputs
at 2-ply leaves) and 10-point 21-roll TLS stem caching, updating full_suite_results.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))
sys.path.insert(0, str(BGSAGE_ROOT / "scripts"))

import nn_arch_micro
from benchmark_money import SageBot
from evaluate_full_suite import (
    MODELS_DIR,
    NativeExperimentBot,
    find_data_file,
    load_money_entries,
    score_money_in_memory,
)


def main() -> None:
    suite_path = EXP_DIR / "artifacts" / "full_suite_results.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    bearoff_fp = find_data_file("bearoff_1sided.db")
    bearoff_str = str(bearoff_fp) if bearoff_fp is not None else ""

    race_fast = str(MODELS_DIR / "race_fast_s96_b32_1b.hnfl")
    race_acc = str(MODELS_DIR / "race_acc_s128_b32_1b.hnfl")
    money_entries = load_money_entries()

    print("=== 1-Ply money_benchmark (17,535 Cubeful Decisions, 16T: Ridge vs BranchNet) ===", flush=True)
    s11_bot_1p = SageBot(eval_level="1ply", parallel_threads=1)
    _ = score_money_in_memory(s11_bot_1p, money_entries[:200], n_threads=16)
    s11_m1, s11_t1 = score_money_in_memory(s11_bot_1p, money_entries, n_threads=16)
    suite["money_benchmark_1ply"] = {
        "S11R3": {
            "total_pr": round(s11_m1["total_pr"], 3),
            "checker_pr": round(s11_m1["checker_pr"], 3),
            "cube_pr": round(s11_m1["cube_pr"], 3),
            "blunders": s11_m1["blunders"]["total"],
            "elapsed_16t_s": round(s11_t1, 3),
            "by_plan": {k: round(v["pr"], 2) for k, v in s11_m1["by_game_plan"].items()},
        }
    }
    print(
        f"  [S11R3 1-ply             ] Total PR={s11_m1['total_pr']:5.2f} "
        f"(Checker={s11_m1['checker_pr']:5.2f}, Cube={s11_m1['cube_pr']:5.2f}) | 16T={s11_t1:5.2f}s",
        flush=True,
    )

    # vig_code: 0=Janowski, 1=Ridge (zero 244-feature encoding!), 2=BranchNet
    specs_1p = [
        ("Turbo_6H_FP32_Ridge",   race_fast, str(MODELS_DIR / "cont_turbo_6h_s96_b32_1b.hnfl"),   False, 1),
        ("Turbo_6H_FP32_Branch",  race_fast, str(MODELS_DIR / "cont_turbo_6h_s96_b32_1b.hnfl"),   False, 2),
        ("Fast_6H_FP32_Ridge",    race_acc,  str(MODELS_DIR / "cont_fast_6h_s128_b32_2b.hnfl"),   False, 1),
        ("Fast_20H_FP32_Ridge",   race_acc,  str(MODELS_DIR / "cont_fast_20h_s128_b32_2b.hnfl"),  False, 1),
        ("Fast_20H_FP32_Branch",  race_acc,  str(MODELS_DIR / "cont_fast_20h_s128_b32_2b.hnfl"),  False, 2),
        ("Strong_6H_INT8_Ridge",  race_acc,  str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl"), True,  1),
        ("Strong_6H_FP32_Ridge",  race_acc,  str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl"), False, 1),
        ("Strong_6H_FP32_Branch", race_acc,  str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl"), False, 2),
        ("Strong_20H_FP32_Branch",race_acc,  str(MODELS_DIR / "cont_strong_20h_s160_b64_2b.hnfl"),False, 2),
    ]

    for eid, rf, cf, i8, vc in specs_1p:
        eng = nn_arch_micro.NativeResReGLUEngine(rf, cf, bearoff_str, i8, vc)
        bot = NativeExperimentBot(eng, n_plies=1)
        _ = score_money_in_memory(bot, money_entries[:200], n_threads=16)
        m1, t1 = score_money_in_memory(bot, money_entries, n_threads=16)
        sp1 = s11_t1 / max(t1, 1e-6)
        suite["money_benchmark_1ply"][eid] = {
            "total_pr": round(m1["total_pr"], 3),
            "checker_pr": round(m1["checker_pr"], 3),
            "cube_pr": round(m1["cube_pr"], 3),
            "blunders": m1["blunders"]["total"],
            "elapsed_16t_s": round(t1, 3),
            "speedup_vs_s11r3": round(sp1, 2),
            "by_plan": {k: round(v["pr"], 2) for k, v in m1["by_game_plan"].items()},
        }
        print(
            f"  [{eid:24s}] Total PR={m1['total_pr']:5.2f} "
            f"(Checker={m1['checker_pr']:5.2f}, Cube={m1['cube_pr']:5.2f}) | "
            f"16T={t1:5.2f}s ({sp1:.2f}x!)",
            flush=True,
        )

    print("\n=== 2-Ply money_benchmark (17,535 Cubeful Decisions, 16T: Ridge & Janowski) ===", flush=True)
    s11_bot_2p = SageBot(eval_level="2ply", parallel_threads=1)
    _ = score_money_in_memory(s11_bot_2p, money_entries[:64], n_threads=16)
    s11_m2, s11_t2 = score_money_in_memory(s11_bot_2p, money_entries, n_threads=16)
    suite["money_benchmark_2ply"]["S11R3"] = {
        "total_pr": round(s11_m2["total_pr"], 3),
        "checker_pr": round(s11_m2["checker_pr"], 3),
        "cube_pr": round(s11_m2["cube_pr"], 3),
        "blunders": s11_m2["blunders"]["total"],
        "elapsed_16t_s": round(s11_t2, 3),
        "by_plan": {k: round(v["pr"], 2) for k, v in s11_m2["by_game_plan"].items()},
    }
    print(
        f"  [S11R3 2-ply             ] Total PR={s11_m2['total_pr']:5.2f} "
        f"(Checker={s11_m2['checker_pr']:5.2f}, Cube={s11_m2['cube_pr']:5.2f}) | 16T={s11_t2:5.2f}s",
        flush=True,
    )

    specs_2p = [
        ("Turbo_6H_FP32_Janowski", race_fast, str(MODELS_DIR / "cont_turbo_6h_s96_b32_1b.hnfl"),   False, 0),
        ("Turbo_6H_FP32_Ridge",    race_fast, str(MODELS_DIR / "cont_turbo_6h_s96_b32_1b.hnfl"),   False, 1),
        ("Fast_6H_FP32_Janowski",  race_acc,  str(MODELS_DIR / "cont_fast_6h_s128_b32_2b.hnfl"),   False, 0),
        ("Fast_20H_FP32_Ridge",    race_acc,  str(MODELS_DIR / "cont_fast_20h_s128_b32_2b.hnfl"),  False, 1),
        ("Strong_6H_INT8_Ridge",   race_acc,  str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl"), True,  1),
        ("Strong_6H_FP32_Janowski",race_acc,  str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl"), False, 0),
        ("Strong_6H_FP32_Ridge",   race_acc,  str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl"), False, 1),
    ]

    for eid, rf, cf, i8, vc in specs_2p:
        eng = nn_arch_micro.NativeResReGLUEngine(rf, cf, bearoff_str, i8, vc)
        bot = NativeExperimentBot(eng, n_plies=2)
        _ = score_money_in_memory(bot, money_entries[:64], n_threads=16)
        m2, t2 = score_money_in_memory(bot, money_entries, n_threads=16)
        sp2 = s11_t2 / max(t2, 1e-6)
        suite["money_benchmark_2ply"][eid] = {
            "total_pr": round(m2["total_pr"], 3),
            "checker_pr": round(m2["checker_pr"], 3),
            "cube_pr": round(m2["cube_pr"], 3),
            "blunders": m2["blunders"]["total"],
            "elapsed_16t_s": round(t2, 3),
            "speedup_vs_s11r3": round(sp2, 2),
            "by_plan": {k: round(v["pr"], 2) for k, v in m2["by_game_plan"].items()},
        }
        print(
            f"  [{eid:24s}] Total PR={m2['total_pr']:5.2f} "
            f"(Checker={m2['checker_pr']:5.2f}, Cube={m2['cube_pr']:5.2f}) | "
            f"16T={t2:5.2f}s ({sp2:.2f}x!)",
            flush=True,
        )

    suite_path.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    print(f"\nUpdated {suite_path}", flush=True)


if __name__ == "__main__":
    main()
