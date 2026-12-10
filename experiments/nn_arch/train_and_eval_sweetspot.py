#!/usr/bin/env python3
"""Train SweetSpot_6H (S=160, B=32, 2b) — wide S=160 808-table+32-global stem with
ultra-fast L1-resident B=32 bottleneck — and benchmark SweetSpot_6H + Strong_6H
with the TLS head_idx cache across .bm, specialist rollouts, and 1-ply / 2-ply money_benchmark.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
MODELS_OUT = EXP_DIR / "models"

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))
sys.path.insert(0, str(BGSAGE_ROOT / "scripts"))

import nn_arch_micro
from benchmark_money import SageBot
from evaluate_full_suite import (
    NativeExperimentBot,
    find_data_file,
    load_money_entries,
    score_money_in_memory,
    score_position_er,
)
from models_torch import logits6_to_probs5, probs5_equity, probs5_to_outcomes6
from rrnn_export import HybridNNUEFunnelNet, SharedMultiHeadHybridFunnelNet, export_hnfl
from run_baseline import sample_decisions
from run_stage_a_shootout import count_params, load_benchmark_with_meta, score_rollout_benchmark
from train_stage_b_full import (
    DEVICE,
    build_forbidden_benchmark_void26,
    finetune_6_experts_from_precomputed_h0,
    load_deduped_corpus,
    train_full_model,
)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261208)

    sweet_6h_path = MODELS_OUT / "cont_sweet_6h_s160_b32_2b.hnfl"
    if not sweet_6h_path.exists():
        print("=== Training SweetSpot_6H (S=160, B=32, 2b) on 2.76M Zero-Leakage Contact Corpus ===", flush=True)
        forbidden_v = build_forbidden_benchmark_void26()
        ct_sources = [
            ("s11-att-race-rollout", "sage", 2.5),
            ("s11-att-race-cont-rollout", "sage", 2.5),
            ("s11-att-race-general-rollout", "sage", 1.5),
            ("s11-bg-deep-train-s11v2-rollout", "sage", 2.2),
            ("s11-bg-deep-exit-s11v2-rollout", "sage", 2.0),
            ("s11-bg-middle-train-s11v2-rollout", "sage", 2.2),
            ("s11-bg-middle-exit-s11v2-rollout", "sage", 2.0),
            ("s11-bg-double-train-s11v2-rollout", "sage", 2.2),
            ("s11-bg-double-exit-s11v2-rollout", "sage", 2.0),
            ("s11-bg-containment-s11v2-rollout", "sage", 2.5),
            ("s11-bg-containment-pile-s11v2-rollout", "sage", 2.5),
            ("s11-bg-containment-exit-s11v2-rollout", "sage", 2.2),
            ("s11-bg-containment-general-s11v2-rollout", "sage", 1.8),
            ("s11-bg-containment-snakeexit-rollout", "sage", 2.2),
            ("s11-bg-p3-exit-s11v2-rollout", "sage", 2.2),
            ("s11-bg-snake-broad-rollout", "sage", 2.5),
            ("s11-bg-snake-exit1-broad-rollout", "sage", 2.5),
            ("s11-bg-massive-s11v2-rollout", "sage", 2.0),
            ("s11-bg-massive-exit-s11v2-rollout", "sage", 2.0),
            ("s11-bg-massive-nbhd-s11v2-rollout", "sage", 1.5),
            ("player-backgame-train-rollout", "sage", 1.8),
            ("opponent-backgame-train-rollout", "sage", 1.8),
            ("pasko-gated-player-backgame-train-rollout", "sage", 1.8),
            ("pasko-gated-opponent-backgame-train-rollout", "sage", 1.8),
            ("pasko-gated-remainder-backgame-train-rollout", "sage", 1.5),
            ("contact-train-data", "gnubg", 1.0),
            ("crashed-train-data", "gnubg", 1.0),
            ("racing-train-data", "gnubg", 1.0),
            ("attacking-train-data", "gnubg", 1.0),
            ("priming-train-data", "gnubg", 1.0),
            ("anchoring-train-data", "gnubg", 1.0),
        ]
        ct_b, ct_p, ct_w, ct_reg = load_deduped_corpus(ct_sources, forbidden_v, require_race=False)
        ct_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(ct_b)).to(DEVICE)
        ct_g32 = torch.from_numpy(nn_arch_micro.encode_contact32_batch(ct_b)).half().to(DEVICE)
        ct_p_t = torch.from_numpy(ct_p).to(DEVICE)
        ct_q6 = probs5_to_outcomes6(ct_p_t).half()
        ct_eq = probs5_equity(ct_p_t)
        ct_sw = torch.from_numpy(ct_w).to(DEVICE)
        ct_reg_gpu = torch.from_numpy(ct_reg).to(DEVICE)
        del ct_p_t, ct_b, ct_p, ct_w

        torch.manual_seed(20261208)
        m_sw = HybridNNUEFunnelNet(n_globals=32, stem_pairs=160, bottleneck=32, n_blocks=2)
        m_sw, _ = train_full_model(
            m_sw, lambda m, idx: m(ct_r28[idx], ct_g32[idx].float()),
            len(ct_r28), ct_q6, ct_eq, ct_sw,
            epochs=45, batch_size=4096, lr=3.4e-3, label="Sweet_1H_S160_B32_2b",
        )
        m_sw.eval()
        with torch.no_grad():
            n = len(ct_r28)
            h0_sw = torch.empty((n, 160), dtype=torch.float16, device=DEVICE)
            for s in range(0, n, 32768):
                e = min(n, s + 32768)
                acc = m_sw.embed(ct_r28[s:e].long()) + m_sw.glob_fc(ct_g32[s:e].float())
                acc = m_sw.stem_bn(acc)
                u0, v0 = acc.chunk(2, dim=-1)
                h0_sw[s:e] = (torch.relu(u0) * v0).half()
        m_sw6 = SharedMultiHeadHybridFunnelNet.from_unified(m_sw, n_heads=6).to(DEVICE)
        finetune_6_experts_from_precomputed_h0(
            m_sw6, h0_sw, ct_reg_gpu, ct_q6, ct_eq, ct_sw, epochs=24, label="Sweet_6H_S160_B32_2b"
        )
        export_hnfl(m_sw6, sweet_6h_path)
        print(f"Exported {sweet_6h_path.name} ({sweet_6h_path.stat().st_size / 1024:.1f} KB, {count_params(m_sw6):,d} params)", flush=True)
        del ct_r28, ct_g32, ct_q6, ct_eq, ct_sw, ct_reg_gpu, h0_sw, m_sw, m_sw6
        torch.cuda.empty_cache()

    # Now evaluate SweetSpot_6H & re-time 2-ply with TLS head_idx cache!
    suite_path = EXP_DIR / "artifacts" / "full_suite_results.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    bearoff_str = str(find_data_file("bearoff_1sided.db"))
    race_fast = str(MODELS_OUT / "race_fast_s96_b32_1b.hnfl")
    race_acc = str(MODELS_OUT / "race_acc_s128_b32_1b.hnfl")

    eng_sw = nn_arch_micro.NativeResReGLUEngine(race_fast, str(sweet_6h_path), bearoff_str, False, 0)
    eng_sw_br = nn_arch_micro.NativeResReGLUEngine(race_fast, str(sweet_6h_path), bearoff_str, False, 2)

    # 1. Micro + .bm
    c_boards, c_dice, r_boards, r_dice = sample_decisions()
    pm = eng_sw.profile_micro(c_boards, c_dice, r_boards, r_dice, 20)
    kb = round((Path(race_fast).stat().st_size + sweet_6h_path.stat().st_size) / 1024.0, 1)
    suite["micro"]["Sweet_6H_FP32"] = {"disk_kb": kb, **{k: round(float(v), 1) for k, v in pm.items()}}

    suite["gnubg_bm_1ply"]["Sweet_6H_FP32"] = {}
    for bn in ["contact", "crashed", "purerace", "racing", "attacking", "priming", "anchoring"]:
        fp = find_data_file(f"{bn}.bm")
        if fp is not None:
            bm_obj = nn_arch_micro.load_bm_fast(str(fp), 1)
            r16 = eng_sw.score_bm(bm_obj, 16, 1)
            r1 = eng_sw.score_bm(bm_obj, 1, 1) if bn in ("contact", "crashed", "purerace") else r16
            suite["gnubg_bm_1ply"]["Sweet_6H_FP32"][bn] = {
                "er": round(r16["er"], 3), "t16_s": round(r16["elapsed_s"], 4), "t1_s": round(r1["elapsed_s"], 4)
            }
    print(f"  [Sweet_6H_FP32 .bm 1-ply] contact={suite['gnubg_bm_1ply']['Sweet_6H_FP32']['contact']} | crashed={suite['gnubg_bm_1ply']['Sweet_6H_FP32']['crashed']}", flush=True)

    # Specialist rollouts
    pr_bm_b, pr_bm_p, pr_bm_meta = load_benchmark_with_meta("s11-purerace-benchmark")
    ar_bm_b, ar_bm_p, ar_bm_meta = load_benchmark_with_meta("s11-att-race-benchmark")
    sp_res = {
        "purerace_20k": score_rollout_benchmark(eng_sw.evaluate_boards_batch(pr_bm_b, False), pr_bm_b, pr_bm_p, pr_bm_meta),
        "att_race_20k": score_rollout_benchmark(eng_sw.evaluate_boards_batch(ar_bm_b, False), ar_bm_b, ar_bm_p, ar_bm_meta),
    }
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
            bb, bp = nn_arch_micro.load_rollout_train_fast(str(fp))
            sp_res[bname] = round(score_position_er(eng_sw.evaluate_boards_batch(bb, False), bb, bp), 2)
    suite["specialist_rollout_benchmarks"]["Sweet_6H_FP32"] = sp_res
    print(f"  [Sweet_6H_FP32 Specialist] PR_20k={sp_res['purerace_20k']['er']:.2f} | AttRace_20k={sp_res['att_race_20k']['er']:.2f}", flush=True)

    # Money benchmark 1-ply & 2-ply (paired against S11R3 right now!)
    money_entries = load_money_entries()
    s11_t1 = suite["money_benchmark_1ply"]["S11R3"]["elapsed_16t_s"]
    bot1 = NativeExperimentBot(eng_sw_br, n_plies=1)
    _ = score_money_in_memory(bot1, money_entries[:200], n_threads=16)
    m1, t1 = score_money_in_memory(bot1, money_entries, n_threads=16)
    suite["money_benchmark_1ply"]["Sweet_6H_FP32_Branch"] = {
        "total_pr": round(m1["total_pr"], 3), "checker_pr": round(m1["checker_pr"], 3), "cube_pr": round(m1["cube_pr"], 3),
        "blunders": m1["blunders"]["total"], "elapsed_16t_s": round(t1, 3), "speedup_vs_s11r3": round(s11_t1 / t1, 2),
        "by_plan": {k: round(v["pr"], 2) for k, v in m1["by_game_plan"].items()},
    }
    print(f"  [Sweet_6H_FP32_Branch 1-ply] Total PR={m1['total_pr']:.2f} (Checker={m1['checker_pr']:.2f}, Cube={m1['cube_pr']:.2f}) | 16T={t1:.2f}s ({s11_t1/t1:.2f}x!)", flush=True)

    s11_bot_2p = SageBot(eval_level="2ply", parallel_threads=1)
    _ = score_money_in_memory(s11_bot_2p, money_entries[:64], n_threads=16)
    s11_m2, s11_t2 = score_money_in_memory(s11_bot_2p, money_entries, n_threads=16)
    suite["money_benchmark_2ply"]["S11R3"]["elapsed_16t_s"] = round(s11_t2, 3)
    print(f"  [S11R3 2-ply               ] Total PR={s11_m2['total_pr']:.2f} (Checker={s11_m2['checker_pr']:.2f}, Cube={s11_m2['cube_pr']:.2f}) | 16T={s11_t2:.2f}s", flush=True)

    for eid, rf, cf, vc in [
        ("Turbo_6H_FP32_Janowski",  race_fast, str(MODELS_OUT / "cont_turbo_6h_s96_b32_1b.hnfl"),  0),
        ("Fast_6H_FP32_Janowski",   race_fast, str(MODELS_OUT / "cont_fast_6h_s128_b32_2b.hnfl"),  0),
        ("Sweet_6H_FP32_Janowski",  race_fast, str(sweet_6h_path),                                 0),
        ("Strong_6H_FP32_Janowski", race_fast, str(MODELS_OUT / "cont_strong_6h_s160_b64_2b.hnfl"),0),
    ]:
        eng = nn_arch_micro.NativeResReGLUEngine(rf, cf, bearoff_str, False, vc)
        bot2 = NativeExperimentBot(eng, n_plies=2)
        _ = score_money_in_memory(bot2, money_entries[:64], n_threads=16)
        m2, t2 = score_money_in_memory(bot2, money_entries, n_threads=16)
        sp2 = s11_t2 / max(t2, 1e-6)
        suite["money_benchmark_2ply"][eid] = {
            "total_pr": round(m2["total_pr"], 3), "checker_pr": round(m2["checker_pr"], 3), "cube_pr": round(m2["cube_pr"], 3),
            "blunders": m2["blunders"]["total"], "elapsed_16t_s": round(t2, 3), "speedup_vs_s11r3": round(sp2, 2),
            "by_plan": {k: round(v["pr"], 2) for k, v in m2["by_game_plan"].items()},
        }
        print(f"  [{eid:25s}] Total PR={m2['total_pr']:.2f} (Checker={m2['checker_pr']:.2f}, Cube={m2['cube_pr']:.2f}) | 16T={t2:.2f}s ({sp2:.2f}x!)", flush=True)

    suite_path.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    print(f"\nUpdated {suite_path}", flush=True)


if __name__ == "__main__":
    main()
