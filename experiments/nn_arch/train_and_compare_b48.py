#!/usr/bin/env python3
"""Train `cont_v2_b48_6h_s160_b48_2b.hnfl` (S=160, B=48, 2b, 44 O(1) globals, 6 heads)
on the exact zero-leakage 2,758,473-row CONTACT44 corpus and compare head-to-head
against `Strong_v2_6H` (S=160, B=64, 2b) — both paired with `race_turbo_s64_b16_1b.hnfl` —
and production `S11R3` on 1-ply & 2-ply `money_benchmark`, `.bm`, and specialist rollouts.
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
)
from models_torch import probs5_equity, probs5_to_outcomes6
from rrnn_export import (
    HybridNNUEFunnelNet,
    SharedMultiHeadHybridFunnelNet,
    export_hnfl,
)
from run_stage_a_shootout import count_params
from train_stage_b_full import DEVICE, build_forbidden_benchmark_void26, train_full_model
from train_stage_b_v2 import (
    compute_all_h0,
    finetune_6_experts_v2,
    load_deduped_contact_corpus_v2,
    quick_eval_specialist_rollouts,
)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261209)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)

    p_b48 = MODELS_OUT / "cont_v2_b48_6h_s160_b48_2b.hnfl"
    race_turbo_p = MODELS_OUT / "race_turbo_s64_b16_1b.hnfl"
    p_b64 = MODELS_OUT / "cont_v2_strong_6h_s160_b64_2b.hnfl"

    if not p_b48.exists():
        print("=== Training Cont_v2_B48_6H (S=160, B=48, 2b, 44 O(1) globals) ===", flush=True)
        forbidden_v = build_forbidden_benchmark_void26()
        ct_b, ct_p, ct_w, ct_sf, ct_ex, ct_reg6, _ = load_deduped_contact_corpus_v2(forbidden_v)

        ct_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(ct_b)).to(DEVICE)
        ct_g44 = torch.from_numpy(nn_arch_micro.encode_contact44_batch(ct_b)).half().to(DEVICE)
        ct_p_t = torch.from_numpy(ct_p).to(DEVICE)
        ct_q6 = probs5_to_outcomes6(ct_p_t).half()
        ct_eq = probs5_equity(ct_p_t)
        ct_sw = torch.from_numpy(ct_w).to(DEVICE)
        ct_sf_gpu = torch.from_numpy(ct_sf).to(DEVICE)
        ct_ex_gpu = torch.from_numpy(ct_ex).to(DEVICE)
        ct_reg6_gpu = torch.from_numpy(ct_reg6).to(DEVICE)
        del ct_p_t, ct_b, ct_p, ct_w

        torch.manual_seed(20261209)
        m_b48 = HybridNNUEFunnelNet(n_globals=44, stem_pairs=160, bottleneck=48, n_blocks=2)
        m_b48, dt_u = train_full_model(
            m_b48,
            lambda m, idx: m(ct_r28[idx], ct_g44[idx].float()),
            len(ct_r28),
            ct_q6,
            ct_eq,
            ct_sw,
            epochs=48,
            batch_size=4096,
            lr=3.25e-3,
            label="B48_v2_1H_S160_B48_2b",
        )
        h0_b48 = compute_all_h0(m_b48, ct_r28, ct_g44)
        m_b48_6 = SharedMultiHeadHybridFunnelNet.from_unified(m_b48, n_heads=6).to(DEVICE)
        dt_6 = finetune_6_experts_v2(
            m_b48_6, h0_b48, ct_reg6_gpu, ct_sf_gpu, ct_ex_gpu, ct_q6, ct_eq, ct_sw, epochs=26, label="B48_v2_6H"
        )
        export_hnfl(m_b48_6, p_b48)
        print(
            f"  => Exported {p_b48.name} ({p_b48.stat().st_size / 1024:.1f} KB, {count_params(m_b48_6):,d} params) "
            f"in {dt_u + dt_6:.1f}s!",
            flush=True,
        )
        del h0_b48, m_b48, m_b48_6, ct_r28, ct_g44, ct_q6, ct_eq, ct_sw, ct_sf_gpu, ct_ex_gpu, ct_reg6_gpu
        torch.cuda.empty_cache()

    print("\n=== Paired Comparison: B=48 vs B=64 (Both with race_turbo) vs S11R3 ===", flush=True)
    ro_b48 = quick_eval_specialist_rollouts(race_turbo_p, p_b48)
    ro_b64 = quick_eval_specialist_rollouts(race_turbo_p, p_b64)
    print(f"  [Rollouts B=48 + race_turbo] {ro_b48}", flush=True)
    print(f"  [Rollouts B=64 + race_turbo] {ro_b64}", flush=True)

    bearoff_fp = find_data_file("bearoff_1sided.db")
    bearoff_str = str(bearoff_fp) if bearoff_fp is not None else ""
    bm_c = nn_arch_micro.load_bm_fast(str(find_data_file("contact.bm")), 1)
    bm_c10 = nn_arch_micro.load_bm_fast(str(find_data_file("contact.bm")), 10)

    e_b48_j = nn_arch_micro.NativeResReGLUEngine(str(race_turbo_p), str(p_b48), bearoff_str, False, 0)
    e_b64_j = nn_arch_micro.NativeResReGLUEngine(str(race_turbo_p), str(p_b64), bearoff_str, False, 0)

    c1_48 = e_b48_j.score_bm(bm_c, 16, 1)
    c1_64 = e_b64_j.score_bm(bm_c, 16, 1)
    c2_48 = e_b48_j.score_bm(bm_c10, 16, 2)
    c2_64 = e_b64_j.score_bm(bm_c10, 16, 2)
    print(f"  [contact.bm 1-ply / 2-ply] B=48: 1p={c1_48['er']:.2f} ({c1_48['elapsed_s']:.3f}s), 2p={c2_48['er']:.2f} ({c2_48['elapsed_s']:.3f}s)", flush=True)
    print(f"  [contact.bm 1-ply / 2-ply] B=64: 1p={c1_64['er']:.2f} ({c1_64['elapsed_s']:.3f}s), 2p={c2_64['er']:.2f} ({c2_64['elapsed_s']:.3f}s)", flush=True)

    money_entries = load_money_entries()

    def eval_m(label: str, bot, n_plies: int):
        _ = score_money_in_memory(bot, money_entries[: (200 if n_plies == 1 else 64)], n_threads=16)
        m, dt = score_money_in_memory(bot, money_entries, n_threads=16)
        plans = {k: round(v["pr"], 2) for k, v in m["by_game_plan"].items()}
        print(
            f"  [{label:26s}] {n_plies}p: Total PR={m['total_pr']:.3f} "
            f"(Chk={m['checker_pr']:.3f}, Cube={m['cube_pr']:.3f}, Blund={m['blunders']['total']:3d}) | "
            f"16T={dt:6.3f}s | {plans}",
            flush=True,
        )
        return {
            "total_pr": round(m["total_pr"], 3),
            "checker_pr": round(m["checker_pr"], 3),
            "cube_pr": round(m["cube_pr"], 3),
            "blunders": m["blunders"]["total"],
            "elapsed_16t_s": round(dt, 3),
            "by_plan": plans,
        }

    s11_1 = eval_m("S11R3", SageBot(eval_level="1ply", parallel_threads=1), 1)
    b48_1 = eval_m("B48_v2_6H_Ridge", NativeExperimentBot(nn_arch_micro.NativeResReGLUEngine(str(race_turbo_p), str(p_b48), bearoff_str, False, 1), 1), 1)
    b64_1 = eval_m("B64_v2_6H_Ridge", NativeExperimentBot(nn_arch_micro.NativeResReGLUEngine(str(race_turbo_p), str(p_b64), bearoff_str, False, 1), 1), 1)

    s11_2 = eval_m("S11R3", SageBot(eval_level="2ply", parallel_threads=1), 2)
    b48_2 = eval_m("B48_v2_6H_Janowski", NativeExperimentBot(e_b48_j, 2), 2)
    b64_2 = eval_m("B64_v2_6H_Janowski", NativeExperimentBot(e_b64_j, 2), 2)

    out = {
        "b48_kb": round((race_turbo_p.stat().st_size + p_b48.stat().st_size) / 1024.0, 1),
        "b64_kb": round((race_turbo_p.stat().st_size + p_b64.stat().st_size) / 1024.0, 1),
        "rollouts": {"b48": ro_b48, "b64": ro_b64},
        "contact_bm": {
            "b48": {"er_1p": round(c1_48["er"], 3), "er_2p": round(c2_48["er"], 3), "s_2p": round(c2_48["elapsed_s"], 3)},
            "b64": {"er_1p": round(c1_64["er"], 3), "er_2p": round(c2_64["er"], 3), "s_2p": round(c2_64["elapsed_s"], 3)},
        },
        "money_1ply": {"s11r3": s11_1, "b48": b48_1, "b64": b64_1},
        "money_2ply": {"s11r3": s11_2, "b48": b48_2, "b64": b64_2},
    }
    out_p = EXP_DIR / "artifacts" / "b48_vs_b64_comparison.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved B=48 vs B=64 comparison to {out_p}", flush=True)


if __name__ == "__main__":
    main()
