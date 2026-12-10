#!/usr/bin/env python3
"""Stage 12 v8 Register-Resident `B=16, 2b` 20-Head Production Model Training:

Combines the two decisive discoveries from v7 + AVX2 micro-benchmarking:
  1. `S = 160` wide incremental NNUE + `EXT56` stem (`sw = 320`, 64-float cache-line aligned) drove the
     massive `-0.170` 1-ply PR leap (`2.367` at `S=128` -> `2.197` Janowski at `S=160`).
  2. Our 100% YMM-register-resident `B = 16, 2-block ResReGLU` head kernel (`15.2 KB`/head, zero stack
     loads/stores for `z, uv, g`) runs `(S=160, B=16, 2b)` AND `(S=128, B=16, 2b)` strictly FASTER than
     `stage11r3` across `1P, 2P, 3P, 4P, 1T, 2T, 3T` while preserving the full `S=160` stem capacity
     and 2-block `ResReGLU` nonlinear depth!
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
from bgsage.weights import WeightConfig
from evaluate_full_suite import load_money_entries
from models_torch import probs5_equity, probs5_to_outcomes6
from rrnn_export import (
    HybridNNUEFunnelNet,
    SharedMultiHeadHybridFunnelNet,
    export_hnfl,
)
from run_stage_a_shootout import clamp_probs_to_boards_np
from train_stage12_v5 import (
    eval_money_janowski_quick,
    eval_rollout_benchmarks_hybrid,
    finetune_20_experts_v5,
    generate_zero_leakage_sibling_candidates,
    train_unified_warmstart,
)
from train_stage_b_full import (
    DEVICE,
    boards_to_void26,
    build_forbidden_benchmark_void26,
)
from train_stage_b_v2 import compute_all_h0, load_deduped_contact_corpus_v2


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261215)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)

    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    t_b48_hnfl = MODELS_OUT / "s12_v5_s256_b48_2b.hnfl"
    t_b32_hnfl = MODELS_OUT / "s12_v5_s256_b32_2b.hnfl"
    t_v7_hnfl = MODELS_OUT / "s12_v7_s160_b24_2b.hnfl"
    assert race_hnfl.exists() and t_b48_hnfl.exists() and t_b32_hnfl.exists() and t_v7_hnfl.exists()

    print("=== Stage 12 v8: Register-Resident B=16 2-Block 20-Head Production Training ===", flush=True)
    forbidden_v = build_forbidden_benchmark_void26()
    ct_b, ct_p, ct_w, ct_sf, ct_ex, _, ct_reg20 = load_deduped_contact_corpus_v2(forbidden_v)

    t0 = time.perf_counter()
    w_s11r3 = WeightConfig.from_model("stage11r3")
    gnubg_idx = np.flatnonzero(ct_sf == 0)
    gb_sub = np.ascontiguousarray(ct_b[gnubg_idx])
    print(f"  4-teacher labeling {len(gnubg_idx):,d} GNUbg rows...", flush=True)
    p_s11_gb = nn_arch_micro.eval_phased_probs_batch(
        gb_sub, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
    )
    p_b48_gb = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(t_b48_hnfl)), gb_sub
    )
    p_b32_gb = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(t_b32_hnfl)), gb_sub
    )
    p_v7_gb = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(t_v7_hnfl)), gb_sub
    )
    ct_p_clean = ct_p.copy()
    ct_p_clean[gnubg_idx] = (
        0.15 * ct_p[gnubg_idx] + 0.25 * p_s11_gb + 0.30 * p_b48_gb + 0.20 * p_b32_gb + 0.10 * p_v7_gb
    ).astype(np.float32)
    del gb_sub, p_s11_gb, p_b48_gb, p_b32_gb, p_v7_gb

    ct_b0_check = ct_b[0].copy()
    sib_b_raw = generate_zero_leakage_sibling_candidates(
        forbidden_v, n_contact_rolls=75000, n_crashed_rolls=22000, seed=20261215
    )
    existing_v = np.sort(boards_to_void26(ct_b).copy())
    sib_v = boards_to_void26(sib_b_raw).copy()
    _, sib_uniq_idx = np.unique(sib_v, return_index=True)
    sib_uniq_idx.sort()
    sib_b_uniq = np.ascontiguousarray(sib_b_raw[sib_uniq_idx])
    is_new = ~np.isin(boards_to_void26(sib_b_uniq).copy(), existing_v)
    sib_b = np.ascontiguousarray(sib_b_uniq[is_new])
    assert np.array_equal(ct_b[0], ct_b0_check)
    del sib_b_raw, sib_b_uniq, existing_v, sib_v

    print(f"  4-teacher labeling {len(sib_b):,d} unique off-policy sibling candidate boards...", flush=True)
    p_s11_sib = nn_arch_micro.eval_phased_probs_batch(
        sib_b, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
    )
    p_b48_sib = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(sib_b, str(race_hnfl), str(t_b48_hnfl)), sib_b
    )
    p_b32_sib = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(sib_b, str(race_hnfl), str(t_b32_hnfl)), sib_b
    )
    p_v7_sib = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(sib_b, str(race_hnfl), str(t_v7_hnfl)), sib_b
    )
    sib_p = (
        0.22 * p_s11_sib + 0.38 * p_b48_sib + 0.25 * p_b32_sib + 0.15 * p_v7_sib
    ).astype(np.float32)
    sib_reg20 = nn_arch_micro.classify_regime20_batch(sib_b)
    sib_w = np.full(len(sib_b), 1.00, dtype=np.float32)
    sib_sf = np.full(len(sib_b), 2, dtype=np.int8)
    sib_ex = np.full(len(sib_b), -1, dtype=np.int8)
    del p_s11_sib, p_b48_sib, p_b32_sib, p_v7_sib

    all_b = np.ascontiguousarray(np.concatenate([ct_b, sib_b], axis=0))
    all_p = np.ascontiguousarray(np.concatenate([ct_p_clean, sib_p], axis=0))
    all_w = np.ascontiguousarray(np.concatenate([ct_w, sib_w], axis=0))
    all_sf = np.ascontiguousarray(np.concatenate([ct_sf, sib_sf], axis=0))
    all_ex = np.ascontiguousarray(np.concatenate([ct_ex, sib_ex], axis=0))
    all_reg20 = np.ascontiguousarray(np.concatenate([ct_reg20, sib_reg20], axis=0))
    del ct_b, ct_p, ct_p_clean, sib_b, sib_p

    print(f"  Encoding RAW28 + EXT56 on {len(all_b):,d} zero-leakage positions...", flush=True)
    r28_np = nn_arch_micro.encode_raw28_batch(all_b)
    ext56_np = nn_arch_micro.encode_ext56_batch(all_b)
    print(f"  Data prep finished in {time.perf_counter() - t0:.2f}s!", flush=True)

    r28_gpu = torch.from_numpy(r28_np).to(DEVICE)
    g56_gpu = torch.from_numpy(ext56_np).half().to(DEVICE)
    p_t = torch.from_numpy(all_p).to(DEVICE)
    q6_gpu = probs5_to_outcomes6(p_t).half()
    eq_gpu = probs5_equity(p_t)
    del p_t, r28_np, ext56_np, all_p

    stem_w_np = np.where(
        (all_reg20 <= 12) & (all_ex < 13),
        np.where(all_sf == 1, 2.8, np.where(all_sf == 2, 1.15, 1.30)),
        0.30,
    ).astype(np.float32)
    stem_w_gpu = torch.from_numpy(stem_w_np).to(DEVICE)
    head_w_gpu = torch.from_numpy(all_w).to(DEVICE)
    sf_gpu = torch.from_numpy(all_sf).to(DEVICE)
    ex_gpu = torch.from_numpy(all_ex).to(DEVICE)
    reg20_gpu = torch.from_numpy(all_reg20).to(DEVICE)

    money_entries = load_money_entries()
    specs = [
        ("s12_v8_s160_b16_2b", 160, 16, 2),
        ("s12_v8_s128_b16_2b", 128, 16, 2),
    ]
    results = {"n_corpus": int(len(all_b)), "candidates": {}}

    for tag, sp, bt, nb in specs:
        print(f"\n--- Training {tag} (EXT56, S={sp}, B={bt}, blocks={nb}, 20 heads) ---", flush=True)
        torch.manual_seed(20261215)
        u_mod = HybridNNUEFunnelNet(n_globals=56, stem_pairs=sp, bottleneck=bt, n_blocks=nb)
        dt_stem = train_unified_warmstart(
            u_mod, r28_gpu, g56_gpu, q6_gpu, eq_gpu, stem_w_gpu,
            epochs=54, batch_size=8192, lr=2.9e-3, label=tag,
        )
        h0_all = compute_all_h0(u_mod, r28_gpu, g56_gpu)
        m20 = SharedMultiHeadHybridFunnelNet.from_unified(u_mod, n_heads=20)
        dt_ft = finetune_20_experts_v5(
            m20, h0_all, reg20_gpu, sf_gpu, ex_gpu, q6_gpu, eq_gpu, head_w_gpu,
            epochs=30, lr=9.5e-4, label=tag,
        )
        del h0_all, u_mod
        torch.cuda.empty_cache()

        out_hnfl = export_hnfl(m20, MODELS_OUT / f"{tag}.hnfl")
        kb = round(out_hnfl.stat().st_size / 1024.0, 1)
        ro = eval_rollout_benchmarks_hybrid(race_hnfl, out_hnfl)
        m1 = eval_money_janowski_quick(race_hnfl, out_hnfl, sp, "1ply", money_entries)
        m2 = eval_money_janowski_quick(race_hnfl, out_hnfl, sp, "2ply", money_entries)

        print(f"  => {out_hnfl.name} ({kb} KB, train={dt_stem + dt_ft:.1f}s) | Rollouts={ro}", flush=True)
        print(
            f"     1-ply (Janowski): Total={m1['total_pr']:.3f} (Chk={m1['checker_pr']:.3f}, Cube={m1['cube_pr']:.3f}) "
            f"| 16T={m1['elapsed_16t_s']:.3f}s | {m1['by_plan']}",
            flush=True,
        )
        print(
            f"     2-ply (Janowski): Total={m2['total_pr']:.3f} (Chk={m2['checker_pr']:.3f}, Cube={m2['cube_pr']:.3f}) "
            f"| 16T={m2['elapsed_16t_s']:.3f}s",
            flush=True,
        )

        results["candidates"][tag] = {
            "kb": kb,
            "train_s": round(dt_stem + dt_ft, 1),
            "rollouts": ro,
            "money_1ply_janowski": m1,
            "money_2ply_janowski": m2,
        }

    out_json = EXP_DIR / "artifacts" / "stage12_v8_b16_shootout.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 12 v8 B=16 shootout to {out_json}", flush=True)


if __name__ == "__main__":
    main()
