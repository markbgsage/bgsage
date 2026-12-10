#!/usr/bin/env python3
"""Stage 12 v6 Speed-Constrained Pareto Training (`EXT56`, 20 Warm-Started Canonical Heads):

Distills the `s12_v5_s256_b48_2b` (`2.094` Janowski 1P / `1.212` Janowski 2P) +
`s12_v5_s256_b32_2b` (`2.082` branch_net 1P / `1.189` branch_net 2P) + `stage11r3`
orthogonal super-teacher ensemble (and 100% pure 5,184-path Sage rollouts on all 1.33M
Sage rollout positions) across all `3.89M` zero-leakage boards onto three ultra-fast
L1D-cache-resident 1-block 20-head architectures whose per-candidate FMA budget (`5,088`
to `8,240` FMAs, zero sigmoids) sits strictly AT OR BELOW `stage11r3` (`7,600` FMAs +
400 sigmoids), ensuring `<= stage11r3` wall-clock time across ALL 7 eval levels:
`1P, 2P, 3P, 4P, 1T, 2T, and 3T`!

Candidates:
  1. `s12_v6_s96_b16_1b`  (`S=96,  B=16, 1b, 20H`: `5,088` delta FMAs, `10.5 KB`/head)
  2. `s12_v6_s112_b24_1b` (`S=112, B=24, 1b, 20H`: `7,408` delta FMAs, `18.5 KB`/head)
  3. `s12_v6_s128_b24_1b` (`S=128, B=24, 1b, 20H`: `8,240` delta FMAs, `20.5 KB`/head)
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
from bgsage.weights import WeightConfig, WeightConfigPair
from evaluate_full_suite import load_money_entries, score_money_in_memory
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


def time_2t_sample(w, sub_2t: list) -> float:
    bot = SageBot(eval_level="truncated2", weights=w, parallel_threads=4)
    bot._analyzer = type(bot._analyzer)(
        weights=w, eval_level="truncated2", cubeful=True, parallel_threads=4, cube_vig="janowski"
    )
    _ = score_money_in_memory(bot, sub_2t[:2], n_threads=4)
    _, dt = score_money_in_memory(bot, sub_2t, n_threads=4)
    return round(dt, 3)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261213)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)

    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    t_b48_hnfl = MODELS_OUT / "s12_v5_s256_b48_2b.hnfl"
    t_b32_hnfl = MODELS_OUT / "s12_v5_s256_b32_2b.hnfl"
    assert race_hnfl.exists() and t_b48_hnfl.exists() and t_b32_hnfl.exists()

    print("=== Stage 12 v6: Super-Teacher Distillation onto L1D-Resident 1-Block 20-Head Pareto Models ===", flush=True)
    forbidden_v = build_forbidden_benchmark_void26()
    ct_b, ct_p, ct_w, ct_sf, ct_ex, _, ct_reg20 = load_deduped_contact_corpus_v2(forbidden_v)

    t0 = time.perf_counter()
    w_s11r3 = WeightConfig.from_model("stage11r3")
    gnubg_idx = np.flatnonzero(ct_sf == 0)
    gb_sub = np.ascontiguousarray(ct_b[gnubg_idx])
    print(f"  Super-teacher labeling {len(gnubg_idx):,d} GNUbg rows (v5_b48 + v5_b32 + S11R3 + GNUbg)...", flush=True)
    p_s11_gb = nn_arch_micro.eval_phased_probs_batch(
        gb_sub, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
    )
    p_b48_gb = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(t_b48_hnfl)), gb_sub
    )
    p_b32_gb = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(t_b32_hnfl)), gb_sub
    )
    ct_p_clean = ct_p.copy()
    ct_p_clean[gnubg_idx] = (
        0.20 * ct_p[gnubg_idx] + 0.30 * p_s11_gb + 0.30 * p_b48_gb + 0.20 * p_b32_gb
    ).astype(np.float32)
    del gb_sub, p_s11_gb, p_b48_gb, p_b32_gb

    ct_b0_check = ct_b[0].copy()
    sib_b_raw = generate_zero_leakage_sibling_candidates(forbidden_v)
    existing_v = np.sort(boards_to_void26(ct_b).copy())
    sib_v = boards_to_void26(sib_b_raw).copy()
    _, sib_uniq_idx = np.unique(sib_v, return_index=True)
    sib_uniq_idx.sort()
    sib_b_uniq = np.ascontiguousarray(sib_b_raw[sib_uniq_idx])
    is_new = ~np.isin(boards_to_void26(sib_b_uniq).copy(), existing_v)
    sib_b = np.ascontiguousarray(sib_b_uniq[is_new])
    assert np.array_equal(ct_b[0], ct_b0_check)
    del sib_b_raw, sib_b_uniq, existing_v, sib_v

    print(f"  Super-teacher labeling {len(sib_b):,d} off-policy sibling candidate boards...", flush=True)
    p_s11_sib = nn_arch_micro.eval_phased_probs_batch(
        sib_b, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
    )
    p_b48_sib = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(sib_b, str(race_hnfl), str(t_b48_hnfl)), sib_b
    )
    p_b32_sib = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(sib_b, str(race_hnfl), str(t_b32_hnfl)), sib_b
    )
    sib_p = (0.30 * p_s11_sib + 0.45 * p_b48_sib + 0.25 * p_b32_sib).astype(np.float32)
    sib_reg20 = nn_arch_micro.classify_regime20_batch(sib_b)
    sib_w = np.full(len(sib_b), 0.95, dtype=np.float32)
    sib_sf = np.full(len(sib_b), 2, dtype=np.int8)
    sib_ex = np.full(len(sib_b), -1, dtype=np.int8)
    del p_s11_sib, p_b48_sib, p_b32_sib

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
        np.where(all_sf == 1, 2.8, np.where(all_sf == 2, 1.10, 1.30)),
        0.30,
    ).astype(np.float32)
    stem_w_gpu = torch.from_numpy(stem_w_np).to(DEVICE)
    head_w_gpu = torch.from_numpy(all_w).to(DEVICE)
    sf_gpu = torch.from_numpy(all_sf).to(DEVICE)
    ex_gpu = torch.from_numpy(all_ex).to(DEVICE)
    reg20_gpu = torch.from_numpy(all_reg20).to(DEVICE)

    money_entries = load_money_entries()
    stride_2t = max(1, len(money_entries) // 20)
    sub_2t = money_entries[::stride_2t][:20]
    ref_2t_s = time_2t_sample(w_s11r3, sub_2t)
    print(f"\n  [Ref stage11r3 2T (n=20) Janowski] {ref_2t_s:.3f}s", flush=True)

    specs = [
        ("s12_v6_s96_b16_1b",   96, 16, 1),
        ("s12_v6_s112_b24_1b", 112, 24, 1),
        ("s12_v6_s128_b24_1b", 128, 24, 1),
    ]
    results = {"ref_s11r3_2t_s": ref_2t_s, "candidates": {}}

    for tag, sp, bt, nb in specs:
        print(f"\n--- Training {tag} (EXT56, S={sp}, B={bt}, blocks={nb}, 20 heads) ---", flush=True)
        torch.manual_seed(20261213)
        u_mod = HybridNNUEFunnelNet(n_globals=56, stem_pairs=sp, bottleneck=bt, n_blocks=nb)
        dt_stem = train_unified_warmstart(
            u_mod, r28_gpu, g56_gpu, q6_gpu, eq_gpu, stem_w_gpu,
            epochs=50, batch_size=8192, lr=3.0e-3, label=tag,
        )
        h0_all = compute_all_h0(u_mod, r28_gpu, g56_gpu)
        m20 = SharedMultiHeadHybridFunnelNet.from_unified(u_mod, n_heads=20)
        dt_ft = finetune_20_experts_v5(
            m20, h0_all, reg20_gpu, sf_gpu, ex_gpu, q6_gpu, eq_gpu, head_w_gpu,
            epochs=28, lr=1.0e-3, label=tag,
        )
        del h0_all, u_mod
        torch.cuda.empty_cache()

        out_hnfl = export_hnfl(m20, MODELS_OUT / f"{tag}.hnfl")
        kb = round(out_hnfl.stat().st_size / 1024.0, 1)
        ro = eval_rollout_benchmarks_hybrid(race_hnfl, out_hnfl)
        m1 = eval_money_janowski_quick(race_hnfl, out_hnfl, sp, "1ply", money_entries)
        m2 = eval_money_janowski_quick(race_hnfl, out_hnfl, sp, "2ply", money_entries)
        w_cand = WeightConfigPair(
            paths=[str(race_hnfl), str(out_hnfl)], hiddens=[64, sp], strategy_type="hybrid_funnel"
        )
        t_2t = time_2t_sample(w_cand, sub_2t)

        print(f"  => {out_hnfl.name} ({kb} KB, train={dt_stem + dt_ft:.1f}s) | Rollouts={ro}", flush=True)
        print(
            f"     1-ply (Janowski): Total={m1['total_pr']:.3f} (Chk={m1['checker_pr']:.3f}, Cube={m1['cube_pr']:.3f}) "
            f"| 16T={m1['elapsed_16t_s']:.3f}s | {m1['by_plan']}",
            flush=True,
        )
        print(
            f"     2-ply (Janowski): Total={m2['total_pr']:.3f} (Chk={m2['checker_pr']:.3f}, Cube={m2['cube_pr']:.3f}) "
            f"| 16T={m2['elapsed_16t_s']:.3f}s | 2T(n=20)={t_2t:.3f}s (vs S11R3 {ref_2t_s:.3f}s, {ref_2t_s/max(t_2t,1e-6):.2f}x)",
            flush=True,
        )

        results["candidates"][tag] = {
            "kb": kb,
            "train_s": round(dt_stem + dt_ft, 1),
            "rollouts": ro,
            "money_1ply_janowski": m1,
            "money_2ply_janowski": m2,
            "sample_2t_s": t_2t,
            "speedup_2t_vs_s11r3": round(ref_2t_s / max(t_2t, 1e-6), 2),
        }

    out_json = EXP_DIR / "artifacts" / "stage12_v6_pareto_shootout.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 12 v6 Pareto shootout to {out_json}", flush=True)


if __name__ == "__main__":
    main()
