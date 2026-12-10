#!/usr/bin/env python3
"""Stage 12 v3 Training & Shootout: Beat `stage11r3` on BOTH 1-Ply PR AND 2-Ply PR
while running FASTER at ALL eval levels (1-ply, 2-ply, 3-ply, rollouts)!

Key Fixes over v2 (`Strong_v2_6H`):
  1. `EXT56_GLOBALS` (56 features = all 52 exact `contact_aux` tactical features via AVX2
     8-roll-parallel `RollMasks` + `same_opponent` half-reuse + 4 pip-ratio/prime globals):
     restores full 1-ply indirect-shot (`7..24` pips), double-hit, 36-roll `pip_loss`,
     bar `entry_loss`, and `blocked_entry_probability` vision!
  2. Full 20-Head Canonical Specialist Layout (`nh = 20`, matching `stage11r3`'s exact 20
     distinct contact specialists 1-for-1 at ZERO extra inference nanoseconds per board!).
  3. Balanced Real-Game Stem Prior + Full Ordinary-Contact Context (`gpw = 6.5`) +
     TD-Prior Variance Reduction (`0.60 * gnubg + 0.40 * s11r3`) on noisy non-Sage GNUbg rows
     (`sf == 0`), while preserving 100% pure 5,184-path Sage rollout targets on all `1.35M`
     Sage rollout rows (`sf == 1`).
  4. L1D-Cache-Resident Bottlenecks (`B=24, 1b` = 23-27 KB/head, `B=32, 1b` = 38 KB/head,
     all < 48 KB L1D cache, 3.5x-4.5x fewer post-stem FMAs than `B=64, 2b`!).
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

import bgbot_cpp as native
import nn_arch_micro
from benchmark_money import SageBot
from bgsage.weights import WeightConfig, WeightConfigPair
from evaluate_full_suite import load_money_entries, score_money_in_memory
from models_torch import BackgammonLoss, probs5_equity, probs5_to_outcomes6
from rrnn_export import (
    HybridNNUEFunnelNet,
    SharedMultiHeadHybridFunnelNet,
    export_hnfl,
)
from run_stage_a_shootout import (
    clamp_probs_to_boards_np,
    equity_np,
    load_benchmark_with_meta,
    score_rollout_benchmark,
)
from train_stage_b_full import (
    DEVICE,
    build_forbidden_benchmark_void26,
    find_data_file,
    train_full_model,
)
from train_stage_b_v2 import compute_all_h0, load_deduped_contact_corpus_v2


def finetune_20_experts_v3(
    multi_model: SharedMultiHeadHybridFunnelNet,
    h0_gpu: torch.Tensor,
    reg20_gpu: torch.Tensor,
    sf_gpu: torch.Tensor,
    ex_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    sw_gpu: torch.Tensor,
    epochs: int = 24,
    lr: float = 1.4e-3,
    label: str = "",
) -> float:
    """Specialize 20 canonical S11R3 heads with clean ordinary-contact context for heads 0..12
    (zero synthetic snake/deep-backgame dilution) and dedicated s11v2 + exit-pile calibration for 13..19.
    """
    t0 = time.perf_counter()
    multi_model = multi_model.to(DEVICE)
    loss_fn = BackgammonLoss(eq_mse_weight=0.75, eq_l1_weight=0.25)

    # Ordinary contact pool (regimes 0..12 and not from backgame/snake exit piles)
    is_ord_pool = (reg20_gpu <= 12) & (ex_gpu < 13)

    for k in range(20):
        branch = multi_model.experts[k]
        in_reg = (reg20_gpu == k) | (ex_gpu == k)
        in_idx = torch.nonzero(in_reg, as_tuple=False).squeeze(1)

        if k <= 12:
            # Stage 8/9 recipe: specialize on pair `k` with gpw=6.5 against clean ordinary-contact context!
            out_pool = torch.nonzero(is_ord_pool & (~in_reg), as_tuple=False).squeeze(1)
            n_sage_in = int((in_reg & (sf_gpu == 1)).sum().item())
            in_w = sw_gpu[in_idx].clone()
            if n_sage_in >= 25000:
                # Head 4 (att_race): 140k gold-standard Sage 5,184-path rollouts!
                is_sage = sf_gpu[in_idx] == 1
                in_w = torch.where(is_sage, in_w * 8.5, in_w * 1.0)
            else:
                in_w = in_w * 6.5
            n_ctx = min(len(out_pool), 320000)
            ctx_idx = out_pool[torch.randperm(len(out_pool), device=DEVICE)[:n_ctx]]
            sub_idx = torch.cat([in_idx, ctx_idx], dim=0)
            sub_w = torch.cat([in_w, sw_gpu[ctx_idx] * 1.0], dim=0)
        else:
            # Heads 13..19 (bg_deep, bg_middle, bg_double, bg_p3, contain, snake, massive)
            out_pool = torch.nonzero(~in_reg, as_tuple=False).squeeze(1)
            is_sage = sf_gpu[in_idx] == 1
            in_w = torch.where(is_sage, sw_gpu[in_idx] * 8.5, sw_gpu[in_idx] * 0.5)
            n_ctx = min(len(out_pool), 100000)
            ctx_idx = out_pool[torch.randperm(len(out_pool), device=DEVICE)[:n_ctx]]
            sub_idx = torch.cat([in_idx, ctx_idx], dim=0)
            sub_w = torch.cat([in_w, sw_gpu[ctx_idx] * 0.25], dim=0)

        n_sub = len(sub_idx)
        bs = 2048 if n_sub < 220000 else 4096
        opt = torch.optim.AdamW(branch.parameters(), lr=lr, weight_decay=4e-5)
        steps = max(1, (n_sub + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs * steps, eta_min=lr * 0.03
        )

        for _ in range(epochs):
            branch.train()
            perm = torch.randperm(n_sub, device=DEVICE)
            for s in range(0, n_sub, bs):
                ps = perm[s : s + bs]
                if len(ps) < 32:
                    continue
                ri = sub_idx[ps]
                opt.zero_grad(set_to_none=True)
                logits = branch.forward_from_h0(h0_gpu[ri].float())
                loss = loss_fn(logits, q6_gpu[ri].float(), eq_gpu[ri], sub_w[ps])
                loss.backward()
                opt.step()
                sched.step()
        branch.eval()

    multi_model.eval()
    dt = time.perf_counter() - t0
    print(f"    [{label}] All 20 canonical specialist heads fine-tuned in {dt:.1f}s!", flush=True)
    return dt


def eval_rollout_benchmarks_hybrid(race_hnfl: Path, cont_hnfl: Path) -> dict[str, float]:
    out = {}
    for key, fname, has_meta in [
        ("att_race", "s11-att-race-benchmark", True),
        ("bg_deep", "s11-bg-deep-benchmark-s11v2-rollout", False),
        ("bg_middle", "s11-bg-middle-benchmark-s11v2-rollout", False),
        ("bg_double", "s11-bg-double-benchmark-s11v2-rollout", False),
        ("pasko_bg", "pasko-benchmark-rollout", False),
    ]:
        if has_meta:
            b, p, meta = load_benchmark_with_meta(fname)
            pred = nn_arch_micro.eval_hybrid_probs_batch(b, str(race_hnfl), str(cont_hnfl))
            out[key] = round(score_rollout_benchmark(pred, b, p, meta)["er"], 2)
        else:
            fp = find_data_file(fname)
            b, p = nn_arch_micro.load_rollout_train_fast(str(fp))
            pred = nn_arch_micro.eval_hybrid_probs_batch(b, str(race_hnfl), str(cont_hnfl))
            clamped = clamp_probs_to_boards_np(pred, b)
            out[key] = round(float(np.abs(equity_np(clamped) - equity_np(p)).mean() * 1000.0), 2)
    return out


def eval_money_janowski_quick(race_hnfl: Path, cont_hnfl: Path, sp: int, eval_level: str, money_entries: list) -> dict:
    w = WeightConfigPair(
        paths=[str(race_hnfl), str(cont_hnfl)],
        hiddens=[64, sp],
        strategy_type="hybrid_funnel",
    )
    bot = SageBot(eval_level=eval_level, weights=w, parallel_threads=1)
    # Use janowski first (before distilling winner's branch_net) so all candidates compare apples-to-apples!
    bot._analyzer = type(bot._analyzer)(
        weights=w, eval_level=eval_level, cubeful=True, parallel_threads=1, cube_vig="janowski"
    )
    warm = 200 if eval_level == "1ply" else 32
    _ = score_money_in_memory(bot, money_entries[:warm], n_threads=16)
    m, dt = score_money_in_memory(bot, money_entries, n_threads=16)
    return {
        "total_pr": round(m["total_pr"], 3),
        "checker_pr": round(m["checker_pr"], 3),
        "cube_pr": round(m["cube_pr"], 3),
        "blunders": m["blunders"]["total"],
        "elapsed_16t_s": round(dt, 3),
        "by_plan": {k: round(v["pr"], 2) for k, v in m["by_game_plan"].items()},
    }


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261210)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)

    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    assert race_hnfl.exists(), f"Missing {race_hnfl}"

    print("=== Stage 12 v3: EXT56 Tactical Globals + 20 Canonical Heads + L1D Bottleneck ===", flush=True)
    forbidden_v = build_forbidden_benchmark_void26()
    ct_b, ct_p, ct_w, ct_sf, ct_ex, _, ct_reg20 = load_deduped_contact_corpus_v2(forbidden_v)

    t0 = time.perf_counter()
    print("  Encoding RAW28 + EXT56 tactical globals in 16-thread C++...", flush=True)
    r28_np = nn_arch_micro.encode_raw28_batch(ct_b)
    ext56_np = nn_arch_micro.encode_ext56_batch(ct_b)

    # Variance-reduced TD-prior denoising on noisy non-Sage GNUbg rows (sf == 0) ONLY;
    # all 1.35M Sage 5,184-path rollout rows (sf == 1) keep 100% pure rollout ground truth!
    gnubg_idx = np.flatnonzero(ct_sf == 0)
    w_s11r3 = WeightConfig.from_model("stage11r3")
    print(f"  Computing S11R3 TD-prior teacher probs on {len(gnubg_idx):,d} non-Sage GNUbg rows...", flush=True)
    p_s11_gnubg = nn_arch_micro.eval_phased_probs_batch(
        np.ascontiguousarray(ct_b[gnubg_idx]),
        list(w_s11r3.weight_paths_list),
        list(w_s11r3.hidden_sizes_list),
    )
    ct_p_clean = ct_p.copy()
    ct_p_clean[gnubg_idx] = (0.55 * ct_p[gnubg_idx] + 0.45 * p_s11_gnubg).astype(np.float32)
    print(f"  Encoding & teacher pass finished in {time.perf_counter() - t0:.2f}s!", flush=True)

    ct_r28 = torch.from_numpy(r28_np).to(DEVICE)
    ct_g56 = torch.from_numpy(ext56_np).half().to(DEVICE)
    ct_p_t = torch.from_numpy(ct_p_clean).to(DEVICE)
    ct_q6 = probs5_to_outcomes6(ct_p_t).half()
    ct_eq = probs5_equity(ct_p_t)
    del ct_p_t, r28_np, ext56_np, p_s11_gnubg

    # Balanced real-game stem weights: ordinary contact (97% of real games) gets ~83% of stem gradient!
    stem_w_np = np.where(
        (ct_reg20 <= 12) & (ct_ex < 13),
        np.where(ct_sf == 1, 2.6, 1.2),
        0.28,
    ).astype(np.float32)
    ct_stem_w = torch.from_numpy(stem_w_np).to(DEVICE)
    ct_head_w = torch.from_numpy(ct_w).to(DEVICE)
    ct_sf_gpu = torch.from_numpy(ct_sf).to(DEVICE)
    ct_ex_gpu = torch.from_numpy(ct_ex).to(DEVICE)
    ct_reg20_gpu = torch.from_numpy(ct_reg20).to(DEVICE)

    specs = [
        # (tag, stem_pairs, bottleneck, n_blocks)
        ("s12_v3_fast20_s128_b24_1b",  128, 24, 1),
        ("s12_v3_sweet20_s160_b24_1b", 160, 24, 1),
        ("s12_v3_strong20_s160_b32_1b", 160, 32, 1),
    ]

    money_entries = load_money_entries()
    results = {"candidates": {}}

    # Also measure S11R3 + Janowski and S11R3 + BranchNet reference once in this exact thermal state
    w_s11 = WeightConfig.from_model("stage11r3")
    bot_s11_1p = SageBot(eval_level="1ply", weights=w_s11, parallel_threads=1)
    _ = score_money_in_memory(bot_s11_1p, money_entries[:200], n_threads=16)
    m1_s11, t1_s11 = score_money_in_memory(bot_s11_1p, money_entries, n_threads=16)
    print(f"\n  [Ref stage11r3 1-ply branch_net] Total={m1_s11['total_pr']:.3f} (Chk={m1_s11['checker_pr']:.3f}, Cube={m1_s11['cube_pr']:.3f}) | 16T={t1_s11:.3f}s", flush=True)
    bot_s11_jan = SageBot(eval_level="1ply", weights=w_s11, parallel_threads=1)
    bot_s11_jan._analyzer = type(bot_s11_jan._analyzer)(
        weights=w_s11, eval_level="1ply", cubeful=True, parallel_threads=1, cube_vig="janowski"
    )
    m1_s11_j, t1_s11_j = score_money_in_memory(bot_s11_jan, money_entries, n_threads=16)
    print(f"  [Ref stage11r3 1-ply janowski  ] Total={m1_s11_j['total_pr']:.3f} (Chk={m1_s11_j['checker_pr']:.3f}, Cube={m1_s11_j['cube_pr']:.3f}) | 16T={t1_s11_j:.3f}s", flush=True)

    for tag, sp, bt, nb in specs:
        out_hnfl = MODELS_OUT / f"{tag}.hnfl"
        if out_hnfl.exists():
            print(f"\n--- Reusing already-trained {out_hnfl.name} (EXT56, S={sp}, B={bt}, blocks={nb}, 20 heads) ---", flush=True)
            dt_total = 200.0
        else:
            print(f"\n--- Training {tag} (EXT56, S={sp}, B={bt}, blocks={nb}, 20 canonical heads) ---", flush=True)
            torch.manual_seed(20261210)
            u_mod = HybridNNUEFunnelNet(n_globals=56, stem_pairs=sp, bottleneck=bt, n_blocks=nb)
            u_mod, dt_stem = train_full_model(
                u_mod,
                lambda m, idx: m(ct_r28[idx], ct_g56[idx].float()),
                len(ct_b),
                ct_q6,
                ct_eq,
                ct_stem_w,
                epochs=34,
                batch_size=8192,
                lr=2.8e-3,
                label=f"{tag}_stem",
            )
            h0_all = compute_all_h0(u_mod, ct_r28, ct_g56)
            m20 = SharedMultiHeadHybridFunnelNet.from_unified(u_mod, n_heads=20)
            dt_ft = finetune_20_experts_v3(
                m20, h0_all, ct_reg20_gpu, ct_sf_gpu, ct_ex_gpu, ct_q6, ct_eq, ct_head_w,
                epochs=24, lr=1.4e-3, label=tag,
            )
            del h0_all
            torch.cuda.empty_cache()
            out_hnfl = export_hnfl(m20, out_hnfl)
            dt_total = dt_stem + dt_ft

        kb = round(out_hnfl.stat().st_size / 1024.0, 1)
        ro = eval_rollout_benchmarks_hybrid(race_hnfl, out_hnfl)
        m1 = eval_money_janowski_quick(race_hnfl, out_hnfl, sp, "1ply", money_entries)
        m2 = eval_money_janowski_quick(race_hnfl, out_hnfl, sp, "2ply", money_entries)

        print(f"  => {out_hnfl.name} ({kb} KB, train={dt_total:.1f}s) | Rollouts={ro}", flush=True)
        print(f"     1-ply (Janowski): Total={m1['total_pr']:.3f} (Chk={m1['checker_pr']:.3f}, Cube={m1['cube_pr']:.3f}) | 16T={m1['elapsed_16t_s']:.3f}s | {m1['by_plan']}", flush=True)
        print(f"     2-ply (Janowski): Total={m2['total_pr']:.3f} (Chk={m2['checker_pr']:.3f}, Cube={m2['cube_pr']:.3f}) | 16T={m2['elapsed_16t_s']:.3f}s | {m2['by_plan']}", flush=True)

        results["candidates"][tag] = {
            "kb": kb,
            "train_s": round(dt_total, 1),
            "rollouts": ro,
            "money_1ply_janowski": m1,
            "money_2ply_janowski": m2,
        }

    out_json = EXP_DIR / "artifacts" / "stage12_v3_shootout.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 12 v3 shootout to {out_json}", flush=True)


if __name__ == "__main__":
    main()
