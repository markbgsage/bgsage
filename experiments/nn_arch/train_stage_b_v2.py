#!/usr/bin/env python3
"""Stage B v2: Full-Corpus Zero-Leakage GPU Training with CONTACT44_GLOBALS
(adding O(1) exact backgame spare timing, backbone, backg, backg1, contain, and acontain)
plus L2-Resident Ultra-Fast Pure-Race HybridNNUE Models.

Trains on all available local Sage 5,184-path rollouts + GNUbg rollout corpora
(strictly deduplicated against 266,693 benchmark board orientations {b, flip(b)}).
Initializes both 6-head and 20-head specialist models directly from live unfolded
unified models (preserving active BatchNorm1d inside every specialist branch) and
includes dedicated s11v2 exit-pile calibration for backgame/containment/snake heads.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
MODELS_OUT = EXP_DIR / "models"

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))

import nn_arch_micro
from models_torch import BackgammonLoss, logits6_to_probs5, probs5_equity, probs5_to_outcomes6
from rrnn_export import (
    HybridNNUEFunnelNet,
    SharedMultiHeadHybridFunnelNet,
    export_hnfl,
)
from run_stage_a_shootout import (
    clamp_probs_to_boards_np,
    count_params,
    equity_np,
    load_benchmark_with_meta,
    score_rollout_benchmark,
)
from train_stage_b_full import (
    DEVICE,
    boards_to_void26,
    build_forbidden_benchmark_void26,
    find_data_file,
    load_deduped_corpus,
    train_full_model,
)

HEAD20_NAMES = [
    "00:race_race", "01:race_att", "02:race_prim", "03:race_anch",
    "04:att_race",  "05:att_att",  "06:att_prim",  "07:att_anch",
    "08:prim_race", "09:prim_att", "10:slow_hold", "11:anch_race",
    "12:anch_att",  "13:bg_deep",  "14:bg_middle", "15:bg_double",
    "16:bg_p3",     "17:contain",  "18:snake",     "19:massive",
]


def load_deduped_contact_corpus_v2(
    forbidden_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load all contact + specialist rollout sources in priority order with source-kind
    (`sage_flag`) and dedicated exit-pile head affinity (`exit_head20`).
    """
    # (filename, kind, sample_weight, dedicated_exit_head20_or_-1)
    ct_sources: list[tuple[str, str, float, int]] = [
        ("s11-att-race-rollout", "sage", 2.6, 4),
        ("s11-att-race-cont-rollout", "sage", 2.5, 4),
        ("s11-att-race-general-rollout", "sage", 1.6, -1),
        ("s11-bg-deep-train-s11v2-rollout", "sage", 2.8, 13),
        ("s11-bg-deep-exit-s11v2-rollout", "sage", 2.4, 13),
        ("s11-bg-middle-train-s11v2-rollout", "sage", 2.8, 14),
        ("s11-bg-middle-exit-s11v2-rollout", "sage", 2.4, 14),
        ("s11-bg-double-train-s11v2-rollout", "sage", 2.8, 15),
        ("s11-bg-double-exit-s11v2-rollout", "sage", 2.4, 15),
        ("s11-bg-containment-s11v2-rollout", "sage", 2.6, 17),
        ("s11-bg-containment-pile-s11v2-rollout", "sage", 2.6, 17),
        ("s11-bg-containment-exit-s11v2-rollout", "sage", 2.3, 17),
        ("s11-bg-containment-general-s11v2-rollout", "sage", 1.8, -1),
        ("s11-bg-containment-snakeexit-rollout", "sage", 2.3, 17),
        ("s11-bg-p3-exit-s11v2-rollout", "sage", 2.4, 16),
        ("s11-bg-snake-broad-rollout", "sage", 2.6, 18),
        ("s11-bg-snake-exit1-broad-rollout", "sage", 2.5, 18),
        ("s11-bg-massive-s11v2-rollout", "sage", 2.5, 19),
        ("s11-bg-massive-exit-s11v2-rollout", "sage", 2.2, 19),
        ("s11-bg-massive-nbhd-s11v2-rollout", "sage", 1.6, 19),
        ("player-backgame-train-rollout", "sage", 2.0, -1),
        ("opponent-backgame-train-rollout", "sage", 2.0, -1),
        ("pasko-gated-player-backgame-train-rollout", "sage", 2.0, -1),
        ("pasko-gated-opponent-backgame-train-rollout", "sage", 2.0, -1),
        ("pasko-gated-remainder-backgame-train-rollout", "sage", 1.7, -1),
        ("contact-train-data", "gnubg", 1.0, -1),
        ("crashed-train-data", "gnubg", 1.0, -1),
        ("racing-train-data", "gnubg", 1.0, -1),
        ("attacking-train-data", "gnubg", 1.0, -1),
        ("priming-train-data", "gnubg", 1.0, -1),
        ("anchoring-train-data", "gnubg", 1.0, -1),
    ]

    b_list, p_list, w_list, sf_list, ex_list = [], [], [], [], []
    for fname, kind, weight, ex_h in ct_sources:
        fp = find_data_file(fname)
        if fp is None:
            print(f"  [skip missing] {fname}", flush=True)
            continue
        b, p = (
            nn_arch_micro.load_rollout_train_fast(str(fp))
            if kind == "sage"
            else nn_arch_micro.load_gnubg_train_fast(str(fp))
        )
        reg6 = nn_arch_micro.classify_regime6_batch(b)
        mask = reg6 >= 0
        b, p = b[mask], p[mask]
        if len(b) == 0:
            continue
        keep = ~np.isin(boards_to_void26(b), forbidden_v)
        b_c, p_c = b[keep], p[keep]
        b_list.append(b_c)
        p_list.append(p_c)
        w_list.append(np.full(len(b_c), weight, dtype=np.float32))
        sf_list.append(np.full(len(b_c), 1 if kind == "sage" else 0, dtype=np.int8))
        ex_list.append(np.full(len(b_c), ex_h, dtype=np.int8))
        print(
            f"  + {fname:45s}: {len(b_c):9,d} clean rows (w={weight:.2f})",
            flush=True,
        )

    all_b = np.concatenate(b_list, axis=0)
    all_p = np.concatenate(p_list, axis=0)
    all_w = np.concatenate(w_list, axis=0)
    all_sf = np.concatenate(sf_list, axis=0)
    all_ex = np.concatenate(ex_list, axis=0)

    _, first_idx = np.unique(boards_to_void26(all_b), return_index=True)
    first_idx.sort()
    ct_b = np.ascontiguousarray(all_b[first_idx])
    ct_p = np.ascontiguousarray(all_p[first_idx])
    ct_w = np.ascontiguousarray(all_w[first_idx])
    ct_sf = np.ascontiguousarray(all_sf[first_idx])
    ct_ex = np.ascontiguousarray(all_ex[first_idx])
    ct_reg6 = nn_arch_micro.classify_regime6_batch(ct_b)
    ct_reg20 = nn_arch_micro.classify_regime20_batch(ct_b)
    print(f"  => Assembled {len(ct_b):,d} unique zero-leakage contact positions.", flush=True)
    return ct_b, ct_p, ct_w, ct_sf, ct_ex, ct_reg6, ct_reg20


@torch.no_grad()
def compute_all_h0(u_mod: HybridNNUEFunnelNet, r28_gpu: torch.Tensor, g_gpu: torch.Tensor) -> torch.Tensor:
    u_mod.eval()
    n = len(r28_gpu)
    S = u_mod.stem_pairs
    h0_all = torch.empty((n, S), dtype=torch.float16, device=DEVICE)
    for s in range(0, n, 32768):
        e = min(n, s + 32768)
        acc = u_mod.embed(r28_gpu[s:e].long()) + u_mod.glob_fc(g_gpu[s:e].float())
        acc = u_mod.stem_bn(acc)
        u0, v0 = acc.chunk(2, dim=-1)
        h0_all[s:e] = (torch.relu(u0) * v0).half()
    return h0_all


def finetune_6_experts_v2(
    multi_model: SharedMultiHeadHybridFunnelNet,
    h0_gpu: torch.Tensor,
    reg6_gpu: torch.Tensor,
    sf_gpu: torch.Tensor,
    ex_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    sw_gpu: torch.Tensor,
    epochs: int = 26,
    batch_size: int = 4096,
    lr: float = 1.5e-3,
    label: str = "",
) -> float:
    """Specialize 6 heads with live BatchNorm1d, giving extra priority to Sage 5,184-path
    s11v2 targets inside Backgame (head 4) and Containment/Snake (head 5) + exit boundary rows.
    """
    t0 = time.perf_counter()
    multi_model = multi_model.to(DEVICE)
    loss_fn = BackgammonLoss(eq_mse_weight=0.5, eq_l1_weight=0.15)
    regime_names = ["0:Racing", "1:Attacking", "2:Priming", "3:Anchoring", "4:Backgame/Mass", "5:Contain/Snake"]

    for k in range(6):
        branch = multi_model.experts[k]
        if k == 4:
            # Include dedicated backgame/massive exit piles (13, 14, 15, 19) so anchor-breaking boundary is crisp!
            in_reg = (reg6_gpu == 4) | (ex_gpu == 13) | (ex_gpu == 14) | (ex_gpu == 15) | (ex_gpu == 19)
        elif k == 5:
            in_reg = (reg6_gpu == 5) | (ex_gpu == 16) | (ex_gpu == 17) | (ex_gpu == 18)
        else:
            in_reg = reg6_gpu == k

        in_idx = torch.nonzero(in_reg, as_tuple=False).squeeze(1)
        out_idx_all = torch.nonzero(~in_reg, as_tuple=False).squeeze(1)

        in_w = sw_gpu[in_idx].clone()
        if k in (4, 5):
            # In Backgame & Containment/Snake, let Sage 5,184-path s11v2 rollouts dominate older GNUbg targets!
            is_sage = sf_gpu[in_idx] == 1
            in_w = torch.where(is_sage, in_w * 7.5, in_w * 1.0)
            ctx_scale = 0.25
        else:
            in_w = in_w * 6.0
            ctx_scale = 0.35

        n_ctx = min(len(out_idx_all), max(160000, len(in_idx)))
        ctx_idx = out_idx_all[torch.randperm(len(out_idx_all), device=DEVICE)[:n_ctx]]

        sub_idx = torch.cat([in_idx, ctx_idx], dim=0)
        sub_w = torch.cat([in_w, sw_gpu[ctx_idx] * ctx_scale], dim=0)
        n_sub = len(sub_idx)

        opt = torch.optim.AdamW(branch.parameters(), lr=lr, weight_decay=5e-5)
        steps_per_ep = max(1, (n_sub + batch_size - 1) // batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs * steps_per_ep, eta_min=lr * 0.03
        )

        for _ in range(epochs):
            branch.train()
            perm = torch.randperm(n_sub, device=DEVICE)
            for s in range(0, n_sub, batch_size):
                ps = perm[s : s + batch_size]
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
        print(
            f"    [{label} -> Head {regime_names[k]:15s}] {len(in_idx):8,d} regime + {n_ctx:7,d} ctx rows",
            flush=True,
        )

    multi_model.eval()
    dt = time.perf_counter() - t0
    print(f"    [{label}] All 6 specialist heads fine-tuned in {dt:.1f}s!", flush=True)
    return dt


def finetune_20_experts_v2(
    multi_model: SharedMultiHeadHybridFunnelNet,
    h0_gpu: torch.Tensor,
    reg20_gpu: torch.Tensor,
    sf_gpu: torch.Tensor,
    ex_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    sw_gpu: torch.Tensor,
    epochs: int = 24,
    lr: float = 1.2e-3,
    label: str = "",
) -> float:
    """Specialize 20 canonical S11R3 heads directly from live unfolded stem (active BatchNorm1d!)
    with dedicated exit-pile inclusion for specialist heads 4 and 13..19.
    """
    t0 = time.perf_counter()
    multi_model = multi_model.to(DEVICE)
    loss_fn = BackgammonLoss(eq_mse_weight=0.5, eq_l1_weight=0.15)

    for k in range(20):
        branch = multi_model.experts[k]
        in_reg = (reg20_gpu == k) | (ex_gpu == k)
        in_idx = torch.nonzero(in_reg, as_tuple=False).squeeze(1)
        out_idx_all = torch.nonzero(~in_reg, as_tuple=False).squeeze(1)

        n_sage_in = int((in_reg & (sf_gpu == 1)).sum().item())
        in_w = sw_gpu[in_idx].clone()
        if n_sage_in >= 25000:
            is_sage = sf_gpu[in_idx] == 1
            in_w = torch.where(is_sage, in_w * 8.0, in_w * 0.30)
        else:
            in_w = in_w * 6.0

        n_ctx = min(len(out_idx_all), 75000)
        ctx_idx = out_idx_all[torch.randperm(len(out_idx_all), device=DEVICE)[:n_ctx]]
        sub_idx = torch.cat([in_idx, ctx_idx], dim=0)
        sub_w = torch.cat([in_w, sw_gpu[ctx_idx] * 0.20], dim=0)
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


def quick_eval_specialist_rollouts(hnfl_race: Path, hnfl_cont: Path) -> dict[str, float]:
    eng = nn_arch_micro.NativeResReGLUEngine(str(hnfl_race), str(hnfl_cont), "", False, 0)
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
            pred = eng.evaluate_boards_batch(b, False)
            out[key] = round(score_rollout_benchmark(pred, b, p, meta)["er"], 2)
        else:
            fp = find_data_file(fname)
            b, p = nn_arch_micro.load_rollout_train_fast(str(fp))
            pred = eng.evaluate_boards_batch(b, False)
            clamped = clamp_probs_to_boards_np(pred, b)
            out[key] = round(float(np.abs(equity_np(clamped) - equity_np(p)).mean() * 1000.0), 2)
    return out


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261209)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {"models": {}}

    print("=== Stage B v2: Zero-Leakage GPU Training (L2 PureRace + CONTACT44_GLOBALS) ===", flush=True)
    forbidden_v = build_forbidden_benchmark_void26()

    # =========================================================================
    # PART 1: L2-Resident Ultra-Fast Pure-Race Models (S=64, B=16, 0b & 1b)
    # =========================================================================
    print("\n--- Part 1: L2-Resident Ultra-Fast Pure-Race Models ---", flush=True)
    pr_sources = [
        ("s11-purerace-rollout", "sage", 3.0),
        ("s11-purerace-general-rollout", "sage", 2.0),
        ("purerace-train-data", "gnubg", 1.0),
    ]
    pr_b, pr_p, pr_w, _ = load_deduped_corpus(pr_sources, forbidden_v, require_race=True)
    pr_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(pr_b)).to(DEVICE)
    pr_p_t = torch.from_numpy(pr_p).to(DEVICE)
    pr_q6 = probs5_to_outcomes6(pr_p_t).half()
    pr_eq = probs5_equity(pr_p_t)
    pr_sw = torch.from_numpy(pr_w).to(DEVICE)
    del pr_p_t

    pr_bm_b, pr_bm_p, pr_bm_meta = load_benchmark_with_meta("s11-purerace-benchmark")
    pr_bm_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(pr_bm_b)).to(DEVICE)

    for tag, sp, bt, nb in [
        ("race_ultra_s64_b16_0b", 64, 16, 0),
        ("race_turbo_s64_b16_1b", 64, 16, 1),
    ]:
        torch.manual_seed(20261209)
        rm = HybridNNUEFunnelNet(n_globals=0, stem_pairs=sp, bottleneck=bt, n_blocks=nb)
        rm, dt_r = train_full_model(
            rm,
            lambda m, idx: m(pr_r28[idx], None),
            len(pr_b),
            pr_q6,
            pr_eq,
            pr_sw,
            epochs=50,
            batch_size=4096,
            lr=3.5e-3,
            label=tag,
        )
        rm.eval()
        with torch.no_grad():
            rsc = score_rollout_benchmark(
                logits6_to_probs5(rm(pr_bm_r28, None)).cpu().numpy(),
                pr_bm_b,
                pr_bm_p,
                pr_bm_meta,
            )
        rp = export_hnfl(rm, MODELS_OUT / f"{tag}.hnfl")
        print(
            f"  => Exported {rp.name} ({rp.stat().st_size / 1024:.1f} KB) | "
            f"20k Rollout ER={rsc['er']:.2f} (vs S11R3 9.11), DecLoss={rsc['decision_loss_x1000']:.3f}",
            flush=True,
        )
        summary["models"][tag] = {
            "params": count_params(rm),
            "kb": round(rp.stat().st_size / 1024, 1),
            "train_s": round(dt_r, 1),
            **rsc,
        }

    del pr_b, pr_p, pr_w, pr_r28, pr_q6, pr_eq, pr_sw, pr_bm_r28
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: Full Contact + Backgame/Containment/Snake Corpus with CONTACT44_GLOBALS
    # =========================================================================
    print("\n--- Part 2: Assembling Full Contact Corpus with CONTACT44_GLOBALS (44 O(1) features) ---", flush=True)
    ct_b, ct_p, ct_w, ct_sf, ct_ex, ct_reg6, ct_reg20 = load_deduped_contact_corpus_v2(forbidden_v)

    t_enc = time.perf_counter()
    ct_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(ct_b)).to(DEVICE)
    ct_g44 = torch.from_numpy(nn_arch_micro.encode_contact44_batch(ct_b)).half().to(DEVICE)
    ct_p_t = torch.from_numpy(ct_p).to(DEVICE)
    ct_q6 = probs5_to_outcomes6(ct_p_t).half()
    ct_eq = probs5_equity(ct_p_t)
    ct_sw = torch.from_numpy(ct_w).to(DEVICE)
    ct_sf_gpu = torch.from_numpy(ct_sf).to(DEVICE)
    ct_ex_gpu = torch.from_numpy(ct_ex).to(DEVICE)
    ct_reg6_gpu = torch.from_numpy(ct_reg6).to(DEVICE)
    ct_reg20_gpu = torch.from_numpy(ct_reg20).to(DEVICE)
    del ct_p_t, ct_b, ct_p, ct_w
    print(
        f"  Encoded {len(ct_r28):,d} CONTACT44 rows to GPU in {time.perf_counter() - t_enc:.2f}s "
        f"(VRAM allocated: {torch.cuda.memory_allocated() / (1024**2):.0f} MB)",
        flush=True,
    )

    race_fast_p = MODELS_OUT / "race_fast_s96_b32_1b.hnfl"
    race_acc_p = MODELS_OUT / "race_acc_s128_b32_1b.hnfl"

    # 2A. Turbo v2 (S=96, B=32, 1b, 44 globals) -> 6H
    print("\n--- Training 2A: Cont_v2_Turbo (S=96, B=32, 1b, 44 globals) ---", flush=True)
    torch.manual_seed(20261209)
    m_tu = HybridNNUEFunnelNet(n_globals=44, stem_pairs=96, bottleneck=32, n_blocks=1)
    m_tu, dt_tu = train_full_model(
        m_tu,
        lambda m, idx: m(ct_r28[idx], ct_g44[idx].float()),
        len(ct_r28),
        ct_q6,
        ct_eq,
        ct_sw,
        epochs=45,
        batch_size=4096,
        lr=3.5e-3,
        label="Turbo_v2_1H_S96_B32_1b",
    )
    h0_tu = compute_all_h0(m_tu, ct_r28, ct_g44)
    m_tu6 = SharedMultiHeadHybridFunnelNet.from_unified(m_tu, n_heads=6).to(DEVICE)
    dt_tu6 = finetune_6_experts_v2(
        m_tu6, h0_tu, ct_reg6_gpu, ct_sf_gpu, ct_ex_gpu, ct_q6, ct_eq, ct_sw, epochs=26, label="Turbo_v2_6H"
    )
    del h0_tu, m_tu
    p_tu6 = export_hnfl(m_tu6, MODELS_OUT / "cont_v2_turbo_6h_s96_b32_1b.hnfl")
    sc_tu6 = quick_eval_specialist_rollouts(race_fast_p, p_tu6)
    print(f"  => Exported {p_tu6.name} ({p_tu6.stat().st_size / 1024:.1f} KB) | Rollouts: {sc_tu6}", flush=True)
    summary["models"]["cont_v2_turbo_6h_s96_b32_1b"] = {
        "params": count_params(m_tu6),
        "kb": round(p_tu6.stat().st_size / 1024, 1),
        "train_s": round(dt_tu + dt_tu6, 1),
        "rollouts": sc_tu6,
    }
    del m_tu6
    torch.cuda.empty_cache()

    # 2B. Sweet v2 (S=160, B=32, 2b, 44 globals) -> 6H AND 20H
    print("\n--- Training 2B: Cont_v2_Sweet (S=160, B=32, 2b, 44 globals) ---", flush=True)
    torch.manual_seed(20261209)
    m_sw = HybridNNUEFunnelNet(n_globals=44, stem_pairs=160, bottleneck=32, n_blocks=2)
    m_sw, dt_sw = train_full_model(
        m_sw,
        lambda m, idx: m(ct_r28[idx], ct_g44[idx].float()),
        len(ct_r28),
        ct_q6,
        ct_eq,
        ct_sw,
        epochs=48,
        batch_size=4096,
        lr=3.3e-3,
        label="Sweet_v2_1H_S160_B32_2b",
    )
    h0_sw = compute_all_h0(m_sw, ct_r28, ct_g44)

    m_sw6 = SharedMultiHeadHybridFunnelNet.from_unified(m_sw, n_heads=6).to(DEVICE)
    dt_sw6 = finetune_6_experts_v2(
        m_sw6, h0_sw, ct_reg6_gpu, ct_sf_gpu, ct_ex_gpu, ct_q6, ct_eq, ct_sw, epochs=26, label="Sweet_v2_6H"
    )
    p_sw6 = export_hnfl(m_sw6, MODELS_OUT / "cont_v2_sweet_6h_s160_b32_2b.hnfl")
    sc_sw6 = quick_eval_specialist_rollouts(race_fast_p, p_sw6)
    print(f"  => Exported {p_sw6.name} ({p_sw6.stat().st_size / 1024:.1f} KB) | Rollouts: {sc_sw6}", flush=True)
    summary["models"]["cont_v2_sweet_6h_s160_b32_2b"] = {
        "params": count_params(m_sw6),
        "kb": round(p_sw6.stat().st_size / 1024, 1),
        "train_s": round(dt_sw + dt_sw6, 1),
        "rollouts": sc_sw6,
    }
    del m_sw6

    m_sw20 = SharedMultiHeadHybridFunnelNet.from_unified(m_sw, n_heads=20).to(DEVICE)
    dt_sw20 = finetune_20_experts_v2(
        m_sw20, h0_sw, ct_reg20_gpu, ct_sf_gpu, ct_ex_gpu, ct_q6, ct_eq, ct_sw, epochs=24, label="Sweet_v2_20H"
    )
    p_sw20 = export_hnfl(m_sw20, MODELS_OUT / "cont_v2_sweet_20h_s160_b32_2b.hnfl")
    sc_sw20 = quick_eval_specialist_rollouts(race_fast_p, p_sw20)
    print(f"  => Exported {p_sw20.name} ({p_sw20.stat().st_size / 1024:.1f} KB) | Rollouts: {sc_sw20}", flush=True)
    summary["models"]["cont_v2_sweet_20h_s160_b32_2b"] = {
        "params": count_params(m_sw20),
        "kb": round(p_sw20.stat().st_size / 1024, 1),
        "train_s": round(dt_sw + dt_sw20, 1),
        "rollouts": sc_sw20,
    }
    del h0_sw, m_sw, m_sw20
    torch.cuda.empty_cache()

    # 2C. Strong v2 (S=160, B=64, 2b, 44 globals) -> 6H AND 20H
    print("\n--- Training 2C: Cont_v2_Strong (S=160, B=64, 2b, 44 globals) ---", flush=True)
    torch.manual_seed(20261209)
    m_st = HybridNNUEFunnelNet(n_globals=44, stem_pairs=160, bottleneck=64, n_blocks=2)
    m_st, dt_st = train_full_model(
        m_st,
        lambda m, idx: m(ct_r28[idx], ct_g44[idx].float()),
        len(ct_r28),
        ct_q6,
        ct_eq,
        ct_sw,
        epochs=48,
        batch_size=4096,
        lr=3.2e-3,
        label="Strong_v2_1H_S160_B64_2b",
    )
    h0_st = compute_all_h0(m_st, ct_r28, ct_g44)

    m_st6 = SharedMultiHeadHybridFunnelNet.from_unified(m_st, n_heads=6).to(DEVICE)
    dt_st6 = finetune_6_experts_v2(
        m_st6, h0_st, ct_reg6_gpu, ct_sf_gpu, ct_ex_gpu, ct_q6, ct_eq, ct_sw, epochs=26, label="Strong_v2_6H"
    )
    p_st6 = export_hnfl(m_st6, MODELS_OUT / "cont_v2_strong_6h_s160_b64_2b.hnfl")
    sc_st6 = quick_eval_specialist_rollouts(race_acc_p, p_st6)
    print(f"  => Exported {p_st6.name} ({p_st6.stat().st_size / 1024:.1f} KB) | Rollouts: {sc_st6}", flush=True)
    summary["models"]["cont_v2_strong_6h_s160_b64_2b"] = {
        "params": count_params(m_st6),
        "kb": round(p_st6.stat().st_size / 1024, 1),
        "train_s": round(dt_st + dt_st6, 1),
        "rollouts": sc_st6,
    }
    del m_st6

    m_st20 = SharedMultiHeadHybridFunnelNet.from_unified(m_st, n_heads=20).to(DEVICE)
    dt_st20 = finetune_20_experts_v2(
        m_st20, h0_st, ct_reg20_gpu, ct_sf_gpu, ct_ex_gpu, ct_q6, ct_eq, ct_sw, epochs=24, label="Strong_v2_20H"
    )
    p_st20 = export_hnfl(m_st20, MODELS_OUT / "cont_v2_strong_20h_s160_b64_2b.hnfl")
    sc_st20 = quick_eval_specialist_rollouts(race_acc_p, p_st20)
    print(f"  => Exported {p_st20.name} ({p_st20.stat().st_size / 1024:.1f} KB) | Rollouts: {sc_st20}", flush=True)
    summary["models"]["cont_v2_strong_20h_s160_b64_2b"] = {
        "params": count_params(m_st20),
        "kb": round(p_st20.stat().st_size / 1024, 1),
        "train_s": round(dt_st + dt_st20, 1),
        "rollouts": sc_st20,
    }
    del h0_st, m_st, m_st20

    out_json = EXP_DIR / "artifacts" / "stage_b_v2_training_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full Stage B v2 training summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
