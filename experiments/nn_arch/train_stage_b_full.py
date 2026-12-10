#!/usr/bin/env python3
"""Stage B: Full-Corpus Zero-Leakage GPU Supervised Training for Pareto-Optimal
CPU-First Backgammon Neural Network Architectures.

Trains on all available local Sage 5,184-path rollouts + GNUbg rollout corpora (~3.3M unique
post-move positions across PureRace, Contact, Crashed, Attacking-Race, Deep/Middle/Double
Backgames, Pasko Backgames, Early/Late Containment, Snake, and Massive Backgame), strictly
deduplicated in BOTH board orientations against all 13 held-out rollout benchmarks AND
money_benchmark decision positions.

Exports compact folded binary weights (.hnfl / .fgnn) into `experiments/nn_arch/models/`.
"""

from __future__ import annotations

import gzip
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
DROPBOX_DATA = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage\data")
MODELS_OUT = EXP_DIR / "models"

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))

import nn_arch_micro
from models_torch import BackgammonLoss, logits6_to_probs5, probs5_equity, probs5_to_outcomes6
from rrnn_export import (
    FunnelGatedResNet,
    HybridNNUEFunnelNet,
    SharedMultiHeadFunnelNet,
    SharedMultiHeadHybridFunnelNet,
    export_fgnn,
    export_hnfl,
)
from run_stage_a3_reglu import flip_boards_np
from run_stage_a_shootout import count_params, load_benchmark_with_meta, score_rollout_benchmark

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOID26 = np.dtype((np.void, 26))


def find_data_file(name: str) -> Path | None:
    p1 = BGSAGE_ROOT / "data" / name
    if p1.exists():
        return p1
    p2 = DROPBOX_DATA / name
    if p2.exists():
        return p2
    return None


def boards_to_void26(b: np.ndarray) -> np.ndarray:
    c = np.ascontiguousarray(b, dtype=np.int8)
    return c.view(VOID26).ravel()


def build_forbidden_benchmark_void26() -> np.ndarray:
    """Collect EVERY board (and flipped orientation) from all held-out rollout benchmarks
    plus money_benchmark so zero test positions can ever leak into training.
    """
    bench_files = [
        "s11-purerace-benchmark-rollout",
        "s11-att-race-benchmark-rollout",
        "s11-bg-deep-benchmark-s11v2-rollout",
        "s11-bg-middle-benchmark-s11v2-rollout",
        "s11-bg-double-benchmark-s11v2-rollout",
        "s11-bg-deep-benchmark-rollout",
        "s11-bg-middle-benchmark-rollout",
        "s11-bg-double-benchmark-rollout",
        "player-backgame-benchmark-rollout",
        "opponent-backgame-benchmark-rollout",
        "pasko-benchmark-rollout",
        "pasko-gated-player-backgame-benchmark-rollout",
        "pasko-gated-opponent-backgame-benchmark-rollout",
        "pasko-gated-remainder-backgame-benchmark-rollout",
        "pasko-player-backgame-benchmark-rollout",
        "pasko-opponent-backgame-benchmark-rollout",
    ]
    chunks: list[np.ndarray] = []
    loaded_names: list[str] = []
    for name in bench_files:
        fp = find_data_file(name)
        if fp is not None:
            b, _ = nn_arch_micro.load_rollout_train_fast(str(fp))
            chunks.append(b)
            chunks.append(flip_boards_np(b))
            loaded_names.append(f"{name}({len(b):,d})")

    # Also exclude money_benchmark pre-move and flipped boards
    mb_gz = BGSAGE_ROOT / "data" / "money_benchmark" / "benchmark.json.gz"
    if mb_gz.exists():
        with gzip.open(mb_gz, "rt", encoding="utf-8") as f:
            mb = json.load(f)
        mb_b = np.array([d["board"] for d in mb["decisions"]], dtype=np.int8)
        chunks.append(mb_b)
        chunks.append(flip_boards_np(mb_b))
        loaded_names.append(f"money_benchmark({len(mb_b):,d})")

    all_b = np.concatenate(chunks, axis=0)
    uniq_v = np.unique(boards_to_void26(all_b))
    print(
        f"Built zero-leakage exclusion index: {len(uniq_v):,d} unique board orientations "
        f"across {len(loaded_names)} benchmark sets.",
        flush=True,
    )
    return uniq_v


def load_deduped_corpus(
    sources: list[tuple[str, str, float]],
    forbidden_v: np.ndarray,
    require_race: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load (filename, kind['sage'|'gnubg'], weight) in priority order, exclude forbidden
    boards, filter by race/contact if requested, and deduplicate keeping first (highest-priority).
    """
    b_list: list[np.ndarray] = []
    p_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []

    for fname, kind, weight in sources:
        fp = find_data_file(fname)
        if fp is None:
            print(f"  [skip missing] {fname}", flush=True)
            continue
        if kind == "sage":
            b, p = nn_arch_micro.load_rollout_train_fast(str(fp))
        else:
            b, p = nn_arch_micro.load_gnubg_train_fast(str(fp))

        reg = nn_arch_micro.classify_regime6_batch(b)
        if require_race is True:
            mask = reg < 0
        elif require_race is False:
            mask = reg >= 0
        else:
            mask = np.ones(len(b), dtype=bool)

        b, p = b[mask], p[mask]
        if len(b) == 0:
            continue
        keep = ~np.isin(boards_to_void26(b), forbidden_v)
        b_clean, p_clean = b[keep], p[keep]
        removed = len(b) - len(b_clean)
        b_list.append(b_clean)
        p_list.append(p_clean)
        w_list.append(np.full(len(b_clean), weight, dtype=np.float32))
        print(
            f"  + {fname:45s}: {len(b_clean):9,d} clean rows (w={weight:.2f}, excluded {removed:,d})",
            flush=True,
        )

    all_b = np.concatenate(b_list, axis=0)
    all_p = np.concatenate(p_list, axis=0)
    all_w = np.concatenate(w_list, axis=0)

    # Deduplicate within training set keeping the FIRST occurrence (Sage rollout priority!)
    _, first_idx = np.unique(boards_to_void26(all_b), return_index=True)
    first_idx.sort()
    uniq_b = np.ascontiguousarray(all_b[first_idx])
    uniq_p = np.ascontiguousarray(all_p[first_idx])
    uniq_w = np.ascontiguousarray(all_w[first_idx])
    uniq_reg = nn_arch_micro.classify_regime6_batch(uniq_b)
    print(
        f"  => Assembled {len(uniq_b):,d} unique zero-leakage positions (from {len(all_b):,d} raw clean rows).",
        flush=True,
    )
    return uniq_b, uniq_p, uniq_w, uniq_reg


def train_full_model(
    model: nn.Module,
    step_fn,
    n_rows: int,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    sw_gpu: torch.Tensor,
    epochs: int = 45,
    batch_size: int = 4096,
    lr: float = 3.5e-3,
    weight_decay: float = 6e-5,
    label: str = "",
) -> tuple[nn.Module, float]:
    model = model.to(DEVICE)
    loss_fn = BackgammonLoss(eq_mse_weight=0.5, eq_l1_weight=0.15)
    # Use lower weight decay on EmbeddingBag so rare stack-height rows don't decay toward 0
    embed_params, other_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed" in pname or "bn" in pname or "bias" in pname:
            embed_params.append(p)
        else:
            other_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "weight_decay": weight_decay},
            {"params": embed_params, "weight_decay": 1e-6},
        ],
        lr=lr,
    )
    steps_per_ep = max(1, (n_rows + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * steps_per_ep, eta_min=lr * 0.02
    )

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_rows, device=DEVICE)
        ep_loss = 0.0
        n_b = 0
        for s in range(0, n_rows, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 32:
                continue
            opt.zero_grad(set_to_none=True)
            logits = step_fn(model, idx)
            loss = loss_fn(logits, q6_gpu[idx].float(), eq_gpu[idx], sw_gpu[idx])
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += float(loss.detach())
            n_b += 1
        if ep == 1 or ep % 15 == 0 or ep == epochs:
            print(
                f"    [{label}] epoch {ep:2d}/{epochs} | loss={ep_loss / max(n_b, 1):.4f} | "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    return model, time.perf_counter() - t0


def finetune_6_experts_from_precomputed_h0(
    multi_model: SharedMultiHeadHybridFunnelNet | SharedMultiHeadFunnelNet,
    h0_gpu: torch.Tensor,  # [N, S] float16
    reg_gpu: torch.Tensor,  # [N] int8 in 0..5
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    sw_gpu: torch.Tensor,
    epochs: int = 24,
    batch_size: int = 4096,
    lr: float = 1.5e-3,
    label: str = "",
) -> float:
    """Freeze the shared stem + stem_bn (already locked in eval mode!) and specialize each
    of the 6 tiny FunnelExpertBranch heads on its regime (6.0x regime boost + 0.30x global anchor).
    """
    t0 = time.perf_counter()
    multi_model = multi_model.to(DEVICE)
    loss_fn = BackgammonLoss(eq_mse_weight=0.5, eq_l1_weight=0.15)
    n_rows = h0_gpu.shape[0]
    regime_names = ["0:Racing", "1:Attacking", "2:Priming", "3:Anchoring", "4:Backgame/Mass", "5:Contain/Snake"]

    for k in range(6):
        branch = multi_model.experts[k]
        in_reg = (reg_gpu == k)
        n_in = int(in_reg.sum().item())
        # Combine all in-regime rows (boosted 6x) + a 250k random global sample (0.35x) for smooth boundary calibration!
        in_idx = torch.nonzero(in_reg, as_tuple=False).squeeze(1)
        out_idx_all = torch.nonzero(~in_reg, as_tuple=False).squeeze(1)
        n_ctx = min(len(out_idx_all), max(180000, n_in))
        ctx_perm = torch.randperm(len(out_idx_all), device=DEVICE)[:n_ctx]
        ctx_idx = out_idx_all[ctx_perm]

        sub_idx = torch.cat([in_idx, ctx_idx], dim=0)
        sub_w = torch.cat([
            sw_gpu[in_idx] * 6.0,
            sw_gpu[ctx_idx] * 0.35,
        ], dim=0)
        n_sub = len(sub_idx)

        opt = torch.optim.AdamW(branch.parameters(), lr=lr, weight_decay=5e-5)
        steps_per_ep = max(1, (n_sub + batch_size - 1) // batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=lr * 0.03)

        for ep in range(epochs):
            branch.train()
            perm = torch.randperm(n_sub, device=DEVICE)
            for s in range(0, n_sub, batch_size):
                p_slice = perm[s : s + batch_size]
                if len(p_slice) < 32:
                    continue
                r_idx = sub_idx[p_slice]
                opt.zero_grad(set_to_none=True)
                logits = branch.forward_from_h0(h0_gpu[r_idx].float())
                loss = loss_fn(logits, q6_gpu[r_idx].float(), eq_gpu[r_idx], sub_w[p_slice])
                loss.backward()
                opt.step()
                sched.step()
        branch.eval()
        print(
            f"    [{label} -> Head {regime_names[k]:15s}] specialized on {n_in:8,d} regime + {n_ctx:7,d} context rows",
            flush=True,
        )

    multi_model.eval()
    dt = time.perf_counter() - t0
    print(f"    [{label}] All 6 specialist heads fine-tuned in {dt:.1f}s!", flush=True)
    return dt


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261208)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {"models": {}}

    print("=== Stage B: Full-Corpus Zero-Leakage GPU Training ===", flush=True)
    forbidden_v = build_forbidden_benchmark_void26()

    # =========================================================================
    # PART 1: Full Pure-Race Corpus (~800k clean rows)
    # =========================================================================
    print("\n--- Assembling Pure-Race Full Corpus ---", flush=True)
    pr_sources = [
        ("s11-purerace-rollout", "sage", 3.0),
        ("s11-purerace-general-rollout", "sage", 2.0),
        ("purerace-train-data", "gnubg", 1.0),
    ]
    pr_b, pr_p, pr_w, _ = load_deduped_corpus(pr_sources, forbidden_v, require_race=True)

    pr_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(pr_b)).to(DEVICE)
    pr_g6 = torch.from_numpy(nn_arch_micro.encode_race6_batch(pr_b)).half().to(DEVICE)
    pr_p_t = torch.from_numpy(pr_p).to(DEVICE)
    pr_q6 = probs5_to_outcomes6(pr_p_t).half()
    pr_eq = probs5_equity(pr_p_t)
    pr_sw = torch.from_numpy(pr_w).to(DEVICE)
    del pr_p_t

    pr_bm_b, pr_bm_p, pr_bm_meta = load_benchmark_with_meta("s11-purerace-benchmark")
    pr_bm_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(pr_bm_b)).to(DEVICE)
    pr_bm_g6 = torch.from_numpy(nn_arch_micro.encode_race6_batch(pr_bm_b)).to(DEVICE)

    # 1A. Race_Fast (0-global 808-table S=96, B=32, 1b -> ultra-fast INT8 & FP32!)
    torch.manual_seed(20261208)
    race_fast = HybridNNUEFunnelNet(n_globals=0, stem_pairs=96, bottleneck=32, n_blocks=1)
    race_fast, dt_rf = train_full_model(
        race_fast, lambda m, idx: m(pr_r28[idx], None),
        len(pr_b), pr_q6, pr_eq, pr_sw,
        epochs=50, batch_size=4096, lr=3.5e-3, label="Race_Fast_S96_B32_1b",
    )
    race_fast.eval()
    with torch.no_grad():
        rf_sc = score_rollout_benchmark(logits6_to_probs5(race_fast(pr_bm_r28, None)).cpu().numpy(), pr_bm_b, pr_bm_p, pr_bm_meta)
    rf_path = export_hnfl(race_fast, MODELS_OUT / "race_fast_s96_b32_1b.hnfl")
    print(f"  => Exported {rf_path.name} ({rf_path.stat().st_size / 1024:.1f} KB) | 20k Rollout ER={rf_sc['er']:.2f} (vs S11R3 9.11), DecLoss={rf_sc['decision_loss_x1000']:.3f}", flush=True)
    summary["models"]["race_fast_s96_b32_1b"] = {"params": count_params(race_fast), "kb": round(rf_path.stat().st_size / 1024, 1), "train_s": round(dt_rf, 1), **rf_sc}

    # 1B. Race_Acc (6-global + 808-table S=128, B=32, 1b)
    torch.manual_seed(20261208)
    race_acc = HybridNNUEFunnelNet(n_globals=6, stem_pairs=128, bottleneck=32, n_blocks=1)
    race_acc, dt_ra = train_full_model(
        race_acc, lambda m, idx: m(pr_r28[idx], pr_g6[idx].float()),
        len(pr_b), pr_q6, pr_eq, pr_sw,
        epochs=50, batch_size=4096, lr=3.5e-3, label="Race_Acc_S128_B32_1b",
    )
    race_acc.eval()
    with torch.no_grad():
        ra_sc = score_rollout_benchmark(logits6_to_probs5(race_acc(pr_bm_r28, pr_bm_g6)).cpu().numpy(), pr_bm_b, pr_bm_p, pr_bm_meta)
    ra_path = export_hnfl(race_acc, MODELS_OUT / "race_acc_s128_b32_1b.hnfl")
    print(f"  => Exported {ra_path.name} ({ra_path.stat().st_size / 1024:.1f} KB) | 20k Rollout ER={ra_sc['er']:.2f} (vs S11R3 9.11), DecLoss={ra_sc['decision_loss_x1000']:.3f}", flush=True)
    summary["models"]["race_acc_s128_b32_1b"] = {"params": count_params(race_acc), "kb": round(ra_path.stat().st_size / 1024, 1), "train_s": round(dt_ra, 1), **ra_sc}

    del pr_b, pr_p, pr_w, pr_r28, pr_g6, pr_q6, pr_eq, pr_sw, pr_bm_r28, pr_bm_g6
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: Full Contact + All Specialist Regimes Corpus (~2.8M unique rows)
    # =========================================================================
    print("\n--- Assembling Full Contact + Specialist Regimes Corpus ---", flush=True)
    ct_sources = [
        # Sage 5,184-path rollout piles FIRST (highest priority on deduplication!)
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
        # GNUbg full rollout corpora (general + plan-specific)
        ("contact-train-data", "gnubg", 1.0),
        ("crashed-train-data", "gnubg", 1.0),
        ("racing-train-data", "gnubg", 1.0),
        ("attacking-train-data", "gnubg", 1.0),
        ("priming-train-data", "gnubg", 1.0),
        ("anchoring-train-data", "gnubg", 1.0),
    ]
    ct_b, ct_p, ct_w, ct_reg = load_deduped_corpus(ct_sources, forbidden_v, require_race=False)

    for k in range(6):
        print(f"    Regime {k}: {int((ct_reg == k).sum()):9,d} unique positions", flush=True)

    t_enc = time.perf_counter()
    ct_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(ct_b)).to(DEVICE)
    ct_g32 = torch.from_numpy(nn_arch_micro.encode_contact32_batch(ct_b)).half().to(DEVICE)
    ct_p_t = torch.from_numpy(ct_p).to(DEVICE)
    ct_q6 = probs5_to_outcomes6(ct_p_t).half()
    ct_eq = probs5_equity(ct_p_t)
    ct_sw = torch.from_numpy(ct_w).to(DEVICE)
    ct_reg_gpu = torch.from_numpy(ct_reg).to(DEVICE)
    del ct_p_t, ct_p, ct_w
    print(
        f"  Encoded {len(ct_b):,d} contact rows to GPU in {time.perf_counter() - t_enc:.2f}s "
        f"(VRAM allocated: {torch.cuda.memory_allocated() / (1024**2):.0f} MB)",
        flush=True,
    )

    ar_bm_b, ar_bm_p, ar_bm_meta = load_benchmark_with_meta("s11-att-race-benchmark")
    ar_bm_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(ar_bm_b)).to(DEVICE)
    ar_bm_g32 = torch.from_numpy(nn_arch_micro.encode_contact32_batch(ar_bm_b)).to(DEVICE)
    ar_bm_reg = torch.from_numpy(nn_arch_micro.classify_regime6_batch(ar_bm_b)).long().to(DEVICE)

    def eval_ar_hybrid(m):
        m.eval()
        with torch.no_grad():
            if isinstance(m, SharedMultiHeadHybridFunnelNet):
                c_m = ar_bm_reg >= 0
                reg_clamped = ar_bm_reg.clamp(min=0)
                logits = m.forward_routed(ar_bm_r28, ar_bm_g32, reg_clamped)
            else:
                logits = m(ar_bm_r28, ar_bm_g32)
            p5 = logits6_to_probs5(logits).cpu().numpy()
        return score_rollout_benchmark(p5, ar_bm_b, ar_bm_p, ar_bm_meta)

    @torch.no_grad()
    def compute_all_h0_hybrid(u_mod: HybridNNUEFunnelNet) -> torch.Tensor:
        u_mod.eval()
        n = len(ct_r28)
        S = u_mod.stem_pairs
        h0_all = torch.empty((n, S), dtype=torch.float16, device=DEVICE)
        for s in range(0, n, 32768):
            e = min(n, s + 32768)
            acc = u_mod.embed(ct_r28[s:e].long()) + u_mod.glob_fc(ct_g32[s:e].float())
            acc = u_mod.stem_bn(acc)
            u0, v0 = acc.chunk(2, dim=-1)
            h0_all[s:e] = (torch.relu(u0) * v0).half()
        return h0_all

    # 2A. Turbo Unified (S=96, B=32, 1b)
    print("\n--- Training 2A: Cont_Turbo_1H (S=96, B=32, 1b) ---", flush=True)
    torch.manual_seed(20261208)
    m_turbo = HybridNNUEFunnelNet(n_globals=32, stem_pairs=96, bottleneck=32, n_blocks=1)
    m_turbo, dt_tu = train_full_model(
        m_turbo, lambda m, idx: m(ct_r28[idx], ct_g32[idx].float()),
        len(ct_r28), ct_q6, ct_eq, ct_sw,
        epochs=45, batch_size=4096, lr=3.5e-3, label="Turbo_1H_S96_B32_1b",
    )
    sc_tu = eval_ar_hybrid(m_turbo)
    p_tu = export_hnfl(m_turbo, MODELS_OUT / "cont_turbo_1h_s96_b32_1b.hnfl")
    print(f"  => Exported {p_tu.name} ({p_tu.stat().st_size / 1024:.1f} KB) | att_race ER={sc_tu['er']:.2f} (vs 21.77)", flush=True)
    summary["models"]["cont_turbo_1h_s96_b32_1b"] = {"params": count_params(m_turbo), "kb": round(p_tu.stat().st_size / 1024, 1), "train_s": round(dt_tu, 1), **sc_tu}

    # Also build Turbo_6H_S96_B32_1b! (Costs only ~15s extra on precomputed h0!)
    h0_tu = compute_all_h0_hybrid(m_turbo)
    m_turbo_6h = SharedMultiHeadHybridFunnelNet.from_unified(m_turbo, n_heads=6).to(DEVICE)
    dt_tu6 = finetune_6_experts_from_precomputed_h0(
        m_turbo_6h, h0_tu, ct_reg_gpu, ct_q6, ct_eq, ct_sw, epochs=24, label="Turbo_6H_S96_B32_1b"
    )
    del h0_tu
    sc_tu6 = eval_ar_hybrid(m_turbo_6h)
    p_tu6 = export_hnfl(m_turbo_6h, MODELS_OUT / "cont_turbo_6h_s96_b32_1b.hnfl")
    print(f"  => Exported {p_tu6.name} ({p_tu6.stat().st_size / 1024:.1f} KB) | att_race ER={sc_tu6['er']:.2f} (vs 21.77)", flush=True)
    summary["models"]["cont_turbo_6h_s96_b32_1b"] = {"params": count_params(m_turbo_6h), "kb": round(p_tu6.stat().st_size / 1024, 1), "train_s": round(dt_tu + dt_tu6, 1), **sc_tu6}
    del m_turbo, m_turbo_6h
    torch.cuda.empty_cache()

    # 2B. Fast Unified & Fast 6-Head (S=128, B=32, 2b)
    print("\n--- Training 2B: Cont_Fast_1H & Cont_Fast_6H (S=128, B=32, 2b) ---", flush=True)
    torch.manual_seed(20261208)
    m_fast = HybridNNUEFunnelNet(n_globals=32, stem_pairs=128, bottleneck=32, n_blocks=2)
    m_fast, dt_fa = train_full_model(
        m_fast, lambda m, idx: m(ct_r28[idx], ct_g32[idx].float()),
        len(ct_r28), ct_q6, ct_eq, ct_sw,
        epochs=45, batch_size=4096, lr=3.5e-3, label="Fast_1H_S128_B32_2b",
    )
    sc_fa = eval_ar_hybrid(m_fast)
    p_fa = export_hnfl(m_fast, MODELS_OUT / "cont_fast_1h_s128_b32_2b.hnfl")
    print(f"  => Exported {p_fa.name} ({p_fa.stat().st_size / 1024:.1f} KB) | att_race ER={sc_fa['er']:.2f} (vs 21.77)", flush=True)
    summary["models"]["cont_fast_1h_s128_b32_2b"] = {"params": count_params(m_fast), "kb": round(p_fa.stat().st_size / 1024, 1), "train_s": round(dt_fa, 1), **sc_fa}

    h0_fa = compute_all_h0_hybrid(m_fast)
    m_fast_6h = SharedMultiHeadHybridFunnelNet.from_unified(m_fast, n_heads=6).to(DEVICE)
    dt_fa6 = finetune_6_experts_from_precomputed_h0(
        m_fast_6h, h0_fa, ct_reg_gpu, ct_q6, ct_eq, ct_sw, epochs=24, label="Fast_6H_S128_B32_2b"
    )
    del h0_fa
    sc_fa6 = eval_ar_hybrid(m_fast_6h)
    p_fa6 = export_hnfl(m_fast_6h, MODELS_OUT / "cont_fast_6h_s128_b32_2b.hnfl")
    print(f"  => Exported {p_fa6.name} ({p_fa6.stat().st_size / 1024:.1f} KB) | att_race ER={sc_fa6['er']:.2f} (vs 21.77)", flush=True)
    summary["models"]["cont_fast_6h_s128_b32_2b"] = {"params": count_params(m_fast_6h), "kb": round(p_fa6.stat().st_size / 1024, 1), "train_s": round(dt_fa + dt_fa6, 1), **sc_fa6}
    del m_fast, m_fast_6h
    torch.cuda.empty_cache()

    # 2C. Strong Unified & Strong 6-Head (S=160, B=64, 2b -> 160%32==0 & 64%32==0 so INT8 & FP32 ready!)
    print("\n--- Training 2C: Cont_Strong_1H & Cont_Strong_6H (S=160, B=64, 2b) ---", flush=True)
    torch.manual_seed(20261208)
    m_str = HybridNNUEFunnelNet(n_globals=32, stem_pairs=160, bottleneck=64, n_blocks=2)
    m_str, dt_st = train_full_model(
        m_str, lambda m, idx: m(ct_r28[idx], ct_g32[idx].float()),
        len(ct_r28), ct_q6, ct_eq, ct_sw,
        epochs=45, batch_size=4096, lr=3.2e-3, label="Strong_1H_S160_B64_2b",
    )
    sc_st = eval_ar_hybrid(m_str)
    p_st = export_hnfl(m_str, MODELS_OUT / "cont_strong_1h_s160_b64_2b.hnfl")
    print(f"  => Exported {p_st.name} ({p_st.stat().st_size / 1024:.1f} KB) | att_race ER={sc_st['er']:.2f} (vs 21.77)", flush=True)
    summary["models"]["cont_strong_1h_s160_b64_2b"] = {"params": count_params(m_str), "kb": round(p_st.stat().st_size / 1024, 1), "train_s": round(dt_st, 1), **sc_st}

    h0_st = compute_all_h0_hybrid(m_str)
    m_str_6h = SharedMultiHeadHybridFunnelNet.from_unified(m_str, n_heads=6).to(DEVICE)
    dt_st6 = finetune_6_experts_from_precomputed_h0(
        m_str_6h, h0_st, ct_reg_gpu, ct_q6, ct_eq, ct_sw, epochs=24, label="Strong_6H_S160_B64_2b"
    )
    del h0_st
    sc_st6 = eval_ar_hybrid(m_str_6h)
    p_st6 = export_hnfl(m_str_6h, MODELS_OUT / "cont_strong_6h_s160_b64_2b.hnfl")
    print(f"  => Exported {p_st6.name} ({p_st6.stat().st_size / 1024:.1f} KB) | att_race ER={sc_st6['er']:.2f} (vs 21.77)", flush=True)
    summary["models"]["cont_strong_6h_s160_b64_2b"] = {"params": count_params(m_str_6h), "kb": round(p_st6.stat().st_size / 1024, 1), "train_s": round(dt_st + dt_st6, 1), **sc_st6}
    del m_str, m_str_6h, ct_r28, ct_g32
    torch.cuda.empty_cache()

    # 2D. Ultra-Compact Fast228 6-Head (S=128, B=32, 2b -> <550 KB total binary size, 15x smaller than S11R3!)
    print("\n--- Training 2D: Ultra-Compact Fast228_6H (S=128, B=32, 2b) ---", flush=True)
    ct_f228_np = nn_arch_micro.encode_fast228_batch(ct_b)
    ct_f228_gpu = torch.from_numpy(ct_f228_np).half().to(DEVICE)
    del ct_f228_np, ct_b

    torch.manual_seed(20261208)
    m_f228 = FunnelGatedResNet(n_inputs=228, stem_pairs=128, bottleneck=32, n_blocks=2)
    m_f228, dt_f2 = train_full_model(
        m_f228, lambda m, idx: m(ct_f228_gpu[idx].float()),
        len(ct_f228_gpu), ct_q6, ct_eq, ct_sw,
        epochs=45, batch_size=4096, lr=3.5e-3, label="Fast228_1H_S128_B32_2b",
    )
    m_f228.eval()
    with torch.no_grad():
        n = len(ct_f228_gpu)
        h0_f2 = torch.empty((n, 128), dtype=torch.float16, device=DEVICE)
        ws, bs = m_f228.fused_stem_weight_bias()
        for s in range(0, n, 32768):
            e = min(n, s + 32768)
            acc = torch.nn.functional.linear(ct_f228_gpu[s:e].float(), ws, bs)
            u0, v0 = acc.chunk(2, dim=-1)
            h0_f2[s:e] = (torch.relu(u0) * v0).half()
    del ct_f228_gpu

    m_f228_6h = SharedMultiHeadFunnelNet.from_unified(m_f228, n_heads=6).to(DEVICE)
    dt_f26 = finetune_6_experts_from_precomputed_h0(
        m_f228_6h, h0_f2, ct_reg_gpu, ct_q6, ct_eq, ct_sw, epochs=24, label="Fast228_6H_S128_B32_2b"
    )
    del h0_f2
    ar_bm_f228 = torch.from_numpy(nn_arch_micro.encode_fast228_batch(ar_bm_b)).to(DEVICE)
    with torch.no_grad():
        p5_f2 = logits6_to_probs5(m_f228_6h.forward_routed(ar_bm_f228, ar_bm_reg.clamp(min=0))).cpu().numpy()
    sc_f26 = score_rollout_benchmark(p5_f2, ar_bm_b, ar_bm_p, ar_bm_meta)
    p_f26 = export_fgnn(m_f228_6h, MODELS_OUT / "cont_fast228_6h_s128_b32_2b.fgnn")
    print(f"  => Exported {p_f26.name} ({p_f26.stat().st_size / 1024:.1f} KB) | att_race ER={sc_f26['er']:.2f} (vs 21.77)", flush=True)
    summary["models"]["cont_fast228_6h_s128_b32_2b"] = {"params": count_params(m_f228_6h), "kb": round(p_f26.stat().st_size / 1024, 1), "train_s": round(dt_f2 + dt_f26, 1), **sc_f26}

    out_json = EXP_DIR / "artifacts" / "stage_b_training_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full Stage B training summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
