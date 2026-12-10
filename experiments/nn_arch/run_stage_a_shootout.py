#!/usr/bin/env python3
"""Stage A GPU Architecture Shootout on PureRace (20k test) and AttRace Contact (20k test).

Keeps pre-encoded features 100% resident in RTX 4070 SUPER VRAM for ultra-fast training,
uses deterministic 10% MD5 board-hash validation split (zero test leakage), and evaluates
every candidate with identical board-implied probability clamping on the held-out 20k
Sage-played rollout benchmarks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
DROPBOX_DATA = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage\data")

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))

import bgbot_cpp
import nn_arch_micro
from bgsage.weights import PRODUCTION_MODEL, WeightConfig
from models_torch import (
    BackgammonLoss,
    DeepResGatedMLP,
    DiceConv1DNet,
    ExtendedPairwiseNNUE,
    Modern1LayerMLP,
    RawBoardPairwiseNNUE,
    logits6_to_probs5,
    probs5_equity,
    probs5_to_outcomes6,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clamp_probs_to_boards_np(probs: np.ndarray, boards: np.ndarray) -> np.ndarray:
    """Exact NumPy vectorized equivalent of strategy.h::clamp_probs_to_board."""
    p = probs.copy()
    p[:, 0] = np.clip(p[:, 0], 0.0, 1.0)
    p[:, 1] = np.clip(p[:, 1], 0.0, p[:, 0])
    p[:, 2] = np.clip(p[:, 2], 0.0, p[:, 1])
    p[:, 3] = np.clip(p[:, 3], 0.0, 1.0 - p[:, 0])
    p[:, 4] = np.clip(p[:, 4], 0.0, p[:, 3])

    pts = boards[:, 1:25]
    p_on = np.maximum(pts, 0).sum(axis=1) + boards[:, 25]
    o_on = np.maximum(-pts, 0).sum(axis=1) + boards[:, 0]
    p_off = 15 - p_on
    o_off = 15 - o_on

    m_poff = p_off > 0
    p[m_poff, 3] = 0.0
    p[m_poff, 4] = 0.0

    m_ooff = o_off > 0
    p[m_ooff, 1] = 0.0
    p[m_ooff, 2] = 0.0

    # Check race condition: both bars empty and max player point < min opponent point
    idx_grid = np.arange(1, 25, dtype=np.int32)[None, :]
    p_max = np.where(pts > 0, idx_grid, 0).max(axis=1)
    o_min = np.where(pts < 0, idx_grid, 25).min(axis=1)
    is_race = (boards[:, 0] == 0) & (boards[:, 25] == 0) & (p_max < o_min)

    p_danger = boards[:, 25] + np.maximum(boards[:, 19:25], 0).sum(axis=1)
    o_danger = boards[:, 0] + np.maximum(-boards[:, 1:7], 0).sum(axis=1)

    p[is_race & (p_danger == 0), 4] = 0.0
    p[is_race & (o_danger == 0), 2] = 0.0
    return p


def equity_np(p: np.ndarray) -> np.ndarray:
    return 2.0 * p[:, 0] - 1.0 + p[:, 1] - p[:, 3] + p[:, 2] - p[:, 4]


def split_holdout_mask(boards: np.ndarray) -> np.ndarray:
    """Deterministic ~10% validation mask from raw board bytes."""
    mask = np.zeros(len(boards), dtype=bool)
    b_contig = np.ascontiguousarray(boards, dtype=np.int8)
    for i in range(len(b_contig)):
        h = hashlib.md5(b_contig[i].tobytes()).digest()[0]
        mask[i] = (h % 10) == 0
    return mask


def load_benchmark_with_meta(name: str):
    """Load 20k Sage rollout benchmark + decision metadata."""
    data_dir = BGSAGE_ROOT / "data"
    b_ro, p_ro = nn_arch_micro.load_rollout_train_fast(str(data_dir / f"{name}-rollout"))
    prob_map = {tuple(int(x) for x in b_ro[i]): p_ro[i] for i in range(len(b_ro))}

    boards, targets, metas = [], [], []
    with (data_dir / f"{name}-data.meta.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            key = tuple(m["board"])
            if key in prob_map:
                boards.append(m["board"])
                targets.append(prob_map[key])
                metas.append(m)
    return np.array(boards, dtype=np.int8), np.array(targets, dtype=np.float32), metas


def score_rollout_benchmark(pred_probs: np.ndarray, boards: np.ndarray, targets: np.ndarray, metas: list[dict]) -> dict:
    """Compute exact ER (x1000), probability MAE, decision loss (x1000), and wrong-pick %."""
    clamped = clamp_probs_to_boards_np(pred_probs, boards)
    pred_eq = equity_np(clamped)
    ref_eq = equity_np(targets)

    er = float(np.abs(pred_eq - ref_eq).mean() * 1000.0)
    prob_mae = np.abs(clamped - targets).mean(axis=0)

    dec = defaultdict(list)
    for i, m in enumerate(metas):
        dec[(m["game"], m["hm"])].append((float(pred_eq[i]), float(ref_eq[i])))

    losses = []
    wrong = 0
    for cands in dec.values():
        if len(cands) < 2:
            continue
        pick = max(cands, key=lambda c: c[0])
        best = max(c[1] for c in cands)
        losses.append(best - pick[1])
        if pick[1] < best:
            wrong += 1

    dec_loss = float(np.mean(losses) * 1000.0) if losses else 0.0
    wrong_pct = float(100.0 * wrong / len(losses)) if losses else 0.0
    return {
        "er": round(er, 2),
        "decision_loss_x1000": round(dec_loss, 3),
        "wrong_pct": round(wrong_pct, 2),
        "prob_mae_W": round(float(prob_mae[0]), 4),
        "prob_mae_Gw": round(float(prob_mae[1]), 4),
        "prob_mae_Gl": round(float(prob_mae[3]), 4),
    }


def train_gpu_model(
    model: nn.Module,
    forward_fn,
    n_train: int,
    target_q6_tr: torch.Tensor,
    target_eq_tr: torch.Tensor,
    sample_w_tr: torch.Tensor | None,
    val_forward_fn,
    val_boards_np: np.ndarray,
    val_targets_np: np.ndarray,
    epochs: int = 80,
    qat_epochs: int = 0,
    batch_size: int = 2048,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
) -> tuple[nn.Module, float, float]:
    model = model.to(DEVICE)
    criterion = BackgammonLoss(eq_mse_weight=0.5, eq_l1_weight=0.15)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_epochs = epochs + qat_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=lr * 0.02)

    best_val_er = 1e9
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, total_epochs + 1):
        if qat_epochs > 0 and ep == epochs + 1 and hasattr(model, "set_qat"):
            # Load best FP32 state before starting QAT fine-tuning
            if best_state is not None:
                model.load_state_dict(best_state)
            model.set_qat(True)
            best_val_er = 1e9  # Track best QAT checkpoint!

        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = forward_fn(model, idx)
            sw = sample_w_tr[idx] if sample_w_tr is not None else None
            loss = criterion(logits, target_q6_tr[idx], target_eq_tr[idx], sw)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if ep % 5 == 0 or ep == epochs or ep == total_epochs:
            model.eval()
            with torch.no_grad():
                v_logits = val_forward_fn(model)
                v_p5 = logits6_to_probs5(v_logits).cpu().numpy()
            v_clamped = clamp_probs_to_boards_np(v_p5, val_boards_np)
            val_er = float(np.abs(equity_np(v_clamped) - equity_np(val_targets_np)).mean() * 1000.0)
            if val_er < best_val_er:
                best_val_er = val_er
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.perf_counter() - t0
    return model, best_val_er, elapsed


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def run_purerace_shootout() -> dict:
    print("\n======================================================================")
    print("STAGE A1: PURE-RACE ARCHITECTURE SHOOTOUT (250k train -> 20k test)")
    print("======================================================================", flush=True)

    t0 = time.perf_counter()
    tr_b, tr_p = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-purerace-rollout"))
    bm_b, bm_p, bm_meta = load_benchmark_with_meta("s11-purerace-benchmark")
    print(f"Loaded {len(tr_b):,d} train & {len(bm_b):,d} benchmark rows in {time.perf_counter()-t0:.2f}s", flush=True)

    # Verify S11R3 baseline on exact same scorer
    w = WeightConfig.from_model(PRODUCTION_MODEL)
    strat = bgbot_cpp.create_strategy(w.strategy_type, list(w.weight_paths_list), list(w.hidden_sizes_list))
    s11_preds = np.array([strat.evaluate_board(bm_b[i].tolist(), bm_meta[i]["pre"])["probs"] for i in range(len(bm_b))], dtype=np.float32)
    base_metrics = score_rollout_benchmark(s11_preds, bm_b, bm_p, bm_meta)
    print(f"  [Baseline S11R3 net00 196->100->5] Test ER={base_metrics['er']:.2f} | DecLoss={base_metrics['decision_loss_x1000']:.3f} | Wrong={base_metrics['wrong_pct']:.2f}%", flush=True)

    val_mask = split_holdout_mask(tr_b)
    b_train, p_train = tr_b[~val_mask], tr_p[~val_mask]
    b_val, p_val = tr_b[val_mask], tr_p[val_mask]

    # Pre-encode all representations in C++ and upload to GPU once!
    raw28_tr = torch.from_numpy(nn_arch_micro.encode_raw28_batch(b_train)).to(DEVICE)
    raw28_va = torch.from_numpy(nn_arch_micro.encode_raw28_batch(b_val)).to(DEVICE)
    raw28_bm = torch.from_numpy(nn_arch_micro.encode_raw28_batch(bm_b)).to(DEVICE)

    fo1_tr = torch.from_numpy(nn_arch_micro.encode_fast_o1_batch(b_train)).to(DEVICE)
    fo1_va = torch.from_numpy(nn_arch_micro.encode_fast_o1_batch(b_val)).to(DEVICE)
    fo1_bm = torch.from_numpy(nn_arch_micro.encode_fast_o1_batch(bm_b)).to(DEVICE)

    tes_tr = torch.from_numpy(nn_arch_micro.encode_legacy_batch(b_train, 196)).to(DEVICE)
    tes_va = torch.from_numpy(nn_arch_micro.encode_legacy_batch(b_val, 196)).to(DEVICE)
    tes_bm = torch.from_numpy(nn_arch_micro.encode_legacy_batch(bm_b, 196)).to(DEVICE)

    p_tr_t = torch.from_numpy(p_train).to(DEVICE)
    q6_tr = probs5_to_outcomes6(p_tr_t)
    eq_tr = probs5_equity(p_tr_t)

    results = {"S11R3_net00_baseline": {"params": 196 * 101 + 5 * 101, **base_metrics}}

    candidates = [
        (
            "PR_1L_100_Sigmoid_Modern",
            Modern1LayerMLP(196, 100, act="sigmoid"),
            lambda m, idx: m(tes_tr[idx]),
            lambda m: m(tes_va),
            lambda m: m(tes_bm),
            80, 0, 3e-3,
        ),
        (
            "PR_NNUE_Raw28_64p_QAT",
            RawBoardPairwiseNNUE(h0_pairs=64, h1=32, h2=16, n_fast_globals=0),
            lambda m, idx: m(raw28_tr[idx]),
            lambda m: m(raw28_va),
            lambda m: m(raw28_bm),
            70, 20, 4e-3,
        ),
        (
            "PR_NNUE_Raw28_128p_QAT",
            RawBoardPairwiseNNUE(h0_pairs=128, h1=64, h2=32, n_fast_globals=0),
            lambda m, idx: m(raw28_tr[idx]),
            lambda m: m(raw28_va),
            lambda m: m(raw28_bm),
            70, 20, 4e-3,
        ),
        (
            "PR_NNUE_FastO1_128p_QAT",
            RawBoardPairwiseNNUE(h0_pairs=128, h1=64, h2=32, n_fast_globals=24),
            lambda m, idx: m(raw28_tr[idx], fo1_tr[idx]),
            lambda m: m(raw28_va, fo1_va),
            lambda m: m(raw28_bm, fo1_bm),
            70, 20, 4e-3,
        ),
        (
            "PR_DiceConv1D_48c",
            DiceConv1DNet(channels=48, mlp_dim=96),
            lambda m, idx: m(raw28_tr[idx]),
            lambda m: m(raw28_va),
            lambda m: m(raw28_bm),
            80, 0, 3e-3,
        ),
    ]

    for name, mod, tr_fn, va_fn, bm_fn, ep, qat_ep, lr in candidates:
        torch.manual_seed(20261208)
        mod, val_er, dt = train_gpu_model(
            mod, tr_fn, len(b_train), q6_tr, eq_tr, None, va_fn, b_val, p_val,
            epochs=ep, qat_epochs=qat_ep, batch_size=2048, lr=lr
        )
        mod.eval()
        with torch.no_grad():
            bm_p5 = logits6_to_probs5(bm_fn(mod)).cpu().numpy()
        m_res = score_rollout_benchmark(bm_p5, bm_b, bm_p, bm_meta)
        n_par = count_params(mod)
        print(
            f"  [{name:26s}] Params={n_par:7,d} | ValER={val_er:5.2f} | "
            f"Test ER={m_res['er']:5.2f} | DecLoss={m_res['decision_loss_x1000']:5.3f} | "
            f"Wrong={m_res['wrong_pct']:5.2f}% | GPU {dt:4.1f}s",
            flush=True,
        )
        results[name] = {"params": n_par, "val_er": round(val_er, 2), "train_s": round(dt, 1), **m_res}

    return results


def run_contact_shootout() -> dict:
    print("\n======================================================================")
    print("STAGE A2: CONTACT (att_race) ARCHITECTURE SHOOTOUT (-> 20k held-out test)")
    print("======================================================================", flush=True)

    t0 = time.perf_counter()
    # Load Sage-played att_race + continuation + general guard + PureRace sample (since 20% of att_race candidates break contact!)
    b1, p1 = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-att-race-rollout"))
    b2, p2 = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-att-race-cont-rollout"))
    b3, p3 = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-att-race-general-rollout"))
    # Include a 250k subsample of GNUbg contact+crashed with weight 0.35 so models trained from random init see broad board diversity (replacing S8/S9 warm start!)
    bg_c, pg_c = nn_arch_micro.load_gnubg_train_fast(str(DROPBOX_DATA / "contact-train-data"))
    bg_cr, pg_cr = nn_arch_micro.load_gnubg_train_fast(str(DROPBOX_DATA / "crashed-train-data"))
    rng = np.random.default_rng(42)
    idx_c = rng.choice(len(bg_c), size=180000, replace=False)
    idx_cr = rng.choice(len(bg_cr), size=70000, replace=False)

    bm_b, bm_p, bm_meta = load_benchmark_with_meta("s11-att-race-benchmark")
    # Deduplicate any GNUbg board that might collide with the 20k benchmark
    bm_set = {bm_b[i].tobytes() for i in range(len(bm_b))}

    def filter_bm(b_arr, p_arr):
        keep = [i for i in range(len(b_arr)) if b_arr[i].tobytes() not in bm_set]
        return b_arr[keep], p_arr[keep]

    b3, p3 = filter_bm(b3, p3)
    bg_sub, pg_sub = filter_bm(
        np.concatenate([bg_c[idx_c], bg_cr[idx_cr]], axis=0),
        np.concatenate([pg_c[idx_c], pg_cr[idx_cr]], axis=0),
    )

    # Validation holdout taken STRICTLY from the Sage-played family rows (b1 + b2)
    fam_b = np.concatenate([b1, b2], axis=0)
    fam_p = np.concatenate([p1, p2], axis=0)
    fam_val_mask = split_holdout_mask(fam_b)

    b_val, p_val = fam_b[fam_val_mask], fam_p[fam_val_mask]
    fam_b_tr, fam_p_tr = fam_b[~fam_val_mask], fam_p[~fam_val_mask]

    b_train = np.concatenate([fam_b_tr, b3, bg_sub], axis=0)
    p_train = np.concatenate([fam_p_tr, p3, pg_sub], axis=0)
    w_train = np.concatenate([
        np.full(len(fam_b_tr), 3.0, dtype=np.float32),   # High-precision Sage 5184-path family rows
        np.full(len(b3), 0.75, dtype=np.float32),        # General att_race GNUbg slice
        np.full(len(bg_sub), 0.35, dtype=np.float32),    # Broad contact+crashed context (replaces TD!)
    ])
    print(
        f"Loaded {len(b_train):,d} train ({len(fam_b_tr):,d} Sage family + {len(b3)+len(bg_sub):,d} context), "
        f"{len(b_val):,d} val, {len(bm_b):,d} test rows in {time.perf_counter()-t0:.2f}s",
        flush=True,
    )

    # Verify S11R3 baseline (pre-move routing = net 05 on every row of s11-att-race-benchmark)
    w = WeightConfig.from_model(PRODUCTION_MODEL)
    strat = bgbot_cpp.create_strategy(w.strategy_type, list(w.weight_paths_list), list(w.hidden_sizes_list))
    s11_preds = np.array([strat.evaluate_board(bm_b[i].tolist(), bm_meta[i]["pre"])["probs"] for i in range(len(bm_b))], dtype=np.float32)
    base_metrics = score_rollout_benchmark(s11_preds, bm_b, bm_p, bm_meta)
    print(f"  [Baseline S11R3 net05 244->400->5] Test ER={base_metrics['er']:.2f} | DecLoss={base_metrics['decision_loss_x1000']:.3f} | Wrong={base_metrics['wrong_pct']:.2f}%", flush=True)

    # Pre-encode all representations in C++ and upload to GPU VRAM
    t_enc = time.perf_counter()
    raw28_tr = torch.from_numpy(nn_arch_micro.encode_raw28_batch(b_train)).to(DEVICE)
    raw28_va = torch.from_numpy(nn_arch_micro.encode_raw28_batch(b_val)).to(DEVICE)
    raw28_bm = torch.from_numpy(nn_arch_micro.encode_raw28_batch(bm_b)).to(DEVICE)

    fo1_tr = torch.from_numpy(nn_arch_micro.encode_fast_o1_batch(b_train)).to(DEVICE)
    fo1_va = torch.from_numpy(nn_arch_micro.encode_fast_o1_batch(b_val)).to(DEVICE)
    fo1_bm = torch.from_numpy(nn_arch_micro.encode_fast_o1_batch(bm_b)).to(DEVICE)

    ext_tr = torch.from_numpy(nn_arch_micro.encode_legacy_batch(b_train, 244)).to(DEVICE)
    ext_va = torch.from_numpy(nn_arch_micro.encode_legacy_batch(b_val, 244)).to(DEVICE)
    ext_bm = torch.from_numpy(nn_arch_micro.encode_legacy_batch(bm_b, 244)).to(DEVICE)
    print(f"C++ batch-encoded all 3 representations in {time.perf_counter()-t_enc:.2f}s", flush=True)

    p_tr_t = torch.from_numpy(p_train).to(DEVICE)
    q6_tr = probs5_to_outcomes6(p_tr_t)
    eq_tr = probs5_equity(p_tr_t)
    sw_tr = torch.from_numpy(w_train).to(DEVICE)

    results = {"S11R3_net05_baseline": {"params": 244 * 401 + 5 * 401, **base_metrics}}

    candidates = [
        (
            "CT_1L_400_Sigmoid_Modern",
            Modern1LayerMLP(244, 400, act="sigmoid"),
            lambda m, idx: m(ext_tr[idx]),
            lambda m: m(ext_va),
            lambda m: m(ext_bm),
            70, 0, 3e-3,
        ),
        (
            "CT_NNUE_Raw28_256p_QAT",
            RawBoardPairwiseNNUE(h0_pairs=256, h1=96, h2=48, n_fast_globals=0),
            lambda m, idx: m(raw28_tr[idx]),
            lambda m: m(raw28_va),
            lambda m: m(raw28_bm),
            65, 20, 3.5e-3,
        ),
        (
            "CT_NNUE_FastO1_192p_QAT",
            RawBoardPairwiseNNUE(h0_pairs=192, h1=64, h2=32, n_fast_globals=24),
            lambda m, idx: m(raw28_tr[idx], fo1_tr[idx]),
            lambda m: m(raw28_va, fo1_va),
            lambda m: m(raw28_bm, fo1_bm),
            65, 20, 3.5e-3,
        ),
        (
            "CT_NNUE_FastO1_256p_QAT",
            RawBoardPairwiseNNUE(h0_pairs=256, h1=96, h2=48, n_fast_globals=24),
            lambda m, idx: m(raw28_tr[idx], fo1_tr[idx]),
            lambda m: m(raw28_va, fo1_va),
            lambda m: m(raw28_bm, fo1_bm),
            65, 20, 3.5e-3,
        ),
        (
            "CT_DiceConv1D_64c",
            DiceConv1DNet(channels=64, mlp_dim=128),
            lambda m, idx: m(raw28_tr[idx]),
            lambda m: m(raw28_va),
            lambda m: m(raw28_bm),
            70, 0, 3e-3,
        ),
        (
            "CT_Ext244_Pairwise_128p_QAT",
            ExtendedPairwiseNNUE(n_inputs=244, h0_pairs=128, h1=64, h2=32),
            lambda m, idx: m(ext_tr[idx]),
            lambda m: m(ext_va),
            lambda m: m(ext_bm),
            65, 20, 3.5e-3,
        ),
        (
            "CT_Ext244_Pairwise_192p_QAT",
            ExtendedPairwiseNNUE(n_inputs=244, h0_pairs=192, h1=96, h2=48),
            lambda m, idx: m(ext_tr[idx]),
            lambda m: m(ext_va),
            lambda m: m(ext_bm),
            65, 20, 3.5e-3,
        ),
        (
            "CT_Ext244_ResGated_256d",
            DeepResGatedMLP(n_inputs=244, dim=256, n_blocks=2),
            lambda m, idx: m(ext_tr[idx]),
            lambda m: m(ext_va),
            lambda m: m(ext_bm),
            70, 0, 2.5e-3,
        ),
    ]

    for name, mod, tr_fn, va_fn, bm_fn, ep, qat_ep, lr in candidates:
        torch.manual_seed(20261208)
        mod, val_er, dt = train_gpu_model(
            mod, tr_fn, len(b_train), q6_tr, eq_tr, sw_tr, va_fn, b_val, p_val,
            epochs=ep, qat_epochs=qat_ep, batch_size=2048, lr=lr
        )
        mod.eval()
        with torch.no_grad():
            bm_p5 = logits6_to_probs5(bm_fn(mod)).cpu().numpy()
        m_res = score_rollout_benchmark(bm_p5, bm_b, bm_p, bm_meta)
        n_par = count_params(mod)
        print(
            f"  [{name:28s}] Params={n_par:7,d} | ValER={val_er:5.2f} | "
            f"Test ER={m_res['er']:5.2f} | DecLoss={m_res['decision_loss_x1000']:5.3f} | "
            f"Wrong={m_res['wrong_pct']:5.2f}% | GPU {dt:4.1f}s",
            flush=True,
        )
        results[name] = {"params": n_par, "val_er": round(val_er, 2), "train_s": round(dt, 1), **m_res}

    return results


def main():
    print(f"Using PyTorch device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    # Also time the new raw28 & fast_o1 C++ micro-encoders!
    w = WeightConfig.from_model(PRODUCTION_MODEL)
    from run_baseline import sample_decisions
    cb, cd, rb, rd = sample_decisions()
    micro = nn_arch_micro.profile_s11_components(
        list(w.weight_paths_list), list(w.hidden_sizes_list), cb[:500], cd[:500], rb[:500], rd[:500], 40
    )
    print(
        f"C++ Encoder Timings: Raw28={micro['encode_raw28_ns']:.1f}ns | "
        f"FastO1(24)={micro['encode_fast_o1_24_ns']:.1f}ns | "
        f"Tesauro(196)={micro['encode_tesauro_196_ns']:.1f}ns | "
        f"Extended(244)={micro['encode_extended_244_ns']:.1f}ns",
        flush=True,
    )

    pr_res = run_purerace_shootout()
    ct_res = run_contact_shootout()

    out_dir = EXP_DIR / "artifacts"
    out_dir.mkdir(exist_ok=True)
    out = {
        "encoder_timings_ns": {
            "raw28_ns": round(micro["encode_raw28_ns"], 2),
            "fast_o1_24_ns": round(micro["encode_fast_o1_24_ns"], 2),
            "tesauro_196_ns": round(micro["encode_tesauro_196_ns"], 2),
            "extended_244_ns": round(micro["encode_extended_244_ns"], 2),
        },
        "purerace_shootout": pr_res,
        "contact_att_race_shootout": ct_res,
    }
    (out_dir / "stage_a_shootout.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage A shootout results to {out_dir / 'stage_a_shootout.json'}", flush=True)


if __name__ == "__main__":
    main()
