#!/usr/bin/env python3
"""Stage 12 v4 Joint End-to-End 20-Head Training (`S=256, EXT56`):

Fixes the three bottlenecks diagnosed from Stage 12 v3:
  1. Pure Ground-Truth Targets (ZERO 1-ply S11R3 dilution on GNUbg 2-ply/rollout targets!).
  2. Full-Rank `S=256` Shared Stem Trained END-TO-END Simultaneously with All 20 Canonical
     Specialist Heads (`SharedMultiHeadHybridFunnelNet.forward_routed_fast`) so all 20
     specialists backpropagate full rank-256 tactical & positional detectors into the shared
     NNUE embedding table (`808 x 512`) and `EXT56` matrix (`56 x 512`) from Epoch 1!
  3. Direct `P(Win)` BCE + Cubeless Equity MSE/Huber alongside 6-outcome Softmax KL, directly
     aligning the loss with both Jacoby centered-cube and owned-cube 1-ply checker move ranking,
     followed by Stage 8/9 optimal-GPW per-pair specialist polish (`CLAUDE.md` Table 1647).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
from rrnn_export import SharedMultiHeadHybridFunnelNet, export_hnfl
from run_stage_a_shootout import (
    clamp_probs_to_boards_np,
    equity_np,
    load_benchmark_with_meta,
    score_rollout_benchmark,
)
from train_stage_b_full import DEVICE, build_forbidden_benchmark_void26, find_data_file
from train_stage_b_v2 import load_deduped_contact_corpus_v2

# Optimal per-pair GPW values from CLAUDE.md (Stage 7/8 empirical scan, lines 1647-1662):
#   00:race_race, 01:race_att, 02:race_prim, 03:race_anch,
#   04:att_race,  05:att_att,  06:att_prim,  07:att_anch,
#   08:prim_race, 09:prim_att, 10:slow_hold(prim_anch), 11:anch_race, 12:anch_att
OPTIMAL_PAIR_GPW = [
    7.0, 10.0, 5.0, 7.0,
    8.5,  7.0, 5.0, 10.0,
    7.0,  7.0, 5.0, 7.0, 7.0,
]


class CheckerCubeAlignedLoss(nn.Module):
    """6-way outcome KL + Direct P(Win) BCE (for Jacoby/match 1P checker play)
    + Direct Cubeless Equity MSE & Huber (for owned-cube 1P/2P checker & cube play).
    """

    def __init__(
        self,
        win_bce_weight: float = 1.75,
        eq_mse_weight: float = 2.0,
        eq_l1_weight: float = 0.35,
    ):
        super().__init__()
        self.win_bce_weight = win_bce_weight
        self.eq_mse_weight = eq_mse_weight
        self.eq_l1_weight = eq_l1_weight

    def forward(
        self,
        logits6: torch.Tensor,
        target_q6: torch.Tensor,
        target_eq: torch.Tensor,
        sample_weight: torch.Tensor,
    ) -> torch.Tensor:
        log_p = F.log_softmax(logits6, dim=-1)
        ce6 = -(target_q6 * log_p).sum(dim=-1)

        p = log_p.exp()
        pred_w = (p[:, 0] + p[:, 1] + p[:, 2]).clamp(1e-6, 1.0 - 1e-6)
        tgt_w = (target_q6[:, 0] + target_q6[:, 1] + target_q6[:, 2]).clamp(0.0, 1.0)
        bce_w = -(tgt_w * torch.log(pred_w) + (1.0 - tgt_w) * torch.log(1.0 - pred_w))

        pred_eq = 3.0 * p[:, 0] + 2.0 * p[:, 1] + p[:, 2] - p[:, 3] - 2.0 * p[:, 4] - 3.0 * p[:, 5]
        diff = pred_eq - target_eq
        loss = (
            ce6
            + self.win_bce_weight * bce_w
            + self.eq_mse_weight * (diff * diff)
            + self.eq_l1_weight * F.smooth_l1_loss(pred_eq, target_eq, reduction="none", beta=0.015)
        )
        return (loss * sample_weight).sum() / sample_weight.sum().clamp(min=1e-8)


def forward_routed_contiguous(
    model: SharedMultiHeadHybridFunnelNet,
    r28: torch.Tensor,
    g56: torch.Tensor,
    head_ids: torch.Tensor,
) -> torch.Tensor:
    """Single-sync contiguous grouped 20-head forward pass (avoids 20 GPU stalls per batch)."""
    acc = model.embed(r28.long()) + model.glob_fc(g56)
    acc = model.stem_bn(acc)
    u0, v0 = acc.chunk(2, dim=-1)
    h0 = F.relu(u0) * v0

    order = torch.argsort(head_ids)
    counts = torch.bincount(head_ids, minlength=model.n_heads).cpu().tolist()
    h0_sorted = h0[order]
    out_sorted = torch.empty((r28.shape[0], 6), dtype=h0.dtype, device=h0.device)

    pos = 0
    for k, c in enumerate(counts):
        if c == 0:
            continue
        br = model.experts[k]
        if c < 16 and br.training:
            br.eval()
            out_sorted[pos : pos + c] = br.forward_from_h0(h0_sorted[pos : pos + c])
            br.train()
        else:
            out_sorted[pos : pos + c] = br.forward_from_h0(h0_sorted[pos : pos + c])
        pos += c

    out = torch.empty_like(out_sorted)
    out[order] = out_sorted
    return out


@torch.no_grad()
def compute_multihead_h0(
    model: SharedMultiHeadHybridFunnelNet,
    r28_gpu: torch.Tensor,
    g56_gpu: torch.Tensor,
) -> torch.Tensor:
    model.eval()
    n = len(r28_gpu)
    S = model.stem_pairs
    h0_all = torch.empty((n, S), dtype=torch.float16, device=DEVICE)
    e_folded, w_glob, b0 = model.fused_hybrid_stem()
    for s in range(0, n, 32768):
        e = min(n, s + 32768)
        acc = F.embedding_bag(r28_gpu[s:e].long(), e_folded, mode="sum") + F.linear(
            g56_gpu[s:e].float(), w_glob, b0
        )
        u0, v0 = acc.chunk(2, dim=-1)
        h0_all[s:e] = (F.relu(u0) * v0).half()
    return h0_all


def train_joint_20head(
    model: SharedMultiHeadHybridFunnelNet,
    r28_gpu: torch.Tensor,
    g56_gpu: torch.Tensor,
    head_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    joint_w_gpu: torch.Tensor,
    epochs: int = 56,
    batch_size: int = 16384,
    lr: float = 3.2e-3,
    label: str = "",
) -> float:
    t0 = time.perf_counter()
    model = model.to(DEVICE)
    n = len(r28_gpu)
    loss_fn = CheckerCubeAlignedLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=4e-5)
    steps_per_epoch = (n + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * steps_per_epoch, eta_min=lr * 0.025
    )

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        ep_loss = 0.0
        n_b = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 256:
                continue
            opt.zero_grad(set_to_none=True)
            logits = forward_routed_contiguous(
                model, r28_gpu[idx], g56_gpu[idx].float(), head_gpu[idx]
            )
            loss = loss_fn(logits, q6_gpu[idx].float(), eq_gpu[idx], joint_w_gpu[idx])
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += float(loss.detach())
            n_b += 1
        if ep == 1 or ep % 14 == 0 or ep == epochs:
            print(
                f"    [{label}_joint] epoch {ep:2d}/{epochs} | loss={ep_loss / max(1, n_b):.4f} | "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    model.eval()
    return time.perf_counter() - t0


def polish_20_experts_gpw(
    model: SharedMultiHeadHybridFunnelNet,
    h0_gpu: torch.Tensor,
    reg20_gpu: torch.Tensor,
    sf_gpu: torch.Tensor,
    ex_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    raw_w_gpu: torch.Tensor,
    epochs: int = 18,
    lr: float = 8.0e-4,
    label: str = "",
) -> float:
    """Polish each of the 20 specialist heads on frozen full-rank h0 using CLAUDE.md's
    optimal per-pair GPW table against ordinary contact+crashed context (freshly resampled
    every 6 epochs so the head sees ALL ordinary contact context!).
    """
    t0 = time.perf_counter()
    loss_fn = CheckerCubeAlignedLoss()
    is_ord_pool = (reg20_gpu <= 12) & (ex_gpu < 13)

    for k in range(20):
        branch = model.experts[k]
        in_reg = (reg20_gpu == k) | (ex_gpu == k)
        in_idx = torch.nonzero(in_reg, as_tuple=False).squeeze(1)

        if k <= 12:
            out_pool = torch.nonzero(is_ord_pool & (~in_reg), as_tuple=False).squeeze(1)
            gpw = OPTIMAL_PAIR_GPW[k]
            n_sage_in = int((in_reg & (sf_gpu == 1)).sum().item())
            if n_sage_in >= 25000:
                is_sage = sf_gpu[in_idx] == 1
                in_w = torch.where(is_sage, raw_w_gpu[in_idx] * 9.0, raw_w_gpu[in_idx] * 2.5)
            else:
                in_w = raw_w_gpu[in_idx] * gpw
            n_ctx = min(len(out_pool), 420000)
            ctx_w_scale = 1.0
        else:
            out_pool = torch.nonzero(~in_reg, as_tuple=False).squeeze(1)
            is_sage = sf_gpu[in_idx] == 1
            in_w = torch.where(is_sage, raw_w_gpu[in_idx] * 8.5, raw_w_gpu[in_idx] * 0.6)
            n_ctx = min(len(out_pool), 120000)
            ctx_w_scale = 0.25

        n_sub_est = len(in_idx) + n_ctx
        bs = 2048 if n_sub_est < 240000 else 4096
        opt = torch.optim.AdamW(branch.parameters(), lr=lr, weight_decay=4e-5)
        steps = max(1, (n_sub_est + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs * steps, eta_min=lr * 0.03
        )

        sub_idx = None
        sub_w = None
        for ep in range(epochs):
            if ep % 6 == 0:
                ctx_idx = out_pool[torch.randperm(len(out_pool), device=DEVICE)[:n_ctx]]
                sub_idx = torch.cat([in_idx, ctx_idx], dim=0)
                sub_w = torch.cat([in_w, raw_w_gpu[ctx_idx] * ctx_w_scale], dim=0)
            assert sub_idx is not None and sub_w is not None
            n_sub = len(sub_idx)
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

    model.eval()
    dt = time.perf_counter() - t0
    print(f"    [{label}_polish] All 20 heads GPW-polished in {dt:.1f}s!", flush=True)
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


def eval_money_janowski_quick(
    race_hnfl: Path, cont_hnfl: Path, sp: int, eval_level: str, money_entries: list
) -> dict:
    w = WeightConfigPair(
        paths=[str(race_hnfl), str(cont_hnfl)],
        hiddens=[64, sp],
        strategy_type="hybrid_funnel",
    )
    bot = SageBot(eval_level=eval_level, weights=w, parallel_threads=1)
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
    torch.manual_seed(20261211)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)

    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    assert race_hnfl.exists(), f"Missing {race_hnfl}"

    print("=== Stage 12 v4: Joint End-to-End 20-Head S=256 EXT56 + Pure Ground Truth ===", flush=True)
    forbidden_v = build_forbidden_benchmark_void26()
    ct_b, ct_p, ct_w, ct_sf, ct_ex, _, ct_reg20 = load_deduped_contact_corpus_v2(forbidden_v)

    t0 = time.perf_counter()
    print("  Encoding RAW28 + EXT56 tactical globals in 16-thread C++...", flush=True)
    r28_np = nn_arch_micro.encode_raw28_batch(ct_b)
    ext56_np = nn_arch_micro.encode_ext56_batch(ct_b)
    print(f"  Encoding finished in {time.perf_counter() - t0:.2f}s!", flush=True)

    ct_r28 = torch.from_numpy(r28_np).to(DEVICE)
    ct_g56 = torch.from_numpy(ext56_np).half().to(DEVICE)
    ct_p_t = torch.from_numpy(ct_p).to(DEVICE)
    ct_q6 = probs5_to_outcomes6(ct_p_t).half()
    ct_eq = probs5_equity(ct_p_t)
    del ct_p_t, r28_np, ext56_np

    # Joint training active head: canonical regime20 (so each head sees exact inference routing!)
    ct_reg20_gpu = torch.from_numpy(ct_reg20.astype(np.int64)).to(DEVICE)
    ct_sf_gpu = torch.from_numpy(ct_sf).to(DEVICE)
    ct_ex_gpu = torch.from_numpy(ct_ex).to(DEVICE)
    ct_raw_w = torch.from_numpy(ct_w).to(DEVICE)

    # Joint stem+20-head weights: ordinary contact (97% of real games) gets ~80% of stem gradient,
    # while Sage 5,184-path ordinary-contact rollouts (att_race) get 2.8x and backgame/snake get 0.45x
    # (plenty for their dedicated heads + stem detectors without hijacking ordinary contact!).
    joint_w_np = np.where(
        (ct_reg20 <= 12) & (ct_ex < 13),
        np.where(ct_sf == 1, 2.8, 1.35),
        np.where(ct_sf == 1, 0.55, 0.25),
    ).astype(np.float32)
    ct_joint_w = torch.from_numpy(joint_w_np).to(DEVICE)

    specs = [
        # (tag, stem_pairs, bottleneck, n_blocks)
        ("s12_v4_joint20_s256_b32_1b", 256, 32, 1),
        ("s12_v4_joint20_s256_b32_2b", 256, 32, 2),
    ]

    money_entries = load_money_entries()
    results = {"candidates": {}}

    for tag, sp, bt, nb in specs:
        print(f"\n--- Joint End-to-End Training {tag} (EXT56, S={sp}, B={bt}, blocks={nb}, 20 heads) ---", flush=True)
        torch.manual_seed(20261211)
        m20 = SharedMultiHeadHybridFunnelNet(
            n_globals=56, stem_pairs=sp, bottleneck=bt, n_blocks=nb, n_heads=20
        )
        dt_joint = train_joint_20head(
            m20, ct_r28, ct_g56, ct_reg20_gpu, ct_q6, ct_eq, ct_joint_w,
            epochs=56, batch_size=16384, lr=3.2e-3, label=tag,
        )
        h0_all = compute_multihead_h0(m20, ct_r28, ct_g56)
        dt_pol = polish_20_experts_gpw(
            m20, h0_all, ct_reg20_gpu, ct_sf_gpu, ct_ex_gpu, ct_q6, ct_eq, ct_raw_w,
            epochs=18, lr=8.0e-4, label=tag,
        )
        del h0_all
        torch.cuda.empty_cache()

        out_hnfl = export_hnfl(m20, MODELS_OUT / f"{tag}.hnfl")
        kb = round(out_hnfl.stat().st_size / 1024.0, 1)
        ro = eval_rollout_benchmarks_hybrid(race_hnfl, out_hnfl)
        m1 = eval_money_janowski_quick(race_hnfl, out_hnfl, sp, "1ply", money_entries)
        m2 = eval_money_janowski_quick(race_hnfl, out_hnfl, sp, "2ply", money_entries)

        print(f"  => {out_hnfl.name} ({kb} KB, train={dt_joint + dt_pol:.1f}s) | Rollouts={ro}", flush=True)
        print(
            f"     1-ply (Janowski): Total={m1['total_pr']:.3f} (Chk={m1['checker_pr']:.3f}, Cube={m1['cube_pr']:.3f}) "
            f"| 16T={m1['elapsed_16t_s']:.3f}s | {m1['by_plan']}",
            flush=True,
        )
        print(
            f"     2-ply (Janowski): Total={m2['total_pr']:.3f} (Chk={m2['checker_pr']:.3f}, Cube={m2['cube_pr']:.3f}) "
            f"| 16T={m2['elapsed_16t_s']:.3f}s | {m2['by_plan']}",
            flush=True,
        )

        results["candidates"][tag] = {
            "kb": kb,
            "train_s": round(dt_joint + dt_pol, 1),
            "rollouts": ro,
            "money_1ply_janowski": m1,
            "money_2ply_janowski": m2,
        }

    out_json = EXP_DIR / "artifacts" / "stage12_v4_joint_shootout.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 12 v4 joint shootout to {out_json}", flush=True)


if __name__ == "__main__":
    main()
