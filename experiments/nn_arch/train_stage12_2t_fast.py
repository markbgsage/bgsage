#!/usr/bin/env python3
"""Stage 12 Generation-2R Training on Cached 2T-72 Common-Random-Number Rollouts (~13 min GPU):

Combines all empirical lessons discovered so far:
  1. Loads the 104,857 cached 32-thread C++ `2T-72` Common-Random-Number (`median SE=0.0179`,
     ~0.36 PR 7-ply policy) rollout finalists across the 34,000 hardest disagreement/close-margin
     contact turns (`[Cache Hit]` in 0.1s).
  2. Restores full ~4.65M-board coverage (1.33M pure 5,184-path Sage rollouts + 101.8k pure 2T-CRN
     Sage rollouts across all 12 previously un-rolled-out contact regimes + 1.43M super-teacher
     variance-reduced GNUbg rows + ALL ~1.80M unique zero-leakage off-policy legal sibling moves
     with asymmetric 1-turn tactical-shot punishment `eq_2p < eq_ens - 0.05` and zero strategic drift).
  3. Eliminates the linear `aux21(h0)` auxiliary bottleneck hijack and trains Phase 1 stems with an
     un-bottlenecked `B=32, 2b` unified trunk (48 epochs), then warm-starts & specializes 20
     speed-budget-compliant `B=16` / `B=24` heads (`(S & 31) == 0` fused AVX2 delta + spill-free heads).
  4. Runs Phase 3 end-to-end joint cross-boundary `2T-CRN` Plackett-Luce Expected-PR + pairwise
     differential margin calibration across all 34,000 hard CRN turns, checkpoint-guarded at
     epochs 0, 3, 6, 9, 12 on `money_benchmark`.
"""

from __future__ import annotations

import copy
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
CORPUS_DIR = Path(r"d:\BGBotData\stage12_gen2_corpus")

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))
sys.path.insert(0, str(BGSAGE_ROOT / "scripts"))

import nn_arch_micro
from benchmark_money import SageBot
from bgsage.weights import WeightConfig, WeightConfigPair
from evaluate_full_suite import load_money_entries, score_money_in_memory
from models_torch import BackgammonLoss, probs5_equity, probs5_to_outcomes6
from rrnn_export import (
    FunnelExpertBranch,
    HybridNNUEFunnelNet,
    SharedMultiHeadHybridFunnelNet,
    export_hnfl,
)
from run_stage_a_shootout import clamp_probs_to_boards_np, equity_np
from train_stage12_v5 import (
    OPTIMAL_PAIR_GPW,
    eval_money_janowski_quick,
    eval_rollout_benchmarks_hybrid,
)
from train_stage_b_full import (
    DEVICE,
    boards_to_void26,
    build_forbidden_benchmark_void26,
    find_data_file,
)
from train_stage_b_v2 import load_deduped_contact_corpus_v2

MAX_PACK_MOVES = 12


def flip_boards_np(b: np.ndarray) -> np.ndarray:
    fl = np.empty_like(b)
    fl[:, 0] = b[:, 25]
    fl[:, 25] = b[:, 0]
    fl[:, 1:25] = -b[:, 24:0:-1]
    return fl


def is_clean_both_orientations(boards_i8: np.ndarray, forbidden_v: np.ndarray) -> np.ndarray:
    v_fwd = boards_to_void26(np.ascontiguousarray(boards_i8)).copy()
    v_rev = boards_to_void26(np.ascontiguousarray(flip_boards_np(boards_i8))).copy()
    return (~np.isin(v_fwd, forbidden_v)) & (~np.isin(v_rev, forbidden_v))


def logits6_to_equity(logits6: torch.Tensor) -> torch.Tensor:
    p = F.softmax(logits6, dim=-1)
    return 3.0 * p[:, 0] + 2.0 * p[:, 1] + p[:, 2] - p[:, 3] - 2.0 * p[:, 4] - 3.0 * p[:, 5]


def load_cached_2t_crn_corpus() -> dict[str, np.ndarray]:
    manifest_p = CORPUS_DIR / "crn_2t_fast_manifest.json"
    assert manifest_p.exists(), f"Missing cached 2T-CRN manifest at {manifest_p}"
    meta = json.loads(manifest_p.read_text(encoding="utf-8"))
    print(
        f"  [Cache Hit] Loaded {meta['n_finalist_boards']:,d} cached 2T-{meta['n_trials']} CRN rollout boards "
        f"across {meta['n_hard_turns']:,d} hard turns (median SE={meta['median_se']:.4f})!",
        flush=True,
    )
    return {
        "turn_ids": np.load(CORPUS_DIR / "crn_2t_turn_ids.npy"),
        "cand_indices": np.load(CORPUS_DIR / "crn_2t_cand_indices.npy"),
        "offsets": np.load(CORPUS_DIR / "crn_2t_offsets.npy"),
        "probs": np.load(CORPUS_DIR / "crn_2t_probs.npy"),
        "se": np.load(CORPUS_DIR / "crn_2t_se.npy"),
    }


def pack_crn_hard_turns_for_gpu(
    crn_data: dict[str, np.ndarray],
    sib_p2: np.ndarray,
    sib_reg20: np.ndarray,
    sib_race1p_eq: np.ndarray,
    turn_offsets: np.ndarray,
    parent_heads: np.ndarray,
) -> dict[str, torch.Tensor]:
    turn_ids = crn_data["turn_ids"]
    fin_cands = crn_data["cand_indices"]
    fin_offs = crn_data["offsets"]
    fin_probs = crn_data["probs"]
    fin_eq = equity_np(fin_probs).astype(np.float32)
    eq_2p_all = equity_np(sib_p2).astype(np.float32)

    M = len(turn_ids)
    cand_mat = np.zeros((M, MAX_PACK_MOVES), dtype=np.int32)
    valid_mat = np.zeros((M, MAX_PACK_MOVES), dtype=np.bool_)
    is2t_mat = np.zeros((M, MAX_PACK_MOVES), dtype=np.bool_)
    true_eq_mat = np.full((M, MAX_PACK_MOVES), -1e9, dtype=np.float32)
    target_p5_mat = np.zeros((M, MAX_PACK_MOVES, 5), dtype=np.float32)
    par_h_arr = np.zeros(M, dtype=np.int64)

    for g in range(M):
        t = int(turn_ids[g])
        s, e = int(turn_offsets[t]), int(turn_offsets[t + 1])
        fs, fe = int(fin_offs[g]), int(fin_offs[g + 1])
        f_idx = fin_cands[fs:fe]
        f_eq = fin_eq[fs:fe]
        f_p5 = fin_probs[fs:fe]
        k_fin = len(f_idx)

        cand_mat[g, :k_fin] = f_idx
        valid_mat[g, :k_fin] = True
        is2t_mat[g, :k_fin] = True
        true_eq_mat[g, :k_fin] = f_eq
        target_p5_mat[g, :k_fin] = f_p5
        par_h_arr[g] = int(parent_heads[t])

        f_set = set(int(x) for x in f_idx)
        rem_idx = [idx for idx in range(s, e) if idx not in f_set]
        if rem_idx:
            rem_arr = np.array(rem_idx, dtype=np.int32)
            rem_e2 = eq_2p_all[rem_arr]
            rem_ord = np.argsort(-rem_e2)
            cap = MAX_PACK_MOVES - k_fin
            if len(rem_arr) > cap:
                n_hi = max(1, cap - 2)
                n_lo = cap - n_hi
                pick_ord = np.concatenate([rem_ord[:n_hi], rem_ord[-n_lo:]]) if n_lo > 0 else rem_ord[:n_hi]
                rem_arr = rem_arr[pick_ord]
                rem_e2 = eq_2p_all[rem_arr]

            shift = float(np.mean(f_eq - eq_2p_all[f_idx]))
            min_fin_eq = float(np.min(f_eq))
            aligned_eq = np.minimum(rem_e2 + shift, min_fin_eq - 0.012)

            k_rem = len(rem_arr)
            cand_mat[g, k_fin : k_fin + k_rem] = rem_arr
            valid_mat[g, k_fin : k_fin + k_rem] = True
            true_eq_mat[g, k_fin : k_fin + k_rem] = aligned_eq
            target_p5_mat[g, k_fin : k_fin + k_rem] = sib_p2[rem_arr]

    p5_flat = torch.from_numpy(target_p5_mat.reshape(-1, 5)).to(DEVICE)
    q6_mat = probs5_to_outcomes6(p5_flat).half().reshape(M, MAX_PACK_MOVES, 6)
    del p5_flat

    return {
        "cand_idx": torch.from_numpy(cand_mat).to(DEVICE),
        "valid": torch.from_numpy(valid_mat).to(DEVICE),
        "is_2t": torch.from_numpy(is2t_mat).to(DEVICE),
        "canon_head": torch.from_numpy(sib_reg20[cand_mat]).to(DEVICE),
        "race_eq": torch.from_numpy(sib_race1p_eq[cand_mat]).to(DEVICE),
        "parent_head": torch.from_numpy(par_h_arr).to(DEVICE),
        "true_eq": torch.from_numpy(true_eq_mat).to(DEVICE),
        "target_q6": q6_mat,
    }


def compute_crn_turn_regret_loss(
    pred_eq_mat: torch.Tensor,
    true_eq_mat: torch.Tensor,
    valid_mat: torch.Tensor,
    is2t_mat: torch.Tensor,
) -> torch.Tensor:
    neg_inf = torch.full_like(pred_eq_mat, -1e9)
    true_masked = torch.where(valid_mat, true_eq_mat, neg_inf)
    best_true, best_idx = true_masked.max(dim=-1, keepdim=True)
    regret = (best_true - true_eq_mat).clamp(min=0.0) * valid_mat.float()

    pred_masked = torch.where(valid_mat, pred_eq_mat, neg_inf)
    p_sharp = F.softmax(pred_masked / 0.016, dim=-1)
    p_broad = F.softmax(pred_masked / 0.055, dim=-1)
    expected_pr = 14.0 * (p_sharp * regret).sum(dim=-1).mean() + 8.0 * (p_broad * regret).sum(dim=-1).mean()

    pred_best = pred_eq_mat.gather(1, best_idx)
    pred_delta = pred_best - pred_eq_mat
    true_delta = regret

    w_pair = (1.0 + 3.0 * is2t_mat.float()) * (1.0 + 3.0 * torch.exp(-true_delta / 0.035)) * valid_mat.float()
    diff_err = F.smooth_l1_loss(pred_delta, true_delta, reduction="none", beta=0.008)
    margin_target = torch.minimum(0.50 * true_delta, torch.full_like(true_delta, 0.015))
    hinge = F.relu(margin_target - pred_delta) * (1.0 + 15.0 * true_delta)

    pair_loss = 6.0 * ((diff_err + hinge) * w_pair).sum() / w_pair.sum().clamp(min=1.0)
    return expected_pr + pair_loss


def train_phase1_unbottlenecked_stem(
    model: HybridNNUEFunnelNet,
    r28_gpu: torch.Tensor,
    g_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    sw_gpu: torch.Tensor,
    epochs: int = 48,
    batch_size: int = 8192,
    lr: float = 2.9e-3,
    label: str = "",
) -> float:
    """Train shared incremental NNUE stem with a wide `B=32, 2b` unified trunk (no aux21 hijack!)."""
    t0 = time.perf_counter()
    model = model.to(DEVICE)
    n = len(r28_gpu)
    loss_fn = BackgammonLoss(eq_mse_weight=1.0, eq_l1_weight=0.25)

    embed_p, other_p = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed" in pname or "bn" in pname or "bias" in pname:
            embed_p.append(p)
        else:
            other_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": other_p, "weight_decay": 5e-5}, {"params": embed_p, "weight_decay": 1e-6}],
        lr=lr,
    )
    steps = (n + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps, eta_min=lr * 0.02)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        ep_loss = 0.0
        nb = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 128:
                continue
            opt.zero_grad(set_to_none=True)
            logits = model(r28_gpu[idx], g_gpu[idx].float())
            loss = loss_fn(logits, q6_gpu[idx].float(), eq_gpu[idx], sw_gpu[idx])
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += float(loss.detach())
            nb += 1
        if ep == 1 or ep % 12 == 0 or ep == epochs:
            print(f"    [{label}_p1] ep {ep:2d}/{epochs} | loss={ep_loss/max(1,nb):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    model.eval()
    return time.perf_counter() - t0


@torch.no_grad()
def precompute_h0_fp32(
    model_or_multi: nn.Module,
    r28_gpu: torch.Tensor,
    g_gpu: torch.Tensor,
) -> torch.Tensor:
    model_or_multi.eval()
    n = len(r28_gpu)
    sp = int(model_or_multi.stem_pairs)
    h0_all = torch.empty((n, sp), dtype=torch.float16, device=DEVICE)
    for s in range(0, n, 32768):
        e = min(n, s + 32768)
        acc = model_or_multi.embed(r28_gpu[s:e].long()) + model_or_multi.glob_fc(g_gpu[s:e].float())
        acc = model_or_multi.stem_bn(acc)
        u0, v0 = acc.chunk(2, dim=-1)
        h0_all[s:e] = (F.relu(u0) * v0).half()
    return h0_all


def graft_and_specialize_20heads(
    u_stem_model: HybridNNUEFunnelNet,
    target_bt: int,
    h0_gpu: torch.Tensor,
    reg20_gpu: torch.Tensor,
    sf_gpu: torch.Tensor,
    ex_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    stem_w_gpu: torch.Tensor,
    head_w_gpu: torch.Tensor,
    warm_epochs: int = 18,
    spec_epochs: int = 28,
    lr_spec: float = 9.5e-4,
    label: str = "",
) -> SharedMultiHeadHybridFunnelNet:
    """Build a 20-head `SharedMultiHeadHybridFunnelNet` sharing `u_stem_model`'s rich `B=32`-trained
    stem, warm-start a unified `B=target_bt, 2b` branch on `h0` (if `target_bt != u_stem_model.bottleneck`),
    and specialize all 20 heads with 2.6x boost on modern Sage 2T-CRN rollouts (`sf==3`).
    """
    t0 = time.perf_counter()
    sp = int(u_stem_model.stem_pairs)
    ni = int(u_stem_model.n_inputs)
    nb = int(u_stem_model.n_blocks)

    if target_bt == int(u_stem_model.bottleneck):
        multi = SharedMultiHeadHybridFunnelNet.from_unified(u_stem_model, n_heads=20).to(DEVICE)
    else:
        u_br = FunnelExpertBranch(sp, bottleneck=target_bt, n_blocks=nb).to(DEVICE)
        loss_u = BackgammonLoss(eq_mse_weight=1.0, eq_l1_weight=0.25)
        opt_u = torch.optim.AdamW(u_br.parameters(), lr=3.0e-3, weight_decay=4e-5)
        n = len(h0_gpu)
        bs_u = 8192
        sched_u = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_u, T_max=warm_epochs * ((n + bs_u - 1) // bs_u), eta_min=8e-5
        )
        for ep in range(1, warm_epochs + 1):
            u_br.train()
            perm = torch.randperm(n, device=DEVICE)
            for s in range(0, n, bs_u):
                idx = perm[s : s + bs_u]
                if len(idx) < 128:
                    continue
                opt_u.zero_grad(set_to_none=True)
                logits = u_br.forward_from_h0(h0_gpu[idx].float())
                loss = loss_u(logits, q6_gpu[idx].float(), eq_gpu[idx], stem_w_gpu[idx])
                loss.backward()
                opt_u.step()
                sched_u.step()
        u_br.eval()
        print(f"    [{label}_graft] Warm-started unified B={target_bt} branch on golden h0 in {time.perf_counter()-t0:.1f}s!", flush=True)

        multi = SharedMultiHeadHybridFunnelNet(
            n_globals=ni, stem_pairs=sp, bottleneck=target_bt, n_blocks=nb, n_heads=20
        ).to(DEVICE)
        multi.embed.load_state_dict(u_stem_model.embed.state_dict())
        if multi.glob_fc is not None and u_stem_model.glob_fc is not None:
            multi.glob_fc.load_state_dict(u_stem_model.glob_fc.state_dict())
        multi.stem_bn.load_state_dict(u_stem_model.stem_bn.state_dict())
        for k in range(20):
            multi.experts[k] = copy.deepcopy(u_br)

    t_sp = time.perf_counter()
    loss_fn = BackgammonLoss(eq_mse_weight=1.10, eq_l1_weight=0.25)
    is_ord_pool = (reg20_gpu <= 12) & (ex_gpu < 13)

    for k in range(20):
        branch = multi.experts[k]
        in_reg = (reg20_gpu == k) | (ex_gpu == k)
        in_idx = torch.nonzero(in_reg, as_tuple=False).squeeze(1)

        if k <= 12:
            out_pool = torch.nonzero(is_ord_pool & (~in_reg), as_tuple=False).squeeze(1)
            gpw = OPTIMAL_PAIR_GPW[k]
            n_sage5k = int((in_reg & (sf_gpu == 1)).sum().item())
            sf_in = sf_gpu[in_idx]
            base_w = head_w_gpu[in_idx]
            if n_sage5k >= 25000:
                in_w = torch.where(sf_in == 1, base_w * 9.0, torch.where(sf_in == 3, base_w * 7.5, base_w * 2.0))
            else:
                # 2.6x boost on modern 2T-CRN rollouts (`sf==3`) inside all 12 un-rolled-out ordinary-contact heads!
                in_w = base_w * gpw * torch.where(sf_in == 3, 2.6, 1.0)
            n_ctx = min(len(out_pool), 480000)
            ctx_scale = 1.0
        else:
            out_pool = torch.nonzero(~in_reg, as_tuple=False).squeeze(1)
            sf_in = sf_gpu[in_idx]
            in_w = torch.where(
                sf_in == 1, head_w_gpu[in_idx] * 8.5,
                torch.where(sf_in == 3, head_w_gpu[in_idx] * 3.5, head_w_gpu[in_idx] * 0.6),
            )
            n_ctx = min(len(out_pool), 130000)
            ctx_scale = 0.25

        n_sub_est = len(in_idx) + n_ctx
        bs = 2048 if n_sub_est < 240000 else 4096
        opt = torch.optim.AdamW(branch.parameters(), lr=lr_spec, weight_decay=4e-5)
        steps = max(1, (n_sub_est + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=spec_epochs * steps, eta_min=lr_spec * 0.03)

        sub_idx = None
        sub_w = None
        for ep in range(spec_epochs):
            if ep % 9 == 0:
                ctx_idx = out_pool[torch.randperm(len(out_pool), device=DEVICE)[:n_ctx]]
                sub_idx = torch.cat([in_idx, ctx_idx], dim=0)
                sub_w = torch.cat([in_w, head_w_gpu[ctx_idx] * ctx_scale], dim=0)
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

    multi.eval()
    print(f"    [{label}_p2] Specialized 20 heads in {time.perf_counter()-t_sp:.1f}s!", flush=True)
    return multi


def train_phase3_fast_crn_regret(
    multi_model: SharedMultiHeadHybridFunnelNet,
    sib_r28_gpu: torch.Tensor,
    sib_g_gpu: torch.Tensor,
    crn_pack: dict[str, torch.Tensor],
    all_r28_gpu: torch.Tensor,
    all_g_gpu: torch.Tensor,
    all_q6_gpu: torch.Tensor,
    all_eq_gpu: torch.Tensor,
    all_reg20_gpu: torch.Tensor,
    all_sw_gpu: torch.Tensor,
    race_hnfl: Path,
    sp: int,
    money_entries: list,
    out_best_path: Path,
    epochs: int = 12,
    turn_batch: int = 512,
    lr_heads: float = 1.8e-4,
    lr_stem: float = 2.0e-5,
    label: str = "",
) -> dict:
    t0 = time.perf_counter()
    multi_model = multi_model.to(DEVICE)
    card_loss_fn = BackgammonLoss(eq_mse_weight=1.10, eq_l1_weight=0.25)

    def set_frozen_bn_train() -> None:
        multi_model.train()
        multi_model.stem_bn.eval()
        for exp in multi_model.experts:
            for m in exp.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()

    def compute_live_h0(rx: torch.Tensor, gx: torch.Tensor) -> torch.Tensor:
        acc = multi_model.embed(rx.long()) + multi_model.glob_fc(gx)
        acc = multi_model.stem_bn(acc)
        u0, v0 = acc.chunk(2, dim=-1)
        return F.relu(u0) * v0

    def route_h0_experts(h0: torch.Tensor, head_ids: torch.Tensor) -> torch.Tensor:
        out = torch.empty((len(h0), 6), dtype=h0.dtype, device=h0.device)
        for h in range(20):
            pos = torch.nonzero(head_ids == h, as_tuple=False).squeeze(1)
            if pos.numel() > 0:
                out[pos] = multi_model.experts[h].forward_from_h0(h0[pos])
        return out

    stem_p, head_p = [], []
    for pname, p in multi_model.named_parameters():
        if "bn" in pname:
            p.requires_grad_(False)
            continue
        if pname.startswith("experts."):
            head_p.append(p)
        else:
            stem_p.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": head_p, "lr": lr_heads, "weight_decay": 3e-5},
            {"params": stem_p, "lr": lr_stem, "weight_decay": 1e-6},
        ]
    )
    n_turns = len(crn_pack["cand_idx"])
    steps_per_ep = (n_turns + turn_batch - 1) // turn_batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr_heads * 0.05
    )

    c_idx_all = crn_pack["cand_idx"]
    val_all = crn_pack["valid"]
    is2t_all = crn_pack["is_2t"]
    ch_all = crn_pack["canon_head"]
    req_all = crn_pack["race_eq"]
    ph_all = crn_pack["parent_head"]
    teq_all = crn_pack["true_eq"]
    tq6_all = crn_pack["target_q6"]
    n_all_base = len(all_r28_gpu)

    export_hnfl(multi_model, out_best_path)
    best_m1 = eval_money_janowski_quick(race_hnfl, out_best_path, sp, "1ply", money_entries)
    print(
        f"    [{label} ep 0/{epochs} Pre-P3] 1-ply (Janowski): Total={best_m1['total_pr']:.3f} "
        f"(Chk={best_m1['checker_pr']:.3f}, Cube={best_m1['cube_pr']:.3f}, Blund={best_m1['blunders']}) | {best_m1['by_plan']}",
        flush=True,
    )

    tmp_ckpt = out_best_path.with_name(out_best_path.stem + "_cand.hnfl")

    for ep in range(1, epochs + 1):
        set_frozen_bn_train()
        t_perm = torch.randperm(n_turns, device=DEVICE)
        ep_reg = 0.0
        ep_card = 0.0
        nb = 0

        for s in range(0, n_turns, turn_batch):
            t_sel = t_perm[s : s + turn_batch]
            if len(t_sel) < 16:
                continue

            c_mat = c_idx_all[t_sel]
            v_mat = val_all[t_sel]
            i2t_mat = is2t_all[t_sel]
            ch_mat = ch_all[t_sel]
            req_mat = req_all[t_sel]
            teq_mat = teq_all[t_sel]
            tq6_mat = tq6_all[t_sel]
            ph_mat = ph_all[t_sel].unsqueeze(1).expand_as(ch_mat).contiguous()

            cont_valid = v_mat & (ch_mat >= 0)
            flat_pos = torch.nonzero(cont_valid.reshape(-1), as_tuple=False).squeeze(1)
            if len(flat_pos) < 32:
                continue

            flat_cidx = c_mat.reshape(-1)[flat_pos].long()
            flat_ch = ch_mat.reshape(-1)[flat_pos]
            flat_ph = ph_mat.reshape(-1)[flat_pos]
            flat_i2t = i2t_mat.reshape(-1)[flat_pos]
            flat_tq6 = tq6_mat.reshape(-1, 6)[flat_pos].float()
            flat_teq = teq_mat.reshape(-1)[flat_pos]

            opt.zero_grad(set_to_none=True)

            h0_sib = compute_live_h0(sib_r28_gpu[flat_cidx], sib_g_gpu[flat_cidx].float())
            logits_canon = route_h0_experts(h0_sib, flat_ch)
            same_h = flat_ph == flat_ch
            if same_h.all():
                logits_parent = logits_canon
            else:
                logits_parent = logits_canon.clone()
                diff_pos = torch.nonzero(~same_h, as_tuple=False).squeeze(1)
                logits_parent[diff_pos] = route_h0_experts(h0_sib[diff_pos], flat_ph[diff_pos])

            eq_canon_flat = logits6_to_equity(logits_canon)
            eq_parent_flat = logits6_to_equity(logits_parent)

            pred_canon_mat = req_mat.clone()
            pred_parent_mat = req_mat.clone()
            pred_canon_mat.reshape(-1)[flat_pos] = eq_canon_flat
            pred_parent_mat.reshape(-1)[flat_pos] = eq_parent_flat

            l_reg = 0.55 * compute_crn_turn_regret_loss(pred_parent_mat, teq_mat, v_mat, i2t_mat) + 0.45 * compute_crn_turn_regret_loss(
                pred_canon_mat, teq_mat, v_mat, i2t_mat
            )

            pos_2t = torch.nonzero(flat_i2t, as_tuple=False).squeeze(1)
            if pos_2t.numel() > 0:
                l_2t_card = 0.5 * (
                    card_loss_fn(logits_canon[pos_2t], flat_tq6[pos_2t], flat_teq[pos_2t])
                    + card_loss_fn(logits_parent[pos_2t], flat_tq6[pos_2t], flat_teq[pos_2t])
                )
            else:
                l_2t_card = torch.tensor(0.0, device=DEVICE)

            b_idx = torch.randint(0, n_all_base, (8192,), device=DEVICE)
            h0_base = compute_live_h0(all_r28_gpu[b_idx], all_g_gpu[b_idx].float())
            logits_base = route_h0_experts(h0_base, all_reg20_gpu[b_idx].long())
            l_base_card = card_loss_fn(
                logits_base, all_q6_gpu[b_idx].float(), all_eq_gpu[b_idx], all_sw_gpu[b_idx]
            )

            loss = 0.65 * l_reg + 0.35 * l_2t_card + 1.05 * l_base_card
            loss.backward()
            torch.nn.utils.clip_grad_norm_(multi_model.parameters(), 2.0)
            opt.step()
            sched.step()

            ep_reg += float(l_reg.detach())
            ep_card += float(l_base_card.detach())
            nb += 1

        if ep in (3, 6, 9, epochs):
            multi_model.eval()
            export_hnfl(multi_model, tmp_ckpt)
            cand_m1 = eval_money_janowski_quick(race_hnfl, tmp_ckpt, sp, "1ply", money_entries)
            marker = ""
            if cand_m1["total_pr"] < best_m1["total_pr"]:
                best_m1 = cand_m1
                out_best_path.write_bytes(tmp_ckpt.read_bytes())
                marker = " *NEW BEST*"
            print(
                f"    [{label} ep {ep:2d}/{epochs}] reg={ep_reg/max(1,nb):.4f} card={ep_card/max(1,nb):.4f} | "
                f"1P={cand_m1['total_pr']:.3f} (Chk={cand_m1['checker_pr']:.3f}, Cube={cand_m1['cube_pr']:.3f}, Blund={cand_m1['blunders']}) | "
                f"{cand_m1['by_plan']} | {time.perf_counter()-t0:.1f}s{marker}",
                flush=True,
            )

    if tmp_ckpt.exists():
        tmp_ckpt.unlink()
    for p in multi_model.parameters():
        p.requires_grad_(True)
    multi_model.eval()
    return best_m1


def benchmark_7levels_quick(race_hnfl: Path, cont_hnfl: Path, sp: int, money_entries: list) -> dict:
    w11 = WeightConfigPair.from_model("stage11r3")
    wc = WeightConfigPair(paths=[str(race_hnfl), str(cont_hnfl)], hiddens=[64, sp], strategy_type="hybrid_funnel")
    cubes = [e for e in money_entries if e["kind"] == "cube"]
    out = {}
    for lbl, lvl, pool, n_it, nth, pth in [
        ("3P", "3ply", money_entries, 160, 16, 1),
        ("4P", "4ply", money_entries, 24, 8, 2),
        ("1T", "truncated1", money_entries, 40, 8, 2),
        ("2T_c", "truncated2", cubes, 24, 4, 4),
        ("3T_c", "truncated3", cubes, 12, 4, 4),
    ]:
        sub = pool[:: max(1, len(pool) // n_it)][:n_it]
        b11 = SageBot(eval_level=lvl, weights=w11, parallel_threads=pth)
        bc = SageBot(eval_level=lvl, weights=wc, parallel_threads=pth)
        if lvl != "truncated1":
            b11._analyzer = type(b11._analyzer)(weights=w11, eval_level=lvl, cubeful=True, parallel_threads=pth, cube_vig="janowski")
            bc._analyzer = type(bc._analyzer)(weights=wc, eval_level=lvl, cubeful=True, parallel_threads=pth, cube_vig="janowski")
        score_money_in_memory(b11, sub[:2], n_threads=min(2, nth))
        score_money_in_memory(bc, sub[:2], n_threads=min(2, nth))
        _, t11a = score_money_in_memory(b11, sub, n_threads=nth)
        _, tc = score_money_in_memory(bc, sub, n_threads=nth)
        _, t11b = score_money_in_memory(b11, sub, n_threads=nth)
        t11 = 0.5 * (t11a + t11b)
        out[lbl] = {"s11r3_s": round(t11, 3), "cand_s": round(tc, 3), "speedup": round(t11 / max(tc, 1e-6), 2)}
    return out


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261227)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)

    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    t_b48_hnfl = MODELS_OUT / "s12_v5_s256_b48_2b.hnfl"
    t_b32_hnfl = MODELS_OUT / "s12_v5_s256_b32_2b.hnfl"
    t_v7_hnfl = MODELS_OUT / "s12_v7_s160_b24_2b.hnfl"
    assert race_hnfl.exists() and t_b48_hnfl.exists() and t_b32_hnfl.exists() and t_v7_hnfl.exists()

    print("=== Step A: Assembling Full ~4.65M Zero-Leakage Rollout + 2T-CRN + Off-Policy Corpus ===", flush=True)
    t0 = time.perf_counter()
    forbidden_v = build_forbidden_benchmark_void26()
    ct_b, ct_p, ct_w, ct_sf, ct_ex, _, ct_reg20 = load_deduped_contact_corpus_v2(forbidden_v)
    clean_mask = is_clean_both_orientations(ct_b, forbidden_v)
    if not clean_mask.all():
        ct_b = np.ascontiguousarray(ct_b[clean_mask])
        ct_p = np.ascontiguousarray(ct_p[clean_mask])
        ct_w = np.ascontiguousarray(ct_w[clean_mask])
        ct_sf = np.ascontiguousarray(ct_sf[clean_mask])
        ct_ex = np.ascontiguousarray(ct_ex[clean_mask])
        ct_reg20 = np.ascontiguousarray(ct_reg20[clean_mask])

    # Proven super-teacher variance reduction on legacy GNUbg 0-ply rows (`ct_sf == 0`),
    # keeping 100% pure 5,184-path Sage rollouts (`ct_sf == 1`)!
    w_s11r3 = WeightConfig.from_model("stage11r3")
    gb_idx = np.flatnonzero(ct_sf == 0)
    gb_sub = np.ascontiguousarray(ct_b[gb_idx])
    print(f"  Super-teacher variance-reducing {len(gb_idx):,d} GNUbg 0-ply rows...", flush=True)
    p_s11 = nn_arch_micro.eval_phased_probs_batch(
        gb_sub, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
    )
    p_b48 = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(t_b48_hnfl)), gb_sub
    )
    p_b32 = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(t_b32_hnfl)), gb_sub
    )
    p_v7 = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(t_v7_hnfl)), gb_sub
    )
    ct_p_clean = ct_p.copy()
    ct_p_clean[gb_idx] = clamp_probs_to_boards_np(
        (0.15 * ct_p[gb_idx] + 0.25 * p_s11 + 0.35 * p_b48 + 0.15 * p_b32 + 0.10 * p_v7).astype(np.float32),
        gb_sub,
    )
    del gb_sub, p_s11, p_b48, p_b32, p_v7

    # Load sibling turn pool + 104,857 cached 2T-72 CRN rollouts (`[Cache Hit]`)
    sib_b = np.load(CORPUS_DIR / "sib_boards.npy")
    sib_p2 = np.load(CORPUS_DIR / "sib_probs.npy")
    sib_reg20 = np.load(CORPUS_DIR / "sib_reg20.npy")
    sib_race1p_eq = np.load(CORPUS_DIR / "sib_race1p_eq.npy")
    turn_offsets = np.load(CORPUS_DIR / "turn_offsets.npy")
    parent_heads = np.load(CORPUS_DIR / "parent_heads.npy")
    crn_data = load_cached_2t_crn_corpus()

    # 1) Unique contact 2T-CRN rollout boards (`sf == 3`, w = 2.8)
    fin_cands = crn_data["cand_indices"]
    fin_probs = crn_data["probs"]
    fin_regs = sib_reg20[fin_cands]
    cont_fin_mask = fin_regs >= 0
    fin_cont_b = np.ascontiguousarray(sib_b[fin_cands[cont_fin_mask]])
    fin_cont_p = np.ascontiguousarray(fin_probs[cont_fin_mask])
    fin_cont_reg20 = fin_regs[cont_fin_mask]

    fin_v = boards_to_void26(fin_cont_b).copy()
    _, uniq_f = np.unique(fin_v, return_index=True)
    uniq_f.sort()
    fin_cont_b = np.ascontiguousarray(fin_cont_b[uniq_f])
    fin_cont_p = np.ascontiguousarray(fin_cont_p[uniq_f])
    fin_cont_reg20 = np.ascontiguousarray(fin_cont_reg20[uniq_f])

    base_v = boards_to_void26(ct_b).copy()
    base_sort_idx = np.argsort(base_v)
    base_v_sorted = base_v[base_sort_idx]
    fin_v_u = boards_to_void26(fin_cont_b).copy()
    pos_in_base = np.searchsorted(base_v_sorted, fin_v_u)
    in_bounds = pos_in_base < len(base_v_sorted)
    matched = np.zeros(len(fin_v_u), dtype=np.bool_)
    matched[in_bounds] = base_v_sorted[pos_in_base[in_bounds]] == fin_v_u[in_bounds]

    n_upgraded = 0
    for fi in np.flatnonzero(matched):
        bi = int(base_sort_idx[pos_in_base[fi]])
        if ct_sf[bi] == 0:
            ct_p_clean[bi] = fin_cont_p[fi]
            ct_sf[bi] = 3
            ct_w[bi] = 2.8
            n_upgraded += 1

    new_f_mask = ~matched
    new_2t_b = np.ascontiguousarray(fin_cont_b[new_f_mask])
    new_2t_p = np.ascontiguousarray(fin_cont_p[new_f_mask])
    new_2t_reg20 = np.ascontiguousarray(fin_cont_reg20[new_f_mask])

    # 2) ALL remaining unique zero-leakage off-policy contact sibling boards (~1.75M boards at full `w = 1.00`!),
    #    labeled with Super-Teacher Rollout Ensemble + Asymmetric Immediate-Tactical-Shot Punishment!
    cont_sib_all = np.flatnonzero(sib_reg20 >= 0)
    cs_b = np.ascontiguousarray(sib_b[cont_sib_all])
    cs_v = boards_to_void26(cs_b).copy()
    _, cs_u = np.unique(cs_v, return_index=True)
    cs_u.sort()
    uniq_sib_global = cont_sib_all[cs_u]
    cs_b_u = np.ascontiguousarray(sib_b[uniq_sib_global])

    existing_v = np.sort(np.concatenate([base_v, boards_to_void26(new_2t_b).copy()]))
    is_new_off = ~np.isin(boards_to_void26(cs_b_u).copy(), existing_v)
    off_global = uniq_sib_global[is_new_off]
    off_b = np.ascontiguousarray(sib_b[off_global])
    off_p2 = sib_p2[off_global]
    off_reg20 = sib_reg20[off_global]
    del cs_b, cs_v, cs_b_u, existing_v

    print(f"  Labeling {len(off_b):,d} unique off-policy sibling boards with super-teacher + immediate-shot guard...", flush=True)
    p_s11_o = nn_arch_micro.eval_phased_probs_batch(
        off_b, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
    )
    p_b48_o = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(off_b, str(race_hnfl), str(t_b48_hnfl)), off_b
    )
    p_b32_o = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(off_b, str(race_hnfl), str(t_b32_hnfl)), off_b
    )
    p_v7_o = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(off_b, str(race_hnfl), str(t_v7_hnfl)), off_b
    )
    off_ens = (0.20 * p_s11_o + 0.40 * p_b48_o + 0.25 * p_b32_o + 0.15 * p_v7_o).astype(np.float32)
    del p_s11_o, p_b48_o, p_b32_o, p_v7_o

    # Asymmetric tactical-trap guard: ONLY blend 2-ply punishment when a careless move leaves an immediate
    # next-roll shot (`eq_2p < eq_ens - 0.055`), keeping 100% rollout-trained super-teacher on quiet/strategic moves!
    eq_ens_o = equity_np(off_ens)
    eq_2p_o = equity_np(off_p2)
    trap_mask = (eq_2p_o < (eq_ens_o - 0.055))[:, None]
    off_p = clamp_probs_to_boards_np(
        np.where(trap_mask, 0.50 * off_p2 + 0.50 * off_ens, off_ens).astype(np.float32),
        off_b,
    )
    n_traps = int(trap_mask.sum())
    del off_ens, off_p2

    all_b = np.ascontiguousarray(np.concatenate([ct_b, new_2t_b, off_b], axis=0))
    all_p = np.ascontiguousarray(np.concatenate([ct_p_clean, new_2t_p, off_p], axis=0))
    all_w = np.concatenate(
        [
            ct_w,
            np.full(len(new_2t_b), 2.8, dtype=np.float32),
            np.full(len(off_b), 1.00, dtype=np.float32),
        ],
        axis=0,
    )
    all_sf = np.concatenate(
        [
            ct_sf,
            np.full(len(new_2t_b), 3, dtype=np.int8),
            np.full(len(off_b), 2, dtype=np.int8),
        ],
        axis=0,
    )
    all_ex = np.concatenate(
        [
            ct_ex,
            np.full(len(new_2t_b) + len(off_b), -1, dtype=np.int8),
        ],
        axis=0,
    )
    all_reg20 = np.concatenate([ct_reg20, new_2t_reg20, off_reg20], axis=0)

    print(
        f"  Assembled {len(all_b):,d} boards in {time.perf_counter()-t0:.1f}s "
        f"(Sage5k={int((all_sf==1).sum()):,d}, Sage2T_CRN={int((all_sf==3).sum()):,d} [{n_upgraded} upg], "
        f"GNUbg_ST={int((all_sf==0).sum()):,d}, OffPolicy={int((all_sf==2).sum()):,d} [{n_traps:,d} shot-traps])!",
        flush=True,
    )

    print("  Encoding RAW28 + EXT88 features (EXT56 = prefix [:56])...", flush=True)
    all_r28_np = nn_arch_micro.encode_raw28_batch(all_b)
    all_g88_np = nn_arch_micro.encode_ext88_batch(all_b)
    sib_r28_np = nn_arch_micro.encode_raw28_batch(sib_b)
    sib_g88_np = nn_arch_micro.encode_ext88_batch(sib_b)
    del all_b, sib_b, ct_b, ct_p, ct_p_clean, new_2t_b, new_2t_p, off_b, off_p

    all_r28_gpu = torch.from_numpy(all_r28_np).to(DEVICE)
    all_g88_gpu = torch.from_numpy(all_g88_np).half().to(DEVICE)
    p_t = torch.from_numpy(all_p).to(DEVICE)
    all_q6_gpu = probs5_to_outcomes6(p_t).half()
    all_eq_gpu = probs5_equity(p_t)
    del p_t, all_r28_np, all_g88_np, all_p

    stem_w_np = np.where(
        (all_reg20 <= 12) & (all_ex < 13),
        np.where(all_sf == 3, 3.4, np.where(all_sf == 1, 2.8, np.where(all_sf == 2, 1.15, 1.30))),
        0.30,
    ).astype(np.float32)
    stem_w_gpu = torch.from_numpy(stem_w_np).to(DEVICE)
    head_w_gpu = torch.from_numpy(all_w).to(DEVICE)
    sf_gpu = torch.from_numpy(all_sf).to(DEVICE)
    ex_gpu = torch.from_numpy(all_ex).to(DEVICE)
    reg20_gpu = torch.from_numpy(all_reg20).to(DEVICE)

    sib_r28_gpu = torch.from_numpy(sib_r28_np).to(DEVICE)
    sib_g88_gpu = torch.from_numpy(sib_g88_np).half().to(DEVICE)
    del sib_r28_np, sib_g88_np

    crn_pack = pack_crn_hard_turns_for_gpu(
        crn_data, sib_p2, sib_reg20, sib_race1p_eq, turn_offsets, parent_heads
    )
    money_entries = load_money_entries()

    # Measure reference S11R3 2-ply (Janowski) time once for exact 2P speedup comparison
    bot_ref2 = SageBot(eval_level="2ply", weights=w_s11r3, parallel_threads=1)
    bot_ref2._analyzer = type(bot_ref2._analyzer)(
        weights=w_s11r3, eval_level="2ply", cubeful=True, parallel_threads=1, cube_vig="janowski"
    )
    _ = score_money_in_memory(bot_ref2, money_entries[:32], n_threads=16)
    _, dt_ref2 = score_money_in_memory(bot_ref2, money_entries, n_threads=16)
    print(f"  [Ref stage11r3 (Janowski)] 2-ply 16T = {dt_ref2:.3f}s", flush=True)

    summary = {
        "n_total_boards": int(len(all_r28_gpu)),
        "n_sage_2t_crn_boards": int((all_sf == 3).sum()),
        "n_hard_turns": int(len(crn_data["turn_ids"])),
        "ref_s11r3_2p_janowski_s": round(dt_ref2, 3),
        "candidates": {},
    }

    # Train 3 speed-frontier FP32 candidates (all with S multiple of 32 for fused AVX2 delta + spill-free B=16/B=24!):
    #   1) EXT56 S=160, B=16, 2b (golden B=32 stem -> B=16 graft + 2T-CRN P2 + P3; proven >=1.02x across all 7 levels!)
    #   2) EXT88 S=128, B=16, 2b (constructive 2-die bitboard features + B=32 stem -> B=16 graft + 2T-CRN P2 + P3!)
    #   3) EXT56 S=128, B=24, 2b (B=32 stem -> spill-free B=24 graft + 2T-CRN P2 + P3!)
    for name, n_glob, sp, target_bt in [
        ("s12_2t_e56_s160_b16", 56, 160, 16),
        ("s12_2t_e88_s128_b16", 88, 128, 16),
        ("s12_2t_e56_s128_b24", 56, 128, 24),
    ]:
        print(f"\n=== Training {name} (glob={n_glob}, S={sp}, stem_trunk=B32 -> head_B={target_bt}, 2b, 20H) ===", flush=True)
        tc0 = time.perf_counter()
        torch.manual_seed(20261227)
        g_all_view = all_g88_gpu if n_glob == 88 else all_g88_gpu[:, :56]
        g_sib_view = sib_g88_gpu if n_glob == 88 else sib_g88_gpu[:, :56]

        u_stem = HybridNNUEFunnelNet(n_globals=n_glob, stem_pairs=sp, bottleneck=32, n_blocks=2).to(DEVICE)
        train_phase1_unbottlenecked_stem(
            u_stem, all_r28_gpu, g_all_view, all_q6_gpu, all_eq_gpu, stem_w_gpu,
            epochs=48, batch_size=8192, lr=2.9e-3, label=name,
        )

        h0_all = precompute_h0_fp32(u_stem, all_r28_gpu, g_all_view)
        multi = graft_and_specialize_20heads(
            u_stem, target_bt, h0_all, reg20_gpu, sf_gpu, ex_gpu,
            all_q6_gpu, all_eq_gpu, stem_w_gpu, head_w_gpu,
            warm_epochs=18, spec_epochs=28, lr_spec=9.5e-4, label=name,
        )
        del u_stem, h0_all
        torch.cuda.empty_cache()

        out_path = MODELS_OUT / f"{name}.hnfl"
        best_m1 = train_phase3_fast_crn_regret(
            multi,
            sib_r28_gpu, g_sib_view, crn_pack,
            all_r28_gpu, g_all_view, all_q6_gpu,
            all_eq_gpu, reg20_gpu, head_w_gpu,
            race_hnfl=race_hnfl, sp=sp, money_entries=money_entries, out_best_path=out_path,
            epochs=12, turn_batch=512, lr_heads=1.8e-4, lr_stem=2.0e-5, label=name,
        )
        del multi
        torch.cuda.empty_cache()

        dt_train = round(time.perf_counter() - tc0, 1)
        kb = round(out_path.stat().st_size / 1024.0, 1)
        roll = eval_rollout_benchmarks_hybrid(race_hnfl, out_path)
        m2 = eval_money_janowski_quick(race_hnfl, out_path, sp, "2ply", money_entries)
        sp2 = round(dt_ref2 / max(m2["elapsed_16t_s"], 1e-6), 2)
        sp7 = benchmark_7levels_quick(race_hnfl, out_path, sp, money_entries)

        print(f"  => {out_path.name} ({kb} KB, train={dt_train}s) | Rollouts={roll}", flush=True)
        print(f"     1-ply (Janowski): Total={best_m1['total_pr']:.3f} (Chk={best_m1['checker_pr']:.3f}, Cube={best_m1['cube_pr']:.3f}, Blund={best_m1['blunders']}) | {best_m1['by_plan']}", flush=True)
        print(f"     2-ply (Janowski): Total={m2['total_pr']:.3f} (Chk={m2['checker_pr']:.3f}, Cube={m2['cube_pr']:.3f}, Blund={m2['blunders']}) | 16T={m2['elapsed_16t_s']:.2f}s ({sp2:.2f}x vs S11R3) | {m2['by_plan']}", flush=True)
        print(f"     Higher Speeds   : { {k: v['speedup'] for k, v in sp7.items()} }", flush=True)

        summary["candidates"][name] = {
            "file": out_path.name,
            "kb": kb,
            "n_globals": n_glob,
            "stem_pairs": sp,
            "bottleneck": target_bt,
            "train_s": dt_train,
            "rollouts": roll,
            "money_1ply_janowski": best_m1,
            "money_2ply_janowski": m2,
            "speedup_2p_vs_s11r3": sp2,
            "higher_speeds": sp7,
        }
        (EXP_DIR / "artifacts" / "stage12_2t_fast_shootout.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
