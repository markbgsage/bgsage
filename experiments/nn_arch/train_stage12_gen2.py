#!/usr/bin/env python3
"""Stage 12 Generation-2 Training Pipeline ("Make 1P Awesome"):

Combines all four zero-lookahead raw-neural-net accuracy breakthroughs:
  1. `EXT88` Exact AVX2 21-Roll Constructive 2-Die Bitboard Tactical Inputs (88 globals:
     56 `EXT56` + 32 exact 2-die point-making, golden-home, prime-extension, point-on-head,
     safe-hit, vulnerable-blot cleanup, 2-die prime-leap, multi-bar entry, and forced-crunch counts).
  2. Deep 2-Ply & Razor-Close Top-3 3-Ply Expectimax Distillation across ALL 13 standard contact
     regimes + 21-Roll Multi-Task Auxiliary Training Head (dropped at `.hnfl` export -> 0 ns cost).
  3. Joint All-Head Cross-Boundary Listwise Expected-PR + Pairwise Margin Sibling-Regret Calibration
     across ~115,000 complete legal sibling move groups (~1.85M moves), optimizing BOTH 1-ply
     parent-routed equities AND 2-ply/3-ply canonical post-move-routed equities (and calibrating
     contact heads directly against `sl_s12_purerace.hnfl` on contact-breaking moves).
  4. Sweeps speed-budget-compliant FP32 (`S=160, B=24, 2b` & `S=160, B=16, 2b`) and Fixed-Scale QAT
     `HNQ1` (`S=256, B=48, 2b`, int16 stem + uint8*int8 vpmaddubsw heads) models.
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
CORPUS_DIR = Path(r"d:\BGBotData\stage12_gen2_corpus")

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))
sys.path.insert(0, str(BGSAGE_ROOT / "scripts"))

import nn_arch_micro
from benchmark_money import SageBot
from bgsage.weights import WeightConfigPair
from evaluate_full_suite import load_money_entries, score_money_in_memory
from models_torch import BackgammonLoss, probs5_equity, probs5_to_outcomes6
from qat_hnq1 import (
    QATHybridFunnelNet,
    SharedMultiHeadQATHybridFunnelNet,
    export_hnq1,
)
from rrnn_export import (
    HybridNNUEFunnelNet,
    SharedMultiHeadHybridFunnelNet,
    export_hnfl,
)
from train_stage12_v5 import (
    OPTIMAL_PAIR_GPW,
    eval_money_janowski_quick,
    eval_rollout_benchmarks_hybrid,
)
from train_stage_b_full import DEVICE, boards_to_void26

MAX_TURN_MOVES = 24


def logits6_to_equity(logits6: torch.Tensor) -> torch.Tensor:
    p = F.softmax(logits6, dim=-1)
    return 3.0 * p[:, 0] + 2.0 * p[:, 1] + p[:, 2] - p[:, 3] - 2.0 * p[:, 4] - 3.0 * p[:, 5]


def prepare_padded_turns(
    sib_q6: torch.Tensor,
    sib_eq: torch.Tensor,
    sib_reg20: np.ndarray,
    sib_race1p_eq: np.ndarray,
    turn_offsets: np.ndarray,
    parent_heads: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Pack ragged multi-move turns into contiguous [M, MAX_TURN_MOVES] GPU tensors
    (always preserving the top-20 moves + up to 4 worst blunders when m > 24).
    """
    n_turns = len(turn_offsets) - 1
    cand_idx = np.zeros((n_turns, MAX_TURN_MOVES), dtype=np.int32)
    valid_m = np.zeros((n_turns, MAX_TURN_MOVES), dtype=np.bool_)
    eq_np = sib_eq.cpu().numpy()

    kept_turns = 0
    par_h_kept = np.zeros(n_turns, dtype=np.int64)

    for t in range(n_turns):
        s, e = int(turn_offsets[t]), int(turn_offsets[t + 1])
        m = e - s
        if m < 2:
            continue
        # Skip rare turns where ALL candidates are pure race (nothing for contact_net to train on)
        if (sib_reg20[s:e] < 0).all():
            continue
        if m <= MAX_TURN_MOVES:
            sel = np.arange(s, e, dtype=np.int32)
        else:
            order = np.argsort(-eq_np[s:e])
            keep_local = np.concatenate([order[:20], order[-4:]])
            sel = s + keep_local.astype(np.int32)
            m = MAX_TURN_MOVES

        cand_idx[kept_turns, :m] = sel
        valid_m[kept_turns, :m] = True
        par_h_kept[kept_turns] = int(parent_heads[t])
        kept_turns += 1

    cand_idx = cand_idx[:kept_turns]
    valid_m = valid_m[:kept_turns]
    par_h_kept = par_h_kept[:kept_turns]

    print(f"  Packed {kept_turns:,d} active contact sibling turns into [{kept_turns}, {MAX_TURN_MOVES}] GPU table.", flush=True)
    c_idx_t = torch.from_numpy(cand_idx).to(DEVICE)
    val_t = torch.from_numpy(valid_m).to(DEVICE)
    canon_h_t = torch.from_numpy(sib_reg20[cand_idx]).to(DEVICE)  # int8, -1 for pure race
    race_eq_t = torch.from_numpy(sib_race1p_eq[cand_idx]).to(DEVICE)
    par_h_t = torch.from_numpy(par_h_kept).to(DEVICE)
    true_eq_t = sib_eq.to(DEVICE)[c_idx_t.long()]
    return {
        "cand_idx": c_idx_t,
        "valid": val_t,
        "canon_head": canon_h_t,
        "race_eq": race_eq_t,
        "parent_head": par_h_t,
        "true_eq": true_eq_t,
        "sib_q6": sib_q6,
        "sib_eq": sib_eq,
    }


def compute_turn_regret_loss(
    pred_eq_mat: torch.Tensor,
    true_eq_mat: torch.Tensor,
    valid_mat: torch.Tensor,
) -> torch.Tensor:
    """Differentiable Expected-PR Listwise Regret + Close-Rival Pairwise Differential Loss.
    pred_eq_mat, true_eq_mat: [B, M], valid_mat: [B, M] bool.
    """
    neg_inf = torch.full_like(pred_eq_mat, -1e9)
    true_masked = torch.where(valid_mat, true_eq_mat, neg_inf)
    best_true, best_idx = true_masked.max(dim=-1, keepdim=True)  # [B, 1]
    regret = (best_true - true_eq_mat).clamp(min=0.0) * valid_mat.float()  # [B, M]

    pred_masked = torch.where(valid_mat, pred_eq_mat, neg_inf)
    # Dual-temperature Plackett-Luce Expected-PR surrogate:
    # tau=0.015 targets razor-thin #1 vs #2 flips; tau=0.055 targets Top-5 ordering
    p_sharp = F.softmax(pred_masked / 0.015, dim=-1)
    p_broad = F.softmax(pred_masked / 0.055, dim=-1)
    expected_pr_loss = 14.0 * (p_sharp * regret).sum(dim=-1).mean() + 8.0 * (p_broad * regret).sum(dim=-1).mean()

    # Pairwise differential Huber loss against the turn's true optimal move, weighted 4x on close rivals!
    pred_best = pred_eq_mat.gather(1, best_idx)  # [B, 1]
    pred_delta = pred_best - pred_eq_mat  # [B, M]
    true_delta = regret  # [B, M] >= 0

    rival_w = (1.0 + 3.5 * torch.exp(-true_delta / 0.035)) * valid_mat.float()
    diff_err = F.smooth_l1_loss(pred_delta, true_delta, reduction="none", beta=0.008)
    # Extra margin hinge if a suboptimal move is ranked higher than true best
    margin_target = torch.minimum(0.5 * true_delta, torch.full_like(true_delta, 0.015))
    hinge = F.relu(margin_target - pred_delta) * (1.0 + 15.0 * true_delta)

    pair_loss = 6.0 * ((diff_err + hinge) * rival_w).sum() / rival_w.sum().clamp(min=1.0)
    return expected_pr_loss + pair_loss


def train_phase1_unified_with_aux21(
    model: nn.Module,
    is_qat_arch: bool,
    r28_gpu: torch.Tensor,
    g88_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    r21_gpu: torch.Tensor,
    sw_gpu: torch.Tensor,
    epochs: int = 38,
    qat_freeze_epoch: int = 28,
    batch_size: int = 8192,
    lr: float = 2.8e-3,
    label: str = "",
) -> float:
    """Phase 1: Train shared 808-table + EXT88 stem + unified trunk with 21-Roll Auxiliary Head!"""
    t0 = time.perf_counter()
    model = model.to(DEVICE)
    n = len(r28_gpu)
    sp = int(model.stem_pairs)
    bt = int(model.bottleneck)

    # For FP32 HybridNNUEFunnelNet, attach a temporary 21-roll auxiliary readout to `h0`
    fp32_aux21 = None if is_qat_arch else nn.Linear(sp, 21).to(DEVICE)
    loss_fn = BackgammonLoss(eq_mse_weight=1.1, eq_l1_weight=0.25)

    def build_opt(cur_lr: float, rem_epochs: int):
        embed_p, other_p = [], []
        params_iter = list(model.named_parameters())
        if fp32_aux21 is not None:
            params_iter += [(f"fp32_aux.{k}", v) for k, v in fp32_aux21.named_parameters()]
        for pname, p in params_iter:
            if not p.requires_grad:
                continue
            if "embed" in pname or "bn" in pname or "bias" in pname:
                embed_p.append(p)
            else:
                other_p.append(p)
        o = torch.optim.AdamW(
            [{"params": other_p, "weight_decay": 4e-5}, {"params": embed_p, "weight_decay": 1e-6}],
            lr=cur_lr,
        )
        st = (n + batch_size - 1) // batch_size
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=max(1, rem_epochs * st), eta_min=cur_lr * 0.03)
        return o, sc

    opt, sched = build_opt(lr, epochs)

    for ep in range(1, epochs + 1):
        if is_qat_arch and ep == qat_freeze_epoch:
            model.eval()
            model.freeze_bn_for_qat()
            opt, sched = build_opt(lr * 0.25, epochs - ep + 1)
            print(f"    [{label}_p1] Activated Fixed-Scale QAT (int16 stem + uint8*int8 STE) at epoch {ep}!", flush=True)

        model.train()
        perm = torch.randperm(n, device=DEVICE)
        ep_loss = 0.0
        nb = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 128:
                continue
            opt.zero_grad(set_to_none=True)
            rx = r28_gpu[idx]
            gx = g88_gpu[idx].float()
            w_b = sw_gpu[idx]

            if is_qat_arch:
                logits, pred_r21 = model(rx, gx, return_aux21=True)
            else:
                acc = model.embed(rx.long()) + model.glob_fc(gx)
                acc = model.stem_bn(acc)
                u0, v0 = acc.chunk(2, dim=-1)
                h0 = F.relu(u0) * v0
                logits = model.branch.forward_from_h0(h0)
                pred_r21 = fp32_aux21(h0)

            l_main = loss_fn(logits, q6_gpu[idx].float(), eq_gpu[idx], w_b)
            target_r21 = r21_gpu[idx].float()
            # Auxiliary 21-roll equity + per-board centered roll-volatility loss
            r21_mse = ((pred_r21 - target_r21) ** 2).mean(dim=-1)
            pred_cent = pred_r21 - pred_r21.mean(dim=-1, keepdim=True)
            targ_cent = target_r21 - target_r21.mean(dim=-1, keepdim=True)
            r21_vol = ((pred_cent - targ_cent) ** 2).mean(dim=-1)
            l_aux = ((0.25 * r21_mse + 0.45 * r21_vol) * w_b).sum() / w_b.sum()

            loss = l_main + l_aux
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += float(loss.detach())
            nb += 1

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"    [{label}_p1] ep {ep:2d}/{epochs} | loss={ep_loss/max(1,nb):.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    model.eval()
    return time.perf_counter() - t0


@torch.no_grad()
def precompute_h0_all(
    multi_model: nn.Module,
    is_qat_arch: bool,
    r28_gpu: torch.Tensor,
    g88_gpu: torch.Tensor,
    chunk: int = 65536,
) -> torch.Tensor:
    multi_model.eval()
    n = len(r28_gpu)
    sp = int(multi_model.stem_pairs)
    out = torch.empty((n, sp), dtype=torch.float16, device=DEVICE)
    if not is_qat_arch:
        e_f, w_g, b0 = multi_model.fused_hybrid_stem()
        e_f = e_f.to(DEVICE)
        w_g = w_g.to(DEVICE)
        b0 = b0.to(DEVICE)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        if is_qat_arch:
            h = multi_model.compute_h0(r28_gpu[s:e], g88_gpu[s:e].float())
        else:
            acc = F.embedding_bag(r28_gpu[s:e].long(), e_f, mode="sum") + F.linear(g88_gpu[s:e].float(), w_g, b0)
            u0, v0 = acc.chunk(2, dim=-1)
            h = F.relu(u0) * v0
        out[s:e] = h.half()
    return out


def train_phase2_20heads_on_h0(
    multi_model: nn.Module,
    is_qat_arch: bool,
    h0_gpu: torch.Tensor,
    reg20_gpu: torch.Tensor,
    sf_gpu: torch.Tensor,
    ex_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    r21_gpu: torch.Tensor,
    sw_gpu: torch.Tensor,
    epochs: int = 22,
    lr: float = 8.5e-4,
    label: str = "",
) -> float:
    """Phase 2: Specialize all 20 heads on frozen h0 using optimal GPW + 21-roll aux loss."""
    t0 = time.perf_counter()
    multi_model = multi_model.to(DEVICE)
    loss_fn = BackgammonLoss(eq_mse_weight=1.15, eq_l1_weight=0.25)
    is_ord_pool = (reg20_gpu <= 12) & (ex_gpu < 13)

    for k in range(20):
        branch = multi_model.experts[k]
        in_reg = (reg20_gpu == k) | (ex_gpu == k)
        in_idx = torch.nonzero(in_reg, as_tuple=False).squeeze(1)

        if k <= 12:
            out_pool = torch.nonzero(is_ord_pool & (~in_reg), as_tuple=False).squeeze(1)
            gpw = OPTIMAL_PAIR_GPW[k]
            n_sage_in = int((in_reg & (sf_gpu == 1)).sum().item())
            base_w = sw_gpu[in_idx]
            if n_sage_in >= 25000:
                is_sage = sf_gpu[in_idx] == 1
                in_w = torch.where(is_sage, base_w * 8.5, base_w * 2.2)
            else:
                in_w = base_w * gpw
            n_ctx = min(len(out_pool), 450000)
            ctx_scale = 1.0
        else:
            out_pool = torch.nonzero(~in_reg, as_tuple=False).squeeze(1)
            is_sage = sf_gpu[in_idx] == 1
            in_w = torch.where(is_sage, sw_gpu[in_idx] * 8.5, sw_gpu[in_idx] * 0.7)
            n_ctx = min(len(out_pool), 130000)
            ctx_scale = 0.25

        n_sub_est = len(in_idx) + n_ctx
        bs = 2048 if n_sub_est < 240000 else 4096
        opt = torch.optim.AdamW(branch.parameters(), lr=lr, weight_decay=4e-5)
        steps = max(1, (n_sub_est + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps, eta_min=lr * 0.03)

        sub_idx = None
        sub_w = None
        for ep in range(epochs):
            if ep % 8 == 0:
                ctx_idx = out_pool[torch.randperm(len(out_pool), device=DEVICE)[:n_ctx]]
                sub_idx = torch.cat([in_idx, ctx_idx], dim=0)
                sub_w = torch.cat([in_w, sw_gpu[ctx_idx] * ctx_scale], dim=0)
            n_sub = len(sub_idx)
            branch.train()
            perm = torch.randperm(n_sub, device=DEVICE)
            for s in range(0, n_sub, bs):
                ps = perm[s : s + bs]
                if len(ps) < 32:
                    continue
                ri = sub_idx[ps]
                wb = sub_w[ps]
                opt.zero_grad(set_to_none=True)
                hx = h0_gpu[ri].float()
                if is_qat_arch:
                    logits, pr21 = branch.forward_from_h0(hx, return_aux21=True)
                    tr21 = r21_gpu[ri].float()
                    p_c = pr21 - pr21.mean(dim=-1, keepdim=True)
                    t_c = tr21 - tr21.mean(dim=-1, keepdim=True)
                    l_aux = (0.30 * ((p_c - t_c) ** 2).mean(dim=-1) * wb).sum() / wb.sum()
                else:
                    logits = branch.forward_from_h0(hx)
                    l_aux = 0.0
                loss = loss_fn(logits, q6_gpu[ri].float(), eq_gpu[ri], wb) + l_aux
                loss.backward()
                opt.step()
                sched.step()
        branch.eval()

    multi_model.eval()
    dt = time.perf_counter() - t0
    print(f"    [{label}_p2] Specialized 20 heads on h0 in {dt:.1f}s!", flush=True)
    return dt


def train_phase3_joint_sibling_regret(
    multi_model: nn.Module,
    is_qat_arch: bool,
    sib_r28_gpu: torch.Tensor,
    sib_g88_gpu: torch.Tensor,
    turns_pack: dict[str, torch.Tensor],
    base_r28_gpu: torch.Tensor,
    base_g88_gpu: torch.Tensor,
    base_q6_gpu: torch.Tensor,
    base_eq_gpu: torch.Tensor,
    base_reg20_gpu: torch.Tensor,
    base_sw_gpu: torch.Tensor,
    epochs: int = 16,
    turn_batch: int = 768,
    lr_heads: float = 3.2e-4,
    lr_stem: float = 6.0e-5,
    label: str = "",
) -> float:
    """Phase 3: End-to-End All-Head + Stem Sibling-Regret & Cross-Boundary Calibration!
    Simultaneously optimizes:
      - Parent-routed 1-ply candidate ranking (and contact -> purerace transitions),
      - Canonical post-move-routed candidate ranking (eliminating the 21.4% cross-head seam
        and sharpening 2-ply/3-ply `evaluate_indexed_candidates_probs` leaf picks!),
      - Mixed base-corpus Sage rollout cardinal batches (preserving pure specialist rollout calibration!).
    """
    t0 = time.perf_counter()
    multi_model = multi_model.to(DEVICE)
    if not is_qat_arch:
        # Keep stem_bn running stats locked while fine-tuning stem + heads end-to-end
        multi_model.stem_bn.eval()

    stem_params, head_params = [], []
    for pname, p in multi_model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith("experts."):
            head_params.append(p)
        else:
            stem_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": lr_heads, "weight_decay": 3e-5},
            {"params": stem_params, "lr": lr_stem, "weight_decay": 1e-6},
        ]
    )

    cand_idx_all = turns_pack["cand_idx"]
    valid_all = turns_pack["valid"]
    canon_h_all = turns_pack["canon_head"]
    race_eq_all = turns_pack["race_eq"]
    par_h_all = turns_pack["parent_head"]
    true_eq_all = turns_pack["true_eq"]
    sib_q6_gpu = turns_pack["sib_q6"]
    sib_eq_gpu = turns_pack["sib_eq"]

    n_turns = len(cand_idx_all)
    n_base = len(base_r28_gpu)
    steps_per_ep = (n_turns + turn_batch - 1) // turn_batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr_heads * 0.04
    )
    card_loss_fn = BackgammonLoss(eq_mse_weight=1.15, eq_l1_weight=0.25)

    def compute_live_h0(rx: torch.Tensor, gx: torch.Tensor) -> torch.Tensor:
        if is_qat_arch:
            return multi_model.compute_h0(rx, gx)
        # Use frozen BN running mean/var (folded dynamically with live gamma/beta/weights!)
        e_f, w_g, b0 = multi_model.fused_hybrid_stem()
        acc = F.embedding_bag(rx.long(), e_f, mode="sum") + F.linear(gx, w_g, b0)
        u0, v0 = acc.chunk(2, dim=-1)
        return F.relu(u0) * v0

    def route_h0_experts(h0: torch.Tensor, head_ids: torch.Tensor) -> torch.Tensor:
        out = torch.empty((h0.shape[0], 6), dtype=h0.dtype, device=h0.device)
        for k in range(20):
            m = head_ids == k
            if m.any():
                out[m] = multi_model.experts[k].forward_from_h0(h0[m])
        return out

    for ep in range(1, epochs + 1):
        multi_model.train()
        if not is_qat_arch:
            multi_model.stem_bn.eval()
            # Also keep expert FusedBNLinear BNs in eval/folded mode so batch-size per expert doesn't jitter!
            for mod in multi_model.experts.modules():
                if isinstance(mod, nn.BatchNorm1d):
                    mod.eval()

        perm_t = torch.randperm(n_turns, device=DEVICE)
        ep_reg_loss = 0.0
        ep_card_loss = 0.0
        nb = 0

        for s in range(0, n_turns, turn_batch):
            t_sel = perm_t[s : s + turn_batch]
            B = len(t_sel)
            if B < 32:
                continue

            c_mat = cand_idx_all[t_sel]       # [B, M]
            v_mat = valid_all[t_sel]          # [B, M]
            ch_mat = canon_h_all[t_sel].long()  # [B, M], -1 if pure race
            req_mat = race_eq_all[t_sel]      # [B, M]
            teq_mat = true_eq_all[t_sel]      # [B, M]
            ph_vec = par_h_all[t_sel].long()  # [B]
            ph_mat = ph_vec.unsqueeze(1).expand_as(ch_mat)
            # If parent was somehow race (-1), fall back to candidate's canonical head
            ph_mat = torch.where(ph_mat >= 0, ph_mat, ch_mat)

            cont_valid = v_mat & (ch_mat >= 0)
            flat_pos = torch.nonzero(cont_valid.view(-1), as_tuple=False).squeeze(1)
            if len(flat_pos) < 32:
                continue

            flat_cidx = c_mat.view(-1)[flat_pos].long()
            flat_ch = ch_mat.view(-1)[flat_pos]
            flat_ph = ph_mat.view(-1)[flat_pos]

            opt.zero_grad(set_to_none=True)

            h0_sib = compute_live_h0(sib_r28_gpu[flat_cidx], sib_g88_gpu[flat_cidx].float())
            logits_canon = route_h0_experts(h0_sib, flat_ch)
            # Reuse identical predictions where parent_head == canon_head; only evaluate differing cross-head rows!
            same_h = flat_ph == flat_ch
            if same_h.all():
                logits_parent = logits_canon
            else:
                logits_parent = logits_canon.clone()
                diff_pos = torch.nonzero(~same_h, as_tuple=False).squeeze(1)
                logits_parent[diff_pos] = route_h0_experts(h0_sib[diff_pos], flat_ph[diff_pos])

            eq_canon_flat = logits6_to_equity(logits_canon)
            eq_parent_flat = logits6_to_equity(logits_parent)

            # Assemble full [B, M] equity matrices (filling pure-race siblings with exact `race_net` equity!)
            pred_canon_mat = req_mat.clone()
            pred_parent_mat = req_mat.clone()
            pred_canon_mat.view(-1)[flat_pos] = eq_canon_flat
            pred_parent_mat.view(-1)[flat_pos] = eq_parent_flat

            l_reg_parent = compute_turn_regret_loss(pred_parent_mat, teq_mat, v_mat)
            l_reg_canon = compute_turn_regret_loss(pred_canon_mat, teq_mat, v_mat)
            l_reg = 0.55 * l_reg_parent + 0.45 * l_reg_canon

            # Cardinal anchor on sibling probabilities + random base-corpus rollout batch (preserves specialist rollouts!)
            l_sib_card = 0.5 * (
                card_loss_fn(logits_canon, sib_q6_gpu[flat_cidx].float(), sib_eq_gpu[flat_cidx])
                + card_loss_fn(logits_parent, sib_q6_gpu[flat_cidx].float(), sib_eq_gpu[flat_cidx])
            )

            b_idx = torch.randint(0, n_base, (4096,), device=DEVICE)
            h0_base = compute_live_h0(base_r28_gpu[b_idx], base_g88_gpu[b_idx].float())
            logits_base = route_h0_experts(h0_base, base_reg20_gpu[b_idx].long())
            l_base_card = card_loss_fn(
                logits_base, base_q6_gpu[b_idx].float(), base_eq_gpu[b_idx], base_sw_gpu[b_idx]
            )

            loss = l_reg + 0.35 * l_sib_card + 0.55 * l_base_card
            loss.backward()
            torch.nn.utils.clip_grad_norm_(multi_model.parameters(), 2.0)
            opt.step()
            sched.step()

            ep_reg_loss += float(l_reg.detach())
            ep_card_loss += float(l_base_card.detach())
            nb += 1

        if ep == 1 or ep % 4 == 0 or ep == epochs:
            print(
                f"    [{label}_p3_sib] ep {ep:2d}/{epochs} | reg_loss={ep_reg_loss/max(1,nb):.4f} "
                f"| base_card={ep_card_loss/max(1,nb):.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    multi_model.eval()
    return time.perf_counter() - t0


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
    torch.manual_seed(20261225)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    assert (CORPUS_DIR / "manifest.json").exists(), f"Run build_gen2_sibling_corpus.py first! Missing {CORPUS_DIR}"

    t0 = time.perf_counter()
    print("=== Loading Stage 12 Gen-2 Multi-Ply & Sibling Corpus + Encoding EXT88 ===", flush=True)
    base_b = np.load(CORPUS_DIR / "base_boards.npy")
    base_p = np.load(CORPUS_DIR / "base_probs.npy")
    base_r21 = np.load(CORPUS_DIR / "base_roll21.npy")
    base_w = np.load(CORPUS_DIR / "base_weights.npy")
    base_sf = np.load(CORPUS_DIR / "base_sf.npy")
    base_ex = np.load(CORPUS_DIR / "base_ex.npy")
    base_reg20 = np.load(CORPUS_DIR / "base_reg20.npy")

    sib_b = np.load(CORPUS_DIR / "sib_boards.npy")
    sib_p = np.load(CORPUS_DIR / "sib_probs.npy")
    sib_r21 = np.load(CORPUS_DIR / "sib_roll21.npy")
    sib_reg20 = np.load(CORPUS_DIR / "sib_reg20.npy")
    sib_race1p_eq = np.load(CORPUS_DIR / "sib_race1p_eq.npy")
    turn_offsets = np.load(CORPUS_DIR / "turn_offsets.npy")
    parent_heads = np.load(CORPUS_DIR / "parent_heads.npy")

    # Encode RAW28 + EXT88 for base corpus
    base_r28_np = nn_arch_micro.encode_raw28_batch(base_b)
    base_g88_np = nn_arch_micro.encode_ext88_batch(base_b)

    # Encode RAW28 + EXT88 for all sibling boards (needed by Phase 3 turn gather!)
    sib_r28_np = nn_arch_micro.encode_raw28_batch(sib_b)
    sib_g88_np = nn_arch_micro.encode_ext88_batch(sib_b)

    # Dedup unique contact sibling boards (`sib_reg20 >= 0`) not already in base_b for Phase 1 & 2 pool!
    base_void = np.sort(boards_to_void26(base_b).copy())
    cont_sib_idx = np.flatnonzero(sib_reg20 >= 0)
    cs_sub = np.ascontiguousarray(sib_b[cont_sib_idx])
    cs_v = boards_to_void26(cs_sub).copy()
    _, uniq_local = np.unique(cs_v, return_index=True)
    uniq_local.sort()
    cand_global_idx = cont_sib_idx[uniq_local]
    is_new = ~np.isin(boards_to_void26(np.ascontiguousarray(sib_b[cand_global_idx])).copy(), base_void)
    new_sib_idx = cand_global_idx[is_new]

    all_r28 = np.concatenate([base_r28_np, sib_r28_np[new_sib_idx]], axis=0)
    all_g88 = np.concatenate([base_g88_np, sib_g88_np[new_sib_idx]], axis=0)
    all_p = np.concatenate([base_p, sib_p[new_sib_idx]], axis=0)
    all_r21 = np.concatenate([base_r21, sib_r21[new_sib_idx]], axis=0)
    all_w = np.concatenate([base_w, np.full(len(new_sib_idx), 1.25, dtype=np.float32)], axis=0)
    all_sf = np.concatenate([base_sf, np.full(len(new_sib_idx), 2, dtype=np.int8)], axis=0)
    all_ex = np.concatenate([base_ex, np.full(len(new_sib_idx), -1, dtype=np.int8)], axis=0)
    all_reg20 = np.concatenate([base_reg20, sib_reg20[new_sib_idx]], axis=0)
    n_base = len(base_b)
    del base_b, sib_b, base_r28_np, base_g88_np

    print(
        f"  Encoded EXT88 on {len(all_r28):,d} unique zero-leakage boards + {len(sib_r28_np):,d} turn candidates "
        f"in {time.perf_counter()-t0:.1f}s!",
        flush=True,
    )

    all_r28_gpu = torch.from_numpy(all_r28).to(DEVICE)
    all_g88_gpu = torch.from_numpy(all_g88).half().to(DEVICE)
    p_t = torch.from_numpy(all_p).to(DEVICE)
    all_q6_gpu = probs5_to_outcomes6(p_t).half()
    all_eq_gpu = probs5_equity(p_t)
    all_r21_gpu = torch.from_numpy(all_r21).to(DEVICE)
    del p_t, all_r28, all_g88, all_p, all_r21

    stem_w_np = np.where(
        (all_reg20 <= 12) & (all_ex < 13),
        np.where(all_sf == 1, 2.8, np.where(all_sf == 2, 1.45, 1.40)),
        0.35,
    ).astype(np.float32)
    stem_w_gpu = torch.from_numpy(stem_w_np).to(DEVICE)
    head_w_gpu = torch.from_numpy(all_w).to(DEVICE)
    sf_gpu = torch.from_numpy(all_sf).to(DEVICE)
    ex_gpu = torch.from_numpy(all_ex).to(DEVICE)
    reg20_gpu = torch.from_numpy(all_reg20).to(DEVICE)

    sib_r28_gpu = torch.from_numpy(sib_r28_np).to(DEVICE)
    sib_g88_gpu = torch.from_numpy(sib_g88_np).half().to(DEVICE)
    sib_p_t = torch.from_numpy(sib_p).to(DEVICE)
    sib_q6_gpu = probs5_to_outcomes6(sib_p_t).half()
    sib_eq_gpu = probs5_equity(sib_p_t)
    del sib_p_t, sib_r28_np, sib_g88_np, sib_p

    turns_pack = prepare_padded_turns(
        sib_q6_gpu, sib_eq_gpu, sib_reg20, sib_race1p_eq, turn_offsets, parent_heads
    )

    money_entries = load_money_entries()
    summary = {"n_unique_boards": int(len(all_r28_gpu)), "candidates": {}}

    # Train & evaluate our 3 speed-budget-frontier EXT88 Gen-2 models:
    #   1) FP32 (S=160, B=24, 2b, EXT88, 20H)
    #   2) FP32 (S=160, B=16, 2b, EXT88, 20H)
    #   3) HNQ1 QAT (S=256, B=48, 2b, EXT88, 20H) — 2x-3x deeper bottleneck in int16/int8!
    for name, is_qat, sp, bt in [
        ("s12_g2_fp32_s160_b24_e88", False, 160, 24),
        ("s12_g2_qat_s192_b32_e88",  True,  192, 32),
        ("s12_g2_qat_s256_b48_e88",  True,  256, 48),
        ("s12_g2_fp32_s160_b16_e88", False, 160, 16),
    ]:
        print(f"\n=== Training {name} (qat={is_qat}, S={sp}, B={bt}, 2b, EXT88, 20H) ===", flush=True)
        tc0 = time.perf_counter()
        if is_qat:
            uni = QATHybridFunnelNet(n_globals=88, stem_pairs=sp, bottleneck=bt, n_blocks=2)
        else:
            uni = HybridNNUEFunnelNet(n_globals=88, stem_pairs=sp, bottleneck=bt, n_blocks=2)

        train_phase1_unified_with_aux21(
            uni, is_qat, all_r28_gpu, all_g88_gpu, all_q6_gpu, all_eq_gpu, all_r21_gpu, stem_w_gpu,
            epochs=38, qat_freeze_epoch=28, batch_size=8192, lr=2.8e-3, label=name,
        )

        if is_qat:
            multi = SharedMultiHeadQATHybridFunnelNet.from_unified(uni, n_heads=20).to(DEVICE)
        else:
            multi = SharedMultiHeadHybridFunnelNet.from_unified(uni, n_heads=20).to(DEVICE)
        del uni

        h0_all = precompute_h0_all(multi, is_qat, all_r28_gpu, all_g88_gpu)
        train_phase2_20heads_on_h0(
            multi, is_qat, h0_all, reg20_gpu, sf_gpu, ex_gpu, all_q6_gpu, all_eq_gpu, all_r21_gpu, head_w_gpu,
            epochs=22, lr=8.5e-4, label=name,
        )
        del h0_all
        torch.cuda.empty_cache()

        # Check pre-Phase-3 vs post-Phase-3 PR!
        pre_p3_path = MODELS_OUT / f"{name}_prep3.hnfl"
        if is_qat:
            export_hnq1(multi, pre_p3_path)
        else:
            export_hnfl(multi, pre_p3_path)
        m1_pre = eval_money_janowski_quick(race_hnfl, pre_p3_path, sp, "1ply", money_entries)
        print(f"    [{name} Pre-Phase3] 1-ply (Janowski): Total={m1_pre['total_pr']:.3f} (Chk={m1_pre['checker_pr']:.3f}, Cube={m1_pre['cube_pr']:.3f}) | {m1_pre['by_plan']}", flush=True)

        train_phase3_joint_sibling_regret(
            multi, is_qat,
            sib_r28_gpu, sib_g88_gpu, turns_pack,
            all_r28_gpu[:n_base], all_g88_gpu[:n_base], all_q6_gpu[:n_base],
            all_eq_gpu[:n_base], reg20_gpu[:n_base], head_w_gpu[:n_base],
            epochs=16, turn_batch=768, lr_heads=3.0e-4, lr_stem=5.0e-5, label=name,
        )

        out_path = MODELS_OUT / f"{name}.hnfl"
        if is_qat:
            export_hnq1(multi, out_path)
        else:
            export_hnfl(multi, out_path)
        del multi
        torch.cuda.empty_cache()

        dt_train = round(time.perf_counter() - tc0, 1)
        kb = round(out_path.stat().st_size / 1024.0, 1)
        roll = eval_rollout_benchmarks_hybrid(race_hnfl, out_path)
        m1 = eval_money_janowski_quick(race_hnfl, out_path, sp, "1ply", money_entries)
        # Keep whichever checkpoint (pre-P3 or post-P3) achieved lower 1-ply Total PR, and evaluate 2-ply + 7-level speeds!
        best_path = out_path
        if m1_pre["total_pr"] < m1["total_pr"]:
            print(f"    (Note: Pre-P3 {m1_pre['total_pr']:.3f} < Post-P3 {m1['total_pr']:.3f}; keeping better checkpoint)", flush=True)
            best_path = pre_p3_path
            m1 = m1_pre
            roll = eval_rollout_benchmarks_hybrid(race_hnfl, best_path)

        m2 = eval_money_janowski_quick(race_hnfl, best_path, sp, "2ply", money_entries)
        sp7 = benchmark_7levels_quick(race_hnfl, best_path, sp, money_entries)

        print(f"  => {best_path.name} ({kb} KB, train={dt_train}s) | Rollouts={roll}", flush=True)
        print(f"     1-ply (Janowski): Total={m1['total_pr']:.3f} (Chk={m1['checker_pr']:.3f}, Cube={m1['cube_pr']:.3f}, Blund={m1['blunders']}) | {m1['by_plan']}", flush=True)
        print(f"     2-ply (Janowski): Total={m2['total_pr']:.3f} (Chk={m2['checker_pr']:.3f}, Cube={m2['cube_pr']:.3f}, Blund={m2['blunders']}) | 16T={m2['elapsed_16t_s']:.2f}s | {m2['by_plan']}", flush=True)
        print(f"     Higher Speeds   : { {k: v['speedup'] for k, v in sp7.items()} }", flush=True)

        summary["candidates"][name] = {
            "best_file": best_path.name,
            "kb": kb,
            "train_s": dt_train,
            "pre_p3_1ply_janowski": m1_pre,
            "rollouts": roll,
            "money_1ply_janowski": m1,
            "money_2ply_janowski": m2,
            "higher_speeds": sp7,
        }
        (EXP_DIR / "artifacts" / "stage12_gen2_shootout.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
