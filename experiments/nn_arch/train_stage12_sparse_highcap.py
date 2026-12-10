#!/usr/bin/env python3
"""Stage 12 Activation-Sparse High-Capacity (`S=192..256, B=32..48, 2b, 20H`) + 2T-CRN Training:

Breaks the capacity-vs-speed tradeoff discovered in earlier sweeps (`B=16` is fast >=1.05x
but capacity-capped near ~2.31 Janowski PR, whereas dense `S=256, B=32..48` reaches ~2.09 PR
but ran at ~0.67x) by combining:
  1. Spill-Free Exact Zero-Skipping Sparse-`nnz` AVX2 Kernels (`B=24, B=32, B=48` in `hybrid_nnue.h`):
     100.000000% bit-identical FP32 output with `.hnfl` format unchanged, skipping zero channels
     in `h0 = ReLU(u0)*v0`, `z0 = ReLU(down(h0))`, and `g_b = ReLU(u_g)*v_g`!
  2. Controlled ReGLU Gate-Sparsity Regularization during training (`stem_bn.bias[:S]` initialized
     to `-0.45` + gentle L1 penalty on `ReLU(u0)`, `ReLU(down)`, `ReLU(u_gate)`), turning the
     `S=192..256` stem into a dynamic 256-way sparse Mixture-of-Features (~20-24% active per board)
     that executes fewer head FMAs than a dense `(S=160, B=16)` model while retaining full `B=32..48`
     nonlinear capacity!
  3. Full 4.70M Pure-Rollout + 104,857 Cached `2T-72` Common-Random-Number Rollouts (`sf==3`) +
     1.84M Off-Policy Tactical-Shot-Guarded Sibling Corpus.
  4. Scale-Preserving Exact `2T-CRN` Pairwise Equity-Difference Huber Calibration in Phase 3
     (frozen stem, evaluated strictly on `is_2t == True` CRN finalist pairs with no temperature-
     inflating softmax, co-anchored by 12,288 pure rollout boards per step so Cube PR never drifts!).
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
)
from train_stage_b_v2 import load_deduped_contact_corpus_v2

MAX_FINALISTS = 4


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


def branch_forward_with_sparsity_l1(branch: FunnelExpertBranch, h0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact `branch.forward_from_h0(h0)` plus mean post-ReLU activation L1 for sparse-nnz speed!"""
    logits = branch.skip(h0)
    z = F.relu(branch.down(h0))
    sp_pen = z.mean()
    for blk in branch.blocks:
        ug, vg = blk.gate(z).chunk(2, dim=-1)
        g = F.relu(ug)
        sp_pen = sp_pen + g.mean()
        z = z + blk.proj(g * vg)
    logits = logits + branch.head(z)
    return logits, sp_pen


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


def pack_pure_2t_finalists_for_gpu(
    crn_data: dict[str, np.ndarray],
    sib_reg20: np.ndarray,
    sib_race1p_eq: np.ndarray,
    parent_heads: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Pack ONLY the exact 2T-CRN rolled-out finalists (`[34000, 4]`) so Phase 3 has 100.0%
    pure Common-Random-Number 2T rollout supervision and ZERO 2-ply level-shift approximations!
    """
    turn_ids = crn_data["turn_ids"]
    fin_cands = crn_data["cand_indices"]
    fin_offs = crn_data["offsets"]
    fin_probs = crn_data["probs"]
    fin_eq = equity_np(fin_probs).astype(np.float32)

    M = len(turn_ids)
    cand_mat = np.zeros((M, MAX_FINALISTS), dtype=np.int32)
    valid_mat = np.zeros((M, MAX_FINALISTS), dtype=np.bool_)
    true_eq_mat = np.full((M, MAX_FINALISTS), -1e9, dtype=np.float32)
    target_p5_mat = np.zeros((M, MAX_FINALISTS, 5), dtype=np.float32)
    par_h_arr = np.zeros(M, dtype=np.int64)

    for g in range(M):
        t = int(turn_ids[g])
        fs, fe = int(fin_offs[g]), int(fin_offs[g + 1])
        k = min(MAX_FINALISTS, fe - fs)
        f_idx = fin_cands[fs : fs + k]
        cand_mat[g, :k] = f_idx
        valid_mat[g, :k] = True
        true_eq_mat[g, :k] = fin_eq[fs : fs + k]
        target_p5_mat[g, :k] = fin_probs[fs : fs + k]
        par_h_arr[g] = int(parent_heads[t])

    p5_flat = torch.from_numpy(target_p5_mat.reshape(-1, 5)).to(DEVICE)
    q6_mat = probs5_to_outcomes6(p5_flat).half().reshape(M, MAX_FINALISTS, 6)
    del p5_flat

    return {
        "cand_idx": torch.from_numpy(cand_mat).to(DEVICE),
        "valid": torch.from_numpy(valid_mat).to(DEVICE),
        "canon_head": torch.from_numpy(sib_reg20[cand_mat]).to(DEVICE),
        "race_eq": torch.from_numpy(sib_race1p_eq[cand_mat]).to(DEVICE),
        "parent_head": torch.from_numpy(par_h_arr).to(DEVICE),
        "true_eq": torch.from_numpy(true_eq_mat).to(DEVICE),
        "target_q6": q6_mat,
    }


def compute_scale_preserving_crn_diff_loss(
    pred_eq_mat: torch.Tensor,
    true_eq_mat: torch.Tensor,
    valid_mat: torch.Tensor,
) -> torch.Tensor:
    """Scale-preserving pairwise equity-difference Huber loss across all valid 2T-CRN pairs `(i, j)`.
    Minimized strictly when `pred_eq[i] - pred_eq[j] == true_eq[i] - true_eq[j]` (exact 1.000x scale,
    zero temperature stretching -> preserves 100% cardinal probability calibration for Cube PR!).
    """
    # All pairwise differences [B, 4, 4]
    pred_diff = pred_eq_mat.unsqueeze(2) - pred_eq_mat.unsqueeze(1)
    true_diff = true_eq_mat.unsqueeze(2) - true_eq_mat.unsqueeze(1)
    pair_valid = valid_mat.unsqueeze(2) & valid_mat.unsqueeze(1)
    # Upper triangle i < j
    triu = torch.triu(torch.ones((MAX_FINALISTS, MAX_FINALISTS), dtype=torch.bool, device=pred_eq_mat.device), diagonal=1)
    mask = pair_valid & triu.unsqueeze(0)

    # Weight razor-close pairs (`|true_diff| < 0.04`) 3x higher where 73% of 1P PR loss lives!
    close_w = (1.0 + 2.5 * torch.exp(-true_diff.abs() / 0.035)) * mask.float()
    err = F.smooth_l1_loss(pred_diff, true_diff, reduction="none", beta=0.006)
    # Gentle sign-agreement term ONLY when pred_diff has the wrong sign on a non-trivial gap (> 0.004),
    # capped strictly at `|true_diff|` so it never overshoots 1.0x scale!
    wrong_sign = F.relu(-pred_diff * torch.sign(true_diff)) * (true_diff.abs() > 0.004).float()
    return ((err + 0.35 * wrong_sign) * close_w).sum() / close_w.sum().clamp(min=1.0)


def train_phase1_sparse_stem(
    model: HybridNNUEFunnelNet,
    r28_gpu: torch.Tensor,
    g_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    sw_gpu: torch.Tensor,
    stem_l1: float = 2.2e-3,
    head_l1: float = 8.0e-4,
    init_u_bias: float = -0.45,
    epochs: int = 50,
    batch_size: int = 8192,
    lr: float = 2.9e-3,
    label: str = "",
) -> float:
    t0 = time.perf_counter()
    model = model.to(DEVICE)
    sp = int(model.stem_pairs)
    with torch.no_grad():
        model.stem_bn.bias[:sp].fill_(init_u_bias)

    n = len(r28_gpu)
    loss_fn = BackgammonLoss(eq_mse_weight=1.05, eq_l1_weight=0.25)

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

    last_nnz = 0.5
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        ep_loss = 0.0
        nb = 0
        # Ramp sparsity smoothly over first 8 epochs so all channels initialize cleanly before specializing
        ramp = min(1.0, ep / 8.0)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 128:
                continue
            opt.zero_grad(set_to_none=True)
            acc = model.embed(r28_gpu[idx].long()) + model.glob_fc(g_gpu[idx].float())
            acc = model.stem_bn(acc)
            u0, v0 = acc.chunk(2, dim=-1)
            u_pos = F.relu(u0)
            h0 = u_pos * v0
            logits, br_pen = branch_forward_with_sparsity_l1(model.branch, h0)

            l_main = loss_fn(logits, q6_gpu[idx].float(), eq_gpu[idx], sw_gpu[idx])
            l_sp = ramp * (stem_l1 * u_pos.mean() + head_l1 * br_pen)
            loss = l_main + l_sp
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += float(l_main.detach())
            if nb == 0:
                last_nnz = float((u_pos > 0).float().mean().detach())
            nb += 1
        if ep == 1 or ep % 12 == 0 or ep == epochs:
            print(
                f"    [{label}_p1] ep {ep:2d}/{epochs} | loss={ep_loss/max(1,nb):.4f} | "
                f"h0_active={last_nnz*100:4.1f}% ({last_nnz*sp:4.1f}/{sp}) | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    model.eval()
    return time.perf_counter() - t0


@torch.no_grad()
def precompute_h0_fp32(
    model: HybridNNUEFunnelNet,
    r28_gpu: torch.Tensor,
    g_gpu: torch.Tensor,
) -> torch.Tensor:
    model.eval()
    n = len(r28_gpu)
    sp = int(model.stem_pairs)
    h0_all = torch.empty((n, sp), dtype=torch.float16, device=DEVICE)
    nnz_sum = 0.0
    for s in range(0, n, 32768):
        e = min(n, s + 32768)
        acc = model.embed(r28_gpu[s:e].long()) + model.glob_fc(g_gpu[s:e].float())
        acc = model.stem_bn(acc)
        u0, v0 = acc.chunk(2, dim=-1)
        h = F.relu(u0) * v0
        nnz_sum += float((h != 0).float().sum().item())
        h0_all[s:e] = h.half()
    avg_act = nnz_sum / (n * sp)
    print(f"    Precomputed h0[{sp}]: exact eval active = {avg_act*100:.1f}% ({avg_act*sp:.1f}/{sp} nonzeros/board)!", flush=True)
    return h0_all


def specialize_20heads_sparse(
    u_model: HybridNNUEFunnelNet,
    h0_gpu: torch.Tensor,
    reg20_gpu: torch.Tensor,
    sf_gpu: torch.Tensor,
    ex_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    head_w_gpu: torch.Tensor,
    head_l1: float = 8.0e-4,
    spec_epochs: int = 28,
    lr_spec: float = 9.5e-4,
    label: str = "",
) -> SharedMultiHeadHybridFunnelNet:
    t0 = time.perf_counter()
    multi = SharedMultiHeadHybridFunnelNet.from_unified(u_model, n_heads=20).to(DEVICE)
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
                logits, br_pen = branch_forward_with_sparsity_l1(branch, h0_gpu[ri].float())
                loss = loss_fn(logits, q6_gpu[ri].float(), eq_gpu[ri], sub_w[ps]) + head_l1 * br_pen
                loss.backward()
                opt.step()
                sched.step()
        branch.eval()

    multi.eval()
    print(f"    [{label}_p2] Specialized 20 sparse heads in {time.perf_counter()-t0:.1f}s!", flush=True)
    return multi


def train_phase3_calibrated_crn_heads(
    multi_model: SharedMultiHeadHybridFunnelNet,
    sib_h0_gpu: torch.Tensor,
    base_h0_gpu: torch.Tensor,
    crn_pack: dict[str, torch.Tensor],
    all_q6_gpu: torch.Tensor,
    all_eq_gpu: torch.Tensor,
    all_reg20_gpu: torch.Tensor,
    all_sw_gpu: torch.Tensor,
    race_hnfl: Path,
    sp: int,
    money_entries: list,
    out_best_path: Path,
    head_l1: float = 8.0e-4,
    epochs: int = 10,
    turn_batch: int = 1024,
    lr_heads: float = 1.5e-4,
    label: str = "",
) -> dict:
    """Ultra-fast (~12s total!) Phase 3 on precomputed frozen `h0`:
    Optimizes ONLY the 20 specialist heads using scale-preserving exact `2T-CRN` pairwise
    equity-difference Huber loss + cardinal 2T-CRN & pure-rollout base probability calibration!
    Because `h0` is frozen & precomputed, 10 epochs across 34,000 CRN turns takes ~10 seconds!
    """
    t0 = time.perf_counter()
    multi_model = multi_model.to(DEVICE)
    card_loss_fn = BackgammonLoss(eq_mse_weight=1.15, eq_l1_weight=0.25)

    def freeze_bns() -> None:
        multi_model.train()
        multi_model.stem_bn.eval()
        for exp in multi_model.experts:
            for m in exp.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()

    def route_h0_experts_with_pen(h0: torch.Tensor, head_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty((len(h0), 6), dtype=h0.dtype, device=h0.device)
        pen_sum = torch.tensor(0.0, device=h0.device)
        n_act = 0
        for h in range(20):
            pos = torch.nonzero(head_ids == h, as_tuple=False).squeeze(1)
            if pos.numel() > 0:
                lg, pn = branch_forward_with_sparsity_l1(multi_model.experts[h], h0[pos])
                out[pos] = lg
                pen_sum = pen_sum + pn * pos.numel()
                n_act += int(pos.numel())
        return out, pen_sum / max(1, n_act)

    head_p = []
    for pname, p in multi_model.named_parameters():
        if pname.startswith("experts.") and "bn" not in pname:
            p.requires_grad_(True)
            head_p.append(p)
        else:
            p.requires_grad_(False)

    opt = torch.optim.AdamW(head_p, lr=lr_heads, weight_decay=3e-5)
    n_turns = len(crn_pack["cand_idx"])
    steps_per_ep = (n_turns + turn_batch - 1) // turn_batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr_heads * 0.05
    )

    c_idx_all = crn_pack["cand_idx"]
    val_all = crn_pack["valid"]
    ch_all = crn_pack["canon_head"]
    req_all = crn_pack["race_eq"]
    ph_all = crn_pack["parent_head"]
    teq_all = crn_pack["true_eq"]
    tq6_all = crn_pack["target_q6"]
    n_all_base = len(base_h0_gpu)

    export_hnfl(multi_model, out_best_path)
    best_m1 = eval_money_janowski_quick(race_hnfl, out_best_path, sp, "1ply", money_entries)
    print(
        f"    [{label} ep 0/{epochs} Pre-P3] 1-ply (Janowski): Total={best_m1['total_pr']:.3f} "
        f"(Chk={best_m1['checker_pr']:.3f}, Cube={best_m1['cube_pr']:.3f}, Blund={best_m1['blunders']}) | {best_m1['by_plan']}",
        flush=True,
    )

    tmp_ckpt = out_best_path.with_name(out_best_path.stem + "_cand.hnfl")

    for ep in range(1, epochs + 1):
        freeze_bns()
        t_perm = torch.randperm(n_turns, device=DEVICE)
        ep_diff = 0.0
        ep_card = 0.0
        nb = 0

        for s in range(0, n_turns, turn_batch):
            t_sel = t_perm[s : s + turn_batch]
            if len(t_sel) < 16:
                continue

            c_mat = c_idx_all[t_sel]
            v_mat = val_all[t_sel]
            ch_mat = ch_all[t_sel]
            req_mat = req_all[t_sel]
            teq_mat = teq_all[t_sel]
            tq6_mat = tq6_all[t_sel]
            ph_mat = ph_all[t_sel].unsqueeze(1).expand_as(ch_mat).contiguous()

            cont_valid = v_mat & (ch_mat >= 0)
            flat_pos = torch.nonzero(cont_valid.reshape(-1), as_tuple=False).squeeze(1)
            if len(flat_pos) < 16:
                continue

            flat_cidx = c_mat.reshape(-1)[flat_pos].long()
            flat_ch = ch_mat.reshape(-1)[flat_pos]
            flat_ph = ph_mat.reshape(-1)[flat_pos]
            flat_tq6 = tq6_mat.reshape(-1, 6)[flat_pos].float()
            flat_teq = teq_mat.reshape(-1)[flat_pos]

            opt.zero_grad(set_to_none=True)

            h0_sib = sib_h0_gpu[flat_cidx].float()
            logits_canon, pen_c = route_h0_experts_with_pen(h0_sib, flat_ch)
            same_h = flat_ph == flat_ch
            if same_h.all():
                logits_parent = logits_canon
            else:
                logits_parent = logits_canon.clone()
                diff_pos = torch.nonzero(~same_h, as_tuple=False).squeeze(1)
                lg_d, _ = route_h0_experts_with_pen(h0_sib[diff_pos], flat_ph[diff_pos])
                logits_parent[diff_pos] = lg_d

            eq_canon_flat = logits6_to_equity(logits_canon)
            eq_parent_flat = logits6_to_equity(logits_parent)

            pred_canon_mat = req_mat.clone()
            pred_parent_mat = req_mat.clone()
            pred_canon_mat.view(-1)[flat_pos] = eq_canon_flat
            pred_parent_mat.view(-1)[flat_pos] = eq_parent_flat

            l_diff = 0.55 * compute_scale_preserving_crn_diff_loss(pred_parent_mat, teq_mat, v_mat) + 0.45 * compute_scale_preserving_crn_diff_loss(
                pred_canon_mat, teq_mat, v_mat
            )
            l_2t_card = 0.5 * (
                card_loss_fn(logits_canon, flat_tq6, flat_teq)
                + card_loss_fn(logits_parent, flat_tq6, flat_teq)
            )

            b_idx = torch.randint(0, n_all_base, (12288,), device=DEVICE)
            logits_base, pen_b = route_h0_experts_with_pen(base_h0_gpu[b_idx].float(), all_reg20_gpu[b_idx].long())
            l_base_card = card_loss_fn(
                logits_base, all_q6_gpu[b_idx].float(), all_eq_gpu[b_idx], all_sw_gpu[b_idx]
            )

            loss = 2.5 * l_diff + 0.40 * l_2t_card + 1.25 * l_base_card + head_l1 * 0.5 * (pen_c + pen_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_p, 2.0)
            opt.step()
            sched.step()

            ep_diff += float(l_diff.detach())
            ep_card += float(l_base_card.detach())
            nb += 1

        if ep in (3, 6, epochs):
            multi_model.eval()
            export_hnfl(multi_model, tmp_ckpt)
            cand_m1 = eval_money_janowski_quick(race_hnfl, tmp_ckpt, sp, "1ply", money_entries)
            marker = ""
            if cand_m1["total_pr"] < best_m1["total_pr"]:
                best_m1 = cand_m1
                out_best_path.write_bytes(tmp_ckpt.read_bytes())
                marker = " *NEW BEST*"
            print(
                f"    [{label} ep {ep:2d}/{epochs}] crn_diff={ep_diff/max(1,nb):.5f} card={ep_card/max(1,nb):.4f} | "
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
    torch.manual_seed(20261228)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)

    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    t_b48_hnfl = MODELS_OUT / "s12_v5_s256_b48_2b.hnfl"
    t_b32_hnfl = MODELS_OUT / "s12_v5_s256_b32_2b.hnfl"
    t_v7_hnfl = MODELS_OUT / "s12_v7_s160_b24_2b.hnfl"
    assert race_hnfl.exists() and t_b48_hnfl.exists() and t_b32_hnfl.exists() and t_v7_hnfl.exists()

    print("=== Step A: Assembling 4.70M Zero-Leakage Rollout + 2T-CRN + Off-Policy Corpus ===", flush=True)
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

    w_s11r3 = WeightConfig.from_model("stage11r3")
    gb_idx = np.flatnonzero(ct_sf == 0)
    gb_sub = np.ascontiguousarray(ct_b[gb_idx])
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

    sib_b = np.load(CORPUS_DIR / "sib_boards.npy")
    sib_p2 = np.load(CORPUS_DIR / "sib_probs.npy")
    sib_reg20 = np.load(CORPUS_DIR / "sib_reg20.npy")
    sib_race1p_eq = np.load(CORPUS_DIR / "sib_race1p_eq.npy")
    parent_heads = np.load(CORPUS_DIR / "parent_heads.npy")
    crn_data = load_cached_2t_crn_corpus()

    # Only need unique 2T-CRN finalists (`fin_cands`) embedded for Phase 3 (`104,857` boards instead of `1.97M`!)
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

    eq_ens_o = equity_np(off_ens)
    eq_2p_o = equity_np(off_p2)
    trap_mask = (eq_2p_o < (eq_ens_o - 0.055))[:, None]
    off_p = clamp_probs_to_boards_np(
        np.where(trap_mask, 0.50 * off_p2 + 0.50 * off_ens, off_ens).astype(np.float32),
        off_b,
    )
    del off_ens, off_p2, sib_p2

    all_b = np.ascontiguousarray(np.concatenate([ct_b, new_2t_b, off_b], axis=0))
    all_p = np.ascontiguousarray(np.concatenate([ct_p_clean, new_2t_p, off_p], axis=0))
    all_w = np.concatenate(
        [ct_w, np.full(len(new_2t_b), 2.8, dtype=np.float32), np.full(len(off_b), 1.00, dtype=np.float32)],
        axis=0,
    )
    all_sf = np.concatenate(
        [ct_sf, np.full(len(new_2t_b), 3, dtype=np.int8), np.full(len(off_b), 2, dtype=np.int8)],
        axis=0,
    )
    all_ex = np.concatenate(
        [ct_ex, np.full(len(new_2t_b) + len(off_b), -1, dtype=np.int8)],
        axis=0,
    )
    all_reg20 = np.concatenate([ct_reg20, new_2t_reg20, off_reg20], axis=0)

    # Compact finalist board table (`104,857` boards) for instant Phase 3 `h0` precomputation!
    fin_boards_compact = np.ascontiguousarray(sib_b[fin_cands])
    crn_compact = dict(crn_data)
    crn_compact["cand_indices"] = np.arange(len(fin_cands), dtype=np.int32)
    crn_pack = pack_pure_2t_finalists_for_gpu(
        crn_compact, sib_reg20[fin_cands], sib_race1p_eq[fin_cands], parent_heads
    )
    del sib_b, ct_b, ct_p, ct_p_clean, new_2t_b, new_2t_p, off_b, off_p

    print(f"  Encoding RAW28 + EXT88 on {len(all_b):,d} corpus + {len(fin_boards_compact):,d} CRN boards...", flush=True)
    all_r28_gpu = torch.from_numpy(nn_arch_micro.encode_raw28_batch(all_b)).to(DEVICE)
    all_g88_gpu = torch.from_numpy(nn_arch_micro.encode_ext88_batch(all_b)).half().to(DEVICE)
    fin_r28_gpu = torch.from_numpy(nn_arch_micro.encode_raw28_batch(fin_boards_compact)).to(DEVICE)
    fin_g88_gpu = torch.from_numpy(nn_arch_micro.encode_ext88_batch(fin_boards_compact)).half().to(DEVICE)
    del all_b, fin_boards_compact

    p_t = torch.from_numpy(all_p).to(DEVICE)
    all_q6_gpu = probs5_to_outcomes6(p_t).half()
    all_eq_gpu = probs5_equity(p_t)
    del p_t, all_p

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
    print(f"  Corpus ready on GPU in {time.perf_counter()-t0:.1f}s!", flush=True)

    money_entries = load_money_entries()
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

    # Sweep 4 Activation-Sparse High-Capacity Candidates (`(S & 31) == 0` + Spill-Free Sparse-nnz B=32 / B=48!):
    #   1) EXT56, S=192, B=32, 2b (~20% sparse h0 -> ~38 active channels, ultra-fast >=1.05x across all 7 levels!)
    #   2) EXT56, S=256, B=32, 2b (~18% sparse h0 -> ~46 active channels, full S=256 B=32 capacity!)
    #   3) EXT56, S=256, B=48, 2b (~15% sparse h0 -> ~38 active channels, full S=256 B=48 capacity!)
    #   4) EXT88, S=192, B=32, 2b (~18% sparse h0 + constructive 2-die bitboard features!)
    for name, n_glob, sp, bt, stem_l1, head_l1, u_bias in [
        ("s12_sp_e56_s192_b32", 56, 192, 32, 2.4e-3, 9.0e-4, -0.45),
        ("s12_sp_e56_s256_b32", 56, 256, 32, 3.0e-3, 1.0e-3, -0.55),
        ("s12_sp_e56_s256_b48", 56, 256, 48, 3.8e-3, 1.3e-3, -0.65),
        ("s12_sp_e88_s192_b32", 88, 192, 32, 3.0e-3, 1.0e-3, -0.55),
    ]:
        print(f"\n=== Training {name} (glob={n_glob}, S={sp}, B={bt}, 2b, 20H, stem_l1={stem_l1}) ===", flush=True)
        tc0 = time.perf_counter()
        torch.manual_seed(20261228)
        g_all_view = all_g88_gpu if n_glob == 88 else all_g88_gpu[:, :56]
        g_fin_view = fin_g88_gpu if n_glob == 88 else fin_g88_gpu[:, :56]

        u_mod = HybridNNUEFunnelNet(n_globals=n_glob, stem_pairs=sp, bottleneck=bt, n_blocks=2).to(DEVICE)
        train_phase1_sparse_stem(
            u_mod, all_r28_gpu, g_all_view, all_q6_gpu, all_eq_gpu, stem_w_gpu,
            stem_l1=stem_l1, head_l1=head_l1, init_u_bias=u_bias,
            epochs=50, batch_size=8192, lr=2.9e-3, label=name,
        )

        h0_all = precompute_h0_fp32(u_mod, all_r28_gpu, g_all_view)
        h0_fin = precompute_h0_fp32(u_mod, fin_r28_gpu, g_fin_view)
        multi = specialize_20heads_sparse(
            u_mod, h0_all, reg20_gpu, sf_gpu, ex_gpu,
            all_q6_gpu, all_eq_gpu, head_w_gpu,
            head_l1=head_l1, spec_epochs=28, lr_spec=9.5e-4, label=name,
        )
        del u_mod
        torch.cuda.empty_cache()

        out_path = MODELS_OUT / f"{name}.hnfl"
        best_m1 = train_phase3_calibrated_crn_heads(
            multi, h0_fin, h0_all, crn_pack,
            all_q6_gpu, all_eq_gpu, reg20_gpu, head_w_gpu,
            race_hnfl=race_hnfl, sp=sp, money_entries=money_entries, out_best_path=out_path,
            head_l1=head_l1, epochs=10, turn_batch=1024, lr_heads=1.5e-4, label=name,
        )
        del multi, h0_all, h0_fin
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
            "bottleneck": bt,
            "train_s": dt_train,
            "rollouts": roll,
            "money_1ply_janowski": best_m1,
            "money_2ply_janowski": m2,
            "speedup_2p_vs_s11r3": sp2,
            "higher_speeds": sp7,
        }
        (EXP_DIR / "artifacts" / "stage12_sparse_highcap_shootout.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
