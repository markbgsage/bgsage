# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Uncrushed Graduated-Capacity 23M-Board 3-Ply Direct Cubeful Trainer + Frozen-Trunk 78-Way & 5-Way Heads
for Stage 13 (`320-D -> [768, 512, 384, 384, 384] -> (1 + 78 + 6)` UnifiedDcfnV4, flags=3).

Eliminates all three bottlenecks diagnosed in `s13_v2_mega_final` (`1.357` Money1P PR):
  1. Un-Crushed Deep Tactical Capacity (`[255, 205, 185, 185, 185]` active ReLUs vs `[199, 115, 67, 48, 62]`):
     - Uses graduated Folded-BatchNorm bias initialization `(-0.42, -0.22, 0.0, 0.0, 0.0)` so Layers 0-1
       stay sparse (~33%/40%) for fast C++ AVX2 zero-skipping while deep representation Layers 2-4 have
       3.0-3.9x more active neurons and ZERO destructive L1 amplitude shrinkage (`plain_l1_weight = 0.0`).
  2. Fresh FoldedBN Pre-Conditioning Across All 23.0M Zero-Leakage 3-Ply Boards + Exact Rollout Dead-Cube Slice:
     - Aggregates `v2_3p2p` + `round_1..4` (`2.64M` 3-ply cube decisions + `4.31M` 3-ply/CRN-2T multi-move
       checker turns) + `240k` exact BearoffDB boards + `600k` clean rollout/high-ply contact & specialist
       boards evaluated across 28 exact dead-cube match/unlimited contexts.
     - Runs fresh `Stage A` FoldedBN (`36,000` steps) -> 60-batch running-stat refresh -> 0-ULP fold ->
       `Stage B` PlainMLP + Polyak EMA `0.9994` (`56,000` steps).
  3. Bellman-Consistent All-Pairs Intra-Turn Margin Loss + O(1) Walker-Vose Alias Importance Sampling:
     - Replaces the uncalibrated `softmax(pred / 0.036) * regret` term (which had non-zero gradient at
       `pred == true_meq`, inflating margins and fighting `val_head` calibration) with an exact all-pairs
       SmoothL1 difference loss (`beta=0.004`, zero gradient at truth) + zero-beyond-margin ordering hinge.
     - Samples `turn_bs = 1920` (~8,200 move rows/step) and `dec_bs = 2048` in O(1) via Walker-Vose Alias
       tables weighted toward recent on-policy contact DAgger rounds, CRN-2T rollout turns, and close gaps.
  4. Frozen-Trunk 78-Way `CubefulOutcomes` Polish + 6-Class Masked Cubeless Probability Head (`flags=3`):
     - Guarantees 0.000 scalar cubeful PR drift while packaging single-file `.dcfn` v4 (`flags=3`).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
WT_BGSAGE = EXP_DIR.parent.parent
WORKTREE_ROOT = EXP_DIR.parents[2]
sys.path[:0] = [
    str(WT_BGSAGE / "build_worktree"),
    str(WT_BGSAGE / "build"),
    str(WT_BGSAGE / "python"),
    str(WT_BGSAGE / "scripts"),
    str(EXP_DIR),
    str(WORKTREE_ROOT),
]
if os.name == "nt":
    cuda_x64 = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64")
    if cuda_x64.is_dir():
        os.add_dll_directory(str(cuda_x64))
    for bd in (WT_BGSAGE / "build_worktree", WT_BGSAGE / "build"):
        if bd.is_dir():
            os.add_dll_directory(str(bd))

import bgbot_cpp
from aws_mega_dagger_3ply import (
    AWS_CORPUS_V1,
    AWS_CORPUS_V2,
    DAGGER_ROOT,
    _pack_turns_fast,
    build_decoupled_adamw,
    sample_mega_contexts,
    update_ema,
)
from common_utils import (
    ARTIFACTS_DIR,
    CORPUS_DIR,
    boards_to_void26,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
    resolve_bgsage_path,
)
from fit_cubeless_head_v4 import probs5_post_to_excl6_roller, probs5_roller_to_excl6_roller
from train_e2e_direct_cubeful import (
    build_crn_and_dead_sibling_turns,
    build_dead_cube_augmentation,
    compute_dt_affine_and_true_dt,
    make_take_ctx_i16,
)
from train_s13_v2_super import precompute_dead_context_payoffs_320
from train_s13_v2_unified import (
    BenchmarkSuiteEvaluator,
    compose_opt_outcomes78_np,
    generate_exact_bearoff_pool,
)
from unified_dcfn_v4_model import (
    IN_BOARD_DIM_320,
    IN_DIM_V4,
    OUT_CLASSES_78,
    UnifiedDcfnV4Torch,
)


def build_alias_table(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """O(N) Walker-Vose Alias Table builder enabling O(1) vectorized importance sampling."""
    w = np.asarray(weights, dtype=np.float64)
    n = len(w)
    assert n > 0
    prob = w * (n / np.maximum(1e-12, w.sum()))
    alias = np.arange(n, dtype=np.int64)

    small = np.nonzero(prob < 1.0)[0].tolist()
    large = np.nonzero(prob >= 1.0)[0].tolist()
    while small and large:
        s = small.pop()
        l = large.pop()
        alias[s] = l
        prob[l] = (prob[l] + prob[s]) - 1.0
        if prob[l] < 1.0:
            small.append(l)
        else:
            large.append(l)
    for l in large:
        prob[l] = 1.0
    for s in small:
        prob[s] = 1.0
    return prob.astype(np.float32), alias


class GraduatedFoldedBnV4(nn.Module):
    """Positive-scale BatchNorm1d + ReLU pre-conditioned DCFN v4 with graduated per-layer
    initial bias `layer_biases` (sparse early layers for AVX2 speed, full-rank deep layers
    for contact checker & cube precision), folding with 0-ULP drift into `UnifiedDcfnV4Torch`.
    """

    def __init__(
        self,
        hidden_dims: Sequence[int] = (768, 512, 384, 384, 384),
        layer_biases: Sequence[float] = (-0.42, -0.22, 0.0, 0.0, 0.0),
        in_dim: int = IN_DIM_V4,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        assert len(layer_biases) == len(self.hidden_dims)
        self.fcs = nn.ModuleList()
        self.bns = nn.ModuleList()
        prev = self.in_dim
        for h, init_b in zip(self.hidden_dims, layer_biases):
            fc = nn.Linear(prev, h, bias=False)
            nn.init.kaiming_normal_(fc.weight, nonlinearity="relu")
            bn = nn.BatchNorm1d(h, eps=1e-5, momentum=0.05)
            nn.init.constant_(bn.bias, float(init_b))
            self.fcs.append(fc)
            self.bns.append(bn)
            prev = h

        self.val_head = nn.Linear(prev, 1)
        nn.init.xavier_uniform_(self.val_head.weight, gain=0.2)
        nn.init.zeros_(self.val_head.bias)

        self.out78_head = nn.Linear(prev, OUT_CLASSES_78)
        nn.init.xavier_uniform_(self.out78_head.weight, gain=0.2)
        nn.init.zeros_(self.out78_head.bias)

    def forward_trunk_val_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        h = x
        nz_acc = 0.0
        n_layers = len(self.fcs)
        for fc, bn in zip(self.fcs, self.bns):
            z = fc(h)
            if self.training:
                mean = z.mean(dim=0)
                var = z.var(dim=0, unbiased=False)
                with torch.no_grad():
                    bn.running_mean.lerp_(mean, bn.momentum)
                    bn.running_var.lerp_(var, bn.momentum)
            else:
                mean = bn.running_mean
                var = bn.running_var
            gamma = bn.weight.abs() + 1e-4
            scale = gamma * torch.rsqrt(var + bn.eps)
            h = F.relu((z - mean) * scale + bn.bias)
            with torch.no_grad():
                nz_acc += float((h > 0).float().mean().item())
        return h, self.val_head(h).squeeze(-1), nz_acc / max(1, n_layers)

    def forward_val(self, x: torch.Tensor) -> torch.Tensor:
        h, v, _ = self.forward_trunk_val_stats(x)
        return v

    @torch.no_grad()
    def fold_to_dcfn_v4(self) -> UnifiedDcfnV4Torch:
        device = next(self.parameters()).device
        dst = UnifiedDcfnV4Torch(self.hidden_dims, in_dim=self.in_dim).to(device)
        for i, (fc, bn) in enumerate(zip(self.fcs, self.bns)):
            gamma = bn.weight.abs() + 1e-4
            scale = gamma * torch.rsqrt(bn.running_var + bn.eps)
            dst.layers[i].weight.copy_(fc.weight * scale.unsqueeze(1))
            dst.layers[i].bias.copy_(bn.bias - bn.running_mean * scale)
        dst.val_head.weight.copy_(self.val_head.weight)
        dst.val_head.bias.copy_(self.val_head.bias)
        dst.out78_head.weight.copy_(self.out78_head.weight)
        dst.out78_head.bias.copy_(self.out78_head.bias)
        return dst


def load_rollout_dead_slice(rng: np.random.Generator, forb_v: np.ndarray, n_target: int = 640_000) -> tuple[np.ndarray, np.ndarray]:
    """Loads a zero-leakage stratified slice of rollout/high-ply contact, backgame specialist,
    and race boards from `CORPUS_DIR` in roller perspective with 6-class exclusive outcomes.
    """
    raw_bb = np.array(np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r"), dtype=np.int8)
    raw_bp = np.array(np.load(CORPUS_DIR / "base_probs.npy", mmap_mode="r"), dtype=np.float32)
    raw_br = np.array(np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r"), dtype=np.int8)
    cl_b = is_clean_both_orientations(raw_bb, forb_v)
    raw_bb = raw_bb[cl_b]
    raw_bp = raw_bp[cl_b]
    raw_br = raw_br[cl_b]

    raw_sb = np.array(np.load(CORPUS_DIR / "sib_boards.npy", mmap_mode="r"), dtype=np.int8)
    raw_sp = np.array(np.load(CORPUS_DIR / "sib_probs.npy", mmap_mode="r"), dtype=np.float32)
    raw_sr = np.array(np.load(CORPUS_DIR / "sib_reg20.npy", mmap_mode="r"), dtype=np.int8)
    cl_s = is_clean_both_orientations(raw_sb, forb_v)
    raw_sb = raw_sb[cl_s]
    raw_sp = raw_sp[cl_s]
    raw_sr = raw_sr[cl_s]

    # Races are tagged -1; 0 is a contact regime. This once took 0 for race, which
    # left the shipped race chances untrained: experiments/s13_race_chances.
    idx_cb = np.nonzero((raw_br >= 0) & (raw_br < 13))[0]
    idx_sb = np.nonzero(raw_br >= 13)[0]
    idx_rb = np.nonzero(raw_br < 0)[0]

    idx_cs = np.nonzero((raw_sr >= 0) & (raw_sr < 13))[0]
    idx_ss = np.nonzero(raw_sr >= 13)[0]
    idx_rs = np.nonzero(raw_sr < 0)[0]

    n_cb = min(int(n_target * 0.42), len(idx_cb))
    n_cs = min(int(n_target * 0.26), len(idx_cs))
    n_sb = min(int(n_target * 0.14), len(idx_sb))
    n_ss = min(int(n_target * 0.08), len(idx_ss))
    n_rb = min(int(n_target * 0.06), len(idx_rb))
    n_rs = min(n_target - n_cb - n_cs - n_sb - n_ss - n_rb, len(idx_rs))

    sel_cb = rng.choice(idx_cb, size=n_cb, replace=False)
    sel_cs = rng.choice(idx_cs, size=n_cs, replace=False)
    sel_sb = rng.choice(idx_sb, size=n_sb, replace=False)
    sel_ss = rng.choice(idx_ss, size=n_ss, replace=False)
    sel_rb = rng.choice(idx_rb, size=n_rb, replace=False)
    sel_rs = rng.choice(idx_rs, size=n_rs, replace=False)

    post_b = np.concatenate([
        raw_bb[sel_cb], raw_sb[sel_cs],
        raw_bb[sel_sb], raw_sb[sel_ss],
        raw_bb[sel_rb], raw_sb[sel_rs],
    ], axis=0)
    p5_post = np.concatenate([
        raw_bp[sel_cb], raw_sp[sel_cs],
        raw_bp[sel_sb], raw_sp[sel_ss],
        raw_bp[sel_rb], raw_sp[sel_rs],
    ], axis=0)
    del raw_bb, raw_bp, raw_br, raw_sb, raw_sp, raw_sr

    roller_b = np.ascontiguousarray(flip_boards_np(post_b))
    excl6 = probs5_post_to_excl6_roller(p5_post)
    return roller_b, excl6


def fit_frozen_cl6_head_and_export(
    model: UnifiedDcfnV4Torch,
    ro_boards: np.ndarray,
    ro_excl6: np.ndarray,
    bdb_boards: np.ndarray,
    bdb_excl6: np.ndarray,
    forb_v: np.ndarray,
    device: torch.device,
    out_dcfn: Path,
    out_pt: Path,
    cl_steps: int = 12_000,
) -> dict:
    """Fits the frozen-trunk 6-class masked cubeless head (0.000 cubeful PR drift) & exports flags=3 .dcfn."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261215)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_bdb_use = min(140_000, len(bdb_boards))
    all_b = np.concatenate([ro_boards, bdb_boards[:n_bdb_use]], axis=0)
    all_q6 = np.concatenate([ro_excl6, bdb_excl6[:n_bdb_use]], axis=0)
    assert int((~is_clean_both_orientations(all_b, forb_v)).sum()) == 0

    n_tot = len(all_b)
    perm = rng.permutation(n_tot)
    all_b = all_b[perm]
    all_q6 = all_q6[perm]
    all_ctx = sample_mega_contexts(rng, n_tot)
    all_ica = rng.integers(0, 2, size=n_tot, dtype=np.uint8)

    x_np, _, _ = bgbot_cpp.encode_dcfn_v4_batch(all_b, all_ctx, all_ica, False, 28, IN_DIM_V4)
    lim_w = np.rint(1.0 + 2.0 * x_np[:, 199]).astype(np.int32)
    lim_l = np.rint(1.0 + 2.0 * x_np[:, 200]).astype(np.int32)
    mask6_np = np.stack([
        np.ones(n_tot, dtype=bool),
        lim_w >= 2,
        lim_w >= 3,
        np.ones(n_tot, dtype=bool),
        lim_l >= 2,
        lim_l >= 3,
    ], axis=-1)
    all_q6 = np.where(mask6_np, all_q6, 0.0)
    all_q6 /= np.maximum(1e-8, all_q6.sum(axis=-1, keepdims=True))

    h_last_f16 = np.empty((n_tot, model.hidden_dims[-1]), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, n_tot, 16384):
            e = min(n_tot, s + 16384)
            h_last_f16[s:e] = model.forward_trunk(torch.from_numpy(x_np[s:e]).to(device)).half().cpu().numpy()
    del x_np

    n_val = 25_000
    n_tr = n_tot - n_val
    h_tr_g = torch.from_numpy(h_last_f16[:n_tr]).to(device)
    q_tr_g = torch.from_numpy(all_q6[:n_tr]).to(device)
    m_tr_g = torch.from_numpy(mask6_np[:n_tr]).to(device)

    h_va_g = torch.from_numpy(h_last_f16[n_tr:]).to(device).float()
    q_va_g = torch.from_numpy(all_q6[n_tr:]).to(device)
    m_va_g = torch.from_numpy(mask6_np[n_tr:]).to(device)
    del h_last_f16

    pay6_g = torch.tensor([1.0, 2.0, 3.0, -1.0, -2.0, -3.0], dtype=torch.float32, device=device)
    cl6_head = nn.Linear(model.hidden_dims[-1], 6).to(device)
    nn.init.xavier_uniform_(cl6_head.weight, gain=0.2)
    nn.init.zeros_(cl6_head.bias)

    opt = torch.optim.AdamW(
        [
            {"params": [cl6_head.weight], "weight_decay": 1e-4},
            {"params": [cl6_head.bias], "weight_decay": 0.0},
        ],
        lr=3.0e-3,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cl_steps, eta_min=2.0e-5)

    for _st in range(1, cl_steps + 1):
        idx = torch.randint(0, n_tr, (4096,), device=device)
        hb = h_tr_g[idx].float()
        qb = q_tr_g[idx]
        mb = m_tr_g[idx]
        opt.zero_grad(set_to_none=True)
        logits = cl6_head(hb).masked_fill(~mb, -1e9)
        log_p = F.log_softmax(logits, dim=-1)
        p6 = log_p.exp()
        ce = -(qb * log_p).sum(dim=-1).mean()
        brier = (p6 - qb).square().sum(dim=-1).mean()
        eq_loss = F.smooth_l1_loss((p6 * pay6_g).sum(dim=-1), (qb * pay6_g).sum(dim=-1), beta=0.015)
        loss = ce + 2.0 * brier + 1.5 * eq_loss
        loss.backward()
        opt.step()
        sched.step()

    cl6_head.eval()
    with torch.no_grad():
        v_p6 = F.softmax(cl6_head(h_va_g).masked_fill(~m_va_g, -1e9), dim=-1)
        val_brier6 = float((v_p6 - q_va_g).square().sum(dim=-1).mean().item())
        val_eq_mae = float(((v_p6 * pay6_g).sum(dim=-1) - (q_va_g * pay6_g).sum(dim=-1)).abs().mean().item())
        val_w_mae = float((v_p6[:, :3].sum(dim=-1) - q_va_g[:, :3].sum(dim=-1)).abs().mean().item())
        val_gw_mae = float((v_p6[:, 1:3].sum(dim=-1) - q_va_g[:, 1:3].sum(dim=-1)).abs().mean().item())

    model.cl6_head = cl6_head
    model.export_dcfn_v4(out_dcfn, cl6_head=cl6_head)
    torch.save(model.state_dict(), out_pt)

    # Verify <5e-6 PyTorch vs C++ AVX2 cubeless5 parity
    eng_cl = bgbot_cpp.DirectCubefulEngine(str(out_dcfn))
    test_boards = all_b[n_tr : n_tr + 64]
    max_p5_diff = 0.0
    for i in range(64):
        b_l = test_boards[i].tolist()
        cd1 = eng_cl.cube_action(b_l, 1, "centered", 0, 0, False, True, False, 64, 1)
        assert cd1.has_cubeless
        if any(cd1.outcomes_nd.probs78[k] == 1.0 for k in (1, 2, 3, 5, 6, 7)):
            continue
        x1, _, _ = bgbot_cpp.encode_dcfn_v4_batch(
            test_boards[i : i + 1],
            np.array([[1, 0, 0, 0, 2, 64]], dtype=np.int16),
            np.array([0], dtype=np.uint8),
            False, 1, IN_DIM_V4,
        )
        with torch.no_grad():
            ht = model.forward_trunk(torch.from_numpy(x1).to(device))
            lw = int(round(1.0 + 2.0 * float(x1[0, 199])))
            ll = int(round(1.0 + 2.0 * float(x1[0, 200])))
            m6 = torch.tensor([[True, lw >= 2, lw >= 3, True, ll >= 2, ll >= 3]], device=device)
            q = F.softmax(cl6_head(ht).masked_fill(~m6, -1e9), dim=-1)[0].cpu().numpy()
            ref_p5 = np.array([q[0] + q[1] + q[2], q[1] + q[2], q[2], q[4] + q[5], q[5]], dtype=np.float32)
        max_p5_diff = max(max_p5_diff, float(np.max(np.abs(ref_p5 - np.array(list(cd1.probs), dtype=np.float32)))))
    assert max_p5_diff < 5e-6, f"PyTorch vs C++ cubeless5 parity diff too high: {max_p5_diff}"

    return {
        "cl_val_brier6": round(val_brier6, 5),
        "cl_val_eq_mae": round(val_eq_mae, 4),
        "cl_val_win_mae": round(val_w_mae, 4),
        "cl_val_gw_mae": round(val_gw_mae, 4),
        "cl_pytorch_cpp_max_diff": max_p5_diff,
        "cl_fit_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", default="768,512,384,384,384")
    ap.add_argument("--layer-biases", default="-0.42,-0.22,0.0,0.0,0.0")
    ap.add_argument("--stage-a-steps", type=int, default=36_000)
    ap.add_argument("--stage-b-steps", type=int, default=56_000)
    ap.add_argument("--phase3-steps", type=int, default=6_000)
    ap.add_argument("--cl-steps", type=int, default=12_000)
    ap.add_argument("--tag", default="uncrushed_23m")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    hidden_dims = tuple(int(x) for x in args.hidden.split(","))
    layer_biases = tuple(float(x) for x in args.layer_biases.split(","))
    assert len(hidden_dims) == len(layer_biases)

    if args.smoke:
        p_a, idx_a = build_alias_table(np.array([0.5, 2.0, 1.5, 4.0], dtype=np.float32))
        rng_s = np.random.default_rng(42)
        col = rng_s.integers(0, 4, size=80_000)
        u = rng_s.random(80_000, dtype=np.float32)
        draws = np.where(u < p_a[col], col, idx_a[col])
        emp = np.bincount(draws, minlength=4) / 80_000.0
        assert np.max(np.abs(emp - np.array([0.5, 2.0, 1.5, 4.0]) / 8.0)) < 0.01

        torch.backends.cuda.matmul.allow_tf32 = False
        bn = GraduatedFoldedBnV4(hidden_dims, layer_biases, IN_DIM_V4).to(device)
        xd = torch.randn(1024, IN_DIM_V4, device=device)
        bn.train()
        for _ in range(8):
            _ = bn.forward_trunk_val_stats(xd)
        bn.eval()
        pl = bn.fold_to_dcfn_v4()
        with torch.no_grad():
            fold_err = float((bn.forward_val(xd) - pl(xd)).abs().max().item())
        assert fold_err < 1e-5, f"Fold drift: {fold_err}"
        print(f"SMOKE OK: hidden={hidden_dims}, layer_biases={layer_biases}, fold_err={fold_err:.2e}, alias_emp={np.round(emp,3).tolist()}", flush=True)
        return

    rng = np.random.default_rng(20261212)
    forb_v = build_all_benchmarks_forbidden_void26()
    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))
    evaluator = BenchmarkSuiteEvaluator()

    dagger_dirs = [
        (DAGGER_ROOT / "round_1", 0.85, 0.80),
        (DAGGER_ROOT / "round_2", 1.00, 0.95),
        (DAGGER_ROOT / "round_3_mega", 1.45, 1.50),
        (DAGGER_ROOT / "round_4_mega", 1.75, 1.85),
    ]
    for ddir, _, _ in dagger_dirs:
        assert (ddir / "bellman_3p.npz").is_file() and (ddir / "sibling_3p_turns.npz").is_file(), f"Missing {ddir}"

    print(f"\n=== [Stage 13 Uncrushed 23M Trainer: {hidden_dims}, biases={layer_biases}] ===", flush=True)

    # 1. Load all 3-ply + rollout pre-roll cube decisions
    b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list = [], [], [], [], [], [], []

    def append_bellman_npz(path: Path, weight_val: float):
        d = np.load(path)
        bb = np.array(d["boards"], dtype=np.int8)
        cl = is_clean_both_orientations(bb, forb_v)
        bb = bb[cl]
        htk = np.array(d["has_tk"][cl], dtype=np.uint8)
        tk = np.where(htk == 1, np.nan_to_num(d["tk_eq"][cl], nan=0.0), 0.0).astype(np.float32)
        b3_b_list.append(bb)
        b3_c_list.append(np.array(d["ctx"][cl], dtype=np.int16))
        b3_nd_list.append(np.array(d["nd_eq"][cl], dtype=np.float32))
        b3_htk_list.append(htk)
        b3_tk_list.append(tk)
        b3_op_list.append(np.array(d["opt_eq"][cl], dtype=np.float32))
        b3_w_list.append(np.full(len(bb), weight_val, dtype=np.float32))

    append_bellman_npz(AWS_CORPUS_V2 / "bellman_3p.npz", 0.80)
    for ddir, dec_w, _tw in dagger_dirs:
        append_bellman_npz(ddir / "bellman_3p.npz", dec_w)

    rp_tr = np.load(AWS_CORPUS_V1 / "rollout_rp78_train.npz")
    rp_b = np.array(rp_tr["boards"], dtype=np.int8)
    rp_cl = is_clean_both_orientations(rp_b, forb_v)
    rp_b = rp_b[rp_cl]
    rp_ctx = np.array(rp_tr["ctx"][rp_cl], dtype=np.int16)
    rp_nd = np.array(rp_tr["nd_eq"][rp_cl], dtype=np.float32)
    rp_nd78 = np.array(rp_tr["nd_out78"][rp_cl], dtype=np.float32)
    rp_htk = np.array(rp_tr["has_tk"][rp_cl], dtype=np.uint8)
    rp_tk = np.where(rp_htk == 1, np.nan_to_num(rp_tr["tk_eq"][rp_cl], nan=0.0), 0.0).astype(np.float32)
    rp_tk78 = np.array(rp_tr["tk_out78"][rp_cl], dtype=np.float32)
    rp_opt, rp_opt78 = compose_opt_outcomes78_np(rp_ctx, rp_nd, rp_htk, rp_tk, rp_nd78, rp_tk78)

    b3_b_list.append(rp_b)
    b3_c_list.append(rp_ctx)
    b3_nd_list.append(rp_nd)
    b3_htk_list.append(rp_htk)
    b3_tk_list.append(rp_tk)
    b3_op_list.append(rp_opt)
    b3_w_list.append(np.full(len(rp_b), 2.20, dtype=np.float32))

    g_boards = np.concatenate(b3_b_list, axis=0)
    g_ctx = np.concatenate(b3_c_list, axis=0)
    g_nd = np.concatenate(b3_nd_list, axis=0)
    g_htk = np.concatenate(b3_htk_list, axis=0)
    g_tk = np.concatenate(b3_tk_list, axis=0)
    g_op = np.concatenate(b3_op_list, axis=0)
    g_w_src = np.concatenate(b3_w_list, axis=0)
    del b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list

    # 2. Load all 3-Ply + CRN-2T multi-move checker turns (holding out last 10,000 round_4_mega turns)
    turn_ob_blocks: list[np.ndarray] = []
    turn_meq_blocks: list[np.ndarray] = []
    turn_offs_list: list[np.ndarray] = []
    turn_octx_list: list[np.ndarray] = []
    turn_w_list: list[np.ndarray] = []
    val_3p_turns: dict | None = None

    def load_clean_sib_npz(path: Path):
        d = np.load(path)
        cb = np.array(d["cand_boards"], dtype=np.int8)
        opp_b = flip_boards_np(cb)
        meq = np.array(d["mover_eq"], dtype=np.float32)
        offs = np.array(d["offsets"], dtype=np.int32)
        tctx = np.array(d["turn_ctx"], dtype=np.int16)
        octx = tctx.copy()
        octx[:, 1] = np.array([0, 2, 1], dtype=np.int16)[tctx[:, 1]]
        octx[:, 2] = tctx[:, 3]
        octx[:, 3] = tctx[:, 2]
        cl = is_clean_both_orientations(opp_b, forb_v)
        if not bool(cl.all()):
            k_ob, k_eq, k_oc, k_ln = [], [], [], []
            for t in range(len(tctx)):
                s0_i, s1_i = int(offs[t]), int(offs[t + 1])
                if (s1_i - s0_i) >= 2 and bool(cl[s0_i:s1_i].all()):
                    k_ob.append(opp_b[s0_i:s1_i])
                    k_eq.append(meq[s0_i:s1_i])
                    k_oc.append(octx[t])
                    k_ln.append(s1_i - s0_i)
            opp_b = np.concatenate(k_ob, axis=0)
            meq = np.concatenate(k_eq, axis=0)
            octx = np.array(k_oc, dtype=np.int16)
            offs = np.zeros(len(k_ln) + 1, dtype=np.int32)
            offs[1:] = np.cumsum(k_ln, dtype=np.int32)
        return opp_b, meq, offs, octx

    ob0, eq0, of0, oc0 = load_clean_sib_npz(AWS_CORPUS_V2 / "sibling_3p_turns.npz")
    turn_ob_blocks.append(ob0)
    turn_meq_blocks.append(eq0)
    turn_offs_list.append(of0)
    turn_octx_list.append(oc0)
    turn_w_list.append(np.full(len(oc0), 0.70, dtype=np.float32))

    for idx_d, (ddir, _dw, turn_w) in enumerate(dagger_dirs):
        ob_i, eq_i, of_i, oc_i = load_clean_sib_npz(ddir / "sibling_3p_turns.npz")
        if idx_d == len(dagger_dirs) - 1 and len(oc_i) > 25_000:
            n_val_t = 10_000
            split_t = len(oc_i) - n_val_t
            split_c = int(of_i[split_t])
            v_ob = ob_i[split_c:].copy()
            v_eq = eq_i[split_c:].copy()
            v_of = (of_i[split_t:] - split_c).copy()
            v_oc = oc_i[split_t:].copy()
            vx, vbnd, _ = bgbot_cpp.encode_dcfn_v4_batch(
                v_ob,
                np.repeat(v_oc, v_of[1:] - v_of[:-1], axis=0),
                np.ones(len(v_ob), dtype=np.uint8),
                False, 28, IN_DIM_V4,
            )
            val_3p_turns = {
                "x": torch.from_numpy(vx).to(device),
                "bnd": torch.from_numpy(vbnd).to(device),
                "meq": v_eq,
                "offs": v_of,
            }
            ob_i = ob_i[:split_c]
            eq_i = eq_i[:split_c]
            of_i = of_i[: split_t + 1]
            oc_i = oc_i[:split_t]
        turn_ob_blocks.append(ob_i)
        turn_meq_blocks.append(eq_i)
        turn_offs_list.append(of_i)
        turn_octx_list.append(oc_i)
        turn_w_list.append(np.full(len(oc_i), turn_w, dtype=np.float32))

    crn_only = build_crn_and_dead_sibling_turns(rng, forb_v, n_extra_sib_turns=0)
    if len(crn_only["turn_w"]) > 0:
        turn_ob_blocks.append(crn_only["opp_boards"])
        turn_meq_blocks.append(crn_only["mover_eq"])
        turn_offs_list.append(crn_only["offsets"])
        turn_octx_list.append(crn_only["opp_ctx"])
        turn_w_list.append(np.full(len(crn_only["turn_w"]), 3.40, dtype=np.float32))

    all_sib_ob = np.concatenate(turn_ob_blocks, axis=0)
    all_sib_meq = np.concatenate(turn_meq_blocks, axis=0)
    all_sib_octx = np.concatenate(turn_octx_list, axis=0)
    all_sib_tw = np.concatenate(turn_w_list, axis=0)
    merged_lens = [offs[1:] - offs[:-1] for offs in turn_offs_list]
    all_turn_lens = np.concatenate(merged_lens, axis=0).astype(np.int64)
    all_turn_offs = np.zeros(len(all_turn_lens) + 1, dtype=np.int64)
    all_turn_offs[1:] = np.cumsum(all_turn_lens, dtype=np.int64)
    del turn_ob_blocks, turn_meq_blocks, turn_offs_list, turn_octx_list, turn_w_list

    # 3. Exact BearoffDB pool + Stratified Rollout/High-Ply Contact/Specialist Dead-Cube Slice
    bdb_boards, bdb_probs5 = generate_exact_bearoff_pool(rng, bdb, forb_v, n_target=240_000)
    bdb_excl6 = probs5_roller_to_excl6_roller(bdb_probs5)
    ro_dead_boards, ro_dead_excl6 = load_rollout_dead_slice(rng, forb_v, n_target=760_000)

    # 4. Auxiliary 78-Way Distributional Dataset on GPU
    rp_tkm = rp_htk == 1
    rp_tk_c = make_take_ctx_i16(rp_ctx[rp_tkm])
    ro_b = np.concatenate([rp_b, rp_b[rp_tkm], rp_b[rp_tkm]], axis=0)
    ro_c = np.concatenate([rp_ctx, rp_tk_c, rp_ctx[rp_tkm]], axis=0)
    ro_ica = np.concatenate([
        np.zeros(len(rp_b), dtype=np.uint8),
        np.zeros(int(rp_tkm.sum()), dtype=np.uint8),
        np.ones(int(rp_tkm.sum()), dtype=np.uint8),
    ], axis=0)
    ro_p78 = np.concatenate([rp_nd78, rp_tk78[rp_tkm], rp_opt78[rp_tkm]], axis=0)
    dead_aug = build_dead_cube_augmentation(rng, forb_v, n_rows=120_000)
    out_b = np.concatenate([ro_b, dead_aug["boards"]], axis=0)
    out_c = np.concatenate([ro_c, dead_aug["ctx"]], axis=0)
    out_ica = np.concatenate([ro_ica, np.zeros(len(dead_aug["boards"]), dtype=np.uint8)], axis=0)
    out_p78 = np.clip(np.concatenate([ro_p78, dead_aug["out78"]], axis=0), 0.0, 1.0)
    out_p78 /= np.maximum(1e-8, out_p78.sum(axis=1, keepdims=True))
    out_w = np.concatenate([
        np.full(len(ro_b), 4.5, dtype=np.float32),
        np.ones(len(dead_aug["boards"]), dtype=np.float32),
    ])
    out_x_np, _, out_msk_np = bgbot_cpp.encode_dcfn_v4_batch(out_b, out_c, out_ica, True, 28, IN_DIM_V4)
    aux78_gpu = {
        "x": torch.from_numpy(out_x_np.astype(np.float16)).to(device),
        "p78": torch.from_numpy(out_p78).to(device),
        "msk": torch.from_numpy(out_msk_np.astype(bool)).to(device),
        "w": torch.from_numpy(out_w).to(device),
    }
    del out_x_np, out_msk_np, out_b, out_c, out_ica, out_p78, out_w, dead_aug

    # 5. Deduplicate ALL unique roller boards & encode in 1M-board chunks into Host RAM
    t_dedup = time.perf_counter()
    board_blocks = [g_boards, bdb_boards, ro_dead_boards, all_sib_ob]
    blk_lens = [len(x) for x in board_blocks]
    cat_b = np.concatenate(board_blocks, axis=0)
    del g_boards, all_sib_ob
    u_v, inv_all = np.unique(boards_to_void26(cat_b), return_inverse=True)
    u_boards = np.frombuffer(u_v.tobytes(), dtype=np.int8).reshape(-1, 26).copy()
    del cat_b, u_v

    leak_cnt = int((~is_clean_both_orientations(u_boards, forb_v)).sum())
    assert leak_cnt == 0, f"CRITICAL benchmark leak detected: {leak_cnt}"

    n_unique = len(u_boards)
    u_f16_279 = np.empty((n_unique, 279), dtype=np.float16)
    u_f32_18 = np.empty((n_unique, 18), dtype=np.float32)
    u_lim2 = np.empty((n_unique, 2), dtype=np.float32)

    enc_chunk = 1_000_000
    for s in range(0, n_unique, enc_chunk):
        e = min(n_unique, s + enc_chunk)
        sub_f32 = bgbot_cpp.encode_dcfn_v4_boards_batch(u_boards[s:e], IN_DIM_V4, 28)
        u_f16_279[s:e, :199] = sub_f32[:, :199].astype(np.float16)
        u_f16_279[s:e, 199:] = sub_f32[:, 203:283].astype(np.float16)
        u_f32_18[s:e, :4] = sub_f32[:, 199:203]
        u_f32_18[s:e, 4:] = sub_f32[:, 283:297]
        u_lim2[s:e] = 1.0 + 2.0 * sub_f32[:, 199:201]
        del sub_f32
    del u_boards

    b_offs = np.cumsum([0] + blk_lens)
    id_g = inv_all[b_offs[0] : b_offs[1]].astype(np.int32)
    id_bdb = inv_all[b_offs[1] : b_offs[2]].astype(np.int32)
    id_ro_dead = inv_all[b_offs[2] : b_offs[3]].astype(np.int32)
    id_sib = inv_all[b_offs[3] : b_offs[4]].astype(np.int32)
    del inv_all

    MAX_K = 5
    t_bids_np, t_meq_np, t_msk_np, t_octx_np, t_tw_src = _pack_turns_fast(
        id_sib, all_sib_meq, all_turn_offs, all_sib_octx, all_sib_tw, max_k=MAX_K
    )
    del id_sib, all_sib_meq, all_turn_offs, all_sib_octx, all_sib_tw
    n_turns = len(t_bids_np)

    # Build Walker-Vose O(1) Alias Importance Tables for turns and cube decisions!
    gap01 = np.maximum(0.0, t_meq_np[:, 0] - t_meq_np[:, 1])
    diff_mult = np.where(
        (gap01 >= 0.0008) & (gap01 <= 0.060),
        1.65,
        np.where((gap01 > 0.060) & (gap01 <= 0.140), 1.20, 0.70),
    ).astype(np.float32)
    is_prim_unl_t = (
        (t_octx_np[:, 2] == 0)
        & ((t_octx_np[:, 4] & 6) == 2)
        & ((t_octx_np[:, 5] == 64) | (t_octx_np[:, 5] == 0))
    )
    ctx_mult_t = np.where(is_prim_unl_t, 1.35, 1.00).astype(np.float32)
    turn_alias_p, turn_alias_idx = build_alias_table(t_tw_src * diff_mult * ctx_mult_t)
    del gap01, diff_mult, is_prim_unl_t, ctx_mult_t, t_tw_src

    is_prim_unl_g = (
        (g_ctx[:, 2] == 0)
        & ((g_ctx[:, 4] & 6) == 2)
        & ((g_ctx[:, 5] == 64) | (g_ctx[:, 5] == 0))
    )
    dec_alias_p, dec_alias_idx = build_alias_table(g_w_src * np.where(is_prim_unl_g, 1.30, 1.00))
    del is_prim_unl_g, g_w_src

    # 6. Deduplicated Context23 Lookup Table
    g_tk_ctx = make_take_ctx_i16(g_ctx)
    all_ci7 = np.vstack([
        np.hstack([g_ctx, np.zeros((len(g_ctx), 1), dtype=np.int16)]),
        np.hstack([g_tk_ctx, np.zeros((len(g_tk_ctx), 1), dtype=np.int16)]),
        np.hstack([g_ctx, np.ones((len(g_ctx), 1), dtype=np.int16)]),
        np.hstack([t_octx_np, np.ones((len(t_octx_np), 1), dtype=np.int16)]),
    ])
    ci_v = np.ascontiguousarray(all_ci7).view(np.dtype((np.void, 14))).ravel()
    uv_c, inv_c = np.unique(ci_v, return_inverse=True)
    del all_ci7, ci_v
    uci = uv_c.view(np.int16).reshape(-1, 7)
    dummy_b = np.zeros((len(uci), 26), dtype=np.int8)
    dummy_b[:, 6] = 15
    dummy_b[:, 19] = -15
    ux_c, _, _ = bgbot_cpp.encode_dcfn_v4_batch(dummy_b, uci[:, :6], uci[:, 6].astype(np.uint8), False, 4, IN_DIM_V4)
    ctx_table_g = torch.from_numpy(np.ascontiguousarray(ux_c[:, IN_BOARD_DIM_320:], dtype=np.float32)).to(device)

    n_gd = len(g_ctx)
    cid_g_nd = inv_c[0 : n_gd].astype(np.int32)
    cid_g_tk = inv_c[n_gd : 2 * n_gd].astype(np.int32)
    cid_g_op = inv_c[2 * n_gd : 3 * n_gd].astype(np.int32)
    cid_t_op = inv_c[3 * n_gd : 3 * n_gd + n_turns].astype(np.int32)
    del inv_c

    _, bnd_g_nd, _ = bgbot_cpp.encode_direct_context_batch(g_ctx, u_lim2[id_g], 24)
    _, bnd_g_tk, _ = bgbot_cpp.encode_direct_context_batch(g_tk_ctx, u_lim2[id_g], 24)
    bnd_g_op = bnd_g_nd
    alp_g, bet_g, bev_g, _ = compute_dt_affine_and_true_dt(g_ctx, g_htk, g_tk)
    del g_tk_ctx, g_ctx

    t_bnd_np = np.empty((n_turns, MAX_K, 2), dtype=np.float16)
    tb_chunk = 400_000
    for s in range(0, n_turns, tb_chunk):
        e = min(n_turns, s + tb_chunk)
        fb = t_bids_np[s:e].reshape(-1)
        fc = np.repeat(t_octx_np[s:e], MAX_K, axis=0)
        _, fbnd, _ = bgbot_cpp.encode_direct_context_batch(fc, u_lim2[fb], 24)
        t_bnd_np[s:e] = fbnd.astype(np.float16).reshape(e - s, MAX_K, 2)
        del fb, fc, fbnd
    del t_octx_np, u_lim2

    gold_meta_gpu = {
        "cid_nd": torch.from_numpy(cid_g_nd).to(device),
        "cid_tk": torch.from_numpy(cid_g_tk).to(device),
        "cid_op": torch.from_numpy(cid_g_op).to(device),
        "bnd_nd": torch.from_numpy(bnd_g_nd.astype(np.float16)).to(device),
        "bnd_tk": torch.from_numpy(bnd_g_tk.astype(np.float16)).to(device),
        "bnd_op": torch.from_numpy(bnd_g_op.astype(np.float16)).to(device),
        "nd": torch.from_numpy(g_nd).to(device),
        "tk": torch.from_numpy(g_tk).to(device),
        "op": torch.from_numpy(g_op).to(device),
        "htk": torch.from_numpy(g_htk.astype(bool)).to(device),
        "alp": torch.from_numpy(alp_g).to(device),
        "bet": torch.from_numpy(bet_g).to(device),
        "bev": torch.from_numpy(bev_g).to(device),
    }
    turns_meta_gpu = {
        "meq": torch.from_numpy(t_meq_np).to(device),
        "msk": torch.from_numpy(t_msk_np).to(device),
        "cid": torch.from_numpy(cid_t_op).to(device),
        "bnd": torch.from_numpy(t_bnd_np).to(device),
    }
    del t_meq_np, t_bnd_np, cid_g_nd, cid_g_tk, cid_g_op, cid_t_op
    bdb_excl6_g = torch.from_numpy(bdb_excl6).to(device)
    ro_dead_excl6_g = torch.from_numpy(ro_dead_excl6).to(device)
    dead_ctx23_g, dead_pay6_g = precompute_dead_context_payoffs_320(device)

    # Precompute upper-triangle pair indices (10 pairs for MAX_K=5)
    pair_i_list, pair_j_list, pair_is_top1 = [], [], []
    for i in range(MAX_K):
        for j in range(i + 1, MAX_K):
            pair_i_list.append(i)
            pair_j_list.append(j)
            pair_is_top1.append(i == 0)
    pair_i_g = torch.tensor(pair_i_list, dtype=torch.int64, device=device)
    pair_j_g = torch.tensor(pair_j_list, dtype=torch.int64, device=device)
    pair_top1_g = torch.tensor(pair_is_top1, dtype=torch.bool, device=device)

    host_ram_gb = (u_f16_279.nbytes + u_f32_18.nbytes) / (1024**3)
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"  Prepared {n_unique:,} unique zero-leakage boards ({time.perf_counter()-t_dedup:.1f}s) | "
        f"gold_3p_dec={n_gd:,}, gold_3p_turns={n_turns:,}, ro_dead={len(id_ro_dead):,}, bdb={len(id_bdb):,} | "
        f"HostTable={host_ram_gb:.2f} GiB, GPU_VRAM={vram_gb:.2f} GiB",
        flush=True,
    )

    tag = args.tag
    best_dcfn = ARTIFACTS_DIR / f"s13_{tag}_best.dcfn"
    best_plain_pt = ARTIFACTS_DIR / f"s13_{tag}_best_plain.pt"
    live_dcfn = ARTIFACTS_DIR / f"s13_{tag}_live.dcfn"
    log_path = ARTIFACTS_DIR / f"s13_{tag}_log.json"

    history: list[dict] = []
    best_comp = 1e9
    best_metrics: dict = {}

    @torch.no_grad()
    def eval_val3p_pr(plain_model: UnifiedDcfnV4Torch) -> float:
        if val_3p_turns is None:
            return -1.0
        vx_g = val_3p_turns["x"]
        vb_g = val_3p_turns["bnd"]
        preds = []
        for s in range(0, len(vx_g), 32768):
            raw = plain_model.val_head(plain_model.forward_trunk(vx_g[s : s + 32768])).squeeze(-1)
            v_mv = -torch.clamp(raw, min=vb_g[s : s + 32768, 0], max=vb_g[s : s + 32768, 1])
            preds.append(v_mv.cpu().numpy())
        p_all = np.concatenate(preds, axis=0)
        v_eq = val_3p_turns["meq"]
        v_of = val_3p_turns["offs"]
        err_sum = 0.0
        n_nontriv = 0
        for t in range(len(v_of) - 1):
            a0, a1 = int(v_of[t]), int(v_of[t + 1])
            teq = v_eq[a0:a1]
            if float(teq.max() - teq.min()) <= 1e-6:
                continue
            pick = int(np.argmax(p_all[a0:a1]))
            err_sum += max(0.0, float(teq.max() - teq[pick]))
            n_nontriv += 1
        return 500.0 * err_sum / max(1, n_nontriv)

    def eval_plain_model(plain_model: UnifiedDcfnV4Torch, stage_tag: str, step_num: int, nz_trunk: float) -> dict:
        nonlocal best_comp, best_metrics
        was_tr = plain_model.training
        plain_model.eval()
        plain_model.export_dcfn_v4(live_dcfn)
        metrics = evaluator.evaluate(live_dcfn, n_threads=24)
        val3p = eval_val3p_pr(plain_model)
        comp = metrics["money_pr"] + 0.14 * metrics["match5_pr"] + 0.008 * metrics["snake_pr_ro"]
        metrics["tag"] = stage_tag
        metrics["step"] = step_num
        metrics["trunk_nz_frac"] = round(nz_trunk, 4)
        metrics["val3p_chk_pr"] = round(val3p, 3)
        metrics["composite"] = round(comp, 4)
        metrics["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
        is_best = comp < best_comp
        if is_best:
            best_comp = comp
            best_metrics = dict(metrics)
            plain_model.export_dcfn_v4(best_dcfn)
            torch.save(plain_model.state_dict(), best_plain_pt)
        metrics["is_best"] = is_best
        history.append(metrics)
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        mark = " *** BEST ***" if is_best else ""
        print(
            f"  [{stage_tag} {step_num:5d}] ({metrics['elapsed_min']:.1f}m, nz={100*nz_trunk:.1f}%, val3P={val3p:.3f}) "
            f"Money1P={metrics['money_pr']:.3f} (Chk={metrics['money_chk_pr']:.3f}, Cub={metrics['money_cub_pr']:.3f}, "
            f"Dbl={metrics['money_dbl_pr']:.3f}, Tak={metrics['money_tak_pr']:.3f}, "
            f"Race={metrics['purerace_chk_pr']:.3f}, BDB={metrics['bdb_zone_chk_pr']:.3f}) | "
            f"Match5={metrics['match5_pr']:.3f} | Snake(RO)={metrics['snake_pr_ro']:.2f}{mark}",
            flush=True,
        )
        if was_tr:
            plain_model.train()
        return metrics

    def assemble_b297_on_gpu(f16_279_g: torch.Tensor, f32_18_g: torch.Tensor) -> torch.Tensor:
        return torch.cat([
            f16_279_g[:, :199].float(),
            f32_18_g[:, :4],
            f16_279_g[:, 199:].float(),
            f32_18_g[:, 4:],
        ], dim=-1)

    def run_dma_stage(
        model: nn.Module,
        is_bn_model: bool,
        stage_tag: str,
        n_steps: int,
        lr_start: float,
        lr_end: float,
        wd_val: float,
        use_ema: bool,
        eval_every: int,
    ) -> None:
        if n_steps <= 0:
            return
        print(
            f"  --- {stage_tag} ({'GraduatedFoldedBN' if is_bn_model else 'PlainMLP+EMA'}): "
            f"{n_steps} steps, lr={lr_start:.1e}->{lr_end:.1e}, wd={wd_val:.1e} ---",
            flush=True,
        )
        opt = build_decoupled_adamw(model, lr=lr_start, wd=wd_val)
        warmup = min(1500, max(200, n_steps // 18))

        def lr_lambda(step_i: int) -> float:
            if step_i < warmup:
                return float(step_i + 1) / float(warmup)
            prog = float(step_i - warmup) / float(max(1, n_steps - warmup))
            cos_v = 0.5 * (1.0 + np.cos(np.pi * prog))
            min_r = lr_end / lr_start
            return float(min_r + (1.0 - min_r) * cos_v)

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
        ema_net: UnifiedDcfnV4Torch | None = None
        if use_ema and not is_bn_model:
            ema_net = copy.deepcopy(model).eval()
            for p in ema_net.parameters():
                p.requires_grad_(False)

        dec_bs = 2048
        bdb_bs = 384
        ro_bs = 384
        turn_bs = 1920
        aux78_bs = 256
        n_bdb = len(id_bdb)
        n_ro_d = len(id_ro_dead)
        n_dctx = len(dead_ctx23_g)
        n_aux78 = len(aux78_gpu["x"])

        batch_q: queue.Queue = queue.Queue(maxsize=4)
        stop_ev = threading.Event()
        max_rows_step = dec_bs + bdb_bs + ro_bs + turn_bs * MAX_K
        n_ring = 8
        worker_rings = [
            [
                (
                    torch.empty((max_rows_step, 279), dtype=torch.float16, pin_memory=(device.type == "cuda")),
                    torch.empty((max_rows_step, 18), dtype=torch.float32, pin_memory=(device.type == "cuda")),
                    torch.empty((dec_bs,), dtype=torch.int64, pin_memory=(device.type == "cuda")),
                    torch.empty((bdb_bs,), dtype=torch.int64, pin_memory=(device.type == "cuda")),
                    torch.empty((ro_bs,), dtype=torch.int64, pin_memory=(device.type == "cuda")),
                    torch.empty((turn_bs,), dtype=torch.int64, pin_memory=(device.type == "cuda")),
                )
                for _ in range(n_ring)
            ]
            for _w in range(2)
        ]

        def prefetch_worker(worker_id: int, step_indices: range):
            try:
                local_rng = np.random.default_rng(950100 + worker_id * 10007 + hash(stage_tag) % 997)
                my_ring = worker_rings[worker_id]
                for loc_i, _ in enumerate(step_indices):
                    if stop_ev.is_set():
                        break
                    f16_buf, f32_buf, gi_buf, ki_buf, ri_buf, ti_buf = my_ring[loc_i % n_ring]
                    gi = gi_buf.numpy()
                    ki = ki_buf.numpy()
                    ri = ri_buf.numpy()
                    ti = ti_buf.numpy()

                    # O(1) Walker-Vose Alias importance draws for cube decisions & multi-move checker turns!
                    c_g = local_rng.integers(0, n_gd, size=dec_bs, dtype=np.int64)
                    u_g = local_rng.random(dec_bs, dtype=np.float32)
                    gi[:] = np.where(u_g < dec_alias_p[c_g], c_g, dec_alias_idx[c_g])

                    ki[:] = local_rng.integers(0, n_bdb, size=bdb_bs, dtype=np.int64)
                    ri[:] = local_rng.integers(0, n_ro_d, size=ro_bs, dtype=np.int64)

                    c_t = local_rng.integers(0, n_turns, size=turn_bs, dtype=np.int64)
                    u_t = local_rng.random(turn_bs, dtype=np.float32)
                    ti[:] = np.where(u_t < turn_alias_p[c_t], c_t, turn_alias_idx[c_t])

                    bids_dec = id_g[gi]
                    bids_bdb = id_bdb[ki]
                    bids_ro = id_ro_dead[ri]
                    tb_sub = t_bids_np[ti]
                    tm_sub = t_msk_np[ti]
                    bids_trn = tb_sub[tm_sub]

                    all_bids = np.concatenate([bids_dec, bids_bdb, bids_ro, bids_trn], axis=0)
                    n_tot = len(all_bids)
                    np.take(u_f16_279, all_bids, axis=0, out=f16_buf[:n_tot].numpy())
                    np.take(u_f32_18, all_bids, axis=0, out=f32_buf[:n_tot].numpy())
                    batch_q.put((f16_buf[:n_tot], f32_buf[:n_tot], gi_buf, ki_buf, ri_buf, ti_buf, len(bids_trn)))
            except BaseException as exc:
                batch_q.put(exc)

        th_list = []
        for wid in range(2):
            th = threading.Thread(target=prefetch_worker, args=(wid, range(wid, n_steps, 2)), daemon=True)
            th.start()
            th_list.append(th)

        copy_stream = torch.cuda.Stream(device=device)
        model.train()
        loss_acc = 0.0
        nz_acc = 0.0

        try:
            for st in range(1, n_steps + 1):
                q_item = batch_q.get(timeout=90.0)
                if isinstance(q_item, BaseException):
                    raise q_item
                f16_pin, f32_pin, gi_pin, ki_pin, ri_pin, ti_pin, n_trn_valid = q_item
                with torch.cuda.stream(copy_stream):
                    f16_g = f16_pin.to(device, non_blocking=True)
                    f32_g = f32_pin.to(device, non_blocking=True)
                    gi = gi_pin.to(device, non_blocking=True)
                    ki_idx = ki_pin.to(device, non_blocking=True)
                    ri_idx = ri_pin.to(device, non_blocking=True)
                    ti = ti_pin.to(device, non_blocking=True)
                torch.cuda.current_stream(device).wait_stream(copy_stream)

                opt.zero_grad(set_to_none=True)

                b297_all = assemble_b297_on_gpu(f16_g, f32_g)
                o1 = dec_bs
                o2 = o1 + bdb_bs
                o3 = o2 + ro_bs
                b297_dec = b297_all[:o1]
                b297_bdb = b297_all[o1:o2]
                b297_ro = b297_all[o2:o3]
                b297_trn = b297_all[o3:]
                assert len(b297_trn) == n_trn_valid

                # A. Pre-roll Two-Phase Cube Decisions
                htk = gold_meta_gpu["htk"][gi]
                cnd_d = ctx_table_g[gold_meta_gpu["cid_nd"][gi]]
                ctk_h = ctx_table_g[gold_meta_gpu["cid_tk"][gi[htk]]]
                cop_h = ctx_table_g[gold_meta_gpu["cid_op"][gi[htk]]]

                x_nd = torch.cat([b297_dec, cnd_d], dim=-1)
                b297_dec_h = b297_dec[htk]
                x_tk = torch.cat([b297_dec_h, ctk_h], dim=-1)
                x_op = torch.cat([b297_dec_h, cop_h], dim=-1)

                bnd_nd = gold_meta_gpu["bnd_nd"][gi].float()
                bnd_tk_h = gold_meta_gpu["bnd_tk"][gi[htk]].float()
                bnd_op_h = gold_meta_gpu["bnd_op"][gi[htk]].float()
                t_nd = gold_meta_gpu["nd"][gi]
                t_tk_h = gold_meta_gpu["tk"][gi[htk]]
                t_op_h = gold_meta_gpu["op"][gi[htk]]
                alp_h = gold_meta_gpu["alp"][gi[htk]]
                bet_h = gold_meta_gpu["bet"][gi[htk]]
                bev_h = gold_meta_gpu["bev"][gi[htk]]

                # B. Exact BearoffDB + Exact Rollout/High-Ply Contact Dead-Cube 28-Context Closure
                dci_b = torch.randint(0, n_dctx, (bdb_bs,), device=device)
                x_bdb = torch.cat([b297_bdb, dead_ctx23_g[dci_b]], dim=-1)
                pay_b = dead_pay6_g[dci_b]
                y_bdb = (bdb_excl6_g[ki_idx] * pay_b).sum(dim=-1)
                bnd_bdb = torch.stack([pay_b[:, 5], pay_b[:, 2]], dim=-1)

                dci_r = torch.randint(0, n_dctx, (ro_bs,), device=device)
                x_ro = torch.cat([b297_ro, dead_ctx23_g[dci_r]], dim=-1)
                pay_r = dead_pay6_g[dci_r]
                y_ro = (ro_dead_excl6_g[ri_idx] * pay_r).sum(dim=-1)
                bnd_ro = torch.stack([pay_r[:, 5], pay_r[:, 2]], dim=-1)

                # C. Complete Multi-Move 3-Ply + CRN-2T Checker Turns [turn_bs, MAX_K=5]
                tb_meq = turns_meta_gpu["meq"][ti]
                tb_msk = turns_meta_gpu["msk"][ti]
                tb_c23 = ctx_table_g[turns_meta_gpu["cid"][ti]]
                tb_bnd = turns_meta_gpu["bnd"][ti].float()

                flat_msk = tb_msk.view(-1)
                valid_c23 = tb_c23.unsqueeze(1).expand(-1, MAX_K, -1).reshape(-1, 23)[flat_msk]
                valid_bnd = tb_bnd.view(-1, 2)[flat_msk]
                x_turns = torch.cat([b297_trn, valid_c23], dim=-1)

                # D. Auxiliary 78-Way Distributional Slice
                oi = torch.randint(0, n_aux78, (aux78_bs,), device=device)
                x_aux78 = aux78_gpu["x"][oi].float()

                m0 = len(x_nd)
                m1 = m0 + len(x_tk)
                m2 = m1 + len(x_op)
                m3 = m2 + len(x_bdb)
                m4 = m3 + len(x_ro)
                m5 = m4 + len(x_turns)

                x_cat = torch.cat([x_nd, x_tk, x_op, x_bdb, x_ro, x_turns, x_aux78], dim=0)
                if is_bn_model:
                    h_all, raw_all, nz_f = model.forward_trunk_val_stats(x_cat)
                else:
                    h_all, raw_all, _l1_unused, nz_f = model.forward_trunk_val_l1(x_cat)
                nz_acc += nz_f

                p_nd = torch.clamp(raw_all[:m0], min=bnd_nd[:, 0], max=bnd_nd[:, 1])
                p_tk = torch.clamp(raw_all[m0:m1], min=bnd_tk_h[:, 0], max=bnd_tk_h[:, 1])
                p_op = torch.clamp(raw_all[m1:m2], min=bnd_op_h[:, 0], max=bnd_op_h[:, 1])
                p_bdb = torch.clamp(raw_all[m2:m3], min=bnd_bdb[:, 0], max=bnd_bdb[:, 1])
                p_ro = torch.clamp(raw_all[m3:m4], min=bnd_ro[:, 0], max=bnd_ro[:, 1])
                v_moves_valid = -torch.clamp(raw_all[m4:m5], min=valid_bnd[:, 0], max=valid_bnd[:, 1])

                # Auxiliary 78-way joint outcome distribution loss
                logits78 = model.out78_head(h_all[m5:]).masked_fill(~aux78_gpu["msk"][oi], -1e9)
                log_q78 = F.log_softmax(logits78, dim=-1)
                ce78 = -(aux78_gpu["p78"][oi] * log_q78).sum(dim=-1)
                brier78 = (log_q78.exp() - aux78_gpu["p78"][oi]).square().sum(dim=-1)
                w78 = aux78_gpu["w"][oi]
                loss_aux78 = (w78 * (ce78 + 1.5 * brier78)).mean() / w78.mean()

                # Pre-roll Two-Phase Cube Losses
                loss_nd = F.smooth_l1_loss(p_nd, t_nd, beta=0.016)
                loss_bdb = F.smooth_l1_loss(p_bdb, y_bdb, beta=0.008)
                loss_ro_dead = F.smooth_l1_loss(p_ro, y_ro, beta=0.014)

                t_nd_h = t_nd[htk]
                p_dt = torch.where(bev_h & (p_tk < 0.0), 4.0 * p_tk, alp_h * p_tk + bet_h)
                t_dt = torch.where(bev_h & (t_tk_h < 0.0), 4.0 * t_tk_h, alp_h * t_tk_h + bet_h)

                wtk = torch.where(
                    (t_dt >= 0.45) & (t_dt <= 1.45),
                    4.8,
                    torch.where((t_dt >= -0.25) & (t_dt <= 1.75), 1.8, 0.55),
                )
                loss_tk = (wtk * F.smooth_l1_loss(p_tk, t_tk_h, beta=0.016, reduction="none")).mean() / wtk.mean()

                p_offer = torch.clamp(p_dt, max=1.0)
                t_offer = torch.clamp(t_dt, max=1.0)
                loss_op = F.smooth_l1_loss(p_op, t_op_h, beta=0.016)
                loss_op_cons = F.smooth_l1_loss(p_op, torch.maximum(p_nd[htk], p_offer).detach(), beta=0.010)

                t_dbl_adv = t_offer - t_nd_h
                p_dbl_adv = p_offer - p_nd[htk]
                w_dbl = torch.where(t_dbl_adv.abs() < 0.16, 4.8, 0.85)
                loss_dbl_m = (w_dbl * F.smooth_l1_loss(p_dbl_adv, t_dbl_adv, beta=0.012, reduction="none")).mean() / w_dbl.mean()

                tk_zone = (t_dt >= 0.45) & (t_dt <= 1.55)
                if tk_zone.any():
                    w_tak = torch.where((t_dt[tk_zone] - 1.0).abs() < 0.20, 3.8, 1.2)
                    loss_tak_m = (
                        w_tak * F.smooth_l1_loss(1.0 - p_dt[tk_zone], 1.0 - t_dt[tk_zone], beta=0.012, reduction="none")
                    ).mean() / w_tak.mean()
                else:
                    loss_tak_m = p_nd.sum() * 0.0

                # Bellman-Exact All-Pairs Intra-Turn Difference Loss + Zero-At-Truth Regret Hinge!
                pred_mat = torch.full((turn_bs, MAX_K), -1e4, dtype=torch.float32, device=device)
                pred_mat.view(-1)[flat_msk] = v_moves_valid

                p_pairs = pred_mat[:, pair_i_g] - pred_mat[:, pair_j_g]
                t_pairs = (tb_meq[:, pair_i_g] - tb_meq[:, pair_j_g]).clamp(min=0.0)
                m_pairs = tb_msk[:, pair_i_g] & tb_msk[:, pair_j_g]

                top1_boost = torch.where(
                    pair_top1_g.unsqueeze(0),
                    torch.where(t_pairs < 0.030, 6.5, torch.where(t_pairs < 0.100, 3.0, 1.05)),
                    torch.where(t_pairs < 0.040, 1.35, 0.50),
                )
                pair_err = F.smooth_l1_loss(p_pairs, t_pairs, beta=0.0035, reduction="none")
                loss_pairs_all = (top1_boost[m_pairs] * pair_err[m_pairs]).mean() / top1_boost[m_pairs].mean()

                # Zero-beyond-margin regret-weighted soft-hinge on Top-1 vs alternatives:
                alt_msk = tb_msk[:, 1:]
                p_diff1 = pred_mat[:, 0:1] - pred_mat[:, 1:]
                t_diff1 = (tb_meq[:, 0:1] - tb_meq[:, 1:]).clamp(min=0.0)
                safe_margin = torch.minimum(0.75 * t_diff1, torch.full_like(t_diff1, 0.006))
                hinge_viol = 0.002 * F.softplus((safe_margin - p_diff1) / 0.002)
                loss_order = (t_diff1[alt_msk] * hinge_viol[alt_msk]).mean() * 48.0

                true_valid = tb_meq.view(-1)[flat_msk]
                loss_move_lvl = F.smooth_l1_loss(v_moves_valid, true_valid, beta=0.016)

                loss = (
                    0.95 * loss_nd
                    + 1.30 * loss_tk
                    + 1.05 * loss_op
                    + 0.30 * loss_op_cons
                    + 1.30 * loss_dbl_m
                    + 1.55 * loss_tak_m
                    + 1.15 * loss_bdb
                    + 0.85 * loss_ro_dead
                    + 5.20 * loss_pairs_all
                    + 1.20 * loss_order
                    + 1.10 * loss_move_lvl
                    + 0.050 * loss_aux78
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

                if ema_net is not None:
                    cur_decay = min(0.9994, 1.0 - 1.0 / (50.0 + st))
                    update_ema(ema_net, model, cur_decay)

                loss_acc += float(loss.item())

                if st % eval_every == 0 or st == n_steps:
                    denom = min(eval_every, st)
                    mean_nz = nz_acc / denom
                    print(f"    {stage_tag} step {st:5d}/{n_steps}: avg_loss={loss_acc/denom:.5f}, mean_nz={100*mean_nz:.1f}%", flush=True)
                    loss_acc = 0.0
                    nz_acc = 0.0
                    if is_bn_model:
                        model.eval()
                        folded = model.fold_to_dcfn_v4()
                        eval_plain_model(folded, stage_tag, st, mean_nz)
                        model.train()
                    else:
                        eval_plain_model(ema_net if ema_net is not None else model, stage_tag + "_ema", st, mean_nz)
        finally:
            stop_ev.set()
            while not batch_q.empty():
                try:
                    batch_q.get_nowait()
                except queue.Empty:
                    break
            for th in th_list:
                th.join(timeout=2.0)

    # Stage A: Graduated FoldedBN Pre-Conditioning
    bn_net = GraduatedFoldedBnV4(hidden_dims, layer_biases, in_dim=IN_DIM_V4).to(device)
    run_dma_stage(
        bn_net, True, "stA_bn", args.stage_a_steps,
        lr_start=1.8e-3, lr_end=2.6e-4, wd_val=2.0e-4, use_ema=False, eval_every=6000,
    )

    # Refresh BatchNorm running stats over 60 batches before 0-ULP algebraic folding
    bn_net.train()
    for b in bn_net.bns:
        b.momentum = 0.08
    with torch.no_grad():
        for _ in range(60):
            gi_np = rng.integers(0, n_gd, size=2048, dtype=np.int64)
            ti_np = rng.integers(0, n_turns, size=1024, dtype=np.int64)
            b_dec = assemble_b297_on_gpu(
                torch.from_numpy(u_f16_279[id_g[gi_np]]).to(device),
                torch.from_numpy(u_f32_18[id_g[gi_np]]).to(device),
            )
            gi_t = torch.from_numpy(gi_np).to(device)
            x1 = torch.cat([b_dec, ctx_table_g[gold_meta_gpu["cid_nd"][gi_t]]], dim=-1)

            tb_s = t_bids_np[ti_np]
            tm_s = t_msk_np[ti_np]
            b_trn = assemble_b297_on_gpu(
                torch.from_numpy(u_f16_279[tb_s[tm_s]]).to(device),
                torch.from_numpy(u_f32_18[tb_s[tm_s]]).to(device),
            )
            ti_t = torch.from_numpy(ti_np).to(device)
            c_trn = ctx_table_g[turns_meta_gpu["cid"][ti_t]].unsqueeze(1).expand(-1, MAX_K, -1).reshape(-1, 23)[turns_meta_gpu["msk"][ti_t].view(-1)]
            x2 = torch.cat([b_trn, c_trn], dim=-1)
            _ = bn_net.forward_val(torch.cat([x1, x2], dim=0))
    bn_net.eval()
    plain_net = bn_net.fold_to_dcfn_v4()
    del bn_net

    # Stage B: PlainMLP + Polyak EMA (zero L1 shrinkage!)
    run_dma_stage(
        plain_net, False, "stB_plain", args.stage_b_steps,
        lr_start=2.6e-4, lr_end=2.0e-6, wd_val=1.2e-4, use_ema=True, eval_every=4000,
    )

    del gold_meta_gpu, turns_meta_gpu, aux78_gpu, u_f16_279, u_f32_18, t_bids_np, t_msk_np
    if val_3p_turns is not None:
        del val_3p_turns
    torch.cuda.empty_cache()

    # Stage C: Frozen-Trunk 78-Way `CubefulOutcomes` Polish (0.000 scalar PR drift)
    print(f"\n=== [Stage C: Frozen-Trunk 78-Way Outcomes Polish ({args.phase3_steps} steps)] ===", flush=True)
    net = UnifiedDcfnV4Torch(hidden_dims, in_dim=IN_DIM_V4).to(device)
    net.load_state_dict(torch.load(best_plain_pt, map_location=device, weights_only=True))
    for p in net.layers.parameters():
        p.requires_grad_(False)
    for p in net.val_head.parameters():
        p.requires_grad_(False)
    for p in net.out78_head.parameters():
        p.requires_grad_(True)

    dead_aug2 = build_dead_cube_augmentation(rng, forb_v, n_rows=140_000)
    out_b2 = np.concatenate([ro_b, dead_aug2["boards"]], axis=0)
    out_c2 = np.concatenate([ro_c, dead_aug2["ctx"]], axis=0)
    out_ica2 = np.concatenate([ro_ica, np.zeros(len(dead_aug2["boards"]), dtype=np.uint8)], axis=0)
    out_p78_2 = np.clip(np.concatenate([ro_p78, dead_aug2["out78"]], axis=0), 0.0, 1.0)
    out_p78_2 /= np.maximum(1e-8, out_p78_2.sum(axis=1, keepdims=True))
    out_w2 = np.concatenate([
        np.full(len(ro_b), 4.5, dtype=np.float32),
        np.ones(len(dead_aug2["boards"]), dtype=np.float32),
    ])
    out_x2, _, out_msk2 = bgbot_cpp.encode_dcfn_v4_batch(out_b2, out_c2, out_ica2, True, 28, IN_DIM_V4)
    net.eval()
    with torch.no_grad():
        h_out_g = torch.cat(
            [net.forward_trunk(torch.from_numpy(out_x2[s : s + 32768]).to(device)).half() for s in range(0, len(out_x2), 32768)],
            dim=0,
        )
    del out_x2, dead_aug2
    p78_g = torch.from_numpy(out_p78_2).to(device)
    msk78_g = torch.from_numpy(out_msk2.astype(bool)).to(device)
    w78_g = torch.from_numpy(out_w2).to(device)

    opt78 = torch.optim.AdamW(net.out78_head.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sch78 = torch.optim.lr_scheduler.CosineAnnealingLR(opt78, T_max=args.phase3_steps, eta_min=2e-5)
    for _st in range(1, args.phase3_steps + 1):
        opt78.zero_grad(set_to_none=True)
        idx = torch.randint(0, len(h_out_g), (2048,), device=device)
        logits = net.out78_head(h_out_g[idx].float()).masked_fill(~msk78_g[idx], -1e9)
        log_q = F.log_softmax(logits, dim=-1)
        ce = -(p78_g[idx] * log_q).sum(dim=-1)
        brier = (log_q.exp() - p78_g[idx]).square().sum(dim=-1)
        loss78 = (w78_g[idx] * (ce + 1.8 * brier)).mean() / w78_g[idx].mean()
        loss78.backward()
        opt78.step()
        sch78.step()
    del h_out_g, p78_g, msk78_g, w78_g

    # Audit held-out ND + TK Brier78 & per-layer active neuron statistics
    rp_va = np.load(AWS_CORPUS_V1 / "rollout_rp78_calib_val.npz")
    va_b = np.array(rp_va["boards"], dtype=np.int8)
    va_c = np.array(rp_va["ctx"], dtype=np.int16)
    va_htk = np.array(rp_va["has_tk"], dtype=np.uint8)
    va_tkm = va_htk == 1
    va_all_b = np.concatenate([va_b, va_b[va_tkm]], axis=0)
    va_all_c = np.concatenate([va_c, make_take_ctx_i16(va_c[va_tkm])], axis=0)
    va_all_p78 = np.concatenate([rp_va["nd_out78"], rp_va["tk_out78"][va_tkm]], axis=0)
    va_x, _, va_msk = bgbot_cpp.encode_dcfn_v4_batch(va_all_b, va_all_c, np.zeros(len(va_all_b), dtype=np.uint8), True, 16, IN_DIM_V4)

    layer_stats = []
    with torch.no_grad():
        h_cur = torch.from_numpy(va_x).to(device)
        for li, lin in enumerate(net.layers):
            h_cur = torch.relu(lin(h_cur))
            u_nz = (h_cur > 0).float().mean(0)
            mean_pct = 100.0 * float(u_nz.mean().item())
            layer_stats.append({
                "layer": li,
                "width": int(h_cur.shape[1]),
                "mean_nz_pct": round(mean_pct, 2),
                "mean_active_units": round(int(h_cur.shape[1]) * mean_pct / 100.0, 1),
                "dead_lt_0p5pct": int((u_nz < 0.005).sum().item()),
                "alive_ge_5pct": int((u_nz >= 0.05).sum().item()),
            })
        vlog = net.out78_head(h_cur).masked_fill(~torch.from_numpy(va_msk.astype(bool)).to(device), -1e9)
        vq = torch.softmax(vlog, dim=-1).cpu().numpy()
    brier_all = float(np.mean(np.sum((vq - va_all_p78) ** 2, axis=-1)))
    brier_nd = float(np.mean(np.sum((vq[: len(va_b)] - rp_va["nd_out78"]) ** 2, axis=-1)))

    # Stage D: Fit Frozen-Trunk 6-Class Masked Cubeless Probability Head & Export flags=3 .dcfn
    print(f"\n=== [Stage D: Frozen-Trunk 5-Way Cubeless Probability Head ({args.cl_steps} steps)] ===", flush=True)
    final_dcfn = ARTIFACTS_DIR / f"s13_v2_{tag}_cl6.dcfn"
    final_pt = ARTIFACTS_DIR / f"s13_v2_{tag}_cl6.pt"
    cl_stats = fit_frozen_cl6_head_and_export(
        net, ro_dead_boards, ro_dead_excl6, bdb_boards, bdb_excl6, forb_v, device,
        final_dcfn, final_pt, cl_steps=args.cl_steps,
    )

    fin_m = evaluator.evaluate(final_dcfn, n_threads=24)
    eng_f = bgbot_cpp.DirectCubefulEngine(str(final_dcfn))
    ts0 = time.perf_counter()
    eng_f.batch_checker_play(evaluator.money_chk_reqs, 1, 1, True, False, 64, 5, 0.08, False)
    ts1 = time.perf_counter()
    eng_f.batch_checker_play(evaluator.money_chk_reqs, 1, 1, True, False, 64, 5, 0.08, True)
    ts2 = time.perf_counter()
    eng_f.batch_cube_action(evaluator.money_cub_reqs, 1, 1, True, False, 64, True)
    ts3 = time.perf_counter()

    fin_m["hidden_dims"] = list(hidden_dims)
    fin_m["layer_biases"] = list(layer_biases)
    fin_m["heldout_brier78_all_branches"] = round(brier_all, 5)
    fin_m["heldout_brier78_nd"] = round(brier_nd, 5)
    fin_m["layer_stats"] = layer_stats
    fin_m.update(cl_stats)
    fin_m["speed_1t_checker_fast_sec"] = round(ts1 - ts0, 3)
    fin_m["speed_1t_checker_full78_cl_sec"] = round(ts2 - ts1, 3)
    fin_m["speed_1t_cube_full78_cl_sec"] = round(ts3 - ts2, 4)
    fin_m["dcfn_bytes"] = final_dcfn.stat().st_size
    fin_m["total_elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    (ARTIFACTS_DIR / f"s13_v2_{tag}_summary.json").write_text(json.dumps(fin_m, indent=2), encoding="utf-8")
    print(f"\n=== [FINAL STAGE 13 UNCRUSHED 23M SUMMARY] ===\n{json.dumps(fin_m, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
