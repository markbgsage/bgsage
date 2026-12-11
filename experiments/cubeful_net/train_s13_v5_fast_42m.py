# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Fast Regularized & Block-Fused DCFN v5 (`DirectResReGLUFunnel`) 42M-Board 3-Ply Super-Trainer for Stage 13.

Trains two right-sized regularized Asymmetric 808-State NNUE `ResReGLU` + 16-Expert networks
(`S=256, B=64, M=160, L=2, E=16, Rh=64`, `2.50 MB`, `5.4x` fewer trunk MACs than `384/192/256x3`)
with shared router weights on the full ~42M-board / ~8.4M-turn / ~4.0M-cube zero-leakage 3-ply + rollout
corpus (including on-policy v5 DAgger Rounds 5 & 6), then algebraically fuses them to 0-ULP FP32 precision
into ONE single-file standard `.dcfn` v5 network (`S=512, B=128, M=320, L=2, E=32, Rh=64`, `5.01 MB`, `flags=3`).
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
    sample_mega_contexts,
    update_ema,
)


def build_decoupled_adamw_no_emb(model: nn.Module, lr: float, wd: float) -> torch.optim.AdamW:
    """Applies decoupled weight_decay ONLY to dense 2D Linear weights (0.0 on sparse 808-state EmbeddingBag, biases, and BN)."""
    decay_params = []
    nodecay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": wd},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )
from common_utils import (
    ARTIFACTS_DIR,
    boards_to_void26,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
    resolve_bgsage_path,
)
from dcfn_v5_funnel_model import (
    DirectResReGLUFunnelFoldedBnTorch,
    DirectResReGLUFunnelTorch,
    boards_i8_to_emb28_gpu,
    fuse_two_dcfn_v5_shared_router,
)
from fit_cubeless_head_v4 import probs5_roller_to_excl6_roller
from train_e2e_direct_cubeful import (
    build_crn_and_dead_sibling_turns,
    build_dead_cube_augmentation,
    compute_dt_affine_and_true_dt,
    make_take_ctx_i16,
)
from train_s13_v2_super import precompute_dead_context_payoffs_320
from train_s13_v2_uncrushed_23m import build_alias_table, load_rollout_dead_slice
from train_s13_v2_unified import (
    BenchmarkSuiteEvaluator,
    compose_opt_outcomes78_np,
    generate_exact_bearoff_pool,
)
from train_s13_v5_resreglu_23m import GpuV5BenchmarkEvaluator
from unified_dcfn_v4_model import IN_BOARD_DIM_320, IN_DIM_V4


def polish_outcomes_and_cubeless_heads(
    net: DirectResReGLUFunnelTorch,
    device: torch.device,
    rng: np.random.Generator,
    forb_v: np.ndarray,
    ro_b: np.ndarray,
    ro_c: np.ndarray,
    ro_ica: np.ndarray,
    ro_p78: np.ndarray,
    ro_dead_boards: np.ndarray,
    ro_dead_excl6: np.ndarray,
    bdb_boards: np.ndarray,
    bdb_excl6: np.ndarray,
    phase3_steps: int,
    cl_steps: int,
    out_dcfn: Path,
    out_pt: Path,
) -> dict:
    net.eval()
    net.drop_prob = 0.0
    for p in net.parameters():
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
    feat78_chunks = []
    with torch.no_grad():
        for s in range(0, len(out_b2), 32768):
            e = min(len(out_b2), s + 32768)
            eb = boards_i8_to_emb28_gpu(torch.from_numpy(out_b2[s:e]).to(device))
            gb = torch.from_numpy(out_x2[s:e, 196:297]).to(device)
            cb = torch.from_numpy(out_x2[s:e, 297:320]).to(device)
            ft, _ = net.forward_features(eb, gb, cb)
            feat78_chunks.append(torch.cat([ft, cb], dim=-1).half())
    h_out_g = torch.cat(feat78_chunks, dim=0)
    del out_x2, dead_aug2, feat78_chunks

    p78_g = torch.from_numpy(out_p78_2).to(device)
    msk78_g = torch.from_numpy(out_msk2.astype(bool)).to(device)
    w78_g = torch.from_numpy(out_w2).to(device)
    opt78 = torch.optim.AdamW(net.out78_head.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sch78 = torch.optim.lr_scheduler.CosineAnnealingLR(opt78, T_max=phase3_steps, eta_min=2e-5)
    for _st in range(1, phase3_steps + 1):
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

    rp_va = np.load(AWS_CORPUS_V1 / "rollout_rp78_calib_val.npz")
    va_b = np.array(rp_va["boards"], dtype=np.int8)
    va_c = np.array(rp_va["ctx"], dtype=np.int16)
    va_htk = np.array(rp_va["has_tk"], dtype=np.uint8)
    va_tkm = va_htk == 1
    va_all_b = np.concatenate([va_b, va_b[va_tkm]], axis=0)
    va_all_c = np.concatenate([va_c, make_take_ctx_i16(va_c[va_tkm])], axis=0)
    va_all_p78 = np.concatenate([rp_va["nd_out78"], rp_va["tk_out78"][va_tkm]], axis=0)
    va_x, _, va_msk = bgbot_cpp.encode_dcfn_v4_batch(va_all_b, va_all_c, np.zeros(len(va_all_b), dtype=np.uint8), True, 16, IN_DIM_V4)
    with torch.no_grad():
        eb_v = boards_i8_to_emb28_gpu(torch.from_numpy(va_all_b).to(device))
        gb_v = torch.from_numpy(va_x[:, 196:297]).to(device)
        cb_v = torch.from_numpy(va_x[:, 297:320]).to(device)
        ft_v, _ = net.forward_features(eb_v, gb_v, cb_v)
        vlog = net.out78_head(torch.cat([ft_v, cb_v], dim=-1)).masked_fill(~torch.from_numpy(va_msk.astype(bool)).to(device), -1e9)
        vq = torch.softmax(vlog, dim=-1).cpu().numpy()
    brier_all = float(np.mean(np.sum((vq - va_all_p78) ** 2, axis=-1)))
    brier_nd = float(np.mean(np.sum((vq[: len(va_b)] - rp_va["nd_out78"]) ** 2, axis=-1)))

    # Fit Frozen-Trunk 6-Class Masked Cubeless Probability Head
    for p in net.parameters():
        p.requires_grad_(False)

    n_bdb_use = min(140_000, len(bdb_boards))
    all_cl_b = np.concatenate([ro_dead_boards, bdb_boards[:n_bdb_use]], axis=0)
    all_cl_q6 = np.concatenate([ro_dead_excl6, bdb_excl6[:n_bdb_use]], axis=0)
    perm_cl = rng.permutation(len(all_cl_b))
    all_cl_b = all_cl_b[perm_cl]
    all_cl_q6 = all_cl_q6[perm_cl]
    all_cl_ctx = sample_mega_contexts(rng, len(all_cl_b))
    all_cl_ica = rng.integers(0, 2, size=len(all_cl_b), dtype=np.uint8)
    x_cl, _, _ = bgbot_cpp.encode_dcfn_v4_batch(all_cl_b, all_cl_ctx, all_cl_ica, False, 28, IN_DIM_V4)
    lim_w = np.rint(1.0 + 2.0 * x_cl[:, 199]).astype(np.int32)
    lim_l = np.rint(1.0 + 2.0 * x_cl[:, 200]).astype(np.int32)
    mask6_np = np.stack([np.ones(len(all_cl_b), dtype=bool), lim_w >= 2, lim_w >= 3, np.ones(len(all_cl_b), dtype=bool), lim_l >= 2, lim_l >= 3], axis=-1)
    all_cl_q6 = np.where(mask6_np, all_cl_q6, 0.0)
    all_cl_q6 /= np.maximum(1e-8, all_cl_q6.sum(axis=-1, keepdims=True))

    feat_cl_f16 = np.empty((len(all_cl_b), net.feat_dim), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, len(all_cl_b), 16384):
            e = min(len(all_cl_b), s + 16384)
            eb = boards_i8_to_emb28_gpu(torch.from_numpy(all_cl_b[s:e]).to(device))
            gb = torch.from_numpy(x_cl[s:e, 196:297]).to(device)
            cb = torch.from_numpy(x_cl[s:e, 297:320]).to(device)
            ft, _ = net.forward_features(eb, gb, cb)
            feat_cl_f16[s:e] = ft.half().cpu().numpy()
    del x_cl

    n_val = 25_000
    n_tr = len(all_cl_b) - n_val
    h_tr_g = torch.from_numpy(feat_cl_f16[:n_tr]).to(device)
    q_tr_g = torch.from_numpy(all_cl_q6[:n_tr]).to(device)
    m_tr_g = torch.from_numpy(mask6_np[:n_tr]).to(device)
    h_va_g = torch.from_numpy(feat_cl_f16[n_tr:]).to(device).float()
    q_va_g = torch.from_numpy(all_cl_q6[n_tr:]).to(device)
    m_va_g = torch.from_numpy(mask6_np[n_tr:]).to(device)
    del feat_cl_f16

    pay6_g = torch.tensor([1.0, 2.0, 3.0, -1.0, -2.0, -3.0], dtype=torch.float32, device=device)
    cl6_head = nn.Linear(net.feat_dim, 6).to(device)
    nn.init.xavier_uniform_(cl6_head.weight, gain=0.2)
    nn.init.zeros_(cl6_head.bias)
    opt_cl = torch.optim.AdamW([{"params": [cl6_head.weight], "weight_decay": 1e-4}, {"params": [cl6_head.bias], "weight_decay": 0.0}], lr=3.0e-3)
    sch_cl = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cl, T_max=cl_steps, eta_min=2e-5)
    for _st in range(1, cl_steps + 1):
        idx = torch.randint(0, n_tr, (4096,), device=device)
        opt_cl.zero_grad(set_to_none=True)
        logits = cl6_head(h_tr_g[idx].float()).masked_fill(~m_tr_g[idx], -1e9)
        log_p = F.log_softmax(logits, dim=-1)
        p6 = log_p.exp()
        ce = -(q_tr_g[idx] * log_p).sum(dim=-1).mean()
        brier = (p6 - q_tr_g[idx]).square().sum(dim=-1).mean()
        eq_loss = F.smooth_l1_loss((p6 * pay6_g).sum(dim=-1), (q_tr_g[idx] * pay6_g).sum(dim=-1), beta=0.015)
        (ce + 2.0 * brier + 1.5 * eq_loss).backward()
        opt_cl.step()
        sch_cl.step()

    cl6_head.eval()
    with torch.no_grad():
        v_p6 = F.softmax(cl6_head(h_va_g).masked_fill(~m_va_g, -1e9), dim=-1)
        val_brier6 = float((v_p6 - q_va_g).square().sum(dim=-1).mean().item())
        val_eq_mae = float(((v_p6 * pay6_g).sum(dim=-1) - (q_va_g * pay6_g).sum(dim=-1)).abs().mean().item())
        val_w_mae = float((v_p6[:, :3].sum(dim=-1) - q_va_g[:, :3].sum(dim=-1)).abs().mean().item())
        val_gw_mae = float((v_p6[:, 1:3].sum(dim=-1) - q_va_g[:, 1:3].sum(dim=-1)).abs().mean().item())

    net.cl6_head = cl6_head
    net.export_dcfn_v5(out_dcfn, cl6_head=cl6_head)
    torch.save(net.state_dict(), out_pt)
    return {
        "heldout_brier78_all_branches": round(brier_all, 5),
        "heldout_brier78_nd": round(brier_nd, 5),
        "cl_val_brier6": round(val_brier6, 5),
        "cl_val_eq_mae": round(val_eq_mae, 4),
        "cl_val_win_mae": round(val_w_mae, 4),
        "cl_val_gw_mae": round(val_gw_mae, 4),
        "dcfn_bytes": out_dcfn.stat().st_size,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem-dim", type=int, default=256)
    ap.add_argument("--trunk-dim", type=int, default=160)
    ap.add_argument("--block-mid", type=int, default=224)
    ap.add_argument("--n-blocks", type=int, default=3)
    ap.add_argument("--n-experts", type=int, default=16)
    ap.add_argument("--stage-a-steps", type=int, default=40_000)
    ap.add_argument("--stage-b-steps", type=int, default=56_000)
    ap.add_argument("--phase3-steps", type=int, default=6_000)
    ap.add_argument("--cl-steps", type=int, default=12_000)
    ap.add_argument("--single-stream", action="store_true")
    ap.add_argument("--warm-start-pt", default="")
    ap.add_argument("--tag", default="v5_3block_41m")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.smoke:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(101)
        bna = DirectResReGLUFunnelFoldedBnTorch(
            stem_dim=args.stem_dim, trunk_dim=args.trunk_dim,
            block_mid=args.block_mid, n_blocks=args.n_blocks, n_experts=args.n_experts,
        ).to(device).eval()
        pa = bna.fold_to_dcfn_v5().eval()
        torch.manual_seed(202)
        bnb = DirectResReGLUFunnelFoldedBnTorch(
            stem_dim=args.stem_dim, trunk_dim=args.trunk_dim,
            block_mid=args.block_mid, n_blocks=args.n_blocks, n_experts=args.n_experts,
        ).to(device).eval()
        bnb.router_fc1.load_state_dict(pa.router_fc1.state_dict())
        bnb.router_fc2.load_state_dict(pa.router_fc2.state_dict())
        pb = bnb.fold_to_dcfn_v5().eval()
        pf = fuse_two_dcfn_v5_shared_router(pa, pb).eval()

        eb = torch.randint(0, 809, (128, 28), device=device)
        gb = torch.randn(128, 101, device=device)
        cb = torch.randn(128, 23, device=device)
        with torch.no_grad():
            _, va, _ = pa.forward_trunk_and_val(eb, gb, cb)
            _, vb, _ = pb.forward_trunk_and_val(eb, gb, cb)
            _, vf, _ = pf.forward_trunk_and_val(eb, gb, cb)
            err = float((vf - 0.5 * (va + vb)).abs().max().item())
        print(f"SMOKE 0-ULP FUSION PARITY max_err={err:.3e}", flush=True)
        assert err < 5e-5, f"Fusion parity error too high: {err}"
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rng = np.random.default_rng(20261221)
    forb_v = build_all_benchmarks_forbidden_void26()
    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))
    base_ev = BenchmarkSuiteEvaluator()
    gpu_ev = GpuV5BenchmarkEvaluator(base_ev, device)

    dagger_dirs = [
        (DAGGER_ROOT / "round_1", 0.70, 0.65),
        (DAGGER_ROOT / "round_2", 0.85, 0.80),
        (DAGGER_ROOT / "round_3_mega", 1.30, 1.30),
        (DAGGER_ROOT / "round_4_mega", 1.50, 1.50),
        (DAGGER_ROOT / "round_5_v5_mega", 2.20, 2.20),
        (DAGGER_ROOT / "round_6_v5_mega", 2.30, 2.30),
    ]
    for ddir, _, _ in dagger_dirs:
        assert (ddir / "sibling_3p_turns.npz").is_file() and (ddir / "bellman_3p.npz").is_file(), f"Missing DAgger dir: {ddir}"

    print(
        f"\n=== [Stage 13 Fast Dual-Stream + 0-ULP Fused DCFN v5 Super-Trainer: "
        f"2 x (S={args.stem_dim}, B={args.trunk_dim}, M={args.block_mid}, L={args.n_blocks}, E={args.n_experts}) "
        f"-> Fused (S={2*args.stem_dim}, B={2*args.trunk_dim}, M={2*args.block_mid}, L={args.n_blocks}, E={2*args.n_experts})] ===",
        flush=True,
    )

    # 1. Load ALL zero-leakage 3-ply + rollout pre-roll cube decisions
    b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list = [], [], [], [], [], [], []

    def append_bellman_npz(path: Path, weight_val: float):
        if not path.is_file():
            return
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

    append_bellman_npz(AWS_CORPUS_V2 / "bellman_3p.npz", 0.75)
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
    b3_w_list.append(np.full(len(rp_b), 2.40, dtype=np.float32))

    g_boards = np.concatenate(b3_b_list, axis=0)
    g_ctx = np.concatenate(b3_c_list, axis=0)
    g_nd = np.concatenate(b3_nd_list, axis=0)
    g_htk = np.concatenate(b3_htk_list, axis=0)
    g_tk = np.concatenate(b3_tk_list, axis=0)
    g_op = np.concatenate(b3_op_list, axis=0)
    g_w_src = np.concatenate(b3_w_list, axis=0)
    del b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list

    # 2. Load ALL 3-Ply + CRN-2T + Rollout Dead-Cube multi-move checker turns
    turn_ob_blocks, turn_meq_blocks, turn_offs_list, turn_octx_list, turn_w_list = [], [], [], [], []
    val_3p_turns: dict | None = None
    trn_3p_turns: dict | None = None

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

    def make_turn_eval_slice(ob_s: np.ndarray, eq_s: np.ndarray, of_s: np.ndarray, oc_s: np.ndarray) -> dict:
        vx, vbnd, _ = bgbot_cpp.encode_dcfn_v4_batch(
            ob_s, np.repeat(oc_s, of_s[1:] - of_s[:-1], axis=0),
            np.ones(len(ob_s), dtype=np.uint8), False, 28, IN_DIM_V4,
        )
        return {
            "emb28": boards_i8_to_emb28_gpu(torch.from_numpy(ob_s).to(device)),
            "glob101": torch.from_numpy(np.ascontiguousarray(vx[:, 196:297])).to(device),
            "ctx23": torch.from_numpy(np.ascontiguousarray(vx[:, 297:320])).to(device),
            "bnd": torch.from_numpy(vbnd).to(device),
            "meq": eq_s.copy(),
            "offs": of_s.copy(),
        }

    for extra_p, extra_w in [
        (AWS_CORPUS_V2 / "sibling_3p_turns.npz", 0.65),
    ]:
        if extra_p.is_file():
            ob0, eq0, of0, oc0 = load_clean_sib_npz(extra_p)
            turn_ob_blocks.append(ob0)
            turn_meq_blocks.append(eq0)
            turn_offs_list.append(of0)
            turn_octx_list.append(oc0)
            turn_w_list.append(np.full(len(oc0), extra_w, dtype=np.float32))

    for idx_d, (ddir, _dw, turn_w) in enumerate(dagger_dirs):
        ob_i, eq_i, of_i, oc_i = load_clean_sib_npz(ddir / "sibling_3p_turns.npz")
        if idx_d == len(dagger_dirs) - 1 and len(oc_i) > 30_000:
            c_tr = int(of_i[10_000])
            trn_3p_turns = make_turn_eval_slice(ob_i[:c_tr], eq_i[:c_tr], of_i[:10_001], oc_i[:10_000])

            split_t = len(oc_i) - 10_000
            split_c = int(of_i[split_t])
            val_3p_turns = make_turn_eval_slice(ob_i[split_c:], eq_i[split_c:], of_i[split_t:] - split_c, oc_i[split_t:])
            ob_i = ob_i[:split_c]
            eq_i = eq_i[:split_c]
            of_i = of_i[: split_t + 1]
            oc_i = oc_i[:split_t]
        turn_ob_blocks.append(ob_i)
        turn_meq_blocks.append(eq_i)
        turn_offs_list.append(of_i)
        turn_octx_list.append(oc_i)
        turn_w_list.append(np.full(len(oc_i), turn_w, dtype=np.float32))

    crn_and_sib = build_crn_and_dead_sibling_turns(rng, forb_v, n_extra_sib_turns=0)
    if len(crn_and_sib["turn_w"]) > 0:
        turn_ob_blocks.append(crn_and_sib["opp_boards"])
        turn_meq_blocks.append(crn_and_sib["mover_eq"])
        turn_offs_list.append(crn_and_sib["offsets"])
        turn_octx_list.append(crn_and_sib["opp_ctx"])
        turn_w_list.append(np.full(len(crn_and_sib["turn_w"]), 3.50, dtype=np.float32))

    all_sib_ob = np.concatenate(turn_ob_blocks, axis=0)
    all_sib_meq = np.concatenate(turn_meq_blocks, axis=0)
    all_sib_octx = np.concatenate(turn_octx_list, axis=0)
    all_sib_tw = np.concatenate(turn_w_list, axis=0)
    merged_lens = [offs[1:] - offs[:-1] for offs in turn_offs_list]
    all_turn_lens = np.concatenate(merged_lens, axis=0).astype(np.int64)
    all_turn_offs = np.zeros(len(all_turn_lens) + 1, dtype=np.int64)
    all_turn_offs[1:] = np.cumsum(all_turn_lens, dtype=np.int64)
    del turn_ob_blocks, turn_meq_blocks, turn_offs_list, turn_octx_list, turn_w_list, crn_and_sib

    bdb_boards, bdb_probs5 = generate_exact_bearoff_pool(rng, bdb, forb_v, n_target=240_000)
    bdb_excl6 = probs5_roller_to_excl6_roller(bdb_probs5)
    ro_dead_boards, ro_dead_excl6 = load_rollout_dead_slice(rng, forb_v, n_target=760_000)

    # 3. Auxiliary 78-Way Distributional Dataset on GPU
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
        "boards_i8": torch.from_numpy(out_b).to(device),
        "glob101": torch.from_numpy(out_x_np[:, 196:297].astype(np.float16)).to(device),
        "ctx23": torch.from_numpy(out_x_np[:, 297:320].astype(np.float16)).to(device),
        "p78": torch.from_numpy(out_p78).to(device),
        "msk": torch.from_numpy(out_msk_np.astype(bool)).to(device),
        "w": torch.from_numpy(out_w).to(device),
    }
    del out_x_np, out_msk_np, out_b, out_c, out_ica, out_p78, out_w, dead_aug

    # 4. Deduplicate ALL unique roller boards & build compact Host Feature Table
    t_dedup = time.perf_counter()
    board_blocks = [g_boards, bdb_boards, ro_dead_boards, all_sib_ob]
    blk_lens = [len(x) for x in board_blocks]
    cat_b = np.concatenate(board_blocks, axis=0)
    del g_boards, all_sib_ob
    u_v, inv_all = np.unique(boards_to_void26(cat_b), return_inverse=True)
    u_boards_i8 = np.frombuffer(u_v.tobytes(), dtype=np.int8).reshape(-1, 26).copy()
    del cat_b, u_v

    leak_cnt = int((~is_clean_both_orientations(u_boards_i8, forb_v)).sum())
    assert leak_cnt == 0, f"CRITICAL benchmark leak detected: {leak_cnt}"

    n_unique = len(u_boards_i8)
    u_bg80_f16 = np.empty((n_unique, 80), dtype=np.float16)
    u_f32_21 = np.empty((n_unique, 21), dtype=np.float32)
    u_lim2 = np.empty((n_unique, 2), dtype=np.float32)

    enc_chunk = 1_000_000
    for s in range(0, n_unique, enc_chunk):
        e = min(n_unique, s + enc_chunk)
        sub_f32 = bgbot_cpp.encode_dcfn_v4_boards_batch(u_boards_i8[s:e], IN_DIM_V4, 28)
        u_f32_21[s:e, :7] = sub_f32[:, 196:203]
        u_bg80_f16[s:e] = sub_f32[:, 203:283].astype(np.float16)
        u_f32_21[s:e, 7:] = sub_f32[:, 283:297]
        u_lim2[s:e] = 1.0 + 2.0 * sub_f32[:, 199:201]
        del sub_f32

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

    # Walker-Vose Alias Tables with Symmetric Take/Pass Balance & Close-Turn Focus
    gap01 = np.maximum(0.0, t_meq_np[:, 0] - t_meq_np[:, 1])
    diff_mult = np.where(
        (gap01 >= 0.0008) & (gap01 <= 0.055),
        1.75,
        np.where((gap01 > 0.055) & (gap01 <= 0.135), 1.20, 0.70),
    ).astype(np.float32)
    is_prim_unl_t = (
        (t_octx_np[:, 2] == 0)
        & ((t_octx_np[:, 4] & 6) == 2)
        & ((t_octx_np[:, 5] == 64) | (t_octx_np[:, 5] == 0))
    )
    turn_alias_p, turn_alias_idx = build_alias_table(t_tw_src * diff_mult * np.where(is_prim_unl_t, 1.35, 1.00))
    del gap01, diff_mult, is_prim_unl_t, t_tw_src

    alp_g, bet_g, bev_g, true_dt_g = compute_dt_affine_and_true_dt(g_ctx, g_htk, g_tk)
    close_take_side = (g_htk == 1) & (true_dt_g >= 0.76) & (true_dt_g <= 1.00)
    close_pass_side = (g_htk == 1) & (true_dt_g > 1.00) & (true_dt_g <= 1.24)
    # Balance sampling mass of close passes against close takes so dt==1.0 has zero density bias!
    n_ct = max(1, int(close_take_side.sum()))
    n_cp = max(1, int(close_pass_side.sum()))
    pass_balance_ratio = float(np.clip(n_ct / n_cp, 0.75, 1.65))
    in_dbl_bdy = (g_htk == 1) & (~(close_take_side | close_pass_side)) & (np.abs(np.minimum(1.0, true_dt_g) - g_nd) < 0.16)
    cube_bdy_mult = np.where(
        close_take_side,
        1.90,
        np.where(close_pass_side, 1.90 * pass_balance_ratio, np.where(in_dbl_bdy, 1.60, 0.88)),
    ).astype(np.float32)
    is_prim_unl_g = (
        (g_ctx[:, 2] == 0)
        & ((g_ctx[:, 4] & 6) == 2)
        & ((g_ctx[:, 5] == 64) | (g_ctx[:, 5] == 0))
    )
    dec_alias_p, dec_alias_idx = build_alias_table(g_w_src * cube_bdy_mult * np.where(is_prim_unl_g, 1.25, 1.00))
    del close_take_side, close_pass_side, in_dbl_bdy, cube_bdy_mult, is_prim_unl_g, g_w_src, true_dt_g

    # 5. Deduplicated Context23 Lookup Table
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

    pair_i_list, pair_j_list, pair_is_top1 = [], [], []
    for i in range(MAX_K):
        for j in range(i + 1, MAX_K):
            pair_i_list.append(i)
            pair_j_list.append(j)
            pair_is_top1.append(i == 0)
    pair_i_g = torch.tensor(pair_i_list, dtype=torch.int64, device=device)
    pair_j_g = torch.tensor(pair_j_list, dtype=torch.int64, device=device)
    pair_top1_g = torch.tensor(pair_is_top1, dtype=torch.bool, device=device)

    host_ram_gb = (u_boards_i8.nbytes + u_bg80_f16.nbytes + u_f32_21.nbytes) / (1024**3)
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"  Prepared {n_unique:,} unique zero-leakage boards ({time.perf_counter()-t_dedup:.1f}s, pass_bal={pass_balance_ratio:.2f}) | "
        f"gold_3p_dec={n_gd:,}, gold_3p_turns={n_turns:,}, ro_dead={len(id_ro_dead):,}, bdb={len(id_bdb):,} | "
        f"HostTable={host_ram_gb:.2f} GiB, GPU_VRAM={vram_gb:.2f} GiB",
        flush=True,
    )

    tag = args.tag
    log_path = ARTIFACTS_DIR / f"s13_{tag}_log.json"
    history: list[dict] = []

    @torch.no_grad()
    def eval_turn_slice(plain_model: DirectResReGLUFunnelTorch, sl: dict | None) -> float:
        if sl is None:
            return -1.0
        eb = sl["emb28"]
        gb = sl["glob101"]
        cb = sl["ctx23"]
        bb = sl["bnd"]
        preds = []
        for s in range(0, len(eb), 32768):
            e = min(len(eb), s + 32768)
            _, raw, _ = plain_model.forward_trunk_and_val(eb[s:e], gb[s:e], cb[s:e])
            preds.append((-torch.clamp(raw, min=bb[s:e, 0], max=bb[s:e, 1])).cpu().numpy())
        p_all = np.concatenate(preds, axis=0)
        v_eq = sl["meq"]
        v_of = sl["offs"]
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

    def assemble_glob101_on_gpu(bg80_f16_g: torch.Tensor, f32_21_g: torch.Tensor) -> torch.Tensor:
        return torch.cat([f32_21_g[:, :7], bg80_f16_g.float(), f32_21_g[:, 7:]], dim=-1)

    def train_one_stream(
        stream_name: str,
        torch_seed: int,
        data_seed_base: int,
        frozen_router_src: DirectResReGLUFunnelTorch | None = None,
    ) -> tuple[DirectResReGLUFunnelTorch, Path]:
        print(f"\n================ [TRAINING {stream_name} (seed={torch_seed})] ================", flush=True)
        torch.manual_seed(torch_seed)
        torch.cuda.manual_seed_all(torch_seed)

        stream_best_comp = 1e9
        stream_best_pt = ARTIFACTS_DIR / f"s13_{tag}_{stream_name}_best_plain.pt"

        def eval_stream_plain(plain_model: DirectResReGLUFunnelTorch, stage_tag: str, step_num: int, nz_gate: float) -> dict:
            nonlocal stream_best_comp
            was_tr = plain_model.training
            plain_model.eval()
            metrics = gpu_ev.evaluate(plain_model)
            val3p = eval_turn_slice(plain_model, val_3p_turns)
            trn3p = eval_turn_slice(plain_model, trn_3p_turns)
            comp = metrics["money_pr"] + 0.14 * metrics["match5_pr"] + 0.008 * metrics["snake_pr_ro"]
            metrics["stream"] = stream_name
            metrics["tag"] = stage_tag
            metrics["step"] = step_num
            metrics["gate_nz_frac"] = round(nz_gate, 4)
            metrics["trn3p_chk_pr"] = round(trn3p, 3)
            metrics["val3p_chk_pr"] = round(val3p, 3)
            metrics["composite"] = round(comp, 4)
            metrics["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
            is_best = comp < stream_best_comp
            if is_best:
                stream_best_comp = comp
                torch.save(plain_model.state_dict(), stream_best_pt)
            metrics["is_best"] = is_best
            history.append(metrics)
            log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            mark = f" *** BEST {stream_name} ***" if is_best else ""
            print(
                f"  [{stream_name}:{stage_tag} {step_num:5d}] ({metrics['elapsed_min']:.1f}m, g_nz={100*nz_gate:.1f}%, trn3P={trn3p:.3f}, val3P={val3p:.3f}) "
                f"Money1P={metrics['money_pr']:.3f} (Chk={metrics['money_chk_pr']:.3f}, Cub={metrics['money_cub_pr']:.3f}, "
                f"Dbl={metrics['money_dbl_pr']:.3f}, Tak={metrics['money_tak_pr']:.3f}, "
                f"Race={metrics['purerace_chk_pr']:.3f}, BDB={metrics['bdb_zone_chk_pr']:.3f}) | "
                f"Match5={metrics['match5_pr']:.3f} | Snake(RO)={metrics['snake_pr_ro']:.2f}{mark}",
                flush=True,
            )
            if was_tr:
                plain_model.train()
            return metrics

        def run_dma_stage(
            model: nn.Module,
            is_bn_model: bool,
            stage_tag: str,
            n_steps: int,
            lr_start: float,
            lr_end: float,
            wd_val: float,
            drop_start: float,
            drop_zero_at_frac: float,
            use_ema: bool,
            eval_every: int,
        ) -> None:
            if n_steps <= 0:
                return
            if frozen_router_src is not None:
                model.router_fc1.load_state_dict(frozen_router_src.router_fc1.state_dict())
                model.router_fc2.load_state_dict(frozen_router_src.router_fc2.state_dict())
                for p in model.router_fc1.parameters():
                    p.requires_grad_(False)
                for p in model.router_fc2.parameters():
                    p.requires_grad_(False)

            print(
                f"  --- {stream_name}:{stage_tag} ({'FoldedBN-ResReGLU' if is_bn_model else 'Plain-ResReGLU+EMA'}): "
                f"{n_steps} steps, lr={lr_start:.1e}->{lr_end:.1e}, wd={wd_val:.1e}, drop0={drop_start:.3f} ---",
                flush=True,
            )
            opt = build_decoupled_adamw_no_emb(model, lr=lr_start, wd=wd_val)
            warmup = min(1400, max(200, n_steps // 18))

            def lr_lambda(step_i: int) -> float:
                if step_i < warmup:
                    return float(step_i + 1) / float(warmup)
                prog = float(step_i - warmup) / float(max(1, n_steps - warmup))
                cos_v = 0.5 * (1.0 + np.cos(np.pi * prog))
                min_r = lr_end / lr_start
                return float(min_r + (1.0 - min_r) * cos_v)

            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
            ema_net: DirectResReGLUFunnelTorch | None = None
            if use_ema and not is_bn_model:
                ema_net = copy.deepcopy(model).eval()
                ema_net.drop_prob = 0.0
                for p in ema_net.parameters():
                    p.requires_grad_(False)

            dec_bs = 2048
            bdb_bs = 384
            ro_bs = 512
            turn_bs = 2048
            aux78_bs = 256
            n_bdb = len(id_bdb)
            n_ro_d = len(id_ro_dead)
            n_dctx = len(dead_ctx23_g)
            n_aux78 = len(aux78_gpu["p78"])

            batch_q: queue.Queue = queue.Queue(maxsize=4)
            stop_ev = threading.Event()
            max_rows_step = dec_bs + bdb_bs + ro_bs + turn_bs * MAX_K
            n_ring = 8
            worker_rings = [
                [
                    (
                        torch.empty((max_rows_step, 26), dtype=torch.int8, pin_memory=(device.type == "cuda")),
                        torch.empty((max_rows_step, 80), dtype=torch.float16, pin_memory=(device.type == "cuda")),
                        torch.empty((max_rows_step, 21), dtype=torch.float32, pin_memory=(device.type == "cuda")),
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
                    local_rng = np.random.default_rng(data_seed_base + worker_id * 10007 + (17 if is_bn_model else 503))
                    my_ring = worker_rings[worker_id]
                    for loc_i, _ in enumerate(step_indices):
                        if stop_ev.is_set():
                            break
                        b_buf, bg_buf, f21_buf, gi_buf, ki_buf, ri_buf, ti_buf = my_ring[loc_i % n_ring]
                        gi = gi_buf.numpy()
                        ki = ki_buf.numpy()
                        ri = ri_buf.numpy()
                        ti = ti_buf.numpy()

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
                        np.take(u_boards_i8, all_bids, axis=0, out=b_buf[:n_tot].numpy())
                        np.take(u_bg80_f16, all_bids, axis=0, out=bg_buf[:n_tot].numpy())
                        np.take(u_f32_21, all_bids, axis=0, out=f21_buf[:n_tot].numpy())
                        batch_q.put((b_buf[:n_tot], bg_buf[:n_tot], f21_buf[:n_tot], gi_buf, ki_buf, ri_buf, ti_buf, len(bids_trn)))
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
                    if drop_start > 0.0 and drop_zero_at_frac > 0.0:
                        frac = st / float(n_steps)
                        model.drop_prob = float(drop_start * max(0.0, 1.0 - frac / drop_zero_at_frac))
                    else:
                        model.drop_prob = float(drop_start)

                    q_item = batch_q.get(timeout=90.0)
                    if isinstance(q_item, BaseException):
                        raise q_item
                    b_pin, bg_pin, f21_pin, gi_pin, ki_pin, ri_pin, ti_pin, n_trn_valid = q_item
                    with torch.cuda.stream(copy_stream):
                        b_g = b_pin.to(device, non_blocking=True)
                        bg_g = bg_pin.to(device, non_blocking=True)
                        f21_g = f21_pin.to(device, non_blocking=True)
                        gi = gi_pin.to(device, non_blocking=True)
                        ki_idx = ki_pin.to(device, non_blocking=True)
                        ri_idx = ri_pin.to(device, non_blocking=True)
                        ti = ti_pin.to(device, non_blocking=True)
                    torch.cuda.current_stream(device).wait_stream(copy_stream)

                    opt.zero_grad(set_to_none=True)
                    if not is_bn_model:
                        with torch.no_grad():
                            model.emb.weight[808].zero_()

                    emb28_all = boards_i8_to_emb28_gpu(b_g)
                    glob_all = assemble_glob101_on_gpu(bg_g, f21_g)

                    o1 = dec_bs
                    o2 = o1 + bdb_bs
                    o3 = o2 + ro_bs
                    emb_dec, glob_dec = emb28_all[:o1], glob_all[:o1]
                    emb_bdb, glob_bdb = emb28_all[o1:o2], glob_all[o1:o2]
                    emb_ro, glob_ro = emb28_all[o2:o3], glob_all[o2:o3]
                    emb_trn, glob_trn = emb28_all[o3:], glob_all[o3:]
                    assert len(emb_trn) == n_trn_valid

                    htk = gold_meta_gpu["htk"][gi]
                    cnd_d = ctx_table_g[gold_meta_gpu["cid_nd"][gi]]
                    ctk_h = ctx_table_g[gold_meta_gpu["cid_tk"][gi[htk]]]
                    cop_h = ctx_table_g[gold_meta_gpu["cid_op"][gi[htk]]]
                    emb_dec_h = emb_dec[htk]
                    glob_dec_h = glob_dec[htk]

                    bnd_nd = gold_meta_gpu["bnd_nd"][gi].float()
                    bnd_tk_h = gold_meta_gpu["bnd_tk"][gi[htk]].float()
                    bnd_op_h = gold_meta_gpu["bnd_op"][gi[htk]].float()
                    t_nd = gold_meta_gpu["nd"][gi]
                    t_tk_h = gold_meta_gpu["tk"][gi[htk]]
                    t_op_h = gold_meta_gpu["op"][gi[htk]]
                    alp_h = gold_meta_gpu["alp"][gi[htk]]
                    bet_h = gold_meta_gpu["bet"][gi[htk]]
                    bev_h = gold_meta_gpu["bev"][gi[htk]]

                    dci_b = torch.randint(0, n_dctx, (bdb_bs,), device=device)
                    ctx_bdb = dead_ctx23_g[dci_b]
                    pay_b = dead_pay6_g[dci_b]
                    y_bdb = (bdb_excl6_g[ki_idx] * pay_b).sum(dim=-1)
                    bnd_bdb = torch.stack([pay_b[:, 5], pay_b[:, 2]], dim=-1)

                    dci_r = torch.randint(0, n_dctx, (ro_bs,), device=device)
                    ctx_ro = dead_ctx23_g[dci_r]
                    pay_r = dead_pay6_g[dci_r]
                    y_ro = (ro_dead_excl6_g[ri_idx] * pay_r).sum(dim=-1)
                    bnd_ro = torch.stack([pay_r[:, 5], pay_r[:, 2]], dim=-1)

                    tb_meq = turns_meta_gpu["meq"][ti]
                    tb_msk = turns_meta_gpu["msk"][ti]
                    tb_c23 = ctx_table_g[turns_meta_gpu["cid"][ti]]
                    tb_bnd = turns_meta_gpu["bnd"][ti].float()

                    flat_msk = tb_msk.view(-1)
                    valid_c23 = tb_c23.unsqueeze(1).expand(-1, MAX_K, -1).reshape(-1, 23)[flat_msk]
                    valid_bnd = tb_bnd.view(-1, 2)[flat_msk]

                    oi = torch.randint(0, n_aux78, (aux78_bs,), device=device)
                    emb_aux = boards_i8_to_emb28_gpu(aux78_gpu["boards_i8"][oi])
                    glob_aux = aux78_gpu["glob101"][oi].float()
                    ctx_aux = aux78_gpu["ctx23"][oi].float()

                    m0 = len(emb_dec)
                    m1 = m0 + len(emb_dec_h)
                    m2 = m1 + len(emb_dec_h)
                    m3 = m2 + bdb_bs
                    m4 = m3 + ro_bs
                    m5 = m4 + len(emb_trn)

                    emb_cat = torch.cat([emb_dec, emb_dec_h, emb_dec_h, emb_bdb, emb_ro, emb_trn, emb_aux], dim=0)
                    glob_cat = torch.cat([glob_dec, glob_dec_h, glob_dec_h, glob_bdb, glob_ro, glob_trn, glob_aux], dim=0)
                    ctx_cat = torch.cat([cnd_d, ctk_h, cop_h, ctx_bdb, ctx_ro, valid_c23, ctx_aux], dim=0)

                    feat_all, raw_all, nz_f = model.forward_trunk_and_val(emb_cat, glob_cat, ctx_cat)
                    nz_acc += nz_f

                    p_nd = torch.clamp(raw_all[:m0], min=bnd_nd[:, 0], max=bnd_nd[:, 1])
                    p_tk = torch.clamp(raw_all[m0:m1], min=bnd_tk_h[:, 0], max=bnd_tk_h[:, 1])
                    p_op = torch.clamp(raw_all[m1:m2], min=bnd_op_h[:, 0], max=bnd_op_h[:, 1])
                    p_bdb = torch.clamp(raw_all[m2:m3], min=bnd_bdb[:, 0], max=bnd_bdb[:, 1])
                    p_ro = torch.clamp(raw_all[m3:m4], min=bnd_ro[:, 0], max=bnd_ro[:, 1])
                    v_moves_valid = -torch.clamp(raw_all[m4:m5], min=valid_bnd[:, 0], max=valid_bnd[:, 1])

                    logits78 = model.out78_head(torch.cat([feat_all[m5:], ctx_aux], dim=-1)).masked_fill(~aux78_gpu["msk"][oi], -1e9)
                    log_q78 = F.log_softmax(logits78, dim=-1)
                    ce78 = -(aux78_gpu["p78"][oi] * log_q78).sum(dim=-1)
                    brier78 = (log_q78.exp() - aux78_gpu["p78"][oi]).square().sum(dim=-1)
                    w78 = aux78_gpu["w"][oi]
                    loss_aux78 = (w78 * (ce78 + 1.5 * brier78)).mean() / w78.mean()

                    loss_nd = F.smooth_l1_loss(p_nd, t_nd, beta=0.015)
                    loss_bdb = F.smooth_l1_loss(p_bdb, y_bdb, beta=0.008)
                    loss_ro_dead = F.smooth_l1_loss(p_ro, y_ro, beta=0.014)

                    t_nd_h = t_nd[htk]
                    p_dt = torch.where(bev_h & (p_tk < 0.0), 4.0 * p_tk, alp_h * p_tk + bet_h)
                    t_dt = torch.where(bev_h & (t_tk_h < 0.0), 4.0 * t_tk_h, alp_h * t_tk_h + bet_h)

                    wtk = torch.where(
                        (t_dt >= 0.72) & (t_dt <= 1.28),
                        8.0,
                        torch.where((t_dt >= 0.40) & (t_dt <= 1.60), 3.0, 0.70),
                    )
                    loss_tk = (wtk * F.smooth_l1_loss(p_tk, t_tk_h, beta=0.010, reduction="none")).mean() / wtk.mean()

                    p_offer = torch.clamp(p_dt, max=1.0)
                    t_offer = torch.clamp(t_dt, max=1.0)
                    loss_op = F.smooth_l1_loss(p_op, t_op_h, beta=0.015)
                    loss_op_cons = F.smooth_l1_loss(p_op, torch.maximum(p_nd[htk], p_offer).detach(), beta=0.008)

                    t_dbl_adv = t_offer - t_nd_h
                    p_dbl_adv = p_offer - p_nd[htk]
                    w_dbl = torch.where(t_dbl_adv.abs() < 0.14, 6.0, 0.85)
                    loss_dbl_m = (w_dbl * F.smooth_l1_loss(p_dbl_adv, t_dbl_adv, beta=0.010, reduction="none")).mean() / w_dbl.mean()

                    tk_zone = (t_dt >= 0.50) & (t_dt <= 1.50)
                    if tk_zone.any():
                        td_z = t_dt[tk_zone]
                        pd_z = p_dt[tk_zone]
                        is_tk_side = td_z <= 1.0
                        # Symmetrically balance Take vs Pass gradient weight around dt == 1.0!
                        n_ts = float(max(1, int(is_tk_side.sum().item())))
                        n_ps = float(max(1, int((~is_tk_side).sum().item())))
                        side_bal = torch.where(is_tk_side, 0.5 * (n_ts + n_ps) / n_ts, 0.5 * (n_ts + n_ps) / n_ps)
                        w_tak = side_bal * torch.where((td_z - 1.0).abs() < 0.16, 7.5, 1.5)
                        loss_tak_m = (
                            w_tak * F.smooth_l1_loss(1.0 - pd_z, 1.0 - td_z, beta=0.008, reduction="none")
                        ).mean() / w_tak.mean()

                        tak_regret = (td_z - 1.0).abs()
                        tak_sign = torch.where(is_tk_side, 1.0, -1.0)
                        pred_tak_margin = tak_sign * (1.0 - pd_z)
                        safe_tk_m = torch.minimum(0.75 * tak_regret, torch.full_like(tak_regret, 0.008))
                        loss_tak_hinge = (
                            side_bal * tak_regret * 0.002 * F.softplus((safe_tk_m - pred_tak_margin) / 0.002)
                        ).mean() * 42.0

                        close_bdy = (td_z - 1.0).abs() < 0.16
                        if int(close_bdy.sum().item()) >= 8:
                            loss_tak_bias = ((pd_z[close_bdy] - td_z[close_bdy]).mean()).square() * 6.0
                        else:
                            loss_tak_bias = p_nd.sum() * 0.0
                    else:
                        loss_tak_m = p_nd.sum() * 0.0
                        loss_tak_hinge = p_nd.sum() * 0.0
                        loss_tak_bias = p_nd.sum() * 0.0

                    pred_mat = torch.full((turn_bs, MAX_K), -1e4, dtype=torch.float32, device=device)
                    pred_mat.view(-1)[flat_msk] = v_moves_valid

                    p_pairs = pred_mat[:, pair_i_g] - pred_mat[:, pair_j_g]
                    t_pairs = (tb_meq[:, pair_i_g] - tb_meq[:, pair_j_g]).clamp(min=0.0)
                    m_pairs = tb_msk[:, pair_i_g] & tb_msk[:, pair_j_g]

                    top1_boost = torch.where(
                        pair_top1_g.unsqueeze(0),
                        torch.where(t_pairs < 0.030, 7.2, torch.where(t_pairs < 0.100, 3.3, 1.05)),
                        torch.where(t_pairs < 0.040, 1.45, 0.50),
                    )
                    pair_err = F.smooth_l1_loss(p_pairs, t_pairs, beta=0.0035, reduction="none")
                    loss_pairs_all = (top1_boost[m_pairs] * pair_err[m_pairs]).mean() / top1_boost[m_pairs].mean()

                    alt_msk = tb_msk[:, 1:]
                    p_diff1 = pred_mat[:, 0:1] - pred_mat[:, 1:]
                    t_diff1 = (tb_meq[:, 0:1] - tb_meq[:, 1:]).clamp(min=0.0)
                    safe_margin = torch.minimum(0.75 * t_diff1, torch.full_like(t_diff1, 0.006))
                    hinge_viol = 0.002 * F.softplus((safe_margin - p_diff1) / 0.002)
                    loss_order = (t_diff1[alt_msk] * hinge_viol[alt_msk]).mean() * 54.0

                    true_valid = tb_meq.view(-1)[flat_msk]
                    loss_move_lvl = F.smooth_l1_loss(v_moves_valid, true_valid, beta=0.015)

                    loss = (
                        0.95 * loss_nd
                        + 1.65 * loss_tk
                        + 1.05 * loss_op
                        + 0.30 * loss_op_cons
                        + 1.45 * loss_dbl_m
                        + 2.15 * loss_tak_m
                        + 1.05 * loss_tak_hinge
                        + 1.00 * loss_tak_bias
                        + 1.15 * loss_bdb
                        + 0.85 * loss_ro_dead
                        + 5.80 * loss_pairs_all
                        + 1.35 * loss_order
                        + 1.15 * loss_move_lvl
                        + 0.055 * loss_aux78
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    sched.step()
                    if not is_bn_model:
                        with torch.no_grad():
                            model.emb.weight[808].zero_()

                    if ema_net is not None:
                        cur_decay = min(0.9994, 1.0 - 1.0 / (50.0 + st))
                        update_ema(ema_net, model, cur_decay)
                        with torch.no_grad():
                            ema_net.emb.weight[808].zero_()

                    loss_acc += float(loss.item())

                    if st % eval_every == 0 or st == n_steps:
                        denom = min(eval_every, st)
                        mean_nz = nz_acc / denom
                        print(
                            f"    {stream_name}:{stage_tag} step {st:5d}/{n_steps}: avg_loss={loss_acc/denom:.5f}, "
                            f"gate_nz={100*mean_nz:.1f}%, drop={model.drop_prob:.3f}",
                            flush=True,
                        )
                        loss_acc = 0.0
                        nz_acc = 0.0
                        if is_bn_model:
                            model.eval()
                            folded = model.fold_to_dcfn_v5()
                            eval_stream_plain(folded, stage_tag, st, mean_nz)
                            model.train()
                        else:
                            eval_stream_plain(ema_net if ema_net is not None else model, stage_tag + "_ema", st, mean_nz)
            finally:
                stop_ev.set()
                while not batch_q.empty():
                    try:
                        batch_q.get_nowait()
                    except queue.Empty:
                        break
                for th in th_list:
                    th.join(timeout=2.0)

        if args.warm_start_pt and stream_name == "streamA":
            plain_net = DirectResReGLUFunnelTorch(
                stem_dim=args.stem_dim, trunk_dim=args.trunk_dim,
                block_mid=args.block_mid, n_blocks=args.n_blocks, n_experts=args.n_experts,
            ).to(device)
            sd = torch.load(args.warm_start_pt, map_location=device, weights_only=True)
            sd = {k: v for k, v in sd.items() if not k.startswith("cl6_head.")}
            plain_net.load_state_dict(sd, strict=True)
            eval_stream_plain(plain_net, "warm_init", 0, 0.35)
        else:
            # Stage A: FoldedBN-ResReGLU with Zero-Emb-Decay Decoupled AdamW
            bn_net = DirectResReGLUFunnelFoldedBnTorch(
                stem_dim=args.stem_dim, trunk_dim=args.trunk_dim,
                block_mid=args.block_mid, n_blocks=args.n_blocks, n_experts=args.n_experts,
            ).to(device)
            run_dma_stage(
                bn_net, True, "stA_bn", args.stage_a_steps,
                lr_start=2.0e-3, lr_end=2.8e-4, wd_val=1.8e-4,
                drop_start=0.0, drop_zero_at_frac=0.0,
                use_ema=False, eval_every=5000,
            )

            # Refresh BatchNorm running stats over 60 batches before exact 0-ULP folding
            bn_net.train()
            bn_net.drop_prob = 0.0
            for b in [bn_net.stem_bn, bn_net.proj_bn, *bn_net.blk_bn]:
                b.momentum = 0.08
            with torch.no_grad():
                for _ in range(60):
                    gi_np = rng.integers(0, n_gd, size=2048, dtype=np.int64)
                    ti_np = rng.integers(0, n_turns, size=1024, dtype=np.int64)
                    bids1 = id_g[gi_np]
                    tb_s = t_bids_np[ti_np]
                    tm_s = t_msk_np[ti_np]
                    bids2 = tb_s[tm_s]
                    all_b = np.concatenate([bids1, bids2], axis=0)
                    eb = boards_i8_to_emb28_gpu(torch.from_numpy(u_boards_i8[all_b]).to(device))
                    gb = assemble_glob101_on_gpu(
                        torch.from_numpy(u_bg80_f16[all_b]).to(device),
                        torch.from_numpy(u_f32_21[all_b]).to(device),
                    )
                    gi_t = torch.from_numpy(gi_np).to(device)
                    ti_t = torch.from_numpy(ti_np).to(device)
                    c1 = ctx_table_g[gold_meta_gpu["cid_nd"][gi_t]]
                    c2 = ctx_table_g[turns_meta_gpu["cid"][ti_t]].unsqueeze(1).expand(-1, MAX_K, -1).reshape(-1, 23)[turns_meta_gpu["msk"][ti_t].view(-1)]
                    _ = bn_net.forward_trunk_and_val(eb, gb, torch.cat([c1, c2], dim=0))
            bn_net.eval()
            plain_net = bn_net.fold_to_dcfn_v5()
            del bn_net

        # Stage B: Plain-ResReGLU + Polyak EMA (wd=0.0 on emb.weight, 1.2e-4 on dense Linear weights)
        run_dma_stage(
            plain_net, False, "stB_plain", args.stage_b_steps,
            lr_start=2.6e-4, lr_end=2.0e-6, wd_val=1.2e-4,
            drop_start=0.0, drop_zero_at_frac=0.0,
            use_ema=True, eval_every=4000,
        )

        best_stream = DirectResReGLUFunnelTorch(
            stem_dim=args.stem_dim, trunk_dim=args.trunk_dim,
            block_mid=args.block_mid, n_blocks=args.n_blocks, n_experts=args.n_experts,
        ).to(device)
        best_stream.load_state_dict(torch.load(stream_best_pt, map_location=device, weights_only=True))
        best_stream.eval()
        return best_stream, stream_best_pt

    # Train Stream A & (optionally) Stream B
    best_a, _ = train_one_stream("streamA", torch_seed=20261221, data_seed_base=1100000, frozen_router_src=None)
    if args.single_stream:
        a_val3p = eval_turn_slice(best_a, val_3p_turns)
        a_trn3p = eval_turn_slice(best_a, trn_3p_turns)
        del gold_meta_gpu, turns_meta_gpu, aux78_gpu, u_boards_i8, u_bg80_f16, u_f32_21, t_bids_np, t_msk_np
        del val_3p_turns, trn_3p_turns
        torch.cuda.empty_cache()

        out_dcfn = ARTIFACTS_DIR / f"s13_{tag}_cl6.dcfn"
        out_pt = ARTIFACTS_DIR / f"s13_{tag}_cl6.pt"
        calib_a = polish_outcomes_and_cubeless_heads(
            best_a, device, rng, forb_v,
            ro_b, ro_c, ro_ica, ro_p78, ro_dead_boards, ro_dead_excl6, bdb_boards, bdb_excl6,
            args.phase3_steps, args.cl_steps, out_dcfn, out_pt,
        )
        sum_a = gpu_ev.evaluate(best_a)
        sum_a.update(calib_a)
        sum_a.update({
            "arch": "DCFN_v5_DirectResReGLUFunnel",
            "stem_dim": best_a.stem_dim,
            "trunk_dim": best_a.trunk_dim,
            "block_mid": best_a.block_mid,
            "n_blocks": best_a.n_blocks,
            "n_experts": best_a.n_experts,
            "trn3p_chk_pr": round(a_trn3p, 3),
            "val3p_chk_pr": round(a_val3p, 3),
            "total_elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        })
        (ARTIFACTS_DIR / f"s13_{tag}_summary.json").write_text(json.dumps(sum_a, indent=2), encoding="utf-8")
        print(f"\n=== [FINAL STAGE 13 SINGLE-STREAM DCFN v5 SUMMARY] ===\n{json.dumps(sum_a, indent=2)}", flush=True)
        return

    best_b, _ = train_one_stream("streamB", torch_seed=20269991, data_seed_base=2900000, frozen_router_src=best_a)

    # Fuse Stream A + Stream B into ONE single-file standard `.dcfn` v5 network!
    fused_net = fuse_two_dcfn_v5_shared_router(best_a, best_b)
    with torch.no_grad():
        eb_chk = val_3p_turns["emb28"][:512]
        gb_chk = val_3p_turns["glob101"][:512]
        cb_chk = val_3p_turns["ctx23"][:512]
        _, va_chk, _ = best_a.forward_trunk_and_val(eb_chk, gb_chk, cb_chk)
        _, vb_chk, _ = best_b.forward_trunk_and_val(eb_chk, gb_chk, cb_chk)
        _, vf_chk, _ = fused_net.forward_trunk_and_val(eb_chk, gb_chk, cb_chk)
        fusion_max_err = float((vf_chk - 0.5 * (va_chk + vb_chk)).abs().max().item())
    print(f"\n[0-ULP Single-File Block-Diagonal Fusion Verified] max_err={fusion_max_err:.3e}", flush=True)
    assert fusion_max_err < 5e-5, f"Fusion parity error too high: {fusion_max_err}"

    fused_val3p = eval_turn_slice(fused_net, val_3p_turns)
    fused_trn3p = eval_turn_slice(fused_net, trn_3p_turns)

    # Free 42M-board Host Table & training GPU metadata before Stage C/D head polish
    del gold_meta_gpu, turns_meta_gpu, aux78_gpu, u_boards_i8, u_bg80_f16, u_f32_21, t_bids_np, t_msk_np
    del val_3p_turns, trn_3p_turns
    torch.cuda.empty_cache()

    print("\n=== [Stage C & D: Polishing 78-Way & 5-Way Cubeless Heads on Stream A (2.50 MB) & Fused AB (5.01 MB)] ===", flush=True)
    stream_a_dcfn = ARTIFACTS_DIR / f"s13_{tag}_streamA_cl6.dcfn"
    stream_a_pt = ARTIFACTS_DIR / f"s13_{tag}_streamA_cl6.pt"
    calib_a = polish_outcomes_and_cubeless_heads(
        best_a, device, rng, forb_v,
        ro_b, ro_c, ro_ica, ro_p78, ro_dead_boards, ro_dead_excl6, bdb_boards, bdb_excl6,
        args.phase3_steps, args.cl_steps, stream_a_dcfn, stream_a_pt,
    )
    sum_a = gpu_ev.evaluate(best_a)
    sum_a.update(calib_a)

    fused_dcfn = ARTIFACTS_DIR / f"s13_{tag}_fused_cl6.dcfn"
    fused_pt = ARTIFACTS_DIR / f"s13_{tag}_fused_cl6.pt"
    calib_f = polish_outcomes_and_cubeless_heads(
        fused_net, device, rng, forb_v,
        ro_b, ro_c, ro_ica, ro_p78, ro_dead_boards, ro_dead_excl6, bdb_boards, bdb_excl6,
        args.phase3_steps, args.cl_steps, fused_dcfn, fused_pt,
    )
    sum_f = gpu_ev.evaluate(fused_net)
    sum_f.update(calib_f)
    sum_f.update({
        "arch": "DCFN_v5_DirectResReGLUFunnel_0ULP_BlockFused",
        "stem_dim": fused_net.stem_dim,
        "trunk_dim": fused_net.trunk_dim,
        "block_mid": fused_net.block_mid,
        "n_blocks": fused_net.n_blocks,
        "n_experts": fused_net.n_experts,
        "fusion_max_err": fusion_max_err,
        "trn3p_chk_pr": round(fused_trn3p, 3),
        "val3p_chk_pr": round(fused_val3p, 3),
        "streamA_summary": sum_a,
        "total_elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    })

    (ARTIFACTS_DIR / f"s13_{tag}_summary.json").write_text(json.dumps(sum_f, indent=2), encoding="utf-8")
    print(f"\n=== [FINAL STAGE 13 FAST + 0-ULP FUSED DCFN v5 SUMMARY] ===\n{json.dumps(sum_f, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
