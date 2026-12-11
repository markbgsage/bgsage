# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Hybrid Coupled-Top 4-Block DCFN v5 (`S=640, B=352, M=480, L=4, E=32, Rh=64`) 58M-Board Super-Trainer for Stage 13.

Warm-starts 0-ULP function-preservingly from `s13_v5_mse_41m_fused640_cl6.pt` (`1.161` PR):
  - Preserves exact block-diagonal sparsity on `proj_h0` and Blocks `0, 1, 2` (`(384/192/256)` || `(256/160/224)`)
    so `PackedLinearV5` (`pan_k0/pan_k1`) skips 100% of off-diagonal zero panels in C++17 AVX2 (`~0.72s` 24T!).
  - Appends a near-zero-initialized **100% Dense Fully-Coupled Block `3`** (`352 -> 960 -> 480 -> 352`, `507k` coupled
    nonlinear ReGLU cross-stream weights) and unlocks all `(992, 32)` `val_experts` + symmetry-broken `32`-expert
    Phase x Context router weights so Stream A and Stream B interact nonlinearly on contact priming, attacking,
    late-contact racing, and close Take/Pass boundaries.
  - Trains with differential AdamW learning rates (`2.6x` higher wakeup LR on coupled Block `3` + 32-expert readout,
    gentle co-adaptation LR on pre-trained base streams, `0.0` weight decay on sparse 808-state `EmbeddingBag`),
    `MAX_K = 6` candidates/turn across all 8 DAgger rounds (~58M unique zero-leakage 3-ply + rollout boards),
    and Quadratic-MSE + Multi-Temp Soft-Expected-PR losses on both checker play and Take/Pass decisions.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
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
    update_ema,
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
    EMB_PAD_IDX,
    DirectResReGLUFunnelTorch,
    boards_i8_to_emb28_gpu,
)
from fit_cubeless_head_v4 import probs5_roller_to_excl6_roller
from train_e2e_direct_cubeful import (
    build_crn_and_dead_sibling_turns,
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
from train_s13_v5_fast_42m import polish_outcomes_and_cubeless_heads
from train_s13_v5_mse_refine_fuse import scaled_quad_huber
from train_s13_v5_resreglu_23m import GpuV5BenchmarkEvaluator
from unified_dcfn_v4_model import IN_BOARD_DIM_320, IN_DIM_V4


def build_hybrid_coupled_l4_from_fused640(
    fused_l3_pt: Path,
    device: torch.device,
    resume_l4_pt: Path | None = None,
    n_sparse_blocks: int = 2,
    sa: int = 384,
    sb: int = 256,
    ba: int = 192,
    bb: int = 160,
    ma: int = 256,
    mb: int = 224,
    seed: int = 20261229,
) -> tuple[DirectResReGLUFunnelTorch, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Expands `Fused640` (`L=3 -> L=4`) function-preservingly (or resumes an existing `L=4` checkpoint)
    and returns `(net_l4, mask_pairs)` where `mask_pairs` holds `(param_tensor, binary_mask_tensor)`
    for `proj_h0` and Blocks `0..n_sparse_blocks-1`.
    Blocks `n_sparse_blocks..3` (by default BOTH Block `2` and Block `3` = 2-layer deep coupled stack!)
    and `val_experts` (`992 -> 32`) have NO mask (100% dense cross-stream coupling!).
    """
    s_tot = sa + sb
    b_tot = ba + bb
    m_tot = ma + mb

    dst = DirectResReGLUFunnelTorch(
        stem_dim=s_tot, trunk_dim=b_tot, block_mid=m_tot, n_blocks=4, n_experts=32, router_hidden=64
    ).to(device)

    if resume_l4_pt is not None and resume_l4_pt.is_file():
        sd4 = torch.load(resume_l4_pt, map_location=device, weights_only=True)
        sd4 = {k: v for k, v in sd4.items() if not k.startswith("cl6_head.")}
        dst.load_state_dict(sd4, strict=True)
        with torch.no_grad():
            dst.emb.weight[EMB_PAD_IDX].zero_()
    else:
        src = DirectResReGLUFunnelTorch(
            stem_dim=s_tot, trunk_dim=b_tot, block_mid=m_tot, n_blocks=3, n_experts=32, router_hidden=64
        ).to(device)
        sd = torch.load(fused_l3_pt, map_location=device, weights_only=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("cl6_head.")}
        src.load_state_dict(sd, strict=True)
        src.eval()

        with torch.no_grad():
            dst.emb.weight.copy_(src.emb.weight)
            dst.emb.weight[EMB_PAD_IDX].zero_()
            dst.stem_glob.weight.copy_(src.stem_glob.weight)
            dst.stem_ctx.load_state_dict(src.stem_ctx.state_dict())

            dst.proj_h0.weight.copy_(src.proj_h0.weight)
            dst.proj_ctx.load_state_dict(src.proj_ctx.state_dict())

            for l in range(3):
                dst.blk_up[l].load_state_dict(src.blk_up[l].state_dict())
                dst.blk_ctx[l].load_state_dict(src.blk_ctx[l].state_dict())
                dst.blk_dn[l].load_state_dict(src.blk_dn[l].state_dict())

            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed)
            w_up = torch.empty_like(dst.blk_up[3].weight, device="cpu")
            nn.init.orthogonal_(w_up, gain=0.70, generator=gen)
            dst.blk_up[3].weight.copy_(w_up.to(device))

            w_ctx = torch.empty_like(dst.blk_ctx[3].weight, device="cpu")
            nn.init.xavier_uniform_(w_ctx, gain=0.25, generator=gen)
            dst.blk_ctx[3].weight.copy_(w_ctx.to(device))

            dst.blk_up[3].bias.zero_()
            dst.blk_up[3].bias[:m_tot].fill_(0.08)

            w_dn = torch.randn(dst.blk_dn[3].weight.shape, generator=gen, device="cpu") * 4e-4
            dst.blk_dn[3].weight.copy_(w_dn.to(device))
            dst.blk_dn[3].bias.zero_()

            dst.router_fc1.load_state_dict(src.router_fc1.state_dict())
            dst.router_fc2.load_state_dict(src.router_fc2.state_dict())
            eps_r = (torch.randn((16, dst.router_hidden), generator=gen, device="cpu") * 1.5e-3).to(device)
            dst.router_fc2.weight[:16].add_(eps_r)
            dst.router_fc2.weight[16:].sub_(eps_r)

            dst.val_experts.load_state_dict(src.val_experts.state_dict())
            dst.out78_head.load_state_dict(src.out78_head.state_dict())

    with torch.no_grad():
        mask_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        m_proj = torch.zeros_like(dst.proj_h0.weight)
        m_proj[:ba, :sa] = 1.0
        m_proj[ba:, sa:] = 1.0
        dst.proj_h0.weight.mul_(m_proj)
        mask_pairs.append((dst.proj_h0.weight, m_proj))

        for l in range(n_sparse_blocks):
            m_up = torch.zeros_like(dst.blk_up[l].weight)
            m_up[0:ma, :ba] = 1.0
            m_up[ma:m_tot, ba:] = 1.0
            m_up[m_tot : m_tot + ma, :ba] = 1.0
            m_up[m_tot + ma : 2 * m_tot, ba:] = 1.0
            dst.blk_up[l].weight.mul_(m_up)
            mask_pairs.append((dst.blk_up[l].weight, m_up))

            m_dn = torch.zeros_like(dst.blk_dn[l].weight)
            m_dn[:ba, :ma] = 1.0
            m_dn[ba:, ma:] = 1.0
            dst.blk_dn[l].weight.mul_(m_dn)
            mask_pairs.append((dst.blk_dn[l].weight, m_dn))

    return dst, mask_pairs


@torch.no_grad()
def enforce_block_diag_masks(
    mask_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    zero_grads: bool = False,
) -> None:
    for p, m in mask_pairs:
        if zero_grads and p.grad is not None:
            p.grad.mul_(m)
        else:
            p.mul_(m)


def build_differential_adamw(
    model: DirectResReGLUFunnelTorch,
    lr_base: float,
    lr_top: float,
    wd: float,
) -> torch.optim.AdamW:
    """Differential AdamW:
      - Coupled top (`blk_up.3`, `blk_ctx.3`, `blk_dn.3`, `router_fc1`, `router_fc2`, `val_experts`): `lr_top`
      - Pre-trained base streams (`emb`, `stem_*`, `proj_*`, `blk_*.0..2`, `out78_head`): `lr_base`
      - `weight_decay = 0.0` on sparse `emb.weight` and all 1D biases; `wd` on dense 2D Linear weights.
    """
    top_prefixes = (
        "blk_up.2.", "blk_ctx.2.", "blk_dn.2.",
        "blk_up.3.", "blk_ctx.3.", "blk_dn.3.",
        "router_fc1.", "router_fc2.", "val_experts.",
    )
    top_decay, top_nodecay, base_decay, base_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_top = name.startswith(top_prefixes)
        use_wd = (p.ndim >= 2) and ("emb" not in name)
        if is_top:
            (top_decay if use_wd else top_nodecay).append(p)
        else:
            (base_decay if use_wd else base_nodecay).append(p)
    return torch.optim.AdamW(
        [
            {"params": top_decay, "lr": lr_top, "weight_decay": wd},
            {"params": top_nodecay, "lr": lr_top, "weight_decay": 0.0},
            {"params": base_decay, "lr": lr_base, "weight_decay": wd},
            {"params": base_nodecay, "lr": lr_base, "weight_decay": 0.0},
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--warm-fused-pt",
        default=str(ARTIFACTS_DIR / "s13_v5_mse_41m_fused640_cl6.pt"),
    )
    ap.add_argument(
        "--resume-l4-pt",
        default=str(ARTIFACTS_DIR / "s13_v5_coupled_l4_58m_step20k_backup.pt"),
    )
    ap.add_argument("--n-sparse-blocks", type=int, default=2)
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--lr-base", type=float, default=6.5e-5)
    ap.add_argument("--lr-top", type=float, default=1.45e-4)
    ap.add_argument("--lr-end", type=float, default=1.2e-6)
    ap.add_argument("--wd", type=float, default=1.1e-4)
    ap.add_argument("--turn-bs", type=int, default=4096)
    ap.add_argument("--dec-bs", type=int, default=2560)
    ap.add_argument("--eval-every", type=int, default=4_000)
    ap.add_argument("--phase3-steps", type=int, default=6_000)
    ap.add_argument("--cl-steps", type=int, default=12_000)
    ap.add_argument("--tag", default="v5_coupled_l4_58m")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    warm_p = Path(args.warm_fused_pt)
    assert warm_p.is_file(), f"Missing warm_fused_pt: {warm_p}"

    if args.smoke:
        torch.backends.cuda.matmul.allow_tf32 = False
        res_p = Path(args.resume_l4_pt) if args.resume_l4_pt else None
        net_l4, masks = build_hybrid_coupled_l4_from_fused640(
            warm_p, device, resume_l4_pt=res_p, n_sparse_blocks=args.n_sparse_blocks
        )
        # Perturb Block 2, Block 3 + off-diagonal val_experts slightly so C++ tests dense Blocks 2,3 + dense E=32 readout!
        with torch.no_grad():
            net_l4.blk_dn[2].weight.add_(torch.randn_like(net_l4.blk_dn[2].weight) * 0.005)
            net_l4.blk_dn[3].weight.add_(torch.randn_like(net_l4.blk_dn[3].weight) * 0.01)
            net_l4.val_experts.weight.add_(torch.randn_like(net_l4.val_experts.weight) * 0.005)
        enforce_block_diag_masks(masks, zero_grads=False)
        net_l4.eval()
        cl6 = nn.Linear(net_l4.feat_dim, 6).to(device)
        nn.init.normal_(cl6.weight, 0.0, 0.03)
        nn.init.zeros_(cl6.bias)

        ev = BenchmarkSuiteEvaluator()
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "hybrid_coupled_l4.dcfn"
            net_l4.export_dcfn_v5(fp, cl6_head=cl6)
            mb = fp.stat().st_size / (1024**2)
            eng = bgbot_cpp.DirectCubefulEngine(str(fp))
            assert eng.is_v5() and eng.has_cubeless_head()

            max_cpp_err = 0.0
            for req in ev.money_cub_reqs[:40]:
                b = np.array([req["board"]], dtype=np.int8)
                ow_i = {"centered": 0, "player": 1, "opponent": 2}[req["cube_owner"]]
                c = np.array([[int(req["cube_value"]), ow_i, 0, 0, 2, 64]], dtype=np.int16)
                x, bnd, _ = bgbot_cpp.encode_dcfn_v4_batch(b, c, np.zeros(1, dtype=np.uint8), False, 1, 320)
                with torch.no_grad():
                    _, rf, _ = net_l4.forward_trunk_and_val(
                        boards_i8_to_emb28_gpu(torch.from_numpy(b).to(device)),
                        torch.from_numpy(x[:, 196:297]).to(device),
                        torch.from_numpy(x[:, 297:320]).to(device),
                    )
                    nd_pt = float(np.clip(float(rf[0].cpu()), bnd[0, 0], bnd[0, 1]))
                cd = eng.cube_action(
                    req["board"], cube_value=req["cube_value"], cube_owner=req["cube_owner"],
                    jacoby=True, beaver=False, max_cube_value=64,
                )
                max_cpp_err = max(max_cpp_err, abs(nd_pt - float(cd.equity_nd)))

            t_s = time.perf_counter()
            _ = eng.batch_checker_play_arrays(ev.money_chk_reqs, n_plies=1, n_threads=1, jacoby=True, beaver=False, max_cube_value=64)
            t_1t = time.perf_counter() - t_s
            t_s = time.perf_counter()
            _ = eng.batch_checker_play_arrays(ev.money_chk_reqs, n_plies=1, n_threads=24, jacoby=True, beaver=False, max_cube_value=64)
            t_24t = time.perf_counter() - t_s

        print(
            f"SMOKE HYBRID COUPLED-TOP L=4 (640/352/480x4, E=32) size={mb:.2f} MB | "
            f"cpp_err={max_cpp_err:.2e} | C++ 14,693 turns: 1T={t_1t:.3f}s, 24T={t_24t:.3f}s",
            flush=True,
        )
        assert max_cpp_err < 2e-6, f"C++ parity error too large: {max_cpp_err}"
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rng = np.random.default_rng(20261230)
    forb_v = build_all_benchmarks_forbidden_void26()
    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))
    base_ev = BenchmarkSuiteEvaluator()
    gpu_ev = GpuV5BenchmarkEvaluator(base_ev, device)

    dagger_dirs = [
        (DAGGER_ROOT / "round_1", 0.60, 0.55),
        (DAGGER_ROOT / "round_2", 0.75, 0.70),
        (DAGGER_ROOT / "round_3_mega", 1.15, 1.15),
        (DAGGER_ROOT / "round_4_mega", 1.35, 1.35),
        (DAGGER_ROOT / "round_5_v5_mega", 2.10, 2.10),
        (DAGGER_ROOT / "round_6_v5_mega", 2.25, 2.25),
    ]
    for opt_r, w_dec, w_trn in [
        ("round_7_v5_fused640", 2.30, 2.30),
        ("round_8_v5_fused640", 2.40, 2.40),
    ]:
        p_r = DAGGER_ROOT / opt_r
        if (p_r / "sibling_3p_turns.npz").is_file() and (p_r / "bellman_3p.npz").is_file():
            dagger_dirs.append((p_r, w_dec, w_trn))

    print(
        f"\n=== [Stage 13 Hybrid Coupled-Top L=4 DCFN v5 Super-Trainer (S=640, B=352, M=480, L=4, E=32) "
        f"across {len(dagger_dirs)} DAgger Rounds] ===",
        flush=True,
    )

    # 1. Load ALL zero-leakage 3-ply + rollout pre-roll cube decisions (holding out 12,000 from final round)
    b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list = [], [], [], [], [], [], []
    val_3p_cube: dict | None = None

    def make_cube_eval_slice(bb: np.ndarray, cc: np.ndarray, nd: np.ndarray, htk: np.ndarray, tk: np.ndarray) -> dict:
        htk_m = htk == 1
        bb_h, cc_h, nd_h, tk_h = bb[htk_m], cc[htk_m], nd[htk_m], tk[htk_m]
        tk_cc = make_take_ctx_i16(cc_h)
        alp_c, bet_c, bev_c, true_dt = compute_dt_affine_and_true_dt(cc_h, np.ones(len(cc_h), dtype=np.uint8), tk_h)
        is_pu_c = (cc_h[:, 2] == 0) & ((cc_h[:, 4] & 6) == 2) & ((cc_h[:, 5] == 64) | (cc_h[:, 5] == 0))
        x_nd, bnd_nd_s, _ = bgbot_cpp.encode_dcfn_v4_batch(bb_h, cc_h, np.zeros(len(bb_h), dtype=np.uint8), False, 28, IN_DIM_V4)
        x_tk, bnd_tk_s, _ = bgbot_cpp.encode_dcfn_v4_batch(bb_h, tk_cc, np.zeros(len(bb_h), dtype=np.uint8), False, 28, IN_DIM_V4)
        return {
            "emb28": boards_i8_to_emb28_gpu(torch.from_numpy(bb_h).to(device)),
            "glob101": torch.from_numpy(np.ascontiguousarray(x_nd[:, 196:297])).to(device),
            "ctx_nd": torch.from_numpy(np.ascontiguousarray(x_nd[:, 297:320])).to(device),
            "ctx_tk": torch.from_numpy(np.ascontiguousarray(x_tk[:, 297:320])).to(device),
            "bnd_nd": torch.from_numpy(bnd_nd_s).to(device),
            "bnd_tk": torch.from_numpy(bnd_tk_s).to(device),
            "nd": nd_h.copy(),
            "true_dt": true_dt.copy(),
            "alp": alp_c.copy(),
            "bet": bet_c.copy(),
            "bev": bev_c.copy(),
            "is_prim_unl": is_pu_c.copy(),
        }

    def append_bellman_npz(path: Path, weight_val: float, holdout_last: int = 0):
        nonlocal val_3p_cube
        if not path.is_file():
            return
        d = np.load(path)
        bb = np.array(d["boards"], dtype=np.int8)
        cl = is_clean_both_orientations(bb, forb_v)
        bb = bb[cl]
        cc = np.array(d["ctx"][cl], dtype=np.int16)
        nd = np.array(d["nd_eq"][cl], dtype=np.float32)
        htk = np.array(d["has_tk"][cl], dtype=np.uint8)
        tk = np.where(htk == 1, np.nan_to_num(d["tk_eq"][cl], nan=0.0), 0.0).astype(np.float32)
        op = np.array(d["opt_eq"][cl], dtype=np.float32)
        if holdout_last > 0 and len(bb) > holdout_last * 3:
            sp = len(bb) - holdout_last
            val_3p_cube = make_cube_eval_slice(bb[sp:], cc[sp:], nd[sp:], htk[sp:], tk[sp:])
            bb, cc, nd, htk, tk, op = bb[:sp], cc[:sp], nd[:sp], htk[:sp], tk[:sp], op[:sp]
        b3_b_list.append(bb)
        b3_c_list.append(cc)
        b3_nd_list.append(nd)
        b3_htk_list.append(htk)
        b3_tk_list.append(tk)
        b3_op_list.append(op)
        b3_w_list.append(np.full(len(bb), weight_val, dtype=np.float32))

    append_bellman_npz(AWS_CORPUS_V2 / "bellman_3p.npz", 0.65)
    for idx_d, (ddir, dec_w, _tw) in enumerate(dagger_dirs):
        append_bellman_npz(ddir / "bellman_3p.npz", dec_w, holdout_last=(12_000 if idx_d == len(dagger_dirs) - 1 else 0))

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
    b3_w_list.append(np.full(len(rp_b), 2.50, dtype=np.float32))

    g_boards = np.concatenate(b3_b_list, axis=0)
    g_ctx = np.concatenate(b3_c_list, axis=0)
    g_nd = np.concatenate(b3_nd_list, axis=0)
    g_htk = np.concatenate(b3_htk_list, axis=0)
    g_tk = np.concatenate(b3_tk_list, axis=0)
    g_op = np.concatenate(b3_op_list, axis=0)
    g_w_src = np.concatenate(b3_w_list, axis=0)
    del b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list

    # 2. Load ALL 3-Ply + CRN-2T multi-move checker turns (MAX_K = 6!)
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
        is_pu_t = (oc_s[:, 2] == 0) & ((oc_s[:, 4] & 6) == 2) & ((oc_s[:, 5] == 64) | (oc_s[:, 5] == 0))
        return {
            "emb28": boards_i8_to_emb28_gpu(torch.from_numpy(ob_s).to(device)),
            "glob101": torch.from_numpy(np.ascontiguousarray(vx[:, 196:297])).to(device),
            "ctx23": torch.from_numpy(np.ascontiguousarray(vx[:, 297:320])).to(device),
            "bnd": torch.from_numpy(vbnd).to(device),
            "meq": eq_s.copy(),
            "offs": of_s.copy(),
            "is_prim_unl": is_pu_t.copy(),
        }

    extra_p = AWS_CORPUS_V2 / "sibling_3p_turns.npz"
    if extra_p.is_file():
        ob0, eq0, of0, oc0 = load_clean_sib_npz(extra_p)
        turn_ob_blocks.append(ob0)
        turn_meq_blocks.append(eq0)
        turn_offs_list.append(of0)
        turn_octx_list.append(oc0)
        turn_w_list.append(np.full(len(oc0), 0.55, dtype=np.float32))

    for idx_d, (ddir, _dw, turn_w) in enumerate(dagger_dirs):
        ob_i, eq_i, of_i, oc_i = load_clean_sib_npz(ddir / "sibling_3p_turns.npz")
        if idx_d == len(dagger_dirs) - 1 and len(oc_i) > 36_000:
            c_tr = int(of_i[12_000])
            trn_3p_turns = make_turn_eval_slice(ob_i[:c_tr], eq_i[:c_tr], of_i[:12_001], oc_i[:12_000])

            split_t = len(oc_i) - 12_000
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
        turn_w_list.append(np.full(len(crn_and_sib["turn_w"]), 3.80, dtype=np.float32))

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

    # 3. Auxiliary 78-Way Dataset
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
    out_x_np, _, out_msk_np = bgbot_cpp.encode_dcfn_v4_batch(ro_b, ro_c, ro_ica, True, 28, IN_DIM_V4)
    aux78_gpu = {
        "boards_i8": torch.from_numpy(ro_b).to(device),
        "glob101": torch.from_numpy(out_x_np[:, 196:297].astype(np.float16)).to(device),
        "ctx23": torch.from_numpy(out_x_np[:, 297:320].astype(np.float16)).to(device),
        "p78": torch.from_numpy(np.clip(ro_p78, 0.0, 1.0)).to(device),
        "msk": torch.from_numpy(out_msk_np.astype(bool)).to(device),
    }
    del out_x_np, out_msk_np

    # 4. Deduplicate ALL unique roller boards & build compact float16 Host Feature Table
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
    u_glob101_f16 = np.empty((n_unique, 101), dtype=np.float16)
    u_lim2 = np.empty((n_unique, 2), dtype=np.float32)

    enc_chunk = 1_000_000
    for s in range(0, n_unique, enc_chunk):
        e = min(n_unique, s + enc_chunk)
        sub_f32 = bgbot_cpp.encode_dcfn_v4_boards_batch(u_boards_i8[s:e], IN_DIM_V4, 28)
        u_glob101_f16[s:e] = sub_f32[:, 196:297].astype(np.float16)
        u_lim2[s:e] = 1.0 + 2.0 * sub_f32[:, 199:201]
        del sub_f32

    b_offs = np.cumsum([0] + blk_lens)
    id_g = inv_all[b_offs[0] : b_offs[1]].astype(np.int32)
    id_bdb = inv_all[b_offs[1] : b_offs[2]].astype(np.int32)
    id_ro_dead = inv_all[b_offs[2] : b_offs[3]].astype(np.int32)
    id_sib = inv_all[b_offs[3] : b_offs[4]].astype(np.int32)
    del inv_all

    MAX_K = 6
    t_bids_np, t_meq_np, t_msk_np, t_octx_np, t_tw_src = _pack_turns_fast(
        id_sib, all_sib_meq, all_turn_offs, all_sib_octx, all_sib_tw, max_k=MAX_K
    )
    del id_sib, all_sib_meq, all_turn_offs, all_sib_octx, all_sib_tw
    n_turns = len(t_bids_np)

    # Walker-Vose Alias Tables: Emphasize Contact Turns (priming/attacking/contact-racing) & Primary Unlimited!
    gap01 = np.maximum(0.0, t_meq_np[:, 0] - t_meq_np[:, 1])
    diff_mult = np.where(
        (gap01 >= 0.0005) & (gap01 <= 0.165),
        1.75,
        np.where((gap01 > 0.165) & (gap01 <= 0.320), 1.10, 0.70),
    ).astype(np.float32)
    is_contact_t = u_glob101_f16[t_bids_np[:, 0], 0] < 0.5  # contact_free == 0 (priming/attacking/anchoring/racing)
    is_prim_unl_t = (
        (t_octx_np[:, 2] == 0)
        & ((t_octx_np[:, 4] & 6) == 2)
        & ((t_octx_np[:, 5] == 64) | (t_octx_np[:, 5] == 0))
    )
    turn_alias_p, turn_alias_idx = build_alias_table(
        t_tw_src * diff_mult * np.where(is_contact_t, 1.15, 0.96) * np.where(is_prim_unl_t, 1.45, 1.00)
    )
    del gap01, diff_mult, is_contact_t, is_prim_unl_t, t_tw_src

    alp_g, bet_g, bev_g, true_dt_g = compute_dt_affine_and_true_dt(g_ctx, g_htk, g_tk)
    close_take_side = (g_htk == 1) & (true_dt_g >= 0.75) & (true_dt_g <= 1.00)
    close_pass_side = (g_htk == 1) & (true_dt_g > 1.00) & (true_dt_g <= 1.25)
    n_ct = max(1, int(close_take_side.sum()))
    n_cp = max(1, int(close_pass_side.sum()))
    pass_balance_ratio = float(np.clip(n_ct / n_cp, 0.75, 1.65))
    in_dbl_bdy = (g_htk == 1) & (~(close_take_side | close_pass_side)) & (np.abs(np.minimum(1.0, true_dt_g) - g_nd) < 0.16)
    cube_bdy_mult = np.where(
        close_take_side,
        2.15,
        np.where(close_pass_side, 2.15 * pass_balance_ratio, np.where(in_dbl_bdy, 1.60, 0.85)),
    ).astype(np.float32)
    is_prim_unl_g = (
        (g_ctx[:, 2] == 0)
        & ((g_ctx[:, 4] & 6) == 2)
        & ((g_ctx[:, 5] == 64) | (g_ctx[:, 5] == 0))
    )
    dec_alias_p, dec_alias_idx = build_alias_table(g_w_src * cube_bdy_mult * np.where(is_prim_unl_g, 1.40, 1.00))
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

    host_ram_gb = (u_boards_i8.nbytes + u_glob101_f16.nbytes) / (1024**3)
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"  Prepared {n_unique:,} unique zero-leakage boards ({time.perf_counter()-t_dedup:.1f}s, pass_bal={pass_balance_ratio:.2f}) | "
        f"gold_3p_dec={n_gd:,}, gold_3p_turns={n_turns:,}, ro_dead={len(id_ro_dead):,}, bdb={len(id_bdb):,} | "
        f"HostTable={host_ram_gb:.2f} GiB, GPU_VRAM={vram_gb:.2f} GiB",
        flush=True,
    )

    tag = args.tag
    log_path = ARTIFACTS_DIR / f"s13_{tag}_log.json"
    best_pt = ARTIFACTS_DIR / f"s13_{tag}_best_plain.pt"
    ema_final_pt = ARTIFACTS_DIR / f"s13_{tag}_ema_final_plain.pt"
    swa_pt = ARTIFACTS_DIR / f"s13_{tag}_swa_plain.pt"
    history: list[dict] = []
    best_val3p = 1e9

    @torch.no_grad()
    def eval_turn_slice(plain_model: DirectResReGLUFunnelTorch, sl: dict | None, prim_unl_only: bool = False) -> float:
        if sl is None:
            return -1.0
        eb, gb, cb, bb = sl["emb28"], sl["glob101"], sl["ctx23"], sl["bnd"]
        preds = []
        for s in range(0, len(eb), 32768):
            e = min(len(eb), s + 32768)
            _, raw, _ = plain_model.forward_trunk_and_val(eb[s:e], gb[s:e], cb[s:e])
            preds.append((-torch.clamp(raw, min=bb[s:e, 0], max=bb[s:e, 1])).cpu().numpy())
        p_all = np.concatenate(preds, axis=0)
        v_eq, v_of = sl["meq"], sl["offs"]
        pu_m = sl.get("is_prim_unl")
        err_sum = 0.0
        n_nontriv = 0
        for t in range(len(v_of) - 1):
            if prim_unl_only and pu_m is not None and not bool(pu_m[t]):
                continue
            a0, a1 = int(v_of[t]), int(v_of[t + 1])
            teq = v_eq[a0:a1]
            if float(teq.max() - teq.min()) <= 1e-6:
                continue
            pick = int(np.argmax(p_all[a0:a1]))
            err_sum += max(0.0, float(teq.max() - teq[pick]))
            n_nontriv += 1
        return 500.0 * err_sum / max(1, n_nontriv)

    @torch.no_grad()
    def eval_cube_slice(plain_model: DirectResReGLUFunnelTorch, sl: dict | None, prim_unl_only: bool = False) -> float:
        if sl is None:
            return -1.0
        eb, gb = sl["emb28"], sl["glob101"]
        _, r_nd, _ = plain_model.forward_trunk_and_val(eb, gb, sl["ctx_nd"])
        _, r_tk, _ = plain_model.forward_trunk_and_val(eb, gb, sl["ctx_tk"])
        p_nd = torch.clamp(r_nd, min=sl["bnd_nd"][:, 0], max=sl["bnd_nd"][:, 1]).cpu().numpy()
        p_tk = torch.clamp(r_tk, min=sl["bnd_tk"][:, 0], max=sl["bnd_tk"][:, 1]).cpu().numpy()
        p_dt = np.where(sl["bev"] & (p_tk < 0.0), 4.0 * p_tk, sl["alp"] * p_tk + sl["bet"])
        t_nd, t_dt = sl["nd"], sl["true_dt"]
        if prim_unl_only and sl.get("is_prim_unl") is not None:
            m = sl["is_prim_unl"]
            p_nd, p_dt, t_nd, t_dt = p_nd[m], p_dt[m], t_nd[m], t_dt[m]
        t_offer, p_offer = np.minimum(1.0, t_dt), np.minimum(1.0, p_dt)
        pred_dbl = p_offer > p_nd
        dbl_err = np.where(pred_dbl, np.maximum(0.0, t_nd - t_offer), np.maximum(0.0, t_offer - t_nd))
        tw_m = (t_offer - t_nd) > -0.15
        pred_tak = p_dt[tw_m] <= 1.0
        tak_err = np.where(pred_tak, np.maximum(0.0, t_dt[tw_m] - 1.0), np.maximum(0.0, 1.0 - t_dt[tw_m]))
        return 500.0 * float(dbl_err.sum() + tak_err.sum()) / max(1, len(dbl_err) + int(tw_m.sum()))

    def eval_and_record(m_eval: DirectResReGLUFunnelTorch, stage_tag: str, step_num: int, nz_gate: float) -> dict:
        nonlocal best_val3p
        was_tr = m_eval.training
        m_eval.eval()
        metrics = gpu_ev.evaluate(m_eval)
        val3p_chk = eval_turn_slice(m_eval, val_3p_turns, prim_unl_only=True)
        val3p_chk_all = eval_turn_slice(m_eval, val_3p_turns, prim_unl_only=False)
        trn3p_chk = eval_turn_slice(m_eval, trn_3p_turns, prim_unl_only=True)
        val3p_cub = eval_cube_slice(m_eval, val_3p_cube, prim_unl_only=True)
        val3p_tot = 0.84 * val3p_chk + 0.16 * max(0.0, val3p_cub)
        metrics.update({
            "tag": stage_tag,
            "step": step_num,
            "gate_nz_frac": round(nz_gate, 4),
            "trn3p_chk_pr": round(trn3p_chk, 3),
            "val3p_chk_pr": round(val3p_chk, 3),
            "val3p_chk_all_pr": round(val3p_chk_all, 3),
            "val3p_cub_pr": round(val3p_cub, 3),
            "val3p_tot_pr": round(val3p_tot, 4),
            "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        })
        is_best = val3p_tot < best_val3p
        if is_best:
            best_val3p = val3p_tot
            torch.save(m_eval.state_dict(), best_pt)
        torch.save(m_eval.state_dict(), ema_final_pt)
        metrics["is_best"] = is_best
        history.append(metrics)
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        mark = f" *** BEST (val3P_unl={val3p_tot:.3f}) ***" if is_best else ""
        print(
            f"  [{stage_tag} {step_num:5d}] ({metrics['elapsed_min']:.1f}m, val3P_unl={val3p_tot:.3f}[chk={val3p_chk:.3f},cub={val3p_cub:.3f}], all={val3p_chk_all:.3f}, trn3P={trn3p_chk:.3f}) "
            f"Money1P={metrics['money_pr']:.3f} (Chk={metrics['money_chk_pr']:.3f}, Cub={metrics['money_cub_pr']:.3f}, "
            f"Dbl={metrics['money_dbl_pr']:.3f}, Tak={metrics['money_tak_pr']:.3f}, "
            f"PureRace={metrics['purerace_chk_pr']:.3f}, BDB={metrics['bdb_zone_chk_pr']:.3f}) | "
            f"Match5={metrics['match5_pr']:.3f} | Snake(RO)={metrics['snake_pr_ro']:.2f}{mark}",
            flush=True,
        )
        if was_tr:
            m_eval.train()
        return metrics

    res_l4_p = Path(args.resume_l4_pt) if args.resume_l4_pt else None
    model, mask_pairs = build_hybrid_coupled_l4_from_fused640(
        warm_p, device, resume_l4_pt=res_l4_p, n_sparse_blocks=args.n_sparse_blocks
    )
    eval_and_record(model, "hybrid_l4_init", 0, 0.30)

    n_steps = args.steps
    dec_bs = args.dec_bs
    bdb_bs = 512
    ro_bs = 512
    turn_bs = args.turn_bs
    aux78_bs = 256
    n_bdb = len(id_bdb)
    n_ro_d = len(id_ro_dead)
    n_dctx = len(dead_ctx23_g)
    n_aux78 = len(aux78_gpu["p78"])

    opt = build_differential_adamw(model, lr_base=args.lr_base, lr_top=args.lr_top, wd=args.wd)
    warmup = min(800, max(200, n_steps // 35))

    def make_lr_fn(lr0: float):
        def _fn(step_i: int) -> float:
            if step_i < warmup:
                return float(step_i + 1) / float(warmup)
            prog = float(step_i - warmup) / float(max(1, n_steps - warmup))
            cos_v = 0.5 * (1.0 + np.cos(np.pi * prog))
            min_r = args.lr_end / lr0
            return float(min_r + (1.0 - min_r) * cos_v)
        return _fn

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=[
            make_lr_fn(args.lr_top),
            make_lr_fn(args.lr_top),
            make_lr_fn(args.lr_base),
            make_lr_fn(args.lr_base),
        ],
    )

    ema_net = copy.deepcopy(model).eval()
    ema_net.drop_prob = 0.0
    for p in ema_net.parameters():
        p.requires_grad_(False)
    ema_mask_pairs: list[tuple[torch.Tensor, torch.Tensor]] = [
        (ema_net.proj_h0.weight, mask_pairs[0][1]),
    ]
    for l_sp in range(args.n_sparse_blocks):
        ema_mask_pairs.append((ema_net.blk_up[l_sp].weight, mask_pairs[1 + 2 * l_sp][1]))
        ema_mask_pairs.append((ema_net.blk_dn[l_sp].weight, mask_pairs[2 + 2 * l_sp][1]))

    swa_net = copy.deepcopy(model).eval()
    swa_net.drop_prob = 0.0
    for p in swa_net.parameters():
        p.requires_grad_(False)
        p.zero_()
    swa_count = 0
    swa_start_step = int(n_steps * 0.50)

    batch_q: queue.Queue = queue.Queue(maxsize=4)
    stop_ev = threading.Event()
    max_rows_step = dec_bs + bdb_bs + ro_bs + turn_bs * MAX_K
    n_ring = 8
    worker_rings = [
        [
            (
                torch.empty((max_rows_step, 26), dtype=torch.int8, pin_memory=(device.type == "cuda")),
                torch.empty((max_rows_step, 101), dtype=torch.float16, pin_memory=(device.type == "cuda")),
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
            local_rng = np.random.default_rng(9100000 + worker_id * 10007)
            my_ring = worker_rings[worker_id]
            for loc_i, _ in enumerate(step_indices):
                if stop_ev.is_set():
                    break
                b_buf, g101_buf, gi_buf, ki_buf, ri_buf, ti_buf = my_ring[loc_i % n_ring]
                gi, ki, ri, ti = gi_buf.numpy(), ki_buf.numpy(), ri_buf.numpy(), ti_buf.numpy()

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
                bids_trn = t_bids_np[ti][t_msk_np[ti]]

                all_bids = np.concatenate([bids_dec, bids_bdb, bids_ro, bids_trn], axis=0)
                n_tot = len(all_bids)
                np.take(u_boards_i8, all_bids, axis=0, out=b_buf[:n_tot].numpy())
                np.take(u_glob101_f16, all_bids, axis=0, out=g101_buf[:n_tot].numpy())
                batch_q.put((b_buf[:n_tot], g101_buf[:n_tot], gi_buf, ki_buf, ri_buf, ti_buf, len(bids_trn)))
        except BaseException as exc:
            batch_q.put(exc)

    th_list = []
    for wid in range(2):
        th = threading.Thread(target=prefetch_worker, args=(wid, range(wid, n_steps, 2)), daemon=True)
        th.start()
        th_list.append(th)

    copy_stream = torch.cuda.Stream(device=device)
    model.train()
    model.drop_prob = 0.0
    loss_acc = 0.0
    nz_acc = 0.0

    print(
        f"  --- Training Coupled-Top L=4 ({n_steps} steps, turn_bs={turn_bs}, dec_bs={dec_bs}, "
        f"lr_top={args.lr_top:.1e}, lr_base={args.lr_base:.1e} -> {args.lr_end:.1e}) ---",
        flush=True,
    )

    try:
        for st in range(1, n_steps + 1):
            q_item = batch_q.get(timeout=90.0)
            if isinstance(q_item, BaseException):
                raise q_item
            b_pin, g101_pin, gi_pin, ki_pin, ri_pin, ti_pin, n_trn_valid = q_item
            with torch.cuda.stream(copy_stream):
                b_g = b_pin.to(device, non_blocking=True)
                g101_g = g101_pin.to(device, non_blocking=True)
                gi = gi_pin.to(device, non_blocking=True)
                ki_idx = ki_pin.to(device, non_blocking=True)
                ri_idx = ri_pin.to(device, non_blocking=True)
                ti = ti_pin.to(device, non_blocking=True)
            torch.cuda.current_stream(device).wait_stream(copy_stream)

            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                model.emb.weight[EMB_PAD_IDX].zero_()

            emb28_all = boards_i8_to_emb28_gpu(b_g)
            glob_all = g101_g.float()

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
            loss_aux78 = (-(aux78_gpu["p78"][oi] * log_q78).sum(dim=-1) + 1.5 * (log_q78.exp() - aux78_gpu["p78"][oi]).square().sum(dim=-1)).mean()

            # --- True Quadratic-MSE / Wide-Delta Huber + Soft-Expected-PR Cube Losses ---
            loss_nd = scaled_quad_huber(p_nd, t_nd, delta=0.12, ref=0.020)
            loss_bdb = scaled_quad_huber(p_bdb, y_bdb, delta=0.08, ref=0.012)
            loss_ro_dead = scaled_quad_huber(p_ro, y_ro, delta=0.12, ref=0.018)

            t_nd_h = t_nd[htk]
            p_dt = torch.where(bev_h & (p_tk < 0.0), 4.0 * p_tk, alp_h * p_tk + bet_h)
            t_dt = torch.where(bev_h & (t_tk_h < 0.0), 4.0 * t_tk_h, alp_h * t_tk_h + bet_h)

            wtk = torch.where(
                (t_dt >= 0.72) & (t_dt <= 1.28),
                9.0,
                torch.where((t_dt >= 0.40) & (t_dt <= 1.60), 3.0, 0.70),
            )
            loss_tk = (wtk * scaled_quad_huber(p_tk, t_tk_h, delta=0.10, ref=0.018, reduction="none")).mean() / wtk.mean()

            p_offer = torch.clamp(p_dt, max=1.0)
            t_offer = torch.clamp(t_dt, max=1.0)
            loss_op = scaled_quad_huber(p_op, t_op_h, delta=0.12, ref=0.020)
            loss_op_cons = scaled_quad_huber(p_op, torch.maximum(p_nd[htk], p_offer).detach(), delta=0.08, ref=0.015)

            t_dbl_adv = t_offer - t_nd_h
            p_dbl_adv = p_offer - p_nd[htk]
            w_dbl = torch.where(t_dbl_adv.abs() < 0.15, 6.0, 0.85)
            loss_dbl_m = (w_dbl * scaled_quad_huber(p_dbl_adv, t_dbl_adv, delta=0.10, ref=0.018, reduction="none")).mean() / w_dbl.mean()

            tk_zone = (t_dt >= 0.48) & (t_dt <= 1.52)
            if tk_zone.any():
                td_z = t_dt[tk_zone]
                pd_z = p_dt[tk_zone]
                is_tk_side = td_z <= 1.0
                n_ts = float(max(1, int(is_tk_side.sum().item())))
                n_ps = float(max(1, int((~is_tk_side).sum().item())))
                side_bal = torch.where(is_tk_side, 0.5 * (n_ts + n_ps) / n_ts, 0.5 * (n_ts + n_ps) / n_ps)
                w_tak = side_bal * torch.where((td_z - 1.0).abs() < 0.18, 8.5, 1.5)
                loss_tak_m = (
                    w_tak * scaled_quad_huber(1.0 - pd_z, 1.0 - td_z, delta=0.10, ref=0.016, reduction="none")
                ).mean() / w_tak.mean()

                # Smooth Differentiable Soft-Expected-Take-PR Surrogate!
                tak_regret = (td_z - 1.0).abs()
                wrong_dir = torch.where(is_tk_side, pd_z - 1.0, 1.0 - pd_z)  # >0 when wrong Take/Pass decision!
                loss_tak_soft_pr = (side_bal * tak_regret * torch.sigmoid(wrong_dir / 0.015)).mean() * 16.0

                close_bdy = (td_z - 1.0).abs() < 0.16
                if int(close_bdy.sum().item()) >= 8:
                    loss_tak_bias = ((pd_z[close_bdy] - td_z[close_bdy]).mean()).square() * 8.0
                else:
                    loss_tak_bias = p_nd.sum() * 0.0
            else:
                loss_tak_m = p_nd.sum() * 0.0
                loss_tak_soft_pr = p_nd.sum() * 0.0
                loss_tak_bias = p_nd.sum() * 0.0

            # --- Checker Play: 6-Candidate Quadratic Pairwise + Multi-Temp Soft-Expected-PR + Move Level ---
            pred_mat = torch.full((turn_bs, MAX_K), -1e4, dtype=torch.float32, device=device)
            pred_mat.view(-1)[flat_msk] = v_moves_valid

            p_pairs = pred_mat[:, pair_i_g] - pred_mat[:, pair_j_g]
            t_pairs = (tb_meq[:, pair_i_g] - tb_meq[:, pair_j_g]).clamp(min=0.0)
            m_pairs = tb_msk[:, pair_i_g] & tb_msk[:, pair_j_g]

            pair_w = torch.where(
                pair_top1_g.unsqueeze(0),
                torch.where(t_pairs <= 0.165, 5.8, torch.where(t_pairs <= 0.360, 2.3, 0.80)),
                torch.where(t_pairs <= 0.165, 1.30, 0.45),
            )
            pair_err = scaled_quad_huber(p_pairs, t_pairs, delta=0.14, ref=0.018, reduction="none")
            loss_pairs_all = (pair_w[m_pairs] * pair_err[m_pairs]).mean() / pair_w[m_pairs].mean()

            reg_mat = torch.where(tb_msk, (tb_meq[:, 0:1] - tb_meq).clamp(min=0.0), torch.zeros_like(tb_meq))
            soft_pr_14 = (F.softmax(pred_mat / 0.014, dim=-1) * reg_mat).sum(dim=-1).mean()
            soft_pr_07 = (F.softmax(pred_mat / 0.007, dim=-1) * reg_mat).sum(dim=-1).mean()
            loss_soft_pr = (0.55 * soft_pr_14 + 0.45 * soft_pr_07) * 20.0

            true_valid = tb_meq.view(-1)[flat_msk]
            loss_move_lvl = scaled_quad_huber(v_moves_valid, true_valid, delta=0.14, ref=0.020)

            loss = (
                0.95 * loss_nd
                + 1.75 * loss_tk
                + 1.00 * loss_op
                + 0.25 * loss_op_cons
                + 1.45 * loss_dbl_m
                + 2.45 * loss_tak_m
                + 1.30 * loss_tak_soft_pr
                + 1.10 * loss_tak_bias
                + 1.05 * loss_bdb
                + 0.85 * loss_ro_dead
                + 6.40 * loss_pairs_all
                + 1.75 * loss_soft_pr
                + 1.35 * loss_move_lvl
                + 0.04 * loss_aux78
            )
            loss.backward()
            enforce_block_diag_masks(mask_pairs, zero_grads=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                enforce_block_diag_masks(mask_pairs, zero_grads=False)
                model.emb.weight[EMB_PAD_IDX].zero_()

            cur_decay = min(0.9995, 1.0 - 1.0 / (40.0 + st))
            update_ema(ema_net, model, cur_decay)
            with torch.no_grad():
                enforce_block_diag_masks(ema_mask_pairs, zero_grads=False)
                ema_net.emb.weight[EMB_PAD_IDX].zero_()
                if st >= swa_start_step and (st % 500 == 0 or st == n_steps):
                    swa_count += 1
                    w_swa = 1.0 / float(swa_count)
                    for ps, pe in zip(swa_net.parameters(), ema_net.parameters()):
                        ps.mul_(1.0 - w_swa).add_(pe, alpha=w_swa)
                    swa_net.emb.weight[EMB_PAD_IDX].zero_()

            loss_acc += float(loss.item())

            if st % args.eval_every == 0 or st == n_steps:
                denom = min(args.eval_every, st)
                mean_nz = nz_acc / denom
                lrs = sched.get_last_lr()
                print(
                    f"    step {st:5d}/{n_steps}: avg_loss={loss_acc/denom:.5f}, gate_nz={100*mean_nz:.1f}%, "
                    f"lr_top={lrs[0]:.2e}, lr_base={lrs[2]:.2e}",
                    flush=True,
                )
                loss_acc = 0.0
                nz_acc = 0.0
                eval_and_record(ema_net, "coupled_l4_ema", st, mean_nz)
    finally:
        stop_ev.set()
        while not batch_q.empty():
            try:
                batch_q.get_nowait()
            except queue.Empty:
                break
        for th in th_list:
            th.join(timeout=2.0)

    if swa_count > 0:
        torch.save(swa_net.state_dict(), swa_pt)
        eval_and_record(swa_net, "coupled_l4_swa_tail", n_steps, 0.30)

    # Pick winning checkpoint strictly on held-out primary-unlimited 3-ply validation PR across {best_pt, ema_final_pt, swa_pt}!
    cand_pts = [("best_val3p", best_pt), ("ema_final", ema_final_pt)]
    if swa_count > 0 and swa_pt.is_file():
        cand_pts.append(("swa_tail", swa_pt))

    best_net = DirectResReGLUFunnelTorch(
        stem_dim=640, trunk_dim=352, block_mid=480, n_blocks=4, n_experts=32, router_hidden=64
    ).to(device)
    win_name = "best_val3p"
    win_score = 1e9
    for cname, cpt in cand_pts:
        if not cpt.is_file():
            continue
        tmp = DirectResReGLUFunnelTorch(640, 352, 480, 4, 32, 64).to(device)
        tmp.load_state_dict(torch.load(cpt, map_location=device, weights_only=True))
        tmp.eval()
        sc = 0.84 * eval_turn_slice(tmp, val_3p_turns, prim_unl_only=True) + 0.16 * max(
            0.0, eval_cube_slice(tmp, val_3p_cube, prim_unl_only=True)
        )
        print(f"  [Candidate {cname}] heldout val3P_unl={sc:.4f}", flush=True)
        if sc < win_score:
            win_score = sc
            win_name = cname
            best_net.load_state_dict(tmp.state_dict())
    best_net.eval()
    print(f"  -> Selected winning checkpoint: {win_name} (val3P_unl={win_score:.4f})", flush=True)

    final_val3p_chk = eval_turn_slice(best_net, val_3p_turns, prim_unl_only=True)
    final_val3p_cub = eval_cube_slice(best_net, val_3p_cube, prim_unl_only=True)
    final_trn3p_chk = eval_turn_slice(best_net, trn_3p_turns, prim_unl_only=True)

    del gold_meta_gpu, turns_meta_gpu, aux78_gpu, u_boards_i8, u_glob101_f16, t_bids_np, t_msk_np
    del val_3p_turns, trn_3p_turns, val_3p_cube
    torch.cuda.empty_cache()

    print("\n=== [Stage C & D: Polishing 78-Way & 5-Way Cubeless Heads on Coupled-Top L=4] ===", flush=True)
    out_dcfn = ARTIFACTS_DIR / f"s13_{tag}_cl6.dcfn"
    out_pt = ARTIFACTS_DIR / f"s13_{tag}_cl6.pt"
    calib = polish_outcomes_and_cubeless_heads(
        best_net, device, rng, forb_v,
        ro_b, ro_c, ro_ica, ro_p78, ro_dead_boards, ro_dead_excl6, bdb_boards, bdb_excl6,
        args.phase3_steps, args.cl_steps, out_dcfn, out_pt,
    )
    summary = gpu_ev.evaluate(best_net)
    summary.update(calib)
    summary.update({
        "arch": "DCFN_v5_HybridCoupledTop_L4",
        "stem_dim": 640,
        "trunk_dim": 352,
        "block_mid": 480,
        "n_blocks": 4,
        "n_experts": 32,
        "trn3p_chk_pr": round(final_trn3p_chk, 3),
        "val3p_chk_pr": round(final_val3p_chk, 3),
        "val3p_cub_pr": round(final_val3p_cub, 3),
        "total_elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    })
    (ARTIFACTS_DIR / f"s13_{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== [FINAL STAGE 13 HYBRID COUPLED-TOP L=4 SUMMARY] ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
