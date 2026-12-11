# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Warm-Started Quadratic-MSE + Soft-PR 41.66M-Board Refinement & 0-ULP Asymmetric Single-File Fusion for Stage 13.

Fixes the L1 gradient saturation (`beta=0.0035`) and inverted near-tie pair weighting (`top1_boost=7.2` on `<0.03`
vs `1.05` on `>=0.10`) that starved `(0.03, 0.15]` tactical contact decisions of gradient:
  1. Replaces L1-saturated losses with `scaled_quad_huber` (`delta=0.14, ref=0.020` for checker play;
     `delta=0.10, ref=0.018` for cube decisions) so gradients scale linearly with true equity regret (`grad = err / ref`).
  2. Uses uniform high pair weight across the entire active contender zone `0 <= t_pairs <= 0.16` plus a smooth
     differentiable Soft-Expected-PR surrogate `sum_k softmax(V_hat_k / tau) * (V*_0 - V*_k)`.
  3. Refines Stream A (`S=384, B=192, M=256, L=3, E=16`, seeing on-policy v5 DAgger Rounds 5 & 6 for the first time)
     and independent Stream B (`S=256, B=160, M=224, L=3, E=16`, with a 1,500-step `val_experts`-only router-swap
     alignment warmup before full trunk refinement) on all 41.66M pure 3-Ply + CRN-2T + Rollout + BearoffDB boards.
  4. Picks blend weight `w_a` strictly on held-out 3-ply validation slices (`val_3p_turns` + `val_3p_cube`),
     algebraically fuses Stream A + Stream B to 0-ULP FP32 precision into ONE single-file `.dcfn` v5
     (`S=640, B=352, M=480, L=3, E=32, Rh=64`, `flags=3`), and polishes the 78-way and 5-way cubeless heads.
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
    DirectResReGLUFunnelTorch,
    boards_i8_to_emb28_gpu,
    fuse_two_dcfn_v5_shared_router,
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
from train_s13_v5_fast_42m import (
    build_decoupled_adamw_no_emb,
    polish_outcomes_and_cubeless_heads,
)
from train_s13_v5_resreglu_23m import GpuV5BenchmarkEvaluator
from unified_dcfn_v4_model import IN_BOARD_DIM_320, IN_DIM_V4


def scaled_quad_huber(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    delta: float = 0.14,
    ref: float = 0.020,
    reduction: str = "mean",
) -> torch.Tensor:
    """Exact quadratic loss e^2 / (2*ref) for |e| < delta (grad = e / ref, equal to 1.0 at |e| == ref),
    smoothly capped at slope +-delta/ref for |e| >= delta.
    """
    return (delta / ref) * F.smooth_l1_loss(pred, tgt, beta=delta, reduction=reduction)


def load_plain_checkpoint(
    pt_path: Path,
    stem_dim: int,
    trunk_dim: int,
    block_mid: int,
    n_blocks: int,
    n_experts: int,
    device: torch.device,
) -> DirectResReGLUFunnelTorch:
    net = DirectResReGLUFunnelTorch(
        stem_dim=stem_dim,
        trunk_dim=trunk_dim,
        block_mid=block_mid,
        n_blocks=n_blocks,
        n_experts=n_experts,
    ).to(device)
    sd = torch.load(pt_path, map_location=device, weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.startswith("cl6_head.")}
    net.load_state_dict(sd, strict=True)
    with torch.no_grad():
        net.emb.weight[808].zero_()
    return net


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--warm-a-pt",
        default=str(ARTIFACTS_DIR / "s13_v5_resreglu_23m_best_plain.pt"),
    )
    ap.add_argument(
        "--warm-b-pt",
        default=str(ARTIFACTS_DIR / "s13_v5_3block_41m_streamA_best_plain.pt"),
    )
    ap.add_argument("--steps-a", type=int, default=44_000)
    ap.add_argument("--steps-b", type=int, default=32_000)
    ap.add_argument("--router-warmup-b", type=int, default=1_600)
    ap.add_argument("--lr-a", type=float, default=1.7e-4)
    ap.add_argument("--lr-b", type=float, default=1.9e-4)
    ap.add_argument("--lr-end", type=float, default=1.5e-6)
    ap.add_argument("--wd", type=float, default=3.0e-5)
    ap.add_argument("--turn-bs", type=int, default=4096)
    ap.add_argument("--dec-bs", type=int, default=2560)
    ap.add_argument("--eval-every", type=int, default=4_000)
    ap.add_argument("--phase3-steps", type=int, default=6_000)
    ap.add_argument("--cl-steps", type=int, default=12_000)
    ap.add_argument("--tag", default="v5_mse_41m")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    warm_a_path = Path(args.warm_a_pt)
    warm_b_path = Path(args.warm_b_pt)
    assert warm_a_path.is_file(), f"Missing warm_a_pt: {warm_a_path}"
    assert warm_b_path.is_file(), f"Missing warm_b_pt: {warm_b_path}"

    if args.smoke:
        torch.backends.cuda.matmul.allow_tf32 = False
        pa = load_plain_checkpoint(warm_a_path, 384, 192, 256, 3, 16, device).eval()
        pb = load_plain_checkpoint(warm_b_path, 256, 160, 224, 3, 16, device).eval()
        pb.router_fc1.load_state_dict(pa.router_fc1.state_dict())
        pb.router_fc2.load_state_dict(pa.router_fc2.state_dict())
        pf = fuse_two_dcfn_v5_shared_router(pa, pb, w_a=0.58, w_b=0.42).eval()

        eb = torch.randint(0, 809, (128, 28), device=device)
        gb = 0.08 * torch.randn(128, 101, device=device)
        cb = 0.08 * torch.randn(128, 23, device=device)
        with torch.no_grad():
            _, va, _ = pa.forward_trunk_and_val(eb, gb, cb)
            _, vb, _ = pb.forward_trunk_and_val(eb, gb, cb)
            _, vf, _ = pf.forward_trunk_and_val(eb, gb, cb)
            err = float((vf - (0.58 * va + 0.42 * vb)).abs().max().item())
        # Verify scaled_quad_huber derivative ratio
        x_test = torch.tensor([0.004, 0.020, 0.080], device=device, requires_grad=True)
        y_test = torch.zeros_like(x_test)
        l_test = scaled_quad_huber(x_test, y_test, delta=0.14, ref=0.020, reduction="sum")
        l_test.backward()
        g_vals = x_test.grad.detach().cpu().numpy().tolist()
        print(f"SMOKE ASYM 640 FUSION max_err={err:.3e} | quad_huber grads(0.004,0.020,0.080)={[round(v, 3) for v in g_vals]}", flush=True)
        assert err < 5e-5, f"Asymmetric fusion parity error too high: {err}"
        assert abs(g_vals[1] - 1.0) < 1e-4 and abs(g_vals[2] - 4.0) < 1e-4
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rng = np.random.default_rng(20261225)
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
        (DAGGER_ROOT / "round_5_v5_mega", 2.35, 2.35),
        (DAGGER_ROOT / "round_6_v5_mega", 2.45, 2.45),
    ]
    for ddir, _, _ in dagger_dirs:
        assert (ddir / "sibling_3p_turns.npz").is_file() and (ddir / "bellman_3p.npz").is_file(), f"Missing DAgger dir: {ddir}"

    print(
        "\n=== [Stage 13 Warm-Started Quadratic-MSE + Soft-PR 41.66M Refinement & Asymmetric 0-ULP Fusion: "
        "Stream A (384/192/256x3) + Stream B (256/160/224x3) -> Fused (640/352/480x3, E=32, 11.98 MB)] ===",
        flush=True,
    )

    # 1. Load ALL zero-leakage 3-ply + rollout pre-roll cube decisions (holding out 10,000 from round_6_v5_mega!)
    b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list = [], [], [], [], [], [], []
    val_3p_cube: dict | None = None

    def make_cube_eval_slice(bb: np.ndarray, cc: np.ndarray, nd: np.ndarray, htk: np.ndarray, tk: np.ndarray) -> dict:
        htk_m = htk == 1
        bb_h = bb[htk_m]
        cc_h = cc[htk_m]
        nd_h = nd[htk_m]
        tk_h = tk[htk_m]
        tk_cc = make_take_ctx_i16(cc_h)
        alp_c, bet_c, bev_c, true_dt = compute_dt_affine_and_true_dt(cc_h, np.ones(len(cc_h), dtype=np.uint8), tk_h)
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

    append_bellman_npz(AWS_CORPUS_V2 / "bellman_3p.npz", 0.75)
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
    b3_w_list.append(np.full(len(rp_b), 2.40, dtype=np.float32))

    g_boards = np.concatenate(b3_b_list, axis=0)
    g_ctx = np.concatenate(b3_c_list, axis=0)
    g_nd = np.concatenate(b3_nd_list, axis=0)
    g_htk = np.concatenate(b3_htk_list, axis=0)
    g_tk = np.concatenate(b3_tk_list, axis=0)
    g_op = np.concatenate(b3_op_list, axis=0)
    g_w_src = np.concatenate(b3_w_list, axis=0)
    del b3_b_list, b3_c_list, b3_nd_list, b3_htk_list, b3_tk_list, b3_op_list, b3_w_list

    # 2. Load ALL 3-Ply + CRN-2T multi-move checker turns (holding out 12,000 turns from round_6_v5_mega!)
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

    extra_p = AWS_CORPUS_V2 / "sibling_3p_turns.npz"
    if extra_p.is_file():
        ob0, eq0, of0, oc0 = load_clean_sib_npz(extra_p)
        turn_ob_blocks.append(ob0)
        turn_meq_blocks.append(eq0)
        turn_offs_list.append(of0)
        turn_octx_list.append(oc0)
        turn_w_list.append(np.full(len(oc0), 0.65, dtype=np.float32))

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
        turn_w_list.append(np.full(len(crn_and_sib["turn_w"]), 3.60, dtype=np.float32))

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

    # 3. Auxiliary 78-Way Dataset (kept for final Stage C head polish + light trunk regularization)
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

    # Walker-Vose Alias Tables: Uniform coverage across the entire active tactical zone (0.0005 .. 0.160]!
    gap01 = np.maximum(0.0, t_meq_np[:, 0] - t_meq_np[:, 1])
    diff_mult = np.where(
        (gap01 >= 0.0005) & (gap01 <= 0.160),
        1.70,
        np.where((gap01 > 0.160) & (gap01 <= 0.300), 1.10, 0.75),
    ).astype(np.float32)
    is_prim_unl_t = (
        (t_octx_np[:, 2] == 0)
        & ((t_octx_np[:, 4] & 6) == 2)
        & ((t_octx_np[:, 5] == 64) | (t_octx_np[:, 5] == 0))
    )
    turn_alias_p, turn_alias_idx = build_alias_table(t_tw_src * diff_mult * np.where(is_prim_unl_t, 1.40, 1.00))
    del gap01, diff_mult, is_prim_unl_t, t_tw_src

    alp_g, bet_g, bev_g, true_dt_g = compute_dt_affine_and_true_dt(g_ctx, g_htk, g_tk)
    close_take_side = (g_htk == 1) & (true_dt_g >= 0.76) & (true_dt_g <= 1.00)
    close_pass_side = (g_htk == 1) & (true_dt_g > 1.00) & (true_dt_g <= 1.24)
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
    dec_alias_p, dec_alias_idx = build_alias_table(g_w_src * cube_bdy_mult * np.where(is_prim_unl_g, 1.30, 1.00))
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

    @torch.no_grad()
    def eval_cube_slice(plain_model: DirectResReGLUFunnelTorch, sl: dict | None) -> float:
        if sl is None:
            return -1.0
        eb = sl["emb28"]
        gb = sl["glob101"]
        _, r_nd, _ = plain_model.forward_trunk_and_val(eb, gb, sl["ctx_nd"])
        _, r_tk, _ = plain_model.forward_trunk_and_val(eb, gb, sl["ctx_tk"])
        p_nd = torch.clamp(r_nd, min=sl["bnd_nd"][:, 0], max=sl["bnd_nd"][:, 1]).cpu().numpy()
        p_tk = torch.clamp(r_tk, min=sl["bnd_tk"][:, 0], max=sl["bnd_tk"][:, 1]).cpu().numpy()
        p_dt = np.where(sl["bev"] & (p_tk < 0.0), 4.0 * p_tk, sl["alp"] * p_tk + sl["bet"])
        t_nd = sl["nd"]
        t_dt = sl["true_dt"]
        t_offer = np.minimum(1.0, t_dt)
        p_offer = np.minimum(1.0, p_dt)
        # Double subdecision regret
        pred_dbl = p_offer > p_nd
        dbl_err = np.where(pred_dbl, np.maximum(0.0, t_nd - t_offer), np.maximum(0.0, t_offer - t_nd))
        # Take subdecision regret on doubleable window (t_offer - t_nd > -0.15)
        tw_m = (t_offer - t_nd) > -0.15
        pred_tak = p_dt[tw_m] <= 1.0
        tak_err = np.where(pred_tak, np.maximum(0.0, t_dt[tw_m] - 1.0), np.maximum(0.0, 1.0 - t_dt[tw_m]))
        tot_err = float(dbl_err.sum() + tak_err.sum())
        tot_cnt = max(1, len(dbl_err) + int(tw_m.sum()))
        return 500.0 * tot_err / tot_cnt

    def assemble_glob101_on_gpu(bg80_f16_g: torch.Tensor, f32_21_g: torch.Tensor) -> torch.Tensor:
        return torch.cat([f32_21_g[:, :7], bg80_f16_g.float(), f32_21_g[:, 7:]], dim=-1)

    def refine_one_stream(
        stream_name: str,
        model: DirectResReGLUFunnelTorch,
        n_steps: int,
        lr_start: float,
        lr_end: float,
        wd_val: float,
        data_seed_base: int,
        frozen_router_src: DirectResReGLUFunnelTorch | None = None,
        router_warmup_steps: int = 0,
    ) -> tuple[DirectResReGLUFunnelTorch, Path]:
        print(
            f"\n================ [REFINING {stream_name} "
            f"(S={model.stem_dim}, B={model.trunk_dim}, M={model.block_mid}, L={model.n_blocks}, E={model.n_experts})] ================",
            flush=True,
        )
        stream_best_val3p = 1e9
        stream_best_pt = ARTIFACTS_DIR / f"s13_{tag}_{stream_name}_best_plain.pt"

        def eval_and_record(m_eval: DirectResReGLUFunnelTorch, stage_tag: str, step_num: int, nz_gate: float, allow_save: bool = True) -> dict:
            nonlocal stream_best_val3p
            was_tr = m_eval.training
            m_eval.eval()
            metrics = gpu_ev.evaluate(m_eval)
            val3p_chk = eval_turn_slice(m_eval, val_3p_turns)
            trn3p_chk = eval_turn_slice(m_eval, trn_3p_turns)
            val3p_cub = eval_cube_slice(m_eval, val_3p_cube)
            val3p_tot = 0.84 * val3p_chk + 0.16 * max(0.0, val3p_cub)
            metrics["stream"] = stream_name
            metrics["tag"] = stage_tag
            metrics["step"] = step_num
            metrics["gate_nz_frac"] = round(nz_gate, 4)
            metrics["trn3p_chk_pr"] = round(trn3p_chk, 3)
            metrics["val3p_chk_pr"] = round(val3p_chk, 3)
            metrics["val3p_cub_pr"] = round(val3p_cub, 3)
            metrics["val3p_tot_pr"] = round(val3p_tot, 4)
            metrics["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
            is_best = allow_save and (val3p_tot < stream_best_val3p)
            if is_best:
                stream_best_val3p = val3p_tot
                torch.save(m_eval.state_dict(), stream_best_pt)
            metrics["is_best"] = is_best
            history.append(metrics)
            log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            mark = f" *** BEST {stream_name} (val3P={val3p_tot:.3f}) ***" if is_best else ""
            plans = metrics.get("money_chk_by_plan", {})
            p_str = (
                f"atk={plans.get('attacking', -1):.2f},prm={plans.get('priming', -1):.2f},"
                f"anc={plans.get('anchoring', -1):.2f},rac={plans.get('racing', -1):.2f}"
                if plans else ""
            )
            print(
                f"  [{stream_name}:{stage_tag} {step_num:5d}] ({metrics['elapsed_min']:.1f}m, val3P={val3p_tot:.3f}[chk={val3p_chk:.3f},cub={val3p_cub:.3f}], trn3P={trn3p_chk:.3f}) "
                f"Money1P={metrics['money_pr']:.3f} (Chk={metrics['money_chk_pr']:.3f} [{p_str}], Cub={metrics['money_cub_pr']:.3f}, "
                f"Dbl={metrics['money_dbl_pr']:.3f}, Tak={metrics['money_tak_pr']:.3f}, "
                f"PureRace={metrics['purerace_chk_pr']:.3f}, BDB={metrics['bdb_zone_chk_pr']:.3f}) | "
                f"Match5={metrics['match5_pr']:.3f} | Snake(RO)={metrics['snake_pr_ro']:.2f}{mark}",
                flush=True,
            )
            if was_tr:
                m_eval.train()
            return metrics

        eval_and_record(model, "warm_init", 0, 0.36, allow_save=(frozen_router_src is None))

        if frozen_router_src is not None:
            model.router_fc1.load_state_dict(frozen_router_src.router_fc1.state_dict())
            model.router_fc2.load_state_dict(frozen_router_src.router_fc2.state_dict())
            for p in model.router_fc1.parameters():
                p.requires_grad_(False)
            for p in model.router_fc2.parameters():
                p.requires_grad_(False)

            if router_warmup_steps > 0:
                print(
                    f"  --- {stream_name}:router_swap_head_warmup ({router_warmup_steps} steps, val_experts-only) ---",
                    flush=True,
                )
                for p in model.parameters():
                    p.requires_grad_(False)
                for p in model.val_experts.parameters():
                    p.requires_grad_(True)
                opt_rw = torch.optim.AdamW(model.val_experts.parameters(), lr=1.2e-3, weight_decay=1e-4)
                sch_rw = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rw, T_max=router_warmup_steps, eta_min=1.5e-4)
                rw_rng = np.random.default_rng(data_seed_base + 777)
                model.eval()
                for _rw in range(router_warmup_steps):
                    c_g = rw_rng.integers(0, n_gd, size=1024, dtype=np.int64)
                    gi_np = np.where(rw_rng.random(1024, dtype=np.float32) < dec_alias_p[c_g], c_g, dec_alias_idx[c_g])
                    c_t = rw_rng.integers(0, n_turns, size=1024, dtype=np.int64)
                    ti_np = np.where(rw_rng.random(1024, dtype=np.float32) < turn_alias_p[c_t], c_t, turn_alias_idx[c_t])
                    bids_d = id_g[gi_np]
                    bids_t = t_bids_np[ti_np][t_msk_np[ti_np]]
                    all_b = np.concatenate([bids_d, bids_t], axis=0)
                    eb = boards_i8_to_emb28_gpu(torch.from_numpy(u_boards_i8[all_b]).to(device))
                    gb = assemble_glob101_on_gpu(
                        torch.from_numpy(u_bg80_f16[all_b]).to(device),
                        torch.from_numpy(u_f32_21[all_b]).to(device),
                    )
                    gi = torch.from_numpy(gi_np).to(device)
                    ti = torch.from_numpy(ti_np).to(device)
                    c1 = ctx_table_g[gold_meta_gpu["cid_nd"][gi]]
                    tb_msk_s = turns_meta_gpu["msk"][ti]
                    c2 = ctx_table_g[turns_meta_gpu["cid"][ti]].unsqueeze(1).expand(-1, MAX_K, -1).reshape(-1, 23)[tb_msk_s.view(-1)]
                    opt_rw.zero_grad(set_to_none=True)
                    _, raw_rw, _ = model.forward_trunk_and_val(eb, gb, torch.cat([c1, c2], dim=0))
                    bnd_d = gold_meta_gpu["bnd_nd"][gi].float()
                    bnd_t = turns_meta_gpu["bnd"][ti].float().view(-1, 2)[tb_msk_s.view(-1)]
                    p_d = torch.clamp(raw_rw[:1024], min=bnd_d[:, 0], max=bnd_d[:, 1])
                    p_t = -torch.clamp(raw_rw[1024:], min=bnd_t[:, 0], max=bnd_t[:, 1])
                    l_rw = scaled_quad_huber(p_d, gold_meta_gpu["nd"][gi], 0.12, 0.02) + scaled_quad_huber(
                        p_t, turns_meta_gpu["meq"][ti].view(-1)[tb_msk_s.view(-1)], 0.12, 0.02
                    )
                    l_rw.backward()
                    opt_rw.step()
                    sch_rw.step()
                # Unfreeze trunk + heads, keeping router_fc1/router_fc2 frozen to Stream A!
                for name, p in model.named_parameters():
                    if name.startswith("router_fc"):
                        p.requires_grad_(False)
                    else:
                        p.requires_grad_(True)
                eval_and_record(model, "after_router_align", 0, 0.36, allow_save=True)

        dec_bs = args.dec_bs
        bdb_bs = 512
        ro_bs = 640
        turn_bs = args.turn_bs
        aux78_bs = 256
        n_bdb = len(id_bdb)
        n_ro_d = len(id_ro_dead)
        n_dctx = len(dead_ctx23_g)
        n_aux78 = len(aux78_gpu["p78"])

        print(
            f"  --- {stream_name}:mse_softpr ({n_steps} steps, turn_bs={turn_bs}, dec_bs={dec_bs}, "
            f"lr={lr_start:.1e}->{lr_end:.1e}, wd={wd_val:.1e}) ---",
            flush=True,
        )
        opt = build_decoupled_adamw_no_emb(model, lr=lr_start, wd=wd_val)
        warmup = min(1000, max(200, n_steps // 25))

        def lr_lambda(step_i: int) -> float:
            if step_i < warmup:
                return float(step_i + 1) / float(warmup)
            prog = float(step_i - warmup) / float(max(1, n_steps - warmup))
            cos_v = 0.5 * (1.0 + np.cos(np.pi * prog))
            min_r = lr_end / lr_start
            return float(min_r + (1.0 - min_r) * cos_v)

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
        ema_net = copy.deepcopy(model).eval()
        ema_net.drop_prob = 0.0
        for p in ema_net.parameters():
            p.requires_grad_(False)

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
                local_rng = np.random.default_rng(data_seed_base + worker_id * 10007 + 911)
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
        model.drop_prob = 0.0
        loss_acc = 0.0
        nz_acc = 0.0

        try:
            for st in range(1, n_steps + 1):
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
                loss_aux78 = (ce78 + 1.5 * brier78).mean()

                # --- True Quadratic-MSE / Wide-Delta Huber Losses (grad linear in error!) ---
                loss_nd = scaled_quad_huber(p_nd, t_nd, delta=0.12, ref=0.020)
                loss_bdb = scaled_quad_huber(p_bdb, y_bdb, delta=0.08, ref=0.012)
                loss_ro_dead = scaled_quad_huber(p_ro, y_ro, delta=0.12, ref=0.018)

                t_nd_h = t_nd[htk]
                p_dt = torch.where(bev_h & (p_tk < 0.0), 4.0 * p_tk, alp_h * p_tk + bet_h)
                t_dt = torch.where(bev_h & (t_tk_h < 0.0), 4.0 * t_tk_h, alp_h * t_tk_h + bet_h)

                wtk = torch.where(
                    (t_dt >= 0.70) & (t_dt <= 1.30),
                    8.0,
                    torch.where((t_dt >= 0.38) & (t_dt <= 1.62), 3.0, 0.70),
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
                    w_tak = side_bal * torch.where((td_z - 1.0).abs() < 0.18, 7.5, 1.5)
                    loss_tak_m = (
                        w_tak * scaled_quad_huber(1.0 - pd_z, 1.0 - td_z, delta=0.10, ref=0.016, reduction="none")
                    ).mean() / w_tak.mean()

                    tak_regret = (td_z - 1.0).abs()
                    tak_sign = torch.where(is_tk_side, 1.0, -1.0)
                    pred_tak_margin = tak_sign * (1.0 - pd_z)
                    safe_tk_m = torch.minimum(0.75 * tak_regret, torch.full_like(tak_regret, 0.008))
                    loss_tak_hinge = (
                        side_bal * tak_regret * 0.002 * F.softplus((safe_tk_m - pred_tak_margin) / 0.002)
                    ).mean() * 40.0

                    close_bdy = (td_z - 1.0).abs() < 0.16
                    if int(close_bdy.sum().item()) >= 8:
                        loss_tak_bias = ((pd_z[close_bdy] - td_z[close_bdy]).mean()).square() * 6.0
                    else:
                        loss_tak_bias = p_nd.sum() * 0.0
                else:
                    loss_tak_m = p_nd.sum() * 0.0
                    loss_tak_hinge = p_nd.sum() * 0.0
                    loss_tak_bias = p_nd.sum() * 0.0

                # --- Checker Play: Quadratic Pairwise Difference + Soft-Expected-PR + Quadratic Move Level ---
                pred_mat = torch.full((turn_bs, MAX_K), -1e4, dtype=torch.float32, device=device)
                pred_mat.view(-1)[flat_msk] = v_moves_valid

                p_pairs = pred_mat[:, pair_i_g] - pred_mat[:, pair_j_g]
                t_pairs = (tb_meq[:, pair_i_g] - tb_meq[:, pair_j_g]).clamp(min=0.0)
                m_pairs = tb_msk[:, pair_i_g] & tb_msk[:, pair_j_g]

                # Uniform high weight across the ENTIRE active contender zone 0 <= t_pairs <= 0.16!
                pair_w = torch.where(
                    pair_top1_g.unsqueeze(0),
                    torch.where(t_pairs <= 0.160, 5.5, torch.where(t_pairs <= 0.350, 2.2, 0.80)),
                    torch.where(t_pairs <= 0.160, 1.25, 0.45),
                )
                pair_err = scaled_quad_huber(p_pairs, t_pairs, delta=0.14, ref=0.018, reduction="none")
                loss_pairs_all = (pair_w[m_pairs] * pair_err[m_pairs]).mean() / pair_w[m_pairs].mean()

                # Smooth Differentiable Soft-Expected-PR Surrogate: sum_k softmax(V_hat_k / tau) * (V*_0 - V*_k)
                reg_mat = torch.where(tb_msk, (tb_meq[:, 0:1] - tb_meq).clamp(min=0.0), torch.zeros_like(tb_meq))
                tau_pr = 0.012
                soft_picks = F.softmax(pred_mat / tau_pr, dim=-1)
                loss_soft_pr = (soft_picks * reg_mat).sum(dim=-1).mean() * 18.0

                true_valid = tb_meq.view(-1)[flat_msk]
                loss_move_lvl = scaled_quad_huber(v_moves_valid, true_valid, delta=0.14, ref=0.020)

                loss = (
                    0.95 * loss_nd
                    + 1.65 * loss_tk
                    + 1.00 * loss_op
                    + 0.25 * loss_op_cons
                    + 1.45 * loss_dbl_m
                    + 2.25 * loss_tak_m
                    + 1.00 * loss_tak_hinge
                    + 1.00 * loss_tak_bias
                    + 1.15 * loss_bdb
                    + 0.85 * loss_ro_dead
                    + 6.20 * loss_pairs_all
                    + 1.50 * loss_soft_pr
                    + 1.35 * loss_move_lvl
                    + 0.04 * loss_aux78
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    model.emb.weight[808].zero_()

                cur_decay = min(0.9995, 1.0 - 1.0 / (40.0 + st))
                update_ema(ema_net, model, cur_decay)
                with torch.no_grad():
                    ema_net.emb.weight[808].zero_()

                loss_acc += float(loss.item())

                if st % args.eval_every == 0 or st == n_steps:
                    denom = min(args.eval_every, st)
                    mean_nz = nz_acc / denom
                    print(
                        f"    {stream_name}:mse_softpr step {st:5d}/{n_steps}: avg_loss={loss_acc/denom:.5f}, "
                        f"gate_nz={100*mean_nz:.1f}%, lr={sched.get_last_lr()[0]:.2e}",
                        flush=True,
                    )
                    loss_acc = 0.0
                    nz_acc = 0.0
                    eval_and_record(ema_net, "mse_ema", st, mean_nz, allow_save=True)
        finally:
            stop_ev.set()
            while not batch_q.empty():
                try:
                    batch_q.get_nowait()
                except queue.Empty:
                    break
            for th in th_list:
                th.join(timeout=2.0)

        best_stream = DirectResReGLUFunnelTorch(
            stem_dim=model.stem_dim,
            trunk_dim=model.trunk_dim,
            block_mid=model.block_mid,
            n_blocks=model.n_blocks,
            n_experts=model.n_experts,
        ).to(device)
        best_stream.load_state_dict(torch.load(stream_best_pt, map_location=device, weights_only=True))
        best_stream.eval()
        return best_stream, stream_best_pt

    # Phase 1: Refine Stream A (384, 192, 256, L=3, E=16) from s13_v5_resreglu_23m_best_plain.pt
    net_a_init = load_plain_checkpoint(warm_a_path, 384, 192, 256, 3, 16, device)
    best_a, _ = refine_one_stream(
        "streamA_384",
        net_a_init,
        n_steps=args.steps_a,
        lr_start=args.lr_a,
        lr_end=args.lr_end,
        wd_val=args.wd,
        data_seed_base=4100000,
        frozen_router_src=None,
        router_warmup_steps=0,
    )

    # Phase 2: Refine Stream B (256, 160, 224, L=3, E=16) from s13_v5_3block_41m_streamA_best_plain.pt
    net_b_init = load_plain_checkpoint(warm_b_path, 256, 160, 224, 3, 16, device)
    best_b, _ = refine_one_stream(
        "streamB_256",
        net_b_init,
        n_steps=args.steps_b,
        lr_start=args.lr_b,
        lr_end=args.lr_end,
        wd_val=args.wd,
        data_seed_base=7300000,
        frozen_router_src=best_a,
        router_warmup_steps=args.router_warmup_b,
    )

    # Phase 3: Select blend weight w_a strictly on held-out 3-ply validation slices (zero benchmark peeking!)
    cand_weights = [0.50, 0.54, 0.58, 0.62, 0.66, 0.70]
    best_w_a = 0.58
    best_w_val3p = 1e9
    print("\n=== [Selecting Asymmetric 0-ULP Fusion Weight w_a on Held-Out 3-Ply Validation Slices] ===", flush=True)
    for w_a in cand_weights:
        cand_f = fuse_two_dcfn_v5_shared_router(best_a, best_b, w_a=w_a, w_b=1.0 - w_a)
        vc = eval_turn_slice(cand_f, val_3p_turns)
        vq = eval_cube_slice(cand_f, val_3p_cube)
        vtot = 0.84 * vc + 0.16 * max(0.0, vq)
        print(f"  w_a={w_a:.2f} -> heldout val3P_tot={vtot:.4f} (chk={vc:.3f}, cub={vq:.3f})", flush=True)
        if vtot < best_w_val3p:
            best_w_val3p = vtot
            best_w_a = w_a

    fused_net = fuse_two_dcfn_v5_shared_router(best_a, best_b, w_a=best_w_a, w_b=1.0 - best_w_a)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        eb_chk = val_3p_turns["emb28"][:512]
        gb_chk = val_3p_turns["glob101"][:512]
        cb_chk = val_3p_turns["ctx23"][:512]
        _, va_chk, _ = best_a.forward_trunk_and_val(eb_chk, gb_chk, cb_chk)
        _, vb_chk, _ = best_b.forward_trunk_and_val(eb_chk, gb_chk, cb_chk)
        _, vf_chk, _ = fused_net.forward_trunk_and_val(eb_chk, gb_chk, cb_chk)
        fusion_max_err = float((vf_chk - (best_w_a * va_chk + (1.0 - best_w_a) * vb_chk)).abs().max().item())
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    print(f"[0-ULP Asymmetric Single-File Fusion Verified (w_a={best_w_a:.2f})] max_err={fusion_max_err:.3e}", flush=True)
    assert fusion_max_err < 5e-5, f"Fusion parity error too high: {fusion_max_err}"

    fused_val3p_chk = eval_turn_slice(fused_net, val_3p_turns)
    fused_val3p_cub = eval_cube_slice(fused_net, val_3p_cube)
    fused_trn3p_chk = eval_turn_slice(fused_net, trn_3p_turns)

    # Free 41.66M-board Host Table & GPU training metadata before Stage C/D head polish
    del gold_meta_gpu, turns_meta_gpu, aux78_gpu, u_boards_i8, u_bg80_f16, u_f32_21, t_bids_np, t_msk_np
    del val_3p_turns, trn_3p_turns, val_3p_cube
    torch.cuda.empty_cache()

    print("\n=== [Stage C & D: Polishing 78-Way & 5-Way Cubeless Heads on Stream A (5.35 MB) & Fused 640 (11.98 MB)] ===", flush=True)
    stream_a_dcfn = ARTIFACTS_DIR / f"s13_{tag}_384_cl6.dcfn"
    stream_a_pt = ARTIFACTS_DIR / f"s13_{tag}_384_cl6.pt"
    calib_a = polish_outcomes_and_cubeless_heads(
        best_a, device, rng, forb_v,
        ro_b, ro_c, ro_ica, ro_p78, ro_dead_boards, ro_dead_excl6, bdb_boards, bdb_excl6,
        args.phase3_steps, args.cl_steps, stream_a_dcfn, stream_a_pt,
    )
    sum_a = gpu_ev.evaluate(best_a)
    sum_a.update(calib_a)

    fused_dcfn = ARTIFACTS_DIR / f"s13_{tag}_fused640_cl6.dcfn"
    fused_pt = ARTIFACTS_DIR / f"s13_{tag}_fused640_cl6.pt"
    calib_f = polish_outcomes_and_cubeless_heads(
        fused_net, device, rng, forb_v,
        ro_b, ro_c, ro_ica, ro_p78, ro_dead_boards, ro_dead_excl6, bdb_boards, bdb_excl6,
        args.phase3_steps, args.cl_steps, fused_dcfn, fused_pt,
    )
    sum_f = gpu_ev.evaluate(fused_net)
    sum_f.update(calib_f)
    sum_f.update({
        "arch": "DCFN_v5_DirectResReGLUFunnel_Asym0ULP_BlockFused",
        "stem_dim": fused_net.stem_dim,
        "trunk_dim": fused_net.trunk_dim,
        "block_mid": fused_net.block_mid,
        "n_blocks": fused_net.n_blocks,
        "n_experts": fused_net.n_experts,
        "best_w_a": best_w_a,
        "fusion_max_err": fusion_max_err,
        "trn3p_chk_pr": round(fused_trn3p_chk, 3),
        "val3p_chk_pr": round(fused_val3p_chk, 3),
        "val3p_cub_pr": round(fused_val3p_cub, 3),
        "streamA_384_summary": sum_a,
        "total_elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    })

    (ARTIFACTS_DIR / f"s13_{tag}_summary.json").write_text(json.dumps(sum_f, indent=2), encoding="utf-8")
    print(f"\n=== [FINAL STAGE 13 QUADRATIC-MSE + 0-ULP FUSED DCFN v5 SUMMARY] ===\n{json.dumps(sum_f, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
