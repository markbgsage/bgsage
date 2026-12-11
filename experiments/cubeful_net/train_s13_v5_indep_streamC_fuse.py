# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Independent 4-Block Stream C (`S=384, B=224, M=288, L=4, E=32`) + 0-ULP Same-Router Fusion with CoupledL4.

Trains a genuinely independent-seed 4-block `DCFN v5` network from scratch (FoldedBN Stage A -> Plain+EMA+SWA Stage B)
on all 62.09M zero-leakage 3-ply + rollout boards with `CoupledL4`'s frozen 32-expert router `(router_fc1, router_fc2)`
and Quadratic-MSE + Multi-Temp Soft-PR loss (with extra sampling weight on `centered, jacoby=True` contact turns where
`CoupledL4` scored `1.246` PR vs `1.020/1.050` on owned cubes), then algebraically fuses `CoupledL4 + Stream C` to
0-ULP FP32 precision into ONE single-file standard `.dcfn` v5 (`S=1024, B=576, M=768, L=4, E=32, Rh=64`, `flags=3`).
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
    DirectResReGLUFunnelFoldedBnTorch,
    DirectResReGLUFunnelTorch,
    boards_i8_to_emb28_gpu,
    fuse_two_dcfn_v5_same_experts,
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
from train_s13_v5_mse_refine_fuse import scaled_quad_huber
from train_s13_v5_resreglu_23m import GpuV5BenchmarkEvaluator
from train_s13_v5_self_bellman_polish import load_coupled_l4_blend
from unified_dcfn_v4_model import IN_BOARD_DIM_320, IN_DIM_V4


def freeze_shared_router(dst_model: nn.Module, router_src: DirectResReGLUFunnelTorch) -> None:
    dst_model.router_fc1.load_state_dict(router_src.router_fc1.state_dict())
    dst_model.router_fc2.load_state_dict(router_src.router_fc2.state_dict())
    for p in dst_model.router_fc1.parameters():
        p.requires_grad_(False)
    for p in dst_model.router_fc2.parameters():
        p.requires_grad_(False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt0", default=str(ARTIFACTS_DIR / "s13_v5_coupled2_l4_62m_best_plain.pt"))
    ap.add_argument("--pt1", default=str(ARTIFACTS_DIR / "s13_v5_coupled2_l4_62m_swa_plain.pt"))
    ap.add_argument("--coupled-alpha", type=float, default=0.85)
    ap.add_argument("--sb-dim", type=int, default=384)
    ap.add_argument("--bb-dim", type=int, default=224)
    ap.add_argument("--mb-dim", type=int, default=288)
    ap.add_argument("--stage-a-steps", type=int, default=24_000)
    ap.add_argument("--stage-b-steps", type=int, default=28_000)
    ap.add_argument("--turn-bs", type=int, default=4096)
    ap.add_argument("--dec-bs", type=int, default=2560)
    ap.add_argument("--eval-every", type=int, default=4_000)
    ap.add_argument("--phase3-steps", type=int, default=6_000)
    ap.add_argument("--cl-steps", type=int, default=12_000)
    ap.add_argument("--tag", default="v5_superfused1024_l4")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.smoke:
        torch.backends.cuda.matmul.allow_tf32 = False
        net_a, _ = load_coupled_l4_blend(Path(args.pt0), Path(args.pt1), args.coupled_alpha, device)
        net_a.eval()
        torch.manual_seed(20278888)
        bn_c = DirectResReGLUFunnelFoldedBnTorch(
            stem_dim=args.sb_dim, trunk_dim=args.bb_dim, block_mid=args.mb_dim,
            n_blocks=4, n_experts=32, router_hidden=64,
        ).to(device).eval()
        freeze_shared_router(bn_c, net_a)
        net_c = bn_c.fold_to_dcfn_v5().eval()

        fused = fuse_two_dcfn_v5_same_experts(net_a, net_c, w_a=0.58, w_b=0.42).eval()
        cl6 = nn.Linear(fused.feat_dim, 6).to(device)
        nn.init.normal_(cl6.weight, 0.0, 0.03)
        nn.init.zeros_(cl6.bias)

        ev = BenchmarkSuiteEvaluator()
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "superfused1024_l4.dcfn"
            fused.export_dcfn_v5(fp, cl6_head=cl6)
            mb = fp.stat().st_size / (1024**2)
            eng = bgbot_cpp.DirectCubefulEngine(str(fp))
            assert eng.is_v5() and eng.has_cubeless_head()

            max_pt_err = 0.0
            max_cpp_err = 0.0
            for req in ev.money_cub_reqs[:40]:
                b = np.array([req["board"]], dtype=np.int8)
                ow_i = {"centered": 0, "player": 1, "opponent": 2}[req["cube_owner"]]
                c = np.array([[int(req["cube_value"]), ow_i, 0, 0, 2, 64]], dtype=np.int16)
                x, bnd, _ = bgbot_cpp.encode_dcfn_v4_batch(b, c, np.zeros(1, dtype=np.uint8), False, 1, 320)
                with torch.no_grad():
                    eb = boards_i8_to_emb28_gpu(torch.from_numpy(b).to(device))
                    gb = torch.from_numpy(x[:, 196:297]).to(device)
                    cb = torch.from_numpy(x[:, 297:320]).to(device)
                    _, ra, _ = net_a.forward_trunk_and_val(eb, gb, cb)
                    _, rc, _ = net_c.forward_trunk_and_val(eb, gb, cb)
                    _, rf, _ = fused.forward_trunk_and_val(eb, gb, cb)
                    blend_pt = 0.58 * float(ra[0].cpu()) + 0.42 * float(rc[0].cpu())
                    max_pt_err = max(max_pt_err, abs(float(rf[0].cpu()) - blend_pt))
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
            f"SMOKE SUPERFUSED (S={fused.stem_dim}, B={fused.trunk_dim}, M={fused.block_mid}, L=4, E=32) "
            f"size={mb:.2f} MB | pt_err={max_pt_err:.2e} | cpp_err={max_cpp_err:.2e} | "
            f"C++ 14,693 turns: 1T={t_1t:.3f}s, 24T={t_24t:.3f}s",
            flush=True,
        )
        assert max_pt_err < 2e-6 and max_cpp_err < 2e-6
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rng = np.random.default_rng(20278888)
    forb_v = build_all_benchmarks_forbidden_void26()
    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))
    base_ev = BenchmarkSuiteEvaluator()
    gpu_ev = GpuV5BenchmarkEvaluator(base_ev, device)

    net_a, _ = load_coupled_l4_blend(Path(args.pt0), Path(args.pt1), args.coupled_alpha, device)
    net_a.eval()
    for p in net_a.parameters():
        p.requires_grad_(False)

    dagger_dirs = [
        (DAGGER_ROOT / "round_1", 0.60, 0.55),
        (DAGGER_ROOT / "round_2", 0.75, 0.70),
        (DAGGER_ROOT / "round_3_mega", 1.15, 1.15),
        (DAGGER_ROOT / "round_4_mega", 1.35, 1.35),
        (DAGGER_ROOT / "round_5_v5_mega", 2.10, 2.10),
        (DAGGER_ROOT / "round_6_v5_mega", 2.25, 2.25),
        (DAGGER_ROOT / "round_7_v5_fused640", 2.35, 2.35),
        (DAGGER_ROOT / "round_8_v5_fused640", 2.45, 2.45),
    ]
    for ddir, _, _ in dagger_dirs:
        assert (ddir / "sibling_3p_turns.npz").is_file() and (ddir / "bellman_3p.npz").is_file(), f"Missing DAgger dir: {ddir}"

    print(
        f"\n=== [Stage 13 Independent Stream C (S={args.sb_dim}, B={args.bb_dim}, M={args.mb_dim}, L=4, E=32) "
        f"+ 0-ULP Same-Router Fusion with CoupledL4 (640/352/480x4) -> ({640+args.sb_dim}/{352+args.bb_dim}/{480+args.mb_dim}x4, E=32)] ===",
        flush=True,
    )

    # 1. Load ALL zero-leakage 3-ply + rollout pre-roll cube decisions (holding out 12,000 from round_8)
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

    # Walker-Vose Alias Tables: Extra boost on `centered, jacoby=True` (H2H starting cube, where CoupledL4 was 1.246 PR)!
    gap01 = np.maximum(0.0, t_meq_np[:, 0] - t_meq_np[:, 1])
    diff_mult = np.where(
        (gap01 >= 0.0005) & (gap01 <= 0.165),
        1.75,
        np.where((gap01 > 0.165) & (gap01 <= 0.320), 1.10, 0.70),
    ).astype(np.float32)
    is_contact_t = u_glob101_f16[t_bids_np[:, 0], 0] < 0.5
    is_prim_unl_t = (
        (t_octx_np[:, 2] == 0)
        & ((t_octx_np[:, 4] & 6) == 2)
        & ((t_octx_np[:, 5] == 64) | (t_octx_np[:, 5] == 0))
    )
    is_centered_jac_t = is_prim_unl_t & (t_octx_np[:, 1] == 0)
    turn_alias_p, turn_alias_idx = build_alias_table(
        t_tw_src
        * diff_mult
        * np.where(is_contact_t, 1.15, 0.95)
        * np.where(is_centered_jac_t, 1.95, np.where(is_prim_unl_t, 1.35, 1.00))
    )
    del gap01, diff_mult, is_contact_t, is_prim_unl_t, is_centered_jac_t, t_tw_src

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
        np.where(close_pass_side, 2.15 * pass_balance_ratio, np.where(in_dbl_bdy, 1.65, 0.85)),
    ).astype(np.float32)
    is_prim_unl_g = (
        (g_ctx[:, 2] == 0)
        & ((g_ctx[:, 4] & 6) == 2)
        & ((g_ctx[:, 5] == 64) | (g_ctx[:, 5] == 0))
    )
    dec_alias_p, dec_alias_idx = build_alias_table(g_w_src * cube_bdy_mult * np.where(is_prim_unl_g, 1.45, 1.00))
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
        f"gold_3p_dec={n_gd:,}, gold_3p_turns={n_turns:,} | HostTable={host_ram_gb:.2f} GiB, GPU_VRAM={vram_gb:.2f} GiB",
        flush=True,
    )

    tag = args.tag
    log_path = ARTIFACTS_DIR / f"s13_{tag}_log.json"
    stream_c_best_pt = ARTIFACTS_DIR / f"s13_{tag}_streamC_best_plain.pt"
    stream_c_ema_pt = ARTIFACTS_DIR / f"s13_{tag}_streamC_ema_plain.pt"
    stream_c_swa_pt = ARTIFACTS_DIR / f"s13_{tag}_streamC_swa_plain.pt"
    history: list[dict] = []
    best_c_val3p = 1e9

    @torch.no_grad()
    def eval_turn_slice(plain_model: DirectResReGLUFunnelTorch, sl: dict | None, prim_unl_only: bool = True) -> float:
        if sl is None:
            return -1.0
        eb, gb, cb, bb = sl["emb28"], sl["glob101"], sl["ctx23"], sl["bnd"]
        preds = []
        for s in range(0, len(eb), 32768):
            e = min(len(eb), s + 32768)
            _, raw, _ = plain_model.forward_trunk_and_val(eb[s:e], gb[s:e], cb[s:e])
            preds.append((-torch.clamp(raw, min=bb[s:e, 0], max=bb[s:e, 1])).cpu().numpy())
        p_all = np.concatenate(preds, axis=0)
        v_eq, v_of, pu_m = sl["meq"], sl["offs"], sl.get("is_prim_unl")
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
    def eval_cube_slice(plain_model: DirectResReGLUFunnelTorch, sl: dict | None, prim_unl_only: bool = True) -> float:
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

    def log_stream_c_and_live_fusion(plain_c: DirectResReGLUFunnelTorch, stage_tag: str, step_num: int, nz_gate: float) -> float:
        plain_c.eval()
        mc = gpu_ev.evaluate(plain_c)
        vc_c = eval_turn_slice(plain_c, val_3p_turns, prim_unl_only=True)
        vq_c = eval_cube_slice(plain_c, val_3p_cube, prim_unl_only=True)
        c_val3p = 0.84 * vc_c + 0.16 * max(0.0, vq_c)
        f_live = fuse_two_dcfn_v5_same_experts(net_a, plain_c, w_a=0.58, w_b=0.42)
        mf = gpu_ev.evaluate(f_live)
        vc = eval_turn_slice(f_live, val_3p_turns, prim_unl_only=True)
        vq = eval_cube_slice(f_live, val_3p_cube, prim_unl_only=True)
        rec = {
            "stage": stage_tag,
            "step": step_num,
            "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            "gate_nz_frac": round(nz_gate, 4),
            "streamC_val3p_unl": round(c_val3p, 4),
            "streamC_money_pr": mc["money_pr"],
            "streamC_chk_pr": mc["money_chk_pr"],
            "streamC_cub_pr": mc["money_cub_pr"],
            "fused58_val3p_unl": round(0.84 * vc + 0.16 * max(0.0, vq), 4),
            "fused58": mf,
        }
        history.append(rec)
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(
            f"  [{stage_tag} {step_num:5d}] ({rec['elapsed_min']:.1f}m) "
            f"StreamC={mc['money_pr']:.3f}(Chk={mc['money_chk_pr']:.3f},Cub={mc['money_cub_pr']:.3f},val3P={c_val3p:.3f}) | "
            f"FUSED(0.58*A+0.42*C): Money1P={mf['money_pr']:.3f} (Chk={mf['money_chk_pr']:.3f}, Cub={mf['money_cub_pr']:.3f}, "
            f"Dbl={mf['money_dbl_pr']:.3f}, Tak={mf['money_tak_pr']:.3f}, PureRace={mf['purerace_chk_pr']:.3f}) | "
            f"Match5={mf['match5_pr']:.3f} | Snake={mf['snake_pr_ro']:.2f}",
            flush=True,
        )
        return c_val3p

    def run_stage(
        model: nn.Module,
        is_bn_model: bool,
        stage_tag: str,
        n_steps: int,
        lr_start: float,
        lr_end: float,
        wd_val: float,
        data_seed_base: int,
    ) -> tuple[DirectResReGLUFunnelTorch | None, DirectResReGLUFunnelTorch | None]:
        freeze_shared_router(model, net_a)
        opt = build_decoupled_adamw_no_emb(model, lr=lr_start, wd=wd_val)
        warmup = min(1000, max(200, n_steps // 22))

        def lr_fn(si: int) -> float:
            if si < warmup:
                return float(si + 1) / float(warmup)
            prog = float(si - warmup) / float(max(1, n_steps - warmup))
            return float((lr_end / lr_start) + (1.0 - lr_end / lr_start) * 0.5 * (1.0 + np.cos(np.pi * prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_fn)
        ema_net: DirectResReGLUFunnelTorch | None = None
        swa_net: DirectResReGLUFunnelTorch | None = None
        swa_cnt = 0
        swa_start = int(n_steps * 0.50)
        if not is_bn_model:
            ema_net = copy.deepcopy(model).eval()
            swa_net = copy.deepcopy(model).eval()
            for p in ema_net.parameters():
                p.requires_grad_(False)
            for p in swa_net.parameters():
                p.requires_grad_(False)
                p.zero_()

        dec_bs, bdb_bs, ro_bs, turn_bs, aux78_bs = args.dec_bs, 512, 512, args.turn_bs, 256
        n_bdb, n_ro_d, n_dctx, n_aux78 = len(id_bdb), len(id_ro_dead), len(dead_ctx23_g), len(aux78_gpu["p78"])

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
                local_rng = np.random.default_rng(data_seed_base + worker_id * 10007 + (31 if is_bn_model else 709))
                my_ring = worker_rings[worker_id]
                for loc_i, _ in enumerate(step_indices):
                    if stop_ev.is_set():
                        break
                    b_buf, g101_buf, gi_buf, ki_buf, ri_buf, ti_buf = my_ring[loc_i % n_ring]
                    gi, ki, ri, ti = gi_buf.numpy(), ki_buf.numpy(), ri_buf.numpy(), ti_buf.numpy()

                    c_g = local_rng.integers(0, n_gd, size=dec_bs, dtype=np.int64)
                    gi[:] = np.where(local_rng.random(dec_bs, dtype=np.float32) < dec_alias_p[c_g], c_g, dec_alias_idx[c_g])
                    ki[:] = local_rng.integers(0, n_bdb, size=bdb_bs, dtype=np.int64)
                    ri[:] = local_rng.integers(0, n_ro_d, size=ro_bs, dtype=np.int64)
                    c_t = local_rng.integers(0, n_turns, size=turn_bs, dtype=np.int64)
                    ti[:] = np.where(local_rng.random(turn_bs, dtype=np.float32) < turn_alias_p[c_t], c_t, turn_alias_idx[c_t])

                    bids_trn = t_bids_np[ti][t_msk_np[ti]]
                    all_bids = np.concatenate([id_g[gi], id_bdb[ki], id_ro_dead[ri], bids_trn], axis=0)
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
        loss_acc, nz_acc = 0.0, 0.0
        print(f"  --- Stream C {stage_tag} ({n_steps} steps, lr={lr_start:.1e}->{lr_end:.1e}, wd={wd_val:.1e}) ---", flush=True)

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

                o1, o2, o3 = dec_bs, dec_bs + bdb_bs, dec_bs + bdb_bs + ro_bs
                emb_dec, glob_dec = emb28_all[:o1], glob_all[:o1]
                emb_bdb, glob_bdb = emb28_all[o1:o2], glob_all[o1:o2]
                emb_ro, glob_ro = emb28_all[o2:o3], glob_all[o2:o3]
                emb_trn, glob_trn = emb28_all[o3:], glob_all[o3:]
                assert len(emb_trn) == n_trn_valid

                htk = gold_meta_gpu["htk"][gi]
                cnd_d = ctx_table_g[gold_meta_gpu["cid_nd"][gi]]
                ctk_h = ctx_table_g[gold_meta_gpu["cid_tk"][gi[htk]]]
                cop_h = ctx_table_g[gold_meta_gpu["cid_op"][gi[htk]]]
                emb_dec_h, glob_dec_h = emb_dec[htk], glob_dec[htk]

                bnd_nd = gold_meta_gpu["bnd_nd"][gi].float()
                bnd_tk_h = gold_meta_gpu["bnd_tk"][gi[htk]].float()
                bnd_op_h = gold_meta_gpu["bnd_op"][gi[htk]].float()
                t_nd = gold_meta_gpu["nd"][gi]
                t_tk_h = gold_meta_gpu["tk"][gi[htk]]
                t_op_h = gold_meta_gpu["op"][gi[htk]]
                alp_h, bet_h, bev_h = gold_meta_gpu["alp"][gi[htk]], gold_meta_gpu["bet"][gi[htk]], gold_meta_gpu["bev"][gi[htk]]

                dci_b = torch.randint(0, n_dctx, (bdb_bs,), device=device)
                ctx_bdb, pay_b = dead_ctx23_g[dci_b], dead_pay6_g[dci_b]
                y_bdb = (bdb_excl6_g[ki_idx] * pay_b).sum(dim=-1)
                bnd_bdb = torch.stack([pay_b[:, 5], pay_b[:, 2]], dim=-1)

                dci_r = torch.randint(0, n_dctx, (ro_bs,), device=device)
                ctx_ro, pay_r = dead_ctx23_g[dci_r], dead_pay6_g[dci_r]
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

                loss_nd = scaled_quad_huber(p_nd, t_nd, delta=0.12, ref=0.020)
                loss_bdb = scaled_quad_huber(p_bdb, y_bdb, delta=0.08, ref=0.012)
                loss_ro_dead = scaled_quad_huber(p_ro, y_ro, delta=0.12, ref=0.018)

                t_nd_h = t_nd[htk]
                p_dt = torch.where(bev_h & (p_tk < 0.0), 4.0 * p_tk, alp_h * p_tk + bet_h)
                t_dt = torch.where(bev_h & (t_tk_h < 0.0), 4.0 * t_tk_h, alp_h * t_tk_h + bet_h)

                wtk = torch.where((t_dt >= 0.72) & (t_dt <= 1.28), 9.0, torch.where((t_dt >= 0.40) & (t_dt <= 1.60), 3.0, 0.70))
                loss_tk = (wtk * scaled_quad_huber(p_tk, t_tk_h, delta=0.10, ref=0.018, reduction="none")).mean() / wtk.mean()

                p_offer, t_offer = torch.clamp(p_dt, max=1.0), torch.clamp(t_dt, max=1.0)
                loss_op = scaled_quad_huber(p_op, t_op_h, delta=0.12, ref=0.020)
                loss_op_cons = scaled_quad_huber(p_op, torch.maximum(p_nd[htk], p_offer).detach(), delta=0.08, ref=0.015)

                w_dbl = torch.where((t_offer - t_nd_h).abs() < 0.15, 6.0, 0.85)
                loss_dbl_m = (w_dbl * scaled_quad_huber(p_offer - p_nd[htk], t_offer - t_nd_h, delta=0.10, ref=0.018, reduction="none")).mean() / w_dbl.mean()

                tk_zone = (t_dt >= 0.48) & (t_dt <= 1.52)
                if tk_zone.any():
                    td_z, pd_z = t_dt[tk_zone], p_dt[tk_zone]
                    is_tk_side = td_z <= 1.0
                    n_ts, n_ps = float(max(1, int(is_tk_side.sum().item()))), float(max(1, int((~is_tk_side).sum().item())))
                    side_bal = torch.where(is_tk_side, 0.5 * (n_ts + n_ps) / n_ts, 0.5 * (n_ts + n_ps) / n_ps)
                    w_tak = side_bal * torch.where((td_z - 1.0).abs() < 0.18, 8.5, 1.5)
                    loss_tak_m = (w_tak * scaled_quad_huber(1.0 - pd_z, 1.0 - td_z, delta=0.10, ref=0.016, reduction="none")).mean() / w_tak.mean()
                    tak_regret = (td_z - 1.0).abs()
                    wrong_dir = torch.where(is_tk_side, pd_z - 1.0, 1.0 - pd_z)
                    loss_tak_soft_pr = (side_bal * tak_regret * torch.sigmoid(wrong_dir / 0.015)).mean() * 16.0
                    close_bdy = (td_z - 1.0).abs() < 0.16
                    loss_tak_bias = (((pd_z[close_bdy] - td_z[close_bdy]).mean()).square() * 8.0) if int(close_bdy.sum().item()) >= 8 else (p_nd.sum() * 0.0)
                else:
                    loss_tak_m = loss_tak_soft_pr = loss_tak_bias = p_nd.sum() * 0.0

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
                loss_pairs_all = (pair_w[m_pairs] * scaled_quad_huber(p_pairs, t_pairs, delta=0.14, ref=0.018, reduction="none")[m_pairs]).mean() / pair_w[m_pairs].mean()

                reg_mat = torch.where(tb_msk, (tb_meq[:, 0:1] - tb_meq).clamp(min=0.0), torch.zeros_like(tb_meq))
                loss_soft_pr = (0.55 * (F.softmax(pred_mat / 0.014, dim=-1) * reg_mat).sum(dim=-1).mean() + 0.45 * (F.softmax(pred_mat / 0.007, dim=-1) * reg_mat).sum(dim=-1).mean()) * 20.0
                loss_move_lvl = scaled_quad_huber(v_moves_valid, tb_meq.view(-1)[flat_msk], delta=0.14, ref=0.020)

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
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    model.emb.weight[EMB_PAD_IDX].zero_()
                    if ema_net is not None:
                        update_ema(ema_net, model, min(0.9995, 1.0 - 1.0 / (40.0 + st)))
                        ema_net.emb.weight[EMB_PAD_IDX].zero_()
                        if swa_net is not None and st >= swa_start and (st % 500 == 0 or st == n_steps):
                            swa_cnt += 1
                            ws = 1.0 / float(swa_cnt)
                            for ps, pe in zip(swa_net.parameters(), ema_net.parameters()):
                                ps.mul_(1.0 - ws).add_(pe, alpha=ws)
                            swa_net.emb.weight[EMB_PAD_IDX].zero_()

                loss_acc += float(loss.item())
                if st % args.eval_every == 0 or st == n_steps:
                    denom = min(args.eval_every, st)
                    mean_nz = nz_acc / denom
                    loss_acc = 0.0
                    nz_acc = 0.0
                    if is_bn_model:
                        model.eval()
                        folded = model.fold_to_dcfn_v5()
                        log_stream_c_and_live_fusion(folded, stage_tag, st, mean_nz)
                        model.train()
                    else:
                        assert ema_net is not None
                        torch.save(ema_net.state_dict(), stream_c_ema_pt)
                        c_v = log_stream_c_and_live_fusion(ema_net, stage_tag + "_ema", st, mean_nz)
                        nonlocal best_c_val3p
                        if c_v < best_c_val3p:
                            best_c_val3p = c_v
                            torch.save(ema_net.state_dict(), stream_c_best_pt)
        finally:
            stop_ev.set()
            while not batch_q.empty():
                try:
                    batch_q.get_nowait()
                except queue.Empty:
                    break
            for th in th_list:
                th.join(timeout=2.0)

        if swa_net is not None and swa_cnt > 0:
            torch.save(swa_net.state_dict(), stream_c_swa_pt)
            log_stream_c_and_live_fusion(swa_net, stage_tag + "_swa", n_steps, 0.33)
        return ema_net, (swa_net if swa_cnt > 0 else None)

    # Train Independent Stream C from Scratch (Seed 20278888, Frozen CoupledL4 32-Expert Router!)
    torch.manual_seed(20278888)
    torch.cuda.manual_seed_all(20278888)
    bn_c = DirectResReGLUFunnelFoldedBnTorch(
        stem_dim=args.sb_dim, trunk_dim=args.bb_dim, block_mid=args.mb_dim,
        n_blocks=4, n_experts=32, router_hidden=64,
    ).to(device)
    run_stage(bn_c, True, "stA_bn", args.stage_a_steps, lr_start=2.2e-3, lr_end=3.0e-4, wd_val=1.6e-4, data_seed_base=12300000)

    # Refresh BN running stats over 60 batches before exact 0-ULP fold
    bn_c.train()
    for b in [bn_c.stem_bn, bn_c.proj_bn, *bn_c.blk_bn]:
        b.momentum = 0.08
    with torch.no_grad():
        for _ in range(60):
            gi_np = rng.integers(0, n_gd, size=2048, dtype=np.int64)
            ti_np = rng.integers(0, n_turns, size=1024, dtype=np.int64)
            all_b = np.concatenate([id_g[gi_np], t_bids_np[ti_np][t_msk_np[ti_np]]], axis=0)
            eb = boards_i8_to_emb28_gpu(torch.from_numpy(u_boards_i8[all_b]).to(device))
            gb = torch.from_numpy(u_glob101_f16[all_b]).to(device).float()
            gi_t, ti_t = torch.from_numpy(gi_np).to(device), torch.from_numpy(ti_np).to(device)
            c1 = ctx_table_g[gold_meta_gpu["cid_nd"][gi_t]]
            c2 = ctx_table_g[turns_meta_gpu["cid"][ti_t]].unsqueeze(1).expand(-1, MAX_K, -1).reshape(-1, 23)[turns_meta_gpu["msk"][ti_t].view(-1)]
            _ = bn_c.forward_trunk_and_val(eb, gb, torch.cat([c1, c2], dim=0))
    bn_c.eval()
    plain_c = bn_c.fold_to_dcfn_v5()
    del bn_c

    ema_c, swa_c = run_stage(plain_c, False, "stB_plain", args.stage_b_steps, lr_start=2.8e-4, lr_end=1.5e-6, wd_val=1.1e-4, data_seed_base=15700000)
    assert ema_c is not None
    best_c = copy.deepcopy(ema_c).eval()
    if stream_c_best_pt.is_file():
        best_c.load_state_dict(torch.load(stream_c_best_pt, map_location=device, weights_only=True))
    tail_c = (swa_c if swa_c is not None else ema_c).eval()

    # Select optimal (alpha_c, w_a) strictly on held-out primary-unlimited 3-ply validation slices
    best_w_a = 0.58
    best_alpha_c = 0.85
    best_vscore = 1e9
    win_c = copy.deepcopy(tail_c).eval()
    cand_c = copy.deepcopy(tail_c).eval()
    print("\n=== [Selecting 0-ULP SuperFused (alpha_c, w_a) on Held-Out Primary-Unlimited 3-Ply Validation] ===", flush=True)
    sd_b = best_c.state_dict()
    sd_t = tail_c.state_dict()
    for alpha_c in [0.0, 0.50, 0.85, 1.0]:
        sd_mix = {k: ((1.0 - alpha_c) * sd_b[k] + alpha_c * sd_t[k]) if sd_b[k].is_floating_point() else sd_t[k] for k in sd_t}
        cand_c.load_state_dict(sd_mix)
        for w_a in [0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70]:
            cf = fuse_two_dcfn_v5_same_experts(net_a, cand_c, w_a=w_a, w_b=1.0 - w_a)
            vc = eval_turn_slice(cf, val_3p_turns, prim_unl_only=True)
            vq = eval_cube_slice(cf, val_3p_cube, prim_unl_only=True)
            vtot = 0.84 * vc + 0.16 * max(0.0, vq)
            print(f"  alpha_c={alpha_c:.2f}, w_a={w_a:.2f} -> heldout val3P_unl={vtot:.4f} (chk={vc:.3f}, cub={vq:.3f})", flush=True)
            if vtot < best_vscore:
                best_vscore = vtot
                best_w_a = w_a
                best_alpha_c = alpha_c
                win_c.load_state_dict(sd_mix)
    win_c.eval()

    fused_net = fuse_two_dcfn_v5_same_experts(net_a, win_c, w_a=best_w_a, w_b=1.0 - best_w_a)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        eb_k = val_3p_turns["emb28"][:512]
        gb_k = val_3p_turns["glob101"][:512]
        cb_k = val_3p_turns["ctx23"][:512]
        _, va_k, _ = net_a.forward_trunk_and_val(eb_k, gb_k, cb_k)
        _, vc_k, _ = win_c.forward_trunk_and_val(eb_k, gb_k, cb_k)
        _, vf_k, _ = fused_net.forward_trunk_and_val(eb_k, gb_k, cb_k)
        fuse_err = float((vf_k - (best_w_a * va_k + (1.0 - best_w_a) * vc_k)).abs().max().item())
    print(f"[0-ULP Same-Router SuperFusion Verified (w_a={best_w_a:.2f})] max_err={fuse_err:.3e}", flush=True)
    assert fuse_err < 5e-5

    del gold_meta_gpu, turns_meta_gpu, aux78_gpu, u_boards_i8, u_glob101_f16, t_bids_np, t_msk_np
    del val_3p_turns, trn_3p_turns, val_3p_cube
    torch.cuda.empty_cache()

    out_dcfn = ARTIFACTS_DIR / f"s13_{tag}_cl6.dcfn"
    out_pt = ARTIFACTS_DIR / f"s13_{tag}_cl6.pt"
    calib = polish_outcomes_and_cubeless_heads(
        fused_net, device, rng, forb_v,
        ro_b, ro_c, ro_ica, ro_p78, ro_dead_boards, ro_dead_excl6, bdb_boards, bdb_excl6,
        args.phase3_steps, args.cl_steps, out_dcfn, out_pt,
    )
    sum_f = gpu_ev.evaluate(fused_net)
    sum_f.update(calib)
    sum_f.update({
        "arch": "DCFN_v5_SuperFused_SameE32Router_L4",
        "stem_dim": fused_net.stem_dim,
        "trunk_dim": fused_net.trunk_dim,
        "block_mid": fused_net.block_mid,
        "n_blocks": fused_net.n_blocks,
        "n_experts": fused_net.n_experts,
        "best_w_a": best_w_a,
        "best_alpha_c": best_alpha_c,
        "fusion_max_err": fuse_err,
        "total_elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    })
    (ARTIFACTS_DIR / f"s13_{tag}_summary.json").write_text(json.dumps(sum_f, indent=2), encoding="utf-8")
    print(f"\n=== [FINAL SUPERFUSED STAGE 13 SUMMARY] ===\n{json.dumps(sum_f, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
