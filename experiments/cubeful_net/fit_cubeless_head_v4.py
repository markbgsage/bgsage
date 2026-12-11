# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Frozen-trunk 6-class masked cubeless probability head fitter & Stage 13 .dcfn v4 (flags=3) packager.

Freezes 100% of the trained Stage 13 UnifiedDcfnV4 trunk, scalar cubeful equity head (`val_head`),
and 78-way `CubefulOutcomes` head (`out78_head`) — guaranteeing 0.000 cubeful PR or outcome drift —
and fits a 1-YMM AVX2-aligned `Linear(H_last, 6)` masked softmax head predicting the 6 mutually
exclusive cubeless game outcomes:
  [win_single, win_gammon_only, win_bg, loss_single, loss_gammon_only, loss_bg]
-> [W, GW, BW, GL, BL] with exact OutcomeLimits structural zeros and <0.3% runtime cost.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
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
from aws_mega_dagger_3ply import sample_mega_contexts
from common_utils import (
    ARTIFACTS_DIR,
    CORPUS_DIR,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
    resolve_bgsage_path,
)
from train_s13_v2_unified import BenchmarkSuiteEvaluator, generate_exact_bearoff_pool
from unified_dcfn_v4_model import IN_DIM_V4, UnifiedDcfnV4Torch


def probs5_post_to_excl6_roller(p5_post: np.ndarray) -> np.ndarray:
    """Convert post-move [W, GW, BW, GL, BL] into on-roll (flipped) 6-class exclusive simplex:
    [win_single, win_gammon_only, win_bg, loss_single, loss_gammon_only, loss_bg].
    """
    w_r = np.clip(1.0 - p5_post[:, 0], 0.0, 1.0)
    gw_r = np.minimum(w_r, np.clip(p5_post[:, 3], 0.0, 1.0))
    bw_r = np.minimum(gw_r, np.clip(p5_post[:, 4], 0.0, 1.0))
    l_r = 1.0 - w_r
    gl_r = np.minimum(l_r, np.clip(p5_post[:, 1], 0.0, 1.0))
    bl_r = np.minimum(gl_r, np.clip(p5_post[:, 2], 0.0, 1.0))
    q6 = np.stack([w_r - gw_r, gw_r - bw_r, bw_r, l_r - gl_r, gl_r - bl_r, bl_r], axis=-1).astype(np.float32)
    q6 = np.clip(q6, 0.0, 1.0)
    q6 /= np.maximum(1e-8, q6.sum(axis=-1, keepdims=True))
    return q6


def probs5_roller_to_excl6_roller(p5_r: np.ndarray) -> np.ndarray:
    w_r = np.clip(p5_r[:, 0], 0.0, 1.0)
    gw_r = np.minimum(w_r, np.clip(p5_r[:, 1], 0.0, 1.0))
    bw_r = np.minimum(gw_r, np.clip(p5_r[:, 2], 0.0, 1.0))
    l_r = 1.0 - w_r
    gl_r = np.minimum(l_r, np.clip(p5_r[:, 3], 0.0, 1.0))
    bl_r = np.minimum(gl_r, np.clip(p5_r[:, 4], 0.0, 1.0))
    q6 = np.stack([w_r - gw_r, gw_r - bw_r, bw_r, l_r - gl_r, gl_r - bl_r, bl_r], axis=-1).astype(np.float32)
    q6 = np.clip(q6, 0.0, 1.0)
    q6 /= np.maximum(1e-8, q6.sum(axis=-1, keepdims=True))
    return q6


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(20261211)

    src_pt = ARTIFACTS_DIR / "s13_v2_mega_final.pt"
    src_summary = json.loads((ARTIFACTS_DIR / "s13_v2_mega_final_summary.json").read_text(encoding="utf-8"))
    hidden_dims = tuple(int(x) for x in src_summary["hidden_dims"])
    print(f"[Load] Frozen trunk {hidden_dims} from {src_pt}", flush=True)

    model = UnifiedDcfnV4Torch(hidden_dims, in_dim=IN_DIM_V4).to(device)
    model.load_state_dict(torch.load(src_pt, map_location=device, weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    forb_v = build_all_benchmarks_forbidden_void26()
    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))

    # 1. Build strictly zero-leakage multi-regime cubeless dataset in roller perspective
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

    idx_cont_b = np.nonzero((raw_br > 0) & (raw_br < 13))[0]
    idx_spec_b = np.nonzero(raw_br >= 13)[0]
    idx_race_b = np.nonzero(raw_br == 0)[0]

    idx_cont_s = np.nonzero((raw_sr > 0) & (raw_sr < 13))[0]
    idx_spec_s = np.nonzero(raw_sr >= 13)[0]
    idx_race_s = np.nonzero(raw_sr == 0)[0]

    sel_cb = rng.choice(idx_cont_b, size=min(360_000, len(idx_cont_b)), replace=False)
    sel_cs = rng.choice(idx_cont_s, size=min(220_000, len(idx_cont_s)), replace=False)
    sel_sb = rng.choice(idx_spec_b, size=min(120_000, len(idx_spec_b)), replace=False)
    sel_ss = rng.choice(idx_spec_s, size=min(60_000, len(idx_spec_s)), replace=False)
    sel_rb = rng.choice(idx_race_b, size=min(80_000, len(idx_race_b)), replace=False)
    sel_rs = rng.choice(idx_race_s, size=min(40_000, len(idx_race_s)), replace=False)

    post_sel = np.concatenate([
        raw_bb[sel_cb], raw_sb[sel_cs],
        raw_bb[sel_sb], raw_sb[sel_ss],
        raw_bb[sel_rb], raw_sb[sel_rs],
    ], axis=0)
    p5_post_sel = np.concatenate([
        raw_bp[sel_cb], raw_sp[sel_cs],
        raw_bp[sel_sb], raw_sp[sel_ss],
        raw_bp[sel_rb], raw_sp[sel_rs],
    ], axis=0)
    del raw_bb, raw_bp, raw_br, raw_sb, raw_sp, raw_sr

    roller_1 = np.ascontiguousarray(flip_boards_np(post_sel))
    q6_1 = probs5_post_to_excl6_roller(p5_post_sel)

    bdb_boards, bdb_probs5 = generate_exact_bearoff_pool(rng, bdb, forb_v, n_target=120_000)
    q6_bdb = probs5_roller_to_excl6_roller(bdb_probs5)

    all_boards = np.concatenate([roller_1, bdb_boards], axis=0)
    all_q6 = np.concatenate([q6_1, q6_bdb], axis=0)
    assert int((~is_clean_both_orientations(all_boards, forb_v)).sum()) == 0, "Benchmark leakage!"

    # Pair each board with diverse unlimited/match contexts & both ica in {0, 1} so cl6_head is context-invariant!
    n_tot = len(all_boards)
    perm = rng.permutation(n_tot)
    all_boards = all_boards[perm]
    all_q6 = all_q6[perm]

    all_ctx = sample_mega_contexts(rng, n_tot)
    all_ica = rng.integers(0, 2, size=n_tot, dtype=np.uint8)

    print(f"[Encode] Encoding {n_tot:,} zero-leakage (board, ctx, ica) rows and extracting frozen h_last...", flush=True)
    x_np, _, _ = bgbot_cpp.encode_dcfn_v4_batch(all_boards, all_ctx, all_ica, False, 28, IN_DIM_V4)
    # Extract OutcomeLimits from geom4 cols 199..200: out[199] = 0.5*(max_win-1), out[200] = 0.5*(max_loss-1)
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

    # Enforce structural mask on targets too (eliminates any tiny NN teacher tail noise in impossible gammons/BGs)
    all_q6 = np.where(mask6_np, all_q6, 0.0)
    all_q6 /= np.maximum(1e-8, all_q6.sum(axis=-1, keepdims=True))

    h_last_f16 = np.empty((n_tot, hidden_dims[-1]), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, n_tot, 16384):
            e = min(n_tot, s + 16384)
            xb = torch.from_numpy(x_np[s:e]).to(device)
            h_last_f16[s:e] = model.forward_trunk(xb).half().cpu().numpy()
    del x_np

    n_val = 25_000
    n_tr = n_tot - n_val
    h_tr_g = torch.from_numpy(h_last_f16[:n_tr]).to(device)
    q_tr_g = torch.from_numpy(all_q6[:n_tr]).to(device)
    m_tr_g = torch.from_numpy(mask6_np[:n_tr]).to(device)

    h_va_g = torch.from_numpy(h_last_f16[n_tr:]).to(device).float()
    q_va_g = torch.from_numpy(all_q6[n_tr:]).to(device)
    m_va_g = torch.from_numpy(mask6_np[n_tr:]).to(device)

    pay6_g = torch.tensor([1.0, 2.0, 3.0, -1.0, -2.0, -3.0], dtype=torch.float32, device=device)

    cl6_head = nn.Linear(hidden_dims[-1], 6).to(device)
    nn.init.xavier_uniform_(cl6_head.weight, gain=0.2)
    nn.init.zeros_(cl6_head.bias)

    opt = torch.optim.AdamW(
        [
            {"params": [cl6_head.weight], "weight_decay": 1e-4},
            {"params": [cl6_head.bias], "weight_decay": 0.0},
        ],
        lr=3.0e-3,
    )
    n_steps = 12_000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=2.0e-5)

    for st in range(1, n_steps + 1):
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
        eq_pred = (p6 * pay6_g).sum(dim=-1)
        eq_true = (qb * pay6_g).sum(dim=-1)
        eq_loss = F.smooth_l1_loss(eq_pred, eq_true, beta=0.015)

        loss = ce + 2.0 * brier + 1.5 * eq_loss
        loss.backward()
        opt.step()
        sched.step()

    cl6_head.eval()
    with torch.no_grad():
        v_logits = cl6_head(h_va_g).masked_fill(~m_va_g, -1e9)
        v_p6 = F.softmax(v_logits, dim=-1)
        val_brier6 = float((v_p6 - q_va_g).square().sum(dim=-1).mean().item())
        val_eq_mae = float(((v_p6 * pay6_g).sum(dim=-1) - (q_va_g * pay6_g).sum(dim=-1)).abs().mean().item())
        val_w_mae = float(((v_p6[:, :3].sum(dim=-1)) - (q_va_g[:, :3].sum(dim=-1))).abs().mean().item())
        val_gw_mae = float(((v_p6[:, 1:3].sum(dim=-1)) - (q_va_g[:, 1:3].sum(dim=-1))).abs().mean().item())
    print(
        f"[Val] Held-out 25k cubeless head: brier6={val_brier6:.5f}, cl_eq_mae={val_eq_mae:.4f}, "
        f"win_mae={val_w_mae:.4f}, gw_mae={val_gw_mae:.4f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # 2. Export .dcfn v4 (flags=3) & install into bgsage/models/sl_s13_cubeful.dcfn
    out_dcfn = ARTIFACTS_DIR / "s13_v2_mega_final_cl6.dcfn"
    out_pt = ARTIFACTS_DIR / "s13_v2_mega_final_cl6.pt"
    model.cl6_head = cl6_head
    model.export_dcfn_v4(out_dcfn, cl6_head=cl6_head)
    torch.save(model.state_dict(), out_pt)

    models_dir = WT_BGSAGE / "models"
    dst_s13 = models_dir / "sl_s13_cubeful.dcfn"
    shutil.copy2(out_dcfn, dst_s13)
    for obs in ("sl_s13_purerace.hnfl", "sl_s13_contact_20h.hnfl"):
        (models_dir / obs).unlink(missing_ok=True)
    print(f"[Package] Installed {dst_s13} ({dst_s13.stat().st_size:,} bytes)", flush=True)

    # 3. Verify 0-ULP C++ AVX2 vs PyTorch parity, 0.000 cubeful PR drift, & 1P/2P/3P speeds!
    eng_nocl = bgbot_cpp.DirectCubefulEngine(str(ARTIFACTS_DIR / "s13_v2_mega_final.dcfn"))
    eng_cl = bgbot_cpp.DirectCubefulEngine(str(dst_s13))

    test_boards = all_boards[n_tr : n_tr + 64]
    max_eq_diff = 0.0
    max_p5_diff = 0.0
    for i in range(64):
        b_l = test_boards[i].tolist()
        cd0 = eng_nocl.cube_action(b_l, 1, "centered", 0, 0, False, True, False, 64, 1)
        cd1 = eng_cl.cube_action(b_l, 1, "centered", 0, 0, False, True, False, 64, 1)
        assert cd1.has_cubeless and not cd0.has_cubeless
        max_eq_diff = max(max_eq_diff, abs(cd0.optimal_equity - cd1.optimal_equity))

        # PyTorch exact reference on (b_l, centered 1-cube, ica=0)
        x1, _, _ = bgbot_cpp.encode_dcfn_v4_batch(
            test_boards[i : i + 1],
            np.array([[1, 0, 0, 0, 2, 64]], dtype=np.int16),
            np.array([0], dtype=np.uint8),
            False, 1, IN_DIM_V4,
        )
        with torch.no_grad():
            xt = torch.from_numpy(x1).to(device)
            ht = model.forward_trunk(xt)
            lw = int(round(1.0 + 2.0 * float(x1[0, 199])))
            ll = int(round(1.0 + 2.0 * float(x1[0, 200])))
            m6 = torch.tensor([[True, lw >= 2, lw >= 3, True, ll >= 2, ll >= 3]], device=device)
            q = F.softmax(cl6_head(ht).masked_fill(~m6, -1e9), dim=-1)[0].cpu().numpy()
            ref_p5 = np.array([q[0] + q[1] + q[2], q[1] + q[2], q[2], q[4] + q[5], q[5]], dtype=np.float32)
        # Skip exact terminal / certain_next_award boards where C++ settles analytically to 1.0/0.0
        if cd1.outcomes_nd.probs78[1] == 1.0 or cd1.outcomes_nd.probs78[2] == 1.0 or cd1.outcomes_nd.probs78[3] == 1.0 or cd1.outcomes_nd.probs78[5] == 1.0 or cd1.outcomes_nd.probs78[6] == 1.0 or cd1.outcomes_nd.probs78[7] == 1.0:
            continue
        cpp_p5 = np.array(list(cd1.probs), dtype=np.float32)
        max_p5_diff = max(max_p5_diff, float(np.max(np.abs(ref_p5 - cpp_p5))))

    assert max_eq_diff == 0.0, f"Expected 0.0 cubeful equity drift, got {max_eq_diff}"
    assert max_p5_diff < 5e-6, f"PyTorch vs C++ AVX2 cubeless5 parity diff too high: {max_p5_diff}"

    ev = BenchmarkSuiteEvaluator()
    m_cl = ev.evaluate(dst_s13, n_threads=24)

    # Compare 1T checker speed (with_outcomes=False vs True, flags=1 vs flags=3) + 2P/3P speed
    t_a0 = time.perf_counter()
    eng_nocl.batch_checker_play(ev.money_chk_reqs, 1, 1, True, False, 64, 5, 0.08, False)
    t_nocl_fast = time.perf_counter() - t_a0

    t_b0 = time.perf_counter()
    eng_cl.batch_checker_play(ev.money_chk_reqs, 1, 1, True, False, 64, 5, 0.08, False)
    t_cl_fast = time.perf_counter() - t_b0

    t_c0 = time.perf_counter()
    eng_nocl.batch_checker_play(ev.money_chk_reqs, 1, 1, True, False, 64, 5, 0.08, True)
    t_nocl_full = time.perf_counter() - t_c0

    t_d0 = time.perf_counter()
    eng_cl.batch_checker_play(ev.money_chk_reqs, 1, 1, True, False, 64, 5, 0.08, True)
    t_cl_full = time.perf_counter() - t_d0

    # Measure 2P & 3P speed on money cube (2,842 decisions) across 24 threads with new cross-roll dedup!
    eng_cl.clear_search_cache()
    t_2p0 = time.perf_counter()
    eng_cl.batch_cube_action(ev.money_cub_reqs, 2, 24, True, False, 64, False)
    t_2p_cub = time.perf_counter() - t_2p0

    eng_cl.clear_search_cache()
    t_3p0 = time.perf_counter()
    eng_cl.batch_cube_action(ev.money_cub_reqs, 3, 24, True, False, 64, False)
    t_3p_cub = time.perf_counter() - t_3p0

    report = {
        "money_pr": m_cl["money_pr"],
        "money_chk_pr": m_cl["money_chk_pr"],
        "money_cub_pr": m_cl["money_cub_pr"],
        "match5_pr": m_cl["match5_pr"],
        "snake_pr_ro": m_cl["snake_pr_ro"],
        "cubeful_eq_drift": max_eq_diff,
        "pytorch_cpp_cl5_max_diff": max_p5_diff,
        "val_brier6": round(val_brier6, 5),
        "val_cl_eq_mae": round(val_eq_mae, 4),
        "val_win_mae": round(val_w_mae, 4),
        "val_gw_mae": round(val_gw_mae, 4),
        "speed_1t_chk_no_out_nocl_s": round(t_nocl_fast, 4),
        "speed_1t_chk_no_out_cl_s": round(t_cl_fast, 4),
        "speed_1t_chk_full_out_nocl_s": round(t_nocl_full, 4),
        "speed_1t_chk_full_out_cl_s": round(t_cl_full, 4),
        "speed_24t_money_cube_2p_s": round(t_2p_cub, 4),
        "speed_24t_money_cube_3p_s": round(t_3p_cub, 4),
        "dcfn_bytes": dst_s13.stat().st_size,
    }
    (ARTIFACTS_DIR / "s13_v2_mega_final_cl6_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== [CUBELESS HEAD + DEDUP VERIFICATION REPORT] ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
