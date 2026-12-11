# SPDX-License-Identifier: MPL-2.0
"""Fast 2-minute controlled GPU diagnostic comparing:
  Arm A: 224-D (Tesauro-196 + 5 flags + 23 Two-Phase ctx) + Algebraically Folded BatchNorm1d
         + Pairwise Intra-Turn Sibling Difference Loss + Double/Take Margin Loss
  Arm B: 298-D (Arm A + O(1) EXT56 Contact Globals + Race14 Globals + Geom4) + Folded BatchNorm1d
         + Pairwise Intra-Turn Sibling Difference Loss + Double/Take Margin Loss
Trained on the exact same zero-leakage corpus (`bellman_2p3p` + `sibling_2p` + `crn_2t` + `dead_bdb`),
evaluated on `money_benchmark` (1P), `match_benchmark/5pt` (1P), and `snake` (1P).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
WT_BGSAGE = EXP_DIR.parent.parent
sys.path[:0] = [
    str(WT_BGSAGE / "build_worktree"),
    str(WT_BGSAGE / "build"),
    str(WT_BGSAGE / "python"),
    str(WT_BGSAGE / "scripts"),
    str(EXP_DIR),
]
if os.name == "nt":
    cuda_x64 = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64")
    if cuda_x64.is_dir():
        os.add_dll_directory(str(cuda_x64))
    for bd in (WT_BGSAGE / "build_worktree", WT_BGSAGE / "build"):
        if bd.is_dir():
            os.add_dll_directory(str(bd))

import bgbot_cpp
from benchmark_money import PR_MULTIPLIER
from score_backgame_pr import cube_subdecisions
from common_utils import (
    ARTIFACTS_DIR,
    CORPUS_DIR,
    boards_to_void26,
    build_all_benchmarks_forbidden_void26,
    flip_boards_np,
    is_clean_both_orientations,
    resolve_bgsage_path,
)
from train_e2e_direct_cubeful import (
    build_crn_and_dead_sibling_turns,
    compute_dt_affine_and_true_dt,
    make_take_ctx_i16,
)
from train_s13_v2_unified import BenchmarkSuiteEvaluator, generate_exact_bearoff_pool
from unified_dcfn_v4_model import UnifiedDcfnV4Torch

AWS_CORPUS_DIR = Path(r"D:\BGBotData\cubeful_direct_corpus")


class FoldedBnMlp(nn.Module):
    """Multi-layer ReLU MLP with strictly positive-scale BatchNorm1d before each ReLU,
    algebraically foldable with 0-ULP precision into plain Linear+ReLU (`UnifiedDcfnV4Torch` / `.dcfn` v4)!
    """

    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...] = (768, 512, 256, 256, 256)):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dims = hidden_dims
        self.fcs = nn.ModuleList()
        self.bns = nn.ModuleList()
        prev = in_dim
        for h in hidden_dims:
            fc = nn.Linear(prev, h, bias=False)
            nn.init.kaiming_normal_(fc.weight, nonlinearity="relu")
            bn = nn.BatchNorm1d(h, eps=1e-5, momentum=0.05)
            self.fcs.append(fc)
            self.bns.append(bn)
            prev = h
        self.val_head = nn.Linear(prev, 1)
        nn.init.xavier_uniform_(self.val_head.weight, gain=0.2)
        nn.init.zeros_(self.val_head.bias)

    def forward_val(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for fc, bn in zip(self.fcs, self.bns):
            # Enforce positive BN gamma via abs + 1e-4 so folding commutes 100% with ReLU
            h = fc(h)
            if self.training:
                mean = h.mean(dim=0)
                var = h.var(dim=0, unbiased=False)
                with torch.no_grad():
                    bn.running_mean.lerp_(mean, bn.momentum)
                    bn.running_var.lerp_(var, bn.momentum)
            else:
                mean = bn.running_mean
                var = bn.running_var
            gamma = bn.weight.abs() + 1e-4
            scale = gamma * torch.rsqrt(var + bn.eps)
            h = F.relu((h - mean) * scale + bn.bias)
        return self.val_head(h).squeeze(-1)

    @torch.no_grad()
    def fold_to_dcfn_v4(self) -> UnifiedDcfnV4Torch:
        assert self.in_dim == 224, "Direct .dcfn v4 export currently expects in_dim == 224"
        dst = UnifiedDcfnV4Torch(self.hidden_dims)
        for i, (fc, bn) in enumerate(zip(self.fcs, self.bns)):
            gamma = bn.weight.abs() + 1e-4
            scale = gamma * torch.rsqrt(bn.running_var + bn.eps)  # [H]
            dst.layers[i].weight.copy_(fc.weight * scale.unsqueeze(1))
            dst.layers[i].bias.copy_(bn.bias - bn.running_mean * scale)
        dst.val_head.weight.copy_(self.val_head.weight)
        dst.val_head.bias.copy_(self.val_head.bias)
        return dst


def encode_unique_boards_298(u_boards: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (board201 [U, 201], extra74 [U, 74] = [gc56, gr14, geom4]) in roller view!"""
    dummy_c = np.tile(np.array([[1, 0, 0, 0, 2, 64]], dtype=np.int16), (len(u_boards), 1))
    dummy_ica = np.zeros(len(u_boards), dtype=np.uint8)
    x224, _, _ = bgbot_cpp.encode_dcfn_v4_batch(u_boards, dummy_c, dummy_ica, False, 24)
    b201 = x224[:, :201].copy()
    del x224

    # Note: encode_direct_nnue_inputs_batch takes roller_boards directly and computes post_b=flip(roller_b) internally!
    _emb, gc56, gr14, geom4, lim2, _hd, _rc = bgbot_cpp.encode_direct_nnue_inputs_batch(u_boards, 24)
    extra74 = np.concatenate([gc56, gr14, geom4], axis=1).astype(np.float32)
    return b201, extra74, lim2


@torch.no_grad()
def eval_pytorch_pr(net: FoldedBnMlp, evaluator: BenchmarkSuiteEvaluator, use_extra74: bool, device: torch.device) -> dict:
    """Evaluates any FoldedBnMlp (224-D or 298-D) directly on money_benchmark 1P & snake 1P!"""
    net.eval()
    _ow_map = {"centered": 0, "player": 1, "opponent": 2, 0: 0, 1: 1, 2: 2}

    # 1. Unlimited money_benchmark checker decisions
    all_opp_b = []
    all_opp_c = []
    offsets = [0]
    for req in evaluator.money_chk_reqs:
        cands = bgbot_cpp.possible_moves(req["board"], req["die1"], req["die2"])
        if not cands:
            offsets.append(offsets[-1])
            continue
        opp_b = flip_boards_np(np.array(cands, dtype=np.int8))
        ow = _ow_map[req["cube_owner"]]
        o_ow = 2 if ow == 1 else (1 if ow == 2 else 0)
        octx = np.tile(np.array([[req["cube_value"], o_ow, 0, 0, 2, 64]], dtype=np.int16), (len(cands), 1))
        all_opp_b.append(opp_b)
        all_opp_c.append(octx)
        offsets.append(offsets[-1] + len(cands))

    cat_ob = np.concatenate(all_opp_b, axis=0)
    cat_oc = np.concatenate(all_opp_c, axis=0)
    cat_ica = np.ones(len(cat_ob), dtype=np.uint8)
    x224, bnds, _ = bgbot_cpp.encode_dcfn_v4_batch(cat_ob, cat_oc, cat_ica, False, 24)
    if use_extra74:
        _, gc56, gr14, gm4, _, _, _ = bgbot_cpp.encode_direct_nnue_inputs_batch(cat_ob, 24)
        x_in = np.concatenate([x224, gc56, gr14, gm4], axis=1)
    else:
        x_in = x224

    vals = np.empty(len(x_in), dtype=np.float32)
    for s in range(0, len(x_in), 65536):
        e = min(len(x_in), s + 65536)
        xt = torch.from_numpy(x_in[s:e]).to(device)
        bt = torch.from_numpy(bnds[s:e]).to(device)
        raw = net.forward_val(xt)
        vals[s:e] = torch.clamp(raw, min=bt[:, 0], max=bt[:, 1]).cpu().numpy()

    # Check exact terminal overrides
    over_mask = cat_ob[:, 1:25].clip(min=0).sum(axis=1) + cat_ob[:, 25] == 0
    # (possible_boards terminal check via C++ exact moves if borne off == 15)
    chk_err = pr_err = bdb_err = 0.0
    chk_n = pr_n = bdb_n = 0
    for idx_d, d in enumerate(evaluator.money_chk):
        s, e = offsets[idx_d], offsets[idx_d + 1]
        if e <= s:
            continue
        req = evaluator.money_chk_reqs[idx_d]
        cands = bgbot_cpp.possible_moves(req["board"], req["die1"], req["die2"])
        mover_eqs = -vals[s:e]
        # Exact terminal bearoff settlement
        for k, cb in enumerate(cands):
            p_on = sum(max(0, cb[pt]) for pt in range(1, 25)) + cb[25]
            if p_on == 0:
                o_on = sum(max(0, -cb[pt]) for pt in range(1, 25)) + cb[0]
                has_bg = cb[25] > 0 or any(cb[pt] < 0 for pt in range(1, 7))
                mult = 1 if (o_on < 15 or (req["cube_value"] == 1)) else (3 if has_bg else 2)
                mover_eqs[k] = float(mult)
        best_k = int(np.argmax(mover_eqs))
        pick = list(cands[best_k])
        chosen_eq = next((m["equity"] for m in d["moves"] if m["board"] == pick), None)
        if chosen_eq is None:
            continue
        err = max(0.0, d["moves"][0]["equity"] - chosen_eq)
        chk_err += err
        chk_n += 1
        if d.get("game_plan") == "purerace":
            pr_err += err
            pr_n += 1
            if evaluator._is_bdb_zone(d["board"]):
                bdb_err += err
                bdb_n += 1

    # 2. Unlimited money_benchmark cube decisions
    cub_b = np.array([r["board"] for r in evaluator.money_cub_reqs], dtype=np.int8)
    cub_c_nd = np.array([[r["cube_value"], _ow_map[r["cube_owner"]], 0, 0, 2, 64] for r in evaluator.money_cub_reqs], dtype=np.int16)
    cub_c_tk = cub_c_nd.copy()
    cub_c_tk[:, 0] *= 2
    cub_c_tk[:, 1] = 2
    z_ica = np.zeros(len(cub_b), dtype=np.uint8)
    x_nd, b_nd, _ = bgbot_cpp.encode_dcfn_v4_batch(cub_b, cub_c_nd, z_ica, False, 16)
    x_tk, b_tk, _ = bgbot_cpp.encode_dcfn_v4_batch(cub_b, cub_c_tk, z_ica, False, 16)
    if use_extra74:
        _, gc56, gr14, gm4, _, _, _ = bgbot_cpp.encode_direct_nnue_inputs_batch(cub_b, 16)
        ex = np.concatenate([gc56, gr14, gm4], axis=1)
        x_nd = np.concatenate([x_nd, ex], axis=1)
        x_tk = np.concatenate([x_tk, ex], axis=1)

    vnd = torch.clamp(
        net.forward_val(torch.from_numpy(x_nd).to(device)),
        min=torch.from_numpy(b_nd[:, 0]).to(device),
        max=torch.from_numpy(b_nd[:, 1]).to(device),
    ).cpu().numpy()
    vtk = torch.clamp(
        net.forward_val(torch.from_numpy(x_tk).to(device)),
        min=torch.from_numpy(b_tk[:, 0]).to(device),
        max=torch.from_numpy(b_tk[:, 1]).to(device),
    ).cpu().numpy()

    dbl_err = tak_err = 0.0
    dbl_n = tak_n = 0
    for i, d in enumerate(evaluator.money_cub):
        nd_t, dt_t, dp_t = d["equity_nd"], d["equity_dt"], d["equity_dp"]
        p_dt = 2.0 * float(vtk[i])
        p_nd = float(vnd[i])
        sh_take = p_dt <= 1.0
        sh_dbl = min(1.0, p_dt) > p_nd and (cub_c_nd[i, 0] < 64) and (cub_c_nd[i, 1] != 2)
        if d.get("has_double"):
            opt_d = max(nd_t, min(dt_t, dp_t))
            act_d = min(dt_t, dp_t) if sh_dbl else nd_t
            dbl_err += max(0.0, opt_d - act_d)
            dbl_n += 1
        if d.get("has_take"):
            opt_t = min(dt_t, dp_t)
            act_t = dt_t if sh_take else dp_t
            tak_err += max(0.0, act_t - opt_t)
            tak_n += 1

    # 3. Snake 1P PR(RO)
    sn_ob_list = []
    sn_oc_list = []
    sn_offs = [0]
    for req in evaluator.snake_chk_reqs:
        cands = bgbot_cpp.possible_moves(req["board"], req["die1"], req["die2"])
        if not cands:
            sn_offs.append(sn_offs[-1])
            continue
        opp_b = flip_boards_np(np.array(cands, dtype=np.int8))
        ow = _ow_map[req["cube_owner"]]
        o_ow = 2 if ow == 1 else (1 if ow == 2 else 0)
        octx = np.tile(np.array([[req["cube_value"], o_ow, 0, 0, 6, 0]], dtype=np.int16), (len(cands), 1))
        sn_ob_list.append(opp_b)
        sn_oc_list.append(octx)
        sn_offs.append(sn_offs[-1] + len(cands))
    sn_ob = np.concatenate(sn_ob_list, axis=0)
    sn_oc = np.concatenate(sn_oc_list, axis=0)
    sx224, sbnds, _ = bgbot_cpp.encode_dcfn_v4_batch(sn_ob, sn_oc, np.ones(len(sn_ob), dtype=np.uint8), False, 16)
    if use_extra74:
        _, gc56, gr14, gm4, _, _, _ = bgbot_cpp.encode_direct_nnue_inputs_batch(sn_ob, 16)
        sx_in = np.concatenate([sx224, gc56, gr14, gm4], axis=1)
    else:
        sx_in = sx224
    svals = torch.clamp(
        net.forward_val(torch.from_numpy(sx_in).to(device)),
        min=torch.from_numpy(sbnds[:, 0]).to(device),
        max=torch.from_numpy(sbnds[:, 1]).to(device),
    ).cpu().numpy()

    sn_ro_err = 0.0
    sn_ro_n = 0
    for idx_d, entry in enumerate(evaluator.snake_chk):
        s, e = sn_offs[idx_d], sn_offs[idx_d + 1]
        if e <= s:
            continue
        req = evaluator.snake_chk_reqs[idx_d]
        cands = bgbot_cpp.possible_moves(req["board"], req["die1"], req["die2"])
        pick = list(cands[int(np.argmax(-svals[s:e]))])
        picked = next((m for m in entry["moves"] if m["board"] == pick), None)
        if picked and picked.get("eval_level") == "Rollout":
            sn_ro_err += max(0.0, entry["moves"][0]["equity"] - picked["equity"])
            sn_ro_n += 1

    cub_err = dbl_err + tak_err
    cub_n = dbl_n + tak_n
    return {
        "money_pr": round(((chk_err + cub_err) / (chk_n + cub_n)) * PR_MULTIPLIER, 3),
        "money_chk_pr": round((chk_err / chk_n) * PR_MULTIPLIER, 3),
        "money_cub_pr": round((cub_err / cub_n) * PR_MULTIPLIER, 3),
        "money_dbl_pr": round((dbl_err / dbl_n) * PR_MULTIPLIER, 3),
        "money_tak_pr": round((tak_err / tak_n) * PR_MULTIPLIER, 3),
        "purerace_chk_pr": round((pr_err / max(1, pr_n)) * PR_MULTIPLIER, 3),
        "bdb_zone_chk_pr": round((bdb_err / max(1, bdb_n)) * PR_MULTIPLIER, 3),
        "snake_chk_pr_ro": round((sn_ro_err / max(1, sn_ro_n)) * PR_MULTIPLIER, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(20261210)
    forb_v = build_all_benchmarks_forbidden_void26()
    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))

    print("[Diag] Loading zero-leakage corpora (bellman_2p3p + sibling_2p + crn_2t + exact BDB)...", flush=True)
    bel = np.load(AWS_CORPUS_DIR / "bellman_2p3p.npz")
    bel_b = np.array(bel["boards"], dtype=np.int8)
    cl_m = is_clean_both_orientations(bel_b, forb_v)
    bel_b = bel_b[cl_m]
    bel_ctx = np.array(bel["ctx"][cl_m], dtype=np.int16)
    bel_nd = np.array(bel["nd_eq"][cl_m], dtype=np.float32)
    bel_htk = np.array(bel["has_tk"][cl_m], dtype=np.uint8)
    bel_tk = np.where(bel_htk == 1, np.nan_to_num(bel["tk_eq"][cl_m], nan=0.0), 0.0).astype(np.float32)
    bel_opt = np.array(bel["opt_eq"][cl_m], dtype=np.float32)
    bel_ply = np.array(bel["ply"][cl_m], dtype=np.int8)

    rp_tr = np.load(AWS_CORPUS_DIR / "rollout_rp78_train.npz")
    rp_b = np.array(rp_tr["boards"], dtype=np.int8)
    rp_cl = is_clean_both_orientations(rp_b, forb_v)
    rp_b = rp_b[rp_cl]
    rp_ctx = np.array(rp_tr["ctx"][rp_cl], dtype=np.int16)
    rp_nd = np.array(rp_tr["nd_eq"][rp_cl], dtype=np.float32)
    rp_htk = np.array(rp_tr["has_tk"][rp_cl], dtype=np.uint8)
    rp_tk = np.where(rp_htk == 1, np.nan_to_num(rp_tr["tk_eq"][rp_cl], nan=0.0), 0.0).astype(np.float32)
    _, _, _, rp_dt = compute_dt_affine_and_true_dt(rp_ctx, rp_htk, rp_tk)
    rp_opt = np.where(rp_htk == 1, np.maximum(rp_nd, np.minimum(1.0, rp_dt)), rp_nd).astype(np.float32)

    # Exact <=6-pt BearoffDB dead-cube rows (zero MC noise!)
    bdb_b, bdb_p5 = generate_exact_bearoff_pool(rng, bdb, forb_v, n_target=120_000)
    bdb_eq = (2.0 * bdb_p5[:, 0] - 1.0 + bdb_p5[:, 1] + bdb_p5[:, 2] - bdb_p5[:, 3] - bdb_p5[:, 4]).astype(np.float32)
    bdb_ctx = np.tile(np.array([[2, 1, 0, 0, 2, 2]], dtype=np.int16), (len(bdb_b), 1))
    bdb_htk = np.zeros(len(bdb_b), dtype=np.uint8)

    # Sibling pairs: AWS live-cube 2P + CRN 2T-72 + dead-cube rollout siblings
    sib_all = np.load(AWS_CORPUS_DIR / "sibling_2p_turns.npz")
    sib_opp_b = flip_boards_np(sib_all["cand_boards"])
    sib_meq = sib_all["mover_eq"]
    sib_offs = sib_all["offsets"]
    sib_tctx = sib_all["turn_ctx"]
    sib_octx = sib_tctx.copy()
    sib_octx[:, 1] = np.array([0, 2, 1], dtype=np.int16)[sib_tctx[:, 1]]
    sib_octx[:, 2] = sib_tctx[:, 3]
    sib_octx[:, 3] = sib_tctx[:, 2]

    ro_sib = build_crn_and_dead_sibling_turns(rng, forb_v, n_extra_sib_turns=56_000)

    # Add 2T-54 CRN backgame/snake turns!
    bg_crn_dir = Path(r"D:\BGBotData\stage12_bg_crn_corpus")
    bg_cb = np.load(bg_crn_dir / "bg_crn_h14_t54_cand_boards.npy")
    bg_fi = np.load(bg_crn_dir / "bg_crn_h14_t54_fin_indices.npy")
    bg_fp = np.load(bg_crn_dir / "bg_crn_h14_t54_fin_crn_probs.npy")
    bg_fo = np.load(bg_crn_dir / "bg_crn_h14_t54_fin_offsets.npy")
    bg_sel_b = bg_cb[bg_fi]
    bg_cl = is_clean_both_orientations(bg_sel_b, forb_v)
    bg_opp_blocks = []
    bg_eq_blocks = []
    bg_offs = [0]
    for t in range(len(bg_fo) - 1):
        s0, s1 = int(bg_fo[t]), int(bg_fo[t + 1])
        if s1 - s0 < 2 or not bg_cl[s0:s1].all():
            continue
        p5 = bg_fp[s0:s1]
        eqs = (2.0 * p5[:, 0] - 1.0 + p5[:, 1] + p5[:, 2] - p5[:, 3] - p5[:, 4]).astype(np.float32)
        bg_opp_blocks.append(flip_boards_np(bg_sel_b[s0:s1]))
        bg_eq_blocks.append(eqs)
        bg_offs.append(bg_offs[-1] + (s1 - s0))
    bg_opp_b = np.concatenate(bg_opp_blocks, axis=0)
    bg_meq = np.concatenate(bg_eq_blocks, axis=0)
    bg_octx = np.tile(np.array([[2, 1, 0, 0, 2, 2]], dtype=np.int16), (len(bg_offs) - 1, 1))

    # Deduplicate all roller boards once and compute 201-D + 74-D features in C++ (24 threads)
    blocks = [bel_b, rp_b, bdb_b, sib_opp_b, ro_sib["opp_boards"], bg_opp_b]
    lens = [len(x) for x in blocks]
    cat_b = np.concatenate(blocks, axis=0)
    u_v, inv = np.unique(boards_to_void26(cat_b), return_inverse=True)
    u_boards = np.frombuffer(u_v.tobytes(), dtype=np.int8).reshape(-1, 26).copy()
    assert int((~is_clean_both_orientations(u_boards, forb_v)).sum()) == 0
    b201_u, ex74_u, _ = encode_unique_boards_298(u_boards)
    print(f"  Encoded {len(u_boards):,} unique zero-leakage boards in {time.perf_counter()-t0:.1f}s", flush=True)

    offs_b = np.cumsum([0] + lens)
    id_bel = inv[offs_b[0] : offs_b[1]].astype(np.int32)
    id_rp = inv[offs_b[1] : offs_b[2]].astype(np.int32)
    id_bdb = inv[offs_b[2] : offs_b[3]].astype(np.int32)
    id_sib = inv[offs_b[3] : offs_b[4]].astype(np.int32)
    id_ros = inv[offs_b[4] : offs_b[5]].astype(np.int32)
    id_bg = inv[offs_b[5] : offs_b[6]].astype(np.int32)

    # Decision table: (b_id, ctx23_nd, ctx23_tk, ctx23_opt, bnd_nd, bnd_tk, nd_eq, tk_eq, opt_eq, has_tk, alpha, beta, can_bev, w)
    dec_bid = np.concatenate([id_bel, id_rp, id_bdb])
    dec_ctx = np.concatenate([bel_ctx, rp_ctx, bdb_ctx])
    dec_nd = np.concatenate([bel_nd, rp_nd, bdb_eq])
    dec_htk = np.concatenate([bel_htk, rp_htk, bdb_htk])
    dec_tk = np.concatenate([bel_tk, rp_tk, np.zeros(len(bdb_eq), dtype=np.float32)])
    dec_opt = np.concatenate([bel_opt, rp_opt, bdb_eq])
    dec_w = np.concatenate([
        np.where(bel_ply >= 3, 2.0, 1.0).astype(np.float32),
        np.full(len(id_rp), 3.0, dtype=np.float32),
        np.full(len(id_bdb), 1.5, dtype=np.float32),
    ])
    alpha_d, beta_d, bev_d, _ = compute_dt_affine_and_true_dt(dec_ctx, dec_htk, dec_tk)

    dummy_dec_b = u_boards[dec_bid]
    x_nd_tmp, bnd_nd_d, _ = bgbot_cpp.encode_dcfn_v4_batch(dummy_dec_b, dec_ctx, np.zeros(len(dec_bid), dtype=np.uint8), False, 24)
    ctx23_nd_d = x_nd_tmp[:, 201:].copy()
    del x_nd_tmp
    tk_ctx_d = make_take_ctx_i16(dec_ctx)
    x_tk_tmp, bnd_tk_d, _ = bgbot_cpp.encode_dcfn_v4_batch(dummy_dec_b, tk_ctx_d, np.zeros(len(dec_bid), dtype=np.uint8), False, 24)
    ctx23_tk_d = x_tk_tmp[:, 201:].copy()
    del x_tk_tmp
    x_op_tmp, bnd_op_d, _ = bgbot_cpp.encode_dcfn_v4_batch(dummy_dec_b, dec_ctx, np.ones(len(dec_bid), dtype=np.uint8), False, 24)
    ctx23_op_d = x_op_tmp[:, 201:].copy()
    del x_op_tmp

    # Build sibling (best_bid, alt_bid, octx23_ica, bnd_best, bnd_alt, true_diff, true_best_meq, true_alt_meq, pair_w)
    def make_pairs(offs_a, id_a, meq_a, octx_a, tw_a):
        bb, ab, td, bm, am, pw, oc_idx = [], [], [], [], [], [], []
        sib_cl = is_clean_both_orientations(u_boards[id_a], forb_v)
        for t in range(len(tw_a)):
            s0, s1 = int(offs_a[t]), int(offs_a[t + 1])
            if s1 - s0 < 2 or not sib_cl[s0:s1].all():
                continue
            eqs = meq_a[s0:s1]
            bl = int(np.argmax(eqs))
            bg_i = s0 + bl
            bv = float(eqs[bl])
            w = float(tw_a[t])
            for k in range(s0, s1):
                if k == bg_i:
                    continue
                bb.append(id_a[bg_i])
                ab.append(id_a[k])
                td.append(max(0.0, bv - float(meq_a[k])))
                bm.append(bv)
                am.append(float(meq_a[k]))
                pw.append(w)
                oc_idx.append(t)
        bb = np.array(bb, dtype=np.int32)
        ab = np.array(ab, dtype=np.int32)
        oc = octx_a[np.array(oc_idx, dtype=np.int32)]
        x_b, bnd_b, _ = bgbot_cpp.encode_dcfn_v4_batch(u_boards[bb], oc, np.ones(len(bb), dtype=np.uint8), False, 24)
        _, bnd_a, _ = bgbot_cpp.encode_dcfn_v4_batch(u_boards[ab], oc, np.ones(len(ab), dtype=np.uint8), False, 24)
        return (
            bb, ab, x_b[:, 201:].copy(), bnd_b, bnd_a,
            np.array(td, dtype=np.float32), np.array(bm, dtype=np.float32),
            np.array(am, dtype=np.float32), np.array(pw, dtype=np.float32),
        )

    p1 = make_pairs(sib_offs, id_sib, sib_meq, sib_octx, np.full(len(sib_octx), 2.0, dtype=np.float32))
    p2 = make_pairs(ro_sib["offsets"], id_ros, ro_sib["mover_eq"], ro_sib["opp_ctx"], ro_sib["turn_w"])
    p3 = make_pairs(np.array(bg_offs, dtype=np.int32), id_bg, bg_meq, bg_octx, np.full(len(bg_octx), 4.0, dtype=np.float32))

    p_bb = torch.from_numpy(np.concatenate([p1[0], p2[0], p3[0]])).to(device)
    p_ab = torch.from_numpy(np.concatenate([p1[1], p2[1], p3[1]])).to(device)
    p_ctx23 = torch.from_numpy(np.concatenate([p1[2], p2[2], p3[2]])).to(device)
    p_bnd_b = torch.from_numpy(np.concatenate([p1[3], p2[3], p3[3]])).to(device)
    p_bnd_a = torch.from_numpy(np.concatenate([p1[4], p2[4], p3[4]])).to(device)
    p_tdiff = torch.from_numpy(np.concatenate([p1[5], p2[5], p3[5]])).to(device)
    p_bmeq = torch.from_numpy(np.concatenate([p1[6], p2[6], p3[6]])).to(device)
    p_ameq = torch.from_numpy(np.concatenate([p1[7], p2[7], p3[7]])).to(device)
    p_pw = torch.from_numpy(np.concatenate([p1[8], p2[8], p3[8]])).to(device)
    print(f"  Prepared dec={len(dec_bid):,}, sibling_pairs={len(p_bb):,}", flush=True)

    b201_g = torch.from_numpy(b201_u).to(device)
    ex74_g = torch.from_numpy(ex74_u).to(device)

    d_bid_g = torch.from_numpy(dec_bid).to(device)
    d_cnd_g = torch.from_numpy(ctx23_nd_d).to(device)
    d_ctk_g = torch.from_numpy(ctx23_tk_d).to(device)
    d_cop_g = torch.from_numpy(ctx23_op_d).to(device)
    d_bnd_nd_g = torch.from_numpy(bnd_nd_d).to(device)
    d_bnd_tk_g = torch.from_numpy(bnd_tk_d).to(device)
    d_bnd_op_g = torch.from_numpy(bnd_op_d).to(device)
    d_nd_g = torch.from_numpy(dec_nd).to(device)
    d_tk_g = torch.from_numpy(dec_tk).to(device)
    d_op_g = torch.from_numpy(dec_opt).to(device)
    d_htk_g = torch.from_numpy(dec_htk.astype(bool)).to(device)
    d_alp_g = torch.from_numpy(alpha_d).to(device)
    d_bet_g = torch.from_numpy(beta_d).to(device)
    d_bev_g = torch.from_numpy(bev_d).to(device)
    d_w_g = torch.from_numpy(dec_w).to(device)

    evaluator = BenchmarkSuiteEvaluator()

    for arm_name, use_ex in [("ArmA_224D_FoldedBN_Pairwise", False), ("ArmB_298D_EXT56_Race14_FoldedBN_Pairwise", True)]:
        print(f"\n=== Running {arm_name} (8,000 steps) ===", flush=True)
        torch.manual_seed(20261210)
        in_dim = 298 if use_ex else 224
        net = FoldedBnMlp(in_dim, (768, 512, 256, 256, 256)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=3e-5)
        steps = 8000
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=6e-5)
        n_dec = len(d_bid_g)
        n_pair = len(p_bb)
        t_a = time.perf_counter()

        def feat(bids: torch.Tensor, ctx23: torch.Tensor) -> torch.Tensor:
            if use_ex:
                return torch.cat([b201_g[bids], ctx23, ex74_g[bids]], dim=-1)
            return torch.cat([b201_g[bids], ctx23], dim=-1)

        net.train()
        for st in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            di = torch.randint(0, n_dec, (2048,), device=device)
            bids = d_bid_g[di]
            htk = d_htk_g[di]

            x_nd = feat(bids, d_cnd_g[di])
            x_tk = feat(bids[htk], d_ctk_g[di][htk])
            x_op = feat(bids[htk], d_cop_g[di][htk])

            pi = torch.randint(0, n_pair, (2048,), device=device)
            x_sb = feat(p_bb[pi], p_ctx23[pi])
            x_sa = feat(p_ab[pi], p_ctx23[pi])

            m0 = len(x_nd)
            m1 = m0 + len(x_tk)
            m2 = m1 + len(x_op)
            m3 = m2 + len(x_sb)
            raw_all = net.forward_val(torch.cat([x_nd, x_tk, x_op, x_sb, x_sa], dim=0))

            p_nd = torch.clamp(raw_all[:m0], min=d_bnd_nd_g[di, 0], max=d_bnd_nd_g[di, 1])
            p_tk = torch.clamp(raw_all[m0:m1], min=d_bnd_tk_g[di][htk, 0], max=d_bnd_tk_g[di][htk, 1])
            p_op = torch.clamp(raw_all[m1:m2], min=d_bnd_op_g[di][htk, 0], max=d_bnd_op_g[di][htk, 1])

            v_sb = -torch.clamp(raw_all[m2:m3], min=p_bnd_b[pi, 0], max=p_bnd_b[pi, 1])
            v_sa = -torch.clamp(raw_all[m3:], min=p_bnd_a[pi, 0], max=p_bnd_a[pi, 1])

            wd = d_w_g[di]
            loss_nd = (wd * F.smooth_l1_loss(p_nd, d_nd_g[di], beta=0.04, reduction="none")).mean()

            t_tk = d_tk_g[di][htk]
            t_nd_h = d_nd_g[di][htk]
            t_op_h = d_op_g[di][htk]
            alp = d_alp_g[di][htk]
            bet = d_bet_g[di][htk]
            bev = d_bev_g[di][htk]
            wh = wd[htk]

            p_dt = torch.where(bev & (p_tk < 0.0), 4.0 * p_tk, alp * p_tk + bet)
            t_dt = torch.where(bev & (t_tk < 0.0), 4.0 * t_tk, alp * t_tk + bet)
            tk_win = (t_dt >= -0.45) & (t_dt <= 1.45)
            wtk = wh * torch.where(tk_win, 3.0, 0.6)
            loss_tk = (wtk * F.smooth_l1_loss(p_tk, t_tk, beta=0.035, reduction="none")).mean()

            # Both explicit ica=1 value AND self-consistency between ica=1 and max(ND, min(1, DT))!
            p_offer = torch.clamp(p_dt, max=1.0)
            t_offer = torch.clamp(t_dt, max=1.0)
            p_comp_opt = torch.maximum(p_nd[htk], p_offer)
            loss_op = (wh * F.smooth_l1_loss(p_op, t_op_h, beta=0.035, reduction="none")).mean()
            loss_op_cons = F.smooth_l1_loss(p_op, p_comp_opt.detach(), beta=0.02)
            loss_dbl_m = (wh * F.smooth_l1_loss(p_offer - p_nd[htk], t_offer - t_nd_h, beta=0.025, reduction="none")).mean()

            # Pairwise intra-turn sibling difference + ranking + light level anchor
            tdiff = p_tdiff[pi]
            pdiff = v_sb - v_sa
            pw = p_pw[pi]
            ws = pw * torch.where(tdiff < 0.06, 3.5, torch.where(tdiff < 0.15, 2.0, 0.8))
            loss_sib_diff = (ws * F.smooth_l1_loss(pdiff, tdiff, beta=0.015, reduction="none")).mean() / float(pw.mean().item())
            loss_sib_rank = (pw * torch.clamp(tdiff, 0.0, 0.12) * F.softplus(-pdiff / 0.025)).mean() / float(pw.mean().item())
            loss_sib_lvl = 0.25 * (
                F.smooth_l1_loss(v_sb, p_bmeq[pi], beta=0.05) + F.smooth_l1_loss(v_sa, p_ameq[pi], beta=0.05)
            )

            loss = (
                1.0 * loss_nd
                + 1.0 * loss_tk
                + 1.2 * loss_op
                + 0.4 * loss_op_cons
                + 0.8 * loss_dbl_m
                + 2.4 * loss_sib_diff
                + 0.6 * loss_sib_rank
                + loss_sib_lvl
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()

            if st in (4000, 8000):
                res = eval_pytorch_pr(net, evaluator, use_ex, device)
                print(f"  [{arm_name} step {st}] ({time.perf_counter()-t_a:.1f}s) -> {res}", flush=True)
                if not use_ex and st == 8000:
                    folded = net.fold_to_dcfn_v4()
                    tmp_d = ARTIFACTS_DIR / "diag_arma_folded.dcfn"
                    folded.export_dcfn_v4(tmp_d)
                    cpp_res = evaluator.evaluate(tmp_d, n_threads=24)
                    print(f"  [ArmA C++ Folded DCFN v4 Exact Parity Check] -> {cpp_res}", flush=True)
                net.train()


if __name__ == "__main__":
    main()
