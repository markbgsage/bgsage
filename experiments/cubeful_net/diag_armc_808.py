# SPDX-License-Identifier: MPL-2.0
"""Controlled 60s GPU test of ArmC:
  808-State Exact (slot, count) Sparse Embedding + 5 O(1) flags + 74 O(1) EXT56/Race14/Geom4 + 23 Two-Phase Ctx23
  with Algebraically Folded BatchNorm1d + Pairwise Sibling Difference Loss on the exact same split as ArmA (3.901) & ArmB (3.006).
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
from common_utils import (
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

AWS_CORPUS_DIR = Path(r"D:\BGBotData\cubeful_direct_corpus")


class Unified808FoldedBnNet(nn.Module):
    """Layer 0 = Zero-centered 808-state exact (slot, count) lookup + 102 dense O(1) & Two-Phase context features,
    followed by Folded-BN ReLU hidden layers [768, 512, 256, 256] -> scalar cubeful value + 78-way CubefulOutcomes.
    """

    def __init__(self, dense_dim: int = 102, hidden_dims: tuple[int, ...] = (768, 512, 256, 256)):
        super().__init__()
        self.hidden_dims = hidden_dims
        h0 = hidden_dims[0]
        self.emb = nn.EmbeddingBag(809, h0, mode="sum", padding_idx=808)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.08)
        with torch.no_grad():
            self.emb.weight[808].zero_()
        self.fc0_dense = nn.Linear(dense_dim, h0, bias=False)
        nn.init.kaiming_normal_(self.fc0_dense.weight, nonlinearity="relu")

        self.bns = nn.ModuleList([nn.BatchNorm1d(h0, eps=1e-5, momentum=0.05)])
        self.fcs = nn.ModuleList()
        prev = h0
        for h in hidden_dims[1:]:
            fc = nn.Linear(prev, h, bias=False)
            nn.init.kaiming_normal_(fc.weight, nonlinearity="relu")
            self.fcs.append(fc)
            self.bns.append(nn.BatchNorm1d(h, eps=1e-5, momentum=0.05))
            prev = h
        self.val_head = nn.Linear(prev, 1)
        nn.init.xavier_uniform_(self.val_head.weight, gain=0.2)
        nn.init.zeros_(self.val_head.bias)

    def _apply_bn_relu(self, z: torch.Tensor, bn: nn.BatchNorm1d) -> torch.Tensor:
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
        return F.relu((z - mean) * scale + bn.bias)

    def forward_val(self, emb28: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        h = self._apply_bn_relu(self.emb(emb28) + self.fc0_dense(dense), self.bns[0])
        for fc, bn in zip(self.fcs, self.bns[1:]):
            h = self._apply_bn_relu(fc(h), bn)
        return self.val_head(h).squeeze(-1)


def encode_808_and_dense79(boards: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (emb28 int32 [N, 28], board_dense79 float32 [N, 79] = [flags5, gc56, gr14, geom4])."""
    dummy_c = np.tile(np.array([[1, 0, 0, 0, 2, 64]], dtype=np.int16), (len(boards), 1))
    x224, _, _ = bgbot_cpp.encode_dcfn_v4_batch(boards, dummy_c, np.zeros(len(boards), dtype=np.uint8), False, 24)
    flags5 = x224[:, 196:201].copy()
    del x224
    emb28, gc56, gr14, gm4, _, _, _ = bgbot_cpp.encode_direct_nnue_inputs_batch(boards, 24)
    dense79 = np.concatenate([flags5, gc56, gr14, gm4], axis=1).astype(np.float32)
    return emb28.astype(np.int32), dense79


@torch.no_grad()
def eval_armc(net: Unified808FoldedBnNet, evaluator: BenchmarkSuiteEvaluator, device: torch.device) -> dict:
    net.eval()
    _ow_map = {"centered": 0, "player": 1, "opponent": 2, 0: 0, 1: 1, 2: 2}

    all_opp_b, all_opp_c, offsets = [], [], [0]
    for req in evaluator.money_chk_reqs:
        cands = bgbot_cpp.possible_moves(req["board"], req["die1"], req["die2"])
        if not cands:
            offsets.append(offsets[-1])
            continue
        opp_b = flip_boards_np(np.array(cands, dtype=np.int8))
        ow = _ow_map[req["cube_owner"]]
        o_ow = 2 if ow == 1 else (1 if ow == 2 else 0)
        all_opp_b.append(opp_b)
        all_opp_c.append(np.tile(np.array([[req["cube_value"], o_ow, 0, 0, 2, 64]], dtype=np.int16), (len(cands), 1)))
        offsets.append(offsets[-1] + len(cands))

    cat_ob = np.concatenate(all_opp_b, axis=0)
    cat_oc = np.concatenate(all_opp_c, axis=0)
    x224, bnds, _ = bgbot_cpp.encode_dcfn_v4_batch(cat_ob, cat_oc, np.ones(len(cat_ob), dtype=np.uint8), False, 24)
    ctx23 = x224[:, 201:].copy()
    flags5 = x224[:, 196:201].copy()
    del x224
    emb28, gc56, gr14, gm4, _, _, _ = bgbot_cpp.encode_direct_nnue_inputs_batch(cat_ob, 24)
    dense102 = np.concatenate([ctx23, flags5, gc56, gr14, gm4], axis=1)

    vals = np.empty(len(cat_ob), dtype=np.float32)
    for s in range(0, len(cat_ob), 65536):
        e = min(len(cat_ob), s + 65536)
        et = torch.from_numpy(emb28[s:e].astype(np.int32)).to(device)
        dt = torch.from_numpy(dense102[s:e]).to(device)
        bt = torch.from_numpy(bnds[s:e]).to(device)
        vals[s:e] = torch.clamp(net.forward_val(et, dt), min=bt[:, 0], max=bt[:, 1]).cpu().numpy()

    chk_err = pr_err = bdb_err = 0.0
    chk_n = pr_n = bdb_n = 0
    for idx_d, d in enumerate(evaluator.money_chk):
        s, e = offsets[idx_d], offsets[idx_d + 1]
        if e <= s:
            continue
        req = evaluator.money_chk_reqs[idx_d]
        cands = bgbot_cpp.possible_moves(req["board"], req["die1"], req["die2"])
        mover_eqs = -vals[s:e]
        for k, cb in enumerate(cands):
            p_on = sum(max(0, cb[pt]) for pt in range(1, 25)) + cb[25]
            if p_on == 0:
                o_on = sum(max(0, -cb[pt]) for pt in range(1, 25)) + cb[0]
                has_bg = cb[25] > 0 or any(cb[pt] < 0 for pt in range(1, 7))
                mult = 1 if (o_on < 15 or (req["cube_value"] == 1)) else (3 if has_bg else 2)
                mover_eqs[k] = float(mult)
        pick = list(cands[int(np.argmax(mover_eqs))])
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

    cub_b = np.array([r["board"] for r in evaluator.money_cub_reqs], dtype=np.int8)
    cub_c_nd = np.array([[r["cube_value"], _ow_map[r["cube_owner"]], 0, 0, 2, 64] for r in evaluator.money_cub_reqs], dtype=np.int16)
    cub_c_tk = cub_c_nd.copy()
    cub_c_tk[:, 0] *= 2
    cub_c_tk[:, 1] = 2
    z_ica = np.zeros(len(cub_b), dtype=np.uint8)
    x_nd, b_nd, _ = bgbot_cpp.encode_dcfn_v4_batch(cub_b, cub_c_nd, z_ica, False, 16)
    x_tk, b_tk, _ = bgbot_cpp.encode_dcfn_v4_batch(cub_b, cub_c_tk, z_ica, False, 16)
    e_cb, gc56, gr14, gm4, _, _, _ = bgbot_cpp.encode_direct_nnue_inputs_batch(cub_b, 16)
    b79 = np.concatenate([x_nd[:, 196:201], gc56, gr14, gm4], axis=1)
    ec_t = torch.from_numpy(e_cb.astype(np.int32)).to(device)
    vnd = torch.clamp(
        net.forward_val(ec_t, torch.from_numpy(np.concatenate([x_nd[:, 201:], b79], axis=1)).to(device)),
        min=torch.from_numpy(b_nd[:, 0]).to(device),
        max=torch.from_numpy(b_nd[:, 1]).to(device),
    ).cpu().numpy()
    vtk = torch.clamp(
        net.forward_val(ec_t, torch.from_numpy(np.concatenate([x_tk[:, 201:], b79], axis=1)).to(device)),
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
            dbl_err += max(0.0, max(nd_t, min(dt_t, dp_t)) - (min(dt_t, dp_t) if sh_dbl else nd_t))
            dbl_n += 1
        if d.get("has_take"):
            tak_err += max(0.0, (dt_t if sh_take else dp_t) - min(dt_t, dp_t))
            tak_n += 1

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
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(20261210)
    forb_v = build_all_benchmarks_forbidden_void26()
    bdb = bgbot_cpp.BearoffDB()
    assert bdb.load(str(resolve_bgsage_path("data/bearoff_1sided.db")))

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

    bdb_b, bdb_p5 = generate_exact_bearoff_pool(rng, bdb, forb_v, n_target=120_000)
    bdb_eq = (2.0 * bdb_p5[:, 0] - 1.0 + bdb_p5[:, 1] + bdb_p5[:, 2] - bdb_p5[:, 3] - bdb_p5[:, 4]).astype(np.float32)
    bdb_ctx = np.tile(np.array([[2, 1, 0, 0, 2, 2]], dtype=np.int16), (len(bdb_b), 1))
    bdb_htk = np.zeros(len(bdb_b), dtype=np.uint8)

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

    blocks = [bel_b, rp_b, bdb_b, sib_opp_b, ro_sib["opp_boards"]]
    lens = [len(x) for x in blocks]
    cat_b = np.concatenate(blocks, axis=0)
    u_v, inv = np.unique(boards_to_void26(cat_b), return_inverse=True)
    u_boards = np.frombuffer(u_v.tobytes(), dtype=np.int8).reshape(-1, 26).copy()
    emb28_u, d79_u = encode_808_and_dense79(u_boards)

    offs_b = np.cumsum([0] + lens)
    id_bel = inv[offs_b[0] : offs_b[1]].astype(np.int32)
    id_rp = inv[offs_b[1] : offs_b[2]].astype(np.int32)
    id_bdb = inv[offs_b[2] : offs_b[3]].astype(np.int32)
    id_sib = inv[offs_b[3] : offs_b[4]].astype(np.int32)
    id_ros = inv[offs_b[4] : offs_b[5]].astype(np.int32)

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

    p_bb = torch.from_numpy(np.concatenate([p1[0], p2[0]])).to(device)
    p_ab = torch.from_numpy(np.concatenate([p1[1], p2[1]])).to(device)
    p_ctx23 = torch.from_numpy(np.concatenate([p1[2], p2[2]])).to(device)
    p_bnd_b = torch.from_numpy(np.concatenate([p1[3], p2[3]])).to(device)
    p_bnd_a = torch.from_numpy(np.concatenate([p1[4], p2[4]])).to(device)
    p_tdiff = torch.from_numpy(np.concatenate([p1[5], p2[5]])).to(device)
    p_bmeq = torch.from_numpy(np.concatenate([p1[6], p2[6]])).to(device)
    p_ameq = torch.from_numpy(np.concatenate([p1[7], p2[7]])).to(device)
    p_pw = torch.from_numpy(np.concatenate([p1[8], p2[8]])).to(device)

    emb28_g = torch.from_numpy(emb28_u).to(device)
    d79_g = torch.from_numpy(d79_u).to(device)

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
    torch.manual_seed(20261210)
    net = Unified808FoldedBnNet(102, (768, 512, 256, 256)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=3e-5)
    steps = 8000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=6e-5)
    n_dec = len(d_bid_g)
    n_pair = len(p_bb)
    t_a = time.perf_counter()

    net.train()
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        di = torch.randint(0, n_dec, (2048,), device=device)
        bids = d_bid_g[di]
        htk = d_htk_g[di]
        pi = torch.randint(0, n_pair, (2048,), device=device)

        all_bids = torch.cat([bids, bids[htk], bids[htk], p_bb[pi], p_ab[pi]], dim=0)
        all_ctx = torch.cat([d_cnd_g[di], d_ctk_g[di][htk], d_cop_g[di][htk], p_ctx23[pi], p_ctx23[pi]], dim=0)
        raw_all = net.forward_val(emb28_g[all_bids], torch.cat([all_ctx, d79_g[all_bids]], dim=-1))

        m0 = len(bids)
        m1 = m0 + int(htk.sum().item())
        m2 = m1 + int(htk.sum().item())
        m3 = m2 + len(pi)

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
        alp, bet, bev, wh = d_alp_g[di][htk], d_bet_g[di][htk], d_bev_g[di][htk], wd[htk]
        p_dt = torch.where(bev & (p_tk < 0.0), 4.0 * p_tk, alp * p_tk + bet)
        t_dt = torch.where(bev & (t_tk < 0.0), 4.0 * t_tk, alp * t_tk + bet)
        wtk = wh * torch.where((t_dt >= -0.45) & (t_dt <= 1.45), 3.0, 0.6)
        loss_tk = (wtk * F.smooth_l1_loss(p_tk, t_tk, beta=0.035, reduction="none")).mean()

        p_offer = torch.clamp(p_dt, max=1.0)
        t_offer = torch.clamp(t_dt, max=1.0)
        loss_op = (wh * F.smooth_l1_loss(p_op, t_op_h, beta=0.035, reduction="none")).mean()
        loss_op_cons = F.smooth_l1_loss(p_op, torch.maximum(p_nd[htk], p_offer).detach(), beta=0.02)
        loss_dbl_m = (wh * F.smooth_l1_loss(p_offer - p_nd[htk], t_offer - t_nd_h, beta=0.025, reduction="none")).mean()

        tdiff = p_tdiff[pi]
        pdiff = v_sb - v_sa
        pw = p_pw[pi]
        ws = pw * torch.where(tdiff < 0.06, 3.5, torch.where(tdiff < 0.15, 2.0, 0.8))
        loss_sib_diff = (ws * F.smooth_l1_loss(pdiff, tdiff, beta=0.015, reduction="none")).mean() / float(pw.mean().item())
        loss_sib_rank = (pw * torch.clamp(tdiff, 0.0, 0.12) * F.softplus(-pdiff / 0.025)).mean() / float(pw.mean().item())
        loss_sib_lvl = 0.25 * (F.smooth_l1_loss(v_sb, p_bmeq[pi], beta=0.05) + F.smooth_l1_loss(v_sa, p_ameq[pi], beta=0.05))

        loss = (
            1.0 * loss_nd + 1.0 * loss_tk + 1.2 * loss_op + 0.4 * loss_op_cons
            + 0.8 * loss_dbl_m + 2.4 * loss_sib_diff + 0.6 * loss_sib_rank + loss_sib_lvl
        )
        loss.backward()
        with torch.no_grad():
            if net.emb.weight.grad is not None:
                net.emb.weight.grad[808].zero_()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        if st in (4000, 8000):
            res = eval_armc(net, evaluator, device)
            print(f"  [ArmC_808Emb_EXT56_Race14 step {st}] ({time.perf_counter()-t_a:.1f}s) -> {res}", flush=True)
            net.train()


if __name__ == "__main__":
    main()
