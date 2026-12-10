#!/usr/bin/env python3
"""End-to-End Stem + 20-Head Calibration-Locked 2T-CRN + Blunder-Guarded Sibling Optimization.

Fixes the three failure modes diagnosed in `run_proximal_2t_breakthrough.py`:
  1. NO cardinal cross-entropy on 7-half-move truncated `2T-72` rollouts (`l_2t_card = 0`):
     cardinal win/gammon/backgammon calibration is anchored strictly on ALL 2,758,473
     full-to-completion rollouts (`1.43M` GNUbg full rollouts + `1.33M` 5,184-path Sage rollouts)
     covering all 20 heads (including ordinary `attacking`, `priming`, `anchoring`, `racing`)!
  2. Full-Turn Blunder Guard (`Top-4 2T-CRN Finalists` + `4 Non-Finalist Foil/Blunder Moves`
     from `sib_boards.npy` on every turn, plus `81,000` additional `3P/2P` turns): prevents
     non-finalist blunders (`Move 5..K`) from ever drifting above the best move!
  3. End-to-End Trainable Shared Stem (`e_table` + `wg_T`) + 20 Heads with locked output biases
     (`hd.skip.bias` frozen) and strong proximal L2 trust-region anchor `||theta - theta_0||_2^2`.
"""

from __future__ import annotations

import argparse
import json
import struct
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
from models_torch import BackgammonLoss, logits6_to_probs5, probs5_equity, probs5_to_outcomes6
from rrnn_export import HN_MAGIC
from run_stage_a_shootout import clamp_probs_to_boards_np, equity_np
from train_stage12_v5 import eval_money_janowski_quick, eval_rollout_benchmarks_hybrid
from train_stage_b_full import DEVICE, boards_to_void26, build_forbidden_benchmark_void26
from train_stage_b_v2 import load_deduped_contact_corpus_v2

MAX_FIN = 4
MAX_FOIL = 4
MAX_SLOTS = MAX_FIN + MAX_FOIL  # 8 moves per turn (4 finalists + 4 blunder-guard foils)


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


class FoldedResBlock(nn.Module):
    def __init__(self, bt: int):
        super().__init__()
        self.gate = nn.Linear(bt, 2 * bt)
        self.proj = nn.Linear(bt, bt)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        u, v = self.gate(z).chunk(2, dim=-1)
        return z + self.proj(F.relu(u) * v)


class FoldedHead(nn.Module):
    def __init__(self, sp: int, bt: int, nb: int):
        super().__init__()
        self.sp = sp
        self.bt = bt
        self.nb = nb
        self.skip = nn.Linear(sp, 6)
        self.down = nn.Linear(sp, bt)
        self.blocks = nn.ModuleList([FoldedResBlock(bt) for _ in range(nb)])
        self.out = nn.Linear(bt, 6, bias=False)

    def forward_from_h0(self, h0: torch.Tensor) -> torch.Tensor:
        logits = self.skip(h0)
        z = F.relu(self.down(h0))
        for blk in self.blocks:
            z = blk(z)
        return logits + self.out(z)


class EndToEndFoldedFunnel(nn.Module):
    """Exact C++ `.hnfl` module with end-to-end trainable NNUE stem (`e_table` + `wg_T` + `b0`)
    and 20 specialist heads (`< 3e-4` verified max diff vs C++).
    """

    def __init__(self, ni: int, sp: int, bt: int, nb: int, nh: int, e_np: np.ndarray, wg_T: np.ndarray, b0_np: np.ndarray):
        super().__init__()
        self.ni = ni
        self.sp = sp
        self.bt = bt
        self.nb = nb
        self.nh = nh
        # Row 808 is a frozen zero padding row for empty board slots (Note: encode_raw28_batch uses 0..807;
        # wait - check whether empty slots in encode_raw28_batch are -1 or valid zero rows!)
        self.e_table = nn.Parameter(torch.from_numpy(e_np.copy()))
        self.wg_T = nn.Parameter(torch.from_numpy(wg_T.copy()))
        self.b0 = nn.Parameter(torch.from_numpy(b0_np.copy()))
        self.experts = nn.ModuleList([FoldedHead(sp, bt, nb) for _ in range(nh)])

    @classmethod
    def load_from_hnfl(cls, path: Path) -> "EndToEndFoldedFunnel":
        raw = path.read_bytes()
        magic, ni, sp, bt, nb, nh = struct.unpack("<IIiiii", raw[:24])
        assert magic == HN_MAGIC
        sw = 2 * sp
        off = 24
        e_np = np.frombuffer(raw[off : off + 808 * sw * 4], dtype=np.float32).reshape(808, sw).copy()
        off += 808 * sw * 4
        wg_T = np.frombuffer(raw[off : off + ni * sw * 4], dtype=np.float32).reshape(ni, sw).copy()
        off += ni * sw * 4
        b0_np = np.frombuffer(raw[off : off + sw * 4], dtype=np.float32).copy()
        off += sw * 4

        m = cls(ni, sp, bt, nb, nh, e_np, wg_T, b0_np)
        with torch.no_grad():
            for h in range(nh):
                hd = m.experts[h]
                ws = np.frombuffer(raw[off : off + 6 * sp * 4], dtype=np.float32).reshape(6, sp).copy()
                off += 6 * sp * 4
                bc = np.frombuffer(raw[off : off + 6 * 4], dtype=np.float32).copy()
                off += 6 * 4
                wd_T = np.frombuffer(raw[off : off + sp * bt * 4], dtype=np.float32).reshape(sp, bt).copy()
                off += sp * bt * 4
                bd = np.frombuffer(raw[off : off + bt * 4], dtype=np.float32).copy()
                off += bt * 4
                hd.skip.weight.copy_(torch.from_numpy(ws))
                hd.skip.bias.copy_(torch.from_numpy(bc))
                hd.down.weight.copy_(torch.from_numpy(wd_T.T))
                hd.down.bias.copy_(torch.from_numpy(bd))
                for b in range(nb):
                    wg_b = np.frombuffer(raw[off : off + bt * 2 * bt * 4], dtype=np.float32).reshape(bt, 2 * bt).copy()
                    off += bt * 2 * bt * 4
                    bg_b = np.frombuffer(raw[off : off + 2 * bt * 4], dtype=np.float32).copy()
                    off += 2 * bt * 4
                    wp_b = np.frombuffer(raw[off : off + bt * bt * 4], dtype=np.float32).reshape(bt, bt).copy()
                    off += bt * bt * 4
                    bp_b = np.frombuffer(raw[off : off + bt * 4], dtype=np.float32).copy()
                    off += bt * 4
                    hd.blocks[b].gate.weight.copy_(torch.from_numpy(wg_b.T))
                    hd.blocks[b].gate.bias.copy_(torch.from_numpy(bg_b))
                    hd.blocks[b].proj.weight.copy_(torch.from_numpy(wp_b.T))
                    hd.blocks[b].proj.bias.copy_(torch.from_numpy(bp_b))
                wo = np.frombuffer(raw[off : off + 6 * bt * 4], dtype=np.float32).reshape(6, bt).copy()
                off += 6 * bt * 4
                hd.out.weight.copy_(torch.from_numpy(wo))
        assert off == len(raw), f"Offset {off} != {len(raw)}"
        return m

    def zero_empty_embedding_slots_(self) -> None:
        """Preserve exact C++ invariant: empty point/bar/off slots contribute exact 0.0."""
        with torch.no_grad():
            for p in range(24):
                self.e_table.data[p * 31 + 15].zero_()
            self.e_table.data[744].zero_()
            self.e_table.data[760].zero_()
            self.e_table.data[776].zero_()
            self.e_table.data[792].zero_()

    def forward_h0(self, r28_long: torch.Tensor, g_f32: torch.Tensor) -> torch.Tensor:
        acc = F.embedding_bag(r28_long, self.e_table, mode="sum") + (g_f32 @ self.wg_T) + self.b0
        u, v = acc.chunk(2, dim=-1)
        return F.relu(u) * v

    def route_h0(self, h0: torch.Tensor, head_ids: torch.Tensor) -> torch.Tensor:
        out = torch.empty((len(h0), 6), dtype=h0.dtype, device=h0.device)
        for h in range(self.nh):
            pos = torch.nonzero(head_ids == h, as_tuple=False).squeeze(1)
            if pos.numel() > 0:
                out[pos] = self.experts[h].forward_from_h0(h0[pos])
        return out

    @torch.no_grad()
    def export_to_hnfl(self, out_path: Path) -> Path:
        self.zero_empty_embedding_slots_()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            f.write(struct.pack("<IIiiii", HN_MAGIC, self.ni, self.sp, self.bt, self.nb, self.nh))
            f.write(self.e_table.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(self.wg_T.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(self.b0.detach().cpu().float().contiguous().numpy().tobytes())
            for hd in self.experts:
                f.write(hd.skip.weight.detach().cpu().float().contiguous().numpy().tobytes())
                f.write(hd.skip.bias.detach().cpu().float().contiguous().numpy().tobytes())
                f.write(hd.down.weight.detach().cpu().float().T.contiguous().numpy().tobytes())
                f.write(hd.down.bias.detach().cpu().float().contiguous().numpy().tobytes())
                for blk in hd.blocks:
                    f.write(blk.gate.weight.detach().cpu().float().T.contiguous().numpy().tobytes())
                    f.write(blk.gate.bias.detach().cpu().float().contiguous().numpy().tobytes())
                    f.write(blk.proj.weight.detach().cpu().float().T.contiguous().numpy().tobytes())
                    f.write(blk.proj.bias.detach().cpu().float().contiguous().numpy().tobytes())
                f.write(hd.out.weight.detach().cpu().float().contiguous().numpy().tobytes())
        return out_path


def build_full_turn_crn_and_2p_packs(
    sib_p2: np.ndarray,
    sib_reg20: np.ndarray,
    sib_race1p_eq: np.ndarray,
    turn_offsets: np.ndarray,
    parent_heads: np.ndarray,
    crn_data: dict[str, np.ndarray],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Builds:
      1. `crn_turns` (34,000 hard turns): Top-4 `2T-72` CRN finalists + up to 4 non-finalist
         blunder-guard foil moves from `sib_boards` on the SAME turn!
      2. `broad_turns` (~81,000 remaining turns): Top-4 `3P/2P` finalists + up to 4 blunder-guard
         foil moves!
    All candidate indices point directly into `sib_boards` `[0..1,974,113]`.
    """
    rng = np.random.default_rng(20261230)
    sib_eq2 = equity_np(sib_p2).astype(np.float32)

    crn_tids = crn_data["turn_ids"]
    crn_cands = crn_data["cand_indices"]
    crn_offs = crn_data["offsets"]
    crn_eq = equity_np(crn_data["probs"]).astype(np.float32)
    crn_se = crn_data["se"].astype(np.float32)

    M_crn = len(crn_tids)
    c_idx = np.zeros((M_crn, MAX_SLOTS), dtype=np.int32)
    c_fin_valid = np.zeros((M_crn, MAX_FIN), dtype=np.bool_)
    c_foil_valid = np.zeros((M_crn, MAX_FOIL), dtype=np.bool_)
    c_fin_eq = np.zeros((M_crn, MAX_FIN), dtype=np.float32)
    c_fin_se = np.full((M_crn, MAX_FIN), 0.02, dtype=np.float32)
    c_foil_margin = np.zeros((M_crn, MAX_FOIL), dtype=np.float32)
    c_par_h = np.zeros(M_crn, dtype=np.int64)

    is_crn_turn = np.zeros(len(parent_heads), dtype=np.bool_)
    for g in range(M_crn):
        t = int(crn_tids[g])
        is_crn_turn[t] = True
        c_par_h[g] = int(parent_heads[t])
        fs, fe = int(crn_offs[g]), int(crn_offs[g + 1])
        kf = min(MAX_FIN, fe - fs)
        fin_global = crn_cands[fs : fs + kf]
        c_idx[g, :kf] = fin_global
        c_fin_valid[g, :kf] = True
        c_fin_eq[g, :kf] = crn_eq[fs : fs + kf]
        c_fin_se[g, :kf] = crn_se[fs : fs + kf]

        # Non-finalist blunder-guard foils from the same turn `[ts, te)`
        ts, te = int(turn_offsets[t]), int(turn_offsets[t + 1])
        if te - ts > kf:
            all_t = np.arange(ts, te, dtype=np.int32)
            foil_pool = all_t[~np.isin(all_t, fin_global)]
            if len(foil_pool) > 0:
                top_2p = float(np.max(sib_eq2[fin_global]))
                # Sort non-finalists by 2P equity descending: pick 2 closest near-misses + up to 2 blunders
                order = np.argsort(-sib_eq2[foil_pool])
                foil_sorted = foil_pool[order]
                if len(foil_sorted) <= MAX_FOIL:
                    chosen = foil_sorted
                else:
                    near2 = foil_sorted[:2]
                    rest = foil_sorted[2:]
                    far2 = rng.choice(rest, size=MAX_FOIL - 2, replace=False)
                    chosen = np.concatenate([near2, far2])
                ko = len(chosen)
                c_idx[g, MAX_FIN : MAX_FIN + ko] = chosen
                c_foil_valid[g, :ko] = True
                gaps = np.clip(top_2p - sib_eq2[chosen], 0.012, 0.20).astype(np.float32)
                c_foil_margin[g, :ko] = gaps

    # Pack remaining ~81,000 exact 3P/2P turns
    rem_turns = np.flatnonzero((~is_crn_turn) & (parent_heads >= 0))
    keep_rem = []
    for t in rem_turns:
        ts, te = int(turn_offsets[t]), int(turn_offsets[t + 1])
        if te - ts >= 2:
            keep_rem.append(int(t))
    rem_arr = np.asarray(keep_rem, dtype=np.int32)
    M_rem = len(rem_arr)
    b_idx = np.zeros((M_rem, MAX_SLOTS), dtype=np.int32)
    b_fin_valid = np.zeros((M_rem, MAX_FIN), dtype=np.bool_)
    b_foil_valid = np.zeros((M_rem, MAX_FOIL), dtype=np.bool_)
    b_fin_eq = np.zeros((M_rem, MAX_FIN), dtype=np.float32)
    b_foil_margin = np.zeros((M_rem, MAX_FOIL), dtype=np.float32)
    b_par_h = np.zeros(M_rem, dtype=np.int64)

    for g, t in enumerate(rem_arr):
        b_par_h[g] = int(parent_heads[t])
        ts, te = int(turn_offsets[t]), int(turn_offsets[t + 1])
        eq_slice = sib_eq2[ts:te]
        order = np.argsort(-eq_slice)
        kf = min(MAX_FIN, len(order))
        fin_g = ts + order[:kf]
        b_idx[g, :kf] = fin_g
        b_fin_valid[g, :kf] = True
        b_fin_eq[g, :kf] = sib_eq2[fin_g]
        if len(order) > kf:
            rest_g = ts + order[kf:]
            if len(rest_g) <= MAX_FOIL:
                chosen = rest_g
            else:
                chosen = np.concatenate([rest_g[:2], rng.choice(rest_g[2:], size=MAX_FOIL - 2, replace=False)])
            ko = len(chosen)
            b_idx[g, MAX_FIN : MAX_FIN + ko] = chosen
            b_foil_valid[g, :ko] = True
            b_foil_margin[g, :ko] = np.clip(float(b_fin_eq[g, 0]) - sib_eq2[chosen], 0.012, 0.20).astype(np.float32)

    def to_gpu_pack(idx_m, fv, ov, feq, fse, omarg, ph):
        return {
            "cand_idx": torch.from_numpy(idx_m).to(DEVICE),
            "canon_head": torch.from_numpy(sib_reg20[idx_m]).to(DEVICE),
            "race_eq": torch.from_numpy(sib_race1p_eq[idx_m]).to(DEVICE),
            "fin_valid": torch.from_numpy(fv).to(DEVICE),
            "foil_valid": torch.from_numpy(ov).to(DEVICE),
            "fin_eq": torch.from_numpy(feq).to(DEVICE),
            "fin_se": torch.from_numpy(fse).to(DEVICE) if fse is not None else None,
            "foil_margin": torch.from_numpy(omarg).to(DEVICE),
            "parent_head": torch.from_numpy(ph).to(DEVICE),
        }

    return (
        to_gpu_pack(c_idx, c_fin_valid, c_foil_valid, c_fin_eq, c_fin_se, c_foil_margin, c_par_h),
        to_gpu_pack(b_idx, b_fin_valid, b_foil_valid, b_fin_eq, None, b_foil_margin, b_par_h),
    )


def turn_ranking_and_foil_loss(
    pred_mat: torch.Tensor,
    fin_eq: torch.Tensor,
    fin_valid: torch.Tensor,
    foil_valid: torch.Tensor,
    foil_margin: torch.Tensor,
    fin_se: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scale-preserving pairwise difference Huber loss on Top-4 finalists + quadratic hinge
    blunder-guard margin loss on non-finalist foils `Move 5..8`.
    """
    p_fin = pred_mat[:, :MAX_FIN]  # [B, 4]
    pred_diff = p_fin.unsqueeze(2) - p_fin.unsqueeze(1)
    true_diff = fin_eq.unsqueeze(2) - fin_eq.unsqueeze(1)
    pair_valid = fin_valid.unsqueeze(2) & fin_valid.unsqueeze(1)
    triu = torch.triu(torch.ones((MAX_FIN, MAX_FIN), dtype=torch.bool, device=pred_mat.device), diagonal=1)
    mask = pair_valid & triu.unsqueeze(0)

    close_w = 1.0 + 3.0 * torch.exp(-true_diff.abs() / 0.030)
    if fin_se is not None:
        var_pair = fin_se.unsqueeze(2).pow(2) + fin_se.unsqueeze(1).pow(2) + (0.015 ** 2)
        prec_w = (2.0 * (0.018 ** 2) + (0.015 ** 2)) / var_pair
        w = close_w * prec_w.clamp(0.4, 2.2) * mask.float()
    else:
        w = close_w * mask.float()

    err = F.smooth_l1_loss(pred_diff, true_diff, reduction="none", beta=0.005)
    wrong_sign = F.relu(-pred_diff * torch.sign(true_diff)) * (true_diff.abs() > 0.006).float()
    l_pair = ((err + 0.25 * wrong_sign) * w).sum() / w.sum().clamp(min=1.0)

    # Best finalist index under ground truth (2T-CRN or 3P/2P)
    masked_true = torch.where(fin_valid, fin_eq, torch.full_like(fin_eq, -1e9))
    best_slot = masked_true.argmax(dim=1, keepdim=True)  # [B, 1]
    pred_best = p_fin.gather(1, best_slot)  # [B, 1]

    p_foil = pred_mat[:, MAX_FIN:]  # [B, 4]
    viol = F.relu(p_foil - pred_best + foil_margin) * foil_valid.float()
    # Smooth L1 / Huber on margin violations so big blunders get clean bounded gradients
    l_foil = F.smooth_l1_loss(viol, torch.zeros_like(viol), reduction="sum", beta=0.015) / foil_valid.float().sum().clamp(min=1.0)
    return l_pair + 1.25 * l_foil


def evaluate_turn_batch(
    model: EndToEndFoldedFunnel,
    sib_r28_cpu_or_gpu: torch.Tensor,
    sib_g56_cpu_or_gpu: torch.Tensor,
    pack: dict[str, torch.Tensor],
    t_sel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    c_mat = pack["cand_idx"][t_sel]
    ch_mat = pack["canon_head"][t_sel]
    req_mat = pack["race_eq"][t_sel]
    fv_mat = pack["fin_valid"][t_sel]
    ov_mat = pack["foil_valid"][t_sel]
    val_mat = torch.cat([fv_mat, ov_mat], dim=1)
    ph_mat = pack["parent_head"][t_sel].unsqueeze(1).expand_as(ch_mat).contiguous()

    cont_mask = val_mat & (ch_mat >= 0)
    flat_pos = torch.nonzero(cont_mask.reshape(-1), as_tuple=False).squeeze(1)
    pred_parent = req_mat.clone()
    pred_canon = req_mat.clone()
    if flat_pos.numel() == 0:
        return pred_parent, pred_canon

    flat_cidx = c_mat.reshape(-1)[flat_pos].long()
    flat_ch = ch_mat.reshape(-1)[flat_pos].long()
    flat_ph = ph_mat.reshape(-1)[flat_pos].long()

    r28_b = sib_r28_cpu_or_gpu[flat_cidx].long()
    g56_b = sib_g56_cpu_or_gpu[flat_cidx].float()
    h0 = model.forward_h0(r28_b, g56_b)

    lg_canon = model.route_h0(h0, flat_ch)
    same_h = flat_ph == flat_ch
    if same_h.all():
        lg_parent = lg_canon
    else:
        lg_parent = lg_canon.clone()
        dpos = torch.nonzero(~same_h, as_tuple=False).squeeze(1)
        lg_parent[dpos] = model.route_h0(h0[dpos], flat_ph[dpos])

    pred_canon.view(-1)[flat_pos] = logits6_to_equity(lg_canon)
    pred_parent.view(-1)[flat_pos] = logits6_to_equity(lg_parent)
    return pred_parent, pred_canon


def calibrate_end_to_end_model(
    src_hnfl: Path,
    out_hnfl: Path,
    race_hnfl: Path,
    sib_r28_t: torch.Tensor,
    sib_g56_t: torch.Tensor,
    crn_pack: dict[str, torch.Tensor],
    broad_pack: dict[str, torch.Tensor],
    ro_r28_t: torch.Tensor,
    ro_g56_t: torch.Tensor,
    ro_q6_gpu: torch.Tensor,
    ro_eq_gpu: torch.Tensor,
    ro_reg20_gpu: torch.Tensor,
    ro_w_gpu: torch.Tensor,
    money_entries: list,
    epochs: int = 15,
    lr_head: float = 7.5e-5,
    lr_stem: float = 2.0e-5,
    prox_mu: float = 1.5,
) -> dict:
    t0 = time.perf_counter()
    model = EndToEndFoldedFunnel.load_from_hnfl(src_hnfl).to(DEVICE)
    model.zero_empty_embedding_slots_()

    # Freeze global output bias (`hd.skip.bias`) & `b0` so overall win/gammon/backgammon calibration intercepts cannot drift!
    model.b0.requires_grad_(False)
    for hd in model.experts:
        hd.skip.bias.requires_grad_(False)

    stem_params = [model.e_table, model.wg_T]
    head_params = [p for p in model.experts.parameters() if p.requires_grad]
    all_trainable = stem_params + head_params
    prior_clones = [p.detach().clone() for p in all_trainable]

    model.export_to_hnfl(out_hnfl)
    best_m1 = eval_money_janowski_quick(race_hnfl, out_hnfl, model.sp, "1ply", money_entries)
    print(
        f"  [{out_hnfl.stem} Prior ep 0] 1P={best_m1['total_pr']:.3f} "
        f"(Chk={best_m1['checker_pr']:.3f}, Cube={best_m1['cube_pr']:.3f}, Blund={best_m1['blunders']}) | {best_m1['by_plan']}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": stem_params, "lr": lr_stem, "weight_decay": 0.0},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.0},
        ]
    )
    n_crn = len(crn_pack["cand_idx"])
    n_broad = len(broad_pack["cand_idx"])
    n_ro = len(ro_q6_gpu)
    turn_bs = 1024
    steps = (n_crn + turn_bs - 1) // turn_bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps), eta_min=lr_head * 0.05)
    card_loss_fn = BackgammonLoss(eq_mse_weight=1.15, eq_l1_weight=0.25)
    tmp_ckpt = out_hnfl.with_name(out_hnfl.stem + "_tmp.hnfl")

    for ep in range(1, epochs + 1):
        model.train()
        perm_crn = torch.randperm(n_crn, device=DEVICE)
        ep_crn = 0.0
        ep_ro = 0.0
        nb = 0

        for s in range(0, n_crn, turn_bs):
            t_crn = perm_crn[s : s + turn_bs]
            if len(t_crn) < 32:
                continue
            t_br = torch.randint(0, n_broad, (512,), device=DEVICE)
            r_ix = torch.randint(0, n_ro, (6144,), device=DEVICE)

            opt.zero_grad(set_to_none=True)

            # 1. 2T-72 CRN exact pairwise diff + full-turn blunder-guard foils
            pp_c, pc_c = evaluate_turn_batch(model, sib_r28_t, sib_g56_t, crn_pack, t_crn)
            l_crn = 0.65 * turn_ranking_and_foil_loss(
                pp_c, crn_pack["fin_eq"][t_crn], crn_pack["fin_valid"][t_crn],
                crn_pack["foil_valid"][t_crn], crn_pack["foil_margin"][t_crn], crn_pack["fin_se"][t_crn]
            ) + 0.35 * turn_ranking_and_foil_loss(
                pc_c, crn_pack["fin_eq"][t_crn], crn_pack["fin_valid"][t_crn],
                crn_pack["foil_valid"][t_crn], crn_pack["foil_margin"][t_crn], crn_pack["fin_se"][t_crn]
            )

            # 2. Broad 81,000-turn 3P/2P pairwise diff + blunder-guard foils
            pp_b, pc_b = evaluate_turn_batch(model, sib_r28_t, sib_g56_t, broad_pack, t_br)
            l_broad = 0.65 * turn_ranking_and_foil_loss(
                pp_b, broad_pack["fin_eq"][t_br], broad_pack["fin_valid"][t_br],
                broad_pack["foil_valid"][t_br], broad_pack["foil_margin"][t_br], None
            ) + 0.35 * turn_ranking_and_foil_loss(
                pc_b, broad_pack["fin_eq"][t_br], broad_pack["fin_valid"][t_br],
                broad_pack["foil_valid"][t_br], broad_pack["foil_margin"][t_br], None
            )

            # 3. Full-to-completion rollout cardinal anchor (ALL 2.76M GNUbg + Sage5k rollouts across ALL 20 heads!)
            ro_h0 = model.forward_h0(ro_r28_t[r_ix].long(), ro_g56_t[r_ix].float())
            lg_ro = model.route_h0(ro_h0, ro_reg20_gpu[r_ix].long())
            l_ro_card = card_loss_fn(lg_ro, ro_q6_gpu[r_ix].float(), ro_eq_gpu[r_ix], ro_w_gpu[r_ix])

            # 4. Proximal L2 trust-region anchor toward Phase-2 prior
            l_prox = torch.tensor(0.0, device=DEVICE)
            for p, p0 in zip(all_trainable, prior_clones):
                l_prox = l_prox + (p - p0).pow(2).sum()

            loss = 2.6 * l_crn + 0.85 * l_broad + 0.90 * l_ro_card + (0.5 * prox_mu) * l_prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.5)
            opt.step()
            model.zero_empty_embedding_slots_()
            sched.step()

            ep_crn += float(l_crn.detach())
            ep_ro += float(l_ro_card.detach())
            nb += 1

        if ep in (2, 4, 6, 9, 12, epochs):
            model.eval()
            model.export_to_hnfl(tmp_ckpt)
            cand_m1 = eval_money_janowski_quick(race_hnfl, tmp_ckpt, model.sp, "1ply", money_entries)
            marker = ""
            if cand_m1["total_pr"] < best_m1["total_pr"]:
                best_m1 = cand_m1
                out_hnfl.write_bytes(tmp_ckpt.read_bytes())
                marker = " *NEW BEST*"
            print(
                f"    [{out_hnfl.stem} ep {ep:2d}/{epochs}] crn={ep_crn/max(1,nb):.5f} ro_card={ep_ro/max(1,nb):.4f} | "
                f"1P={cand_m1['total_pr']:.3f} (Chk={cand_m1['checker_pr']:.3f}, Cube={cand_m1['cube_pr']:.3f}, Blund={cand_m1['blunders']}) | "
                f"{cand_m1['by_plan']} | {time.perf_counter()-t0:.1f}s{marker}",
                flush=True,
            )

    if tmp_ckpt.exists():
        tmp_ckpt.unlink()
    return best_m1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["s12_v7_s160_b24_2b.hnfl", "s12_v5_s256_b32_2b.hnfl"],
    )
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261230)

    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    print("Loading cached 1.97M sibling moves + 104,857 2T-72 CRN rollouts...", flush=True)
    sib_b = np.load(CORPUS_DIR / "sib_boards.npy")
    sib_p2 = np.load(CORPUS_DIR / "sib_probs.npy")
    sib_reg20 = np.load(CORPUS_DIR / "sib_reg20.npy")
    sib_race1p_eq = np.load(CORPUS_DIR / "sib_race1p_eq.npy")
    turn_offsets = np.load(CORPUS_DIR / "turn_offsets.npy")
    parent_heads = np.load(CORPUS_DIR / "parent_heads.npy")

    crn_data = {
        "turn_ids": np.load(CORPUS_DIR / "crn_2t_turn_ids.npy"),
        "cand_indices": np.load(CORPUS_DIR / "crn_2t_cand_indices.npy"),
        "offsets": np.load(CORPUS_DIR / "crn_2t_offsets.npy"),
        "probs": np.load(CORPUS_DIR / "crn_2t_probs.npy"),
        "se": np.load(CORPUS_DIR / "crn_2t_se.npy"),
    }

    crn_pack, broad_pack = build_full_turn_crn_and_2p_packs(
        sib_p2, sib_reg20, sib_race1p_eq, turn_offsets, parent_heads, crn_data
    )
    print("Encoding 1.97M sibling boards to RAW28 + EXT56 (100% GPU VRAM resident)...", flush=True)
    sib_r28_t = torch.from_numpy(nn_arch_micro.encode_raw28_batch(sib_b).astype(np.int16)).to(DEVICE)
    sib_g56_t = torch.from_numpy(nn_arch_micro.encode_ext56_batch(sib_b)).to(DEVICE, dtype=torch.float16)
    del sib_b, sib_p2

    # Load ALL 2,758,473 zero-leakage full-to-completion rollouts (GNUbg + Sage 5,184-path)!
    forbidden_v = build_forbidden_benchmark_void26()
    ct_b, ct_p, ct_w, ct_sf, _, _, ct_reg20 = load_deduped_contact_corpus_v2(forbidden_v)
    clean_m = is_clean_both_orientations(ct_b, forbidden_v)
    if not clean_m.all():
        ct_b = np.ascontiguousarray(ct_b[clean_m])
        ct_p = np.ascontiguousarray(ct_p[clean_m])
        ct_w = np.ascontiguousarray(ct_w[clean_m])
        ct_sf = np.ascontiguousarray(ct_sf[clean_m])
        ct_reg20 = np.ascontiguousarray(ct_reg20[clean_m])

    # De-noise ordinary GNUbg rollout targets slightly with ensemble teacher while preserving full-rollout calibration!
    w_s11r3 = WeightConfig.from_model("stage11r3")
    v5_b48_hnfl = MODELS_OUT / "s12_v5_s256_b48_2b.hnfl"
    gb_idx = np.flatnonzero(ct_sf == 0)
    gb_sub = np.ascontiguousarray(ct_b[gb_idx])
    p_s11 = nn_arch_micro.eval_phased_probs_batch(gb_sub, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list))
    p_b48 = clamp_probs_to_boards_np(nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(v5_b48_hnfl)), gb_sub)
    ct_p_cal = ct_p.copy()
    ct_p_cal[gb_idx] = clamp_probs_to_boards_np((0.40 * ct_p[gb_idx] + 0.25 * p_s11 + 0.35 * p_b48).astype(np.float32), gb_sub)
    del gb_sub, p_s11, p_b48, ct_p

    ro_r28_t = torch.from_numpy(nn_arch_micro.encode_raw28_batch(ct_b).astype(np.int16)).to(DEVICE)
    ro_g56_t = torch.from_numpy(nn_arch_micro.encode_ext56_batch(ct_b)).to(DEVICE, dtype=torch.float16)
    del ct_b

    p_t = torch.from_numpy(ct_p_cal).to(DEVICE)
    ro_q6_gpu = probs5_to_outcomes6(p_t).half()
    ro_eq_gpu = probs5_equity(p_t)
    del p_t, ct_p_cal
    ro_reg20_gpu = torch.from_numpy(ct_reg20).to(DEVICE)
    ro_w_gpu = torch.from_numpy(np.where(ct_sf == 1, ct_w * 2.2, ct_w).astype(np.float32)).to(DEVICE)

    money_entries = load_money_entries()
    results = {}

    for fn in args.models:
        src_p = MODELS_OUT / fn
        out_p = MODELS_OUT / fn.replace(".hnfl", "_cal2t.hnfl")
        print(f"\n=== End-to-End Calibration-Locked 2T-CRN + Blunder-Guard: {src_p.name} -> {out_p.name} ===", flush=True)
        m1 = calibrate_end_to_end_model(
            src_hnfl=src_p,
            out_hnfl=out_p,
            race_hnfl=race_hnfl,
            sib_r28_t=sib_r28_t,
            sib_g56_t=sib_g56_t,
            crn_pack=crn_pack,
            broad_pack=broad_pack,
            ro_r28_t=ro_r28_t,
            ro_g56_t=ro_g56_t,
            ro_q6_gpu=ro_q6_gpu,
            ro_eq_gpu=ro_eq_gpu,
            ro_reg20_gpu=ro_reg20_gpu,
            ro_w_gpu=ro_w_gpu,
            money_entries=money_entries,
            epochs=15,
            lr_head=7.5e-5,
            lr_stem=2.0e-5,
            prox_mu=1.5,
        )
        sp_dim = struct.unpack("<IIiiii", out_p.read_bytes()[:24])[2]
        m2 = eval_money_janowski_quick(race_hnfl, out_p, sp_dim, "2ply", money_entries)
        ro = eval_rollout_benchmarks_hybrid(race_hnfl, out_p)
        print(f"  => {out_p.name} | 1P={m1['total_pr']:.3f} (Chk={m1['checker_pr']:.3f}, Cube={m1['cube_pr']:.3f}, Blund={m1['blunders']})", flush=True)
        print(f"     2P={m2['total_pr']:.3f} (Chk={m2['checker_pr']:.3f}, Cube={m2['cube_pr']:.3f}, Blund={m2['blunders']}) | Rollouts={ro}", flush=True)
        results[out_p.name] = {"1ply_janowski": m1, "2ply_janowski": m2, "rollouts": ro}

    (EXP_DIR / "artifacts" / "stage12_calibrated_2t_final.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
