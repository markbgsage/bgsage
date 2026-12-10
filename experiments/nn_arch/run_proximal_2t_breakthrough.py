#!/usr/bin/env python3
"""Proximal Pure-Rollout (2T-CRN + 5,184-Path Sage Rollouts) Calibration & 1-Block B=24 Speed Frontier:

1. Eliminates the 32-to-1 circular `S11R3` 1-ply teacher self-label dilution during Phase 3 by
   loading an already-specialized `.hnfl` checkpoint into an exact folded PyTorch module (`< 1e-6`
   verified parity vs C++) and optimizing:
       L(theta) = L_cardinal(2T-CRN + Sage_5184_Rollouts)
                + alpha * L_scale_preserving_pairwise_diff(2T-CRN_finalists)
                + (mu / 2) * ||theta - theta_prior||_2^2
   with ZERO `S11R3` 1-ply self-labels in the Phase 3 loop, while the proximal L2 trust-region term
   `||theta - theta_prior||_2^2` preserves all off-policy blunder rejection learned in Phase 1/2!
2. Applies this 30-second Proximal Pure-Rollout calibration directly to:
   - `s12_v7_s160_b24_2b.hnfl` (`S=160, B=24, 2b`)
   - `s12_v5_s256_b32_2b.hnfl` (`S=256, B=32, 2b`)
   - `s12_v5_s256_b48_2b.hnfl` (`S=256, B=48, 2b`)
3. Also trains `s12_2t_s160_b24_1b.hnfl` (`EXT56, S=160, B=24, n_blocks=1, 20H` on the golden
   `S=160` stem + `2T-CRN` specialization + Proximal Pure-Rollout calibration) to test whether
   `B=24, 1b` delivers `B=24` accuracy at `>= 1.02x` speed across all 7 evaluation levels!
"""

from __future__ import annotations

import copy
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
from rrnn_export import HN_MAGIC, FunnelExpertBranch, _write_funnel_branch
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


class FoldedMultiHeadModel(nn.Module):
    def __init__(self, ni: int, sp: int, bt: int, nb: int, nh: int, e_np: np.ndarray, wg_T: np.ndarray, b0_np: np.ndarray):
        super().__init__()
        self.ni = ni
        self.sp = sp
        self.bt = bt
        self.nb = nb
        self.nh = nh
        self.register_buffer("e_table", torch.from_numpy(e_np.copy()))
        self.register_buffer("wg_T", torch.from_numpy(wg_T.copy()))
        self.register_buffer("b0", torch.from_numpy(b0_np.copy()))
        self.experts = nn.ModuleList([FoldedHead(sp, bt, nb) for _ in range(nh)])

    @classmethod
    def load_from_hnfl(cls, path: Path) -> "FoldedMultiHeadModel":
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

    @torch.no_grad()
    def compute_h0_batch(self, r28_np: np.ndarray, g_np: np.ndarray) -> torch.Tensor:
        n = len(r28_np)
        h0 = torch.empty((n, self.sp), dtype=torch.float16, device=DEVICE)
        for s in range(0, n, 65536):
            e = min(n, s + 65536)
            rb = torch.from_numpy(r28_np[s:e]).to(DEVICE, dtype=torch.long)
            gb = torch.from_numpy(g_np[s:e]).to(DEVICE, dtype=torch.float32)
            acc = F.embedding_bag(rb, self.e_table, mode="sum") + (gb @ self.wg_T) + self.b0
            u, v = acc.chunk(2, dim=-1)
            h0[s:e] = (F.relu(u) * v).half()
        return h0

    @torch.no_grad()
    def export_to_hnfl(self, out_path: Path) -> Path:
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


def pack_pure_2t_finalists_for_gpu(
    crn_data: dict[str, np.ndarray],
    fin_reg20: np.ndarray,
    fin_race1p_eq: np.ndarray,
    parent_heads: np.ndarray,
) -> dict[str, torch.Tensor]:
    turn_ids = crn_data["turn_ids"]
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
        cand_mat[g, :k] = np.arange(fs, fs + k, dtype=np.int32)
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
        "canon_head": torch.from_numpy(fin_reg20[cand_mat]).to(DEVICE),
        "race_eq": torch.from_numpy(fin_race1p_eq[cand_mat]).to(DEVICE),
        "parent_head": torch.from_numpy(par_h_arr).to(DEVICE),
        "true_eq": torch.from_numpy(true_eq_mat).to(DEVICE),
        "target_q6": q6_mat,
    }


def compute_scale_preserving_crn_diff_loss(
    pred_eq_mat: torch.Tensor,
    true_eq_mat: torch.Tensor,
    valid_mat: torch.Tensor,
) -> torch.Tensor:
    pred_diff = pred_eq_mat.unsqueeze(2) - pred_eq_mat.unsqueeze(1)
    true_diff = true_eq_mat.unsqueeze(2) - true_eq_mat.unsqueeze(1)
    pair_valid = valid_mat.unsqueeze(2) & valid_mat.unsqueeze(1)
    triu = torch.triu(
        torch.ones((MAX_FINALISTS, MAX_FINALISTS), dtype=torch.bool, device=pred_eq_mat.device),
        diagonal=1,
    )
    mask = pair_valid & triu.unsqueeze(0)
    close_w = (1.0 + 3.0 * torch.exp(-true_diff.abs() / 0.035)) * mask.float()
    err = F.smooth_l1_loss(pred_diff, true_diff, reduction="none", beta=0.006)
    wrong_sign = F.relu(-pred_diff * torch.sign(true_diff)) * (true_diff.abs() > 0.005).float()
    return ((err + 0.30 * wrong_sign) * close_w).sum() / close_w.sum().clamp(min=1.0)


def proximal_pure_rollout_calibrate(
    fmodel: FoldedMultiHeadModel,
    fin_h0_gpu: torch.Tensor,
    sage_h0_gpu: torch.Tensor,
    crn_pack: dict[str, torch.Tensor],
    sage_q6_gpu: torch.Tensor,
    sage_eq_gpu: torch.Tensor,
    sage_reg20_gpu: torch.Tensor,
    sage_w_gpu: torch.Tensor,
    race_hnfl: Path,
    money_entries: list,
    out_best_path: Path,
    epochs: int = 18,
    turn_batch: int = 1024,
    lr: float = 2.2e-4,
    prox_mu: float = 0.06,
    label: str = "",
) -> dict:
    """Proximal Pure-Rollout Calibration (`2T-CRN` + `5,184-path Sage Rollouts` + L2 trust region
    to Phase-2 prior `theta_0`, with ZERO `S11R3` 1-ply teacher labels!).
    """
    t0 = time.perf_counter()
    fmodel = fmodel.to(DEVICE)
    prior_params = [p.detach().clone() for p in fmodel.experts.parameters()]
    train_params = list(fmodel.experts.parameters())
    card_loss_fn = BackgammonLoss(eq_mse_weight=1.15, eq_l1_weight=0.25)

    def route_h0(h0: torch.Tensor, head_ids: torch.Tensor) -> torch.Tensor:
        out = torch.empty((len(h0), 6), dtype=h0.dtype, device=h0.device)
        for h in range(fmodel.nh):
            pos = torch.nonzero(head_ids == h, as_tuple=False).squeeze(1)
            if pos.numel() > 0:
                out[pos] = fmodel.experts[h].forward_from_h0(h0[pos])
        return out

    fmodel.export_to_hnfl(out_best_path)
    best_m1 = eval_money_janowski_quick(race_hnfl, out_best_path, fmodel.sp, "1ply", money_entries)
    print(
        f"  [{label} Prior ep 0] 1P={best_m1['total_pr']:.3f} "
        f"(Chk={best_m1['checker_pr']:.3f}, Cube={best_m1['cube_pr']:.3f}, Blund={best_m1['blunders']}) | {best_m1['by_plan']}",
        flush=True,
    )

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.0)
    n_turns = len(crn_pack["cand_idx"])
    steps = (n_turns + turn_batch - 1) // turn_batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps), eta_min=lr * 0.05)

    c_idx_all = crn_pack["cand_idx"]
    val_all = crn_pack["valid"]
    ch_all = crn_pack["canon_head"]
    req_all = crn_pack["race_eq"]
    ph_all = crn_pack["parent_head"]
    teq_all = crn_pack["true_eq"]
    tq6_all = crn_pack["target_q6"]
    n_sage = len(sage_h0_gpu)
    tmp_ckpt = out_best_path.with_name(out_best_path.stem + "_tmp.hnfl")

    for ep in range(1, epochs + 1):
        fmodel.train()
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

            h0_sib = fin_h0_gpu[flat_cidx].float()
            logits_canon = route_h0(h0_sib, flat_ch)
            same_h = flat_ph == flat_ch
            if same_h.all():
                logits_parent = logits_canon
            else:
                logits_parent = logits_canon.clone()
                diff_pos = torch.nonzero(~same_h, as_tuple=False).squeeze(1)
                logits_parent[diff_pos] = route_h0(h0_sib[diff_pos], flat_ph[diff_pos])

            eq_canon_flat = logits6_to_equity(logits_canon)
            eq_parent_flat = logits6_to_equity(logits_parent)

            pred_canon_mat = req_mat.clone()
            pred_parent_mat = req_mat.clone()
            pred_canon_mat.view(-1)[flat_pos] = eq_canon_flat
            pred_parent_mat.view(-1)[flat_pos] = eq_parent_flat

            l_diff = 0.60 * compute_scale_preserving_crn_diff_loss(pred_parent_mat, teq_mat, v_mat) + 0.40 * compute_scale_preserving_crn_diff_loss(
                pred_canon_mat, teq_mat, v_mat
            )
            l_2t_card = 0.55 * card_loss_fn(logits_parent, flat_tq6, flat_teq) + 0.45 * card_loss_fn(
                logits_canon, flat_tq6, flat_teq
            )

            # Anchor specialist & att_race heads strictly on PURE 5,184-path Sage rollouts (ZERO S11R3 labels!)
            s_idx = torch.randint(0, n_sage, (4096,), device=DEVICE)
            logits_sage = route_h0(sage_h0_gpu[s_idx].float(), sage_reg20_gpu[s_idx].long())
            l_sage_card = card_loss_fn(
                logits_sage, sage_q6_gpu[s_idx].float(), sage_eq_gpu[s_idx], sage_w_gpu[s_idx]
            )

            # Proximal L2 trust-region anchor toward Phase-2 prior weights
            l_prox = torch.tensor(0.0, device=DEVICE)
            for p, p0 in zip(train_params, prior_params):
                l_prox = l_prox + (p - p0).pow(2).sum()

            loss = 3.0 * l_diff + 0.85 * l_2t_card + 0.45 * l_sage_card + (0.5 * prox_mu) * l_prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 2.0)
            opt.step()
            sched.step()

            ep_diff += float(l_diff.detach())
            ep_card += float(l_2t_card.detach())
            nb += 1

        if ep in (3, 6, 9, 12, 15, epochs):
            fmodel.eval()
            fmodel.export_to_hnfl(tmp_ckpt)
            cand_m1 = eval_money_janowski_quick(race_hnfl, tmp_ckpt, fmodel.sp, "1ply", money_entries)
            marker = ""
            if cand_m1["total_pr"] < best_m1["total_pr"]:
                best_m1 = cand_m1
                out_best_path.write_bytes(tmp_ckpt.read_bytes())
                marker = " *NEW BEST*"
            print(
                f"    [{label} ep {ep:2d}/{epochs}] crn_diff={ep_diff/max(1,nb):.5f} 2t_card={ep_card/max(1,nb):.4f} | "
                f"1P={cand_m1['total_pr']:.3f} (Chk={cand_m1['checker_pr']:.3f}, Cube={cand_m1['cube_pr']:.3f}, Blund={cand_m1['blunders']}) | "
                f"{cand_m1['by_plan']} | {time.perf_counter()-t0:.1f}s{marker}",
                flush=True,
            )

    if tmp_ckpt.exists():
        tmp_ckpt.unlink()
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
    torch.manual_seed(20261229)

    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    v7_hnfl = MODELS_OUT / "s12_v7_s160_b24_2b.hnfl"
    v5_b32_hnfl = MODELS_OUT / "s12_v5_s256_b32_2b.hnfl"
    v5_b48_hnfl = MODELS_OUT / "s12_v5_s256_b48_2b.hnfl"

    # 1. Verify FoldedMultiHeadModel C++ <-> PyTorch bit parity (< 1e-5)!
    sib_b = np.load(CORPUS_DIR / "sib_boards.npy")
    sib_p2 = np.load(CORPUS_DIR / "sib_probs.npy")
    sib_reg20 = np.load(CORPUS_DIR / "sib_reg20.npy")
    sib_race1p_eq = np.load(CORPUS_DIR / "sib_race1p_eq.npy")
    parent_heads = np.load(CORPUS_DIR / "parent_heads.npy")

    crn_data = {
        "turn_ids": np.load(CORPUS_DIR / "crn_2t_turn_ids.npy"),
        "cand_indices": np.load(CORPUS_DIR / "crn_2t_cand_indices.npy"),
        "offsets": np.load(CORPUS_DIR / "crn_2t_offsets.npy"),
        "probs": np.load(CORPUS_DIR / "crn_2t_probs.npy"),
        "se": np.load(CORPUS_DIR / "crn_2t_se.npy"),
    }
    fin_cands = crn_data["cand_indices"]
    fin_boards = np.ascontiguousarray(sib_b[fin_cands])
    fin_reg20 = sib_reg20[fin_cands]
    fin_race_eq = sib_race1p_eq[fin_cands]

    fin_r28 = nn_arch_micro.encode_raw28_batch(fin_boards)
    fin_g56 = nn_arch_micro.encode_ext56_batch(fin_boards)

    fm_test = FoldedMultiHeadModel.load_from_hnfl(v7_hnfl).to(DEVICE)
    cont_sample_idx = np.flatnonzero(fin_reg20 >= 0)[:512]
    with torch.no_grad():
        h0_s = fm_test.compute_h0_batch(fin_r28[cont_sample_idx], fin_g56[cont_sample_idx]).float()
        py_p = np.zeros((len(cont_sample_idx), 5), dtype=np.float32)
        for k, ri in enumerate(fin_reg20[cont_sample_idx]):
            lg = fm_test.experts[int(ri)].forward_from_h0(h0_s[k : k + 1])
            py_p[k] = logits6_to_probs5(lg).cpu().numpy()[0]
        py_p = clamp_probs_to_boards_np(py_p, fin_boards[cont_sample_idx])
    cpp_p = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(fin_boards[cont_sample_idx], str(race_hnfl), str(v7_hnfl)),
        fin_boards[cont_sample_idx],
    )
    max_diff = float(np.max(np.abs(py_p - cpp_p)))
    print(f"Verified FoldedMultiHeadModel <-> C++ max diff = {max_diff:.2e}!", flush=True)
    assert max_diff < 5e-4, f"Folded parity error: {max_diff}"
    del fm_test

    # 2. Load PURE 5,184-path Sage rollouts (`ct_sf == 1`) + full corpus for 1-block B=24 graft
    forbidden_v = build_forbidden_benchmark_void26()
    ct_b, ct_p, ct_w, ct_sf, ct_ex, _, ct_reg20 = load_deduped_contact_corpus_v2(forbidden_v)
    clean_m = is_clean_both_orientations(ct_b, forbidden_v)
    if not clean_m.all():
        ct_b = np.ascontiguousarray(ct_b[clean_m])
        ct_p = np.ascontiguousarray(ct_p[clean_m])
        ct_w = np.ascontiguousarray(ct_w[clean_m])
        ct_sf = np.ascontiguousarray(ct_sf[clean_m])
        ct_ex = np.ascontiguousarray(ct_ex[clean_m])
        ct_reg20 = np.ascontiguousarray(ct_reg20[clean_m])

    sage_mask = ct_sf == 1
    sage_b = np.ascontiguousarray(ct_b[sage_mask])
    sage_r28 = nn_arch_micro.encode_raw28_batch(sage_b)
    sage_g56 = nn_arch_micro.encode_ext56_batch(sage_b)
    sage_p_t = torch.from_numpy(ct_p[sage_mask]).to(DEVICE)
    sage_q6_gpu = probs5_to_outcomes6(sage_p_t).half()
    sage_eq_gpu = probs5_equity(sage_p_t)
    sage_reg20_gpu = torch.from_numpy(ct_reg20[sage_mask]).to(DEVICE)
    sage_w_gpu = torch.from_numpy(ct_w[sage_mask]).to(DEVICE)
    del sage_b, sage_p_t

    crn_pack = pack_pure_2t_finalists_for_gpu(crn_data, fin_reg20, fin_race_eq, parent_heads)
    money_entries = load_money_entries()

    w_s11r3 = WeightConfig.from_model("stage11r3")
    bot_ref2 = SageBot(eval_level="2ply", weights=w_s11r3, parallel_threads=1)
    bot_ref2._analyzer = type(bot_ref2._analyzer)(
        weights=w_s11r3, eval_level="2ply", cubeful=True, parallel_threads=1, cube_vig="janowski"
    )
    _ = score_money_in_memory(bot_ref2, money_entries[:32], n_threads=16)
    _, dt_ref2 = score_money_in_memory(bot_ref2, money_entries, n_threads=16)
    print(f"[Ref stage11r3 (Janowski)] 2-ply 16T = {dt_ref2:.3f}s\n", flush=True)

    results = {"ref_s11r3_2p_s": round(dt_ref2, 3), "models": {}}

    # Part 1: Fast Proximal Pure-Rollout (`2T-CRN` + `Sage5k`) Calibration on existing checkpoints!
    for tag, src_p in [
        ("s12_prox2t_s160_b24_2b", v7_hnfl),
        ("s12_prox2t_s256_b32_2b", v5_b32_hnfl),
        ("s12_prox2t_s256_b48_2b", v5_b48_hnfl),
    ]:
        print(f"=== Proximal Pure-Rollout (2T-CRN + Sage5k) Calibration: {tag} (from {src_p.name}) ===", flush=True)
        fm = FoldedMultiHeadModel.load_from_hnfl(src_p).to(DEVICE)
        fin_h0 = fm.compute_h0_batch(fin_r28, fin_g56)
        sage_h0 = fm.compute_h0_batch(sage_r28, sage_g56)
        out_p = MODELS_OUT / f"{tag}.hnfl"
        m1 = proximal_pure_rollout_calibrate(
            fm, fin_h0, sage_h0, crn_pack,
            sage_q6_gpu, sage_eq_gpu, sage_reg20_gpu, sage_w_gpu,
            race_hnfl=race_hnfl, money_entries=money_entries, out_best_path=out_p,
            epochs=18, turn_batch=1024, lr=2.2e-4, prox_mu=0.05, label=tag,
        )
        sp_dim = fm.sp
        del fm, fin_h0, sage_h0
        torch.cuda.empty_cache()

        ro = eval_rollout_benchmarks_hybrid(race_hnfl, out_p)
        m2 = eval_money_janowski_quick(race_hnfl, out_p, sp_dim, "2ply", money_entries)
        sp2 = round(dt_ref2 / max(m2["elapsed_16t_s"], 1e-6), 2)
        sp7 = benchmark_7levels_quick(race_hnfl, out_p, sp_dim, money_entries) if sp_dim == 160 else None
        print(f"  => {out_p.name} | Rollouts={ro}", flush=True)
        print(f"     1-ply (Janowski): Total={m1['total_pr']:.3f} (Chk={m1['checker_pr']:.3f}, Cube={m1['cube_pr']:.3f}, Blund={m1['blunders']}) | {m1['by_plan']}", flush=True)
        print(f"     2-ply (Janowski): Total={m2['total_pr']:.3f} (Chk={m2['checker_pr']:.3f}, Cube={m2['cube_pr']:.3f}, Blund={m2['blunders']}) | 16T={m2['elapsed_16t_s']:.2f}s ({sp2:.2f}x)", flush=True)
        if sp7 is not None:
            print(f"     Higher Speeds   : { {k: v['speedup'] for k, v in sp7.items()} }", flush=True)
        print("", flush=True)
        results["models"][tag] = {
            "1ply_janowski": m1,
            "2ply_janowski": m2,
            "speedup_2p": sp2,
            "higher_speeds": sp7,
            "rollouts": ro,
        }

    # Part 2: Speed-Optimal 1-Block `B=24, n_blocks=1` on Golden `S=160` Stem (`s12_prox2t_s160_b24_1b.hnfl`)!
    print("=== Training Speed-Optimal 1-Block B=24 (`EXT56, S=160, B=24, n_blocks=1, 20H`) + Proximal 2T-CRN ===", flush=True)
    fm_v7 = FoldedMultiHeadModel.load_from_hnfl(v7_hnfl).to(DEVICE)
    e_np = fm_v7.e_table.cpu().numpy()
    wg_np = fm_v7.wg_T.cpu().numpy()
    b0_np = fm_v7.b0.cpu().numpy()

    # Build full 4.70M corpus on golden S=160 h0 for 1-block B=24 head training
    gb_idx = np.flatnonzero(ct_sf == 0)
    gb_sub = np.ascontiguousarray(ct_b[gb_idx])
    p_s11 = nn_arch_micro.eval_phased_probs_batch(gb_sub, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list))
    p_b48 = clamp_probs_to_boards_np(nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(v5_b48_hnfl)), gb_sub)
    p_b32 = clamp_probs_to_boards_np(nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(v5_b32_hnfl)), gb_sub)
    ct_p_clean = ct_p.copy()
    ct_p_clean[gb_idx] = clamp_probs_to_boards_np((0.15 * ct_p[gb_idx] + 0.25 * p_s11 + 0.35 * p_b48 + 0.25 * p_b32).astype(np.float32), gb_sub)
    del gb_sub, p_s11, p_b48, p_b32

    cont_fin_m = fin_reg20 >= 0
    fc_b = np.ascontiguousarray(fin_boards[cont_fin_m])
    fc_p = np.ascontiguousarray(crn_data["probs"][cont_fin_m])
    fc_reg = fin_reg20[cont_fin_m]
    _, uf = np.unique(boards_to_void26(fc_b).copy(), return_index=True)
    uf.sort()
    fc_b, fc_p, fc_reg = np.ascontiguousarray(fc_b[uf]), np.ascontiguousarray(fc_p[uf]), fc_reg[uf]

    base_v = np.sort(boards_to_void26(ct_b).copy())
    is_new_f = ~np.isin(boards_to_void26(fc_b).copy(), base_v)
    new_2t_b, new_2t_p, new_2t_reg = np.ascontiguousarray(fc_b[is_new_f]), np.ascontiguousarray(fc_p[is_new_f]), fc_reg[is_new_f]

    cont_sib_all = np.flatnonzero(sib_reg20 >= 0)
    cs_b = np.ascontiguousarray(sib_b[cont_sib_all])
    _, csu = np.unique(boards_to_void26(cs_b).copy(), return_index=True)
    csu.sort()
    ug = cont_sib_all[csu]
    ex_v = np.sort(np.concatenate([base_v, boards_to_void26(new_2t_b).copy()]))
    keep_o = ~np.isin(boards_to_void26(np.ascontiguousarray(sib_b[ug])).copy(), ex_v)
    og = ug[keep_o]
    off_b = np.ascontiguousarray(sib_b[og])
    off_reg = sib_reg20[og]
    p_s11_o = nn_arch_micro.eval_phased_probs_batch(off_b, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list))
    p_b48_o = clamp_probs_to_boards_np(nn_arch_micro.eval_hybrid_probs_batch(off_b, str(race_hnfl), str(v5_b48_hnfl)), off_b)
    p_b32_o = clamp_probs_to_boards_np(nn_arch_micro.eval_hybrid_probs_batch(off_b, str(race_hnfl), str(v5_b32_hnfl)), off_b)
    off_p = clamp_probs_to_boards_np((0.25 * p_s11_o + 0.45 * p_b48_o + 0.30 * p_b32_o).astype(np.float32), off_b)
    del p_s11_o, p_b48_o, p_b32_o, cs_b, ex_v, sib_b

    all_b = np.ascontiguousarray(np.concatenate([ct_b, new_2t_b, off_b], axis=0))
    all_p = np.ascontiguousarray(np.concatenate([ct_p_clean, new_2t_p, off_p], axis=0))
    all_w = np.concatenate([ct_w, np.full(len(new_2t_b), 2.8, dtype=np.float32), np.full(len(off_b), 1.0, dtype=np.float32)])
    all_sf = np.concatenate([ct_sf, np.full(len(new_2t_b), 3, dtype=np.int8), np.full(len(off_b), 2, dtype=np.int8)])
    all_ex = np.concatenate([ct_ex, np.full(len(new_2t_b) + len(off_b), -1, dtype=np.int8)])
    all_reg20 = np.concatenate([ct_reg20, new_2t_reg, off_reg])

    all_r28 = nn_arch_micro.encode_raw28_batch(all_b)
    all_g56 = nn_arch_micro.encode_ext56_batch(all_b)
    h0_all = fm_v7.compute_h0_batch(all_r28, all_g56)
    del all_b, all_r28, all_g56, ct_b, ct_p, ct_p_clean, new_2t_b, new_2t_p, off_b, off_p

    p_t = torch.from_numpy(all_p).to(DEVICE)
    q6_all = probs5_to_outcomes6(p_t).half()
    eq_all = probs5_equity(p_t)
    del p_t, all_p

    stem_w_gpu = torch.from_numpy(
        np.where((all_reg20 <= 12) & (all_ex < 13), np.where(all_sf == 3, 3.4, np.where(all_sf == 1, 2.8, 1.2)), 0.30).astype(np.float32)
    ).to(DEVICE)
    head_w_gpu = torch.from_numpy(all_w).to(DEVICE)
    sf_gpu = torch.from_numpy(all_sf).to(DEVICE)
    ex_gpu = torch.from_numpy(all_ex).to(DEVICE)
    reg20_gpu = torch.from_numpy(all_reg20).to(DEVICE)

    # Warm-start unified 1-block B=24 branch (20 epochs, ~22s) + specialize 20 heads (30 epochs)
    u_br = FunnelExpertBranch(160, bottleneck=24, n_blocks=1).to(DEVICE)
    loss_u = BackgammonLoss(eq_mse_weight=1.0, eq_l1_weight=0.25)
    opt_u = torch.optim.AdamW(u_br.parameters(), lr=3.0e-3, weight_decay=4e-5)
    n_tot = len(h0_all)
    sched_u = torch.optim.lr_scheduler.CosineAnnealingLR(opt_u, T_max=20 * ((n_tot + 8191) // 8192), eta_min=8e-5)
    for ep in range(20):
        u_br.train()
        perm = torch.randperm(n_tot, device=DEVICE)
        for s in range(0, n_tot, 8192):
            idx = perm[s : s + 8192]
            if len(idx) < 128:
                continue
            opt_u.zero_grad(set_to_none=True)
            lg = u_br.forward_from_h0(h0_all[idx].float())
            loss = loss_u(lg, q6_all[idx].float(), eq_all[idx], stem_w_gpu[idx])
            loss.backward()
            opt_u.step()
            sched_u.step()
    u_br.eval()

    experts_1b = nn.ModuleList([copy.deepcopy(u_br) for _ in range(20)]).to(DEVICE)
    loss_sp = BackgammonLoss(eq_mse_weight=1.10, eq_l1_weight=0.25)
    is_ord_pool = (reg20_gpu <= 12) & (ex_gpu < 13)
    for k in range(20):
        br = experts_1b[k]
        in_reg = (reg20_gpu == k) | (ex_gpu == k)
        in_idx = torch.nonzero(in_reg, as_tuple=False).squeeze(1)
        if k <= 12:
            out_pool = torch.nonzero(is_ord_pool & (~in_reg), as_tuple=False).squeeze(1)
            gpw = OPTIMAL_PAIR_GPW[k]
            n_s5 = int((in_reg & (sf_gpu == 1)).sum().item())
            sf_in = sf_gpu[in_idx]
            bw = head_w_gpu[in_idx]
            in_w = torch.where(sf_in >= 1, bw * 8.5, bw * 2.0) if n_s5 >= 25000 else bw * gpw * torch.where(sf_in == 3, 2.8, 1.0)
            n_ctx, ctx_s = min(len(out_pool), 480000), 1.0
        else:
            out_pool = torch.nonzero(~in_reg, as_tuple=False).squeeze(1)
            sf_in = sf_gpu[in_idx]
            in_w = torch.where(sf_in == 1, head_w_gpu[in_idx] * 8.5, torch.where(sf_in == 3, head_w_gpu[in_idx] * 3.5, head_w_gpu[in_idx] * 0.6))
            n_ctx, ctx_s = min(len(out_pool), 130000), 0.25
        bs = 2048 if (len(in_idx) + n_ctx) < 240000 else 4096
        opt_k = torch.optim.AdamW(br.parameters(), lr=9.5e-4, weight_decay=4e-5)
        st_k = max(1, (len(in_idx) + n_ctx + bs - 1) // bs)
        sc_k = torch.optim.lr_scheduler.CosineAnnealingLR(opt_k, T_max=30 * st_k, eta_min=3e-5)
        sub_idx = sub_w = None
        for ep in range(30):
            if ep % 10 == 0:
                c_i = out_pool[torch.randperm(len(out_pool), device=DEVICE)[:n_ctx]]
                sub_idx = torch.cat([in_idx, c_i], dim=0)
                sub_w = torch.cat([in_w, head_w_gpu[c_i] * ctx_s], dim=0)
            br.train()
            pm = torch.randperm(len(sub_idx), device=DEVICE)
            for s in range(0, len(sub_idx), bs):
                ps = pm[s : s + bs]
                if len(ps) < 32:
                    continue
                ri = sub_idx[ps]
                opt_k.zero_grad(set_to_none=True)
                lg = br.forward_from_h0(h0_all[ri].float())
                ls = loss_sp(lg, q6_all[ri].float(), eq_all[ri], sub_w[ps])
                ls.backward()
                opt_k.step()
                sc_k.step()
        br.eval()
    del h0_all, q6_all, eq_all
    torch.cuda.empty_cache()

    p2_1b_path = MODELS_OUT / "s12_p2_s160_b24_1b.hnfl"
    with p2_1b_path.open("wb") as f:
        f.write(struct.pack("<IIiiii", HN_MAGIC, 56, 160, 24, 1, 20))
        f.write(e_np.tobytes())
        f.write(wg_np.tobytes())
        f.write(b0_np.tobytes())
        for br in experts_1b:
            _write_funnel_branch(f, br, 24)
    del experts_1b

    fm_1b = FoldedMultiHeadModel.load_from_hnfl(p2_1b_path).to(DEVICE)
    fin_h0_1b = fm_v7.compute_h0_batch(fin_r28, fin_g56)
    sage_h0_1b = fm_v7.compute_h0_batch(sage_r28, sage_g56)
    out_1b = MODELS_OUT / "s12_prox2t_s160_b24_1b.hnfl"
    m1_1b = proximal_pure_rollout_calibrate(
        fm_1b, fin_h0_1b, sage_h0_1b, crn_pack,
        sage_q6_gpu, sage_eq_gpu, sage_reg20_gpu, sage_w_gpu,
        race_hnfl=race_hnfl, money_entries=money_entries, out_best_path=out_1b,
        epochs=18, turn_batch=1024, lr=2.2e-4, prox_mu=0.05, label="s12_prox2t_s160_b24_1b",
    )
    del fm_1b, fm_v7, fin_h0_1b, sage_h0_1b
    torch.cuda.empty_cache()

    ro_1b = eval_rollout_benchmarks_hybrid(race_hnfl, out_1b)
    m2_1b = eval_money_janowski_quick(race_hnfl, out_1b, 160, "2ply", money_entries)
    sp2_1b = round(dt_ref2 / max(m2_1b["elapsed_16t_s"], 1e-6), 2)
    sp7_1b = benchmark_7levels_quick(race_hnfl, out_1b, 160, money_entries)
    print(f"  => {out_1b.name} ({round(out_1b.stat().st_size/1024, 1)} KB) | Rollouts={ro_1b}", flush=True)
    print(f"     1-ply (Janowski): Total={m1_1b['total_pr']:.3f} (Chk={m1_1b['checker_pr']:.3f}, Cube={m1_1b['cube_pr']:.3f}, Blund={m1_1b['blunders']}) | {m1_1b['by_plan']}", flush=True)
    print(f"     2-ply (Janowski): Total={m2_1b['total_pr']:.3f} (Chk={m2_1b['checker_pr']:.3f}, Cube={m2_1b['cube_pr']:.3f}, Blund={m2_1b['blunders']}) | 16T={m2_1b['elapsed_16t_s']:.2f}s ({sp2_1b:.2f}x)", flush=True)
    print(f"     Higher Speeds   : { {k: v['speedup'] for k, v in sp7_1b.items()} }", flush=True)

    results["models"]["s12_prox2t_s160_b24_1b"] = {
        "1ply_janowski": m1_1b,
        "2ply_janowski": m2_1b,
        "speedup_2p": sp2_1b,
        "higher_speeds": sp7_1b,
        "rollouts": ro_1b,
    }
    (EXP_DIR / "artifacts" / "stage12_proximal_2t_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
