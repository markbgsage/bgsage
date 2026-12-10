#!/usr/bin/env python3
"""Experiment 2: Direct Cubeful PC-DOVN Training & Controlled Ablations (Existing Data Only).

Trains PC-DOVN (.pcfn) with strict {b, flip(b)} zero benchmark leakage and runs:
  - Experiment 2A: Pre-Folded Score-FiLM ON vs OFF
  - Experiment 2B: Full-Weight Root-Stake Take/Double Loss vs Stage 12 Clamped Loss
  - Experiment 2C: Post-25-Away Analytic Probit/Geometric MET Continuation vs Legacy Table Clamping
  - Full 1P evaluation across 20,000 held-out 5-setting rollouts, money_benchmark (17.5k),
    match_benchmark/5pt (18.3k), pasko (2.6k), and all 4 specialist suites!
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from common_utils import (
    ARTIFACTS_DIR,
    CORPUS_DIR,
    MAIN_BGSAGE,
    build_all_benchmarks_forbidden_void26,
    export_pcfn,
    flip_boards_np,
    is_clean_both_orientations,
    load_benchmark_file,
    native,
    read_jsonl_gz,
    resolve_bgsage_path,
    score_exact_benchmark,
)
from bgsage import batch_cube_action
from bgsage.weights import WeightConfigPair

torch.set_num_threads(4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_POP = MAIN_BGSAGE / "experiments/cube_vig/artifacts/cube_vig_population_bounded_refresh"
RT_DIR = MAIN_BGSAGE / "experiments/cube_vig/artifacts_rule_transfer"
MF_DIR = MAIN_BGSAGE / "experiments/cube_vig/artifacts_match_fast"
FC_DIR = RT_DIR / "forecasts"
OWNERS_ENUM = {
    "centered": native.CubeOwner.CENTERED,
    "player": native.CubeOwner.PLAYER,
    "opponent": native.CubeOwner.OPPONENT,
}
FLIP_OWNER_STR = {"centered": "centered", "player": "opponent", "opponent": "player"}


@lru_cache(maxsize=131072)
def universal_payoff_psi(
    owner: str, cv: int, a1: int, a2: int, craw: bool, jacoby: bool, beaver: bool, cap: int = 0
):
    """Bit-for-bit match to pcfn_detail::universal_payoff_psi in cubeful_nnue.h."""
    is_match = a1 > 0 and a2 > 0
    cv = max(1, int(cv))
    cap = int(cap)
    struct_dead = cap > 0 and cv >= cap

    if not is_match:
        jac_act = bool(jacoby and owner == "centered" and not struct_dead)
        can_p = (not struct_dead) and (owner in ("centered", "player"))
        can_o = (not struct_dead) and (owner in ("centered", "opponent"))
        is_dead = (not can_p) and (not can_o)
        gw0 = 0.0 if jac_act else 1.0
        bw0 = 0.0 if jac_act else 2.0
        gl0 = 0.0 if jac_act else 1.0
        bl0 = 0.0 if jac_act else 2.0
        dWp1 = dLp1 = 1.0 if can_p else 0.0
        dWo1 = dLo1 = 1.0 if can_o else 0.0
        dWp2 = 1.0 if (can_o and (cap == 0 or 2 * cv < cap)) else 0.0
        dLo2 = 1.0 if (can_p and (cap == 0 or 2 * cv < cap)) else 0.0
        rem_depth = (
            1.0
            if (not is_dead and cap == 0)
            else (0.0 if is_dead else min(4.0, float(np.log2(max(1.0, cap / cv)))) * 0.25)
        )
        bev_flag = 1.0 if (beaver and can_p and (cap == 0 or cv <= cap // 4)) else 0.0
        jac_jump = 1.0 if jac_act else 0.0
    else:
        def phi(pts: int, win: bool) -> float:
            return float(native.mwc2eq(native.get_met_after(a1, a2, pts, win, craw), a1, a2, cv, craw))

        can_p = (not struct_dead) and (not craw) and (owner in ("centered", "player")) and (a1 > cv)
        can_o = (not struct_dead) and (not craw) and (owner in ("centered", "opponent")) and (a2 > cv)
        is_dead = (not can_p) and (not can_o)
        gw0 = max(0.0, phi(2 * cv, True) - 1.0)
        bw0 = max(0.0, phi(3 * cv, True) - 1.0)
        gl0 = max(0.0, -1.0 - phi(2 * cv, False))
        bl0 = max(0.0, -1.0 - phi(3 * cv, False))
        dWp1 = max(0.0, phi(2 * cv, True) - 1.0) if can_p else 0.0
        dLp1 = max(0.0, -1.0 - phi(2 * cv, False)) if can_p else 0.0
        dWo1 = max(0.0, -1.0 - phi(2 * cv, False)) if can_o else 0.0
        dLo1 = max(0.0, phi(2 * cv, True) - 1.0) if can_o else 0.0
        dLo2 = max(0.0, -1.0 - phi(4 * cv, False) - dLp1) if (can_p and a2 > 2 * cv) else 0.0
        dWp2 = max(0.0, phi(4 * cv, True) - 1.0 - dLo1) if (can_o and a1 > 2 * cv) else 0.0
        max_need = max(a1 if can_p else 0, a2 if can_o else 0)
        rem_depth = (
            0.0
            if is_dead
            else min(4.0, float(np.ceil(np.log2(max(1.0, max_need / cv))))) * 0.25
        )
        bev_flag = 0.0
        jac_jump = 0.0

    tau_p = (dLp1 / max(1e-4, dWp1 + dLp1)) if can_p else 0.5
    return (
        float(owner == "centered" and not is_dead),
        float(owner == "player" and not is_dead),
        float(owner == "opponent" and not is_dead),
        float(is_match),
        gw0, bw0, gl0, bl0,
        dWp1, dLp1, dWo1, dLo1,
        dWp2, dLo2,
        rem_depth, bev_flag, jac_jump,
        tau_p,
    ), is_dead, can_p


def outcome_limits_fast(b) -> tuple[int, int, int, int, bool, int, int]:
    """Roller-perspective board geometry matching ridge_detail::outcome_limits."""
    p_on, o_on = int(b[25]), int(b[0])
    p_pips, o_pips = p_on * 25, o_on * 25
    p_max = 25 if p_on > 0 else 0
    o_min = 0 if o_on > 0 else 25
    opp_in_home = player_in_home = False
    for pt in range(1, 25):
        v = int(b[pt])
        if v > 0:
            p_on += v
            p_pips += v * pt
            if pt > p_max:
                p_max = pt
            if pt >= 19:
                player_in_home = True
        elif v < 0:
            av = -v
            o_on += av
            o_pips += av * (25 - pt)
            if pt < o_min:
                o_min = pt
            if pt <= 6:
                opp_in_home = True
    rc = (p_on == 0) or (o_on == 0) or (p_max < o_min)
    po, oo = 15 - p_on, 15 - o_on
    mw = 1 if oo > 0 else (2 if (rc and not opp_in_home and int(b[0]) == 0) else 3)
    ml = 1 if po > 0 else (2 if (rc and not player_in_home and int(b[25]) == 0) else 3)
    return mw, ml, po, oo, rc, p_pips, o_pips


def bounded_probs_roller(p, mw: int, ml: int) -> list[float]:
    p0 = float(np.clip(p[0], 0.0, 1.0))
    p1 = 0.0 if mw < 2 else float(np.clip(p[1], 0.0, p0))
    p2 = 0.0 if mw < 3 else float(np.clip(p[2], 0.0, p1))
    p3 = 0.0 if ml < 2 else float(np.clip(p[3], 0.0, 1.0 - p0))
    p4 = 0.0 if ml < 3 else float(np.clip(p[4], 0.0, p3))
    return [p0, p1, p2, p3, p4]


def compute_branch_anchors_exact(
    p_raw, exact_aw: int, mw: int, ml: int, rc: bool, pp: int, op: int,
    owner: str, cv: int, a1: int, a2: int, craw: bool, jac: bool, cap: int = 0
):
    """Bit-for-bit match to PcDovnModel::evaluate_branch in cubeful_nnue.h."""
    is_match = a1 > 0 and a2 > 0
    struct_dead = cap > 0 and cv >= cap
    if exact_aw != 0:
        if not is_match:
            val = (1.0 if exact_aw > 0 else -1.0) if (jac and owner == "centered" and not struct_dead) else float(exact_aw)
        else:
            mwc = native.get_met_after(a1, a2, cv * abs(int(exact_aw)), exact_aw > 0, craw)
            val = float(native.mwc2eq(mwc, a1, a2, cv, craw))
        return (val, 0.0, 0.0, 0.0, 0.0, 0.0, val, val, val)

    p = bounded_probs_roller(p_raw, mw, ml)
    ow_e = OWNERS_ENUM[owner]
    opp_ow = OWNERS_ENUM[FLIP_OWNER_STR[owner]]
    rev = [1.0 - p[0], p[3], p[4], p[1], p[2]]
    life_u = float(native.cube_efficiency(p, rc, pp, op))
    life_m = 0.68 if not rc else float(min(0.70, max(0.60, 0.55 + 0.00125 * 0.5 * (pp + op))))

    if not is_match:
        jac_act = bool(jac and owner == "centered" and not struct_dead)
        cl = float(2.0 * p[0] - 1.0 + p[1] - p[3] + p[2] - p[4])
        if jac_act:
            lo, hi = -1.0, 1.0
        else:
            l0, h0 = -float(ml), float(mw)
            anc = min(h0, max(l0, cl))
            lo = anc if (not struct_dead and owner == "player") else l0
            hi = anc if (not struct_dead and owner == "opponent") else h0
        if struct_dead or (hi - lo <= 1e-6):
            val = min(hi, max(lo, cl))
            return (cl, p[0] - 0.5, p[1] - p[3], p[1] + p[3], 0.0, 0.0, val, val, val)
        dead = (2.0 * p[0] - 1.0) if jac_act else cl
        live = float(native.cl2cf(p, cv, ow_e, 1.0, 0, 0, False, jac_act))
        jan = min(hi, max(lo, dead + life_u * (live - dead)))
        # Note: cube_decision_1ply in Python bindings uses cap=0; for finite cap at 2*cv==cap, nxt is minor anchor
        nxt = min(hi, max(lo, -float(native.cube_decision_1ply(rev, cv, opp_ow, life_u, 0, 0, False, jac).optimal_equity)))
        base = jan
    else:
        cl = float(native.mwc2eq(native.cubeless_mwc(p, a1, a2, cv, craw), a1, a2, cv, craw))

        def pay(aw: int) -> float:
            return float(native.mwc2eq(native.get_met_after(a1, a2, cv * abs(aw), aw > 0, craw), a1, a2, cv, craw))

        l0, h0 = pay(-ml), pay(mw)
        cl = min(h0, max(l0, cl))
        can_p = (not struct_dead) and (not craw) and (owner in ("centered", "player")) and (a1 > cv)
        can_o = (not struct_dead) and (not craw) and (owner in ("centered", "opponent")) and (a2 > cv)
        if (not can_p) and (not can_o):
            return (cl, p[0] - 0.5, p[1] - p[3], p[1] + p[3], 0.0, 0.0, cl, cl, cl)
        lo = cl if owner == "player" else l0
        hi = cl if owner == "opponent" else h0
        if hi - lo <= 1e-6:
            return (cl, p[0] - 0.5, p[1] - p[3], p[1] + p[3], 0.0, 0.0, lo, lo, lo)
        dead = cl
        live = float(native.cl2cf(p, cv, ow_e, 1.0, a1, a2, craw, False))
        jan = min(hi, max(lo, float(native.cl2cf(p, cv, ow_e, life_m, a1, a2, craw, False))))
        nxt_m = -float(native.cube_decision_1ply(rev, cv, opp_ow, life_m, a2, a1, craw, False).optimal_equity)
        jan_u = float(native.cl2cf(p, cv, ow_e, life_m, 0, 0, False, owner == "centered"))
        nxt = min(hi, max(lo, jan + (nxt_m - jan_u)))
        base = nxt

    return (cl, p[0] - 0.5, p[1] - p[3], p[1] + p[3], live - dead, nxt - jan, base, lo, hi)


class PcDovnTorch(nn.Module):
    """Exact PyTorch mirror of C++ PcDovnModel (cubeful_nnue.h)."""

    def __init__(
        self,
        mean_c: np.ndarray,
        inv_std_c: np.ndarray,
        mean_r: np.ndarray,
        inv_std_r: np.ndarray,
        board_hidden: int = 32,
        hyper_hidden: int = 128,
        film_rank: int = 8,
        film_hidden: int = 64,
    ):
        super().__init__()
        self.d_cont = len(mean_c)
        self.d_race = len(mean_r)
        self.board_hidden = board_hidden
        self.hyper_hidden = hyper_hidden
        self.film_rank = film_rank
        self.film_hidden = film_hidden

        self.register_buffer("mean_c", torch.from_numpy(mean_c.astype(np.float32)))
        self.register_buffer("inv_std_c", torch.from_numpy(inv_std_c.astype(np.float32)))
        self.register_buffer("mean_r", torch.from_numpy(mean_r.astype(np.float32)))
        self.register_buffer("inv_std_r", torch.from_numpy(inv_std_r.astype(np.float32)))

        # Score-FiLM Outcome Adapter
        self.film_fc1 = nn.Linear(18, film_hidden)
        self.film_fc2 = nn.Linear(film_hidden, film_rank)
        self.film_u_cont = nn.Parameter(torch.zeros(film_rank, self.d_cont, 6))
        self.film_ub_cont = nn.Parameter(torch.zeros(film_rank, 6))
        nn.init.normal_(self.film_u_cont, std=0.005)
        nn.init.zeros_(self.film_fc2.weight)
        nn.init.zeros_(self.film_fc2.bias)

        # Contact Board Basis Projector
        self.cb_fc1 = nn.Linear(self.d_cont, board_hidden)
        self.cb_ub = nn.Linear(board_hidden, 16)
        self.cb_v8 = nn.Linear(board_hidden, 8)

        # Pure-Race Board Basis Projector
        self.rb_fc1 = nn.Linear(self.d_race, 16)
        self.rb_ub = nn.Linear(16, 16)

        # Context HyperNetwork H(psi[18])
        self.hyp_fc1 = nn.Linear(18, hyper_hidden)
        self.hyp_fc2 = nn.Linear(hyper_hidden, hyper_hidden)
        self.hyp_cont = nn.Linear(hyper_hidden, 145)
        self.hyp_race = nn.Linear(hyper_hidden, 145)
        nn.init.normal_(self.hyp_cont.weight, std=0.008)
        nn.init.zeros_(self.hyp_cont.bias)
        nn.init.normal_(self.hyp_race.weight, std=0.008)
        nn.init.zeros_(self.hyp_race.bias)

    def forward_v8_contact(self, xc_raw: torch.Tensor) -> torch.Tensor:
        xn = (xc_raw - self.mean_c) * self.inv_std_c
        return self.cb_v8(F.relu(self.cb_fc1(xn)))

    def forward_score_film_mover(
        self, p5_mover: torch.Tensor, xc_raw: torch.Tensor, psi_mover: torch.Tensor, rc_mask: torch.Tensor
    ) -> torch.Tensor:
        """Tilts post-move mover probs [W, GW, BW, GL, BL] using raw xc (matching C++ apply_score_film_tilt)."""
        inc = psi_mover[:, 3] > 0.5
        active = inc & (~rc_mask)
        if not active.any():
            return p5_mover

        eta = 0.5 * torch.tanh(self.film_fc2(F.silu(self.film_fc1(psi_mover))))  # [N, R]
        # dlog = eta @ ub + einsum("nr,nd,rdo->no", eta, xc_raw, film_u_cont)
        # Compute compactly via (xc_raw @ U_r) weighted by eta:
        proj_r = torch.einsum("nd,rdo->nro", xc_raw, self.film_u_cont) + self.film_ub_cont.unsqueeze(0)
        dlog = (eta.unsqueeze(-1) * proj_r).sum(dim=1).clamp(-2.5, 2.5)

        q0 = p5_mover[:, 2].clamp(min=0.0)
        q1 = (p5_mover[:, 1] - p5_mover[:, 2]).clamp(min=0.0)
        q2 = (p5_mover[:, 0] - p5_mover[:, 1]).clamp(min=0.0)
        q3 = ((1.0 - p5_mover[:, 0]) - p5_mover[:, 3]).clamp(min=0.0)
        q4 = (p5_mover[:, 3] - p5_mover[:, 4]).clamp(min=0.0)
        q5 = p5_mover[:, 4].clamp(min=0.0)
        q = torch.stack([q0, q1, q2, q3, q4, q5], dim=-1)
        qt = q * torch.exp(dlog)
        qt = qt / qt.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        p5_tilted = torch.stack([
            qt[:, 0] + qt[:, 1] + qt[:, 2],
            qt[:, 0] + qt[:, 1],
            qt[:, 0],
            qt[:, 4] + qt[:, 5],
            qt[:, 5],
        ], dim=-1)
        return torch.where(active.unsqueeze(-1), p5_tilted, p5_mover)

    def compute_u_board(self, xc_raw: torch.Tensor, xr_raw: torch.Tensor, rc_mask: torch.Tensor) -> torch.Tensor:
        xcn = (xc_raw - self.mean_c) * self.inv_std_c
        ub_c = self.cb_ub(F.relu(self.cb_fc1(xcn)))
        xrn = (xr_raw - self.mean_r) * self.inv_std_r
        ub_r = self.rb_ub(F.relu(self.rb_fc1(xrn)))
        return torch.where(rc_mask.unsqueeze(-1), ub_r, ub_c)

    def eval_branch(
        self, u_b: torch.Tensor, rc_mask: torch.Tensor, psi: torch.Tensor, anc9: torch.Tensor
    ) -> torch.Tensor:
        s6 = anc9[:, :6]
        base, lo, hi = anc9[:, 6], anc9[:, 7], anc9[:, 8]
        is_live = ((hi - lo) > 1e-6).float()

        h = F.silu(self.hyp_fc2(F.silu(self.hyp_fc1(psi))))
        raw_c = self.hyp_cont(h)
        raw_r = self.hyp_race(h)
        raw = torch.where(rc_mask.unsqueeze(-1), raw_r, raw_c)

        w_s = raw[:, :96].view(-1, 6, 16)
        b_q = raw[:, 96:112]
        g_b = 1.0 + 0.5 * torch.tanh(raw[:, 112:128])
        v_o = raw[:, 128:144]
        c0 = raw[:, 144]

        pre = u_b * g_b + torch.einsum("ni,nik->nk", s6, w_s) + b_q
        delta = c0 + (F.relu(pre) * v_o).sum(dim=-1)
        return torch.max(lo, torch.min(hi, base + is_live * delta))

    @torch.no_grad()
    def export_to_pcfn(
        self,
        out_path: Path,
        *,
        routing_mode: int = 0,
        has_score_film: bool = True,
        canonical_1ply_checker: bool = True,
        n_contact_heads: int = 20,
        soft_gate_wb: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> Path:
        m = self.cpu()
        tensors: list[np.ndarray] = []
        if routing_mode == 2:
            assert soft_gate_wb is not None
            tensors.extend([soft_gate_wb[0], soft_gate_wb[1]])

        if has_score_film:
            tensors.extend([
                m.film_fc1.weight.T.contiguous().numpy(),
                m.film_fc1.bias.contiguous().numpy(),
                m.film_fc2.weight.T.contiguous().numpy(),
                m.film_fc2.bias.contiguous().numpy(),
                m.film_u_cont.contiguous().numpy(),
                m.film_ub_cont.contiguous().numpy(),
            ])

        # Fold standardization directly into cb_fc1 and rb_fc1 weights & biases!
        cw1_f = m.cb_fc1.weight * m.inv_std_c.unsqueeze(0)
        cb1_f = m.cb_fc1.bias - (cw1_f @ m.mean_c)
        tensors.extend([
            cw1_f.T.contiguous().numpy(),
            cb1_f.contiguous().numpy(),
            m.cb_ub.weight.T.contiguous().numpy(),
            m.cb_ub.bias.contiguous().numpy(),
            m.cb_v8.weight.T.contiguous().numpy(),
            m.cb_v8.bias.contiguous().numpy(),
        ])

        rw1_f = m.rb_fc1.weight * m.inv_std_r.unsqueeze(0)
        rb1_f = m.rb_fc1.bias - (rw1_f @ m.mean_r)
        tensors.extend([
            rw1_f.T.contiguous().numpy(),
            rb1_f.contiguous().numpy(),
            m.rb_ub.weight.T.contiguous().numpy(),
            m.rb_ub.bias.contiguous().numpy(),
        ])

        tensors.extend([
            m.hyp_fc1.weight.T.contiguous().numpy(),
            m.hyp_fc1.bias.contiguous().numpy(),
            m.hyp_fc2.weight.T.contiguous().numpy(),
            m.hyp_fc2.bias.contiguous().numpy(),
            m.hyp_cont.weight.T.contiguous().numpy(),
            m.hyp_cont.bias.contiguous().numpy(),
            m.hyp_race.weight.T.contiguous().numpy(),
            m.hyp_race.bias.contiguous().numpy(),
        ])

        res = export_pcfn(
            out_path,
            routing_mode=routing_mode,
            has_score_film=has_score_film,
            canonical_1ply_checker=canonical_1ply_checker,
            has_race_spline=True,
            cont_stem_pairs=160,
            cont_globals=44,
            race_stem_pairs=64,
            race_globals=6,
            n_contact_heads=n_contact_heads,
            board_hidden=self.board_hidden,
            hyper_hidden=self.hyper_hidden,
            film_rank=self.film_rank,
            film_hidden=self.film_hidden,
            tensors_ordered=tensors,
        )
        self.to(DEVICE)
        return res
