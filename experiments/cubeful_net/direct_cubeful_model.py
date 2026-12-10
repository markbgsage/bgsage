#!/usr/bin/env python3
"""PyTorch mirror, .dcfn exporter, and official PR benchmark scorer for DirectCubefulEngine.

Probability-free direct cubeful evaluator:
  - Does NOT compute or return cubeless probabilities [W, GW, BW, GL, BL] anywhere!
  - Maps (board_latents_no_prob, universal_payoff_psi20(cube, score, rules)) -> scalar cubeful equity.
"""

from __future__ import annotations

import struct
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common_utils import BLUNDER_THRESHOLD, TRIVIAL_SPREAD, _is_trivial_cube, native
from pcdovn_model import FLIP_OWNER_STR, OWNERS_ENUM, outcome_limits_fast

DCFN_MAGIC = 0x4E464344  # "DCFN"
PSI_DIM = 20
CONT_PHI_DIM = 64
RACE_PHI_DIM = 32
CONT_KINKS = 24
RACE_KINKS = 16
CONT_HEAD_OUT = CONT_PHI_DIM + 1 + CONT_KINKS * CONT_PHI_DIM + CONT_KINKS + CONT_KINKS  # 1649
RACE_HEAD_OUT = RACE_PHI_DIM + 1 + RACE_KINKS * RACE_PHI_DIM + RACE_KINKS + RACE_KINKS  # 577


@lru_cache(maxsize=131072)
def universal_payoff_psi20(
    owner: str, cv: int, a1: int, a2: int, craw: bool, jacoby: bool, beaver: bool, cap: int = 0
):
    """Bit-for-bit match to dcfn_detail::universal_payoff_psi20 in direct_cubeful.h."""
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
        gw_turn = 1.0
        gl_turn = 1.0
    else:
        def phi(pts: int, win: bool) -> float:
            return float(native.mwc2eq(native.get_met_after(a1, a2, pts, win, craw), a1, a2, cv, craw))

        def phi2(pts: int, win: bool) -> float:
            return float(native.mwc2eq(native.get_met_after(a1, a2, pts, win, craw), a1, a2, 2 * cv, craw))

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
        gw_turn = max(0.0, phi2(4 * cv, True) - 1.0) if (not is_dead and a1 > 2 * cv) else 0.0
        gl_turn = max(0.0, -1.0 - phi2(4 * cv, False)) if (not is_dead and a2 > 2 * cv) else 0.0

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
        gw_turn, gl_turn,
    ), is_dead, can_p


@lru_cache(maxsize=131072)
def structural_bounds_py(
    mw: int, ml: int, owner: str, cv: int, a1: int, a2: int, craw: bool, jac: bool, cap: int = 0
) -> tuple[float, float]:
    """Pure structural rule bounds matching dcfn_detail::structural_bounds (zero probabilities!)."""
    is_match = a1 > 0 and a2 > 0
    struct_dead = cap > 0 and cv >= cap
    if not is_match:
        if jac and owner == "centered" and not struct_dead:
            return (-1.0, 1.0)
        return (-float(ml), float(mw))
    l0 = float(native.mwc2eq(native.get_met_after(a1, a2, cv * int(ml), False, craw), a1, a2, cv, craw))
    h0 = float(native.mwc2eq(native.get_met_after(a1, a2, cv * int(mw), True, craw), a1, a2, cv, craw))
    return (l0, h0)


class DirectCubefulTorch(nn.Module):
    """Exact PyTorch mirror of C++ DirectCubefulEngine (direct_cubeful.h).

    Zero cubeless probabilities anywhere!
    """

    def __init__(
        self,
        mean_c: np.ndarray,
        inv_std_c: np.ndarray,
        mean_r: np.ndarray,
        inv_std_r: np.ndarray,
        hyper_hidden: int = 128,
    ):
        super().__init__()
        self.hyper_hidden = hyper_hidden
        self.register_buffer("mean_c", torch.from_numpy(mean_c.astype(np.float32)))
        self.register_buffer("inv_std_c", torch.from_numpy(inv_std_c.astype(np.float32)))
        self.register_buffer("mean_r", torch.from_numpy(mean_r.astype(np.float32)))
        self.register_buffer("inv_std_r", torch.from_numpy(inv_std_r.astype(np.float32)))

        # Learned tactical/volatility bottleneck projectors
        self.ct_fc = nn.Linear(204, 24)
        self.rt_fc = nn.Linear(70, 16)
        nn.init.normal_(self.rt_fc.weight, std=0.01)
        nn.init.zeros_(self.rt_fc.bias)

        # Context HyperNetwork H(psi[20]) -> compiled direct value heads
        self.hyp_fc1 = nn.Linear(PSI_DIM, hyper_hidden)
        self.hyp_fc2 = nn.Linear(hyper_hidden, hyper_hidden)
        self.hyp_cont = nn.Linear(hyper_hidden, CONT_HEAD_OUT)
        self.hyp_race = nn.Linear(hyper_hidden, RACE_HEAD_OUT)
        nn.init.normal_(self.hyp_cont.weight, std=0.01)
        nn.init.zeros_(self.hyp_cont.bias)
        nn.init.normal_(self.hyp_race.weight, std=0.01)
        nn.init.zeros_(self.hyp_race.bias)

    def build_phi(
        self,
        xc_raw: torch.Tensor,
        xr_raw: torch.Tensor,
        bc40: torch.Tensor,
        br32: torch.Tensor,
        rc_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (phi_c[N, 64], phi_r[N, 32])."""
        ztac_c = F.relu(self.ct_fc((xc_raw - self.mean_c) * self.inv_std_c))
        phi_c = torch.cat([bc40, ztac_c], dim=-1)  # [N, 64]

        ztac_r = F.relu(self.rt_fc((xr_raw - self.mean_r) * self.inv_std_r))
        phi_r = torch.cat([br32[:, :12], br32[:, 12:28] + ztac_r, br32[:, 28:32]], dim=-1)  # [N, 32]
        return phi_c, phi_r

    def eval_branch(
        self,
        phi_c: torch.Tensor,
        phi_r: torch.Tensor,
        rc_mask: torch.Tensor,
        psi20: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
    ) -> torch.Tensor:
        h = F.silu(self.hyp_fc2(F.silu(self.hyp_fc1(psi20))))

        # Contact evaluation: 64 -> 1 + 64 -> 24 -> 1
        rc_out = self.hyp_cont(h)
        wc_lin = rc_out[:, :64]
        bc0 = rc_out[:, 64]
        wc1 = rc_out[:, 65 : 65 + 64 * 24].view(-1, 64, 24)
        bc1 = rc_out[:, 65 + 64 * 24 : 65 + 64 * 24 + 24]
        vc1 = rc_out[:, 65 + 64 * 24 + 24 :]
        pre_c = torch.bmm(phi_c.unsqueeze(1), wc1).squeeze(1) + bc1
        val_c = bc0 + (phi_c * wc_lin).sum(dim=-1) + (F.relu(pre_c) * vc1).sum(dim=-1)

        # Pure-race evaluation: 32 -> 1 + 32 -> 16 -> 1
        rr_out = self.hyp_race(h)
        wr_lin = rr_out[:, :32]
        br0 = rr_out[:, 32]
        wr1 = rr_out[:, 33 : 33 + 32 * 16].view(-1, 32, 16)
        br1 = rr_out[:, 33 + 32 * 16 : 33 + 32 * 16 + 16]
        vr1 = rr_out[:, 33 + 32 * 16 + 16 :]
        pre_r = torch.bmm(phi_r.unsqueeze(1), wr1).squeeze(1) + br1
        val_r = br0 + (phi_r * wr_lin).sum(dim=-1) + (F.relu(pre_r) * vr1).sum(dim=-1)

        val = torch.where(rc_mask, val_r, val_c)
        return torch.max(lo, torch.min(hi, val))

    @torch.no_grad()
    def export_to_dcfn(self, out_path: Path, *, canonical_1ply: bool = False) -> Path:
        dev = next(self.parameters()).device
        m = self.cpu()
        flags = 1 if canonical_1ply else 0
        hdr = struct.pack(
            "<16I",
            DCFN_MAGIC,
            1,
            flags,
            160, 44, 24, 24,
            64, 6, 16, 16,
            PSI_DIM,
            self.hyper_hidden,
            CONT_KINKS,
            RACE_KINKS,
            0,
        )
        assert len(hdr) == 64

        # Fold input standardization into ct_fc and rt_fc
        ct_w_f = m.ct_fc.weight * m.inv_std_c.unsqueeze(0)
        ct_b_f = m.ct_fc.bias - (ct_w_f @ m.mean_c)
        rt_w_f = m.rt_fc.weight * m.inv_std_r.unsqueeze(0)
        rt_b_f = m.rt_fc.bias - (rt_w_f @ m.mean_r)

        tensors = [
            ct_w_f.T.contiguous().numpy(),
            ct_b_f.contiguous().numpy(),
            rt_w_f.T.contiguous().numpy(),
            rt_b_f.contiguous().numpy(),
            m.hyp_fc1.weight.T.contiguous().numpy(),
            m.hyp_fc1.bias.contiguous().numpy(),
            m.hyp_fc2.weight.T.contiguous().numpy(),
            m.hyp_fc2.bias.contiguous().numpy(),
            m.hyp_cont.weight.T.contiguous().numpy(),
            m.hyp_cont.bias.contiguous().numpy(),
            m.hyp_race.weight.T.contiguous().numpy(),
            m.hyp_race.bias.contiguous().numpy(),
        ]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            f.write(hdr)
            for arr in tensors:
                f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        self.to(dev)
        return out_path


def score_direct_benchmark(
    decs: list[dict],
    eng,
    *,
    n_plies: int = 1,
    is_match: bool = False,
    n_threads: int = 6,
    jacoby: bool = True,
    beaver: bool = True,
) -> dict:
    """Exact official PR scorer matching score_exact_benchmark in common_utils.py 100%,
    using ONLY DirectCubefulEngine's probability-free cubeful outputs.
    """
    t0 = time.perf_counter()
    chk_idx, chk_inp = [], []
    cub_idx, cub_inp = [], []
    for i, d in enumerate(decs):
        kind = d.get("kind", d.get("decision_type", "checker"))
        if kind == "checker":
            if len(d["moves"]) < 2:
                continue
            chk_idx.append(i)
            inp = dict(
                board=d["board"],
                die1=d["dice"][0],
                die2=d["dice"][1],
                cube_value=d["cube_value"],
                cube_owner=d["cube_owner"],
            )
            if is_match or d.get("away1", 0) > 0:
                inp.update(away1=d["away1"], away2=d["away2"], is_crawford=d.get("is_crawford", False))
            chk_inp.append(inp)
        elif kind == "cube":
            if d["cube_owner"] == "opponent":
                continue
            cub_idx.append(i)
            inp = dict(board=d["board"], cube_value=d["cube_value"], cube_owner=d["cube_owner"])
            if is_match or d.get("away1", 0) > 0:
                inp.update(away1=d["away1"], away2=d["away2"], is_crawford=d.get("is_crawford", False))
            cub_inp.append(inp)

    chk_out = (
        eng.batch_checker_play(
            chk_inp, n_plies=n_plies, n_threads=n_threads, jacoby=not is_match and jacoby, beaver=not is_match and beaver
        )
        if chk_inp
        else []
    )
    cub_out = (
        eng.batch_cube_action(
            cub_inp, n_plies=n_plies, n_threads=n_threads, jacoby=not is_match and jacoby, beaver=not is_match and beaver
        )
        if cub_inp
        else []
    )
    elapsed = time.perf_counter() - t0

    chk_err, chk_n, chk_bl = 0.0, 0, 0
    div_err, div_n = 0.0, 0
    aln_err, aln_n = 0.0, 0
    chk_contact_err, chk_contact_n = 0.0, 0
    chk_race_err, chk_race_n = 0.0, 0
    dbl_err, dbl_n, dbl_bl = 0.0, 0, 0
    owned_err, owned_n = 0.0, 0
    tak_err, tak_n, tak_bl = 0.0, 0, 0
    cube_errs_detail = Counter()

    for r_i, i in enumerate(chk_idx):
        d = decs[i]
        moves = d["moves"]
        best_eq = max(m["equity"] for m in moves)
        best_cf_b = tuple(max(moves, key=lambda m: m["equity"])["board"])
        has_cl = all("cubeless_equity" in m and m["cubeless_equity"] is not None for m in moves)
        is_div = False
        if has_cl:
            best_cl_b = tuple(max(moves, key=lambda m: m["cubeless_equity"])["board"])
            is_div = best_cf_b != best_cl_b
        eq_map = {tuple(m["board"]): m["equity"] for m in moves}
        mvs = chk_out[r_i]
        if not mvs:
            continue
        pick = tuple(mvs[0].board)
        if pick not in eq_map:
            continue
        err = max(0.0, best_eq - eq_map[pick])
        chk_err += err
        chk_n += 1
        if err > BLUNDER_THRESHOLD:
            chk_bl += 1
        if is_div:
            div_err += err
            div_n += 1
        else:
            aln_err += err
            aln_n += 1
        _, _, _, _, rc, _, _ = outcome_limits_fast(d["board"])
        if rc:
            chk_race_err += err
            chk_race_n += 1
        else:
            chk_contact_err += err
            chk_contact_n += 1

    for r_i, i in enumerate(cub_idx):
        d = decs[i]
        nd, dt, dp = d["equity_nd"], d["equity_dt"], d["equity_dp"]
        has_double = d.get("has_double")
        has_take = d.get("has_take")
        if has_double is None:
            has_double = not _is_trivial_cube(nd, dt, dp)
            sh_dbl_ref = min(dt, dp) > nd
            has_take = sh_dbl_ref and (abs(dt - dp) >= TRIVIAL_SPREAD or bool(d.get("is_beaver")))
        res = cub_out[r_i]
        if has_double:
            opt = max(nd, min(dt, dp))
            act = min(dt, dp) if res.should_double else nd
            err = max(0.0, opt - act)
            dbl_err += err
            dbl_n += 1
            if d.get("cube_owner") == "player":
                owned_err += err
                owned_n += 1
            if err > BLUNDER_THRESHOLD:
                dbl_bl += 1
                cube_errs_detail["false_double_blunder" if res.should_double else "missed_double_blunder"] += 1
            elif err > 1e-6:
                cube_errs_detail["false_double_err" if res.should_double else "missed_double_err"] += 1
        if has_take:
            opt_t = min(dt, dp)
            act_t = dt if res.should_take else dp
            err = max(0.0, act_t - opt_t)
            tak_err += err
            tak_n += 1
            if err > BLUNDER_THRESHOLD:
                tak_bl += 1
                cube_errs_detail["wrong_take_blunder" if res.should_take else "wrong_pass_blunder"] += 1
            elif err > 1e-6:
                cube_errs_detail["wrong_take_err" if res.should_take else "wrong_pass_err"] += 1

    tot_err = chk_err + dbl_err + tak_err
    tot_n = chk_n + dbl_n + tak_n
    cub_n = dbl_n + tak_n
    cub_err = dbl_err + tak_err
    pr = lambda e, n: (e / n) * 500.0 if n > 0 else 0.0
    return dict(
        total_pr=pr(tot_err, tot_n),
        checker_pr=pr(chk_err, chk_n),
        checker_contact_pr=pr(chk_contact_err, chk_contact_n),
        checker_race_pr=pr(chk_race_err, chk_race_n),
        checker_div_pr=pr(div_err, div_n),
        checker_aln_pr=pr(aln_err, aln_n),
        cube_pr=pr(cub_err, cub_n),
        double_pr=pr(dbl_err, dbl_n),
        take_pr=pr(tak_err, tak_n),
        owned_double_pr=pr(owned_err, owned_n),
        blunders=chk_bl + dbl_bl + tak_bl,
        chk_blunders=chk_bl,
        cub_blunders=dbl_bl + tak_bl,
        details=dict(cube_errs_detail),
        counts=dict(
            total=tot_n,
            checker=chk_n,
            contact=chk_contact_n,
            race=chk_race_n,
            div=div_n,
            double=dbl_n,
            take=tak_n,
            owned=owned_n,
        ),
        elapsed_s=elapsed,
    )
