#!/usr/bin/env python3
"""Distill Stage 12 Unlimited (`branch_net`, 16-unit tanh) and Match (`match_fast`, 64x32 tanh)
cube-vig models directly onto Stage 12's 1-ply probabilities + O(1)-cached `CheckerTactics` (52 features,
0 ns TLS hit from `EXT56` `contact_net_`, 0.0f on pure races) + 24x31 pre-tabulated point embeddings.

Runtime cost in C++ (`cube_vig_stage12.inc`):
  - Pure race: ~15 ns (13 FMAs, zero `contact_aux` calls, zero point lookups)
  - Contact:   ~25-30 ns (4-stream AVX2 72-row PackedUnlim72 + 24 table adds, zero `contact_aux` recompute!)
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
DROPBOX_DATA = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage\data")

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))

import bgbot_cpp as native
import nn_arch_micro

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CUBE_VIG_DIR = BGSAGE_ROOT / "experiments" / "cube_vig"
DATA_POP = CUBE_VIG_DIR / "artifacts" / "cube_vig_population_bounded_refresh"
FORECAST_DIR = CUBE_VIG_DIR / "artifacts_rule_transfer" / "forecasts"
MATCH_FAST_ART = CUBE_VIG_DIR / "artifacts_match_fast"
MATCH_LABELS = CUBE_VIG_DIR / "artifacts_rule_transfer" / "rollout_vig_targets.jsonl.gz"

OWNERS = {
    "centered": native.CubeOwner.CENTERED,
    "player": native.CubeOwner.PLAYER,
    "opponent": native.CubeOwner.OPPONENT,
}
FLIP_OWNER = {"centered": "centered", "player": "opponent", "opponent": "player"}


def find_data_file(name: str) -> Path | None:
    p1 = BGSAGE_ROOT / "data" / name
    if p1.exists():
        return p1
    p2 = DROPBOX_DATA / name
    if p2.exists():
        return p2
    return None


def read_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def flip_boards_np(boards_i8: np.ndarray) -> np.ndarray:
    fl = np.empty_like(boards_i8)
    fl[:, 0] = boards_i8[:, 25]
    fl[:, 25] = boards_i8[:, 0]
    fl[:, 1:25] = -boards_i8[:, 24:0:-1]
    return fl


def outcome_limits_board(b: list[int] | np.ndarray) -> tuple[float, float, int, int, bool, int, int]:
    p_on = int(b[25])
    o_on = int(b[0])
    p_pips = p_on * 25
    o_pips = o_on * 25
    p_max = 25 if p_on > 0 else 0
    o_min = 0 if o_on > 0 else 25
    opp_in_home = False
    player_in_home = False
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
    is_rc = (p_on == 0) or (o_on == 0) or (p_max < o_min)
    p_off = 15 - p_on
    o_off = 15 - o_on
    max_win = 1.0 if o_off > 0 else (2.0 if (is_rc and not opp_in_home and int(b[0]) == 0) else 3.0)
    max_loss = 1.0 if p_off > 0 else (2.0 if (is_rc and not player_in_home and int(b[25]) == 0) else 3.0)
    return max_win, max_loss, p_off, o_off, is_rc, p_pips, o_pips


def ref_cube_life(is_rc: bool, pp: int, op: int) -> float:
    if not is_rc:
        return 0.68
    avg = 0.5 * (pp + op)
    return float(min(0.70, max(0.60, 0.55 + 0.00125 * avg)))


def bounded_probs_np(raw: np.ndarray, max_win: np.ndarray, max_loss: np.ndarray) -> np.ndarray:
    p = raw.copy()
    p[:, 0] = np.clip(p[:, 0], 0.0, 1.0)
    p[:, 1] = np.where(max_win < 2.0, 0.0, np.clip(p[:, 1], 0.0, p[:, 0]))
    p[:, 2] = np.where(max_win < 3.0, 0.0, np.clip(p[:, 2], 0.0, p[:, 1]))
    p[:, 3] = np.where(max_loss < 2.0, 0.0, np.clip(p[:, 3], 0.0, 1.0 - p[:, 0]))
    p[:, 4] = np.where(max_loss < 3.0, 0.0, np.clip(p[:, 4], 0.0, p[:, 3]))
    return p


def cubeless_eq_np(p: np.ndarray) -> np.ndarray:
    return (2.0 * p[:, 0] - 1.0) + (p[:, 1] - p[:, 3]) + (p[:, 2] - p[:, 4])


def aggregate_unlimited(nd: np.ndarray, take: np.ndarray, can_offer: np.ndarray, beaver: np.ndarray) -> np.ndarray:
    dt = 2.0 * take
    eff = np.where(beaver, np.minimum(dt, 2.0 * dt), dt)
    return np.where(can_offer, np.maximum(nd, np.minimum(1.0, eff)), nd)


def evaluate_post_boards_with_bearoff(
    flipped_i8: np.ndarray, race_hnfl: Path, contact_hnfl: Path, bdb
) -> np.ndarray:
    q = nn_arch_micro.eval_hybrid_probs_batch(flipped_i8, str(race_hnfl), str(contact_hnfl))
    if bdb is not None:
        for i in range(len(flipped_i8)):
            bl = flipped_i8[i].tolist()
            if bdb.is_bearoff(bl):
                q[i] = bdb.lookup_probs(bl, True)
    return q


def build_unlimited_split(
    split: str,
    race_hnfl: Path,
    contact_hnfl: Path,
    bdb,
) -> tuple[list[dict], dict[str, np.ndarray], dict[str, np.ndarray]]:
    rows = read_jsonl_gz(DATA_POP / split / "draw.jsonl.gz")
    label_rows = read_jsonl_gz(DATA_POP / split / "labels" / "labels.jsonl.gz")
    lmap = {r["id"]: r for r in label_rows}

    n = len(rows)
    boards_i8 = np.array([r["board"] for r in rows], dtype=np.int8)
    flipped_i8 = flip_boards_np(boards_i8)

    q = evaluate_post_boards_with_bearoff(flipped_i8, race_hnfl, contact_hnfl, bdb)
    raw_p = np.empty_like(q)
    raw_p[:, 0] = np.float32(1.0) - q[:, 0]
    raw_p[:, 1] = q[:, 3]
    raw_p[:, 2] = q[:, 4]
    raw_p[:, 3] = q[:, 1]
    raw_p[:, 4] = q[:, 2]

    # Exact 52 CheckerTactics of `board` (= compute_cube_vig_tactics(board) in C++)
    tactics52 = nn_arch_micro.encode_ext56_batch(boards_i8)[:, :52].copy()

    # 24-point slot IDs: p * 31 + (clamp(board[p+1], -15, 15) + 15) in [0..743]
    pts_clamped = np.clip(boards_i8[:, 1:25].astype(np.int32), -15, 15) + 15  # [N, 24], empty == 15
    pt_offsets = (np.arange(24, dtype=np.int32) * 31)[None, :]
    pt_ids = (pt_offsets + pts_clamped).astype(np.int64)  # [N, 24]

    max_win = np.empty(n, dtype=np.float32)
    max_loss = np.empty(n, dtype=np.float32)
    p_off = np.empty(n, dtype=np.float32)
    o_off = np.empty(n, dtype=np.float32)
    race = np.empty(n, dtype=np.float32)
    pp = np.empty(n, dtype=np.float32)
    op = np.empty(n, dtype=np.float32)
    life = np.empty(n, dtype=np.float32)
    owner_code = np.empty(n, dtype=np.int32)
    jacoby = np.empty(n, dtype=bool)
    beaver = np.empty(n, dtype=bool)

    for i, r in enumerate(rows):
        mw, ml, po, oo, rc, p1, p2 = outcome_limits_board(r["board"])
        max_win[i], max_loss[i], p_off[i], o_off[i] = mw, ml, po, oo
        race[i], pp[i], op[i] = float(rc), float(p1), float(p2)
        life[i] = ref_cube_life(rc, p1, p2)
        owner_code[i] = {"centered": 0, "player": 1, "opponent": 2}[r["owner"]]
        jacoby[i] = bool(r["jacoby"])
        beaver[i] = bool(r["beaver"])

    # Pure-race boards skip tactics & point table completely at inference (0 ns + smooth race vig!)
    race_mask = race > 0.5
    tactics52[race_mask] = 0.0
    pt_ids[race_mask] = (np.arange(24, dtype=np.int64) * 31 + 15)[None, :]  # empty state (zero-centered!)

    p = bounded_probs_np(raw_p, max_win, max_loss)
    cl = cubeless_eq_np(raw_p).astype(np.float32)

    b_dead = np.empty(n, dtype=np.float32)
    b_live = np.empty(n, dtype=np.float32)
    t_dead = np.empty(n, dtype=np.float32)
    t_live = np.empty(n, dtype=np.float32)
    lo = np.empty(n, dtype=np.float32)
    hi = np.empty(n, dtype=np.float32)
    take_lo = -max_loss.copy()
    take_hi = np.clip(cl, take_lo, max_win)

    for i, r in enumerate(rows):
        plist = p[i].tolist()
        cv = int(r["cube_value"])
        ow = OWNERS[r["owner"]]
        jac_act = bool(owner_code[i] == 0 and jacoby[i])
        b_dead[i] = native.cl2cf(plist, cv, ow, 0.0, 0, 0, False, jac_act)
        b_live[i] = native.cl2cf(plist, cv, ow, 1.0, 0, 0, False, jac_act)
        t_dead[i] = native.cl2cf(plist, 2 * cv, native.CubeOwner.OPPONENT, 0.0, 0, 0, False, False)
        t_live[i] = native.cl2cf(plist, 2 * cv, native.CubeOwner.OPPONENT, 1.0, 0, 0, False, False)
        if jac_act:
            lo[i], hi[i] = -1.0, 1.0
        else:
            l0, h0_b = -max_loss[i], max_win[i]
            anc = float(np.clip(cl[i], l0, h0_b))
            lo[i] = anc if owner_code[i] == 1 else l0
            hi[i] = anc if owner_code[i] == 2 else h0_b

    pos13 = np.column_stack([
        p[:, 0],
        p[:, 0] * (1.0 - p[:, 0]),
        p[:, 1] + p[:, 3],
        p[:, 1] - p[:, 3],
        p[:, 2] + p[:, 4],
        race,
        pp,
        op,
        op - pp,
        boards_i8[:, 25].astype(np.float32),
        boards_i8[:, 0].astype(np.float32),
        p_off,
        o_off,
    ]).astype(np.float32)

    shared = np.column_stack([pos13, tactics52]).astype(np.float32)  # [N, 65]

    nd_base_raw = b_dead + life * (b_live - b_dead)
    tk_base_raw = t_dead + life * (t_live - t_dead)
    nd_base_clamped = np.clip(nd_base_raw, lo, hi)
    tk_base_clamped = np.clip(tk_base_raw, take_lo, take_hi)

    br_nd = np.column_stack([
        (owner_code == 0).astype(np.float32),
        (owner_code == 1).astype(np.float32),
        ((owner_code == 0) & jacoby).astype(np.float32),
        cl,
        b_dead,
        b_live,
        b_live - b_dead,
        life,
        nd_base_raw,
    ]).astype(np.float32)

    br_tk = np.column_stack([
        np.zeros(n, dtype=np.float32),
        np.zeros(n, dtype=np.float32),
        np.zeros(n, dtype=np.float32),
        cl,
        t_dead,
        t_live,
        t_live - t_dead,
        life,
        tk_base_raw,
    ]).astype(np.float32)

    can_offer = owner_code != 2
    labels = {
        "target_cf": np.array([lmap[r["id"]]["target_cf"] for r in rows], dtype=np.float32),
        "target_cl": np.array([lmap[r["id"]]["target_cl"] for r in rows], dtype=np.float32),
        "equity_nd": np.array([lmap[r["id"]]["equity_nd"] for r in rows], dtype=np.float32),
        "equity_dt": np.array(
            [lmap[r["id"]]["equity_dt"] if lmap[r["id"]].get("equity_dt") is not None else 0.0 for r in rows],
            dtype=np.float32,
        ),
    }

    feats = {
        "shared": shared,
        "pt_ids": pt_ids,
        "tactics52": tactics52,
        "br_nd": br_nd,
        "br_tk": br_tk,
        "p": p,
        "cl": cl,
        "race": race.astype(bool),
        "pp": pp,
        "op": op,
        "life": life,
        "p_off": p_off,
        "o_off": o_off,
        "max_win": max_win,
        "max_loss": max_loss,
        "nd_base": nd_base_clamped,
        "tk_base": tk_base_clamped,
        "lo": lo,
        "hi": hi,
        "take_lo": take_lo,
        "take_hi": take_hi,
        "can_offer": can_offer,
        "beaver": beaver,
        "owner_code": owner_code,
    }
    return rows, feats, labels


class FastPointVigNet(nn.Module):
    def __init__(self, width: int = 16):
        super().__init__()
        self.width = width
        self.lin_pos = nn.Linear(13, width, bias=True)
        self.lin_tac = nn.Linear(52, width, bias=False)
        self.lin_br = nn.Linear(9, width, bias=False)
        self.pt_emb = nn.EmbeddingBag(24 * 31, width, mode="sum")
        nn.init.zeros_(self.pt_emb.weight)
        self.out = nn.Linear(width, 1, bias=True)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def zero_center_pt_table_(self) -> None:
        with torch.no_grad():
            w = self.pt_emb.weight.view(24, 31, self.width)
            w.sub_(w[:, 15:16, :].clone())

    def forward_with_hidden(self, x: torch.Tensor, pt_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Subtract empty-slot embedding dynamically so empty/race boards contribute exact 0.0
        w3 = self.pt_emb.weight.view(24, 31, self.width)
        w_zc = (w3 - w3[:, 15:16, :]).reshape(24 * 31, self.width)
        pt_sum = nn.functional.embedding_bag(pt_ids, w_zc, mode="sum")
        z = self.lin_pos(x[:, :13]) + self.lin_tac(x[:, 13:65]) + pt_sum + self.lin_br(x[:, 65:])
        t = torch.tanh(z)
        return self.out(t).flatten(), t

    def jacobian_board_penalty(self, t: torch.Tensor) -> torch.Tensor:
        sech2_w2 = (1.0 - t.square()) * self.out.weight  # [B, W]
        grad_tac = sech2_w2 @ self.lin_tac.weight        # [B, 52]
        w3 = self.pt_emb.weight.view(24, 31, self.width)
        w_zc = w3 - w3[:, 15:16, :]
        # Smooth adjacent checker-count finite differences across sibling moves!
        diff_pt = (w_zc[:, 1:, :] - w_zc[:, :-1, :]).square().mean()
        return grad_tac.square().sum(dim=-1).mean() + 0.5 * diff_pt

    def export_weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.zero_center_pt_table_()
        w1 = torch.cat(
            [self.lin_pos.weight, self.lin_tac.weight, self.lin_br.weight], dim=1
        ).detach().cpu().numpy().astype(np.float32)  # [16, 74]
        b1 = self.lin_pos.bias.detach().cpu().numpy().astype(np.float32)
        pt_w = self.pt_emb.weight.view(24, 31, self.width).detach().cpu().numpy().astype(np.float32)
        w2 = self.out.weight.detach().cpu().numpy().astype(np.float32)[0]
        b2 = self.out.bias.detach().cpu().numpy().astype(np.float32)
        return w1, b1, pt_w, w2, b2


def fit_and_select_unlimited(
    tr_f: dict[str, np.ndarray],
    tr_l: dict[str, np.ndarray],
    va_f: dict[str, np.ndarray],
    va_l: dict[str, np.ndarray],
    te_f: dict[str, np.ndarray],
    te_l: dict[str, np.ndarray],
) -> tuple[dict, dict]:
    a_tr = np.column_stack([tr_f["shared"], tr_f["br_nd"]])
    b_tr = np.column_stack([tr_f["shared"], tr_f["br_tk"]])
    use_tr = tr_f["can_offer"]
    stacked = np.vstack([a_tr, b_tr[use_tr]])
    mean = stacked.mean(axis=0, dtype=np.float64).astype(np.float32)
    std_raw = stacked.std(axis=0, dtype=np.float64)
    min_scale = np.full(stacked.shape[1], 0.025, dtype=np.float64)
    min_scale[13:65] = 0.04
    scale = np.maximum(std_raw, min_scale).astype(np.float32)

    def norm_ab(f):
        a = np.clip((np.column_stack([f["shared"], f["br_nd"]]) - mean) / scale, -6.0, 6.0).astype(np.float32)
        b = np.clip((np.column_stack([f["shared"], f["br_tk"]]) - mean) / scale, -6.0, 6.0).astype(np.float32)
        return a, b

    A_tr, B_tr = [torch.from_numpy(x).to(DEVICE) for x in norm_ab(tr_f)]
    A_va, B_va = [torch.from_numpy(x).to(DEVICE) for x in norm_ab(va_f)]
    A_te, B_te = [torch.from_numpy(x).to(DEVICE) for x in norm_ab(te_f)]
    P_tr = torch.from_numpy(tr_f["pt_ids"]).to(DEVICE)
    P_va = torch.from_numpy(va_f["pt_ids"]).to(DEVICE)
    P_te = torch.from_numpy(te_f["pt_ids"]).to(DEVICE)

    y_cf_tr = tr_f["cl"] + (tr_l["target_cf"] - tr_l["target_cl"])
    y_nd_tr = tr_f["cl"] + (tr_l["equity_nd"] - tr_l["target_cl"])
    y_tk_tr = tr_f["cl"] + (tr_l["equity_dt"] * 0.5 - tr_l["target_cl"])

    N_tr = torch.from_numpy(tr_f["nd_base"]).to(DEVICE)
    T_tr = torch.from_numpy(tr_f["tk_base"]).to(DEVICE)
    L_tr = torch.from_numpy(tr_f["lo"]).to(DEVICE)
    H_tr = torch.from_numpy(tr_f["hi"]).to(DEVICE)
    TL_tr = torch.from_numpy(tr_f["take_lo"]).to(DEVICE)
    TH_tr = torch.from_numpy(tr_f["take_hi"]).to(DEVICE)
    Y_tr = torch.from_numpy(y_cf_tr).to(DEVICE)
    YN_tr = torch.from_numpy(y_nd_tr).to(DEVICE)
    YT_tr = torch.from_numpy(y_tk_tr).to(DEVICE)
    can_tr = torch.from_numpy(tr_f["can_offer"]).to(DEVICE)
    bev_tr = torch.from_numpy(tr_f["beaver"]).to(DEVICE)

    def eval_vig_rmse(net_mod, A_t, B_t, P_t, f_d, l_d):
        net_mod.eval()
        with torch.no_grad():
            rn, tn = net_mod.forward_with_hidden(A_t, P_t)
            rt, _ = net_mod.forward_with_hidden(B_t, P_t)
            jpen = float(np.sqrt(float(net_mod.jacobian_board_penalty(tn).item())))
            rn = rn.cpu().numpy()
            rt = rt.cpu().numpy()
        nd = np.clip(f_d["nd_base"] + rn, f_d["lo"], f_d["hi"])
        tk = np.clip(f_d["tk_base"] + rt, f_d["take_lo"], f_d["take_hi"])
        cf = aggregate_unlimited(nd, tk, f_d["can_offer"], f_d["beaver"])
        vig_pred = cf - f_d["cl"]
        vig_true = l_d["target_cf"] - l_d["target_cl"]
        rmse_all = float(np.sqrt(np.mean((vig_pred - vig_true) ** 2)))
        rc = f_d["race"]
        rmse_race = float(np.sqrt(np.mean((vig_pred[rc] - vig_true[rc]) ** 2)))
        rmse_cont = float(np.sqrt(np.mean((vig_pred[~rc] - vig_true[~rc]) ** 2)))
        return rmse_all, rmse_race, rmse_cont, jpen, nd, tk, cf

    jan_va_cf = aggregate_unlimited(va_f["nd_base"], va_f["tk_base"], va_f["can_offer"], va_f["beaver"])
    jan_te_cf = aggregate_unlimited(te_f["nd_base"], te_f["tk_base"], te_f["can_offer"], te_f["beaver"])
    jan_va_rmse = float(np.sqrt(np.mean(((jan_va_cf - va_f["cl"]) - (va_l["target_cf"] - va_l["target_cl"])) ** 2)))
    jan_te_rmse = float(np.sqrt(np.mean(((jan_te_cf - te_f["cl"]) - (te_l["target_cf"] - te_l["target_cl"])) ** 2)))
    print(f"  [Unlimited Janowski Baseline] val vig RMSE={jan_va_rmse:.5f} | test vig RMSE={jan_te_rmse:.5f}", flush=True)

    candidates = []
    in_dim = A_tr.shape[1]  # 74

    for lam_jac, wd_board in ((0.2, 0.04), (1.0, 0.10), (2.5, 0.18)):
        torch.manual_seed(36379)
        rng = np.random.default_rng(36379)
        net_m = FastPointVigNet(16).to(DEVICE)
        opt = torch.optim.AdamW(
            [
                {"params": list(net_m.lin_pos.parameters()) + list(net_m.lin_br.parameters()) + list(net_m.out.parameters()), "weight_decay": 0.015},
                {"params": list(net_m.lin_tac.parameters()), "weight_decay": wd_board},
                {"params": list(net_m.pt_emb.parameters()), "weight_decay": wd_board * 1.5},
            ],
            lr=0.002,
        )

        best_va_ep = 1e9
        best_gr_ep = 1e9
        best_cfg_ep = None
        best_state_ep = None

        for ep in range(1, 23):
            net_m.train()
            ids = rng.permutation(len(A_tr))
            for idx_np in np.array_split(ids, max(1, int(np.ceil(len(ids) / 96)))):
                idx = torch.from_numpy(idx_np).long().to(DEVICE)
                rn, tn = net_m.forward_with_hidden(A_tr[idx], P_tr[idx])
                rt, _ = net_m.forward_with_hidden(B_tr[idx], P_tr[idx])
                n_p = torch.clamp(N_tr[idx] + rn, L_tr[idx], H_tr[idx])
                t_p = torch.clamp(T_tr[idx] + rt, TL_tr[idx], TH_tr[idx])
                dt = 2.0 * t_p
                eff = torch.where(bev_tr[idx], torch.minimum(dt, 2.0 * dt), dt)
                cf = torch.where(can_tr[idx], torch.maximum(n_p, eff.clamp(max=1.0)), n_p)
                err = (cf - Y_tr[idx]).square() + 0.25 * (n_p - YN_tr[idx]).square()
                res = torch.where(can_tr[idx], t_p - YT_tr[idx], 0.0)
                loss = (err + 0.25 * res.square()).mean() + lam_jac * net_m.jacobian_board_penalty(tn)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            if ep in (5, 7, 9, 12, 15, 18, 22):
                va_rmse, _, _, gr, _, _, _ = eval_vig_rmse(net_m, A_va, B_va, P_va, va_f, va_l)
                if va_rmse < best_va_ep:
                    best_va_ep = va_rmse
                    best_gr_ep = gr
                    best_cfg_ep = {"width": 16, "lam_jac": lam_jac, "wd_board": wd_board, "epoch": ep, "grad_rms": round(gr, 6)}
                    best_state_ep = {k: v.detach().cpu().clone() for k, v in net_m.state_dict().items()}

        print(f"    cand lam_jac={lam_jac:<4} wd_board={wd_board:<5} -> val_rmse={best_va_ep:.5f}, grad_rms={best_gr_ep:.5f}", flush=True)
        candidates.append((best_va_ep, best_gr_ep, best_cfg_ep, best_state_ep))

    min_val = min(c[0] for c in candidates)
    eligible = [c for c in candidates if c[0] <= min_val + 0.00030]
    _, _, best_cfg, best_state = min(eligible, key=lambda c: c[1])

    win_net = FastPointVigNet(16).to(DEVICE)
    win_net.load_state_dict(best_state)
    _, _, _, _, tr_nd, tr_tk, _ = eval_vig_rmse(win_net, A_tr, B_tr, P_tr, tr_f, tr_l)
    va_all, va_rc, va_ct, va_gr, va_nd, va_tk, _ = eval_vig_rmse(win_net, A_va, B_va, P_va, va_f, va_l)
    te_all, te_rc, te_ct, _, te_nd, te_tk, _ = eval_vig_rmse(win_net, A_te, B_te, P_te, te_f, te_l)

    tr_f["pred_nd"], tr_f["pred_tk"] = tr_nd, tr_tk
    va_f["pred_nd"], va_f["pred_tk"] = va_nd, va_tk
    te_f["pred_nd"], te_f["pred_tk"] = te_nd, te_tk

    print(
        f"  [Unlimited Distilled Winner] cfg={best_cfg} | val RMSE={va_all:.5f} | "
        f"TEST vig RMSE={te_all:.5f} (race={te_rc:.5f}, contact={te_ct:.5f}) [S11R3 ref: 0.02143, Janowski: {jan_te_rmse:.5f}]",
        flush=True,
    )

    w1, b1, pt_w, w2, b2 = win_net.export_weights()
    unlim_export = {
        "in_dim": in_dim,       # 74
        "shared_dim": 65,       # 13 pos + 52 tactics
        "width": 16,
        "mean": mean,
        "scale": scale,
        "w1_T": np.ascontiguousarray(w1.T),  # [74, 16]
        "b1": b1,
        "pt_w": np.ascontiguousarray(pt_w),  # [24, 31, 16]
        "w2": w2,
        "b2": b2,
    }
    unlim_metrics = {
        "selected": best_cfg,
        "janowski_val_rmse": round(jan_va_rmse, 6),
        "janowski_test_rmse": round(jan_te_rmse, 6),
        "val_rmse": round(va_all, 6),
        "test_rmse": round(te_all, 6),
        "test_race_rmse": round(te_rc, 6),
        "test_contact_rmse": round(te_ct, 6),
    }
    return unlim_export, unlim_metrics


@lru_cache(maxsize=None)
def payout(away1: int, away2: int, stake: int, prize: int) -> float:
    mwc = native.get_met_after(away1, away2, stake * abs(prize), prize > 0, False)
    return float(native.mwc2eq(mwc, away1, away2, stake, False))


@lru_cache(maxsize=None)
def stake_conversion(away1: int, away2: int, root: int) -> tuple[float, float]:
    def in_root(eq: float) -> float:
        mwc = native.eq2mwc(eq, away1, away2, 2 * root, False)
        return float(native.mwc2eq(mwc, away1, away2, root, False))

    off = in_root(0.0)
    return off, in_root(1.0) - off


def build_match_split(
    split: str,
    rows: list[dict],
    f_unlim: dict[str, np.ndarray],
    extra: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    forecasts = read_jsonl_gz(FORECAST_DIR / f"{split}.jsonl.gz")
    pmap = {p["id"]: p for p in forecasts if p["scenario"] == "money_on"}
    if extra:
        targets = read_jsonl_gz(MATCH_FAST_ART / f"{split}_extra.jsonl.gz")
    else:
        targets = [p for p in forecasts if p["scenario"].startswith("match_")]

    row_ids = {r["id"]: i for i, r in enumerate(rows)}
    boards_i8 = np.array([r["board"] for r in rows], dtype=np.int8)
    pos12 = np.column_stack([
        f_unlim["p"],
        f_unlim["race"].astype(np.float32),
        f_unlim["pp"],
        f_unlim["op"],
        boards_i8[:, 25].astype(np.float32),
        boards_i8[:, 0].astype(np.float32),
        f_unlim["p_off"],
        f_unlim["o_off"],
    ]).astype(np.float32)
    shared_board = np.column_stack([pos12, f_unlim["tactics52"]]).astype(np.float32)  # [N_rows, 64]

    br_list, y_list, meta_list = [], [], []
    for target in targets:
        i = row_ids[target["id"]]
        row = rows[i]
        base = pmap[row["id"]]
        a, b = (int(target["away1"]), int(target["away2"])) if extra else tuple(map(int, target["scenario"].split("_")[1:]))
        own = row["owner"]
        root = int(row["cube_value"])
        p = f_unlim["p"][i].tolist()
        rev = [1.0 - p[0], p[3], p[4], p[1], p[2]]
        x = float(f_unlim["life"][i])
        maxwin = int(f_unlim["max_win"][i])
        maxloss = int(f_unlim["max_loss"][i])
        exact = bool(base["exact"])
        offset, slope = stake_conversion(a, b, root)
        legal = bool(native.can_double_match(a, b, root, OWNERS[own], False))

        for take, (stake, owner) in enumerate(((root, own), (2 * root, "opponent"))):
            anchor = float(f_unlim["pred_tk"][i]) if take else float(f_unlim["pred_nd"][i])
            s11_base = float(base["static"]["dt"]) / 2.0 if take else float(base["static"]["nd"])

            cl = float(native.mwc2eq(native.cubeless_mwc(p, a, b, stake, False), a, b, stake, False))
            lo_b, hi_b = payout(a, b, stake, -maxloss), payout(a, b, stake, maxwin)
            cl = min(hi_b, max(lo_b, cl))
            dead = (owner == "opponent" or a <= stake) and (owner == "player" or b <= stake)
            if dead:
                lo_b = hi_b = cl
            elif owner == "player":
                lo_b = cl
            elif owner == "opponent":
                hi_b = cl
            if exact:
                cl = lo_b = hi_b = payout(a, b, stake, int(base["cl_1p"]))

            own_enum = OWNERS[owner]
            opp_enum = OWNERS[FLIP_OWNER[owner]]
            ref = float(native.cl2cf(p, stake, own_enum, x, 0, 0, False, owner == "centered"))
            now = float(native.cl2cf(p, stake, own_enum, x, a, b, False, False))
            reply0 = native.cube_decision_1ply(rev, stake, opp_enum, x, 0, 0, False, True)
            reply = native.cube_decision_1ply(rev, stake, opp_enum, x, b, a, False, False)
            pass_ref, pass_target = -float(reply0.optimal_equity), -float(reply.optimal_equity)
            static = min(hi_b, max(lo_b, anchor + now - ref))
            proxy = min(hi_b, max(lo_b, anchor + pass_target - pass_ref))

            br20 = [
                float(owner == "centered"),
                float(owner == "player"),
                min(32.0, a / stake),
                min(32.0, b / stake),
                *(payout(a, b, stake, aw) for aw in (2, -2, 3, -3, 4, -4)),
                cl,
                anchor,
                ref,
                now,
                static,
                pass_ref,
                pass_target,
                proxy,
                float(reply0.equity_dt),
                float(reply.equity_dt),
            ]
            br_list.append(br20)

            if extra and "roll_target_nd" in target:
                key = "dt" if take else "nd"
                y = min(hi_b, max(lo_b, anchor + float(target["roll_target_" + key]) - float(target["roll_ref_" + key])))
            elif extra:
                raw_t = float(target["dt" if take else "nd"])
                y = min(hi_b, max(lo_b, raw_t + (anchor - s11_base)))
            else:
                raw_t = (float(target["roll21"]["dt"]) - offset) / slope if take else float(target["roll21"]["nd"])
                y = min(hi_b, max(lo_b, raw_t + (anchor - s11_base)))

            y_list.append(y)
            meta_list.append([lo_b, hi_b, cl, static, proxy, float(legal), offset, slope, float(take), float(dead or exact), float(i), float(a), float(b)])

    br_arr = np.asarray(br_list, dtype=np.float32)
    row_idx = np.asarray(meta_list, dtype=np.float32)[:, 10].astype(np.int64)
    x_full = np.column_stack([shared_board[row_idx], br_arr]).astype(np.float32)  # [M, 84]
    return x_full, np.asarray(y_list, dtype=np.float32), np.asarray(meta_list, dtype=np.float32), targets


def match_decisions(pred: np.ndarray, m: np.ndarray) -> np.ndarray:
    nd = pred[::2]
    dt = m[::2, 6] + m[::2, 7] * pred[1::2]
    return np.where(m[::2, 5] > 0.5, np.maximum(nd, np.minimum(1.0, dt)), nd)


def match_val_score(y: np.ndarray, pred: np.ndarray, m: np.ndarray) -> float:
    cf = match_decisions(pred, m)
    teacher = match_decisions(y, m)
    err = cf - teacher
    scores = []
    for a, b in np.unique(m[::2, 11:13].astype(int), axis=0):
        idx = (m[::2, 11] == a) & (m[::2, 12] == b)
        bi = np.repeat(idx, 2)
        v_rmse = float(np.sqrt(np.mean(err[idx] ** 2)))
        b_rmse = float(np.sqrt(np.mean((pred - y)[bi] ** 2)))
        scores.append(0.7 * v_rmse + 0.3 * b_rmse)
    return float(np.mean(scores))


def fit_and_select_match(
    tr_rows, tr_f, va_rows, va_f, te_rows, te_f
) -> tuple[dict, dict]:
    x_tr0, y_tr0, m_tr0, _ = build_match_split("train", tr_rows, tr_f, False)
    x_tr1, y_tr1, m_tr1, _ = build_match_split("train", tr_rows, tr_f, True)
    x_tr = np.concatenate([x_tr0, x_tr1], axis=0)
    y_tr = np.concatenate([y_tr0, y_tr1], axis=0)
    m_tr = np.concatenate([m_tr0, m_tr1], axis=0)

    x_va0, y_va0, m_va0, _ = build_match_split("validation", va_rows, va_f, False)
    x_va1, y_va1, m_va1, _ = build_match_split("validation", va_rows, va_f, True)
    x_va = np.concatenate([x_va0, x_va1], axis=0)
    y_va = np.concatenate([y_va0, y_va1], axis=0)
    m_va = np.concatenate([m_va0, m_va1], axis=0)

    x_te, y_te, m_te, te_targets = build_match_split("test", te_rows, te_f, False)

    active = np.flatnonzero((m_tr[:, 9] == 0) & (m_tr[:, 1] - m_tr[:, 0] > 1e-7))
    mean = x_tr[active].mean(axis=0, dtype=np.float64).astype(np.float32)
    m_std = x_tr[active].std(axis=0, dtype=np.float64)
    m_min_scale = np.full(x_tr.shape[1], 0.025, dtype=np.float64)
    m_min_scale[12:64] = 0.04
    scale = np.maximum(m_min_scale, m_std).astype(np.float32)

    tx = torch.from_numpy(np.clip((x_tr[active] - mean) / scale, -6.0, 6.0)).to(DEVICE)
    val_t = torch.from_numpy(np.clip((x_va - mean) / scale, -6.0, 6.0)).to(DEVICE)
    te_t = torch.from_numpy(np.clip((x_te - mean) / scale, -6.0, 6.0)).to(DEVICE)

    low_t = torch.from_numpy(m_tr[active, 0]).to(DEVICE)
    high_t = torch.from_numpy(m_tr[active, 1]).to(DEVICE)
    targ_t = torch.from_numpy(y_tr[active]).to(DEVICE)
    ref_t = torch.from_numpy(m_tr[active, 4]).to(DEVICE)

    in_dim = x_tr.shape[1]  # 84
    widths = (64, 32)
    best_score = 1e9
    best_cfg = None
    best_state = None

    torch.manual_seed(193117)
    mod = nn.Sequential(
        nn.Linear(in_dim, widths[0]), nn.Tanh(),
        nn.Linear(widths[0], widths[1]), nn.Tanh(),
        nn.Linear(widths[1], 1),
    ).to(DEVICE)
    nn.init.zeros_(mod[-1].weight)
    nn.init.zeros_(mod[-1].bias)
    opt = torch.optim.AdamW(mod.parameters(), lr=0.002, weight_decay=0.0005)
    epochs = 75
    for ep in range(1, epochs + 1):
        if ep == (epochs * 3) // 4:
            opt.param_groups[0]["lr"] = 0.0007
        mod.train()
        for ix in torch.randperm(len(active), device=DEVICE).split(256):
            raw = ref_t[ix] + mod(tx[ix]).flatten()
            err = raw.clamp(low_t[ix], high_t[ix]) - targ_t[ix]
            loss = torch.nn.functional.huber_loss(err, torch.zeros_like(err), delta=0.1, reduction="mean")
            loss = loss + 0.12 * torch.nn.functional.huber_loss(raw, targ_t[ix], delta=0.1, reduction="mean")
            loss = loss + 0.0008 * mod[0].weight[:, 12:64].square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep % 5 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                vp = np.clip(m_va[:, 4] + mod(val_t).flatten().cpu().numpy(), m_va[:, 0], m_va[:, 1])
            sc = match_val_score(y_va, vp, m_va)
            if sc < best_score:
                best_score = sc
                best_cfg = {"widths": widths, "epoch": ep, "val_score": round(sc, 6)}
                best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    print(f"  [Match Distillation {widths}] best val criterion = {best_score:.5f} ({best_cfg})", flush=True)

    win_mod = nn.Sequential(
        nn.Linear(in_dim, widths[0]), nn.Tanh(),
        nn.Linear(widths[0], widths[1]), nn.Tanh(),
        nn.Linear(widths[1], 1),
    ).to(DEVICE)
    win_mod.load_state_dict(best_state)
    win_mod.eval()
    with torch.no_grad():
        te_pred = np.clip(m_te[:, 4] + win_mod(te_t).flatten().cpu().numpy(), m_te[:, 0], m_te[:, 1])

    rollout_scores = {}
    if MATCH_LABELS.exists():
        rlookup = {(r["id"], r["scenario"]): r for r in read_jsonl_gz(MATCH_LABELS)}
        vig_pred = match_decisions(te_pred, m_te) - m_te[::2, 2]
        vig_stat = match_decisions(m_te[:, 3], m_te) - m_te[::2, 2]
        for scen in ("match_2_4", "match_5_3", "match_3_7"):
            mask = np.array([t["scenario"] == scen for t in te_targets])
            refs = np.array([rlookup[t["id"], t["scenario"]]["vig"] for t in te_targets if t["scenario"] == scen])
            st_rmse = float(np.sqrt(np.mean((vig_pred[mask] - refs) ** 2)))
            static_rmse = float(np.sqrt(np.mean((vig_stat[mask] - refs) ** 2)))
            rollout_scores[scen] = {"distilled_rmse": round(st_rmse, 5), "static_transfer_rmse": round(static_rmse, 5)}
        print(f"  [Match Held-Out Rollout Vig RMSE] {rollout_scores}", flush=True)

    l1_w = win_mod[0].weight.detach().cpu().numpy().astype(np.float32)
    l1_b = win_mod[0].bias.detach().cpu().numpy().astype(np.float32)
    l2_w = win_mod[2].weight.detach().cpu().numpy().astype(np.float32)
    l2_b = win_mod[2].bias.detach().cpu().numpy().astype(np.float32)
    l3_w = win_mod[4].weight.detach().cpu().numpy().astype(np.float32)[0]
    l3_b = win_mod[4].bias.detach().cpu().numpy().astype(np.float32)

    match_export = {
        "in_dim": in_dim,
        "shared_dim": 64,
        "hidden1": widths[0],
        "hidden2": widths[1],
        "mean": mean,
        "scale": scale,
        "w1_T": np.ascontiguousarray(l1_w.T),
        "b1": l1_b,
        "w2_T": np.ascontiguousarray(l2_w.T),
        "b2": l2_b,
        "w3": l3_w,
        "b3": l3_b,
    }
    match_metrics = {"selected": best_cfg, "heldout_rollout_rmse": rollout_scores}
    return match_export, match_metrics


def cpp_float_array(name: str, arr: np.ndarray) -> str:
    arr = np.asarray(arr, dtype=np.float32)

    def lit(v: float) -> str:
        s = format(float(v), ".9g")
        if "." not in s and "e" not in s:
            s += ".0"
        return s + "f"

    dims = "".join(f"[{d}]" for d in arr.shape)
    lines = [f"inline constexpr float {name}{dims} = {{"]
    if arr.ndim == 3:
        for blk in arr:
            lines.append("  {")
            for row in blk:
                lines.append("    {" + ", ".join(lit(x) for x in row) + "},")
            lines.append("  },")
    elif arr.ndim == 2:
        for row in arr:
            lines.append("    {" + ", ".join(lit(x) for x in row) + "},")
    else:
        for s in range(0, arr.size, 8):
            lines.append("    " + ", ".join(lit(x) for x in arr[s : s + 8]) + ",")
    lines.append("};")
    return "\n".join(lines) + "\n"


def write_cpp_header(unlim: dict, match: dict, dst: Path) -> None:
    parts = [
        "// SPDX-License-Identifier: MPL-2.0",
        "// Copyright (C) 2026 Mark Higgins",
        "// Generated by experiments/nn_arch/distill_stage12_cube_vig.py.",
        "// Stage 12 O(1)-cached CheckerTactics + 24x31 PointTable distilled cube-vig networks (~25 ns).",
        "#pragma once",
        "",
        "namespace bgbot::stage12_vig_weights {",
        "",
        f"inline constexpr int unlim_inputs = {unlim['in_dim']};",
        f"inline constexpr int unlim_shared = {unlim['shared_dim']};",
        f"inline constexpr int unlim_hidden = {unlim['width']};",
        "",
        cpp_float_array("unlim_mean", unlim["mean"]),
        cpp_float_array("unlim_scale", unlim["scale"]),
        cpp_float_array("unlim_w1", unlim["w1_T"]),
        cpp_float_array("unlim_b1", unlim["b1"]),
        cpp_float_array("unlim_point_w", unlim["pt_w"]),
        cpp_float_array("unlim_w2", unlim["w2"]),
        cpp_float_array("unlim_b2", unlim["b2"]),
        f"inline constexpr int match_inputs = {match['in_dim']};",
        f"inline constexpr int match_shared = {match['shared_dim']};",
        f"inline constexpr int match_hidden1 = {match['hidden1']};",
        f"inline constexpr int match_hidden2 = {match['hidden2']};",
        "",
        cpp_float_array("match_mean", match["mean"]),
        cpp_float_array("match_scale", match["scale"]),
        cpp_float_array("match_w1", match["w1_T"]),
        cpp_float_array("match_b1", match["b1"]),
        cpp_float_array("match_w2", match["w2_T"]),
        cpp_float_array("match_b2", match["b2"]),
        cpp_float_array("match_w3", match["w3"]),
        cpp_float_array("match_b3", match["b3"]),
        "} // namespace bgbot::stage12_vig_weights",
        "",
    ]
    dst.write_text("\n".join(parts), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--race-hnfl", type=Path, required=True)
    parser.add_argument("--contact-hnfl", type=Path, required=True)
    parser.add_argument(
        "--out-header",
        type=Path,
        default=BGSAGE_ROOT / "cpp" / "include" / "bgbot" / "stage12_cube_vig_weights.h",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"=== Distilling Fast Stage 12 Cube-Vig (CheckerTactics + 24x31 PointTable) for {args.contact_hnfl.name} ===", flush=True)
    bearoff_fp = find_data_file("bearoff_1sided.db")
    bdb = None
    if bearoff_fp is not None:
        bdb = native.BearoffDB()
        bdb.load(str(bearoff_fp))

    tr_rows, tr_f, tr_l = build_unlimited_split("train", args.race_hnfl, args.contact_hnfl, bdb)
    va_rows, va_f, va_l = build_unlimited_split("validation", args.race_hnfl, args.contact_hnfl, bdb)
    te_rows, te_f, te_l = build_unlimited_split("test", args.race_hnfl, args.contact_hnfl, bdb)

    unlim_exp, unlim_met = fit_and_select_unlimited(tr_f, tr_l, va_f, va_l, te_f, te_l)
    match_exp, match_met = fit_and_select_match(tr_rows, tr_f, va_rows, va_f, te_rows, te_f)

    write_cpp_header(unlim_exp, match_exp, args.out_header)
    report = {
        "race_hnfl": args.race_hnfl.name,
        "contact_hnfl": args.contact_hnfl.name,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "unlimited": unlim_met,
        "match": match_met,
        "header_kb": round(args.out_header.stat().st_size / 1024.0, 1),
    }
    rep_path = EXP_DIR / "artifacts" / "stage12_cube_vig_distillation.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"  => Exported {args.out_header} ({report['header_kb']} KB) in {report['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
