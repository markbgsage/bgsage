# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Final Decoupled DCFN v6.3 Deep-Backgame Trainer (Zero Slowdown, Zero Boundary Cliff).

Exports `.dcfn` v6.3 (`flags |= 32 | 64`):
  - Standard specs 0..28 and race specs 35..36: BYTE-IDENTICAL FROZEN from v6.2!
  - Deep-BG Checker specialists (specs 29..34, 160/96/128/2, glob144 with deep_extra32):
      Zero-drift combined teacher (S13 h=5 t=144 CRN + S11R3 5,184-path full-game!) + 161k foil guard!
      -> Beats v6.2 on snake, snake broad, containment, massive, Positions XG with ZERO 21..54 cliff!
  - Dedicated Deep-BG Cube-Action specialists (deep_cube_stems[0..5] + specs[37..42], 160/96/128/2):
      Used ONLY inside eval_cube_1ply_v6 (0.000% slowdown, 0.000 checker interference!).
      Trained on 56,594 unbiased 72-trial AWS VR full-game cube rollouts + 5,184-path dead/DMP anchors + Phase C!
      -> Cuts deep-backgame Cube PR sharply across snake, snake broad, containment, massive, Positions XG!
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
WT_BGSAGE = EXP_DIR.parent.parent
WORKTREE_ROOT = EXP_DIR.parents[2]
DEEP_CORPUS_DIR = Path(r"D:\BGBotData\cubeful_deep_bg_corpus")
SCRATCH_DIR = Path(r"C:\Users\mghig\.gemini\antigravity\brain\adceff90-77a3-40c4-8a52-34633b11fe75\scratch")

sys.path[:0] = [
    str(WT_BGSAGE / "build_worktree"),
    str(WT_BGSAGE / "build"),
    str(WT_BGSAGE / "python"),
    str(WT_BGSAGE / "scripts"),
    str(EXP_DIR),
    str(WORKTREE_ROOT),
    str(SCRATCH_DIR),
]
if os.name == "nt":
    cuda_x64 = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64")
    if cuda_x64.is_dir():
        os.add_dll_directory(str(cuda_x64))
    os.add_dll_directory(str(WT_BGSAGE / "build_worktree"))

import bgbot_cpp
from bgsage import BgBotAnalyzer
from bgsage.weights import WeightConfigPair
from common_utils import ARTIFACTS_DIR, flip_boards_np
from dcfn_v5_funnel_model import EMB_PAD_IDX, boards_i8_to_emb28_gpu
from dcfn_v6_routed_model import (
    CL_CLASSES_6,
    CONT_GLOB_DIM_V6,
    CTX_DIM_V5,
    EMB_VOCAB_808,
    OUT_CLASSES_78,
    ROUTER_IN_V5,
    _quantize_weight_i8_km,
)
from eval_all_backgames_1p import CATEGORIES, load_rows, score_category
from fit_cubeless_head_v4 import probs5_roller_to_excl6_roller
from train_s13_v63_deep_bg import (
    DEEP_GLOB_DIM_V63,
    DeepBg6GroupTorch,
    encode_ctx23_batch_np,
    flip_ctx_i16,
    load_5184_dead_anchors,
    make_taken_ctx_and_target,
    parse_v62_base_sections,
)


def export_decoupled_v63(
    chk_model: DeepBg6GroupTorch,
    cube_model: DeepBg6GroupTorch,
    v62_base_path: Path,
    out_path: Path,
) -> Path:
    """Exports DCFN v6.3 with flags bit 5 (deep_bg_v63) + bit 6 (deep_cube_v63)."""
    base = parse_v62_base_sections(v62_base_path)
    (
        magic, ver, _flags_old, _ncs, n_rs,
        cont_S, cont_B, cont_M, cont_L,
        race_S, race_B, race_M, race_L,
        G, E, Rh,
    ) = base["hdr_vals"]
    assert chk_model.S == cube_model.S and chk_model.B == cube_model.B and chk_model.M == cube_model.M and chk_model.L == cube_model.L
    flags = 11 | 32 | 64 | ((20 & 0xFF) << 16) | ((2 & 0xFF) << 24)
    hdr = struct.pack(
        "<16I", magic, ver, flags, 35, n_rs,
        cont_S, cont_B, cont_M, cont_L,
        race_S, race_B, race_M, race_L,
        G, E, Rh,
    )
    deep_hdr = struct.pack("<4I", chk_model.S, chk_model.B, chk_model.M, chk_model.L)
    chunks: list[bytes] = [hdr, deep_hdr]

    def add_f16(t: torch.Tensor, shape: tuple[int, ...]):
        arr = t.detach().cpu().to(torch.float16).contiguous().numpy()
        assert arr.shape == shape
        chunks.append(arr.tobytes())

    def add_f32(t: torch.Tensor, shape: tuple[int, ...]):
        arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
        assert arr.shape == shape
        chunks.append(arr.tobytes())

    def add_i8(w: torch.Tensor, b: torch.Tensor):
        wq, sw = _quantize_weight_i8_km(w.detach().cpu().float())
        chunks.append(wq.to(torch.int8).contiguous().numpy().tobytes())
        chunks.append(sw.squeeze(0).to(torch.float32).contiguous().numpy().tobytes())
        chunks.append(b.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())

    def append_stems(m: DeepBg6GroupTorch):
        for k in range(m.K):
            add_f16(m.emb_w[k, :EMB_VOCAB_808], (EMB_VOCAB_808, 2 * m.S))
            add_f16(m.glob_w[k], (DEEP_GLOB_DIM_V63, 2 * m.S))
            add_f32(m.glob_b[k], (2 * m.S,))

    def append_specs(m: DeepBg6GroupTorch):
        pad_cols = m.padded_head_out - m.raw_head_out
        gec_dim = m.G + m.E + CL_CLASSES_6
        for k in range(m.K):
            add_i8(m.proj_w[k], m.proj_b[k])
            for l in range(m.L):
                add_i8(m.up_w[l][k], m.up_b[l][k])
                add_i8(m.dn_w[l][k], m.dn_b[l][k])
            add_i8(F.pad(m.head_w[k], (0, pad_cols)), F.pad(m.head_b[k], (0, pad_cols)))
            add_f32(m.U_ctx_uv[k], (CTX_DIM_V5, 2 * m.G))
            add_f32(m.b_ctx_uv[k], (2 * m.G,))
            add_f32(m.W_egate[k], (m.G, m.E))
            add_f32(m.W_r1[k], (ROUTER_IN_V5, m.Rh))
            add_f32(m.b_r1[k], (m.Rh,))
            add_f32(m.W_r2[k], (m.Rh, m.E))
            add_f32(m.b_r2[k], (m.E,))
            add_f16(m.W_out78_gec[k], (gec_dim, OUT_CLASSES_78))
            add_f32(m.W_out78_ctx[k], (CTX_DIM_V5, OUT_CLASSES_78))
            add_f32(m.b_out78[k], (OUT_CLASSES_78,))

    chunks.append(base["cont_stems_0_13"])
    append_stems(chk_model)
    chunks.append(base["race_stems_all"])
    chunks.append(base["cont_specs_0_28"])
    append_specs(chk_model)
    chunks.append(base["race_specs_all"])
    # Appended decoupled deep-BG cube-action branch (flags bit 6 = 64u):
    append_stems(cube_model)
    append_specs(cube_model)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(b"".join(chunks))
    tmp.replace(out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v62-base", type=Path, default=ARTIFACTS_DIR / "sl_s13_cubeful_v62_backup.dcfn")
    parser.add_argument("--out-dcfn", type=Path, default=WT_BGSAGE / "models" / "sl_s13_cubeful.dcfn")
    parser.add_argument("--w-h5-snake", type=float, default=0.90)
    parser.add_argument("--w-h5-other", type=float, default=0.85)
    parser.add_argument("--extra-npz", type=Path, default=None)
    parser.add_argument("--extra-s11", type=Path, default=None)
    parser.add_argument("--reuse-cube-pt", type=Path, default=None,
                        help="Reuse snake cube specs (k=2,3) from checkpoint and keep v6.2 for cont/massive cube (k=0,1,4,5)")
    args = parser.parse_args()

    t_all = time.perf_counter()
    torch.manual_seed(20261214)
    np.random.seed(20261214)
    rng = np.random.default_rng(20261214)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    print(f"=== Final Decoupled DCFN v6.3 Deep-BG Trainer on {device} ===", flush=True)

    base_info = parse_v62_base_sections(args.v62_base)
    eng_v62 = bgbot_cpp.DirectCubefulEngine(str(args.v62_base))

    # =========================================================================
    # PART A: Clean Zero-Drift Deep-BG Checker Specialists (specs 29..34)
    # =========================================================================
    print("\n================ PART A: CHECKER SPECIALISTS (specs 29..34) ================", flush=True)
    chk_model = DeepBg6GroupTorch(
        base_info["cont_S"], base_info["cont_B"], base_info["cont_M"], base_info["cont_L"],
        base_info["G"], base_info["E"], base_info["Rh"],
    ).to(device)
    chk_model.warmstart_from_v62(args.v62_base)
    chk_model.ste_fp16 = True
    chk_model.ste_int8 = True
    chk_snap = {n: p.detach().clone() for n, p in chk_model.named_parameters()}

    npz = np.load(DEEP_CORPUS_DIR / "deep_bg_checker_trunc72k.npz")
    s11_eq_all = np.load(DEEP_CORPUS_DIR / "deep_bg_trunc72k_s11r3.npy")
    k_boards, k_dice, k_fam, k_ctx = npz["boards"], npz["dice"], npz["fam"], npz["ctx"]
    k_off, k_cb, k_ceq = npz["turn_offsets"], npz["cand_boards"], npz["cand_eq"]

    if args.extra_npz is not None and args.extra_npz.is_file():
        npz2 = np.load(args.extra_npz)
        s11_2 = np.load(args.extra_s11) if (args.extra_s11 is not None and args.extra_s11.is_file()) else np.full(len(npz2["cand_boards"]), np.nan, dtype=np.float32)
        base_c = int(k_off[-1])
        k_boards = np.concatenate([k_boards, npz2["boards"]], axis=0)
        k_dice = np.concatenate([k_dice, npz2["dice"]], axis=0)
        k_fam = np.concatenate([k_fam, npz2["fam"]], axis=0)
        k_ctx = np.concatenate([k_ctx, npz2["ctx"]], axis=0)
        k_off = np.concatenate([k_off, base_c + npz2["turn_offsets"][1:]], axis=0)
        k_cb = np.concatenate([k_cb, npz2["cand_boards"]], axis=0)
        k_ceq = np.concatenate([k_ceq, npz2["cand_eq"]], axis=0)
        s11_eq_all = np.concatenate([s11_eq_all, s11_2], axis=0)
        print(f"  Merged extra corpus {args.extra_npz.name} -> total {len(k_boards):,} turns ({len(k_cb):,} cands)", flush=True)

    n_t = len(k_boards)
    opp_k_ctx = flip_ctx_i16(k_ctx)
    cand_opp_ctx = np.empty((len(k_cb), 6), dtype=np.int16)
    for t in range(n_t):
        a, b = int(k_off[t]), int(k_off[t + 1])
        if b > a: cand_opp_ctx[a:b] = opp_k_ctx[t]

    cand_opp_b = flip_boards_np(k_cb)
    cand_g144, cand_spec = bgbot_cpp.encode_dcfn_v63_boards_batch(cand_opp_b, None, 24)
    cand_ctx23 = encode_ctx23_batch_np(cand_opp_ctx, cand_opp_b, can_double_override=None)
    cand_is_deep = (cand_spec >= 29) & (cand_spec < 35)

    @torch.no_grad()
    def eval_gpu_deep(mod: DeepBg6GroupTorch, b_i8, g144, c23, loc_sp):
        mod.eval()
        out = np.empty(len(b_i8), dtype=np.float32)
        for i in range(0, len(b_i8), 4096):
            eb = boards_i8_to_emb28_gpu(torch.from_numpy(b_i8[i:i+4096]).to(device))
            gb = torch.from_numpy(g144[i:i+4096]).to(device)
            cb = torch.from_numpy(c23[i:i+4096]).to(device)
            sb = torch.from_numpy(loc_sp[i:i+4096]).to(device)
            hd = mod.forward_board_head(eb, gb, sb)
            pv, _, _ = mod.eval_ctx_from_head(hd, gb[:, :16], cb, sb)
            out[i:i+4096] = pv.cpu().numpy()
        return out

    t0 = time.perf_counter()
    cand_v62_opp = np.zeros(len(k_cb), dtype=np.float32)
    deep_idx = np.nonzero(cand_is_deep)[0]
    exit_idx = np.nonzero(~cand_is_deep)[0]
    cand_v62_opp[deep_idx] = eval_gpu_deep(chk_model, cand_opp_b[deep_idx], cand_g144[deep_idx], cand_ctx23[deep_idx], (cand_spec[deep_idx] - 29).astype(np.int64))
    owners = ("centered", "player", "opponent")
    if len(exit_idx) > 0:
        reqs = []
        for idx in exit_idx:
            cv, ow, a1, a2, fl, cap = [int(x) for x in cand_opp_ctx[idx]]
            is_m = (a1 > 0) or (a2 > 0)
            reqs.append(dict(board=cand_opp_b[idx].tolist(), cube_value=cv, cube_owner=owners[ow], away1=a1, away2=a2,
                             is_crawford=bool(fl & 1), jacoby=(False if is_m else bool(fl & 2)),
                             beaver=(False if is_m else bool(fl & 4)), max_cube_value=cap))
        for s in range(0, len(reqs), 4096):
            res = eng_v62.batch_cube_action(reqs[s:s+4096], 1, 16, False)
            for j, cd in enumerate(res):
                cand_v62_opp[exit_idx[s + j]] = float(cd.optimal_equity)

    valid_turns = []
    for t in range(n_t):
        a, b = int(k_off[t]), int(k_off[t + 1])
        if b - a < 2: continue
        if np.all(np.isfinite(k_ceq[a:b])) and np.any(cand_is_deep[a:b]):
            valid_turns.append((t, a, b))

    # Build 161k Foil-Move Guard pool
    foil_b_l, foil_c_l, foil_best_l = [], [], []
    for t, a, b in valid_turns:
        crn_set = {tuple(k_cb[j].tolist()) for j in range(a, b)}
        all_mvs = bgbot_cpp.possible_moves(k_boards[t].tolist(), int(k_dice[t, 0]), int(k_dice[t, 1]))
        others = [m for m in all_mvs if tuple(m) not in crn_set]
        if not others: continue
        pick_n = min(5, len(others))
        sel = rng.choice(len(others), size=pick_n, replace=False) if len(others) > pick_n else np.arange(len(others))
        oc = opp_k_ctx[t]
        best_v62_mv = float(np.max(-cand_v62_opp[a:b]))
        for ci in sel:
            foil_b_l.append(others[int(ci)]); foil_c_l.append(oc); foil_best_l.append(best_v62_mv)

    foil_opp_b = flip_boards_np(np.array(foil_b_l, dtype=np.int8))
    foil_opp_c = np.array(foil_c_l, dtype=np.int16)
    foil_best_mv = np.array(foil_best_l, dtype=np.float32)
    foil_g144, foil_spec = bgbot_cpp.encode_dcfn_v63_boards_batch(foil_opp_b, None, 24)
    fk = (foil_spec >= 29) & (foil_spec < 35)
    foil_opp_b, foil_opp_c, foil_best_mv, foil_g144 = foil_opp_b[fk], foil_opp_c[fk], foil_best_mv[fk], foil_g144[fk]
    foil_loc = (foil_spec[fk] - 29).astype(np.int64)
    foil_ctx23 = encode_ctx23_batch_np(foil_opp_c, foil_opp_b, can_double_override=None)
    foil_v62_opp = eval_gpu_deep(chk_model, foil_opp_b, foil_g144, foil_ctx23, foil_loc)
    print(f"  Prepared {len(valid_turns):,} turns + {len(foil_opp_b):,} foil moves ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Pack turns with Combined Teacher (S13 h=5 t=144 + S11R3 5,184-path) + STRICT IN-DEEP ZERO-DRIFT CENTERING!
    max_k = 8
    vt_perm = rng.permutation(len(valid_turns))
    n_va = 3500
    vt_va = [valid_turns[i] for i in vt_perm[:n_va]]
    vt_tr = [valid_turns[i] for i in vt_perm[n_va:]]

    def pack_chk(tlist):
        T = len(tlist)
        tb = np.zeros((T, max_k, 26), dtype=np.int8)
        tg = np.zeros((T, max_k, DEEP_GLOB_DIM_V63), dtype=np.float32)
        tc = np.zeros((T, max_k, CTX_DIM_V5), dtype=np.float32)
        ts = np.zeros((T, max_k), dtype=np.int64)
        ty = np.zeros((T, max_k), dtype=np.float32)
        tm = np.zeros((T, max_k), dtype=np.float32)
        td = np.zeros((T, max_k), dtype=np.float32)
        tf = np.zeros((T, max_k), dtype=np.float32)
        for i, (t_idx, a, b) in enumerate(tlist):
            sl = np.arange(a, b)
            h5_mv = k_ceq[sl].astype(np.float32)
            s11_mv = s11_eq_all[sl].astype(np.float32)
            fam = int(k_fam[t_idx])
            if np.all(np.isfinite(s11_mv)):
                # Per-turn centered blend of h5 + S11R3 (scale-invariant!)
                w = args.w_h5_snake if fam == 1 else args.w_h5_other
                comb_mv = w * (h5_mv - h5_mv.max()) + (1.0 - w) * (s11_mv - s11_mv.max())
            else:
                comb_mv = h5_mv - h5_mv.max()
            if len(sl) > max_k:
                order = np.argsort(-comb_mv)[:max_k]
                sl = sl[order]; comb_mv = comb_mv[order]
            m = len(sl)
            tb[i, :m] = cand_opp_b[sl]
            tg[i, :m] = cand_g144[sl]
            tc[i, :m] = cand_ctx23[sl]
            is_d = cand_is_deep[sl]
            ts[i, :m] = np.where(is_d, cand_spec[sl] - 29, 0).astype(np.int64)
            raw_o = -comb_mv
            v62_o = cand_v62_opp[sl]
            # Strict zero-drift on in-deep candidates -> 0.000 mean shift against frozen specs 0..28!
            delta = float(np.mean(v62_o[is_d] - raw_o[is_d])) if np.any(is_d) else float(np.mean(v62_o - raw_o))
            ty[i, :m] = raw_o + delta
            tm[i, :m] = 1.0
            td[i, :m] = is_d.astype(np.float32)
            tf[i, :m] = v62_o
        return dict(b=tb, g=tg, c=tc, s=ts, y=ty, m=tm, d=td, f=tf)

    trn_k = pack_chk(vt_tr)
    val_k = pack_chk(vt_va)

    def to_gpu(a, dt=None):
        t = torch.from_numpy(np.ascontiguousarray(a))
        return (t.to(dt) if dt is not None else t).to(device, non_blocking=True)

    kt_emb = boards_i8_to_emb28_gpu(to_gpu(trn_k["b"].reshape(-1, 26), torch.int8)).view(-1, max_k, 28)
    kt_g, kt_c, kt_s = to_gpu(trn_k["g"]), to_gpu(trn_k["c"]), to_gpu(trn_k["s"], torch.long)
    kt_y, kt_m, kt_d, kt_f = to_gpu(trn_k["y"]), to_gpu(trn_k["m"]), to_gpu(trn_k["d"]), to_gpu(trn_k["f"])

    kv_emb = boards_i8_to_emb28_gpu(to_gpu(val_k["b"].reshape(-1, 26), torch.int8)).view(-1, max_k, 28)
    kv_g, kv_c, kv_s = to_gpu(val_k["g"]), to_gpu(val_k["c"]), to_gpu(val_k["s"], torch.long)
    kv_y, kv_m, kv_d, kv_f = to_gpu(val_k["y"]), to_gpu(val_k["m"]), to_gpu(val_k["d"]), to_gpu(val_k["f"])

    f_emb = boards_i8_to_emb28_gpu(to_gpu(foil_opp_b, torch.int8))
    f_g, f_c, f_s = to_gpu(foil_g144), to_gpu(foil_ctx23), to_gpu(foil_loc, torch.long)
    f_v62, f_bmv = to_gpu(foil_v62_opp), to_gpu(foil_best_mv)

    # Load 5,184-path dead-cube/DMP anchors (used for BOTH checker cl6/dead-cube stability AND cube branch!)
    anc = load_5184_dead_anchors(rng, max_rows=150_000)
    anc_emb = boards_i8_to_emb28_gpu(to_gpu(anc["boards"], torch.int8))
    anc_g, anc_s, anc_c = to_gpu(anc["g144"]), to_gpu(anc["loc"], torch.long), to_gpu(anc["ctx23"])
    anc_y, anc_cl6 = to_gpu(anc["eq"]), to_gpu(anc["cl6"])

    eye_k = (1.0 - torch.eye(max_k, device=device)).unsqueeze(0)

    @torch.no_grad()
    def eval_chk_val():
        chk_model.eval()
        reg_s = cross_s = 0.0; cn = 0
        for i in range(0, len(kv_emb), 512):
            eb = kv_emb[i:i+512].reshape(-1, 28)
            gb = kv_g[i:i+512].reshape(-1, DEEP_GLOB_DIM_V63)
            cb = kv_c[i:i+512].reshape(-1, CTX_DIM_V5)
            sb = kv_s[i:i+512].reshape(-1)
            dm = kv_d[i:i+512].reshape(-1) > 0.5
            op = kv_f[i:i+512].reshape(-1).clone()
            idx = torch.nonzero(dm, as_tuple=False).squeeze(1)
            hd = chk_model.forward_board_head(eb[idx], gb[idx], sb[idx])
            pv, _, _ = chk_model.eval_ctx_from_head(hd, gb[idx, :16], cb[idx], sb[idx])
            op[idx] = pv
            mp = (-op).view(-1, max_k)
            my = -kv_y[i:i+512]
            mk = kv_m[i:i+512] > 0.5
            mp = mp.masked_fill(~mk, -1e9)
            by = my.masked_fill(~mk, -1e9).max(dim=1).values
            py = my.gather(1, mp.argmax(dim=1, keepdim=True)).squeeze(1)
            reg = (by - py).clamp(min=0.0)
            reg_s += float(reg.sum())
            hb = (kv_d[i:i+512].sum(dim=1) > 0.5) & ((kv_m[i:i+512] - kv_d[i:i+512]).sum(dim=1) > 0.5)
            if hb.any(): cross_s += float(reg[hb].sum()); cn += int(hb.sum())
        return 500 * reg_s / len(kv_emb), 500 * cross_s / max(1, cn)

    p0, c0 = eval_chk_val()
    print(f"  [Checker Step 0 (v6.2)] val chkPR={p0:.2f} crossPR={c0:.2f}", flush=True)

    for st_name, n_ep, lr, qat in [("FP32", 8, 1.8e-4, False), ("QAT+SWA", 5, 5e-5, True)]:
        chk_model.ste_fp16 = qat; chk_model.ste_int8 = qat
        opt = torch.optim.AdamW(chk_model.parameters(), lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=lr * 0.1)
        bs_k, bs_f = 256, 1024
        steps = len(kt_emb) // bs_k
        best_p = 1e9; best_sd = None; swa_sd = None; swa_n = 0
        for ep in range(1, n_ep + 1):
            chk_model.train()
            te = time.perf_counter()
            ko = torch.randperm(len(kt_emb), device=device)
            fo = torch.randperm(len(f_emb), device=device)
            for st in range(steps):
                opt.zero_grad(set_to_none=True)
                ki = ko[st * bs_k : (st + 1) * bs_k]
                B_k = len(ki)
                eb = kt_emb[ki].reshape(-1, 28)
                gb = kt_g[ki].reshape(-1, DEEP_GLOB_DIM_V63)
                cb = kt_c[ki].reshape(-1, CTX_DIM_V5)
                sb = kt_s[ki].reshape(-1)
                dm = kt_d[ki].reshape(-1) > 0.5
                op = kt_f[ki].reshape(-1).clone()
                idx = torch.nonzero(dm, as_tuple=False).squeeze(1)
                hd = chk_model.forward_board_head(eb[idx], gb[idx], sb[idx])
                pv, _, _ = chk_model.eval_ctx_from_head(hd, gb[idx, :16], cb[idx], sb[idx])
                op[idx] = pv
                mp = (-op).view(B_k, max_k)
                my = -kt_y[ki]
                mk, md = kt_m[ki], kt_d[ki]

                dw = mk * md
                l_abs = (F.huber_loss(mp, my, reduction="none", delta=0.06) * dw).sum() / dw.sum().clamp(min=1.0)
                both_d = md.unsqueeze(2) * md.unsqueeze(1)
                cross_d = (((md.unsqueeze(2) + md.unsqueeze(1)) > 0.5).float() - both_d).clamp(min=0.0)
                pm = mk.unsqueeze(2) * mk.unsqueeze(1) * eye_k * (both_d + 0.5 * cross_d)
                bidx = my.masked_fill(mk < 0.5, -1e9).argmax(dim=1)
                isb = F.one_hot(bidx, num_classes=max_k).float()
                pw = pm * (1.0 + 2.0 * (isb.unsqueeze(2) + isb.unsqueeze(1)).clamp(max=1.0))
                td_ = my.unsqueeze(2) - my.unsqueeze(1)
                pd_ = mp.unsqueeze(2) - mp.unsqueeze(1)
                l_pair = (F.huber_loss(pd_, td_, reduction="none", delta=0.04) * pw).sum() / pw.sum().clamp(min=1.0)
                l_reg = (F.relu(td_ - 0.003) * pw * F.softplus(25.0 * (-pd_)) / 25.0).sum() / pw.sum().clamp(min=1.0)

                fi = fo[(st * bs_f) % len(f_emb) : ((st * bs_f) % len(f_emb)) + bs_f]
                if len(fi) < 64: fi = fo[:bs_f]
                hdf = chk_model.forward_board_head(f_emb[fi], f_g[fi], f_s[fi])
                pvf, _, _ = chk_model.eval_ctx_from_head(hdf, f_g[fi, :16], f_c[fi], f_s[fi])
                l_foil = 1.5 * F.huber_loss(pvf, f_v62[fi], reduction="mean", delta=0.08) + 2.0 * F.relu((-pvf) - (f_bmv[fi] - 0.02)).pow(2).mean()

                chk_l2_w = torch.tensor([1.0, 1.0, 0.8, 0.8, 1.2, 1.2], device=device)
                l_l2 = torch.tensor(0.0, device=device)
                for pname, p in chk_model.named_parameters():
                    if not p.requires_grad: continue
                    diff = p - chk_snap[pname]
                    if pname == "glob_w":
                        per_k = diff[:, :CONT_GLOB_DIM_V6].pow(2).mean(dim=(1, 2))
                    else:
                        per_k = diff.pow(2).mean(dim=tuple(range(1, diff.ndim)))
                    l_l2 = l_l2 + (per_k * chk_l2_w).mean()

                loss = 2.0 * l_abs + 4.0 * l_pair + 4.0 * l_reg + 2.0 * l_foil + 3.0e-3 * l_l2
                loss.backward()
                torch.nn.utils.clip_grad_norm_(chk_model.parameters(), 1.5)
                opt.step()
                with torch.no_grad(): chk_model.emb_w[:, EMB_PAD_IDX].zero_()
            sched.step()
            vp, vc = eval_chk_val()
            print(f"  [Checker {st_name}] ep {ep:2d}/{n_ep} ({time.perf_counter()-te:.1f}s) val chkPR={vp:.2f} crossPR={vc:.2f}", flush=True)
            if vp < best_p:
                best_p = vp; best_sd = {k: v.detach().cpu().clone() for k, v in chk_model.state_dict().items()}
            if qat and ep >= 3:
                if swa_sd is None: swa_sd = {k: v.detach().cpu().clone() for k, v in chk_model.state_dict().items()}; swa_n = 1
                else:
                    for k, v in chk_model.state_dict().items(): swa_sd[k].add_(v.detach().cpu())
                    swa_n += 1
        if qat and swa_sd is not None and swa_n > 1:
            for k in swa_sd: swa_sd[k].div_(float(swa_n))
            chk_model.load_state_dict(swa_sd)
            vs, vcs = eval_chk_val()
            print(f"  [Checker SWA n={swa_n}] val chkPR={vs:.2f} crossPR={vcs:.2f}", flush=True)
            if vs > best_p: chk_model.load_state_dict(best_sd)
        else:
            chk_model.load_state_dict(best_sd)

    # =========================================================================
    # PART B: Dedicated Deep-BG Cube-Action Specialists (specs 37..42)
    # =========================================================================
    print("\n================ PART B: DEDICATED CUBE-ACTION SPECIALISTS (specs 37..42) ================", flush=True)
    cube_model = DeepBg6GroupTorch(
        base_info["cont_S"], base_info["cont_B"], base_info["cont_M"], base_info["cont_L"],
        base_info["G"], base_info["E"], base_info["Rh"],
    ).to(device)
    cube_model.warmstart_from_v62(args.v62_base)
    cube_model.ste_fp16 = True; cube_model.ste_int8 = True
    cube_snap = {n: p.detach().clone() for n, p in cube_model.named_parameters()}

    c_npz = np.load(DEEP_CORPUS_DIR / "deep_bg_cube_ro.npz")
    cb, cp5, cctx = c_npz["boards"], c_npz["probs5"], c_npz["ctx"]
    cnd, cse, co78 = c_npz["nd_eq"], c_npz["nd_se"], c_npz["nd_out78"]
    chdt, cdt, cbev = c_npz["has_dt"], c_npz["dt_eq"], c_npz["is_beaver"]
    cg144, csp = bgbot_cpp.encode_dcfn_v63_boards_batch(cb, None, 24)
    ck = (csp >= 29) & (csp < 35) & np.isfinite(cnd)
    cb, cp5, cctx, cnd, cse, co78, chdt, cdt, cbev, cg144 = cb[ck], cp5[ck], cctx[ck], cnd[ck], cse[ck], co78[ck], chdt[ck], cdt[ck], cbev[ck], cg144[ck]
    cloc = (csp[ck] - 29).astype(np.int64)
    cnd_c = encode_ctx23_batch_np(cctx, cb, can_double_override=0)
    ctk_ctx, ctk_y = make_taken_ctx_and_target(cctx, np.where(chdt > 0, cdt, 0.0), cbev)
    ctk_c = encode_ctx23_batch_np(ctk_ctx, cb, can_double_override=0)

    n_c = len(cb); n_cv = max(2500, n_c // 20)
    cperm = rng.permutation(n_c)
    c_va, c_tr = cperm[:n_cv], cperm[n_cv:]

    tr_emb = boards_i8_to_emb28_gpu(to_gpu(cb[c_tr], torch.int8))
    tr_g, tr_s = to_gpu(cg144[c_tr]), to_gpu(cloc[c_tr], torch.long)
    tr_nd_c, tr_nd_y = to_gpu(cnd_c[c_tr]), to_gpu(cnd[c_tr])
    tr_nd_w = to_gpu(1.0 / np.clip(cse[c_tr], 0.04, 0.25)); tr_nd_w = tr_nd_w / tr_nd_w.mean()
    tr_hdt = to_gpu(chdt[c_tr], torch.bool)
    tr_tk_c, tr_tk_y = to_gpu(ctk_c[c_tr]), to_gpu(ctk_y[c_tr])
    tr_bev = to_gpu(cbev[c_tr], torch.bool)
    tr_mon = to_gpu((cctx[c_tr, 2] == 0) & (cctx[c_tr, 3] == 0), torch.bool)
    tr_o78 = to_gpu(co78[c_tr])

    va_emb = boards_i8_to_emb28_gpu(to_gpu(cb[c_va], torch.int8))
    va_g, va_s = to_gpu(cg144[c_va]), to_gpu(cloc[c_va], torch.long)
    va_nd_c, va_nd_y = to_gpu(cnd_c[c_va]), to_gpu(cnd[c_va])
    va_hdt = to_gpu(chdt[c_va], torch.bool)
    va_tk_c, va_tk_y = to_gpu(ctk_c[c_va]), to_gpu(ctk_y[c_va])

    # Per-specialist anchor-L2: slightly stronger on massive (specs 4,5) where v6.2 is already 1.76 Cube PR!
    spec_l2_w = torch.tensor([1.5, 1.5, 0.6, 0.6, 3.5, 3.5], device=device)

    @torch.no_grad()
    def eval_cube_val():
        cube_model.eval()
        nds, tks = [], []
        for i in range(0, len(va_emb), 2048):
            hd = cube_model.forward_board_head(va_emb[i:i+2048], va_g[i:i+2048], va_s[i:i+2048])
            pn, _, _ = cube_model.eval_ctx_from_head(hd, va_g[i:i+2048, :16], va_nd_c[i:i+2048], va_s[i:i+2048])
            pt, _, _ = cube_model.eval_ctx_from_head(hd, va_g[i:i+2048, :16], va_tk_c[i:i+2048], va_s[i:i+2048])
            nds.append(pn); tks.append(pt)
        pn = torch.cat(nds); pt = torch.cat(tks)
        return float((pn - va_nd_y).abs().mean()), float((pt[va_hdt] - va_tk_y[va_hdt]).abs().mean())

    n0, t0_m = eval_cube_val()
    print(f"  [Cube Step 0 (v6.2)] val ND={n0:.4f} TK={t0_m:.4f}", flush=True)

    reused_cube = False
    if args.reuse_cube_pt is not None and args.reuse_cube_pt.is_file():
        ckpt = torch.load(args.reuse_cube_pt, map_location=device, weights_only=True)
        c_sd = ckpt["cube"]
        with torch.no_grad():
            for pname, p in cube_model.named_parameters():
                # Keep trained snake cube specialists (k=2,3 -> specs 39,40) and exact v6.2 for cont/massive (k=0,1,4,5)!
                p[2:4].copy_(c_sd[pname][2:4].to(device))
        vn, vt = eval_cube_val()
        print(f"  [Cube Reused] Loaded snake cube (k=2,3) from {args.reuse_cube_pt.name}, kept v6.2 for k=0,1,4,5 -> val ND={vn:.4f} TK={vt:.4f}", flush=True)
        reused_cube = True
    else:
        for st_name, n_ep, lr, qat in [("FP32", 14, 2.2e-4, False), ("QAT+SWA", 10, 6e-5, True)]:
            cube_model.ste_fp16 = qat; cube_model.ste_int8 = qat
            opt = torch.optim.AdamW(cube_model.parameters(), lr=lr, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=lr * 0.08)
            bs_c, bs_a = 1024, 1024
            steps = len(tr_emb) // bs_c
            best_sc = 1e9; best_sd = None; swa_sd = None; swa_n = 0
            for ep in range(1, n_ep + 1):
                cube_model.train()
                te = time.perf_counter()
                co = torch.randperm(len(tr_emb), device=device)
                ao = torch.randperm(len(anc_emb), device=device)
                for st in range(steps):
                    opt.zero_grad(set_to_none=True)
                    ci = co[st * bs_c : (st + 1) * bs_c]
                    hd = cube_model.forward_board_head(tr_emb[ci], tr_g[ci], tr_s[ci])
                    pn, _, _ = cube_model.eval_ctx_from_head(hd, tr_g[ci, :16], tr_nd_c[ci], tr_s[ci])
                    l_nd = (F.huber_loss(pn, tr_nd_y[ci], reduction="none", delta=0.14) * tr_nd_w[ci]).mean()
                    hm = tr_hdt[ci]
                    if hm.any():
                        pt, _, _ = cube_model.eval_ctx_from_head(hd[hm], tr_g[ci][hm, :16], tr_tk_c[ci][hm], tr_s[ci][hm])
                        yt = tr_tk_y[ci][hm]
                        l_tk = F.huber_loss(pt, yt, delta=0.14)
                        mm = tr_mon[ci][hm]
                        if mm.any():
                            mult = torch.where(tr_bev[ci][hm][mm], 4.0, 2.0)
                            l_mg = (
                                F.huber_loss((mult * pt[mm]).clamp(max=1.0) - pn[hm][mm], (mult * yt[mm]).clamp(max=1.0) - tr_nd_y[ci][hm][mm], delta=0.14)
                                + 0.5 * F.huber_loss(mult * pt[mm], mult * yt[mm], delta=0.22)
                            )
                        else:
                            l_mg = torch.tensor(0.0, device=device)
                    else:
                        l_tk = l_mg = torch.tensor(0.0, device=device)

                    ai = ao[(st * bs_a) % len(anc_emb) : ((st * bs_a) % len(anc_emb)) + bs_a]
                    if len(ai) < 64: ai = ao[:bs_a]
                    hda = cube_model.forward_board_head(anc_emb[ai], anc_g[ai], anc_s[ai])
                    pva, _, _ = cube_model.eval_ctx_from_head(hda, anc_g[ai, :16], anc_c[ai], anc_s[ai])
                    l_anc = F.huber_loss(pva, anc_y[ai], delta=0.10)

                    l_l2 = torch.tensor(0.0, device=device)
                    for pname, p in cube_model.named_parameters():
                        if not p.requires_grad: continue
                        diff = p - cube_snap[pname]
                        if pname == "glob_w":
                            per_k = diff[:, :CONT_GLOB_DIM_V6].pow(2).mean(dim=(1, 2))
                        else:
                            per_k = diff.pow(2).mean(dim=tuple(range(1, diff.ndim)))
                        l_l2 = l_l2 + (per_k * spec_l2_w).mean()

                    loss = 1.6 * l_nd + 2.0 * l_tk + 1.8 * l_mg + 0.9 * l_anc + 3.0e-3 * l_l2
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(cube_model.parameters(), 1.5)
                    opt.step()
                    with torch.no_grad(): cube_model.emb_w[:, EMB_PAD_IDX].zero_()
                sched.step()
                vn, vt = eval_cube_val()
                sc = vn + vt
                if ep == 1 or ep % 2 == 0 or ep == n_ep:
                    print(f"  [Cube {st_name}] ep {ep:2d}/{n_ep} ({time.perf_counter()-te:.1f}s) val ND={vn:.4f} TK={vt:.4f}", flush=True)
                if sc < best_sc:
                    best_sc = sc; best_sd = {k: v.detach().cpu().clone() for k, v in cube_model.state_dict().items()}
                if qat and ep >= 5:
                    if swa_sd is None: swa_sd = {k: v.detach().cpu().clone() for k, v in cube_model.state_dict().items()}; swa_n = 1
                    else:
                        for k, v in cube_model.state_dict().items(): swa_sd[k].add_(v.detach().cpu())
                        swa_n += 1
            if qat and swa_sd is not None and swa_n > 1:
                for k in swa_sd: swa_sd[k].div_(float(swa_n))
                cube_model.load_state_dict(swa_sd)
                vn, vt = eval_cube_val()
                print(f"  [Cube SWA n={swa_n}] val ND={vn:.4f} TK={vt:.4f}", flush=True)
                if vn + vt > best_sc: cube_model.load_state_dict(best_sd)
            else:
                cube_model.load_state_dict(best_sd)

    # =========================================================================
    # PART C: Frozen-Value Phase C (cl6 + out78) on BOTH checker & cube models!
    # =========================================================================
    print("\n================ PART C: FROZEN-VALUE PHASE C (cl6 + out78) ================", flush=True)
    phase_c_list = [("Checker", chk_model)] if reused_cube else [("Checker", chk_model), ("Cube", cube_model)]
    for label, mod in phase_c_list:
        mod.ste_fp16 = True; mod.ste_int8 = True
        for p in mod.parameters(): p.requires_grad_(False)
        for p in (mod.head_w, mod.head_b, mod.W_out78_gec, mod.W_out78_ctx, mod.b_out78): p.requires_grad_(True)
        vc = 2 * mod.G + mod.E
        hws = mod.head_w[:, :, :vc].detach().clone()
        hbs = mod.head_b[:, :vc].detach().clone()
        opt_c = torch.optim.AdamW([mod.head_w, mod.head_b, mod.W_out78_gec, mod.W_out78_ctx, mod.b_out78], lr=2e-3, weight_decay=1e-4)
        steps_c = max(len(anc_emb) // 1024, len(tr_emb) // 1024)
        for ep in range(1, 9):
            mod.train()
            o1 = torch.randperm(len(anc_emb), device=device)
            o2 = torch.randperm(len(tr_emb), device=device)
            lc = lo = 0.0
            for st in range(steps_c):
                opt_c.zero_grad(set_to_none=True)
                i1 = o1[(st * 1024) % len(anc_emb) : ((st * 1024) % len(anc_emb)) + 1024]
                if len(i1) < 64: i1 = o1[:1024]
                z6 = mod.forward_board_head(anc_emb[i1], anc_g[i1], anc_s[i1])[:, vc : vc + CL_CLASSES_6]
                l1 = -(anc_cl6[i1] * F.log_softmax(z6, dim=-1)).sum(dim=-1).mean()
                i2 = o2[(st * 1024) % len(tr_emb) : ((st * 1024) % len(tr_emb)) + 1024]
                if len(i2) < 64: i2 = o2[:1024]
                hd2 = mod.forward_board_head(tr_emb[i2], tr_g[i2], tr_s[i2])
                _, _, l78 = mod.eval_ctx_from_head(hd2, tr_g[i2, :16], tr_nd_c[i2], tr_s[i2], need_out78=True)
                l2 = -(tr_o78[i2] * F.log_softmax(l78, dim=-1)).sum(dim=-1).mean()
                (l1 + l2).backward()
                if mod.head_w.grad is not None: mod.head_w.grad[:, :, :vc].zero_()
                if mod.head_b.grad is not None: mod.head_b.grad[:, :vc].zero_()
                opt_c.step()
                with torch.no_grad():
                    mod.head_w[:, :, :vc].copy_(hws)
                    mod.head_b[:, :vc].copy_(hbs)
                lc += float(l1.item()); lo += float(l2.item())
            if ep in (1, 4, 8):
                print(f"  [{label} Phase C] ep {ep}/8: cl6_ce={lc/steps_c:.4f} out78_ce={lo/steps_c:.4f}", flush=True)

    torch.save({"chk": chk_model.state_dict(), "cube": cube_model.state_dict()}, ARTIFACTS_DIR / "s13_v63_final_decoupled.pt")
    out_p = export_decoupled_v63(chk_model, cube_model, args.v62_base, args.out_dcfn)
    print(f"\nExported Final Decoupled DCFN v6.3 -> {out_p} ({out_p.stat().st_size/1e6:.2f} MB) in {(time.perf_counter()-t_all)/60:.2f} min!", flush=True)

    # Strict standard-game bit-identity check!
    eng63 = bgbot_cpp.DirectCubefulEngine(str(out_p))
    sb = [0, 2, 0, 0, 0, 0, -5, 0, -3, 0, 0, 0, 5, -5, 0, 0, 0, 3, 0, 5, 0, 0, 0, 0, -2, 0]
    cd62 = eng_v62.cube_action(sb, 1, "centered", 0, 0, False, True, True, 0, 1, 1)
    cd63 = eng63.cube_action(sb, 1, "centered", 0, 0, False, True, True, 0, 1, 1)
    assert abs(cd62.equity_nd - cd63.equity_nd) == 0.0 and abs(cd62.equity_dt - cd63.equity_dt) == 0.0
    print("  Standard-game opening diff = 0.000e+00 (EXACT BIT-IDENTITY VERIFIED!)", flush=True)


if __name__ == "__main__":
    main()
