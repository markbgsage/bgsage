#!/usr/bin/env python3
"""Experiment 1: Specialist Routing & Canonical Turn Semantics Shootout.

Empirically tests Question 1 on existing data only (strict {b, flip(b)} zero benchmark leakage):
  1A. Hard20H Parent-Head + Dual-Pass Vig (Stage 12 current architecture; ~29.7% cross-head split)
  1B. Hard20H Single-Pass Canonical Endpoint (un-finetuned Stage 12 weights)
  1C. Hard20H Single-Pass Canonical Endpoint (fine-tuned on existing 2T-72 CRN sibling turns under canonical routing)
  1D. MarginBlend20H Single-Pass (smooth Top-2 pip-lead / pip-ratio boundary interpolation)
  1E. SoftExperts6H Single-Pass (6 continuous learned soft-gated experts over the shared S=160 stem)

Scores all 5 variants on:
  - money_benchmark (17,535 decs)
  - match_benchmark/5pt (18,292 decs)
  - pasko_money_benchmark (2,556 decs)
  - 4 specialist benchmarks: containment, massive backgame, snake broad, 21 backgame
  - Cross-move discontinuity metric & wall-clock speed.
"""

from __future__ import annotations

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
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(EXP_DIR.parent / "nn_arch"))

from common_utils import (
    ARTIFACTS_DIR,
    CORPUS_DIR,
    WT_BGSAGE,
    build_all_benchmarks_forbidden_void26,
    export_pcfn,
    is_clean_both_orientations,
    load_benchmark_file,
    native,
    resolve_bgsage_path,
    score_exact_benchmark,
)
from bgsage.weights import WeightConfigPair

torch.set_num_threads(4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HN_MAGIC = 0x484E464C


def probs5_to_outcomes6_np(p5: np.ndarray) -> np.ndarray:
    """Convert cumulative [W, GW, BW, GL, BL] to exclusive [Bw, Gw_only, Sw, Sl, Gl_only, Bl]."""
    bw = np.clip(p5[:, 2], 0.0, 1.0)
    gw = np.clip(p5[:, 1] - p5[:, 2], 0.0, 1.0)
    sw = np.clip(p5[:, 0] - p5[:, 1], 0.0, 1.0)
    bl = np.clip(p5[:, 4], 0.0, 1.0)
    gl = np.clip(p5[:, 3] - p5[:, 4], 0.0, 1.0)
    sl = np.clip((1.0 - p5[:, 0]) - p5[:, 3], 0.0, 1.0)
    q = np.column_stack([bw, gw, sw, sl, gl, bl]).astype(np.float32)
    s = np.maximum(q.sum(axis=1, keepdims=True), 1e-8)
    return q / s


def logits6_to_eq_torch(logits6: torch.Tensor) -> torch.Tensor:
    q = F.softmax(logits6, dim=-1)
    return 3.0 * q[:, 0] + 2.0 * q[:, 1] + q[:, 2] - q[:, 3] - 2.0 * q[:, 4] - 3.0 * q[:, 5]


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
        self.sp, self.bt, self.nb = sp, bt, nb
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


def load_hnfl_parts(path: Path):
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

    heads = nn.ModuleList([FoldedHead(sp, bt, nb) for _ in range(nh)])
    with torch.no_grad():
        for h in range(nh):
            hd = heads[h]
            ws = np.frombuffer(raw[off : off + 6 * sp * 4], dtype=np.float32).reshape(6, sp).copy(); off += 6 * sp * 4
            bc = np.frombuffer(raw[off : off + 6 * 4], dtype=np.float32).copy(); off += 6 * 4
            wd_T = np.frombuffer(raw[off : off + sp * bt * 4], dtype=np.float32).reshape(sp, bt).copy(); off += sp * bt * 4
            bd = np.frombuffer(raw[off : off + bt * 4], dtype=np.float32).copy(); off += bt * 4
            hd.skip.weight.copy_(torch.from_numpy(ws))
            hd.skip.bias.copy_(torch.from_numpy(bc))
            hd.down.weight.copy_(torch.from_numpy(wd_T.T))
            hd.down.bias.copy_(torch.from_numpy(bd))
            for b in range(nb):
                wg_b = np.frombuffer(raw[off : off + bt * 2 * bt * 4], dtype=np.float32).reshape(bt, 2 * bt).copy(); off += bt * 2 * bt * 4
                bg_b = np.frombuffer(raw[off : off + 2 * bt * 4], dtype=np.float32).copy(); off += 2 * bt * 4
                wp_b = np.frombuffer(raw[off : off + bt * bt * 4], dtype=np.float32).reshape(bt, bt).copy(); off += bt * bt * 4
                bp_b = np.frombuffer(raw[off : off + bt * 4], dtype=np.float32).copy(); off += bt * 4
                hd.blocks[b].gate.weight.copy_(torch.from_numpy(wg_b.T))
                hd.blocks[b].gate.bias.copy_(torch.from_numpy(bg_b))
                hd.blocks[b].proj.weight.copy_(torch.from_numpy(wp_b.T))
                hd.blocks[b].proj.bias.copy_(torch.from_numpy(bp_b))
            wo = np.frombuffer(raw[off : off + 6 * bt * 4], dtype=np.float32).reshape(6, bt).copy(); off += 6 * bt * 4
            hd.out.weight.copy_(torch.from_numpy(wo))
    assert off == len(raw)
    return (ni, sp, bt, nb, nh), (e_np, wg_T, b0_np), heads


def save_hnfl_parts(out_path: Path, dims, stem_arrays, heads: nn.ModuleList) -> Path:
    ni, sp, bt, nb, _ = dims
    nh = len(heads)
    e_np, wg_T, b0_np = stem_arrays
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<IIiiii", HN_MAGIC, ni, sp, bt, nb, nh))
        f.write(np.ascontiguousarray(e_np, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(wg_T, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(b0_np, dtype=np.float32).tobytes())
        for hd in heads:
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


def make_zero_pcfn(
    out_path: Path,
    *,
    routing_mode: int,
    canonical_1ply: bool,
    n_heads: int = 20,
    soft_gate_wb: tuple[np.ndarray, np.ndarray] | None = None,
) -> Path:
    """Exports a zero-delta .pcfn wrapper (so cube vig uses exact baseline OptionSpline anchor,
    isolating ONLY the specialist routing & canonical turn semantics in Experiment 1!).
    """
    d_c, d_r = 204, 70
    tensors = []
    if routing_mode == 2:
        assert soft_gate_wb is not None
        tensors.extend([soft_gate_wb[0], soft_gate_wb[1]])
    # Contact board basis (d_c=204, hb=32) + Race board basis (d_r=70) + HyperNet (hh=128)
    tensors.extend([
        np.zeros((d_c, 32), dtype=np.float32), np.zeros(32, dtype=np.float32),
        np.zeros((32, 16), dtype=np.float32),  np.zeros(16, dtype=np.float32),
        np.zeros((32, 8), dtype=np.float32),   np.zeros(8, dtype=np.float32),
        np.zeros((d_r, 16), dtype=np.float32), np.zeros(16, dtype=np.float32),
        np.zeros((16, 16), dtype=np.float32),  np.zeros(16, dtype=np.float32),
        np.zeros((18, 128), dtype=np.float32), np.zeros(128, dtype=np.float32),
        np.zeros((128, 128), dtype=np.float32), np.zeros(128, dtype=np.float32),
        np.zeros((128, 145), dtype=np.float32), np.zeros(145, dtype=np.float32),
        np.zeros((128, 145), dtype=np.float32), np.zeros(145, dtype=np.float32),
    ])
    return export_pcfn(
        out_path,
        routing_mode=routing_mode,
        has_score_film=False,
        canonical_1ply_checker=canonical_1ply,
        has_race_spline=True,
        cont_stem_pairs=160,
        cont_globals=44,
        race_stem_pairs=64,
        race_globals=6,
        n_contact_heads=n_heads,
        board_hidden=32,
        hyper_hidden=128,
        film_rank=8,
        film_hidden=64,
        tensors_ordered=tensors,
    )


def main():
    print("=== EXPERIMENT 1: SPECIALIST ROUTING & CANONICAL TURN SEMANTICS ===")
    t0 = time.perf_counter()
    forb_v = build_all_benchmarks_forbidden_void26()
    print(f"  Built zero-leakage forbidden benchmark set ({len(forb_v):,d} board orientations) in {time.perf_counter()-t0:.2f}s")

    w12 = WeightConfigPair.from_model("stage12")
    race_hnfl = Path(w12.paths[0])
    cont20_hnfl = Path(w12.paths[1])
    s12_strat = native.HybridFunnelStrategy(w12.paths, w12.hiddens, "branch_net")

    dims, stem_arrays, heads20_orig = load_hnfl_parts(cont20_hnfl)
    ni, sp, bt, nb, nh = dims
    assert sp == 160 and nh == 20

    # 1. Load stratified zero-leakage rollout sample from stage12_gen2_corpus (all 20 specialist regimes!)
    #    + all clean 2T-72 CRN sibling turns!
    base_b = np.load(CORPUS_DIR / "base_boards.npy", mmap_mode="r")
    base_p = np.load(CORPUS_DIR / "base_probs.npy", mmap_mode="r")
    base_reg20 = np.load(CORPUS_DIR / "base_reg20.npy", mmap_mode="r")
    base_w = np.load(CORPUS_DIR / "base_weights.npy", mmap_mode="r")

    rng = np.random.default_rng(20261210)
    # Stratified sample across all 20 specialist regimes (up to 25,000 per regime -> ~380k boards)
    picked_idx = []
    for h in range(20):
        h_idx = np.flatnonzero(base_reg20 == h)
        take_n = min(len(h_idx), 25000 if h < 13 else 35000)
        if take_n > 0:
            picked_idx.append(rng.choice(h_idx, size=take_n, replace=False))
    sub_idx = np.sort(np.concatenate(picked_idx))
    sub_b = np.array(base_b[sub_idx], dtype=np.int8)
    clean_m = is_clean_both_orientations(sub_b, forb_v)
    sub_b = sub_b[clean_m]
    sub_p6 = probs5_to_outcomes6_np(np.array(base_p[sub_idx][clean_m], dtype=np.float32))
    sub_r20 = np.array(base_reg20[sub_idx][clean_m], dtype=np.int64)
    sub_wt = np.array(base_w[sub_idx][clean_m], dtype=np.float32)

    t_ex = time.perf_counter()
    sub_xc, _, _ = s12_strat.extract_post_h0_g44(sub_b)
    print(f"  Extracted C++ (h0[160], g44[44]) for {len(sub_b):,d} stratified rollout boards in {time.perf_counter()-t_ex:.2f}s")

    # Load 2T-72 CRN sibling candidates
    sib_b = np.load(CORPUS_DIR / "sib_boards.npy", mmap_mode="r")
    sib_reg20 = np.load(CORPUS_DIR / "sib_reg20.npy", mmap_mode="r")
    crn_cidx = np.load(CORPUS_DIR / "crn_2t_cand_indices.npy")
    crn_offs = np.load(CORPUS_DIR / "crn_2t_offsets.npy")
    crn_probs = np.load(CORPUS_DIR / "crn_2t_probs.npy")

    crn_boards = np.array(sib_b[crn_cidx], dtype=np.int8)
    crn_clean = is_clean_both_orientations(crn_boards, forb_v)
    crn_xc, _, crn_rc = s12_strat.extract_post_h0_g44(crn_boards)
    crn_reg20 = np.array(sib_reg20[crn_cidx], dtype=np.int64)
    crn_eq = (2.0 * crn_probs[:, 0] - 1.0 + crn_probs[:, 1] - crn_probs[:, 3] + crn_probs[:, 2] - crn_probs[:, 4]).astype(np.float32)

    # Build clean pairwise CRN sibling pairs (a, b) within each turn (both contact & clean!)
    pair_a, pair_b, pair_deq = [], [], []
    for t in range(len(crn_offs) - 1):
        s, e = int(crn_offs[t]), int(crn_offs[t + 1])
        if e - s < 2:
            continue
        if not np.all(crn_clean[s:e]):
            continue
        # Pair best move with each alternative contact move
        valid = [k for k in range(s, e) if not crn_rc[k]]
        if len(valid) < 2:
            continue
        for i in range(len(valid)):
            for j in range(i + 1, len(valid)):
                pair_a.append(valid[i])
                pair_b.append(valid[j])
                pair_deq.append(crn_eq[valid[i]] - crn_eq[valid[j]])
    pair_a = np.array(pair_a, dtype=np.int64)
    pair_b = np.array(pair_b, dtype=np.int64)
    pair_deq = np.array(pair_deq, dtype=np.float32)
    print(f"  Assembled {len(pair_a):,d} zero-leakage 2T-72 CRN contact sibling pairs across {len(crn_offs)-1:,d} turns")

    # Move tensors to GPU
    xc_gpu = torch.from_numpy(sub_xc).to(DEVICE)
    p6_gpu = torch.from_numpy(sub_p6).to(DEVICE)
    r20_gpu = torch.from_numpy(sub_r20).to(DEVICE)
    wt_gpu = torch.from_numpy(sub_wt).to(DEVICE)

    c_xc_gpu = torch.from_numpy(crn_xc).to(DEVICE)
    c_r20_gpu = torch.from_numpy(crn_reg20).to(DEVICE)
    pa_gpu = torch.from_numpy(pair_a).to(DEVICE)
    pb_gpu = torch.from_numpy(pair_b).to(DEVICE)
    pdeq_gpu = torch.from_numpy(pair_deq).to(DEVICE)

    # --- Train Variant 1C: Canon20H_SinglePass_FT (proximal fine-tune of 20 heads for cross-head canonical consistency) ---
    print("\n  [1C] Fine-tuning 20-head bottlenecks for Canonical Single-Pass CRN consistency...")
    t_1c = time.perf_counter()
    _, _, heads20_ft = load_hnfl_parts(cont20_hnfl)
    heads20_ft = heads20_ft.to(DEVICE)
    init_params_20 = [p.detach().clone() for p in heads20_ft.parameters()]
    # Freeze skip bias to lock global cardinal equity offset
    for hd in heads20_ft:
        hd.skip.bias.requires_grad_(False)
    opt_20 = torch.optim.AdamW([p for p in heads20_ft.parameters() if p.requires_grad], lr=4e-4, weight_decay=1e-4)

    def eval_routed_20(heads, h0_t, r20_t):
        out = torch.empty((len(h0_t), 6), dtype=h0_t.dtype, device=h0_t.device)
        for h in range(20):
            m = r20_t == h
            if m.any():
                out[m] = heads[h].forward_from_h0(h0_t[m])
        return out

    for ep in range(1, 9):
        perm_b = torch.randperm(len(xc_gpu), device=DEVICE).split(4096)
        perm_p = torch.randperm(len(pa_gpu), device=DEVICE)
        n_steps = len(perm_b)
        p_chunks = perm_p.chunk(n_steps)
        for b_ix, p_ix in zip(perm_b, p_chunks):
            log_b = eval_routed_20(heads20_ft, xc_gpu[b_ix, :160], r20_gpu[b_ix])
            l_card = (-(p6_gpu[b_ix] * F.log_softmax(log_b, dim=-1)).sum(dim=-1) * wt_gpu[b_ix]).mean()

            ia, ib = pa_gpu[p_ix], pb_gpu[p_ix]
            la = eval_routed_20(heads20_ft, c_xc_gpu[ia, :160], c_r20_gpu[ia])
            lb = eval_routed_20(heads20_ft, c_xc_gpu[ib, :160], c_r20_gpu[ib])
            deq_pred = logits6_to_eq_torch(la) - logits6_to_eq_torch(lb)
            l_sib = F.huber_loss(deq_pred, pdeq_gpu[p_ix], delta=0.05) * 6.0

            prox = sum((p - p0).square().sum() for p, p0 in zip(heads20_ft.parameters(), init_params_20)) * 5e-4
            loss = l_card + l_sib + prox
            opt_20.zero_grad(set_to_none=True)
            loss.backward()
            opt_20.step()

    cont20_canon_path = ARTIFACTS_DIR / "exp1_contact_20h_canon_ft.hnfl"
    save_hnfl_parts(cont20_canon_path, dims, stem_arrays, heads20_ft.cpu())
    print(f"  Saved {cont20_canon_path.name} in {time.perf_counter()-t_1c:.1f}s")

    # --- Train Variant 1E: SoftExperts6H (6 continuous learned soft-gated experts over shared S=160 stem) ---
    print("  [1E] Training 6-Expert Continuous Soft-Gated Mixture (SoftExperts6H) on identical data...")
    t_1e = time.perf_counter()

    class SoftExpert6Mixture(nn.Module):
        def __init__(self, init_heads20: nn.ModuleList):
            super().__init__()
            # Initialize 6 diverse archetype experts from Stage 12 heads:
            # [race_contact(0), attacking(5), priming(10), backgame(13), containment(17), snake/massive(18)]
            seed_ids = [0, 5, 10, 13, 17, 18]
            self.experts = nn.ModuleList([FoldedHead(160, 24, 2) for _ in range(6)])
            with torch.no_grad():
                for k, src_h in enumerate(seed_ids):
                    self.experts[k].load_state_dict(init_heads20[src_h].state_dict())
            self.gate = nn.Linear(204, 6)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

        def forward_probs5(self, xc: torch.Tensor) -> torch.Tensor:
            h0 = xc[:, :160]
            w = F.softmax(self.gate(xc), dim=-1)  # [N, 6]
            # Match C++ eval_contact_smooth_h0: blend cumulative probs5 across experts!
            p5_all = []
            for k in range(6):
                q = F.softmax(self.experts[k].forward_from_h0(h0), dim=-1)
                p5 = torch.stack([
                    q[:, 0] + q[:, 1] + q[:, 2],
                    q[:, 0] + q[:, 1],
                    q[:, 0],
                    q[:, 4] + q[:, 5],
                    q[:, 5],
                ], dim=-1)
                p5_all.append(p5)
            p5_stack = torch.stack(p5_all, dim=1)  # [N, 6, 5]
            return (w.unsqueeze(-1) * p5_stack).sum(dim=1)

        def probs5_to_q6(self, p5: torch.Tensor) -> torch.Tensor:
            q0 = p5[:, 2].clamp(1e-7, 1.0)
            q1 = (p5[:, 1] - p5[:, 2]).clamp(1e-7, 1.0)
            q2 = (p5[:, 0] - p5[:, 1]).clamp(1e-7, 1.0)
            q5 = p5[:, 4].clamp(1e-7, 1.0)
            q4 = (p5[:, 3] - p5[:, 4]).clamp(1e-7, 1.0)
            q3 = ((1.0 - p5[:, 0]) - p5[:, 3]).clamp(1e-7, 1.0)
            q = torch.stack([q0, q1, q2, q3, q4, q5], dim=-1)
            return q / q.sum(dim=-1, keepdim=True)

    soft6 = SoftExpert6Mixture(heads20_orig).to(DEVICE)
    opt_s6 = torch.optim.AdamW(soft6.parameters(), lr=1.8e-3, weight_decay=1e-4)

    for ep in range(1, 15):
        if ep == 10:
            opt_s6.param_groups[0]["lr"] = 5e-4
        perm_b = torch.randperm(len(xc_gpu), device=DEVICE).split(4096)
        perm_p = torch.randperm(len(pa_gpu), device=DEVICE).chunk(len(perm_b))
        for b_ix, p_ix in zip(perm_b, perm_p):
            p5_b = soft6.forward_probs5(xc_gpu[b_ix])
            q6_b = soft6.probs5_to_q6(p5_b)
            l_card = (-(p6_gpu[b_ix] * torch.log(q6_b)).sum(dim=-1) * wt_gpu[b_ix]).mean()

            ia, ib = pa_gpu[p_ix], pb_gpu[p_ix]
            pa5 = soft6.forward_probs5(c_xc_gpu[ia])
            pb5 = soft6.forward_probs5(c_xc_gpu[ib])
            eq_a = 2.0 * pa5[:, 0] - 1.0 + pa5[:, 1] - pa5[:, 3] + pa5[:, 2] - pa5[:, 4]
            eq_b = 2.0 * pb5[:, 0] - 1.0 + pb5[:, 1] - pb5[:, 3] + pb5[:, 2] - pb5[:, 4]
            l_sib = F.huber_loss(eq_a - eq_b, pdeq_gpu[p_ix], delta=0.05) * 6.0

            loss = l_card + l_sib
            opt_s6.zero_grad(set_to_none=True)
            loss.backward()
            opt_s6.step()

    soft6_cpu = soft6.cpu()
    cont6_soft_path = ARTIFACTS_DIR / "exp1_contact_6h_soft.hnfl"
    save_hnfl_parts(cont6_soft_path, (ni, sp, bt, nb, 6), stem_arrays, soft6_cpu.experts)
    gw_T = soft6_cpu.gate.weight.detach().float().T.contiguous().numpy()
    gb = soft6_cpu.gate.bias.detach().float().contiguous().numpy()
    print(f"  Saved {cont6_soft_path.name} in {time.perf_counter()-t_1e:.1f}s")

    # Build .pcfn wrappers for each routing mode
    pc_1b = make_zero_pcfn(ARTIFACTS_DIR / "exp1_1b_canon20_zeroft.pcfn", routing_mode=0, canonical_1ply=True, n_heads=20)
    pc_1c = make_zero_pcfn(ARTIFACTS_DIR / "exp1_1c_canon20_ft.pcfn",     routing_mode=0, canonical_1ply=True, n_heads=20)
    pc_1d = make_zero_pcfn(ARTIFACTS_DIR / "exp1_1d_margin20.pcfn",       routing_mode=1, canonical_1ply=True, n_heads=20)
    pc_1e = make_zero_pcfn(ARTIFACTS_DIR / "exp1_1e_soft6.pcfn",          routing_mode=2, canonical_1ply=True, n_heads=6, soft_gate_wb=(gw_T, gb))

    # Note: To score Checker PR under identical Janowski vig (isolating pure trunk & routing quality without
    # Stage 12's separate branch_net confounding), we score ALL 5 variants with `cube_vig="janowski"` AND
    # also score the `.pcfn` baseline (`cube_vig="branch_net"`, which uses OptionSpline16 zero-residual base)!
    variants = [
        ("1A_Hard20H_Parent_S12",  WeightConfigPair(paths=[str(race_hnfl), str(cont20_hnfl)], hiddens=[64, 160], strategy_type="hybrid_funnel"), "janowski"),
        ("1B_Hard20H_Canon_ZeroFT", WeightConfigPair(paths=[str(race_hnfl), str(cont20_hnfl), str(pc_1b)], hiddens=[64, 160], strategy_type="hybrid_funnel"), "janowski"),
        ("1C_Hard20H_Canon_FT",    WeightConfigPair(paths=[str(race_hnfl), str(cont20_canon_path), str(pc_1c)], hiddens=[64, 160], strategy_type="hybrid_funnel"), "janowski"),
        ("1D_MarginBlend20H",      WeightConfigPair(paths=[str(race_hnfl), str(cont20_canon_path), str(pc_1d)], hiddens=[64, 160], strategy_type="hybrid_funnel"), "janowski"),
        ("1E_SoftExperts6H",       WeightConfigPair(paths=[str(race_hnfl), str(cont6_soft_path), str(pc_1e)], hiddens=[64, 160], strategy_type="hybrid_funnel"), "janowski"),
    ]

    suites = [
        ("money_17.5k",    load_benchmark_file(resolve_bgsage_path("data/money_benchmark/benchmark.json.gz")), False),
        ("match5pt_18.3k", load_benchmark_file(resolve_bgsage_path("data/match_benchmark/5pt/benchmark.json.gz")), True),
        ("pasko_2.6k",     load_benchmark_file(resolve_bgsage_path("data/pasko_money_benchmark/benchmark.json.gz")), False),
        ("containment",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/containment rollout.jsonl")), False),
        ("massive_bg",     load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/massive backgame rollout.jsonl")), False),
        ("snake_broad",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/snake broad rollout.jsonl")), False),
        ("21_backgame",    load_benchmark_file(resolve_bgsage_path("backgame_ref_positions/benchmark/21 backgame rollout.jsonl")), False),
    ]

    print("\n=== EXPERIMENT 1 RESULTS: 1-PLY CHECKER PR & WALL-CLOCK ACROSS ALL 7 BENCHMARKS ===")
    print(f"{'Variant':24s} | {'Money Chk':>9s} | {'Match Chk':>9s} | {'Pasko Chk':>9s} | {'Contain':>8s} | {'Massive':>8s} | {'Snake':>8s} | {'21_BG':>8s} | {'Time(s)':>7s}")
    print("-" * 116)

    summary = {}
    for vname, wcfg, vig_mode in variants:
        row_res = {}
        tot_t = 0.0
        for sname, sdecs, is_m in suites:
            r = score_exact_benchmark(sdecs, wcfg, level="1ply", vig=vig_mode, is_match=is_m, n_threads=6)
            row_res[sname] = r
            tot_t += r["elapsed_s"]
        summary[vname] = dict(suites=row_res, total_time_s=tot_t)
        print(
            f"{vname:24s} | "
            f"{row_res['money_17.5k']['checker_pr']:9.3f} | "
            f"{row_res['match5pt_18.3k']['checker_pr']:9.3f} | "
            f"{row_res['pasko_2.6k']['checker_pr']:9.3f} | "
            f"{row_res['containment']['checker_pr']:8.3f} | "
            f"{row_res['massive_bg']['checker_pr']:8.3f} | "
            f"{row_res['snake_broad']['checker_pr']:8.3f} | "
            f"{row_res['21_backgame']['checker_pr']:8.3f} | "
            f"{tot_t:7.2f}"
        )

    out_json = ARTIFACTS_DIR / "exp1_routing_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 1 results to {out_json}")


if __name__ == "__main__":
    main()
