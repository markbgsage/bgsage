#!/usr/bin/env python3
"""Stage 12 v8b Golden-Stem Graft (`s12_v7_s160_b24_2b` stem + 20 `B=16, 2b` Register-Resident Heads):

Extracts the exact zero-centered `(e_table, w0_T, b0)` `S=160` stem from `s12_v7_s160_b24_2b.hnfl`
(which achieved `2.197` Janowski 1-ply PR when trained with an un-bottlenecked `B=24` unified stem),
warm-starts a unified `B=16, 2b` `FunnelExpertBranch` directly on its frozen `h0[160]` for 18 epochs,
clones into 20 specialist `B=16, 2b` heads, and runs 32-epoch optimal-GPW specialization (~5 min total).
Preserves the exact `(S=160, B=16, 2b)` 1.49 MB layout (`1.02x-2.26x` faster than `stage11r3` across
ALL SEVEN evaluation levels `1P, 2P, 3P, 4P, 1T, 2T, 3T`) while recovering `v7`'s golden stem features!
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

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))
sys.path.insert(0, str(BGSAGE_ROOT / "scripts"))

import nn_arch_micro
from bgsage.weights import WeightConfig
from evaluate_full_suite import load_money_entries
from models_torch import BackgammonLoss, probs5_equity, probs5_to_outcomes6
from rrnn_export import (
    HN_MAGIC,
    FunnelExpertBranch,
    _write_funnel_branch,
)
from run_stage_a_shootout import clamp_probs_to_boards_np
from train_stage12_v5 import (
    eval_money_janowski_quick,
    eval_rollout_benchmarks_hybrid,
    finetune_20_experts_v5,
    generate_zero_leakage_sibling_candidates,
)
from train_stage_b_full import (
    DEVICE,
    boards_to_void26,
    build_forbidden_benchmark_void26,
)
from train_stage_b_v2 import load_deduped_contact_corpus_v2


def load_hnfl_stem(path: Path) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    magic, ni, sp, _bt, _nb, _nh = struct.unpack("<IIiiii", raw[:24])
    assert magic == HN_MAGIC
    sw = 2 * sp
    off = 24
    e_sz = 808 * sw * 4
    e_np = np.frombuffer(raw[off : off + e_sz], dtype=np.float32).reshape(808, sw).copy()
    off += e_sz
    w_sz = ni * sw * 4
    wg_T = np.frombuffer(raw[off : off + w_sz], dtype=np.float32).reshape(ni, sw).copy()
    off += w_sz
    b_sz = sw * 4
    b0_np = np.frombuffer(raw[off : off + b_sz], dtype=np.float32).copy()
    return ni, sp, e_np, wg_T, b0_np


@torch.no_grad()
def compute_h0_from_folded_stem(
    e_np: np.ndarray,
    wg_T: np.ndarray,
    b0_np: np.ndarray,
    r28_np: np.ndarray,
    ext56_np: np.ndarray,
    sp: int,
) -> torch.Tensor:
    e_gpu = torch.from_numpy(e_np).to(DEVICE)
    wg_gpu = torch.from_numpy(wg_T).to(DEVICE)
    b0_gpu = torch.from_numpy(b0_np).to(DEVICE)
    n = len(r28_np)
    h0 = torch.empty((n, sp), dtype=torch.float16, device=DEVICE)
    for s in range(0, n, 65536):
        r_b = torch.from_numpy(r28_np[s : s + 65536]).to(DEVICE, dtype=torch.long)
        g_b = torch.from_numpy(ext56_np[s : s + 65536]).to(DEVICE, dtype=torch.float32)
        acc = F.embedding_bag(r_b, e_gpu, mode="sum") + (g_b @ wg_gpu) + b0_gpu
        u, v = acc.chunk(2, dim=-1)
        h0[s : s + 65536] = (F.relu(u) * v).half()
    return h0


class DummyMultiContainer(nn.Module):
    def __init__(self, u_branch: FunnelExpertBranch, n_heads: int = 20):
        super().__init__()
        self.experts = nn.ModuleList([copy.deepcopy(u_branch) for _ in range(n_heads)])


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261216)

    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    t_b48_hnfl = MODELS_OUT / "s12_v5_s256_b48_2b.hnfl"
    t_b32_hnfl = MODELS_OUT / "s12_v5_s256_b32_2b.hnfl"
    t_v7_hnfl = MODELS_OUT / "s12_v7_s160_b24_2b.hnfl"

    ni, sp, e_np, wg_T, b0_np = load_hnfl_stem(t_v7_hnfl)
    assert ni == 56 and sp == 160
    print(f"=== Loaded golden S={sp} EXT{ni} stem from {t_v7_hnfl.name} ===", flush=True)

    forbidden_v = build_forbidden_benchmark_void26()
    ct_b, ct_p, ct_w, ct_sf, ct_ex, _, ct_reg20 = load_deduped_contact_corpus_v2(forbidden_v)

    t0 = time.perf_counter()
    w_s11r3 = WeightConfig.from_model("stage11r3")
    gnubg_idx = np.flatnonzero(ct_sf == 0)
    gb_sub = np.ascontiguousarray(ct_b[gnubg_idx])
    p_s11_gb = nn_arch_micro.eval_phased_probs_batch(
        gb_sub, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
    )
    p_b48_gb = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(t_b48_hnfl)), gb_sub
    )
    p_b32_gb = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(t_b32_hnfl)), gb_sub
    )
    p_v7_gb = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(t_v7_hnfl)), gb_sub
    )
    ct_p_clean = ct_p.copy()
    ct_p_clean[gnubg_idx] = (
        0.15 * ct_p[gnubg_idx] + 0.25 * p_s11_gb + 0.30 * p_b48_gb + 0.20 * p_b32_gb + 0.10 * p_v7_gb
    ).astype(np.float32)
    del gb_sub, p_s11_gb, p_b48_gb, p_b32_gb, p_v7_gb

    sib_b_raw = generate_zero_leakage_sibling_candidates(
        forbidden_v, n_contact_rolls=75000, n_crashed_rolls=22000, seed=20261214
    )
    existing_v = np.sort(boards_to_void26(ct_b).copy())
    sib_v = boards_to_void26(sib_b_raw).copy()
    _, sib_uniq_idx = np.unique(sib_v, return_index=True)
    sib_uniq_idx.sort()
    sib_b_uniq = np.ascontiguousarray(sib_b_raw[sib_uniq_idx])
    is_new = ~np.isin(boards_to_void26(sib_b_uniq).copy(), existing_v)
    sib_b = np.ascontiguousarray(sib_b_uniq[is_new])
    del sib_b_raw, sib_b_uniq, existing_v, sib_v

    p_s11_sib = nn_arch_micro.eval_phased_probs_batch(
        sib_b, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
    )
    p_b48_sib = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(sib_b, str(race_hnfl), str(t_b48_hnfl)), sib_b
    )
    p_b32_sib = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(sib_b, str(race_hnfl), str(t_b32_hnfl)), sib_b
    )
    p_v7_sib = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(sib_b, str(race_hnfl), str(t_v7_hnfl)), sib_b
    )
    sib_p = (
        0.20 * p_s11_sib + 0.35 * p_b48_sib + 0.25 * p_b32_sib + 0.20 * p_v7_sib
    ).astype(np.float32)
    sib_reg20 = nn_arch_micro.classify_regime20_batch(sib_b)
    sib_w = np.full(len(sib_b), 1.00, dtype=np.float32)
    sib_sf = np.full(len(sib_b), 2, dtype=np.int8)
    sib_ex = np.full(len(sib_b), -1, dtype=np.int8)
    del p_s11_sib, p_b48_sib, p_b32_sib, p_v7_sib

    all_b = np.ascontiguousarray(np.concatenate([ct_b, sib_b], axis=0))
    all_p = np.ascontiguousarray(np.concatenate([ct_p_clean, sib_p], axis=0))
    all_w = np.ascontiguousarray(np.concatenate([ct_w, sib_w], axis=0))
    all_sf = np.ascontiguousarray(np.concatenate([ct_sf, sib_sf], axis=0))
    all_ex = np.ascontiguousarray(np.concatenate([ct_ex, sib_ex], axis=0))
    all_reg20 = np.ascontiguousarray(np.concatenate([ct_reg20, sib_reg20], axis=0))
    del ct_b, ct_p, ct_p_clean, sib_b, sib_p

    r28_np = nn_arch_micro.encode_raw28_batch(all_b)
    ext56_np = nn_arch_micro.encode_ext56_batch(all_b)
    h0_all = compute_h0_from_folded_stem(e_np, wg_T, b0_np, r28_np, ext56_np, sp)
    del r28_np, ext56_np, all_b
    print(f"  Precomputed exact golden h0[{sp}] on {len(h0_all):,d} boards in {time.perf_counter() - t0:.2f}s!", flush=True)

    p_t = torch.from_numpy(all_p).to(DEVICE)
    q6_gpu = probs5_to_outcomes6(p_t).half()
    eq_gpu = probs5_equity(p_t)
    del p_t, all_p

    stem_w_np = np.where(
        (all_reg20 <= 12) & (all_ex < 13),
        np.where(all_sf == 1, 2.8, np.where(all_sf == 2, 1.15, 1.30)),
        0.30,
    ).astype(np.float32)
    stem_w_gpu = torch.from_numpy(stem_w_np).to(DEVICE)
    head_w_gpu = torch.from_numpy(all_w).to(DEVICE)
    sf_gpu = torch.from_numpy(all_sf).to(DEVICE)
    ex_gpu = torch.from_numpy(all_ex).to(DEVICE)
    reg20_gpu = torch.from_numpy(all_reg20).to(DEVICE)

    # 1. Unified B=16, 2b head warm-start on frozen golden h0 (22 epochs, ~25s!)
    u_br = FunnelExpertBranch(sp, bottleneck=16, n_blocks=2).to(DEVICE)
    loss_fn = BackgammonLoss(eq_mse_weight=1.0, eq_l1_weight=0.25)
    opt = torch.optim.AdamW(u_br.parameters(), lr=3.2e-3, weight_decay=4e-5)
    n = len(h0_all)
    bs = 8192
    epochs_u = 22
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs_u * ((n + bs - 1) // bs), eta_min=8e-5
    )
    tw = time.perf_counter()
    for ep in range(1, epochs_u + 1):
        u_br.train()
        perm = torch.randperm(n, device=DEVICE)
        el = 0.0
        nb_i = 0
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            if len(idx) < 128:
                continue
            opt.zero_grad(set_to_none=True)
            logits = u_br.forward_from_h0(h0_all[idx].float())
            loss = loss_fn(logits, q6_gpu[idx].float(), eq_gpu[idx], stem_w_gpu[idx])
            loss.backward()
            opt.step()
            sched.step()
            el += float(loss.detach())
            nb_i += 1
        if ep in (1, 11, epochs_u):
            print(f"    [u_b16_warm] ep {ep:2d}/{epochs_u} | loss={el/max(1,nb_i):.4f} | {time.perf_counter()-tw:.1f}s", flush=True)
    u_br.eval()

    # 2. 20-head optimal-GPW specialization (32 epochs)
    m20 = DummyMultiContainer(u_br, n_heads=20)
    dt_ft = finetune_20_experts_v5(
        m20, h0_all, reg20_gpu, sf_gpu, ex_gpu, q6_gpu, eq_gpu, head_w_gpu,
        epochs=32, lr=1.0e-3, label="s12_v8b_s160_b16_2b",
    )

    out_hnfl = MODELS_OUT / "s12_v8b_s160_b16_2b.hnfl"
    with out_hnfl.open("wb") as f:
        f.write(struct.pack("<IIiiii", HN_MAGIC, 56, 160, 16, 2, 20))
        f.write(e_np.tobytes())
        f.write(wg_T.tobytes())
        f.write(b0_np.tobytes())
        for br in m20.experts:
            _write_funnel_branch(f, br, 16)

    kb = round(out_hnfl.stat().st_size / 1024.0, 1)
    money_entries = load_money_entries()
    ro = eval_rollout_benchmarks_hybrid(race_hnfl, out_hnfl)
    m1 = eval_money_janowski_quick(race_hnfl, out_hnfl, 160, "1ply", money_entries)
    m2 = eval_money_janowski_quick(race_hnfl, out_hnfl, 160, "2ply", money_entries)
    print(f"  => {out_hnfl.name} ({kb} KB, ft={dt_ft:.1f}s) | Rollouts={ro}", flush=True)
    print(f"     1-ply (Janowski): Total={m1['total_pr']:.3f} (Chk={m1['checker_pr']:.3f}, Cube={m1['cube_pr']:.3f}) | {m1['by_plan']}", flush=True)
    print(f"     2-ply (Janowski): Total={m2['total_pr']:.3f} (Chk={m2['checker_pr']:.3f}, Cube={m2['cube_pr']:.3f}) | 16T={m2['elapsed_16t_s']:.3f}s", flush=True)

    res = {"kb": kb, "rollouts": ro, "money_1ply_janowski": m1, "money_2ply_janowski": m2}
    (EXP_DIR / "artifacts" / "stage12_v8b_graft.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
