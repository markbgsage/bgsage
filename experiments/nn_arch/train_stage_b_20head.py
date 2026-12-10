#!/usr/bin/env python3
"""Stage B2: Fast 20-Head Canonical S11R3-Routed Specialist Fine-Tuning.

Loads the already-trained full-corpus stems directly from `cont_fast_1h_s128_b32_2b.hnfl`
and `cont_strong_1h_s160_b64_2b.hnfl`, freezes the shared stem, and specializes 20 tiny
L1-resident heads matching S11R3's exact 20 canonical contact regimes (`classify_regime20_batch`).

Inference speed on CPU is IDENTICAL to 1-head / 6-head (still 1 incremental stem update
per candidate!), while eliminating inter-regime and GNUbg-vs-Sage target dilution!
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

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
MODELS_OUT = EXP_DIR / "models"

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))

import nn_arch_micro
from models_torch import BackgammonLoss, logits6_to_probs5, probs5_equity, probs5_to_outcomes6
from rrnn_export import (
    FusedBNLinear,
    HN_MAGIC,
    SharedMultiHeadHybridFunnelNet,
    export_hnfl,
)
from run_stage_a_shootout import count_params, load_benchmark_with_meta, score_rollout_benchmark
from train_stage_b_full import DEVICE, boards_to_void26, build_forbidden_benchmark_void26, find_data_file

HEAD20_NAMES = [
    "00:race_race", "01:race_att", "02:race_prim", "03:race_anch",
    "04:att_race",  "05:att_att",  "06:att_prim",  "07:att_anch",
    "08:prim_race", "09:prim_att", "10:slow_hold", "11:anch_race",
    "12:anch_att",  "13:bg_deep",  "14:bg_middle", "15:bg_double",
    "16:bg_p3",     "17:contain",  "18:snake",     "19:massive",
]


def set_bn_identity(fbn: FusedBNLinear) -> None:
    fbn.pre_folded = True
    for p in fbn.bn.parameters():
        p.requires_grad = False
    nn.init.ones_(fbn.bn.weight)
    nn.init.zeros_(fbn.bn.bias)
    fbn.bn.running_mean.zero_()
    fbn.bn.running_var.fill_(1.0 - fbn.bn.eps)


def load_1h_hnfl_into_20head(hnfl_path: Path, n_heads: int = 20) -> SharedMultiHeadHybridFunnelNet:
    raw = hnfl_path.read_bytes()
    magic, ni, sp, bt, nb, nh = struct.unpack_from("<IIiiii", raw, 0)
    assert magic == HN_MAGIC and nh == 1, f"Expected 1-head HNFL, got magic={hex(magic)} nh={nh}"
    off = 24

    def read_f32(shape):
        nonlocal off
        cnt = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype=np.float32, count=cnt, offset=off).reshape(shape).copy()
        off += cnt * 4
        return torch.from_numpy(arr)

    e_t = read_f32((808, 2 * sp))
    wg_T = read_f32((ni, 2 * sp))
    b0_t = read_f32((2 * sp,))

    w_skip = read_f32((6, sp))
    b_comb = read_f32((6,))
    wd_T = read_f32((sp, bt))
    bd = read_f32((bt,))
    blk_tensors = []
    for _ in range(nb):
        b_wg_T = read_f32((bt, 2 * bt))
        b_bg = read_f32((2 * bt,))
        b_wp_T = read_f32((bt, bt))
        b_bp = read_f32((bt,))
        blk_tensors.append((b_wg_T, b_bg, b_wp_T, b_bp))
    w_out = read_f32((6, bt))
    assert off == len(raw), f"Leftover bytes: {off} vs {len(raw)}"

    m = SharedMultiHeadHybridFunnelNet(ni, sp, bt, nb, n_heads=n_heads)
    with torch.no_grad():
        m.embed.weight.copy_(e_t)
        m.glob_fc.weight.copy_(wg_T.T.contiguous())
        m.glob_fc.bias.copy_(b0_t)
        nn.init.ones_(m.stem_bn.weight)
        nn.init.zeros_(m.stem_bn.bias)
        m.stem_bn.running_mean.zero_()
        m.stem_bn.running_var.fill_(1.0 - m.stem_bn.eps)

        for exp in m.experts:
            set_bn_identity(exp.skip)
            exp.skip.fc.weight.copy_(w_skip)
            exp.skip.fc.bias.copy_(b_comb)

            set_bn_identity(exp.down)
            exp.down.fc.weight.copy_(wd_T.T.contiguous())
            exp.down.fc.bias.copy_(bd)

            for b_idx, blk in enumerate(exp.blocks):
                b_wg_T, b_bg, b_wp_T, b_bp = blk_tensors[b_idx]
                set_bn_identity(blk.gate)
                blk.gate.fc.weight.copy_(b_wg_T.T.contiguous())
                blk.gate.fc.bias.copy_(b_bg)
                blk.proj.weight.copy_(b_wp_T.T.contiguous())
                blk.proj.bias.copy_(b_bp)

            set_bn_identity(exp.head)
            exp.head.fc.weight.copy_(w_out)
            exp.head.fc.bias.zero_()

    # Freeze shared stem completely!
    for p in m.embed.parameters():
        p.requires_grad = False
    for p in m.glob_fc.parameters():
        p.requires_grad = False
    for p in m.stem_bn.parameters():
        p.requires_grad = False
    m.stem_bn.eval()
    return m


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261208)
    print("=== Stage B2: 20-Head Canonical S11R3-Routed Shared-Stem Specialization ===", flush=True)
    forbidden_v = build_forbidden_benchmark_void26()

    # Load contact sources tracking whether each row is a high-precision Sage 5,184-path rollout!
    ct_sources = [
        ("s11-att-race-rollout", "sage", 4.0),
        ("s11-att-race-cont-rollout", "sage", 4.0),
        ("s11-att-race-general-rollout", "sage", 2.0),
        ("s11-bg-deep-train-s11v2-rollout", "sage", 3.5),
        ("s11-bg-deep-exit-s11v2-rollout", "sage", 2.5),
        ("s11-bg-middle-train-s11v2-rollout", "sage", 3.5),
        ("s11-bg-middle-exit-s11v2-rollout", "sage", 2.5),
        ("s11-bg-double-train-s11v2-rollout", "sage", 3.5),
        ("s11-bg-double-exit-s11v2-rollout", "sage", 2.5),
        ("s11-bg-containment-s11v2-rollout", "sage", 3.5),
        ("s11-bg-containment-pile-s11v2-rollout", "sage", 3.5),
        ("s11-bg-containment-exit-s11v2-rollout", "sage", 2.5),
        ("s11-bg-containment-general-s11v2-rollout", "sage", 2.0),
        ("s11-bg-containment-snakeexit-rollout", "sage", 2.5),
        ("s11-bg-p3-exit-s11v2-rollout", "sage", 3.5),
        ("s11-bg-snake-broad-rollout", "sage", 4.0),
        ("s11-bg-snake-exit1-broad-rollout", "sage", 3.5),
        ("s11-bg-massive-s11v2-rollout", "sage", 3.5),
        ("s11-bg-massive-exit-s11v2-rollout", "sage", 2.5),
        ("s11-bg-massive-nbhd-s11v2-rollout", "sage", 1.8),
        ("player-backgame-train-rollout", "sage", 2.0),
        ("opponent-backgame-train-rollout", "sage", 2.0),
        ("pasko-gated-player-backgame-train-rollout", "sage", 2.0),
        ("pasko-gated-opponent-backgame-train-rollout", "sage", 2.0),
        ("pasko-gated-remainder-backgame-train-rollout", "sage", 1.8),
        ("contact-train-data", "gnubg", 1.0),
        ("crashed-train-data", "gnubg", 1.0),
        ("racing-train-data", "gnubg", 1.0),
        ("attacking-train-data", "gnubg", 1.0),
        ("priming-train-data", "gnubg", 1.0),
        ("anchoring-train-data", "gnubg", 1.0),
    ]

    b_list, p_list, w_list, sage_flag_list = [], [], [], []
    for fname, kind, weight in ct_sources:
        fp = find_data_file(fname)
        if fp is None:
            continue
        b, p = (nn_arch_micro.load_rollout_train_fast(str(fp)) if kind == "sage"
                else nn_arch_micro.load_gnubg_train_fast(str(fp)))
        reg20 = nn_arch_micro.classify_regime20_batch(b)
        mask = reg20 >= 0
        b, p = b[mask], p[mask]
        keep = ~np.isin(boards_to_void26(b), forbidden_v)
        b_c, p_c = b[keep], p[keep]
        b_list.append(b_c)
        p_list.append(p_c)
        w_list.append(np.full(len(b_c), weight, dtype=np.float32))
        sage_flag_list.append(np.full(len(b_c), 1 if kind == "sage" else 0, dtype=np.int8))

    all_b = np.concatenate(b_list, axis=0)
    all_p = np.concatenate(p_list, axis=0)
    all_w = np.concatenate(w_list, axis=0)
    all_sf = np.concatenate(sage_flag_list, axis=0)

    _, first_idx = np.unique(boards_to_void26(all_b), return_index=True)
    first_idx.sort()
    ct_b = np.ascontiguousarray(all_b[first_idx])
    ct_p = np.ascontiguousarray(all_p[first_idx])
    ct_w = np.ascontiguousarray(all_w[first_idx])
    ct_sf = np.ascontiguousarray(all_sf[first_idx])
    ct_reg20 = nn_arch_micro.classify_regime20_batch(ct_b)
    del all_b, all_p, all_w, all_sf

    print(f"Loaded {len(ct_b):,d} unique contact rows across 20 canonical regimes:", flush=True)
    for k in range(20):
        cnt = int((ct_reg20 == k).sum())
        scnt = int(((ct_reg20 == k) & (ct_sf == 1)).sum())
        print(f"  Head {HEAD20_NAMES[k]:15s}: {cnt:8,d} total ({scnt:7,d} Sage 5184-path)", flush=True)

    ct_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(ct_b)).to(DEVICE)
    ct_g32 = torch.from_numpy(nn_arch_micro.encode_contact32_batch(ct_b)).half().to(DEVICE)
    ct_p_t = torch.from_numpy(ct_p).to(DEVICE)
    ct_q6 = probs5_to_outcomes6(ct_p_t).half()
    ct_eq = probs5_equity(ct_p_t)
    ct_sw = torch.from_numpy(ct_w).to(DEVICE)
    ct_sf_gpu = torch.from_numpy(ct_sf).to(DEVICE)
    ct_reg20_gpu = torch.from_numpy(ct_reg20).to(DEVICE)
    del ct_p_t, ct_b, ct_p, ct_w

    ar_bm_b, ar_bm_p, ar_bm_meta = load_benchmark_with_meta("s11-att-race-benchmark")
    ar_bm_r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(ar_bm_b)).to(DEVICE)
    ar_bm_g32 = torch.from_numpy(nn_arch_micro.encode_contact32_batch(ar_bm_b)).to(DEVICE)
    ar_bm_reg20 = torch.from_numpy(nn_arch_micro.classify_regime20_batch(ar_bm_b)).long().clamp(min=0).to(DEVICE)

    loss_fn = BackgammonLoss(eq_mse_weight=0.5, eq_l1_weight=0.15)

    for src_name, dst_name in [
        ("cont_fast_1h_s128_b32_2b.hnfl", "cont_fast_20h_s128_b32_2b.hnfl"),
        ("cont_strong_1h_s160_b64_2b.hnfl", "cont_strong_20h_s160_b64_2b.hnfl"),
    ]:
        print(f"\n--- Specializing 20 Canonical Heads: {src_name} -> {dst_name} ---", flush=True)
        m20 = load_1h_hnfl_into_20head(MODELS_OUT / src_name, n_heads=20).to(DEVICE)
        m20.eval()
        with torch.no_grad():
            sc0 = score_rollout_benchmark(
                logits6_to_probs5(m20.forward_routed(ar_bm_r28, ar_bm_g32, ar_bm_reg20)).cpu().numpy(),
                ar_bm_b, ar_bm_p, ar_bm_meta,
            )
        print(f"  [Init Sanity] Pre-finetune 20k att_race ER = {sc0['er']:.2f}, DecLoss = {sc0['decision_loss_x1000']:.3f}", flush=True)

        # Precompute h0 once (stem is frozen!)
        with torch.no_grad():
            n = len(ct_r28)
            S = m20.stem_pairs
            h0_all = torch.empty((n, S), dtype=torch.float16, device=DEVICE)
            for s in range(0, n, 32768):
                e = min(n, s + 32768)
                acc = m20.embed(ct_r28[s:e].long()) + m20.glob_fc(ct_g32[s:e].float())
                u0, v0 = acc.chunk(2, dim=-1)
                h0_all[s:e] = (torch.relu(u0) * v0).half()

        t0 = time.perf_counter()
        for k in range(20):
            branch = m20.experts[k]
            in_reg = ct_reg20_gpu == k
            in_idx = torch.nonzero(in_reg, as_tuple=False).squeeze(1)
            out_idx_all = torch.nonzero(~in_reg, as_tuple=False).squeeze(1)

            # If this regime has >= 25k dedicated Sage 5,184-path rows (e.g. att_race, deep, middle,
            # double, containment, snake, massive), downweight noisy older GNUbg rows inside the regime
            # so Sage 5,184-path calibration dominates cleanly!
            n_sage_in = int((in_reg & (ct_sf_gpu == 1)).sum().item())
            in_weights = ct_sw[in_idx].clone()
            if n_sage_in >= 25000:
                is_sage_sub = ct_sf_gpu[in_idx] == 1
                in_weights = torch.where(is_sage_sub, in_weights * 8.0, in_weights * 0.25)
            else:
                in_weights = in_weights * 6.0

            n_ctx = min(len(out_idx_all), 60000)
            ctx_idx = out_idx_all[torch.randperm(len(out_idx_all), device=DEVICE)[:n_ctx]]
            sub_idx = torch.cat([in_idx, ctx_idx], dim=0)
            sub_w = torch.cat([in_weights, ct_sw[ctx_idx] * 0.15], dim=0)
            n_sub = len(sub_idx)

            epochs = 22
            bs = 2048 if n_sub < 200000 else 4096
            opt = torch.optim.AdamW(
                [p for p in branch.parameters() if p.requires_grad],
                lr=7e-4,
                weight_decay=3e-5,
            )
            steps = max(1, (n_sub + bs - 1) // bs)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps, eta_min=1.5e-5)

            for _ in range(epochs):
                branch.train()
                perm = torch.randperm(n_sub, device=DEVICE)
                for s in range(0, n_sub, bs):
                    ps = perm[s : s + bs]
                    if len(ps) < 32:
                        continue
                    ri = sub_idx[ps]
                    opt.zero_grad(set_to_none=True)
                    logits = branch.forward_from_h0(h0_all[ri].float())
                    loss = loss_fn(logits, ct_q6[ri].float(), ct_eq[ri], sub_w[ps])
                    loss.backward()
                    opt.step()
                    sched.step()
            branch.eval()

        dt = time.perf_counter() - t0
        del h0_all
        m20.eval()
        with torch.no_grad():
            p5 = logits6_to_probs5(m20.forward_routed(ar_bm_r28, ar_bm_g32, ar_bm_reg20)).cpu().numpy()
        sc = score_rollout_benchmark(p5, ar_bm_b, ar_bm_p, ar_bm_meta)
        out_p = export_hnfl(m20, MODELS_OUT / dst_name)
        print(
            f"  => Exported {out_p.name} ({out_p.stat().st_size / 1024:.1f} KB, {count_params(m20):,d} params) in {dt:.1f}s | "
            f"20k att_race ER = {sc['er']:.2f} (vs S11R3 21.77!), DecLoss = {sc['decision_loss_x1000']:.3f} (vs 3.811)",
            flush=True,
        )


if __name__ == "__main__":
    main()
