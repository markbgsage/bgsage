#!/usr/bin/env python3
"""Stage A5: Verify HybridNNUEFunnelNet (808-table + O(1) globals + folded StemBN)
and StemBN-stabilized FunnelGatedResNet on 20k PureRace + 20k Contact att_race + real C++ CPU speed!
"""

from __future__ import annotations

import json
import sys
import tempfile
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

import nn_arch_micro
from bgsage.weights import PRODUCTION_MODEL, WeightConfig
from models_torch import logits6_to_probs5, probs5_equity, probs5_to_outcomes6
from rrnn_export import (
    FunnelGatedResNet,
    HybridNNUEFunnelNet,
    ResReGLUBlock,
    SharedMultiHeadHybridFunnelNet,
    export_fgnn,
    export_hnfl,
    export_rrnn,
)
from run_baseline import sample_decisions
from run_stage_a3_reglu import flip_boards_np
from run_stage_a_shootout import (
    DEVICE,
    clamp_probs_to_boards_np,
    count_params,
    load_benchmark_with_meta,
    score_rollout_benchmark,
    split_holdout_mask,
    train_gpu_model,
)


def verify_hybrid_parity() -> None:
    b_ar, _ = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-att-race-rollout"))
    b_pr, _ = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-purerace-rollout"))
    b_s = np.concatenate([b_ar[:200], b_pr[:200]], axis=0)
    raw28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(b_s)).long()
    g6 = torch.from_numpy(nn_arch_micro.encode_race6_batch(b_s))
    g32 = torch.from_numpy(nn_arch_micro.encode_contact32_batch(b_s))
    reg = nn_arch_micro.classify_regime6_batch(b_s)
    cm = reg >= 0
    rm = ~cm

    torch.manual_seed(77)
    mr = HybridNNUEFunnelNet(n_globals=6, stem_pairs=64, bottleneck=16, n_blocks=1)
    mc = SharedMultiHeadHybridFunnelNet.from_unified(
        HybridNNUEFunnelNet(n_globals=32, stem_pairs=128, bottleneck=48, n_blocks=2), n_heads=6
    )
    for m in (mr, mc):
        for p in m.modules():
            if isinstance(p, ResReGLUBlock):
                nn.init.normal_(p.proj.weight, std=0.10)
    mr.train()
    _ = mr(raw28, g6)
    mr.eval()
    mc.train()
    _ = mc.forward_routed(raw28[cm], g32[cm], torch.from_numpy(reg[cm]).long())
    mc.eval()

    with torch.no_grad():
        py_p = np.zeros((len(b_s), 5), dtype=np.float32)
        py_p[rm] = logits6_to_probs5(mr(raw28[rm], g6[rm])).numpy()
        py_p[cm] = logits6_to_probs5(
            mc.forward_routed(raw28[cm], g32[cm], torch.from_numpy(reg[cm]).long())
        ).numpy()
        py_p = clamp_probs_to_boards_np(py_p, b_s)

    with tempfile.TemporaryDirectory() as td:
        rp = export_hnfl(mr, Path(td) / "r.hnfl")
        cp = export_hnfl(mc, Path(td) / "c.hnfl")
        eng = nn_arch_micro.NativeResReGLUEngine(str(rp), str(cp), "", False, True)
        cpp_p = eng.evaluate_boards_batch(b_s, False)
        diff = float(np.max(np.abs(cpp_p - py_p)))
        print(f"  [Parity Check] HybridNNUE-Funnel 6H C++ AVX2 vs PyTorch max |diff| = {diff:.2e}", flush=True)
        assert diff < 1e-5, f"Hybrid parity mismatch: {diff}"


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    print("=== Stage A5: HybridNNUE-Funnel (808-Table + Globals + StemBN) Shootout ===", flush=True)
    verify_hybrid_parity()

    w_s11 = WeightConfig.from_model(PRODUCTION_MODEL)
    s11_paths = list(w_s11.weight_paths_list)
    s11_hiddens = list(w_s11.hidden_sizes_list)
    c_boards, c_dice, r_boards, r_dice = sample_decisions()
    bm_contact = nn_arch_micro.load_bm_fast(str(DROPBOX_DATA / "contact.bm"), 1)
    bm_purerace = nn_arch_micro.load_bm_fast(str(DROPBOX_DATA / "purerace.bm"), 1)

    s11_cbm = nn_arch_micro.score_bm_phased(bm_contact, s11_paths, s11_hiddens, 16)
    s11_rbm = nn_arch_micro.score_bm_phased(bm_purerace, s11_paths, s11_hiddens, 16)
    print(
        f"  [S11R3 Ref] contact.bm 16T={s11_cbm['elapsed_s']:.4f}s (ER={s11_cbm['er']:.2f}) | "
        f"purerace.bm 16T={s11_rbm['elapsed_s']:.4f}s (ER={s11_rbm['er']:.2f})",
        flush=True,
    )

    # ---------------- 1. Pure-Race HybridNNUE-Funnel ----------------
    print("\n--- Part 1: Pure-Race HybridNNUE-Funnel (250k Sage -> 20k s11-purerace-benchmark) ---", flush=True)
    pr_bm_b, pr_bm_p, pr_bm_meta = load_benchmark_with_meta("s11-purerace-benchmark")
    pr_b, pr_p = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-purerace-rollout"))
    pr_bm_set = {pr_bm_b[i].tobytes() for i in range(len(pr_bm_b))} | {
        flip_boards_np(pr_bm_b)[i].tobytes() for i in range(len(pr_bm_b))
    }
    keep_pr = [i for i in range(len(pr_b)) if pr_b[i].tobytes() not in pr_bm_set]
    pr_b, pr_p = pr_b[keep_pr], pr_p[keep_pr]

    pr_val_mask = split_holdout_mask(pr_b)
    pr_b_tr, pr_p_tr = pr_b[~pr_val_mask], pr_p[~pr_val_mask]
    pr_b_va, pr_p_va = pr_b[pr_val_mask], pr_p[pr_val_mask]

    pr_r28_tr = torch.from_numpy(nn_arch_micro.encode_raw28_batch(pr_b_tr)).to(DEVICE)
    pr_r28_va = torch.from_numpy(nn_arch_micro.encode_raw28_batch(pr_b_va)).to(DEVICE)
    pr_r28_bm = torch.from_numpy(nn_arch_micro.encode_raw28_batch(pr_bm_b)).to(DEVICE)

    pr_g6_tr = torch.from_numpy(nn_arch_micro.encode_race6_batch(pr_b_tr)).to(DEVICE)
    pr_g6_va = torch.from_numpy(nn_arch_micro.encode_race6_batch(pr_b_va)).to(DEVICE)
    pr_g6_bm = torch.from_numpy(nn_arch_micro.encode_race6_batch(pr_bm_b)).to(DEVICE)

    pr_q6 = probs5_to_outcomes6(torch.from_numpy(pr_p_tr).to(DEVICE))
    pr_eq = probs5_equity(torch.from_numpy(pr_p_tr).to(DEVICE))

    results = {"purerace": {}, "contact": {}}
    best_race_mod = None
    for name, mod in [
        ("PR_Hybrid_S64_B16_1b", HybridNNUEFunnelNet(n_globals=6, stem_pairs=64, bottleneck=16, n_blocks=1)),
        ("PR_Hybrid_S96_B24_1b", HybridNNUEFunnelNet(n_globals=6, stem_pairs=96, bottleneck=24, n_blocks=1)),
    ]:
        torch.manual_seed(20261208)
        mod, val_er, dt = train_gpu_model(
            mod, lambda m, idx: m(pr_r28_tr[idx], pr_g6_tr[idx]),
            len(pr_b_tr), pr_q6, pr_eq, None,
            lambda m: m(pr_r28_va, pr_g6_va), pr_b_va, pr_p_va,
            epochs=55, batch_size=2048, lr=3.5e-3,
        )
        mod.eval()
        with torch.no_grad():
            p5 = logits6_to_probs5(mod(pr_r28_bm, pr_g6_bm)).cpu().numpy()
        sc = score_rollout_benchmark(p5, pr_bm_b, pr_bm_p, pr_bm_meta)
        with tempfile.TemporaryDirectory() as td:
            rp = export_hnfl(mod, Path(td) / "race.hnfl")
            eng = nn_arch_micro.NativeResReGLUEngine(str(rp), str(rp), "", False, True)
            pm = eng.profile_micro(c_boards[:100], c_dice[:100], r_boards, r_dice, 15)
            rbm = eng.score_bm(bm_purerace, 16, 1)
        print(
            f"  [{name:22s}] Params={count_params(mod):7,d} | 20k ER={sc['er']:5.2f} (vs 9.11!) | "
            f"DecLoss={sc['decision_loss_x1000']:.3f} (vs 0.816) | purerace.bm ER={rbm['er']:.2f} "
            f"16T={rbm['elapsed_s']:.4f}s (vs {s11_rbm['elapsed_s']:.4f}s) | race_sib={pm['race_sibling_per_cand_ns']:.1f}ns",
            flush=True,
        )
        results["purerace"][name] = {**sc, "purerace_bm_er": round(rbm["er"], 3), "purerace_bm_16t_s": round(rbm["elapsed_s"], 4)}
        if best_race_mod is None:
            best_race_mod = mod

    del pr_r28_tr, pr_r28_va, pr_r28_bm, pr_g6_tr, pr_g6_va, pr_g6_bm, pr_q6, pr_eq
    torch.cuda.empty_cache()

    # ---------------- 2. Contact HybridNNUE-Funnel vs Fast228+StemBN ----------------
    print("\n--- Part 2: Contact HybridNNUE-Funnel & StemBN Funnel (20k s11-att-race-benchmark) ---", flush=True)
    bm_b, bm_p, bm_meta = load_benchmark_with_meta("s11-att-race-benchmark")
    bm_both = {bm_b[i].tobytes() for i in range(len(bm_b))} | {
        flip_boards_np(bm_b)[i].tobytes() for i in range(len(bm_b))
    }

    b1, p1 = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-att-race-rollout"))
    b2, p2 = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-att-race-cont-rollout"))
    fam_b = np.concatenate([b1, b2], axis=0)
    fam_p = np.concatenate([p1, p2], axis=0)

    b3, p3 = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-att-race-general-rollout"))
    bg_c, pg_c = nn_arch_micro.load_gnubg_train_fast(str(DROPBOX_DATA / "contact-train-data"))
    bg_cr, pg_cr = nn_arch_micro.load_gnubg_train_fast(str(DROPBOX_DATA / "crashed-train-data"))
    rng = np.random.default_rng(42)
    idx_c = rng.choice(len(bg_c), size=180000, replace=False)
    idx_cr = rng.choice(len(bg_cr), size=70000, replace=False)

    def dedup(ba, pa):
        keep = [i for i in range(len(ba)) if ba[i].tobytes() not in bm_both]
        return ba[keep], pa[keep]

    b3_c, p3_c = dedup(b3, p3)
    bg_clean, pg_clean = dedup(
        np.concatenate([bg_c[idx_c], bg_cr[idx_cr]], axis=0),
        np.concatenate([pg_c[idx_c], pg_cr[idx_cr]], axis=0),
    )

    val_mask = split_holdout_mask(fam_b)
    b_val, p_val = fam_b[val_mask], fam_p[val_mask]
    fam_b_tr, fam_p_tr = fam_b[~val_mask], fam_p[~val_mask]

    b_train = np.concatenate([fam_b_tr, b3_c, bg_clean], axis=0)
    p_train = np.concatenate([fam_p_tr, p3_c, pg_clean], axis=0)
    w_train = np.concatenate([
        np.full(len(fam_b_tr), 3.0, dtype=np.float32),
        np.full(len(b3_c), 0.75, dtype=np.float32),
        np.full(len(bg_clean), 0.35, dtype=np.float32),
    ])

    r28_tr = torch.from_numpy(nn_arch_micro.encode_raw28_batch(b_train)).to(DEVICE)
    r28_va = torch.from_numpy(nn_arch_micro.encode_raw28_batch(b_val)).to(DEVICE)
    r28_bm = torch.from_numpy(nn_arch_micro.encode_raw28_batch(bm_b)).to(DEVICE)

    g32_tr = torch.from_numpy(nn_arch_micro.encode_contact32_batch(b_train)).to(DEVICE)
    g32_va = torch.from_numpy(nn_arch_micro.encode_contact32_batch(b_val)).to(DEVICE)
    g32_bm = torch.from_numpy(nn_arch_micro.encode_contact32_batch(bm_b)).to(DEVICE)

    f228_tr = torch.from_numpy(nn_arch_micro.encode_fast228_batch(b_train)).to(DEVICE)
    f228_va = torch.from_numpy(nn_arch_micro.encode_fast228_batch(b_val)).to(DEVICE)
    f228_bm = torch.from_numpy(nn_arch_micro.encode_fast228_batch(bm_b)).to(DEVICE)

    q6_tr = probs5_to_outcomes6(torch.from_numpy(p_train).to(DEVICE))
    eq_tr = probs5_equity(torch.from_numpy(p_train).to(DEVICE))
    sw_tr = torch.from_numpy(w_train).to(DEVICE)

    ct_jobs = [
        ("CT_Hybrid_S96_B32_2b",  HybridNNUEFunnelNet(32, 96,  32, 2), True),
        ("CT_Hybrid_S128_B32_2b", HybridNNUEFunnelNet(32, 128, 32, 2), True),
        ("CT_Hybrid_S128_B48_2b", HybridNNUEFunnelNet(32, 128, 48, 2), True),
        ("CT_Fast228_StemBN_S96_B32_2b",  FunnelGatedResNet(228, 96,  32, 2), False),
        ("CT_Fast228_StemBN_S128_B48_2b", FunnelGatedResNet(228, 128, 48, 2), False),
    ]

    for name, mod, is_hyb in ct_jobs:
        torch.manual_seed(20261208)
        if is_hyb:
            mod, val_er, dt = train_gpu_model(
                mod, lambda m, idx: m(r28_tr[idx], g32_tr[idx]),
                len(b_train), q6_tr, eq_tr, sw_tr,
                lambda m: m(r28_va, g32_va), b_val, p_val,
                epochs=70, batch_size=2048, lr=3e-3,
            )
            mod.eval()
            with torch.no_grad():
                p5 = logits6_to_probs5(mod(r28_bm, g32_bm)).cpu().numpy()
        else:
            mod, val_er, dt = train_gpu_model(
                mod, lambda m, idx: m(f228_tr[idx]),
                len(b_train), q6_tr, eq_tr, sw_tr,
                lambda m: m(f228_va), b_val, p_val,
                epochs=70, batch_size=2048, lr=3e-3,
            )
            mod.eval()
            with torch.no_grad():
                p5 = logits6_to_probs5(mod(f228_bm)).cpu().numpy()

        sc = score_rollout_benchmark(p5, bm_b, bm_p, bm_meta)
        with tempfile.TemporaryDirectory() as td:
            rp = export_hnfl(best_race_mod, Path(td) / "race.hnfl")
            cp = export_rrnn(mod, Path(td) / "cont.bin")
            eng_fp = nn_arch_micro.NativeResReGLUEngine(str(rp), str(cp), "", False, True)
            cbm_fp = eng_fp.score_bm(bm_contact, 16, 1)
            pm_fp = eng_fp.profile_micro(c_boards, c_dice, r_boards[:100], r_dice[:100], 15)

            eng_i8 = nn_arch_micro.NativeResReGLUEngine(str(rp), str(cp), "", True, True)
            cbm_i8 = eng_i8.score_bm(bm_contact, 16, 1)
            cpp_bm_i8 = eng_i8.evaluate_boards_batch(bm_b, False)
            sc_i8 = score_rollout_benchmark(cpp_bm_i8, bm_b, bm_p, bm_meta)

        sp_fp = s11_cbm["elapsed_s"] / max(cbm_fp["elapsed_s"], 1e-6)
        sp_i8 = s11_cbm["elapsed_s"] / max(cbm_i8["elapsed_s"], 1e-6)
        print(
            f"  [{name:29s}] 20k ER={sc['er']:5.2f} (INT8={sc_i8['er']:5.2f} vs 21.77!) | "
            f"DecLoss={sc['decision_loss_x1000']:.3f} | "
            f"contact.bm FP32={cbm_fp['elapsed_s']:.4f}s ({sp_fp:.2f}x) INT8={cbm_i8['elapsed_s']:.4f}s ({sp_i8:.2f}x) | "
            f"sib={pm_fp['contact_sibling_per_cand_ns']:.0f}ns",
            flush=True,
        )
        results["contact"][name] = {
            "params": count_params(mod),
            "er_fp32": sc["er"],
            "er_int8": sc_i8["er"],
            "decloss_fp32": sc["decision_loss_x1000"],
            "contact_bm_fp32_s": round(cbm_fp["elapsed_s"], 4),
            "contact_bm_int8_s": round(cbm_i8["elapsed_s"], 4),
            "speedup_fp32": round(sp_fp, 2),
            "speedup_int8": round(sp_i8, 2),
        }

    out_path = EXP_DIR / "artifacts" / "stage_a5_hybrid.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage A5 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
