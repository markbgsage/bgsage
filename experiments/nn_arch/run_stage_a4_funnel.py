#!/usr/bin/env python3
"""Stage A4: Verify FunnelGatedResNet accuracy & real C++ AVX2 CPU wall-clock speed
on both Held-Out PureRace (20k) + purerace.bm (111k) AND Held-Out Contact att_race (20k) + contact.bm (107k),
strictly zero-leakage (both orientations deduplicated), directly vs S11R3!
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
DROPBOX_DATA = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage\data")

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))

import nn_arch_micro
from bgsage.weights import PRODUCTION_MODEL, WeightConfig
from models_torch import logits6_to_probs5, probs5_equity, probs5_to_outcomes6
from rrnn_export import CompactResReGLUNet, FunnelGatedResNet, export_fgnn, export_rrnn
from run_baseline import sample_decisions
from run_stage_a3_reglu import flip_boards_np
from run_stage_a_shootout import (
    DEVICE,
    count_params,
    load_benchmark_with_meta,
    score_rollout_benchmark,
    split_holdout_mask,
    train_gpu_model,
)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    print("=== Stage A4: FunnelGatedResNet Accuracy + Real C++ CPU Speed Shootout ===", flush=True)

    w_s11 = WeightConfig.from_model(PRODUCTION_MODEL)
    s11_paths = list(w_s11.weight_paths_list)
    s11_hiddens = list(w_s11.hidden_sizes_list)
    c_boards, c_dice, r_boards, r_dice = sample_decisions()
    bm_contact = nn_arch_micro.load_bm_fast(str(DROPBOX_DATA / "contact.bm"), 1)
    bm_purerace = nn_arch_micro.load_bm_fast(str(DROPBOX_DATA / "purerace.bm"), 1)

    # Measure S11R3 reference speed right in this session
    s11_m = nn_arch_micro.profile_s11_components(s11_paths, s11_hiddens, c_boards, c_dice, r_boards, r_dice, 15)
    s11_cbm = nn_arch_micro.score_bm_phased(bm_contact, s11_paths, s11_hiddens, 16)
    s11_rbm = nn_arch_micro.score_bm_phased(bm_purerace, s11_paths, s11_hiddens, 16)
    print(
        f"  [S11R3 Baseline] cont_sib={s11_m['s11_contact_sibling_per_cand_ns']:.1f}ns | "
        f"race_sib={s11_m['s11_race_sibling_per_cand_ns']:.1f}ns | "
        f"contact.bm(16T)={s11_cbm['elapsed_s']:.4f}s (ER={s11_cbm['er']:.2f}) | "
        f"purerace.bm(16T)={s11_rbm['elapsed_s']:.4f}s (ER={s11_rbm['er']:.2f})",
        flush=True,
    )

    # ---------------- 1. Pure-Race Shootout (Tesauro196 vs Fast228 Funnel) ----------------
    print("\n--- Part 1: Pure-Race Funnel Shootout (250k Sage -> 20k s11-purerace-benchmark) ---", flush=True)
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

    pr_196_tr = torch.from_numpy(nn_arch_micro.encode_legacy_batch(pr_b_tr, 196)).to(DEVICE)
    pr_196_va = torch.from_numpy(nn_arch_micro.encode_legacy_batch(pr_b_va, 196)).to(DEVICE)
    pr_196_bm = torch.from_numpy(nn_arch_micro.encode_legacy_batch(pr_bm_b, 196)).to(DEVICE)

    pr_228_tr = torch.from_numpy(nn_arch_micro.encode_fast228_batch(pr_b_tr)).to(DEVICE)
    pr_228_va = torch.from_numpy(nn_arch_micro.encode_fast228_batch(pr_b_va)).to(DEVICE)
    pr_228_bm = torch.from_numpy(nn_arch_micro.encode_fast228_batch(pr_bm_b)).to(DEVICE)

    pr_q6 = probs5_to_outcomes6(torch.from_numpy(pr_p_tr).to(DEVICE))
    pr_eq = probs5_equity(torch.from_numpy(pr_p_tr).to(DEVICE))

    pr_configs = [
        ("PR_Tes196_Funnel_S48_B16_1b", FunnelGatedResNet(196, stem_pairs=48, bottleneck=16, n_blocks=1), pr_196_tr, pr_196_va, pr_196_bm),
        ("PR_Tes196_Funnel_S64_B16_1b", FunnelGatedResNet(196, stem_pairs=64, bottleneck=16, n_blocks=1), pr_196_tr, pr_196_va, pr_196_bm),
        ("PR_Tes196_Funnel_S64_B32_1b", FunnelGatedResNet(196, stem_pairs=64, bottleneck=32, n_blocks=1), pr_196_tr, pr_196_va, pr_196_bm),
        ("PR_Fast228_Funnel_S64_B16_1b", FunnelGatedResNet(228, stem_pairs=64, bottleneck=16, n_blocks=1), pr_228_tr, pr_228_va, pr_228_bm),
    ]

    results = {"s11r3_ref": {
        "cont_sib_ns": round(s11_m["s11_contact_sibling_per_cand_ns"], 1),
        "race_sib_ns": round(s11_m["s11_race_sibling_per_cand_ns"], 1),
        "contact_bm_16t_s": round(s11_cbm["elapsed_s"], 4),
        "purerace_bm_16t_s": round(s11_rbm["elapsed_s"], 4),
    }, "purerace": {}, "contact": {}}

    best_race_model = None
    for name, mod, xtr, xva, xbm in pr_configs:
        torch.manual_seed(20261208)
        mod, val_er, dt = train_gpu_model(
            mod, lambda m, idx, xt=xtr: m(xt[idx]),
            len(pr_b_tr), pr_q6, pr_eq, None,
            lambda m, xv=xva: m(xv), pr_b_va, pr_p_va,
            epochs=55, batch_size=2048, lr=3.5e-3,
        )
        mod.eval()
        with torch.no_grad():
            p5 = logits6_to_probs5(mod(xbm)).cpu().numpy()
        sc = score_rollout_benchmark(p5, pr_bm_b, pr_bm_p, pr_bm_meta)
        with tempfile.TemporaryDirectory() as td:
            rp = export_fgnn(mod, Path(td) / "race.fgnn")
            eng = nn_arch_micro.NativeResReGLUEngine(str(rp), str(rp), "", False, True)
            pm = eng.profile_micro(c_boards[:200], c_dice[:200], r_boards, r_dice, 15)
            rbm = eng.score_bm(bm_purerace, 16, 1)
        print(
            f"  [{name:29s}] Params={count_params(mod):6,d} | 20k ER={sc['er']:5.2f} (vs 9.11) | "
            f"DecLoss={sc['decision_loss_x1000']:.3f} | purerace.bm ER={rbm['er']:.2f} "
            f"16T={rbm['elapsed_s']:.4f}s (vs {s11_rbm['elapsed_s']:.4f}s) | race_sib={pm['race_sibling_per_cand_ns']:.1f}ns",
            flush=True,
        )
        results["purerace"][name] = {
            "params": count_params(mod),
            "rollout20k_er": sc["er"],
            "rollout20k_decloss": sc["decision_loss_x1000"],
            "purerace_bm_er": round(rbm["er"], 3),
            "purerace_bm_16t_s": round(rbm["elapsed_s"], 4),
            "race_sib_ns": round(pm["race_sibling_per_cand_ns"], 1),
        }
        if name == "PR_Tes196_Funnel_S64_B16_1b":
            best_race_model = mod

    del pr_196_tr, pr_196_va, pr_196_bm, pr_228_tr, pr_228_va, pr_228_bm, pr_q6, pr_eq
    torch.cuda.empty_cache()

    # ---------------- 2. Contact Fast228 Funnel Shootout (Zero-Leakage att_race) ----------------
    print("\n--- Part 2: Contact Fast228 Funnel Shootout (20k s11-att-race-benchmark + C++ Speed) ---", flush=True)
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

    f228_tr = torch.from_numpy(nn_arch_micro.encode_fast228_batch(b_train)).to(DEVICE)
    f228_va = torch.from_numpy(nn_arch_micro.encode_fast228_batch(b_val)).to(DEVICE)
    f228_bm = torch.from_numpy(nn_arch_micro.encode_fast228_batch(bm_b)).to(DEVICE)
    q6_tr = probs5_to_outcomes6(torch.from_numpy(p_train).to(DEVICE))
    eq_tr = probs5_equity(torch.from_numpy(p_train).to(DEVICE))
    sw_tr = torch.from_numpy(w_train).to(DEVICE)

    ct_configs = [
        ("Fast228_Funnel_S64_B32_1b",  FunnelGatedResNet(228, stem_pairs=64,  bottleneck=32, n_blocks=1)),
        ("Fast228_Funnel_S96_B32_2b",  FunnelGatedResNet(228, stem_pairs=96,  bottleneck=32, n_blocks=2)),
        ("Fast228_Funnel_S128_B32_2b", FunnelGatedResNet(228, stem_pairs=128, bottleneck=32, n_blocks=2)),
        ("Fast228_Funnel_S128_B48_2b", FunnelGatedResNet(228, stem_pairs=128, bottleneck=48, n_blocks=2)),
        ("Fast228_Funnel_S160_B48_2b", FunnelGatedResNet(228, stem_pairs=160, bottleneck=48, n_blocks=2)),
        ("Fast228_ResReGLU_64d_2b",    CompactResReGLUNet(228, dim=64, n_blocks=2)),
        ("Fast228_ResReGLU_96d_2b",    CompactResReGLUNet(228, dim=96, n_blocks=2)),
    ]

    for name, mod in ct_configs:
        torch.manual_seed(20261208)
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
            rp = export_fgnn(best_race_model, Path(td) / "race.fgnn")
            cp = export_rrnn(mod, Path(td) / "cont.bin")
            eng = nn_arch_micro.NativeResReGLUEngine(str(rp), str(cp), "", False, True)
            pm = eng.profile_micro(c_boards, c_dice, r_boards[:200], r_dice[:200], 15)
            cbm = eng.score_bm(bm_contact, 16, 1)
        speedup = s11_cbm["elapsed_s"] / max(cbm["elapsed_s"], 1e-6)
        print(
            f"  [{name:27s}] Params={count_params(mod):6,d} | 20k ER={sc['er']:5.2f} (vs 21.77) | "
            f"DecLoss={sc['decision_loss_x1000']:.3f} (vs 3.811) | "
            f"contact.bm 16T={cbm['elapsed_s']:.4f}s ({speedup:.2f}x vs S11R3!) | "
            f"cont_sib={pm['contact_sibling_per_cand_ns']:.1f}ns",
            flush=True,
        )
        results["contact"][name] = {
            "params": count_params(mod),
            "rollout20k_er": sc["er"],
            "rollout20k_decloss": sc["decision_loss_x1000"],
            "wrong_pct": sc["wrong_pct"],
            "contact_bm_16t_s": round(cbm["elapsed_s"], 4),
            "speedup_vs_s11r3": round(speedup, 2),
            "cont_sib_ns": round(pm["contact_sibling_per_cand_ns"], 1),
        }

    out_path = EXP_DIR / "artifacts" / "stage_a4_funnel.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage A4 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
