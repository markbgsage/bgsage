#!/usr/bin/env python3
"""Verify Round 2 C++ hooks, CONTACT44 symmetry/parity, fast regime routers, and native promoted Race_Fast."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent.parent
sys.path.insert(0, str(EXP / "build"))
sys.path.insert(0, str(ROOT / "build"))
sys.path.insert(0, str(ROOT / "python"))

import bgbot_cpp
import nn_arch_micro
from bgsage.analyzer import BgBotAnalyzer
from bgsage.weights import WeightConfig
from models_torch import logits6_to_probs5
from rrnn_export import HybridNNUEFunnelNet, export_hnfl
from run_stage_a3_reglu import flip_boards_np


def main() -> None:
    # 1. Standard stage11r3 parity check
    az = BgBotAnalyzer()
    from bgsage import STARTING_BOARD
    eq31 = az.checker_play(STARTING_BOARD, 3, 1).moves[0].equity
    print(f"[1] Standard S11R3 3-1 opening equity: {eq31:.5f} (expected 0.25402)", flush=True)
    assert abs(eq31 - 0.25402) < 1e-4

    # 2. Fast regime router 100% parity check + CONTACT44 mirror symmetry check
    ddir = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage\data")
    b1, _ = nn_arch_micro.load_rollout_train_fast(str(ddir / "s11-bg-snake-broad-rollout"))
    b2, _ = nn_arch_micro.load_rollout_train_fast(str(ddir / "s11-bg-containment-s11v2-rollout"))
    b3, _ = nn_arch_micro.load_rollout_train_fast(str(ddir / "s11-bg-deep-benchmark-s11v2-rollout"))
    b_all = np.concatenate([b1[:30000], b2[:30000], b3], axis=0)
    mism = nn_arch_micro.verify_fast_regime_routers(b_all)
    print(f"[2] Fast regime6 & regime20 router mismatches on {len(b_all):,d} boards: {mism}", flush=True)
    assert mism == 0

    g44 = nn_arch_micro.encode_contact44_batch(b3[:2000])
    g44_flip = nn_arch_micro.encode_contact44_batch(flip_boards_np(b3[:2000]))
    for pair_k in range(32, 44, 2):
        diff_po = float(np.max(np.abs(g44[:, pair_k] - g44_flip[:, pair_k + 1])))
        diff_op = float(np.max(np.abs(g44[:, pair_k + 1] - g44_flip[:, pair_k])))
        assert max(diff_po, diff_op) < 1e-6, f"Symmetry mismatch at {pair_k}: {diff_po}, {diff_op}"
    print("[3] CONTACT44_GLOBALS mirror symmetry verified (< 1e-6 max diff across all 12 new O(1) features)!", flush=True)

    # 3. PyTorch vs C++ AVX2 parity on 44-global HybridNNUEFunnelNet
    torch.manual_seed(42)
    m44 = HybridNNUEFunnelNet(n_globals=44, stem_pairs=96, bottleneck=32, n_blocks=1).eval()
    with tempfile.TemporaryDirectory() as td:
        p44 = Path(td) / "test44.hnfl"
        export_hnfl(m44, p44)
        r28 = torch.from_numpy(nn_arch_micro.encode_raw28_batch(b3[:500])).long()
        g44_t = torch.from_numpy(g44[:500]).float()
        with torch.no_grad():
            py_p = logits6_to_probs5(m44(r28, g44_t)).numpy()
        eng = nn_arch_micro.NativeResReGLUEngine(
            str(EXP / "models" / "race_fast_s96_b32_1b.hnfl"), str(p44), "", False, 1
        )
        cpp_p = eng.evaluate_boards_batch(b3[:500], False)
        max_d = float(np.max(np.abs(py_p[:, 0] - cpp_p[:, 0])))
        print(f"[4] PyTorch vs C++ AVX2 (CONTACT44 + exp256_ps) max W prob diff: {max_d:.2e}", flush=True)
        assert max_d < 5e-6

    # 4. Native BackgameAwarePairStrategy + promoted Race_Fast (.hnfl slot 0) on purerace.bm!
    resolved = WeightConfig.from_model("stage11r3")
    w_paths, h_sizes = list(resolved.weight_paths_list), list(resolved.hidden_sizes_list)
    w_paths_promoted = [str(EXP / "models" / "race_fast_s96_b32_1b.hnfl")] + list(w_paths[1:])
    def find_bm(name: str) -> str:
        p1 = ROOT / "data" / name
        return str(p1 if p1.exists() else (ddir / name))

    bm_pr = nn_arch_micro.load_bm_fast(find_bm("purerace.bm"), 1)
    bm_pr_sub10 = nn_arch_micro.load_bm_fast(find_bm("purerace.bm"), 10)

    r_base = nn_arch_micro.score_bm_phased(bm_pr, list(w_paths), list(h_sizes), 16, 1)
    r_prom = nn_arch_micro.score_bm_phased(bm_pr, w_paths_promoted, list(h_sizes), 16, 1)
    t_base = min(nn_arch_micro.score_bm_phased(bm_pr, list(w_paths), list(h_sizes), 16, 1)["elapsed_s"] for _ in range(3))
    t_prom = min(nn_arch_micro.score_bm_phased(bm_pr, w_paths_promoted, list(h_sizes), 16, 1)["elapsed_s"] for _ in range(3))

    r2_base = nn_arch_micro.score_bm_phased(bm_pr_sub10, list(w_paths), list(h_sizes), 16, 2)
    r2_prom = nn_arch_micro.score_bm_phased(bm_pr_sub10, w_paths_promoted, list(h_sizes), 16, 2)
    print(
        f"[5] purerace.bm 1-ply (111k, 16T): S11R3 ER={r_base['er']:.2f} ({t_base:.4f}s) "
        f"vs S11R3+Promoted_Race_Fast ER={r_prom['er']:.2f} ({t_prom:.4f}s)",
        flush=True,
    )
    print(
        f"[6] purerace.bm 2-ply (11.1k, 16T): S11R3 ER={r2_base['er']:.2f} ({r2_base['elapsed_s']:.3f}s) "
        f"vs S11R3+Promoted_Race_Fast ER={r2_prom['er']:.2f} ({r2_prom['elapsed_s']:.3f}s)",
        flush=True,
    )

    # 5. Quick 2-ply contact.bm sub10 speed check on EXISTING Round 1 Sweet_6H & Strong_6H (before vs after Step 1 hook!)
    bm_ct_sub10 = nn_arch_micro.load_bm_fast(find_bm("contact.bm"), 10)
    r2_ct_s11 = nn_arch_micro.score_bm_phased(bm_ct_sub10, list(w_paths), list(h_sizes), 16, 2)
    eng_sweet = nn_arch_micro.NativeResReGLUEngine(
        str(EXP / "models" / "race_fast_s96_b32_1b.hnfl"),
        str(EXP / "models" / "cont_sweet_6h_s160_b32_2b.hnfl"),
        "",
        False,
        0,
    )
    eng_strong = nn_arch_micro.NativeResReGLUEngine(
        str(EXP / "models" / "race_acc_s128_b32_1b.hnfl"),
        str(EXP / "models" / "cont_strong_6h_s160_b64_2b.hnfl"),
        "",
        False,
        0,
    )
    r2_ct_sweet = eng_sweet.score_bm(bm_ct_sub10, 16, 2)
    r2_ct_strong = eng_strong.score_bm(bm_ct_sub10, 16, 2)
    print(
        f"[7] contact.bm 2-ply (10.7k, 16T): S11R3 ER={r2_ct_s11['er']:.2f} ({r2_ct_s11['elapsed_s']:.3f}s) | "
        f"Sweet_6H_R1 ER={r2_ct_sweet['er']:.2f} ({r2_ct_sweet['elapsed_s']:.3f}s, was 1.883s!) | "
        f"Strong_6H_R1 ER={r2_ct_strong['er']:.2f} ({r2_ct_strong['elapsed_s']:.3f}s, was 4.442s!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
