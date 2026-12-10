#!/usr/bin/env python3
"""Stage A3: Verify zero-leakage ResGated accuracy & test ultra-fast Fused-BN ResReGLU
across compact widths (D=64, 96, 128, 192) and Fast220 (Tesauro196 + FastO1_24) vs Ext244!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
DROPBOX_DATA = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage\data")

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))

import bgbot_cpp
import nn_arch_micro
from models_torch import (
    BackgammonLoss,
    DeepResGatedMLP,
    logits6_to_probs5,
    probs5_equity,
    probs5_to_outcomes6,
)
from run_stage_a_shootout import (
    DEVICE,
    clamp_probs_to_boards_np,
    count_params,
    equity_np,
    load_benchmark_with_meta,
    score_rollout_benchmark,
    split_holdout_mask,
    train_gpu_model,
)


class FusedBNLinear(nn.Module):
    """BatchNorm1d + Linear during training; fuses algebraically into a single Linear(W, b)
    at inference time (zero runtime BatchNorm instructions!). Supports optional INT8 weight QAT.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(in_dim)
        self.fc = nn.Linear(in_dim, out_dim)
        self.qat = False

    def fused_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale = self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps)
        w = self.fc.weight * scale.unsqueeze(0)
        b = self.fc.bias + self.fc.weight @ (self.bn.bias - self.bn.running_mean * scale)
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            h = self.bn(x)
            w = self.fc.weight
            if self.qat:
                w_max = w.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
                s = 127.0 / w_max
                wq = torch.clamp(torch.round(w * s), -127, 127) / s
                w = w + (wq - w).detach()
            return F.linear(h, w, self.fc.bias)
        else:
            w, b = self.fused_weight_bias()
            if self.qat:
                w_max = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
                s = 127.0 / w_max
                w = torch.clamp(torch.round(w * s), -127, 127) / s
            return F.linear(x, w, b)


class ResReGLUBlock(nn.Module):
    """CPU-friendly Residual ReGLU Block:
       u, v = FusedBNLinear(x)   (1 matrix multiply at inference!)
       g = clamp(ReLU(u), max=clip) * clamp(v, -clip, clip)
       out = x + Linear_proj(g)
    Zero exp(), zero div(), zero LayerNorm at inference!
    """

    def __init__(self, dim: int, hidden_mult: int = 1):
        super().__init__()
        inner = dim * hidden_mult
        self.gate = FusedBNLinear(dim, 2 * inner)
        self.proj = nn.Linear(inner, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.qat = False

    def set_qat(self, enabled: bool = True) -> None:
        self.qat = enabled
        self.gate.qat = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.gate(x).chunk(2, dim=-1)
        # ReGLU: zero exp/div, pure _mm256_max_ps + _mm256_mul_ps in AVX2!
        h = F.relu(u) * v
        w = self.proj.weight
        if self.qat:
            # Clamp h gently for int8 activation range if QAT enabled
            h = torch.clamp(h, -8.0, 8.0)
            w_max = w.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
            s = 127.0 / w_max
            wq = torch.clamp(torch.round(w * s), -127, 127) / s
            w = w + (wq - w).detach()
        return x + F.linear(h, w, self.proj.bias)


class CompactResReGLUNet(nn.Module):
    """Compact CPU-first Residual ReGLU network:
       stem: Linear(n_inputs -> dim)  (supports incremental delta updates on CPU!)
       blocks: n_blocks x ResReGLUBlock(dim) (fuses BN into weights -> pure FMA + max + mul!)
       head: FusedBNLinear(dim -> 6)
    """

    def __init__(self, n_inputs: int, dim: int = 128, n_blocks: int = 2):
        super().__init__()
        self.n_inputs = n_inputs
        self.dim = dim
        self.stem = nn.Linear(n_inputs, dim)
        self.blocks = nn.ModuleList([ResReGLUBlock(dim) for _ in range(n_blocks)])
        self.head = FusedBNLinear(dim, 6)
        self.qat = False

    def set_qat(self, enabled: bool = True) -> None:
        self.qat = enabled
        for b in self.blocks:
            b.set_qat(enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Note: stem has NO non-linearity before residual stream, or ReLU?
        # Keeping stem linear + first block FusedBN->ReGLU means stem is a pure linear projection
        # into the residual highway, OR F.relu(stem(x))! Let's use F.relu(stem(x)) -> max(0, x) in 1 instruction!
        h = F.relu(self.stem(x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def flip_boards_np(b: np.ndarray) -> np.ndarray:
    out = np.zeros_like(b)
    out[:, 0] = b[:, 25]
    out[:, 25] = b[:, 0]
    out[:, 1:25] = -b[:, 24:0:-1]
    return out


def main():
    print("=== Stage A3: Zero-Leakage Verification & Compact Fused ResReGLU Ablation ===", flush=True)
    bm_b, bm_p, bm_meta = load_benchmark_with_meta("s11-att-race-benchmark")
    bm_flip = flip_boards_np(bm_b)
    bm_both_orientations = {bm_b[i].tobytes() for i in range(len(bm_b))} | {
        bm_flip[i].tobytes() for i in range(len(bm_flip))
    }

    b1, p1 = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-att-race-rollout"))
    b2, p2 = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-att-race-cont-rollout"))
    fam_b = np.concatenate([b1, b2], axis=0)
    fam_p = np.concatenate([p1, p2], axis=0)

    overlap_fam = sum(1 for i in range(len(fam_b)) if fam_b[i].tobytes() in bm_both_orientations)
    print(f"Verified Sage family (140k) overlap with 20k benchmark (both orientations): {overlap_fam} rows!", flush=True)

    # Strict both-orientation deduplication on GNUbg context rows too
    b3, p3 = nn_arch_micro.load_rollout_train_fast(str(BGSAGE_ROOT / "data" / "s11-att-race-general-rollout"))
    bg_c, pg_c = nn_arch_micro.load_gnubg_train_fast(str(DROPBOX_DATA / "contact-train-data"))
    bg_cr, pg_cr = nn_arch_micro.load_gnubg_train_fast(str(DROPBOX_DATA / "crashed-train-data"))
    rng = np.random.default_rng(42)
    idx_c = rng.choice(len(bg_c), size=180000, replace=False)
    idx_cr = rng.choice(len(bg_cr), size=70000, replace=False)

    def dedup_both(b_arr, p_arr):
        keep = [i for i in range(len(b_arr)) if b_arr[i].tobytes() not in bm_both_orientations]
        return b_arr[keep], p_arr[keep]

    b3_clean, p3_clean = dedup_both(b3, p3)
    bg_clean, pg_clean = dedup_both(
        np.concatenate([bg_c[idx_c], bg_cr[idx_cr]], axis=0),
        np.concatenate([pg_c[idx_c], pg_cr[idx_cr]], axis=0),
    )

    val_mask = split_holdout_mask(fam_b)
    b_val, p_val = fam_b[val_mask], fam_p[val_mask]
    fam_b_tr, fam_p_tr = fam_b[~val_mask], fam_p[~val_mask]

    # 1) First test ONLY on the 126k Sage family rows (zero GNUbg rows!) to compare 100% apples-to-apples with S11R3!
    ext_fam_tr = torch.from_numpy(nn_arch_micro.encode_legacy_batch(fam_b_tr, 244)).to(DEVICE)
    ext_va = torch.from_numpy(nn_arch_micro.encode_legacy_batch(b_val, 244)).to(DEVICE)
    ext_bm = torch.from_numpy(nn_arch_micro.encode_legacy_batch(bm_b, 244)).to(DEVICE)

    p_fam_t = torch.from_numpy(fam_p_tr).to(DEVICE)
    q6_fam = probs5_to_outcomes6(p_fam_t)
    eq_fam = probs5_equity(p_fam_t)

    torch.manual_seed(20261208)
    m_pure_sage, val_er_ps, dt_ps = train_gpu_model(
        DeepResGatedMLP(244, dim=256, n_blocks=2),
        lambda m, idx: m(ext_fam_tr[idx]),
        len(fam_b_tr), q6_fam, eq_fam, None,
        lambda m: m(ext_va), b_val, p_val,
        epochs=80, batch_size=2048, lr=2.5e-3,
    )
    m_pure_sage.eval()
    with torch.no_grad():
        p5_ps = logits6_to_probs5(m_pure_sage(ext_bm)).cpu().numpy()
    res_ps = score_rollout_benchmark(p5_ps, bm_b, bm_p, bm_meta)
    print(
        f"  [PURE SAGE 126k ONLY: ResGated_256d] ValER={val_er_ps:5.2f} | "
        f"Test ER={res_ps['er']:5.2f} | DecLoss={res_ps['decision_loss_x1000']:5.3f} | "
        f"Wrong={res_ps['wrong_pct']:5.2f}% ({dt_ps:.1f}s)  [vs S11R3: ER=21.77, DecLoss=3.811]",
        flush=True,
    )

    # 2) Now prepare full clean training tensors (both Ext244 AND Fast220 = Tesauro196 + FastO1_24!)
    b_train = np.concatenate([fam_b_tr, b3_clean, bg_clean], axis=0)
    p_train = np.concatenate([fam_p_tr, p3_clean, pg_clean], axis=0)
    w_train = np.concatenate([
        np.full(len(fam_b_tr), 3.0, dtype=np.float32),
        np.full(len(b3_clean), 0.75, dtype=np.float32),
        np.full(len(bg_clean), 0.35, dtype=np.float32),
    ])

    ext_tr = torch.from_numpy(nn_arch_micro.encode_legacy_batch(b_train, 244)).to(DEVICE)

    def build_fast220(b_arr):
        t196 = nn_arch_micro.encode_legacy_batch(b_arr, 196)
        fo24 = nn_arch_micro.encode_fast_o1_batch(b_arr)
        return np.concatenate([t196, fo24], axis=1)

    f220_tr = torch.from_numpy(build_fast220(b_train)).to(DEVICE)
    f220_va = torch.from_numpy(build_fast220(b_val)).to(DEVICE)
    f220_bm = torch.from_numpy(build_fast220(bm_b)).to(DEVICE)

    p_tr_t = torch.from_numpy(p_train).to(DEVICE)
    q6_tr = probs5_to_outcomes6(p_tr_t)
    eq_tr = probs5_equity(p_tr_t)
    sw_tr = torch.from_numpy(w_train).to(DEVICE)

    configs = [
        # Fast220 (~110ns encoding — 4.3x faster encoding than Ext244!) + Fused ResReGLU
        ("Fast220_ResReGLU_96d_2b",  CompactResReGLUNet(220, dim=96,  n_blocks=2), f220_tr, f220_va, f220_bm, 70, 0),
        ("Fast220_ResReGLU_128d_2b", CompactResReGLUNet(220, dim=128, n_blocks=2), f220_tr, f220_va, f220_bm, 70, 0),
        ("Fast220_ResReGLU_128d_QAT",CompactResReGLUNet(220, dim=128, n_blocks=2), f220_tr, f220_va, f220_bm, 60, 15),
        ("Fast220_ResReGLU_192d_2b", CompactResReGLUNet(220, dim=192, n_blocks=2), f220_tr, f220_va, f220_bm, 70, 0),
        # Ext244 + Compact Fused ResReGLU across widths (64, 96, 128, 192)
        ("Ext244_ResReGLU_64d_2b",   CompactResReGLUNet(244, dim=64,  n_blocks=2), ext_tr,  ext_va,  ext_bm,  70, 0),
        ("Ext244_ResReGLU_96d_2b",   CompactResReGLUNet(244, dim=96,  n_blocks=2), ext_tr,  ext_va,  ext_bm,  70, 0),
        ("Ext244_ResReGLU_128d_1b",  CompactResReGLUNet(244, dim=128, n_blocks=1), ext_tr,  ext_va,  ext_bm,  70, 0),
        ("Ext244_ResReGLU_128d_2b",  CompactResReGLUNet(244, dim=128, n_blocks=2), ext_tr,  ext_va,  ext_bm,  70, 0),
        ("Ext244_ResReGLU_128d_QAT", CompactResReGLUNet(244, dim=128, n_blocks=2), ext_tr,  ext_va,  ext_bm,  60, 15),
        ("Ext244_ResReGLU_192d_2b",  CompactResReGLUNet(244, dim=192, n_blocks=2), ext_tr,  ext_va,  ext_bm,  70, 0),
    ]

    results = {"PureSage126k_ResGated_256d": res_ps}
    print("\n--- Compact Fused-BN ResReGLU Sweep (Zero runtime BN/exp/div!) ---", flush=True)
    for name, mod, x_tr, x_va, x_bm, ep, q_ep in configs:
        torch.manual_seed(20261208)
        mod, val_er, dt = train_gpu_model(
            mod,
            lambda m, idx, xt=x_tr: m(xt[idx]),
            len(b_train), q6_tr, eq_tr, sw_tr,
            lambda m, xv=x_va: m(xv),
            b_val, p_val,
            epochs=ep, qat_epochs=q_ep, batch_size=2048, lr=3e-3,
        )
        mod.eval()
        with torch.no_grad():
            bm_p5 = logits6_to_probs5(mod(x_bm)).cpu().numpy()
        m_res = score_rollout_benchmark(bm_p5, bm_b, bm_p, bm_meta)
        n_par = count_params(mod)
        print(
            f"  [{name:26s}] Params={n_par:7,d} | ValER={val_er:5.2f} | "
            f"Test ER={m_res['er']:5.2f} | DecLoss={m_res['decision_loss_x1000']:5.3f} | "
            f"Wrong={m_res['wrong_pct']:5.2f}% | GPU {dt:4.1f}s",
            flush=True,
        )
        results[name] = {"params": n_par, "val_er": round(val_er, 2), "train_s": round(dt, 1), **m_res}

    out_path = EXP_DIR / "artifacts" / "stage_a3_reglu.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage A3 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
