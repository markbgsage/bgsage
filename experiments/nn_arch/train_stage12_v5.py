#!/usr/bin/env python3
"""Stage 12 v5 Maximal-1P-Accuracy Training (`EXT56`, `S=256`, 20 Warm-Started Canonical Heads):

Builds directly on the proven v3 unified-warm-start -> 20-head specialization recipe while
maximizing 1-ply PR accuracy within the production multi-ply speed budget (`<= stage11r3` wall-clock):
  1. `S = 256` Wide Shared Incremental NNUE + `EXT56` Stem (`512` pre-activations, +60% wider than `S=160`).
  2. Off-Policy Sibling Candidate Exploration (~1.0M real legal `possible_moves` candidate boards
     from 55,000 contact/crashed rolls, strictly zero-leakage filtered via `forbidden_v`), teaching
     the 1-ply evaluator explicit equity penalties for tempting blunder candidates without needing
     a 2-ply opponent response tree!
  3. Orthogonal Variance-Reduced Ensemble Targets:
     - 1.33M Sage 5,184-path 3P/2P rollout rows (`sf == 1`): 100% pure rollout ground truth.
     - 1.43M GNUbg 0-ply rollout rows (`sf == 0`): `0.30 * GNUbg + 0.50 * S11R3 + 0.20 * Strong_v2_6H`.
     - ~1.0M Sibling candidate exploration rows (`sf == 2`): `0.65 * S11R3 + 0.35 * Strong_v2_6H`.
  4. Unified Stem+Branch Warm-Start (`46` epochs across all ~3.7M boards) -> `from_unified(20)`
     -> 20-Head Optimal-GPW Specialization (`26` epochs with 480k resampled ordinary-contact context).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
MODELS_OUT = EXP_DIR / "models"

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))
sys.path.insert(0, str(BGSAGE_ROOT / "scripts"))

import bgbot_cpp as native
import nn_arch_micro
from benchmark_money import SageBot
from bgsage.weights import WeightConfig, WeightConfigPair
from evaluate_full_suite import load_money_entries, score_money_in_memory
from models_torch import BackgammonLoss, probs5_equity, probs5_to_outcomes6
from rrnn_export import (
    HybridNNUEFunnelNet,
    SharedMultiHeadHybridFunnelNet,
    export_hnfl,
)
from run_stage_a_shootout import (
    clamp_probs_to_boards_np,
    equity_np,
    load_benchmark_with_meta,
    score_rollout_benchmark,
)
from train_stage_b_full import (
    DEVICE,
    boards_to_void26,
    build_forbidden_benchmark_void26,
    find_data_file,
)
from train_stage_b_v2 import compute_all_h0, load_deduped_contact_corpus_v2

# Optimal per-pair GPW values from CLAUDE.md (Stage 7/8 empirical scan, lines 1647-1662)
OPTIMAL_PAIR_GPW = [
    7.0, 10.0, 5.0, 7.0,
    8.5,  7.0, 5.0, 10.0,
    7.0,  7.0, 5.0, 7.0, 7.0,
]


def generate_zero_leakage_sibling_candidates(
    forbidden_v: np.ndarray,
    n_contact_rolls: int = 42000,
    n_crashed_rolls: int = 13000,
    seed: int = 20261212,
) -> np.ndarray:
    """Generate ~1.05M legal off-policy sibling candidate moves (`possible_moves`) from
    contact + crashed pre-roll positions, strictly excluding any board in `forbidden_v`.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cands: list[list[int]] = []

    for fname, n_sample in [
        ("contact-train-data", n_contact_rolls),
        ("crashed-train-data", n_crashed_rolls),
    ]:
        fp = find_data_file(fname)
        assert fp is not None, f"Missing {fname}"
        b, _ = nn_arch_micro.load_gnubg_train_fast(str(fp))
        take = min(n_sample, len(b))
        idx = rng.choice(len(b), size=take, replace=False)
        sub = b[idx]
        # Flip post-move board -> pre-roll board for legal dice roll move generation
        fl = np.empty_like(sub)
        fl[:, 0] = sub[:, 25]
        fl[:, 25] = sub[:, 0]
        fl[:, 1:25] = -sub[:, 24:0:-1]
        d1 = rng.integers(1, 7, size=take)
        d2 = rng.integers(1, 7, size=take)
        for i in range(take):
            ms = native.possible_moves(fl[i].tolist(), int(d1[i]), int(d2[i]))
            if len(ms) >= 2:
                cands.extend(ms)

    arr = np.array(cands, dtype=np.int8)
    reg6 = nn_arch_micro.classify_regime6_batch(arr)
    arr = arr[reg6 >= 0]
    keep = ~np.isin(boards_to_void26(arr), forbidden_v)
    arr = np.ascontiguousarray(arr[keep])
    print(
        f"  Generated {len(arr):,d} zero-leakage off-policy candidate sibling moves in {time.perf_counter() - t0:.2f}s!",
        flush=True,
    )
    return arr


def train_unified_warmstart(
    model: HybridNNUEFunnelNet,
    r28_gpu: torch.Tensor,
    g56_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    sw_gpu: torch.Tensor,
    epochs: int = 46,
    batch_size: int = 8192,
    lr: float = 2.8e-3,
    label: str = "",
) -> float:
    t0 = time.perf_counter()
    model = model.to(DEVICE)
    n = len(r28_gpu)
    loss_fn = BackgammonLoss(eq_mse_weight=1.0, eq_l1_weight=0.25)
    embed_params, other_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed" in pname or "bn" in pname or "bias" in pname:
            embed_params.append(p)
        else:
            other_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "weight_decay": 5e-5},
            {"params": embed_params, "weight_decay": 1e-6},
        ],
        lr=lr,
    )
    steps = (n + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * steps, eta_min=lr * 0.02
    )

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        ep_loss = 0.0
        nb = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 128:
                continue
            opt.zero_grad(set_to_none=True)
            logits = model(r28_gpu[idx], g56_gpu[idx].float())
            loss = loss_fn(logits, q6_gpu[idx].float(), eq_gpu[idx], sw_gpu[idx])
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += float(loss.detach())
            nb += 1
        if ep == 1 or ep % 15 == 0 or ep == epochs:
            print(
                f"    [{label}_stem] epoch {ep:2d}/{epochs} | loss={ep_loss / max(1, nb):.4f} | "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    model.eval()
    return time.perf_counter() - t0


def finetune_20_experts_v5(
    multi_model: SharedMultiHeadHybridFunnelNet,
    h0_gpu: torch.Tensor,
    reg20_gpu: torch.Tensor,
    sf_gpu: torch.Tensor,
    ex_gpu: torch.Tensor,
    q6_gpu: torch.Tensor,
    eq_gpu: torch.Tensor,
    sw_gpu: torch.Tensor,
    epochs: int = 26,
    lr: float = 9.0e-4,
    label: str = "",
) -> float:
    """Warm-started 20-head specialization on frozen `S=256` `h0` using CLAUDE.md's
    optimal per-pair GPW table and 480k resampled clean ordinary-contact context rows.
    """
    t0 = time.perf_counter()
    multi_model = multi_model.to(DEVICE)
    loss_fn = BackgammonLoss(eq_mse_weight=1.10, eq_l1_weight=0.25)
    is_ord_pool = (reg20_gpu <= 12) & (ex_gpu < 13)

    for k in range(20):
        branch = multi_model.experts[k]
        in_reg = (reg20_gpu == k) | (ex_gpu == k)
        in_idx = torch.nonzero(in_reg, as_tuple=False).squeeze(1)

        if k <= 12:
            out_pool = torch.nonzero(is_ord_pool & (~in_reg), as_tuple=False).squeeze(1)
            gpw = OPTIMAL_PAIR_GPW[k]
            n_sage_in = int((in_reg & (sf_gpu == 1)).sum().item())
            base_w = sw_gpu[in_idx]
            if n_sage_in >= 25000:
                is_sage = sf_gpu[in_idx] == 1
                in_w = torch.where(is_sage, base_w * 9.0, base_w * 2.0)
            else:
                in_w = base_w * gpw
            n_ctx = min(len(out_pool), 480000)
            ctx_scale = 1.0
        else:
            out_pool = torch.nonzero(~in_reg, as_tuple=False).squeeze(1)
            is_sage = sf_gpu[in_idx] == 1
            in_w = torch.where(is_sage, sw_gpu[in_idx] * 8.5, sw_gpu[in_idx] * 0.6)
            n_ctx = min(len(out_pool), 130000)
            ctx_scale = 0.25

        n_sub_est = len(in_idx) + n_ctx
        bs = 2048 if n_sub_est < 240000 else 4096
        opt = torch.optim.AdamW(branch.parameters(), lr=lr, weight_decay=4e-5)
        steps = max(1, (n_sub_est + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs * steps, eta_min=lr * 0.03
        )

        sub_idx = None
        sub_w = None
        for ep in range(epochs):
            if ep % 9 == 0:
                ctx_idx = out_pool[torch.randperm(len(out_pool), device=DEVICE)[:n_ctx]]
                sub_idx = torch.cat([in_idx, ctx_idx], dim=0)
                sub_w = torch.cat([in_w, sw_gpu[ctx_idx] * ctx_scale], dim=0)
            assert sub_idx is not None and sub_w is not None
            n_sub = len(sub_idx)
            branch.train()
            perm = torch.randperm(n_sub, device=DEVICE)
            for s in range(0, n_sub, bs):
                ps = perm[s : s + bs]
                if len(ps) < 32:
                    continue
                ri = sub_idx[ps]
                opt.zero_grad(set_to_none=True)
                logits = branch.forward_from_h0(h0_gpu[ri].float())
                loss = loss_fn(logits, q6_gpu[ri].float(), eq_gpu[ri], sub_w[ps])
                loss.backward()
                opt.step()
                sched.step()
        branch.eval()

    multi_model.eval()
    dt = time.perf_counter() - t0
    print(f"    [{label}] All 20 canonical specialist heads fine-tuned in {dt:.1f}s!", flush=True)
    return dt


def eval_rollout_benchmarks_hybrid(race_hnfl: Path, cont_hnfl: Path) -> dict[str, float]:
    out = {}
    for key, fname, has_meta in [
        ("att_race", "s11-att-race-benchmark", True),
        ("bg_deep", "s11-bg-deep-benchmark-s11v2-rollout", False),
        ("bg_middle", "s11-bg-middle-benchmark-s11v2-rollout", False),
        ("bg_double", "s11-bg-double-benchmark-s11v2-rollout", False),
        ("pasko_bg", "pasko-benchmark-rollout", False),
    ]:
        if has_meta:
            b, p, meta = load_benchmark_with_meta(fname)
            pred = nn_arch_micro.eval_hybrid_probs_batch(b, str(race_hnfl), str(cont_hnfl))
            out[key] = round(score_rollout_benchmark(pred, b, p, meta)["er"], 2)
        else:
            fp = find_data_file(fname)
            b, p = nn_arch_micro.load_rollout_train_fast(str(fp))
            pred = nn_arch_micro.eval_hybrid_probs_batch(b, str(race_hnfl), str(cont_hnfl))
            clamped = clamp_probs_to_boards_np(pred, b)
            out[key] = round(float(np.abs(equity_np(clamped) - equity_np(p)).mean() * 1000.0), 2)
    return out


def eval_money_janowski_quick(
    race_hnfl: Path, cont_hnfl: Path, sp: int, eval_level: str, money_entries: list
) -> dict:
    w = WeightConfigPair(
        paths=[str(race_hnfl), str(cont_hnfl)],
        hiddens=[64, sp],
        strategy_type="hybrid_funnel",
    )
    bot = SageBot(eval_level=eval_level, weights=w, parallel_threads=1)
    bot._analyzer = type(bot._analyzer)(
        weights=w, eval_level=eval_level, cubeful=True, parallel_threads=1, cube_vig="janowski"
    )
    warm = 200 if eval_level == "1ply" else 32
    _ = score_money_in_memory(bot, money_entries[:warm], n_threads=16)
    m, dt = score_money_in_memory(bot, money_entries, n_threads=16)
    return {
        "total_pr": round(m["total_pr"], 3),
        "checker_pr": round(m["checker_pr"], 3),
        "cube_pr": round(m["cube_pr"], 3),
        "blunders": m["blunders"]["total"],
        "elapsed_16t_s": round(dt, 3),
        "by_plan": {k: round(v["pr"], 2) for k, v in m["by_game_plan"].items()},
    }


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(20261212)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)

    race_hnfl = BGSAGE_ROOT / "models" / "sl_s12_purerace.hnfl"
    strong_v2_hnfl = MODELS_OUT / "cont_v2_strong_6h_s160_b64_2b.hnfl"
    assert race_hnfl.exists(), f"Missing {race_hnfl}"
    assert strong_v2_hnfl.exists(), f"Missing {strong_v2_hnfl}"

    print("=== Stage 12 v5: S=256 EXT56 + Off-Policy Sibling Candidates + 20 Warm-Started Heads ===", flush=True)
    forbidden_v = build_forbidden_benchmark_void26()
    ct_b, ct_p, ct_w, ct_sf, ct_ex, _, ct_reg20 = load_deduped_contact_corpus_v2(forbidden_v)

    # 1. Variance-reduced 3-teacher ensemble on non-Sage GNUbg 0-ply rollout rows (sf == 0);
    #    all 1.33M Sage 5,184-path rollout rows (sf == 1) retain 100% pure rollout ground truth!
    t0 = time.perf_counter()
    w_s11r3 = WeightConfig.from_model("stage11r3")
    gnubg_idx = np.flatnonzero(ct_sf == 0)
    gb_sub = np.ascontiguousarray(ct_b[gnubg_idx])
    print(f"  Denoising {len(gnubg_idx):,d} GNUbg 0-ply rows with S11R3 + Strong_v2_6H orthogonal ensemble...", flush=True)
    p_s11_gb = nn_arch_micro.eval_phased_probs_batch(
        gb_sub, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
    )
    p_sv2_gb = nn_arch_micro.eval_hybrid_probs_batch(gb_sub, str(race_hnfl), str(strong_v2_hnfl))
    p_sv2_gb = clamp_probs_to_boards_np(p_sv2_gb, gb_sub)
    ct_p_clean = ct_p.copy()
    ct_p_clean[gnubg_idx] = (
        0.30 * ct_p[gnubg_idx] + 0.50 * p_s11_gb + 0.20 * p_sv2_gb
    ).astype(np.float32)
    del gb_sub, p_s11_gb, p_sv2_gb

    # 2. Generate ~1M off-policy legal sibling candidate moves (`possible_moves`) & dedup after corpus!
    #    IMPORTANT: `.copy()` before `np.sort` because `boards_to_void26` returns a zero-copy view of `ct_b`!
    ct_b0_check = ct_b[0].copy()
    sib_b_raw = generate_zero_leakage_sibling_candidates(forbidden_v)
    existing_v = np.sort(boards_to_void26(ct_b).copy())
    sib_v = boards_to_void26(sib_b_raw).copy()
    _, sib_uniq_idx = np.unique(sib_v, return_index=True)
    sib_uniq_idx.sort()
    sib_b_uniq = np.ascontiguousarray(sib_b_raw[sib_uniq_idx])
    is_new = ~np.isin(boards_to_void26(sib_b_uniq).copy(), existing_v)
    sib_b = np.ascontiguousarray(sib_b_uniq[is_new])
    assert np.array_equal(ct_b[0], ct_b0_check), "ct_b was unexpectedly mutated!"
    del sib_b_raw, sib_b_uniq, existing_v, sib_v

    print(f"  Labeling {len(sib_b):,d} new off-policy sibling candidate boards with S11R3 + Strong_v2_6H...", flush=True)
    p_s11_sib = nn_arch_micro.eval_phased_probs_batch(
        sib_b, list(w_s11r3.weight_paths_list), list(w_s11r3.hidden_sizes_list)
    )
    p_sv2_sib = clamp_probs_to_boards_np(
        nn_arch_micro.eval_hybrid_probs_batch(sib_b, str(race_hnfl), str(strong_v2_hnfl)), sib_b
    )
    sib_p = (0.65 * p_s11_sib + 0.35 * p_sv2_sib).astype(np.float32)
    sib_reg20 = nn_arch_micro.classify_regime20_batch(sib_b)
    sib_w = np.full(len(sib_b), 0.90, dtype=np.float32)
    sib_sf = np.full(len(sib_b), 2, dtype=np.int8)
    sib_ex = np.full(len(sib_b), -1, dtype=np.int8)
    del p_s11_sib, p_sv2_sib

    all_b = np.ascontiguousarray(np.concatenate([ct_b, sib_b], axis=0))
    all_p = np.ascontiguousarray(np.concatenate([ct_p_clean, sib_p], axis=0))
    all_w = np.ascontiguousarray(np.concatenate([ct_w, sib_w], axis=0))
    all_sf = np.ascontiguousarray(np.concatenate([ct_sf, sib_sf], axis=0))
    all_ex = np.ascontiguousarray(np.concatenate([ct_ex, sib_ex], axis=0))
    all_reg20 = np.ascontiguousarray(np.concatenate([ct_reg20, sib_reg20], axis=0))
    del ct_b, ct_p, ct_p_clean, sib_b, sib_p

    print(f"  Encoding RAW28 + EXT56 on {len(all_b):,d} total zero-leakage positions in 16-thread C++...", flush=True)
    r28_np = nn_arch_micro.encode_raw28_batch(all_b)
    ext56_np = nn_arch_micro.encode_ext56_batch(all_b)
    print(f"  Corpus assembly, ensemble labeling & EXT56 encoding finished in {time.perf_counter() - t0:.2f}s!", flush=True)

    r28_gpu = torch.from_numpy(r28_np).to(DEVICE)
    g56_gpu = torch.from_numpy(ext56_np).half().to(DEVICE)
    p_t = torch.from_numpy(all_p).to(DEVICE)
    q6_gpu = probs5_to_outcomes6(p_t).half()
    eq_gpu = probs5_equity(p_t)
    del p_t, r28_np, ext56_np, all_p

    # Balanced stem weights: ordinary contact (corpus + sibling exploration + Sage att_race) gets ~85% of stem gradient
    stem_w_np = np.where(
        (all_reg20 <= 12) & (all_ex < 13),
        np.where(all_sf == 1, 2.8, np.where(all_sf == 2, 1.05, 1.30)),
        0.30,
    ).astype(np.float32)
    stem_w_gpu = torch.from_numpy(stem_w_np).to(DEVICE)
    head_w_gpu = torch.from_numpy(all_w).to(DEVICE)
    sf_gpu = torch.from_numpy(all_sf).to(DEVICE)
    ex_gpu = torch.from_numpy(all_ex).to(DEVICE)
    reg20_gpu = torch.from_numpy(all_reg20).to(DEVICE)

    specs = [
        # (tag, stem_pairs, bottleneck, n_blocks)
        ("s12_v5_s256_b32_2b", 256, 32, 2),
        ("s12_v5_s256_b48_2b", 256, 48, 2),
    ]

    money_entries = load_money_entries()
    results = {"candidates": {}}

    for tag, sp, bt, nb in specs:
        print(f"\n--- Training {tag} (EXT56, S={sp}, B={bt}, blocks={nb}, 20 warm-started canonical heads) ---", flush=True)
        torch.manual_seed(20261212)
        u_mod = HybridNNUEFunnelNet(n_globals=56, stem_pairs=sp, bottleneck=bt, n_blocks=nb)
        dt_stem = train_unified_warmstart(
            u_mod, r28_gpu, g56_gpu, q6_gpu, eq_gpu, stem_w_gpu,
            epochs=46, batch_size=8192, lr=2.8e-3, label=tag,
        )
        h0_all = compute_all_h0(u_mod, r28_gpu, g56_gpu)
        m20 = SharedMultiHeadHybridFunnelNet.from_unified(u_mod, n_heads=20)
        dt_ft = finetune_20_experts_v5(
            m20, h0_all, reg20_gpu, sf_gpu, ex_gpu, q6_gpu, eq_gpu, head_w_gpu,
            epochs=26, lr=9.0e-4, label=tag,
        )
        del h0_all, u_mod
        torch.cuda.empty_cache()

        out_hnfl = export_hnfl(m20, MODELS_OUT / f"{tag}.hnfl")
        kb = round(out_hnfl.stat().st_size / 1024.0, 1)
        ro = eval_rollout_benchmarks_hybrid(race_hnfl, out_hnfl)
        m1 = eval_money_janowski_quick(race_hnfl, out_hnfl, sp, "1ply", money_entries)
        m2 = eval_money_janowski_quick(race_hnfl, out_hnfl, sp, "2ply", money_entries)

        print(f"  => {out_hnfl.name} ({kb} KB, train={dt_stem + dt_ft:.1f}s) | Rollouts={ro}", flush=True)
        print(
            f"     1-ply (Janowski): Total={m1['total_pr']:.3f} (Chk={m1['checker_pr']:.3f}, Cube={m1['cube_pr']:.3f}) "
            f"| 16T={m1['elapsed_16t_s']:.3f}s | {m1['by_plan']}",
            flush=True,
        )
        print(
            f"     2-ply (Janowski): Total={m2['total_pr']:.3f} (Chk={m2['checker_pr']:.3f}, Cube={m2['cube_pr']:.3f}) "
            f"| 16T={m2['elapsed_16t_s']:.3f}s | {m2['by_plan']}",
            flush=True,
        )

        results["candidates"][tag] = {
            "kb": kb,
            "train_s": round(dt_stem + dt_ft, 1),
            "rollouts": ro,
            "money_1ply_janowski": m1,
            "money_2ply_janowski": m2,
        }

    out_json = EXP_DIR / "artifacts" / "stage12_v5_shootout.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 12 v5 shootout to {out_json}", flush=True)


if __name__ == "__main__":
    main()
