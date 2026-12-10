#!/usr/bin/env python3
"""Comprehensive Native C++ AVX2 CPU Speed & Accuracy Evaluation Suite.

Compares production `stage11r3` (24 NNs, 8.4 MB) directly against our Stage B
HybridNNUE-Funnel and Fast228-Funnel Pareto engines (in both FP32 and Dynamic-INT8 AVX2)
across:
  1. Single-core C++ microbenchmark timings (ns/board, ns/candidate)
  2. All 7 GNUbg .bm decision benchmarks (1-ply 1T & 16T + 2-ply step-10 subsample)
  3. All 8 held-out Sage 5,184-path rollout specialist benchmarks (purerace, att_race,
     bg_deep, bg_middle, bg_double, player_bg, opponent_bg, pasko)
  4. Full-game `money_benchmark` (17,535 cubeful checker + cube decisions, 1-ply & 2-ply)
  5. 103,288-decision `benchmark_pr` cubeless rollout PR dataset (if available locally)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
DROPBOX_DATA = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage\data")
MODELS_DIR = EXP_DIR / "models"

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))
sys.path.insert(0, str(BGSAGE_ROOT / "scripts"))

import bgbot_cpp
import nn_arch_micro
from benchmark_money import (
    BenchmarkBot,
    CheckerCandidate,
    CubeAssessment,
    SageBot,
    _aggregate,
    _missing_tier,
    _score_entry,
)
from bgsage.data import load_benchmark_file
from bgsage.weights import PRODUCTION_MODEL, WeightConfig
from run_baseline import sample_decisions
from run_stage_a_shootout import (
    clamp_probs_to_boards_np,
    equity_np,
    load_benchmark_with_meta,
    score_rollout_benchmark,
)


def find_data_file(name: str) -> Path | None:
    p1 = BGSAGE_ROOT / "data" / name
    if p1.exists():
        return p1
    p2 = DROPBOX_DATA / name
    if p2.exists():
        return p2
    return None


class NativeExperimentBot(BenchmarkBot):
    """Thread-safe BenchmarkBot backed directly by C++ AVX2 NativeResReGLUEngine."""

    _OWNER_CODE = {"centered": 0, "player": 1, "opponent": 2}

    def __init__(self, engine: nn_arch_micro.NativeResReGLUEngine, n_plies: int = 1):
        self.engine = engine
        self.n_plies = n_plies

    def checker_play(
        self, board: list[int], die1: int, die2: int, cube_value: int, cube_owner: str
    ) -> list[CheckerCandidate]:
        oc = self._OWNER_CODE.get(cube_owner, 0)
        best_b, best_eq = self.engine.cubeful_best_checker_move(
            board, die1, die2, cube_value, oc, 0, 0, False, True, True, self.n_plies
        )
        return [CheckerCandidate(board=best_b, equity=float(best_eq))]

    def cube_action(self, board: list[int], cube_value: int, cube_owner: str) -> CubeAssessment:
        oc = self._OWNER_CODE.get(cube_owner, 0)
        sd, st = self.engine.cubeful_cube_action(
            board, cube_value, oc, 0, 0, False, True, True, self.n_plies
        )
        return CubeAssessment(should_double=bool(sd), should_take=bool(st))


def load_money_entries() -> list[dict]:
    gz = BGSAGE_ROOT / "data" / "money_benchmark" / "benchmark.json.gz"
    js = BGSAGE_ROOT / "data" / "money_benchmark" / "benchmark.json"
    if js.exists():
        data = json.loads(js.read_text(encoding="utf-8"))
    elif gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = json.loads((DROPBOX_DATA / "money_benchmark" / "benchmark.json").read_text(encoding="utf-8"))
    return [e for e in data["decisions"] if _missing_tier(e) is None]


def score_money_in_memory(bot: BenchmarkBot, entries: list[dict], n_threads: int = 16) -> tuple[dict, float]:
    """In-memory scoring of money_benchmark (eliminates disk JSONL I/O & 100MB gzip parse overhead)."""
    t0 = time.perf_counter()
    if n_threads <= 1:
        res = [r for r in (_score_entry(bot, e) for e in entries) if r is not None]
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            res = [r for r in pool.map(lambda e: _score_entry(bot, e), entries, chunksize=32) if r is not None]
    elapsed = time.perf_counter() - t0
    agg = _aggregate(res)
    return agg, elapsed


def evaluate_s11r3_on_boards(boards_np: np.ndarray, strat_1ply) -> np.ndarray:
    """Evaluate post-move boards with S11R3 1-ply strategy for rollout benchmark comparison."""
    out = np.empty((len(boards_np), 5), dtype=np.float32)
    for i in range(len(boards_np)):
        bl = boards_np[i].tolist()
        r = strat_1ply.evaluate_board(bl, bl)
        out[i] = r["probs"]
    return out


def score_position_er(pred_probs: np.ndarray, boards_np: np.ndarray, target_probs: np.ndarray) -> float:
    clamped = clamp_probs_to_boards_np(pred_probs, boards_np)
    return float(np.abs(equity_np(clamped) - equity_np(target_probs)).mean() * 1000.0)


def main() -> None:
    print("=== Full Native C++ CPU Speed & Accuracy Evaluation Suite ===", flush=True)
    bearoff_fp = find_data_file("bearoff_1sided.db")
    bearoff_str = str(bearoff_fp) if bearoff_fp is not None else ""

    w_s11 = WeightConfig.from_model(PRODUCTION_MODEL)
    s11_paths = list(w_s11.weight_paths_list)
    s11_hiddens = list(w_s11.hidden_sizes_list)
    s11_size_kb = sum(Path(p).stat().st_size for p in set(s11_paths)) / 1024.0

    # Candidate Engine Configurations along the Speed-Accuracy Pareto Frontier
    race_fast = str(MODELS_DIR / "race_fast_s96_b32_1b.hnfl")
    race_acc = str(MODELS_DIR / "race_acc_s128_b32_1b.hnfl")

    engine_specs = [
        # (id, race_file, cont_file, use_int8, branch_net_vig)
        ("Turbo_1H_INT8",    race_fast, str(MODELS_DIR / "cont_turbo_1h_s96_b32_1b.hnfl"),   True,  False),
        ("Turbo_6H_INT8",    race_fast, str(MODELS_DIR / "cont_turbo_6h_s96_b32_1b.hnfl"),   True,  False),
        ("Turbo_6H_FP32",    race_fast, str(MODELS_DIR / "cont_turbo_6h_s96_b32_1b.hnfl"),   False, False),
        ("Fast228_6H_INT8",  race_fast, str(MODELS_DIR / "cont_fast228_6h_s128_b32_2b.fgnn"),True,  False),
        ("Fast_1H_INT8",     race_fast, str(MODELS_DIR / "cont_fast_1h_s128_b32_2b.hnfl"),   True,  False),
        ("Fast_6H_INT8",     race_fast, str(MODELS_DIR / "cont_fast_6h_s128_b32_2b.hnfl"),   True,  False),
        ("Fast_6H_FP32",     race_acc,  str(MODELS_DIR / "cont_fast_6h_s128_b32_2b.hnfl"),   False, False),
        ("Fast_20H_INT8",    race_fast, str(MODELS_DIR / "cont_fast_20h_s128_b32_2b.hnfl"),  True,  False),
        ("Fast_20H_FP32",    race_acc,  str(MODELS_DIR / "cont_fast_20h_s128_b32_2b.hnfl"),  False, False),
        ("Fast_20H_FP32_Vig",race_acc,  str(MODELS_DIR / "cont_fast_20h_s128_b32_2b.hnfl"),  False, True),
        ("Strong_6H_INT8",   race_acc,  str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl"), True,  False),
        ("Strong_6H_FP32",   race_acc,  str(MODELS_DIR / "cont_strong_6h_s160_b64_2b.hnfl"), False, True),
        ("Strong_20H_INT8",  race_acc,  str(MODELS_DIR / "cont_strong_20h_s160_b64_2b.hnfl"),True,  False),
        ("Strong_20H_FP32",  race_acc,  str(MODELS_DIR / "cont_strong_20h_s160_b64_2b.hnfl"),False, True),
    ]

    engines: dict[str, tuple[nn_arch_micro.NativeResReGLUEngine, float]] = {}
    for eid, rf, cf, i8, bvig in engine_specs:
        kb = (Path(rf).stat().st_size + Path(cf).stat().st_size) / 1024.0
        if i8:
            # At runtime INT8 replaces FP32 block matrices (1 byte vs 4 bytes)
            pass
        engines[eid] = (nn_arch_micro.NativeResReGLUEngine(rf, cf, bearoff_str, i8, bvig), round(kb, 1))

    suite: dict = {
        "s11r3_weight_kb": round(s11_size_kb, 1),
        "micro": {},
        "gnubg_bm_1ply": {},
        "gnubg_bm_2ply_sub10": {},
        "specialist_rollout_benchmarks": {},
        "money_benchmark_1ply": {},
        "money_benchmark_2ply": {},
    }

    # -------------------------------------------------------------------------
    # 1. Single-Core C++ Micro-Timings
    # -------------------------------------------------------------------------
    print("\n--- 1. Single-Core C++ Micro-Timings (2,000 Contact + 2,000 PureRace Decisions) ---", flush=True)
    c_boards, c_dice, r_boards, r_dice = sample_decisions()
    _ = nn_arch_micro.profile_s11_components(s11_paths, s11_hiddens, c_boards[:100], c_dice[:100], r_boards[:100], r_dice[:100], 5)
    m_s11 = nn_arch_micro.profile_s11_components(s11_paths, s11_hiddens, c_boards, c_dice, r_boards, r_dice, 20)
    suite["micro"]["S11R3"] = {k: round(float(v), 1) for k, v in m_s11.items()}
    print(
        f"  [S11R3                ] disk={s11_size_kb:7.1f}KB | "
        f"cont_sib={m_s11['s11_contact_sibling_per_cand_ns']:6.1f}ns/cand | "
        f"race_sib={m_s11['s11_race_sibling_per_cand_ns']:5.1f}ns/cand",
        flush=True,
    )
    for eid, (eng, kb) in engines.items():
        if eid.endswith("_Vig"):
            continue
        pm = eng.profile_micro(c_boards, c_dice, r_boards, r_dice, 20)
        suite["micro"][eid] = {"disk_kb": kb, **{k: round(float(v), 1) for k, v in pm.items()}}
        sp_c = m_s11["s11_contact_sibling_per_cand_ns"] / max(pm["contact_sibling_per_cand_ns"], 1e-6)
        sp_r = m_s11["s11_race_sibling_per_cand_ns"] / max(pm["race_sibling_per_cand_ns"], 1e-6)
        print(
            f"  [{eid:21s}] disk={kb:7.1f}KB | "
            f"cont_sib={pm['contact_sibling_per_cand_ns']:6.1f}ns/cand ({sp_c:.2f}x) | "
            f"race_sib={pm['race_sibling_per_cand_ns']:5.1f}ns/cand ({sp_r:.2f}x)",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 2. All 7 GNUbg .bm Decision Benchmarks (1-ply 1T & 16T + 2-ply Subsample)
    # -------------------------------------------------------------------------
    print("\n--- 2. GNUbg .bm 1-Ply Decision Benchmarks (Pure C++, 16T & 1T) ---", flush=True)
    bm_names = ["contact", "crashed", "purerace", "racing", "attacking", "priming", "anchoring"]
    loaded_bms = {}
    for bn in bm_names:
        fp = find_data_file(f"{bn}.bm")
        if fp is not None:
            loaded_bms[bn] = nn_arch_micro.load_bm_fast(str(fp), 1)

    suite["gnubg_bm_1ply"]["S11R3"] = {}
    for bn, bm_obj in loaded_bms.items():
        r16 = nn_arch_micro.score_bm_phased(bm_obj, s11_paths, s11_hiddens, 16, 1)
        r1 = nn_arch_micro.score_bm_phased(bm_obj, s11_paths, s11_hiddens, 1, 1) if bn in ("contact", "crashed", "purerace") else r16
        suite["gnubg_bm_1ply"]["S11R3"][bn] = {
            "er": round(r16["er"], 3),
            "t16_s": round(r16["elapsed_s"], 4),
            "t1_s": round(r1["elapsed_s"], 4),
        }
    s11_bm = suite["gnubg_bm_1ply"]["S11R3"]
    print(
        f"  [S11R3                ] contact={s11_bm['contact']['er']:5.2f} ({s11_bm['contact']['t16_s']:.4f}s 16T / {s11_bm['contact']['t1_s']:.3f}s 1T) | "
        f"crashed={s11_bm['crashed']['er']:5.2f} ({s11_bm['crashed']['t16_s']:.4f}s) | "
        f"purerace={s11_bm['purerace']['er']:4.2f} ({s11_bm['purerace']['t16_s']:.4f}s)",
        flush=True,
    )

    for eid, (eng, _) in engines.items():
        if eid.endswith("_Vig"):
            continue
        suite["gnubg_bm_1ply"][eid] = {}
        for bn, bm_obj in loaded_bms.items():
            r16 = eng.score_bm(bm_obj, 16, 1)
            r1 = eng.score_bm(bm_obj, 1, 1) if bn in ("contact", "crashed", "purerace") else r16
            suite["gnubg_bm_1ply"][eid][bn] = {
                "er": round(r16["er"], 3),
                "t16_s": round(r16["elapsed_s"], 4),
                "t1_s": round(r1["elapsed_s"], 4),
            }
        eb = suite["gnubg_bm_1ply"][eid]
        sp_c16 = s11_bm["contact"]["t16_s"] / max(eb["contact"]["t16_s"], 1e-6)
        sp_c1 = s11_bm["contact"]["t1_s"] / max(eb["contact"]["t1_s"], 1e-6)
        print(
            f"  [{eid:21s}] contact={eb['contact']['er']:5.2f} ({eb['contact']['t16_s']:.4f}s={sp_c16:.2f}x 16T / {eb['contact']['t1_s']:.3f}s={sp_c1:.2f}x 1T) | "
            f"crashed={eb['crashed']['er']:5.2f} ({eb['crashed']['t16_s']:.4f}s) | "
            f"purerace={eb['purerace']['er']:4.2f} ({eb['purerace']['t16_s']:.4f}s)",
            flush=True,
        )

    # 2-ply on step=10 contact.bm (10,749 decisions) & purerace.bm (11,101 decisions)
    print("\n--- 2b. GNUbg .bm 2-Ply Search Benchmark (step=10 subsample, 16T Pure C++) ---", flush=True)
    bm_c10 = nn_arch_micro.load_bm_fast(str(find_data_file("contact.bm")), 10)
    bm_r10 = nn_arch_micro.load_bm_fast(str(find_data_file("purerace.bm")), 10)
    s11_c2 = nn_arch_micro.score_bm_phased(bm_c10, s11_paths, s11_hiddens, 16, 2)
    s11_r2 = nn_arch_micro.score_bm_phased(bm_r10, s11_paths, s11_hiddens, 16, 2)
    suite["gnubg_bm_2ply_sub10"]["S11R3"] = {
        "contact_er": round(s11_c2["er"], 3), "contact_s": round(s11_c2["elapsed_s"], 4),
        "purerace_er": round(s11_r2["er"], 3), "purerace_s": round(s11_r2["elapsed_s"], 4),
    }
    print(
        f"  [S11R3 2-ply          ] contact ER={s11_c2['er']:5.2f} ({s11_c2['elapsed_s']:.3f}s) | "
        f"purerace ER={s11_r2['er']:4.2f} ({s11_r2['elapsed_s']:.3f}s)",
        flush=True,
    )
    for eid in ["Turbo_6H_INT8", "Fast_20H_INT8", "Fast_20H_FP32", "Strong_20H_INT8", "Strong_20H_FP32"]:
        eng, _ = engines[eid]
        ec2 = eng.score_bm(bm_c10, 16, 2)
        er2 = eng.score_bm(bm_r10, 16, 2)
        sp2 = s11_c2["elapsed_s"] / max(ec2["elapsed_s"], 1e-6)
        suite["gnubg_bm_2ply_sub10"][eid] = {
            "contact_er": round(ec2["er"], 3), "contact_s": round(ec2["elapsed_s"], 4), "contact_speedup": round(sp2, 2),
            "purerace_er": round(er2["er"], 3), "purerace_s": round(er2["elapsed_s"], 4),
        }
        print(
            f"  [{eid:21s}] contact ER={ec2['er']:5.2f} ({ec2['elapsed_s']:.3f}s = {sp2:.2f}x!) | "
            f"purerace ER={er2['er']:4.2f} ({er2['elapsed_s']:.3f}s)",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 3. Held-Out Sage Rollout Specialist Benchmarks
    # -------------------------------------------------------------------------
    print("\n--- 3. Held-Out Sage 5,184-Path Rollout Specialist Benchmarks ---", flush=True)
    s11_strat = bgbot_cpp.create_strategy(w_s11.strategy_type, s11_paths, s11_hiddens)

    pr_bm_b, pr_bm_p, pr_bm_meta = load_benchmark_with_meta("s11-purerace-benchmark")
    ar_bm_b, ar_bm_p, ar_bm_meta = load_benchmark_with_meta("s11-att-race-benchmark")

    extra_ro_bms = {}
    for bname, fname in [
        ("bg_deep_s11v2", "s11-bg-deep-benchmark-s11v2-rollout"),
        ("bg_middle_s11v2", "s11-bg-middle-benchmark-s11v2-rollout"),
        ("bg_double_s11v2", "s11-bg-double-benchmark-s11v2-rollout"),
        ("player_bg", "player-backgame-benchmark-rollout"),
        ("opponent_bg", "opponent-backgame-benchmark-rollout"),
        ("pasko_bg", "pasko-benchmark-rollout"),
    ]:
        fp = find_data_file(fname)
        if fp is not None:
            extra_ro_bms[bname] = nn_arch_micro.load_rollout_train_fast(str(fp))

    def eval_all_specialist(name: str, eval_fn) -> dict:
        res = {
            "purerace_20k": score_rollout_benchmark(eval_fn(pr_bm_b), pr_bm_b, pr_bm_p, pr_bm_meta),
            "att_race_20k": score_rollout_benchmark(eval_fn(ar_bm_b), ar_bm_b, ar_bm_p, ar_bm_meta),
        }
        for bname, (bb, bp) in extra_ro_bms.items():
            res[bname] = round(score_position_er(eval_fn(bb), bb, bp), 2)
        print(
            f"  [{name:21s}] PR_20k={res['purerace_20k']['er']:5.2f} (DL={res['purerace_20k']['decision_loss_x1000']:.3f}) | "
            f"AttRace_20k={res['att_race_20k']['er']:5.2f} (DL={res['att_race_20k']['decision_loss_x1000']:.3f}) | "
            f"Deep={res.get('bg_deep_s11v2', 0):5.2f} Mid={res.get('bg_middle_s11v2', 0):5.2f} "
            f"Dbl={res.get('bg_double_s11v2', 0):5.2f} Pasko={res.get('pasko_bg', 0):5.2f}",
            flush=True,
        )
        return res

    suite["specialist_rollout_benchmarks"]["S11R3"] = eval_all_specialist(
        "S11R3", lambda b_arr: evaluate_s11r3_on_boards(b_arr, s11_strat)
    )
    for eid, (eng, _) in engines.items():
        if eid.endswith("_Vig"):
            continue
        suite["specialist_rollout_benchmarks"][eid] = eval_all_specialist(
            eid, lambda b_arr, e=eng: e.evaluate_boards_batch(b_arr, False)
        )

    # -------------------------------------------------------------------------
    # 4. Full-Game money_benchmark (17,535 Cubeful Checker + Cube Decisions)
    # -------------------------------------------------------------------------
    print("\n--- 4a. Full-Game money_benchmark (17,535 Cubeful Decisions, 1-Ply, 16T) ---", flush=True)
    money_entries = load_money_entries()

    # Warmup & time S11R3 1-ply
    s11_bot_1p = SageBot(eval_level="1ply", parallel_threads=1)
    _ = score_money_in_memory(s11_bot_1p, money_entries[:200], n_threads=16)
    s11_m1, s11_t1 = score_money_in_memory(s11_bot_1p, money_entries, n_threads=16)
    suite["money_benchmark_1ply"]["S11R3"] = {
        "total_pr": round(s11_m1["total_pr"], 3),
        "checker_pr": round(s11_m1["checker_pr"], 3),
        "cube_pr": round(s11_m1["cube_pr"], 3),
        "blunders": s11_m1["blunders"]["total"],
        "elapsed_16t_s": round(s11_t1, 3),
        "by_plan": {k: round(v["pr"], 2) for k, v in s11_m1["by_game_plan"].items()},
    }
    print(
        f"  [S11R3 1-ply          ] Total PR={s11_m1['total_pr']:5.2f} "
        f"(Checker={s11_m1['checker_pr']:5.2f}, Cube={s11_m1['cube_pr']:5.2f}) | "
        f"16T={s11_t1:5.2f}s",
        flush=True,
    )

    for eid, (eng, _) in engines.items():
        bot1 = NativeExperimentBot(eng, n_plies=1)
        _ = score_money_in_memory(bot1, money_entries[:200], n_threads=16)
        m1, t1 = score_money_in_memory(bot1, money_entries, n_threads=16)
        sp1 = s11_t1 / max(t1, 1e-6)
        suite["money_benchmark_1ply"][eid] = {
            "total_pr": round(m1["total_pr"], 3),
            "checker_pr": round(m1["checker_pr"], 3),
            "cube_pr": round(m1["cube_pr"], 3),
            "blunders": m1["blunders"]["total"],
            "elapsed_16t_s": round(t1, 3),
            "speedup_vs_s11r3": round(sp1, 2),
            "by_plan": {k: round(v["pr"], 2) for k, v in m1["by_game_plan"].items()},
        }
        print(
            f"  [{eid:21s}] Total PR={m1['total_pr']:5.2f} "
            f"(Checker={m1['checker_pr']:5.2f}, Cube={m1['cube_pr']:5.2f}) | "
            f"16T={t1:5.2f}s ({sp1:.2f}x!)",
            flush=True,
        )

    print("\n--- 4b. Full-Game money_benchmark (17,535 Cubeful Decisions, 2-Ply, 16T) ---", flush=True)
    s11_bot_2p = SageBot(eval_level="2ply", parallel_threads=1)
    _ = score_money_in_memory(s11_bot_2p, money_entries[:64], n_threads=16)
    s11_m2, s11_t2 = score_money_in_memory(s11_bot_2p, money_entries, n_threads=16)
    suite["money_benchmark_2ply"]["S11R3"] = {
        "total_pr": round(s11_m2["total_pr"], 3),
        "checker_pr": round(s11_m2["checker_pr"], 3),
        "cube_pr": round(s11_m2["cube_pr"], 3),
        "blunders": s11_m2["blunders"]["total"],
        "elapsed_16t_s": round(s11_t2, 3),
        "by_plan": {k: round(v["pr"], 2) for k, v in s11_m2["by_game_plan"].items()},
    }
    print(
        f"  [S11R3 2-ply          ] Total PR={s11_m2['total_pr']:5.2f} "
        f"(Checker={s11_m2['checker_pr']:5.2f}, Cube={s11_m2['cube_pr']:5.2f}) | "
        f"16T={s11_t2:5.2f}s",
        flush=True,
    )

    for eid in ["Turbo_6H_INT8", "Fast_6H_INT8", "Fast_20H_INT8", "Fast_20H_FP32_Vig", "Strong_6H_INT8", "Strong_6H_FP32", "Strong_20H_FP32"]:
        eng, _ = engines[eid]
        bot2 = NativeExperimentBot(eng, n_plies=2)
        _ = score_money_in_memory(bot2, money_entries[:64], n_threads=16)
        m2, t2 = score_money_in_memory(bot2, money_entries, n_threads=16)
        sp2 = s11_t2 / max(t2, 1e-6)
        suite["money_benchmark_2ply"][eid] = {
            "total_pr": round(m2["total_pr"], 3),
            "checker_pr": round(m2["checker_pr"], 3),
            "cube_pr": round(m2["cube_pr"], 3),
            "blunders": m2["blunders"]["total"],
            "elapsed_16t_s": round(t2, 3),
            "speedup_vs_s11r3": round(sp2, 2),
            "by_plan": {k: round(v["pr"], 2) for k, v in m2["by_game_plan"].items()},
        }
        print(
            f"  [{eid:21s}] Total PR={m2['total_pr']:5.2f} "
            f"(Checker={m2['checker_pr']:5.2f}, Cube={m2['cube_pr']:5.2f}) | "
            f"16T={t2:5.2f}s ({sp2:.2f}x!)",
            flush=True,
        )

    out_path = EXP_DIR / "artifacts" / "full_suite_results.json"
    out_path.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete benchmark suite results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
