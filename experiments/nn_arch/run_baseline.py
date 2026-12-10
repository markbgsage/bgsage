#!/usr/bin/env python3
"""Profile S11R3 CPU bottlenecks and record baseline benchmark accuracy & speed."""

from __future__ import annotations

import gzip
import json
import os
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
DROPBOX_DATA = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage\data")

sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))
sys.path.insert(0, str(BGSAGE_ROOT / "scripts"))

import bgbot_cpp
import nn_arch_micro
from bgsage.data import load_benchmark_file
from bgsage.weights import PRODUCTION_MODEL, WeightConfig


def sample_decisions():
    """Extract 2,000 real contact decisions and 2,000 real pure-race decisions from money_benchmark."""
    ds_json = BGSAGE_ROOT / "data" / "money_benchmark" / "benchmark.json"
    ds_gz = BGSAGE_ROOT / "data" / "money_benchmark" / "benchmark.json.gz"
    if ds_json.exists():
        with ds_json.open("r", encoding="utf-8") as f:
            data = json.load(f)
    elif ds_gz.exists():
        with gzip.open(ds_gz, "rt", encoding="utf-8") as f:
            data = json.load(f)
    else:
        with (DROPBOX_DATA / "money_benchmark" / "benchmark.json").open("r", encoding="utf-8") as f:
            data = json.load(f)

    c_boards, c_dice = [], []
    r_boards, r_dice = [], []
    for e in data["decisions"]:
        if e.get("kind") != "checker":
            continue
        b = e["board"]
        d = tuple(e["dice"])
        if bgbot_cpp.is_race(b):
            if len(r_boards) < 2000:
                r_boards.append(b)
                r_dice.append(d)
        else:
            if len(c_boards) < 2000:
                c_boards.append(b)
                c_dice.append(d)
        if len(c_boards) >= 2000 and len(r_boards) >= 2000:
            break
    base_r_len = len(r_boards)
    while len(r_boards) < 2000 and base_r_len > 0:
        idx = len(r_boards) % base_r_len
        r_boards.append(r_boards[idx])
        r_dice.append(r_dice[idx])
    return c_boards, c_dice, r_boards, r_dice


def main():
    print(f"=== Baseline Profiling & Benchmarks: {PRODUCTION_MODEL} ===", flush=True)
    w = WeightConfig.from_model(PRODUCTION_MODEL)
    paths = list(w.weight_paths_list)
    hiddens = list(w.hidden_sizes_list)

    c_boards, c_dice, r_boards, r_dice = sample_decisions()
    print(f"Sampled {len(c_boards)} contact decisions & {len(r_boards)} pure-race decisions", flush=True)

    # Warmup + run C++ micro-profiler (single-thread)
    _ = nn_arch_micro.profile_s11_components(paths, hiddens, c_boards[:100], c_dice[:100], r_boards[:100], r_dice[:100], 5)
    micro = nn_arch_micro.profile_s11_components(paths, hiddens, c_boards, c_dice, r_boards, r_dice, 25)
    print("\n--- Single-Core C++ Micro-Timings (Intel i9-14900F, AVX2 Release) ---")
    for k, v in micro.items():
        if isinstance(v, float):
            print(f"  {k:40s}: {v:8.1f} ns")
        else:
            print(f"  {k:40s}: {v}")

    # Score GNUbg .bm benchmarks (1-ply, 1 thread and 16 threads)
    bm_results = {}
    print("\n--- GNUbg .bm Decision Benchmarks (S11R3 1-ply, Pure C++) ---", flush=True)
    for bm_name in ["contact", "crashed", "purerace", "racing", "attacking", "priming", "anchoring"]:
        bm_file = DROPBOX_DATA / f"{bm_name}.bm"
        if not bm_file.exists():
            continue
        bm = nn_arch_micro.load_bm_fast(str(bm_file), 1)
        r16 = nn_arch_micro.score_bm_phased(bm, paths, hiddens, 16)
        r1 = nn_arch_micro.score_bm_phased(bm, paths, hiddens, 1)
        print(
            f"  {bm_name:12s}: ER = {r16['er']:6.2f}  ({r16['count']:7,d} decisions | "
            f"1T: {r1['elapsed_s']:5.3f}s, 16T: {r16['elapsed_s']:5.4f}s)",
            flush=True,
        )
        bm_results[bm_name] = {
            "er_1ply": round(r16["er"], 3),
            "n_scenarios": r16["count"],
            "time_1t_s": round(r1["elapsed_s"], 4),
            "time_16t_s": round(r16["elapsed_s"], 4),
        }

    # Also measure 2-ply on a ~10,000-scenario subsample of contact.bm and purerace.bm
    print("\n--- GNUbg .bm 2-ply Reference (step=10 subsample) ---", flush=True)
    mp2 = bgbot_cpp.create_multipy(w.strategy_type, paths, hiddens, n_plies=2)
    for bm_name in ["contact", "purerace"]:
        ss_sub = load_benchmark_file(str(DROPBOX_DATA / f"{bm_name}.bm"), step=10)
        bm_sub = nn_arch_micro.load_bm_fast(str(DROPBOX_DATA / f"{bm_name}.bm"), 10)
        r1 = nn_arch_micro.score_bm_phased(bm_sub, paths, hiddens, 16)
        mp2.clear_cache()
        t0 = time.perf_counter()
        r2 = bgbot_cpp.score_benchmarks_multipy(ss_sub, mp2, 16)
        t_2p = time.perf_counter() - t0
        print(
            f"  {bm_name:12s} (n={ss_sub.size():,d}): 1-ply ER={r1['er']:6.2f} ({r1['elapsed_s']:.4f}s) | "
            f"2-ply ER={r2.score():6.2f} ({t_2p:.3f}s)",
            flush=True,
        )
        bm_results[f"{bm_name}_sub10"] = {
            "n": ss_sub.size(),
            "er_1ply": round(r1["er"], 3),
            "time_1ply_16t_s": round(r1["elapsed_s"], 4),
            "er_2ply": round(r2.score(), 3),
            "time_2ply_16t_s": round(t_2p, 4),
        }

    # Score money_benchmark (17,535 decisions) at 1-ply and 2-ply
    print("\n--- Sage Money Rollout-PR Benchmark (17,535 decisions) ---", flush=True)
    import benchmark_money
    out_dir = EXP_DIR / "artifacts"
    out_dir.mkdir(exist_ok=True)
    money_results = {}
    for lvl in ["1ply", "2ply"]:
        cache_p = out_dir / f"money_cache_s11r3_{lvl}.jsonl"
        if cache_p.exists():
            cache_p.unlink()
        picks_p = out_dir / f"money_cache_s11r3_{lvl}.picks.jsonl"
        if picks_p.exists():
            picks_p.unlink()
        bot = benchmark_money.SageBot(eval_level=lvl, model=PRODUCTION_MODEL, parallel_threads=1)
        t0 = time.perf_counter()
        mres = benchmark_money.benchmark_pr(
            bot, n_threads=16, label=f"s11r3_{lvl}", cache_path=cache_p, progress=False
        )
        dt = time.perf_counter() - t0
        print(
            f"  S11R3 {lvl:4s}: Total PR = {mres['total_pr']:5.2f} "
            f"(Checker={mres['checker_pr']:5.2f}, Cube={mres['cube_pr']:5.2f}) | 16T: {dt:.2f}s",
            flush=True,
        )
        money_results[lvl] = {
            "total_pr": round(mres["total_pr"], 4),
            "checker_pr": round(mres["checker_pr"], 4),
            "cube_pr": round(mres["cube_pr"], 4),
            "by_game_plan": mres.get("by_game_plan", {}),
            "time_16t_s": round(dt, 3),
        }

    summary = {
        "model": PRODUCTION_MODEL,
        "micro_timings_ns": micro,
        "bm_benchmarks": bm_results,
        "money_benchmark": money_results,
    }
    (out_dir / "baseline_s11r3.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved baseline summary to {out_dir / 'baseline_s11r3.json'}", flush=True)


if __name__ == "__main__":
    main()
