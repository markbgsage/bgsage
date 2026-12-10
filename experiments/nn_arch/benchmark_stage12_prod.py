#!/usr/bin/env python3
"""End-to-end production benchmark & verification of Stage 12 (`"stage12"`) vs Stage 11R3 (`"stage11r3"`):
  1. Held-out Cube-Vig Rollout Evaluation (4,000 unlimited rollout turns + held-out match rollout turns)
     measuring BOTH vig RMSE and 16-thread C++ wall-clock latency!
  2. Full 1-ply & 2-ply `money_benchmark` (17,535 cubeful decisions, 16T) using production `SageBot` /
     `BgBotAnalyzer` with default `cube_vig="branch_net"`, exact `BearoffDB`, and Snake root-pinning!
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
BGSAGE_ROOT = EXP_DIR.parent.parent
sys.path.insert(0, str(EXP_DIR / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "build"))
sys.path.insert(0, str(BGSAGE_ROOT / "python"))
sys.path.insert(0, str(BGSAGE_ROOT / "scripts"))

import bgbot_cpp as native
from benchmark_money import SageBot
from bgsage import PRODUCTION_MODEL, WeightConfig, batch_checker_play, batch_cube_action
from evaluate_full_suite import load_money_entries, score_money_in_memory

CUBE_VIG_DIR = BGSAGE_ROOT / "experiments" / "cube_vig"
DATA_POP = CUBE_VIG_DIR / "artifacts" / "cube_vig_population_bounded_refresh"
MATCH_LABELS = CUBE_VIG_DIR / "artifacts_rule_transfer" / "rollout_vig_targets.jsonl.gz"


def read_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_heldout_unlimited_and_match(model_name: str) -> dict:
    w = WeightConfig.from_model(model_name)
    rows = read_jsonl_gz(DATA_POP / "test" / "draw.jsonl.gz")
    labels = {r["id"]: r for r in read_jsonl_gz(DATA_POP / "test" / "labels" / "labels.jsonl.gz")}

    groups: dict[tuple[bool, bool], list[int]] = {}
    for idx, r in enumerate(rows):
        groups.setdefault((bool(r["jacoby"]), bool(r["beaver"])), []).append(idx)

    # Warmup
    _ = batch_cube_action(
        [dict(board=rows[0]["board"], cube_value=1, cube_owner="centered")],
        weights=w,
        cube_vig="branch_net",
        n_threads=1,
    )

    res_unlim: list = [None] * len(rows)
    t0 = time.perf_counter()
    for (jac, bev), idxs in groups.items():
        sub_inp = [
            dict(
                board=rows[i]["board"],
                cube_value=int(rows[i]["cube_value"]),
                cube_owner=rows[i]["owner"],
            )
            for i in idxs
        ]
        sub_res = batch_cube_action(
            sub_inp, weights=w, cube_vig="branch_net", n_threads=16, jacoby=jac, beaver=bev
        )
        for i, c in zip(idxs, sub_res):
            res_unlim[i] = c
    unlim_ms = (time.perf_counter() - t0) * 1000.0

    vig_err, race_err, cont_err = [], [], []
    for r, c in zip(rows, res_unlim):
        lab = labels[r["id"]]
        vp = float(c.optimal_equity - c.cubeless_equity)
        vt = float(lab["target_cf"] - lab["target_cl"])
        e2 = (vp - vt) ** 2
        vig_err.append(e2)
        if native.is_race(r["board"]):
            race_err.append(e2)
        else:
            cont_err.append(e2)

    out = {
        "unlimited_4000_ms_16t": round(unlim_ms, 2),
        "unlimited_test_vig_rmse": round(float(np.sqrt(np.mean(vig_err))), 6),
        "unlimited_race_vig_rmse": round(float(np.sqrt(np.mean(race_err))), 6),
        "unlimited_contact_vig_rmse": round(float(np.sqrt(np.mean(cont_err))), 6),
    }

    if MATCH_LABELS.exists():
        rmap = {r["id"]: r for r in rows}
        mtargets = read_jsonl_gz(MATCH_LABELS)
        match_by_scen: dict[str, list[float]] = {}
        m_inputs = []
        m_meta = []
        for t in mtargets:
            scen = t["scenario"]
            if not scen.startswith("match_"):
                continue
            a, b = map(int, scen.split("_")[1:])
            r = rmap[t["id"]]
            m_inputs.append(
                dict(
                    board=r["board"],
                    cube_value=int(r["cube_value"]),
                    cube_owner=r["owner"],
                    away1=a,
                    away2=b,
                    is_crawford=False,
                )
            )
            m_meta.append((scen, float(t["roll_target_cf"]) - float(t["roll_target_cl"])))

        t1 = time.perf_counter()
        m_res = batch_cube_action(m_inputs, weights=w, cube_vig="branch_net", n_threads=16)
        match_ms = (time.perf_counter() - t1) * 1000.0
        for (scen, vt), c in zip(m_meta, m_res):
            vp = float(c.optimal_equity - c.cubeless_equity)
            match_by_scen.setdefault(scen, []).append((vp - vt) ** 2)
        out["match_heldout_ms_16t"] = round(match_ms, 2)
        out["match_heldout_vig_rmse"] = {
            k: round(float(np.sqrt(np.mean(v))), 6) for k, v in sorted(match_by_scen.items())
        }
        all_m = [e for v in match_by_scen.values() for e in v]
        out["match_heldout_mean_vig_rmse"] = round(float(np.sqrt(np.mean(all_m))), 6)
    return out


def eval_money_native_batch_1ply(model_name: str, money_entries: list) -> float:
    w = WeightConfig.from_model(model_name)
    chk_inp = [
        dict(
            board=e["board"],
            die1=e["dice"][0],
            die2=e["dice"][1],
            cube_value=e["cube_value"],
            cube_owner=e["cube_owner"],
        )
        for e in money_entries
        if e["kind"] == "checker"
    ]
    cub_inp = [
        dict(board=e["board"], cube_value=e["cube_value"], cube_owner=e["cube_owner"])
        for e in money_entries
        if e["kind"] == "cube"
    ]
    _ = batch_checker_play(chk_inp[:64], weights=w, n_threads=16)
    _ = batch_cube_action(cub_inp[:64], weights=w, n_threads=16)
    t0 = time.perf_counter()
    _ = batch_checker_play(chk_inp, weights=w, n_threads=16)
    _ = batch_cube_action(cub_inp, weights=w, n_threads=16)
    return round(time.perf_counter() - t0, 3)


def eval_money(model_name: str, eval_level: str, money_entries: list, ref_t: float | None = None) -> dict:
    w = WeightConfig.from_model(model_name)
    bot = SageBot(eval_level=eval_level, weights=w, parallel_threads=1)
    warm_n = 200 if eval_level == "1ply" else 32
    _ = score_money_in_memory(bot, money_entries[:warm_n], n_threads=16)
    m, dt = score_money_in_memory(bot, money_entries, n_threads=16)
    sp = (ref_t / max(dt, 1e-6)) if ref_t is not None else 1.0
    return {
        "total_pr": round(m["total_pr"], 3),
        "checker_pr": round(m["checker_pr"], 3),
        "cube_pr": round(m["cube_pr"], 3),
        "blunders": m["blunders"]["total"],
        "elapsed_16t_s": round(dt, 3),
        "speedup_vs_s11r3": round(sp, 2),
        "by_plan": {k: round(v["pr"], 2) for k, v in m["by_game_plan"].items()},
    }


def main() -> None:
    print(f"PRODUCTION_MODEL = {PRODUCTION_MODEL!r}")
    assert PRODUCTION_MODEL == "stage12"

    print("\n=== 1. Held-out Cube-Vig Rollout Evaluation (4,000 Unlimited + Held-out Match Rollouts) ===")
    vig_s11r3 = score_heldout_unlimited_and_match("stage11r3")
    vig_s12 = score_heldout_unlimited_and_match("stage12")
    print(f"  stage11r3: {vig_s11r3}")
    print(f"  stage12  : {vig_s12}")

    money_entries = load_money_entries()
    print(
        f"\n=== 2. Production Money Benchmark ({len(money_entries):,} games, 17,535 decisions, "
        f"BearoffDB + branch_net + Snake Root-Pinning) ===",
        flush=True,
    )

    results = {
        "production_model": PRODUCTION_MODEL,
        "cube_vig_heldout": {"stage11r3": vig_s11r3, "stage12": vig_s12},
        "money_benchmark_1ply": {},
        "money_benchmark_2ply": {},
    }

    b1_s11 = eval_money_native_batch_1ply("stage11r3", money_entries)
    b1_s12 = eval_money_native_batch_1ply("stage12", money_entries)
    print(f"  [Native C++ Batch 1-ply 16T] stage11r3={b1_s11:.3f}s | stage12={b1_s12:.3f}s ({b1_s11/max(b1_s12,1e-6):.2f}x)", flush=True)

    r1_s11 = eval_money("stage11r3", "1ply", money_entries)
    r1_s11["native_batch_16t_s"] = b1_s11
    print(
        f"  [stage11r3 ] 1-ply: Total PR={r1_s11['total_pr']:.3f} "
        f"(Chk={r1_s11['checker_pr']:.3f}, Cube={r1_s11['cube_pr']:.3f}, Blund={r1_s11['blunders']:3d}) | "
        f"16T={r1_s11['elapsed_16t_s']:6.3f}s (batch={b1_s11:.3f}s) | {r1_s11['by_plan']}",
        flush=True,
    )
    r1_s12 = eval_money("stage12", "1ply", money_entries, r1_s11["elapsed_16t_s"])
    r1_s12["native_batch_16t_s"] = b1_s12
    print(
        f"  [stage12   ] 1-ply: Total PR={r1_s12['total_pr']:.3f} "
        f"(Chk={r1_s12['checker_pr']:.3f}, Cube={r1_s12['cube_pr']:.3f}, Blund={r1_s12['blunders']:3d}) | "
        f"16T={r1_s12['elapsed_16t_s']:6.3f}s (batch={b1_s12:.3f}s) | {r1_s12['by_plan']}",
        flush=True,
    )
    results["money_benchmark_1ply"]["stage11r3"] = r1_s11
    results["money_benchmark_1ply"]["stage12"] = r1_s12

    r2_s11 = eval_money("stage11r3", "2ply", money_entries)
    print(
        f"  [stage11r3 ] 2-ply: Total PR={r2_s11['total_pr']:.3f} "
        f"(Chk={r2_s11['checker_pr']:.3f}, Cube={r2_s11['cube_pr']:.3f}, Blund={r2_s11['blunders']:3d}) | "
        f"16T={r2_s11['elapsed_16t_s']:6.3f}s (1.00x) | {r2_s11['by_plan']}",
        flush=True,
    )
    r2_s12 = eval_money("stage12", "2ply", money_entries, r2_s11["elapsed_16t_s"])
    print(
        f"  [stage12   ] 2-ply: Total PR={r2_s12['total_pr']:.3f} "
        f"(Chk={r2_s12['checker_pr']:.3f}, Cube={r2_s12['cube_pr']:.3f}, Blund={r2_s12['blunders']:3d}) | "
        f"16T={r2_s12['elapsed_16t_s']:6.3f}s ({r2_s12['speedup_vs_s11r3']:.2f}x) | {r2_s12['by_plan']}",
        flush=True,
    )
    results["money_benchmark_2ply"]["stage11r3"] = r2_s11
    results["money_benchmark_2ply"]["stage12"] = r2_s12

    print("\n=== 3. Higher Evaluation Levels Speed & PR Check (3P, 4P, 1T, 2T, 3T) ===", flush=True)
    results["higher_eval_levels"] = {}
    # Deterministic stratified slices of money_benchmark decisions across game plans
    for label, level, n_items, n_thr, p_thr in [
        ("3P", "3ply", 240, 16, 1),
        ("4P", "4ply", 32, 8, 2),
        ("1T", "truncated1", 48, 8, 2),
        ("2T", "truncated2", 20, 4, 4),
        ("3T", "truncated3", 8, 2, 8),
    ]:
        stride = max(1, len(money_entries) // n_items)
        sub = money_entries[::stride][:n_items]
        bot11 = SageBot(eval_level=level, weights=WeightConfig.from_model("stage11r3"), parallel_threads=p_thr)
        bot12 = SageBot(eval_level=level, weights=WeightConfig.from_model("stage12"), parallel_threads=p_thr)
        _ = score_money_in_memory(bot11, sub[: min(2, len(sub))], n_threads=min(2, n_thr))
        _ = score_money_in_memory(bot12, sub[: min(2, len(sub))], n_threads=min(2, n_thr))
        m11, dt11 = score_money_in_memory(bot11, sub, n_threads=n_thr)
        m12, dt12 = score_money_in_memory(bot12, sub, n_threads=n_thr)
        sp = dt11 / max(dt12, 1e-6)
        print(
            f"  [{label} ({level:10s}, n={len(sub):3d})] "
            f"stage11r3: {dt11:6.2f}s (PR={m11['total_pr']:.3f}) | "
            f"stage12: {dt12:6.2f}s (PR={m12['total_pr']:.3f}) | speedup={sp:.2f}x",
            flush=True,
        )
        results["higher_eval_levels"][label] = {
            "eval_level": level,
            "n_decisions": len(sub),
            "stage11r3": {"elapsed_s": round(dt11, 3), "total_pr": round(m11["total_pr"], 3)},
            "stage12": {"elapsed_s": round(dt12, 3), "total_pr": round(m12["total_pr"], 3)},
            "speedup_vs_s11r3": round(sp, 2),
        }

    out_path = EXP_DIR / "artifacts" / "stage12_production_comparison.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved production comparison to {out_path}", flush=True)


if __name__ == "__main__":
    main()
