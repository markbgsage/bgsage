#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Score a model's 1-ply valuations on the att_race (net 05) benchmark.

The benchmark (``data/s11-att-race-benchmark-rollout``, built by
``scripts/harvest_att_race_positions.py`` and rolled out with S11R2 playing)
is 20,000 post-move positions that Sage values with net 05 in 1-ply play:
candidates of decisions whose PRE-move board routes to att_race. Each row is
the board plus the rolled-out cubeless probabilities (W, Gw, Bw, Gl, Bl) from
the perspective of the side that just moved, the opponent to roll.

The headline is ER = mean |1-ply cubeless equity - rollout equity| x 1000,
with every board valued the way 1-ply checker play values it -- by the net
its pre-move board selects (``evaluate_board(board, pre_move_board)``; the
pre-move boards come from the ``.meta.jsonl`` sidecar). Also reported:

* ER with each board routed by itself (what N-ply leaves and standalone
  post-move analytics use);
* splits by contact / pure race, by the net the board selects on its own,
  and by the candidate's 1-ply rank within its decision;
* a decision-level number: over decisions with 2+ candidates in the
  benchmark, the rollout equity lost by the candidate 1-ply ranks first,
  against the rollout-best of those candidates (x1000 per decision, and the
  share of decisions where it is not the rollout-best). Only the candidates
  the harvest kept (top 3 within 0.08) compete, so this is a lower bound on
  the real checker-play error.

Usage:
    py -3.14 scripts/score_att_race_benchmark.py                 # production model
    py -3.14 scripts/score_att_race_benchmark.py --model stage11 --json out.json
    # a candidate net in net 05's slot of the production model:
    py -3.14 scripts/score_att_race_benchmark.py --att-race-weights models/s11_diag/sl_att_race_r1.weights.best
    # what the headline would be if pure-race candidates were valued by the race net:
    py -3.14 scripts/score_att_race_benchmark.py --race-by-race-net

The engine is the installed ``bgbot_cpp`` when one imports, else the build in
``build/`` (the one the GPU trainer uses); the path is printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_DATA = _PROJECT_ROOT / "data"
if str(_PROJECT_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "python"))
try:
    import bgbot_cpp  # noqa: F401
except ImportError:
    import os
    sys.path.insert(0, str(_PROJECT_ROOT / "build"))
    if sys.platform == "win32":
        _cuda = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64"
        if os.path.isdir(_cuda):
            os.add_dll_directory(_cuda)
        os.add_dll_directory(str(_PROJECT_ROOT / "build"))


def equity(p) -> float:
    return 2 * p[0] - 1 + p[1] - p[3] + p[2] - p[4]


def load(name: str):
    """Rollout rows joined to their sidecar metadata, in the data file's order."""
    probs = {}
    for line in (_DATA / f"{name}-rollout").open(encoding="utf-8"):
        parts = line.split()
        if len(parts) >= 31:
            probs[tuple(int(x) for x in parts[:26])] = [float(x) for x in parts[26:31]]
    rows = []
    for line in (_DATA / f"{name}-data.meta.jsonl").open(encoding="utf-8"):
        m = json.loads(line)
        p = probs.get(tuple(m["board"]))
        if p is not None:
            rows.append((m, p))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help="Registry model (default: production)")
    parser.add_argument("--name", default="s11-att-race-benchmark",
                        help="Benchmark name: data/<name>-rollout + data/<name>-data.meta.jsonl")
    parser.add_argument("--att-race-weights", default=None,
                        help="Put this weights file in net 05's slot (the model's other nets "
                             "unchanged) -- to score a retrained att_race candidate")
    parser.add_argument("--race-by-race-net", action="store_true",
                        help="Value pure-race boards with the race net (their own routing) in the "
                             "headline and decision numbers, instead of the pre-move board's net -- "
                             "to measure that routing change")
    parser.add_argument("--json", default=None, help="Also write the numbers to this file")
    args = parser.parse_args()

    import bgbot_cpp
    from bgsage.board import is_race
    from bgsage.weights import PRODUCTION_MODEL, WeightConfig

    model = args.model or PRODUCTION_MODEL
    w = WeightConfig.from_model(model)
    paths = list(w.weight_paths_list)
    if args.att_race_weights:
        if not Path(args.att_race_weights).is_file():
            sys.exit(f"no such weights file: {args.att_race_weights}")
        paths[5] = str(Path(args.att_race_weights).resolve())
    strat = bgbot_cpp.create_strategy(w.strategy_type, paths, w.hidden_sizes_list)
    names = list(w.plan_names)
    print(f"engine {bgbot_cpp.__file__}; net 05 = {Path(paths[5]).name}")

    rows = load(args.name)
    n_meta = sum(1 for _ in (_DATA / f"{args.name}-data.meta.jsonl").open(encoding="utf-8"))
    print(f"{args.name}: {len(rows)} of {n_meta} positions have rollouts; model {model}")

    def er(errs):
        return 1000 * sum(errs) / len(errs) if errs else float("nan")

    by = defaultdict(list)       # (split, key) -> abs errors under pre-move routing
    own_errs = []
    dec = defaultdict(list)      # decision -> [(1-ply eq, rollout eq)]
    prob_err = [0.0] * 5
    for m, p in rows:
        b = m["board"]
        ref = equity(p)
        e_own = strat.evaluate_board(b, b)
        e_pre = e_own if args.race_by_race_net and is_race(b) else strat.evaluate_board(b, m["pre"])
        err = abs(e_pre["equity"] - ref)
        own_errs.append(abs(e_own["equity"] - ref))
        for i in range(5):
            prob_err[i] += abs(e_pre["probs"][i] - p[i])
        own = strat.select_nn_idx(b)
        by[("all", "all")].append(err)
        by[("kind", "pure race" if is_race(b) else "contact")].append(err)
        by[("own net", f"{own:02d} {names[own] if own < len(names) else own}")].append(err)
        by[("rank", f"1-ply rank {m['rank'] + 1}")].append(err)
        dec[(m["game"], m["hm"])].append((e_pre["equity"], ref))

    losses, wrong = [], 0
    for cands in dec.values():
        if len(cands) < 2:
            continue
        pick = max(cands, key=lambda c: c[0])
        best = max(c[1] for c in cands)
        losses.append(best - pick[1])
        wrong += pick[1] < best

    n = len(rows)
    out = {
        "model": model, "att_race_weights": Path(paths[5]).name,
        "benchmark": args.name, "positions": n,
        "race_boards_valued_by": "race net" if args.race_by_race_net else "pre-move board's net",
        "er_1ply_pre_move_routing": round(er(by[("all", "all")]), 2),
        "er_1ply_own_routing": round(er(own_errs), 2),
        "prob_mae": dict(zip(("W", "Gw", "Bw", "Gl", "Bl"), (round(x / n, 4) for x in prob_err))),
        "splits": {f"{k[0]}: {k[1]}": {"n": len(v), "er": round(er(v), 2)}
                   for k, v in sorted(by.items()) if k[0] != "all"},
        "decisions_scored": len(losses),
        "decision_loss_x1000": round(er(losses), 2),
        "decision_wrong_pct": round(100 * wrong / len(losses), 2) if losses else None,
    }
    print(f"ER (1-ply, net from the pre-move board{', race boards by the race net' if args.race_by_race_net else ', as 1P play values them'}): "
          f"{out['er_1ply_pre_move_routing']:.2f}")
    print(f"ER (1-ply, each board routed by itself):                         "
          f"{out['er_1ply_own_routing']:.2f}")
    print("mean |prob error|: " + "  ".join(f"{k} {v:.4f}" for k, v in out["prob_mae"].items()))
    for k, v in out["splits"].items():
        print(f"  {k:32s} n={v['n']:6d}  ER {v['er']:7.2f}")
    print(f"decisions with 2+ candidates: {len(losses)}; 1-ply pick loses "
          f"{out['decision_loss_x1000']:.2f} x1000 per decision vs the rollout-best candidate, "
          f"not the rollout-best in {out['decision_wrong_pct']}%")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
