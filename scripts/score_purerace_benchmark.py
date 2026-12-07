#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Score a model's 1-ply valuations on the pure-race (net 00) benchmark.

The benchmark (``data/s11-purerace-benchmark-rollout``, built by
``scripts/harvest_purerace_positions.py`` and rolled out with S11R2 playing)
is 20,000 post-move positions that Sage values with net 00 in 1-ply play:
candidates of decisions in cubeless S11R2 1-ply self-play whose pre-move
board is a pure race outside the bearoff database. Each row is the board plus
the rolled-out cubeless probabilities (W, Gw, Bw, Gl, Bl) from the
perspective of the side that just moved, the opponent to roll. In a race the
pre-move board and the candidate select the same net, so there is one
routing, not two as on the att_race benchmark.

The headline is ER = mean |1-ply cubeless equity - rollout equity| x 1000.
Also reported: mean absolute error of each probability; splits by the
mover's pip count before the move (the harvest's buckets), by whether
gammons are in play (rollout Gw + Gl >= 0.01) and by the candidate's 1-ply
rank within its decision; and a decision-level number: over decisions with
2+ candidates in the benchmark, the rollout equity lost by the candidate
1-ply ranks first, against the rollout-best of those candidates (x1000 per
decision, and the share of decisions where it is not the rollout-best; also by
pip bucket). Only the candidates the harvest kept (top 3 within 0.08)
compete, so this is a lower bound on the real checker-play error.

Usage:
    py -3.14 scripts/score_purerace_benchmark.py                 # production model
    py -3.14 scripts/score_purerace_benchmark.py --model stage11 --json out.json
    # a candidate net in net 00's slot of the production model:
    py -3.14 scripts/score_purerace_benchmark.py --purerace-weights models/s11_diag/sl_purerace_r1.weights.best
    # a candidate with a different hidden size:
    py -3.14 scripts/score_purerace_benchmark.py --purerace-weights models/s11_diag/sl_purerace_h200.weights.best --purerace-hidden 200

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

BUCKETS = ("1-30", "31-60", "61-90", "91+")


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
    parser.add_argument("--name", default="s11-purerace-benchmark",
                        help="Benchmark name: data/<name>-rollout + data/<name>-data.meta.jsonl")
    parser.add_argument("--purerace-weights", default=None,
                        help="Put this weights file in net 00's slot (the model's other nets "
                             "unchanged) -- to score a retrained pure-race candidate")
    parser.add_argument("--purerace-hidden", type=int, default=None,
                        help="Hidden units of --purerace-weights (default: the model's net 00 size)")
    parser.add_argument("--json", default=None, help="Also write the numbers to this file")
    args = parser.parse_args()

    import bgbot_cpp
    from bgsage.weights import PRODUCTION_MODEL, WeightConfig

    model = args.model or PRODUCTION_MODEL
    w = WeightConfig.from_model(model)
    paths = list(w.weight_paths_list)
    hidden = list(w.hidden_sizes_list)
    if args.purerace_weights:
        if not Path(args.purerace_weights).is_file():
            sys.exit(f"no such weights file: {args.purerace_weights}")
        paths[0] = str(Path(args.purerace_weights).resolve())
    if args.purerace_hidden:
        hidden[0] = args.purerace_hidden
    strat = bgbot_cpp.create_strategy(w.strategy_type, paths, hidden)
    print(f"engine {bgbot_cpp.__file__}; net 00 = {Path(paths[0]).name} ({hidden[0]} hidden)")

    rows = load(args.name)
    n_meta = sum(1 for _ in (_DATA / f"{args.name}-data.meta.jsonl").open(encoding="utf-8"))
    print(f"{args.name}: {len(rows)} of {n_meta} positions have rollouts; model {model}")

    def er(errs):
        return 1000 * sum(errs) / len(errs) if errs else float("nan")

    by = defaultdict(list)       # (split, key) -> abs errors
    dec = defaultdict(list)      # decision -> [(1-ply eq, rollout eq)]
    prob_err = [0.0] * 5
    not_net0 = 0
    for m, p in rows:
        b = m["board"]
        ref = equity(p)
        not_net0 += strat.select_nn_idx(b) != 0
        e = strat.evaluate_board(b, m["pre"])
        err = abs(e["equity"] - ref)
        for i in range(5):
            prob_err[i] += abs(e["probs"][i] - p[i])
        by[("all", "all")].append(err)
        by[("pips", f"mover pips {m['bucket']}")].append(err)
        by[("gammons", "gammons in play" if p[1] + p[3] >= 0.01 else "no gammons")].append(err)
        by[("rank", f"1-ply rank {m['rank'] + 1}")].append(err)
        dec[(m["game"], m["hm"], m["bucket"])].append((e["equity"], ref))
    if not_net0:
        print(f"WARNING: {not_net0} benchmark boards do not route to net 00")

    losses, wrong = [], 0
    bucket_losses = defaultdict(list)
    for (_, _, bucket), cands in dec.items():
        if len(cands) < 2:
            continue
        pick = max(cands, key=lambda c: c[0])
        best = max(c[1] for c in cands)
        losses.append(best - pick[1])
        bucket_losses[bucket].append((best - pick[1], pick[1] < best))
        wrong += pick[1] < best

    order = {f"mover pips {b}": i for i, b in enumerate(BUCKETS)}
    n = len(rows)
    out = {
        "model": model, "purerace_weights": Path(paths[0]).name, "purerace_hidden": hidden[0],
        "benchmark": args.name, "positions": n,
        "er_1ply": round(er(by[("all", "all")]), 2),
        "prob_mae": dict(zip(("W", "Gw", "Bw", "Gl", "Bl"), (round(x / n, 4) for x in prob_err))),
        "splits": {f"{k[0]}: {k[1]}": {"n": len(v), "er": round(er(v), 2)}
                   for k, v in sorted(by.items(), key=lambda kv: (kv[0][0], order.get(kv[0][1], 0),
                                                                  kv[0][1]))
                   if k[0] != "all"},
        "decisions_scored": len(losses),
        "decision_loss_x1000": round(er(losses), 2),
        "decision_wrong_pct": round(100 * wrong / len(losses), 2) if losses else None,
        "decision_by_pips": {b: {"n": len(v), "loss_x1000": round(er([x[0] for x in v]), 2),
                                 "wrong_pct": round(100 * sum(x[1] for x in v) / len(v), 2)}
                             for b in BUCKETS if (v := bucket_losses[b])},
    }
    print(f"ER (1-ply): {out['er_1ply']:.2f}")
    print("mean |prob error|: " + "  ".join(f"{k} {v:.4f}" for k, v in out["prob_mae"].items()))
    for k, v in out["splits"].items():
        print(f"  {k:32s} n={v['n']:6d}  ER {v['er']:7.2f}")
    print(f"decisions with 2+ candidates: {len(losses)}; 1-ply pick loses "
          f"{out['decision_loss_x1000']:.2f} x1000 per decision vs the rollout-best candidate, "
          f"not the rollout-best in {out['decision_wrong_pct']}%")
    for b, v in out["decision_by_pips"].items():
        print(f"  mover pips {b:6s} n={v['n']:5d}  loss {v['loss_x1000']:5.2f} x1000, "
              f"not the rollout-best in {v['wrong_pct']}%")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
