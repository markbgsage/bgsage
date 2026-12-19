# SPDX-License-Identifier: MPL-2.0
"""Compare two Stage 13 builds on fixed XG and after-take references.

Run prepare once with the local XG cache available. Then run evaluate on
each build, reference on the old one, and summarize. Timing alternates
separate processes with identical work. The scratch directory is ignored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "logs" / "s13_split_bench"
PANELS = ("cube", "bg", "checker")
HERE = Path(__file__).resolve()
THREADS = 16


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]


def emit(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=1)
        stream.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    sys.path.insert(0, str(ROOT / "scripts"))
    import benchmark_money as bm
    import score_backgame_pr as bg

    data = {r["key"]: r for r in bm._read_dataset(bm.DEFAULT_DATASET)["decisions"]}
    cache = bm.DEFAULT_DATASET.parent / "xg_results" / "rollout.jsonl"
    cubes, checks = [], []
    for x in lines(cache):
        d = data[x["key"]]
        assert x["board"] == d["board"] and x["kind"] == d["kind"]
        assert d["seed"] == x["source"]["seed"]
        assert sorted(x.get("dice") or []) == sorted(d.get("dice") or [])
        r = {k: d[k] for k in ("key", "seed", "board", "cube_value", "cube_owner")}
        if x["kind"] == "cube":
            assert x["eval_level"] == "rollout" and not x["is_beaver"]
            assert x["trials_nd"] > 0 and x["trials_dt"] > 0
            assert x["equity_dp"] == 1 and d["has_double"]
            cubes.append(dict(r, has_take=d["has_take"], nd=x["equity_nd"], dt=x["equity_dt"]))
        else:
            rolled = [m for m in x["moves"] if m["eval_level"] == "rollout"]
            if len(rolled) >= 2:
                checks.append(dict(r, dice=x["dice"], moves=rolled))

    rng = np.random.default_rng(20261219)
    rng.shuffle(cubes)
    rng.shuffle(checks)
    # Rescore these different synthetic cube states separately. The original
    # checker-play reference values do not describe a centered cube decision.
    candidates = [r for r in bg.load_reference("32 backgame", None) if r["kind"] == "checker"
                  and r["board"][2] <= -2 and r["board"][3] <= -2
                  and r["board"][0] == r["board"][25] == 0]
    rng.shuffle(candidates)
    unique = list({tuple(r["board"]): r for r in candidates}.values())
    back = [dict(key=r["key"], board=r["board"], cube_value=1, cube_owner="centered")
            for r in unique[:24]]
    panel = dict(cube=cubes, checker=checks[:48], bg=back, xg_sha256=digest(cache))
    for name in PANELS:
        assert len({r["key"] for r in panel[name]}) == len(panel[name])
        print(name, len(panel[name]))
    emit(OUT / "panel.json", panel)


def get_analyzer(build):
    sys.path[:0] = [str(build.resolve()), str(ROOT / "python")]
    import bgbot_cpp
    from bgsage import BgBotAnalyzer
    from bgsage.weights import PRODUCTION_MODEL

    binary = Path(bgbot_cpp.__file__).resolve()
    assert binary.parent == build.resolve() and PRODUCTION_MODEL == "stage13"
    print(binary, digest(binary), flush=True)
    return BgBotAnalyzer


def score(a, r, name):
    b, cv, co = r["board"], r["cube_value"], r["cube_owner"]
    t = time.perf_counter()
    if name == "checker":
        move = a.checker_play(b, *r["dice"], cv, co).moves[0]
        out = dict(key=r["key"], pick=move.board, equity=move.equity)
    else:
        c = a.cube_action(b, cv, co)
        out = dict(key=r["key"], nd=c.equity_nd, dt=c.equity_dt,
                   beaver=c.is_beaver, double=c.should_double, take=c.should_take)
    out["elapsed"] = time.perf_counter() - t
    return out


def run(build, label, mode, block_index):
    analyzer = get_analyzer(build)
    panel = json.loads((OUT / "panel.json").read_text(encoding="utf8"))
    if mode == "reference":
        # Full rollouts of the accepted double only, with fresh dice.
        a = analyzer(eval_level="rollout", parallel_threads=THREADS, seed=9741, n_trials=1296,
                     decision_ply=3, late_ply=2, late_threshold=2, truncation_depth=0)
        with (OUT / "bg-reference.jsonl").open("x", encoding="utf8") as out:
            for r in panel["bg"]:
                c = a.cube_action(r["board"], 2, "opponent")
                print(json.dumps(dict(key=r["key"], dt=2*c.equity_nd,
                                      se=2*c.equity_nd_se)), file=out, flush=True)
        return
    for level in (1, 2, 3):
        a = analyzer(eval_level=f"truncated{level}", parallel_threads=THREADS)
        for name in PANELS:
            rows = panel[name]
            if mode == "standalone":
                if name == "checker":
                    continue
                rows = [dict(r, cube_owner="opponent", cube_value=2*r["cube_value"])
                        for r in rows]
            if mode == "block":
                # Keep the warm-up outside the timed sample. Each pair gets
                # an identical rotating slice of the frozen permutation.
                score(a, rows[-1], name)
                count = {"cube": (48, 16, 10), "checker": (10, 5, 3), "bg": (5, 3, 2)}
                n = count[name][level - 1]
                rows = rows[n*block_index:n*(block_index+1)]
                assert len(rows) == n
            path = OUT / f"{label}-{name}-{level}.jsonl"
            t0 = time.perf_counter()
            with path.open("x", encoding="utf8") as out:
                for i, r in enumerate(rows, 1):
                    print(json.dumps(score(a, r, name)), file=out, flush=True)
                    if i % 64 == 0 or i == len(rows):
                        print(label, name, level, i, round(time.perf_counter() - t0, 2), flush=True)


def read(label, name, level):
    return lines(OUT / f"{label}-{name}-{level}.jsonl")


def validate_timing_rows(measured, records):
    index = {r["key"]: r for r in records}
    largest = 0
    changed = 0
    for row in measured:
        original = index[row["key"]]
        for key in ("nd", "dt", "equity"):
            if key in row:
                largest = max(largest, abs(row[key] - original[key]))
        changed += any(row.get(k) != original.get(k) for k in ("double", "take", "beaver", "pick"))
    return dict(changed=changed, max_diff=largest)


def timing(old, new, label, check):
    results = []
    for i in range(4):
        for tag, build in ([("old", old), ("new", new)][::1 if i % 2 == 0 else -1]):
            key = f"{label}-{tag}-{i}"
            subprocess.run([sys.executable, "-B", str(HERE), "block",
                            "--build", str(build), "--label", key, "--block-index", str(i)], check=True)
            for name in PANELS:
                for level in (1, 2, 3):
                    rows = read(key, name, level)
                    verify = {}
                    if check:
                        records = read("old" if tag == "old" else check, name, level)
                        verify = validate_timing_rows(rows, records)
                    results.append(dict(run=i, tag=tag, name=name, level=level, n=len(rows),
                                        ms=np.mean([r["elapsed"] for r in rows])*1000, **verify))
    emit(OUT / f"{label}-times.json", results)
    if check:
        print("Changed choices", sum(r["changed"] for r in results),
              "max equity difference", max(r["max_diff"] for r in results))
    for name in PANELS:
        for level in (1, 2, 3):
            old_ms, new_ms = [np.array([r["ms"] for r in results if r["name"] == name
                              and r["level"] == level and r["tag"] == tag]) for tag in ("old", "new")]
            print(name, level, old_ms.mean(), new_ms.mean(), new_ms.mean()/old_ms.mean(),
                  "paired ratios", np.round(new_ms/old_ms, 3))


def interval(a, b, groups, weights):
    # Paired, source-game bootstrap. Reference noise is not resampled.
    _, ids = np.unique(groups, return_inverse=True)
    diffs = np.bincount(ids, weights=b-a)
    counts = np.bincount(ids, weights=weights)
    draw = np.random.default_rng(131219).integers(len(diffs), size=(4000, len(diffs)))
    return np.quantile(diffs[draw].sum(1) / counts[draw].sum(1), [.025, .975]).tolist()


def summarize(old, new):
    panel = json.loads((OUT / "panel.json").read_text(encoding="utf8"))
    stats = {}
    for name in PANELS:
        refs = panel[name]
        if name == "bg":
            refs = lines(OUT / "bg-reference.jsonl")
        keys = [r["key"] for r in refs]
        for level in (1, 2, 3):
            pair = [read(tag, name, level) for tag in (old, new)]
            assert all([r["key"] for r in rows] == keys for rows in pair)
            out = stats[f"{name}-{level}"] = dict(n=len(refs))

            def metric(key, f, weight=lambda r: 1):
                a, b = [np.array([f(x, r) for x, r in zip(rows, refs)]) for rows in pair]
                w = np.array([weight(r) for r in refs])
                out[key] = dict(before=a.sum()/w.sum(), after=b.sum()/w.sum(),
                                change=(b-a).sum()/w.sum())
                if name != "bg":
                    out[key]["interval"] = interval(a, b, [r["seed"] for r in refs], w)

            if name == "checker":
                def regret(x, r):
                    m = {tuple(p["board"]): p["equity"] for p in r["moves"]}
                    # Same conservative unmatched-pick charge as benchmark_pr_xg_reference_all.
                    return 500*(max(m.values()) - m.get(tuple(x["pick"]), min(m.values())))
                covered = [[any(p["board"] == x["pick"] for p in r["moves"])
                            for x, r in zip(rows, refs)] for rows in pair]
                both = np.logical_and(*covered)
                out["unmatched"] = [len(refs)-sum(matches) for matches in covered]
                out["jointly_covered"] = int(both.sum())
                out["covered_pr"] = [np.mean([regret(x, r) for x, r, ok in zip(rows, refs, both)
                                              if ok]) for rows in pair]
                out["changes"] = sum(x["pick"] != y["pick"] for x, y in zip(*pair))
                metric("pr", regret)
            else:
                def take(x):
                    return x["dt"] / (2 if x["beaver"] else 1)
                metric("dt_mae", lambda x, r: abs(take(x)-r["dt"]))
                metric("dt_bias", lambda x, r: take(x)-r["dt"])
                out["max_nd_change"] = max(abs(x["nd"]-y["nd"]) for x, y in zip(*pair))
                post = read("taken", name, level)
                assert [r["key"] for r in post] == keys
                out["max_standalone_diff"] = [
                    max(abs(take(x) - 2*y["nd"]) for x, y in zip(rows, post))
                    for rows in pair
                ]
                if name == "cube":
                    metric("nd_mae", lambda x, r: abs(x["nd"]-r["nd"]))

                    def regret(x, r):
                        offer = min(r["dt"], 1.)
                        give = max(offer, r["nd"]) - (offer if x["double"] else r["nd"])
                        receive = (r["dt"] if x["take"] else 1.) - offer
                        return 500*(give + r["has_take"]*receive)
                    metric("pr", regret, lambda r: 1 + r["has_take"])
                    out["changed"] = [sum(x[k] != y[k] and (k == "double" or r["has_take"])
                                      for x, y, r in zip(*pair, refs)) for k in ("double", "take")]
            print(name, level, out)
    emit(OUT / f"{old}-{new}-summary.json", stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("prepare", "evaluate", "reference", "standalone",
                                     "timing", "block", "summarize"))
    ap.add_argument("--build", type=Path, default=ROOT / "build")
    ap.add_argument("--baseline", type=Path, default=OUT / "old")
    ap.add_argument("--label", default="new")
    ap.add_argument("--before", default="old")
    ap.add_argument("--check", help="check timing outputs against a saved candidate evaluation label")
    ap.add_argument("--block-index", type=int, choices=range(4), default=0)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if os.name == "nt":
        cuda = Path(os.getenv("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1")) / "bin"
        handles = [os.add_dll_directory(str(d)) for d in (cuda, cuda / "x64") if d.is_dir()]
    if args.mode == "prepare":
        prepare()
    elif args.mode == "timing":
        timing(args.baseline, args.build, args.label, args.check)
    elif args.mode == "summarize":
        summarize(args.before, args.label)
    else:
        run(args.build, "taken" if args.mode == "standalone" else args.label, args.mode, args.block_index)
