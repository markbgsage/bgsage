# SPDX-License-Identifier: MPL-2.0
"""Compare Stage 13 cutoff changes on independent and paired-policy panels.

Use a fixed source directory for both builds. From the engine root, start with
the panel.json prepared by experiments/s13_split/benchmark.py in its default
log directory. This script never uses the checker suite's move labels as cube
values. The separate after-take reference estimates agreement with our full
rollout policy; XG is the external accuracy check. No engine output enters
selection of new positions. Keep the original s13_split_bench bg-reference
and new-{cube,checker,bg}-N results beside that panel, or evaluate the same
baseline on these panels again. Example commands, given those original files
and the e770af1 binary in logs/s13_split_bench/new:

    python experiments/s13_cutoff/benchmark.py prepare
    python experiments/s13_cutoff/benchmark.py prepare-reverse
    python experiments/s13_cutoff/benchmark.py prepare-deep
    python experiments/s13_cutoff/benchmark.py reference
    python experiments/s13_cutoff/benchmark.py nd
    python experiments/s13_cutoff/benchmark.py reverse
    python experiments/s13_cutoff/benchmark.py deep
    python experiments/s13_cutoff/benchmark.py evaluate --panels holdout reverse deep
    python experiments/s13_cutoff/benchmark.py evaluate --label test --build build --panels holdout bg cube checker reverse deep
    python experiments/s13_cutoff/benchmark.py summarize --label test --panels holdout bg cube checker reverse deep
    python experiments/s13_cutoff/benchmark.py timing --label test --build build --panels deep cube --threads 16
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
PREV = ROOT / "logs" / "s13_split_bench"
OUT = ROOT / "logs" / "s13_cutoff_bench"
MODEL = ROOT / "models" / "sl_s13_cubeful.dcfn"
FAMILIES = ("21", "31", "32", "41", "42", "43", "51", "52", "53", "54")
REPORTED = [0, 2, -2, -3, 2, 3, 3, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -2, -2, -2, -1, -1, -2, 0]


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def dump(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    previous = PREV / "panel.json"
    panel = json.loads(previous.read_text(encoding="utf8"))
    assert (len(panel["cube"]), len(panel["bg"]), len(panel["checker"])) == (282, 24, 48)
    used = {tuple(r["board"]) for name in ("cube", "bg", "checker") for r in panel[name]}
    assert tuple(REPORTED) not in used
    used.add(tuple(REPORTED))
    hashes = {"split": sha(previous), "weights": sha(MODEL)}
    holdout = []
    for family in FAMILIES:
        src = ROOT / "backgame_ref_positions" / "benchmark" / f"{family} backgame rollout.jsonl"
        hashes[family] = sha(src)
        candidates = {}
        for r in read(src):
            b = r["board"]
            if r["kind"] != "checker" or b[0] or b[25] or tuple(b) in used:
                continue
            if {i for i in range(1, 7) if b[i] <= -2} != set(map(int, family)):
                continue
            if any(sum(max(0, v * sign) for v in b) != 15 for sign in (-1, 1)):
                continue
            lead = -sum(v * (i if v > 0 else 25 - i) for i, v in enumerate(b))
            if lead <= 20:
                continue
            candidates[tuple(b)] = dict(key=r["key"], family=family, board=b, cube_value=1,
                                        cube_owner="centered", lead=lead)
        ordered = sorted(candidates.values(),
                         key=lambda x: hashlib.sha256(("cutoff-20261219/" + x["key"]).encode()).digest())
        assert len(ordered) >= 6
        for r in ordered[:6]:
            used.add(tuple(r["board"]))
            holdout.append(dict(r, seed=67191 + len(holdout)))
    assert len({r["key"] for r in holdout}) == len(holdout) == 60
    panel.update(holdout=holdout, hashes=hashes)
    dump(OUT / "panel.json", panel)
    print("Frozen panel", sha(OUT / "panel.json"))


def prepare_reverse(panel):
    """Select real redouble decisions from the same files, discarding all old labels."""
    used = {tuple(REPORTED)}
    for name in ("holdout", "bg", "cube", "checker"):
        used.update(tuple(r["board"]) for r in panel[name])
    used.update(tuple(-v for v in reversed(b)) for b in list(used))
    rows = []
    for family in FAMILIES:
        src = ROOT / "backgame_ref_positions" / "benchmark" / f"{family} backgame rollout.jsonl"
        assert sha(src) == panel["hashes"][family]
        candidates = {}
        for r in read(src):
            b = r["board"]
            if r["kind"] != "cube" or r["cube_owner"] != "player" or tuple(b) in used:
                continue
            if {25-i for i in range(19, 25) if b[i] >= 2} != set(map(int, family)):
                continue
            if sum(v * (i if v > 0 else 25-i) for i, v in enumerate(b)) <= 0:
                continue
            candidates[tuple(b)] = {k: r[k] for k in ("key", "board", "cube_value", "cube_owner")}
        ordered = sorted(candidates.values(),
                         key=lambda x: hashlib.sha256(("reverse-20261219/" + x["key"]).encode()).digest())
        assert len(ordered) >= 2
        for r in ordered[:2]:
            used.add(tuple(r["board"]))
            rows.append(dict(r, family=family, seed=72351 + len(rows)))
    assert len({r["key"] for r in rows}) == len(rows) == 20
    dump(OUT / "reverse.json", rows)
    print("Frozen reverse panel", sha(OUT / "reverse.json"))


def prepare_deep(panel):
    """Draw unused deep backgames by structure only, after the ten-family comparison."""
    used = {tuple(REPORTED)}
    for name in ("holdout", "bg", "cube", "checker", "reverse"):
        used.update(tuple(r["board"]) for r in panel[name])
    used.update(tuple(-v for v in reversed(b)) for b in list(used))
    import bgbot_cpp as cpp

    rows = []
    for family in ("21", "31", "32"):
        src = ROOT / "backgame_ref_positions" / "benchmark" / f"{family} backgame rollout.jsonl"
        assert sha(src) == panel["hashes"][family]
        candidates = {}
        for r in read(src):
            b = r["board"]
            if r["kind"] != "checker" or b[0] or b[25] or tuple(b) in used:
                continue
            if {i for i in range(1, 7) if b[i] <= -2} != set(map(int, family)):
                continue
            if cpp.backgame_category(b) != "deep" or cpp.massive_category(b):
                continue
            if any(sum(max(0, v * sign) for v in b) != 15 for sign in (-1, 1)):
                continue
            candidates[tuple(b)] = dict(key=r["key"], family=family, board=b, cube_value=1,
                                        cube_owner="centered")
        ordered = sorted(candidates.values(), key=lambda x: hashlib.sha256(
            ("deep-confirm-20261219/" + x["key"]).encode()).digest())
        for r in ordered[:12]:
            used.add(tuple(r["board"]))
            rows.append(dict(r, seed=85621 + len(rows)))
    assert len({r["key"] for r in rows}) == len(rows) == 36
    dump(OUT / "deep.json", rows)
    print(sha(OUT / "deep.json"))


def engine(build):
    sys.path[:0] = [str(build.resolve()), str(ROOT / "python")]
    import bgbot_cpp
    from bgsage import BgBotAnalyzer
    from bgsage.weights import PRODUCTION_MODEL
    binary = Path(bgbot_cpp.__file__).resolve()
    if binary.parent != build.resolve() or PRODUCTION_MODEL != "stage13":
        raise RuntimeError(f"Unexpected engine {binary} {PRODUCTION_MODEL}")
    print(binary, sha(binary), flush=True)
    return BgBotAnalyzer


def reference(analyzer, panel, threads, mode):
    """Use independent seed streams per board, paired between reference branches."""
    filename = {"reference": "holdout-reference", "nd": "holdout-nd",
                "reverse": "reverse-reference", "deep": "deep-reference"}
    rows = panel[mode if mode in ("reverse", "deep") else "holdout"]
    trials = 648 if mode == "reverse" else 1296
    with (OUT / f"{filename[mode]}.jsonl").open("x", encoding="utf8") as f:
        for i, rec in enumerate(rows, 1):
            a = analyzer(eval_level="rollout", n_trials=trials, truncation_depth=0, decision_ply=3,
                         late_ply=2, late_threshold=2, seed=rec["seed"], parallel_threads=threads)
            state = (2, "opponent") if mode == "reference" else (rec["cube_value"], rec["cube_owner"])
            result = a.cube_action(rec["board"], *state)
            row = dict(key=rec["key"], seed=rec["seed"])
            if mode in ("reverse", "deep"):
                scale = 2 if result.is_beaver else 1
                row.update(nd=result.equity_nd, nd_se=result.equity_nd_se,
                           dt=result.equity_dt / scale, dt_se=result.equity_dt_se / scale)
            elif mode == "nd":
                row.update(nd=result.equity_nd, se=result.equity_nd_se,
                           paired_dt=result.equity_dt / (2 if result.is_beaver else 1))
            else:
                row.update(dt=2 * result.equity_nd, se=2 * result.equity_nd_se)
            print(json.dumps(row), file=f, flush=True)
            if i % 6 == 0 or i == len(rows):
                print("reference", i, flush=True)


def prediction_path(label, name, level):
    return OUT / f"{label}-{name}-{level}.jsonl"


def aligned(path, rows):
    data = read(path)
    assert [x["key"] for x in data] == [x["key"] for x in rows], f"Panel mismatch: {path}"
    return data


def predictions(label, name, level, rows):
    # "new" in the split experiment is the e770af1 baseline for this one.
    path = prediction_path(label, name, level)
    if label == "baseline" and name in ("cube", "bg", "checker") and not path.exists():
        assert sha(PREV / "panel.json") == json.loads((OUT / "panel.json").read_text())["hashes"]["split"]
        path = PREV / f"new-{name}-{level}.jsonl"
    return aligned(path, rows)


def predict(a, row, name):
    b, cv, co = row["board"], row["cube_value"], row["cube_owner"]
    if name == "checker":
        best = a.checker_play(b, *row["dice"], cv, co).moves[0]
        return dict(key=row["key"], pick=best.board, equity=best.equity)
    c = a.cube_action(b, cv, co)
    return dict(key=row["key"], nd=c.equity_nd, dt=c.equity_dt, beaver=c.is_beaver,
                double=c.should_double, take=c.should_take)


def evaluate(analyzer, panel, args):
    for level in args.levels:
        a = analyzer(eval_level=f"truncated{level}", parallel_threads=args.threads, seed=42)
        for name in args.panels:
            path = prediction_path(args.label, name, level)
            with path.open("x", encoding="utf8") as f:
                for i, row in enumerate(panel[name], 1):
                    result = predict(a, row, name)
                    print(json.dumps(result), file=f, flush=True)
                    if i % 48 == 0 or i == len(panel[name]):
                        print(args.label, level, name, i, flush=True)


def references(panel, name):
    src = panel[name]
    if name == "bg":
        return aligned(PREV / "bg-reference.jsonl", src)
    if name in ("reverse", "deep"):
        data = aligned(OUT / f"{name}-reference.jsonl", src)
        assert all(x["seed"] == y["seed"] for x, y in zip(src, data))
        return [dict(x, **y) for x, y in zip(src, data)]
    if name != "holdout":
        return src
    dt = aligned(OUT / "holdout-reference.jsonl", src)
    nd_path = OUT / "holdout-nd.jsonl"
    nd = aligned(nd_path, src) if nd_path.exists() and len(read(nd_path)) == len(src) else None
    out = []
    for i, (r, v) in enumerate(zip(src, dt)):
        assert v["seed"] == r["seed"]
        row = dict(r, dt=v["dt"], dt_se=v["se"])
        if nd:
            assert nd[i]["seed"] == r["seed"] and abs(v["dt"] - nd[i]["paired_dt"]) < 1e-5
            row.update(nd=nd[i]["nd"], nd_se=nd[i]["se"])
        out.append(row)
    return out


def interval(delta, weights, refs, name):
    """Paired bootstrap by XG game, family-stratified board or development board."""
    rng = np.random.default_rng(191226)
    if name in ("holdout", "reverse", "deep"):
        ids = np.array([r["family"] for r in refs])
        groups = [np.flatnonzero(ids == f) for f in np.unique(ids)]
        draws = np.hstack([rng.choice(g, (4000, len(g))) for g in groups])
    else:
        keys = [r["key"] if name == "bg" else r["seed"] for r in refs]
        _, ids = np.unique(keys, return_inverse=True)
        delta = np.bincount(ids, weights=delta)
        weights = np.bincount(ids, weights=weights)
        draws = rng.integers(len(delta), size=(4000, len(delta)))
    return np.quantile(delta[draws].sum(1) / weights[draws].sum(1), [.025, .975]).tolist()


def summarize(panel, args):
    stats = {}
    for name in args.panels:
        refs = references(panel, name)
        for level in args.levels:
            pair = [predictions(label, name, level, refs) for label in ("baseline", args.label)]
            data = stats[f"{name}-{level}"] = dict(n=len(refs))

            def metric(key, score, weight=lambda r: 1):
                a, b = [np.array([score(x, r) for x, r in zip(rows, refs)]) for rows in pair]
                w = np.array([weight(r) for r in refs])
                data[key] = dict(baseline=a.sum()/w.sum(), candidate=b.sum()/w.sum(),
                                 delta=(b-a).sum()/w.sum(), ci=interval(b-a, w, refs, name),
                                 lower=int(sum(b < a)), higher=int(sum(b > a)))

            if name == "checker":
                def checker_error(x, r):
                    # Existing XG scorer charges worst rolled loss for an unmatched pick.
                    m = {tuple(p["board"]): p["equity"] for p in r["moves"]}
                    return 500 * (max(m.values()) - m.get(tuple(x["pick"]), min(m.values())))
                metric("checker_pr", checker_error)
                data["unmatched"] = [sum(all(p["board"] != x["pick"] for p in r["moves"])
                                         for x, r in zip(rows, refs)) for rows in pair]
                data["changed"] = sum(x["pick"] != y["pick"] for x, y in zip(*pair))
            else:
                def take(x):
                    # Undo uncapped automatic beavering for the ordinary take branch.
                    return x["dt"] / (2 if x["beaver"] else 1)
                metric("dt_mae", lambda x, r: abs(take(x) - r["dt"]))
                metric("dt_bias", lambda x, r: take(x) - r["dt"])
                if "nd" in refs[0]:
                    metric("nd_mae", lambda x, r: abs(x["nd"] - r["nd"]))
                    metric("nd_bias", lambda x, r: x["nd"] - r["nd"])
                data["max_nd_change"] = max(abs(x["nd"] - y["nd"]) for x, y in zip(*pair))
                data["max_dt_change"] = max(abs(take(x) - take(y)) for x, y in zip(*pair))
                if name in ("holdout", "reverse", "deep"):
                    if "nd" in refs[0]:
                        data["median_nd_ref_se"] = float(np.median([r["nd_se"] for r in refs]))
                    data["median_dt_ref_se"] = float(np.median([r["dt_se"] for r in refs]))
                    data["family_dt_mae"] = {
                        f: [np.mean([abs(take(x) - r["dt"]) for x, r in zip(rows, refs)
                                     if r["family"] == f]) for rows in pair] for f in sorted({r["family"] for r in refs})}
                if name == "cube":
                    def cube_error(x, r):
                        offer = min(r["dt"], 1.)
                        give = max(offer, r["nd"]) - (offer if x["double"] else r["nd"])
                        receive = (r["dt"] if x["take"] else 1.) - offer
                        return 500 * (give + r["has_take"] * receive)
                    metric("cube_pr", cube_error, lambda r: 1 + r["has_take"])
                    data["changed"] = [sum(x[k] != y[k] and (k == "double" or r["has_take"])
                                           for x, y, r in zip(*pair, refs)) for k in ("double", "take")]
            print(name, level, json.dumps(data))
    dump(OUT / f"{args.label}-summary.json", stats)


def timing_rows(rows, name, block, level):
    # Four disjoint blocks. Each holdout block samples one example per family.
    if name == "holdout":
        return rows[block::6]
    if name in ("reverse", "deep"):
        return rows[block::4]
    size = {"bg": (5, 3, 3), "cube": (48, 16, 10), "checker": (10, 5, 3)}[name][level - 1]
    return rows[size * block:size * (block + 1)]


def block(analyzer, panel, args):
    results = {}
    for level in args.levels:
        a = analyzer(eval_level=f"truncated{level}", parallel_threads=args.threads, seed=42)
        for name in args.panels:
            rows = panel[name]
            sample = timing_rows(rows, name, args.block, level)
            expected = {r["key"]: r for r in predictions(args.check, name, level, rows)}
            predict(a, rows[-1], name)
            wall = 0.
            for row in sample:
                t0 = time.perf_counter()
                result = predict(a, row, name)
                wall += time.perf_counter() - t0
                if not result.items() <= expected[row["key"]].items():
                    raise RuntimeError(f"Timed and accuracy results disagree: {row['key']}")
            results[f"{name}-{level}"] = dict(n=len(sample), ms=1000*wall/len(sample))
    dump(OUT / f"{args.label}.json", results)


def timing(args):
    results = {}
    for i in range(4):
        order = [("baseline", args.baseline), (args.label, args.build)]
        for label, build in order[::1 if i % 2 == 0 else -1]:
            key = f"{args.label}-time-{i}-{label}"
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "block",
                            "--block", str(i), "--build", str(build), "--label", key,
                            "--check", label, "--threads", str(args.threads), "--panels",
                            *args.panels, "--levels", *map(str, args.levels)], check=True)
            for k, v in json.loads((OUT / f"{key}.json").read_text()).items():
                group = results.setdefault(k, {"n": 0, "baseline": [], args.label: []})
                if label == "baseline":
                    group["n"] += v["n"]
                group[label].append(v["ms"])
    for k, v in results.items():
        old, new = np.array(v["baseline"]), np.array(v[args.label])
        v.update(baseline_ms=old.mean(), candidate_ms=new.mean(), ratio=new.mean()/old.mean(),
                 block_ratios=(new/old).tolist())
        print(k, v)
    dump(OUT / f"{args.label}-timing.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "reference", "nd", "prepare-reverse", "reverse",
                                         "prepare-deep", "deep",
                                         "evaluate", "summarize", "block", "timing"))
    parser.add_argument("--build", type=Path, default=PREV / "new")
    parser.add_argument("--threads", type=int, default=9)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--levels", type=int, nargs="+", choices=(1, 2, 3), default=[3])
    names = ["holdout", "bg", "cube", "checker"]
    parser.add_argument("--panels", nargs="+", choices=names + ["reverse", "deep"], default=names)
    parser.add_argument("--baseline", type=Path, default=PREV / "new")
    parser.add_argument("--block", type=int, choices=range(4), help=argparse.SUPPRESS)
    parser.add_argument("--check", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mode in ("timing", "summarize") and args.label == "baseline":
        parser.error("Set --label to the candidate name")
    OUT.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        cuda = Path(os.getenv("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1")) / "bin"
        handles = [os.add_dll_directory(str(d)) for d in (cuda, cuda / "x64") if d.is_dir()]
    if args.mode == "prepare":
        prepare()
        return
    panel = json.loads((OUT / "panel.json").read_text(encoding="utf8"))
    if sha(MODEL) != panel["hashes"]["weights"]:
        raise RuntimeError("Weights changed after freezing the panel")
    if args.mode == "prepare-reverse":
        prepare_reverse(panel)
        return
    for name in ("reverse", "deep"):
        if args.mode == name or name in args.panels or (name == "reverse" and args.mode == "prepare-deep"):
            panel[name] = json.loads((OUT / f"{name}.json").read_text(encoding="utf8"))
    if args.mode == "prepare-deep":
        engine(args.build)
        prepare_deep(panel)
        return
    if args.mode == "summarize":
        summarize(panel, args)
    elif args.mode == "timing":
        timing(args)
    elif args.mode == "block":
        block(engine(args.build), panel, args)
    elif args.mode == "evaluate":
        evaluate(engine(args.build), panel, args)
    else:
        reference(engine(args.build), panel, args.threads, args.mode)


if __name__ == "__main__":
    main()
