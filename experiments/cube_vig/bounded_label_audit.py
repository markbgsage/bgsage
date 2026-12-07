"""Compare original 576-trial reference labels with same-seed bounded S11R2 replays.

Run with Python 3.14 from the engine checkout:
    python experiments/cube_vig/bounded_label_audit.py prepare
    python experiments/cube_vig/bounded_label_audit.py replay archived
    python experiments/cube_vig/bounded_label_audit.py replay bounded
    python experiments/cube_vig/bounded_label_audit.py report
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

from preroll_sample_audit import race

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "logs/cube_vig_population_large"
OUT = REPO / "logs/cube_vig_population_bounded/label_audit"
SIZES = {"train": 60, "validation": 12, "test": 24}
FOCAL = "large-test/1167/turn/83/cube"
SELECTION = "board-projection-paired-rollout-audit-v1"
OLD = REPO / "logs/cube_vig_population_preroll/native"
FROZEN_SHA = "a11a9f77404c61308553728d36a94099632c6c4405948891b8b875a48762fd50"
BOUNDED_SHA = "e5644b535320afbfec6ab1b7f2248d615e22af30caa3714e2470bf6ab2ac44c6"


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def stat(x):
    arr = np.array(x, dtype=float)
    a = np.abs(arr)
    return dict(n=len(arr), mean=float(arr.mean()), mae=float(a.mean()), rms=float(np.sqrt(np.mean(arr**2))),
                median_abs=float(np.median(a)), p90_abs=float(np.quantile(a, .9)),
                p95_abs=float(np.quantile(a, .95)), max_abs=float(a.max()),
                above_1e_6=int(sum(a > 1e-6)), above_0_005=int(sum(a > .005)), above_0_01=int(sum(a > .01)))


def final_projection(board, probs):
    p, g, b, l, k = probs
    p = min(1., max(0., p))
    g = min(p, max(0., g))
    b = min(g, max(0., b))
    l = min(1. - p, max(0., l))
    k = min(l, max(0., k))
    if board[25] + sum(max(0, x) for x in board[1:25]) < 15:
        l = k = 0.
    if board[0] + sum(max(0, -x) for x in board[1:25]) < 15:
        g = b = 0.
    if race(board):
        if not any(x > 0 for x in board[19:25]):
            k = 0.
        if not any(x < 0 for x in board[1:7]):
            b = 0.
    return [p, g, b, l, k]


def project_cl(row, batch):
    bounded = final_projection(row["board"], batch["probs"])
    if bounded == batch["probs"]:
        return batch["cl"]
    p, g, b, l, k = bounded
    return 2*p - 1 + g + b - l - k


def aggregate(row, batches):
    nd, dt, cl = (float(np.mean([b[k] for b in batches])) for k in ("nd", "dt", "cl"))
    offered = min(1., dt, 2*dt)
    cf = max(nd, offered) if row["can_offer"] else nd
    return dict(cl=cl, cf=cf, vig=cf-cl, nd=nd, dt=dt, double=row["can_offer"] and offered > nd)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    panels, projection = [], {}
    all_shifts = []
    source = {}
    for split, size in SIZES.items():
        directory = RUN / split
        path = directory / "dataset.jsonl"
        data = [json.loads(line) for line in path.open()]
        source[split] = sha(path)
        protocol = json.loads((directory / "labels/manifest.json").read_bytes())["protocol"]
        by_state = defaultdict(dict)
        dbpath = directory / "labels/batches.sqlite"
        with sqlite3.connect(dbpath.resolve().as_uri()+"?mode=ro", uri=True) as db:
            for key, rep, payload in db.execute("select state,rep,payload from batches"):
                by_state[key][rep] = json.loads(payload)
        scored = []
        for row in data:
            key = row["state_key"]
            batches = [by_state[key][rep] for rep in range(4)]
            orig = aggregate(row, batches)
            if max(abs(orig[k]-row["target_"+k]) for k in ("cf", "cl", "vig")) > 1e-8:
                raise ValueError(f"Archive reconstruction mismatch: {row['id']}")
            shift = np.mean([project_cl(row, b) - b["cl"] for b in batches])
            scored.append((row, float(shift)))
        ordered = sorted(scored, key=lambda pair: hashlib.sha256((SELECTION+pair[0]["id"]).encode()).digest())
        selected = [(r, delta, "representative") for r, delta in ordered[:size]]
        # Keep targeted cases separate from the probability sample's statistics.
        extras = []
        focal = [(r,d) for r,d in scored if r["id"] == FOCAL]
        extras.extend((r,d,"focal") for r,d in focal)
        for predicate, category in ((lambda r:race(r["board"]), "race_stress"),
                                    (lambda r:True, "projection_stress")):
            stress = sorted(((r,d) for r,d in scored if predicate(r)), key=lambda pair: -abs(pair[1]))
            chosen = {r["state_key"] for r,d,c in selected + extras}
            for r, d in stress:
                if r["state_key"] not in chosen:
                    extras.append((r,d,category))
                    break
        for r, d, category in selected + extras:
            key = r["state_key"]
            raw = [by_state[key][i] for i in range(4)]
            for i, b in enumerate(raw):
                digest = hashlib.sha256(json.dumps([protocol["seed"],key,i],separators=(",",":")).encode()).digest()
                if int.from_bytes(digest[:4],"big") != b["seed"]:
                    raise ValueError("Archived seed mismatch")
            panels.append(dict(row={k:r[k] for k in ("id","board","can_offer","cube_value","owner","beaver",
                                                "jacoby","network","state_key","split","vig_se")},
                               category=category, published=raw, clamp_only_cl_shift=d))
        shifts = [d for r,d in scored]
        projection[split] = stat(shifts)
        all_shifts.extend(shifts)
    write(OUT/"panel.json", dict(tag=SELECTION, input_sha256=source, panel=panels))
    write(OUT/"per_batch_projection.json", dict(units="original cube, new minus archived CL; vig change = -CL change",
                  all=stat(all_shifts), by_split=projection))
    print(f"Prepared {len(panels)} occurrences for four-batch paired rerolls.", flush=True)


def init(build, threads):
    os.environ["BGSAGE_BUILD_DIR"] = str(build)
    import preroll_labels as labels
    from bgsage.weights import default_weights, bearoff_db_path
    ref = json.loads((RUN/"validation/labels/manifest.json").read_bytes())["protocol"]
    if Path(labels.native.__file__).resolve().parent != build.resolve():
        raise ValueError(f"Incorrect native module: {labels.native.__file__}")
    if ({Path(p).name:sha(Path(p)) for p in default_weights().weight_paths_list} != ref["weights"]
            or sha(Path(bearoff_db_path())) != ref["bearoff_sha256"]):
        raise ValueError("Reference weights or database differ")
    labels.init_worker(dict(ref["config"], n_threads=threads))


def play(panel):
    import preroll_labels as labels
    return [labels.run_batch(panel["row"], raw["seed"]) for raw in panel["published"]]


def replay(mode, workers, threads):
    build = OLD if mode=="archived" else OUT.parent/"native"
    binary = next(build.glob("bgbot_cpp.cp314-*.pyd"))
    binary_hash = sha(binary)
    if binary_hash != {"archived": FROZEN_SHA, "bounded": BOUNDED_SHA}[mode]:
        raise ValueError("Native signature inconsistent with replay mode")
    panel_path = OUT/"panel.json"
    panel = json.loads(panel_path.read_bytes())["panel"]
    directory = OUT / mode
    directory.mkdir(exist_ok=True)
    manifest = dict(native_sha256=binary_hash, panel_sha256=sha(panel_path), threads=threads)
    mf = directory/"identity.json"
    if mf.exists() and json.loads(mf.read_bytes()) != manifest:
        raise ValueError(f"Replay identity changed: {mf}")
    write(mf, manifest)
    tasks = {p["row"]["state_key"]:p for p in panel}
    with ProcessPoolExecutor(workers, initializer=init, initargs=(build, threads)) as pool:
        futures = {pool.submit(play,p):key for key,p in tasks.items() if not (directory/(key+".json")).exists()}
        for i, f in enumerate(as_completed(futures), 1):
            write(directory/(futures[f]+".json"), f.result())
            if i%20==0 or i==len(futures):
                print(f"{mode}: {i}/{len(futures)} new states", flush=True)


def report():
    panel = json.loads((OUT/"panel.json").read_bytes())["panel"]
    pairs = []
    errors = []
    prob_residual = []
    equity_residual = []
    for p in panel:
        row = p["row"]
        key = row["state_key"]
        old, new = (json.loads((OUT/m/(key+".json")).read_bytes()) for m in ("archived","bounded"))
        for i,(a,b,c) in enumerate(zip(old, new, p["published"], strict=True)):
            if a["seed"] != b["seed"] or b["seed"] != c["seed"]:
                raise ValueError(f"Seed mismatch {key}/{i}")
            errors.append(max(abs(a[k]-c[k]) for k in ("nd","dt","cl")))
            bounded = final_projection(row["board"], b["probs"])
            prob_residual.append(max(abs(x-y) for x,y in zip(bounded,b["probs"])))
            win, gw, bw, gl, bl = b["probs"]
            equity_residual.append(abs(b["cl"] - (2*win-1 + gw+bw-gl-bl)))
        a, b, published = [aggregate(row,x) for x in (old,new,p["published"])]
        shift = float(np.mean([project_cl(row,r) - r["cl"] for r in old]))
        # The same-platform archived reroll isolates the effect of the engine update.
        # Subtracting its estimated final projection leaves in-game evaluator changes,
        # their interactions with the final projection and float roundoff.
        pairs.append(dict(id=row["id"], split=row["split"], category=p["category"], race=race(row["board"]),
            old=a, new=b, published=published, archived_vig_se=row["vig_se"], clamp_only_cl_shift=p["clamp_only_cl_shift"],
            replay_clamp_only_cl_shift=shift, remaining_cl_shift=b["cl"]-a["cl"]-shift,
            remaining_vig_shift=b["vig"]-a["vig"]+shift,
            delta={k:b[k]-a[k] for k in ("cl","cf","vig","nd","dt")}))
    results = {}
    uniform = [p for p in pairs if p["category"]=="representative"]
    for name, records in [("representative",uniform), *((s, [p for p in uniform if p["split"]==s]) for s in SIZES),
                          ("representative_race",[p for p in uniform if p["race"]]),
                          ("representative_contact",[p for p in uniform if not p["race"]]),
                          ("targeted", [p for p in pairs if p["category"]!="representative"])]:
        if records:
            results[name] = {k:stat([p["delta"][k] for p in records]) for k in ("vig","cl","cf","nd","dt")}
            results[name]["changed_double_decisions"] = sum(p["new"]["double"] != p["old"]["double"] for p in records)
            results[name]["archived_vig_se_rms"] = float(np.sqrt(np.mean([p["archived_vig_se"]**2 for p in records])))
            results[name]["replay_vs_published_vig"] = stat([p["old"]["vig"]-p["published"]["vig"] for p in records])
            results[name]["new_vs_published_vig"] = stat([p["new"]["vig"]-p["published"]["vig"] for p in records])
            for k in ("remaining_cl_shift","remaining_vig_shift"):
                results[name][k] = stat([p[k] for p in records])
    identities = {m:json.loads((OUT/m/"identity.json").read_bytes()) for m in ("archived","bounded")}
    if max(prob_residual)>2e-7 or max(equity_residual)>2e-5:
        raise ValueError(f"Rebuilt output failed board/probability checks: {max(prob_residual)}, {max(equity_residual)}")
    write(OUT/"audit.json", dict(panel_sha256=sha(OUT/"panel.json"), identities=identities,
          archived_replay_max_field_error_per_batch=stat(errors), per_group=results,
          rebuilt_max_bound_residual=max(prob_residual), rebuilt_max_cl_probability_residual=max(equity_residual),
          projection_only=json.loads((OUT/"per_batch_projection.json").read_bytes()), pairs=pairs))
    print(json.dumps(results["representative"]["vig"],indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("replay")
    r.add_argument("mode",choices=("archived","bounded"))
    r.add_argument("--workers",type=int,default=4)
    r.add_argument("--threads",type=int,default=6)
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command=="prepare":
        prepare()
    elif args.command=="replay":
        replay(args.mode,args.workers,args.threads)
    else:
        report()
