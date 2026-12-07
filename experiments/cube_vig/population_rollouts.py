"""Resumable fixed-budget, paired full-rollout labels for unlimited post-move events.

Example (from bgsage, use a new output directory for a different protocol):
    python experiments/cube_vig/population_rollouts.py logs/cube_vig_population/draw.jsonl logs/population_labels

The standard policy uses 3P early checkers, 2P late checkers after three
half-moves, and a 3P cube setting throughout (native 1P screen before escalation). It includes the full-strength second
reply. Four independent 1,296-path VR batches give 5,184 paths per state.
The 1P option is for timing or explicitly identified sensitivity work.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np

from features import REPO, PRODUCTION_MODEL, OWNERS, native
from bgsage.weights import default_weights, bearoff_db_path


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def serialize(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)


def state_key(r):
    if (r["perspective"] != "post_move" or r["kind"] != "checker" or r["away1"] or
            r["away2"] or r["is_crawford"] or r.get("max_cube_value", 0)):
        raise ValueError(f"Expected an uncapped unlimited checker endpoint: {r['id']}")
    cv = r["cube_value"]
    if r["owner"] not in OWNERS or cv < 1 or cv & (cv - 1):
        raise ValueError(f"Invalid cube in {r['id']}")
    if len(r["board"]) != 26 or native.check_game_over(r["board"]):
        raise ValueError(f"Expected a nonterminal 26-element board: {r['id']}")
    return hashlib.sha256(serialize([r.get("split"),r["board"],cv,r["owner"],r["jacoby"],r["beaver"]]).encode()).hexdigest()


def batch(engine, r, seed):
    # cube_decision on the flipped board exposes the same trial bundle used
    # by cubeful_evaluate_board, plus separate ND and DT branches. Keeping those
    # branches avoids choosing a different opening cube action for each batch.
    reversed_owner = {"centered":"centered", "player":"opponent", "opponent":"player"}[r["owner"]]
    engine.set_seed(seed)
    t = time.perf_counter()
    result = engine.cube_decision(native.flip_board(r["board"]), r["cube_value"], OWNERS[reversed_owner],
                                  jacoby=r["jacoby"], beaver=r["beaver"])
    # The native DT field includes a *second* doubling when a beaver is optimal.
    dt = float(result["equity_dt"]) / (2 if result["is_beaver"] else 1)
    data = dict(opponent_nd=float(result["equity_nd"]),opponent_forced_dt=dt,
                mover_cl=-float(result["cubeless_equity"]),
                mover_probs=list(native.invert_probs_py(result["probs"])),
                native_cl_se=float(result["cubeless_se"]),native_nd_se=float(result["equity_nd_se"]),
                native_reported_dt_se=float(result["equity_dt_se"]),
                native_mover_optimal=-float(result["optimal_equity"]),
                seed=seed,seconds=time.perf_counter()-t)
    if abs(pooled([data], r)[0] - data["native_mover_optimal"]) > 1e-5:
        raise ValueError("Pooled operator disagrees with native post-move optimal payoff")
    return data


def pooled(batches, r):
    nd, dt, cl = np.mean([(b["opponent_nd"], b["opponent_forced_dt"], b["mover_cl"])
                          for b in batches], axis=0)
    opponent_cf = nd
    if r["owner"] != "player":
        take_or_beaver = min(dt, 2*dt) if r["beaver"] else dt
        opponent_cf = max(nd, min(1., take_or_beaver))
    cf = float(-opponent_cf)
    return cf, float(cl), float(cf-cl)


def summarize(batches, r):
    cf, cl, vig = pooled(batches, r)
    n = len(batches)
    se = [None]*3
    if n > 1:
        # Jackknife the entire paired estimator, including the nonlinear choice
        # of opening action. With few replicates this is a rough MC uncertainty.
        leave_one = np.array([pooled(batches[:j]+batches[j+1:], r) for j in range(n)])
        se = list(np.sqrt((n-1)/n * ((leave_one - leave_one.mean(axis=0))**2).sum(axis=0)))
    return dict(target_cf=cf,target_cl=cl,target_vig=vig,
                cf_se=se[0],cl_se=se[1],vig_se=se[2],
                rollout_probs=np.mean([b["mover_probs"] for b in batches],axis=0).tolist())


def run(args):
    cfg = default_weights()
    dbpath = bearoff_db_path()
    db = native.BearoffDB()
    if not dbpath or not db.load(dbpath):
        raise RuntimeError("The full-rollout protocol requires the bearoff database")
    full = args.policy == "strong"
    config = dict(n_trials=args.trials,truncation_depth=0,decision_ply=3 if full else 1,
                  late_ply=2 if full else 1,late_threshold=3,ultra_late_threshold=9999,
                  cubeful_late_threshold=0,cubeful_trial_moves=True,enable_vr=True,
                  parallelize_trials=True,n_threads=args.threads,move1_full_ply=full,target_se=0.)
    depths = dict(checker=3 if full else 1,checker_late=2 if full else 1,
                  cube=3 if full else 1,cube_late=3 if full else 1)
    protocol = dict(schema=2,policy=args.policy,seed=args.seed,batches=args.batches,
                    rollout=config,trial_depths=depths,model=PRODUCTION_MODEL,native_sha256=sha(native.__file__),
                    weights={Path(p).name:sha(p) for p in cfg.weight_paths_list},
                    bearoff_sha256=sha(dbpath),sample_sha256=sha(args.draw),
                    labeler_sha256=sha(__file__))
    rows = [json.loads(s) for s in args.draw.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate event IDs")
    states = {}
    ids = []
    for r in rows:
        key = state_key(r)
        states.setdefault(key, r)
        ids.append(key)
    args.out.mkdir(parents=True,exist_ok=True)
    overrides = {name:native.TrialEvalConfig(ply=ply) for name,ply in depths.items()}
    engine = native.create_rollout(cfg.strategy_type,cfg.weight_paths_list,cfg.hidden_sizes_list,**config,**overrides)
    native.rollout_set_bearoff_db(engine, db)
    store = sqlite3.connect(args.out/"batches.sqlite",timeout=60)
    try:
        with store:
            store.execute("CREATE TABLE IF NOT EXISTS manifest(id INTEGER PRIMARY KEY, protocol TEXT, created_utc TEXT)")
            store.execute("CREATE TABLE IF NOT EXISTS batches(state TEXT, rep INTEGER, payload TEXT, PRIMARY KEY(state,rep))")
            store.execute("INSERT OR IGNORE INTO manifest VALUES(1,?,?)",
                          (serialize(protocol),datetime.now(timezone.utc).isoformat()))
            saved, created = store.execute("SELECT protocol,created_utc FROM manifest WHERE id=1").fetchone()
            if saved != serialize(protocol):
                raise ValueError("Sample or protocol differs from existing checkpoint")
        # Acquire before inference to ensure competing processes never run a
        # duplicate batch. One directory is a single sequential local run.
        for key in list(states)[:args.limit]:
            for rep in range(args.batches):
                with store:
                    store.execute("BEGIN IMMEDIATE")
                    if store.execute("SELECT 1 FROM batches WHERE state=? AND rep=?", (key,rep)).fetchone():
                        continue
                    seedhash = hashlib.sha256(serialize([args.seed,key,rep]).encode()).digest()
                    raw = batch(engine, states[key], int.from_bytes(seedhash[:4],"big") & 0x7fffffff)
                    store.execute("INSERT INTO batches VALUES(?,?,?)", (key,rep,serialize(raw)))
                    print(f"{states[key]['id']} batch {rep+1}/{args.batches} {raw['seconds']:.3f}s",flush=True)
        with store:
            store.execute("BEGIN IMMEDIATE")
            labels = {}
            for key in states:
                recs = [json.loads(v) for (v,) in store.execute(
                    "SELECT payload FROM batches WHERE state=? ORDER BY rep", (key,))]
                if len(recs) == args.batches:
                    labels[key] = summarize(recs, states[key])
            tmp = args.out/"labels.jsonl.tmp"
            with tmp.open("w",encoding="utf-8",newline="\n") as out:
                for r,key in zip(rows,ids):
                    if key in labels:
                        out.write(serialize(dict(id=r["id"], split=r.get("split"), state_key=key, **labels[key]))+"\n")
            tmp.replace(args.out/"labels.jsonl")
            meta = dict(protocol=protocol,created_utc=created,export_utc=datetime.now(timezone.utc).isoformat(),
                        sample_rows=len(rows),sample_states=len(states),completed_states=len(labels),
                        completed_rows=sum(k in labels for k in ids),n_trials_per_state=args.batches*args.trials)
            tmp = args.out/"manifest.json.tmp"
            tmp.write_text(json.dumps(meta,indent=2),encoding="utf-8")
            tmp.replace(args.out/"manifest.json")
    finally:
        store.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("draw",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--policy",choices=("strong","1p"),default="strong")
    ap.add_argument("--trials",type=int,default=1296,help="Fixed trials in each independent VR batch")
    ap.add_argument("--batches",type=int,default=4)
    ap.add_argument("--threads",type=int,default=16)
    ap.add_argument("--seed",type=int,default=12072026)
    ap.add_argument("--limit",type=int,help="Process at most the first N distinct states (resume-safe)")
    args = ap.parse_args()
    if args.trials < 1 or args.batches < 1 or args.threads < 1 or (args.limit is not None and args.limit < 0):
        ap.error("Trials, batches and threads must be positive; limit must be nonnegative")
    run(args)
