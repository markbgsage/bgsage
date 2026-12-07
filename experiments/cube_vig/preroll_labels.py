"""Generate independent full-game cubeful and cubeless references for a frozen pre-roll draw.

cd bgsage
python experiments/cube_vig/preroll_labels.py logs/cube_vig_population_preroll/draw.jsonl logs/cube_vig_population_preroll/labels

The two policies use a common dice stream within a batch. Different batches
and different data partitions have independent seeds. Each row of labels.jsonl
corresponds to one drawn occurrence, including occurrences with the same state.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
# The legacy feature experiments default to their archived binary. This label
# protocol uses the current corrected engine, including next-roller cube timing.
os.environ.setdefault("BGSAGE_BUILD_DIR", str(REPO / "build"))
from population_rollouts import native, OWNERS, PRODUCTION_MODEL, default_weights, bearoff_db_path, sha, serialize


def now():
    return datetime.now(timezone.utc).isoformat()


def engine_config(args):
    return dict(n_trials=args.trials, truncation_depth=0, decision_ply=2, truncation_ply=2,
                late_ply=2, late_threshold=3, ultra_late_threshold=9999, cubeful_late_threshold=0,
                cubeful_trial_moves=True, enable_vr=True, parallelize_trials=True,
                n_threads=args.threads, move1_full_ply=True, target_se=0.)


def init_worker(config):
    global engine, db
    weights = default_weights()
    db = native.BearoffDB()
    if not db.load(bearoff_db_path()):
        raise RuntimeError("Unable to load bearoff database")
    depths = {k:native.TrialEvalConfig(ply=2) for k in ("checker","checker_late","cube","cube_late")}
    engine = native.create_rollout(weights.strategy_type, weights.weight_paths_list,
                                   weights.hidden_sizes_list, **config, **depths)
    native.rollout_set_bearoff_db(engine, db)


def run_batch(r, seed):
    start = time.perf_counter()
    engine.set_seed(seed)
    cf = engine.cube_decision(r["board"], r["cube_value"], OWNERS[r["owner"]],
                              jacoby=r["jacoby"], beaver=r["beaver"])
    # The binding applies the beaver factor to the reported negative DT even
    # when the root offer is illegal; its is_beaver flag is gated on legality.
    dt = float(cf["equity_dt"])
    if r["beaver"] and dt < 0:
        dt /= 2
    engine.set_seed(seed)
    # rollout_position accepts a previous mover's post-move board. The first
    # native half-move flips it, selects purely cubelessly and rolls the dice.
    # Its returned equity and probabilities belong to the previous mover.
    cl = engine.rollout_position(native.flip_board(r["board"]))
    data = dict(nd=float(cf["equity_nd"]),dt=dt,cl=-float(cl.equity),
                probs=list(native.invert_probs_py(cl.mean_probs)),
                cf_policy_cl=float(cf["cubeless_equity"]),
                native_nd_se=float(cf["equity_nd_se"]),native_dt_se=float(cf["equity_dt_se"]),
                native_cl_se=float(cl.std_error),native_cf_policy_cl_se=float(cf["cubeless_se"]),
                seed=seed,seconds=time.perf_counter()-start)
    if abs(value(action(r,data["nd"],dt),data["nd"],dt) - cf["optimal_equity"]) > 2e-5:
        raise ValueError("Native cube decision differs from branch reconstruction")
    if abs(data["cl"] - native.cubeless_equity(data["probs"])) > 2e-5:
        raise ValueError("Cubeless rollout has inconsistent probability and scalar perspectives")
    return data


def action(row, nd, dt):
    if not row["can_offer"]:
        return "nd"
    effective = min(dt, 2*dt) if row["beaver"] else dt
    if nd >= min(1.,effective):
        return "nd"
    if effective > 1:
        return "dp"
    return "beaver" if row["beaver"] and dt < 0 else "dt"


def value(decision, nd, dt):
    return {"nd":nd, "dp":1., "dt":dt, "beaver":2*dt}[decision]


def estimate(row, raw):
    nd,dt,cl = np.mean(raw,axis=0)
    a = action(row,nd,dt)
    cf = value(a,nd,dt)
    return np.array([cf,cl,cf-cl]), a


def summary(row, batches):
    raw = np.array([(b["nd"],b["dt"],b["cl"]) for b in batches])
    n = len(raw)
    nd, dt, cl = raw.mean(axis=0)
    (cf, _, vig), decision = estimate(row,raw)
    leave = np.array([estimate(row,np.delete(raw,i,axis=0))[0] for i in range(n)])
    se = np.sqrt((n-1)/n * np.sum((leave - leave.mean(axis=0))**2,axis=0))
    a,b = raw[::2],raw[1::2]
    val_a,choice_a = estimate(row,a)
    val_b,choice_b = estimate(row,b)
    # Select using one disjoint half, price the chosen action on the other.
    # Price the complete frozen response (including pass and beaver).
    nd_a,dt_a,_ = a.mean(axis=0)
    nd_b,dt_b,_ = b.mean(axis=0)
    cross = (value(choice_a,nd_b,dt_b) + value(choice_b,nd_a,dt_a))/2
    return dict(target_cf=cf,target_cl=cl,target_vig=vig,equity_nd=nd,
                equity_dt=dt if row["can_offer"] else None,equity_dp=1. if row["can_offer"] else None,
                cubeful_policy_cl=np.mean([b["cf_policy_cl"] for b in batches]),
                rollout_probs=np.mean([b["probs"] for b in batches],axis=0).tolist(),
                cf_se=se[0],cl_se=se[1],vig_se=se[2],
                root_action=decision,half_actions=[choice_a,choice_b],half_vigs=[val_a[2],val_b[2]],
                crossfit_cf=cross,crossfit_vig=cross-cl,
                paired_nd_cl_covariance_of_mean=np.cov(raw[:,0],raw[:,2],ddof=1)[0,1]/n,
                n_batches=n)


def key(row):
    if row["kind"] != "cube" or row["perspective"] != "pre_roll" or row["away1"] or row["away2"]:
        raise ValueError("Expected an unlimited pre-roll state")
    if row["can_offer"] != (row["owner"] != "opponent") or native.check_game_over(row["board"]):
        raise ValueError("Illegal pre-roll state")
    return hashlib.sha256(serialize([row["split"],row["board"],row["owner"],row["cube_value"],
                                      row["jacoby"],row["beaver"]]).encode()).hexdigest()


def write_atomic(path, content):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(content,encoding="utf-8",newline="\n")
    # Windows readers can briefly hold a handle that disallows replacement.
    # The SQLite checkpoint is already durable while this view is published.
    for attempt in range(100):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(0.2)


def run(args):
    if not hasattr(native, "post_move_cubeful_equity_1ply"):
        raise ValueError("Current corrected native engine required")
    rows = [json.loads(s) for s in args.draw.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(rows): raise ValueError("Duplicate occurrence ID")
    keys = [key(r) for r in rows]
    states = dict(zip(keys,rows))
    reps = {k:args.test_batches if r["split"]=="test" else args.batches for k,r in states.items()}
    cfg = default_weights()
    protocol = dict(schema=1,native_path=str(native.__file__),native_sha256=sha(native.__file__),
                    model=PRODUCTION_MODEL,weights={Path(p).name:sha(p) for p in cfg.weight_paths_list},
                    bearoff_sha256=sha(bearoff_db_path()),config=engine_config(args),early_late_checker_cube_ply=2,
                    seed=args.seed,batches=args.batches,test_batches=args.test_batches,
                    draw_sha256=sha(args.draw),generator_sha256=sha(__file__),
                    cubeless_reference="zero-branch full-game rollout on flipped board, signed to roller",
                    rule="pool ND, DT in current-cube units across reps; roller maximizes after opponent minimizes")
    args.out.mkdir(parents=True,exist_ok=True)
    store = sqlite3.connect(args.out/"batches.sqlite")
    store.execute("PRAGMA journal_mode=WAL")
    by_state = defaultdict(dict)
    with store:
        store.execute("CREATE TABLE IF NOT EXISTS manifest(protocol TEXT PRIMARY KEY, started TEXT)")
        store.execute("CREATE TABLE IF NOT EXISTS batches(state TEXT,rep INTEGER,payload TEXT,PRIMARY KEY(state,rep))")
        manifest = store.execute("SELECT * FROM manifest").fetchall()
        if not manifest: store.execute("INSERT INTO manifest VALUES (?,?)",(serialize(protocol),now()))
        elif len(manifest)!=1:
            raise ValueError("Ambiguous protocol")
        elif manifest[0][0]!=serialize(protocol):
            # Older publishers use the same trial generator and seed schedule.
            previous=json.loads(manifest[0][0])
            prior_publishers = {
                "d03bf71099a070b97505aed43e00971be972558ff69221b045c3697a9c24bb49",
                "59bab569168c0f53ecb74b0bd87a32574f7ad7b7e6ccdaedd30316e2650cd8d8",
            }
            if (previous.get("generator_sha256") not in prior_publishers
                    or dict(previous,generator_sha256=protocol["generator_sha256"])!=protocol):
                raise ValueError("Protocol mismatch: use a different output directory")
            protocol=previous
        started = store.execute("SELECT started FROM manifest").fetchone()[0]
        for k,i,payload in store.execute("SELECT state,rep,payload FROM batches"):
            by_state[k][i] = json.loads(payload)
    labels = {}
    def finish(k):
        if len(by_state[k])==reps[k]:
            labels[k] = summary(states[k],[by_state[k][i] for i in range(reps[k])])
    for k in list(by_state): finish(k)
    def export():
        counts = Counter()
        output = []
        for r,k in zip(rows,keys):
            if k in labels:
                counts[r["split"]]+=1
                output.append(serialize(dict(id=r["id"],split=r["split"],state_key=k,
                                             n_trials=reps[k]*args.trials,**labels[k])))
        write_atomic(args.out/"labels.jsonl","".join(s+"\n" for s in output))
        manifest = dict(protocol=protocol,publisher_sha256=sha(__file__),
                        created_utc=started,updated_utc=now(),
                        n_states=len(states),n_occurrences=len(rows),complete_states=len(labels),
                        completed_occurrences=dict(counts),completed_batches=sum(map(len,by_state.values())),
                        planned_batches=sum(reps.values()),workers=args.workers)
        write_atomic(args.out/"manifest.json",json.dumps(manifest,indent=2)+"\n")
        print(serialize({k:manifest[k] for k in ("updated_utc","complete_states","completed_occurrences",
                                                    "completed_batches","planned_batches")}),flush=True)
    last_export=time.monotonic()
    final_only = getattr(args, "final_only", False)
    if not final_only:
        export()
    completed = sum(map(len, by_state.values()))
    planned = sum(reps.values())
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(engine_config(args),)) as workers:
        jobs={}
        for k,r in states.items():
            for i in range(reps[k]):
                if i in by_state[k]: continue
                digest=hashlib.sha256(serialize([args.seed,k,i]).encode()).digest()
                seed=int.from_bytes(digest[:4],"big")
                jobs[workers.submit(run_batch,r,seed)]=(k,i)
        try:
            for future in as_completed(jobs):
                k,i=jobs[future]
                raw=future.result()
                with store:
                    store.execute("INSERT INTO batches VALUES(?,?,?)",(k,i,serialize(raw)))
                by_state[k][i]=raw
                finish(k)
                completed += 1
                if time.monotonic()-last_export >= 15:
                    if final_only:
                        print(serialize(dict(updated_utc=now(), completed_batches=completed,
                                             planned_batches=planned, complete_states=len(labels))), flush=True)
                    else:
                        export()
                    last_export=time.monotonic()
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    export()
    store.close()


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("draw",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--trials",type=int,default=144)
    ap.add_argument("--batches",type=int,default=4)
    ap.add_argument("--test-batches",type=int,default=8)
    ap.add_argument("--threads",type=int,default=9)
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--seed",type=int,default=710883976)
    ap.add_argument("--final-only",action="store_true", help="Checkpoint every batch in SQLite and publish JSON files once at completion.")
    args=ap.parse_args()
    if args.trials<36 or args.trials%36 or args.workers<1 or args.threads<1:
        ap.error("Require complete strata of 36 and positive worker and thread counts")
    if min(args.batches,args.test_batches)<2 or args.batches%2 or args.test_batches%2:
        ap.error("Require even replicate counts >=2 for disjoint half-batch diagnostics")
    run(args)

