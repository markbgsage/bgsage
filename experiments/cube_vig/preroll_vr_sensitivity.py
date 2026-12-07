"""Training-only common-dice sensitivity of separate full-rollout references to VR."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3

import numpy as np

import preroll_labels as labels


def estimate_pair(row, on, off):
    est_on, a = labels.estimate(row,on)
    est_off, b = labels.estimate(row,off)
    return est_on-est_off, a, b


def run(frame, directory, count, threads):
    meta = json.loads((directory/"manifest.json").read_text())
    protocol = meta["protocol"]
    config = dict(protocol["config"],enable_vr=False,n_threads=threads)
    labels.init_worker(config)
    rows = [json.loads(s) for s in frame.read_text().splitlines() if s.strip()]
    distinct={}
    for r in rows:
        if r["split"]=="train" and labels.key(r) not in distinct:
            distinct[labels.key(r)]=r
        if len(distinct)>=count: break
    source=sqlite3.connect(directory/"batches.sqlite")
    n=protocol["batches"]
    results=[]
    for k,row in distinct.items():
        found=[json.loads(x) for _,x in source.execute(
            "SELECT rep,payload FROM batches WHERE state=? ORDER BY rep",(k,))]
        if len(found)!=n: raise ValueError("Await VR-on primary replicates")
        no_vr=[labels.run_batch(row,p["seed"]) for p in found]
        def arr(xs): return np.array([[x["nd"],x["dt"],x["cl"]] for x in xs])
        on,off=arr(found),arr(no_vr)
        diff,a,b=estimate_pair(row,on,off)
        leave=np.array([estimate_pair(row,np.delete(on,i,axis=0),np.delete(off,i,axis=0))[0] for i in range(n)])
        paired_se=np.sqrt((n-1)/n*np.sum((leave-leave.mean(axis=0))**2,axis=0))
        results.append(dict(id=row["id"],group=row["group"],state_key=k,route=row["network"],
                            on_minus_off=diff.tolist(),paired_mc_se=paired_se.tolist(),
                            on_action=a,off_action=b,on=on.tolist(),off=off.tolist(),
                            seeds=[p["seed"] for p in found]))
        print(row["id"],flush=True)
    source.close()
    rng=np.random.default_rng(12831)
    groups=defaultdict(list)
    for r in results: groups[r["group"]].append(r["on_minus_off"])
    clusters=list(groups.values())
    boots=np.array([np.concatenate([clusters[i] for i in rng.integers(0,len(clusters),len(clusters))]).mean(axis=0)
                    for _ in range(2000)])
    delta=np.array([r["on_minus_off"] for r in results])
    se=np.array([r["paired_mc_se"] for r in results])
    summary=dict(selection="First distinct training states in blinded draw order",count=len(results),
                 n_games=len(clusters),units=["CF","CL","vig"],magnitude="VR enabled minus disabled",
                 means=delta.mean(axis=0).tolist(),rms=np.sqrt(np.mean(delta**2,axis=0)).tolist(),
                 paired_mc_se_of_means=(np.sqrt(np.sum(se**2,axis=0))/len(results)).tolist(),
                 paired_game_bootstrap_95=np.quantile(boots,[.025,.975],axis=0).tolist(),
                 changed_root_action=sum(r["on_action"]!=r["off_action"] for r in results))
    out=dict(summary=summary,protocol=protocol,vr_off_config=config,rows=results)
    labels.write_atomic(directory/"vr_sensitivity.json",json.dumps(out,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frame",type=Path)
    ap.add_argument("labels",type=Path)
    ap.add_argument("--count",type=int,default=16)
    ap.add_argument("--threads",type=int,default=2)
    args=ap.parse_args()
    run(args.frame,args.labels,args.count,args.threads)

