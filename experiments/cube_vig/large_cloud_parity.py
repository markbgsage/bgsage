"""Freeze a validation-only Windows/Linux rollout comparison, then score the remote replay."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np

from preroll_population import REPO, read, sha
from preroll_sample_audit import race


RUN = REPO / "logs/cube_vig_population_large"
SCALARS = ("nd", "dt", "cl", "cf_policy_cl", "native_nd_se", "native_dt_se",
           "native_cl_se", "native_cf_policy_cl_se")
GATES = dict(maximum_equity_error=.01, rms_equity_error=.002,
             maximum_absolute_mean_equity_error=.001, maximum_probability_error=.005,
             maximum_se_error=.005, stable_action_margin=.01,
             gross_equity_mismatch=.001, max_batches_with_gross_mismatch=4)


def serialize(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def freeze_json(path, data):
    if path.exists():
        if json.loads(path.read_bytes()) != data:
            raise ValueError(f"Frozen parity input changed: {path}")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def state_key(r):
    fields = [r[k] for k in ("split","board","owner","cube_value","jacoby","beaver")]
    return hashlib.sha256(serialize(fields).encode()).hexdigest()


def freeze(run):
    src = run / "validation"
    out = run / "cloud_parity"
    out.mkdir(exist_ok=True)
    rows = read(src / "draw.jsonl")[:650]
    dbpath = src / "labels/batches.sqlite"
    with sqlite3.connect(dbpath.resolve().as_uri()+"?mode=ro", uri=True) as db:
        batches = {(key,rep):json.loads(payload) for key,rep,payload in db.execute(
            "SELECT state,rep,payload FROM batches")}
    protocol = json.loads((src/"labels/manifest.json").read_bytes())["protocol"]
    pool = []
    for i, r in enumerate(rows):
        state = state_key(r)
        if any((state,k) not in batches for k in range(4)):
            raise ValueError(f"Need full local calibration references for {r['id']}")
        nd, dt = [np.mean([batches[state,k][branch] for k in range(4)]) for branch in ("nd","dt")]
        gap = min(1.,dt,2*dt)-nd
        pool.append((i, r, state, race(r["board"]), gap))
    used = set()
    selection = []
    def choose(name, count, eligible, order=lambda x:x[0]):
        selected = 0
        for item in sorted((x for x in pool if eligible(x)), key=order):
            if item[2] not in used:
                selection.append((name,item))
                used.add(item[2])
                selected += 1
                if selected == count:
                    return
        raise ValueError(f"Insufficient validation positions for {name}")
    choose("contact_offer", 4, lambda x:not x[3] and x[1]["can_offer"] and x[4]>0)
    choose("contact_close", 4, lambda x:not x[3] and x[1]["can_offer"],lambda x:abs(x[4]))
    choose("specialist", 3, lambda x:x[1]["network"].startswith("bg_"))
    choose("centered_race", 1, lambda x:x[3] and x[1]["owner"]=="centered")
    for owner in ("player", "opponent"):
        choose(f"{owner}_race", 2, lambda x:x[3] and x[1]["owner"]==owner)
    for owner,n in (("centered",3),("player",2),("opponent",3)):
        choose(f"{owner}_contact", n, lambda x:not x[3] and x[1]["owner"]==owner)
    assert len(selection)==24
    jobs, truth = [], []
    for j, (name, (i, r, state, is_race, gap)) in enumerate(selection):
        rep = j % 4
        b = batches[state,rep]
        seed = int.from_bytes(hashlib.sha256(serialize([protocol["seed"],state,rep]).encode()).digest()[:4],"big")
        if seed != b["seed"]:
            raise ValueError("Local raw seed does not reproduce")
        job = {k:r[k] for k in ("split","board","cube_value","owner","jacoby","beaver","can_offer")}
        jobs.append(dict(job,state=state,rep=rep,seed=seed))
        truth.append(dict(id=r["id"],category=name,network=r["network"],race=is_race,
                          can_offer=r["can_offer"],split="validation",state=state,rep=rep,
                          payload={k:v for k,v in b.items() if k != "seconds"}))
    freeze_json(out/"jobs.json",jobs)
    freeze_json(out/"truth.json",truth)
    freeze_json(out/"protocol.json",dict(n=24, input_split="validation",
                run="Existing four-batch local validation references, fixed 650-turn prefix. Repeat one 144-trial batch per state.",
                jobs_sha256=sha(out/"jobs.json"), truth_sha256=sha(out/"truth.json"), gates=GATES,
                expected_config=protocol["config"], weights=protocol["weights"], bearoff_sha256=protocol["bearoff_sha256"],
                windows_native_sha256=protocol["native_sha256"], default_cube_vig="janowski"))
    print(f"Froze {len(jobs)} validation-only jobs: {out/'jobs.json'}",flush=True)


def ev(job, values):
    nd, dt = values["nd"], values["dt"]
    offer = min(1.,dt,2*dt)
    cf = max(nd,offer) if job["can_offer"] else nd
    return dict(nd=nd,dt=dt,cl=values["cl"],cf=cf,vig=cf-values["cl"],cf_policy_cl=values["cf_policy_cl"]), offer-nd


def check(run, results_file):
    out = run / "cloud_parity"
    protocol = json.loads((out/"protocol.json").read_bytes())
    if (protocol["gates"]!=GATES or sha(out/"truth.json")!=protocol["truth_sha256"]
            or sha(out/"jobs.json")!=protocol["jobs_sha256"]):
        raise ValueError("Parity test definition changed")
    truth = json.loads((out/"truth.json").read_bytes())
    results = json.loads(results_file.read_bytes())
    identity = results["identity"]
    cfg = dict(identity["config"])
    threads = cfg.get("n_threads")
    cfg["n_threads"] = protocol["expected_config"]["n_threads"]
    if (identity["model"]!="stage11r" or identity["weights"]!=protocol["weights"]
            or identity["bearoff_sha256"]!=protocol["bearoff_sha256"]
            or cfg!=protocol["expected_config"] or not isinstance(threads,int) or threads<1
            or len(identity["engine_sha256"])!=64 or len(identity["worker_sha256"])!=64):
        raise ValueError("Worker build identity, weights or rollout configuration differ")
    cloud = {(r["split"],r["state"],r["rep"]):r["payload"] for r in results["rows"]}
    if len(cloud) != len(results["rows"]) or len(cloud) != len(truth):
        raise ValueError("Missing or duplicate smoke result")
    errors = []
    changed, stable_changes = [], []
    for row in truth:
        local = row["payload"]
        remote = cloud[row["split"],row["state"],row["rep"]]
        if remote["seed"]!=local["seed"]:
            raise ValueError("Smoke seed changed")
        for payload in (local,remote):
            if not np.isfinite([payload[k] for k in SCALARS]+list(payload["probs"])).all():
                raise ValueError("Nonfinite smoke results")
            win,gw,bw,gl,bl = payload["probs"]
            if abs(2*win-1+gw+bw-gl-bl-payload["cl"])>2e-5:
                raise ValueError("Roller cubeless probabilities disagree with scalar")
        a, ac = ev(row,local)
        b, bc = ev(row,remote)
        if row["can_offer"] and (ac>0)!=(bc>0):
            changed.append(row["id"])
            if abs(ac)>GATES["stable_action_margin"]:
                stable_changes.append(row["id"])
        e = {k:b[k]-v for k,v in a.items()}
        e["probs"] = float(max(abs(np.array(local["probs"])-np.array(remote["probs"]))))
        e["se"] = max(abs(local[k]-remote[k]) for k in SCALARS if k.endswith("_se"))
        errors.append(dict(id=row["id"],category=row["category"],**e))
    fields = ("cl","nd","dt","cf","vig","cf_policy_cl","probs","se")
    by_metric = {}
    for k in fields:
        arr = np.array([r[k] for r in errors])
        by_metric[k]=dict(max_abs=float(abs(arr).max()), rms=float(np.mean(arr**2)**.5),mean=float(arr.mean()))
    eq = fields[:-2]
    gross = sum(max(abs(r[k]) for k in eq)>GATES["gross_equity_mismatch"] for r in errors)
    passes = dict(
        maximum=max(by_metric[k]["max_abs"] for k in eq)<=GATES["maximum_equity_error"],
        rms=max(by_metric[k]["rms"] for k in eq)<=GATES["rms_equity_error"],
        signed_means=max(abs(by_metric[k]["mean"]) for k in eq)<=GATES["maximum_absolute_mean_equity_error"],
        probabilities=by_metric["probs"]["max_abs"]<=GATES["maximum_probability_error"],
        standard_errors=by_metric["se"]["max_abs"]<=GATES["maximum_se_error"],
        gross_batch_count=gross<=GATES["max_batches_with_gross_mismatch"],stable_actions=not stable_changes)
    report=dict(n=len(errors),passed=all(passes.values()),checks=passes,metrics=by_metric,
                within_2e_5=sum(max(abs(r[k]) for k in fields)<=2e-5 for r in errors),
                gross_batches=gross,changed_offers=changed,changed_stable_offers=stable_changes,
                categories=dict(Counter(r["category"] for r in errors)),per_batch=errors,
                identity=results["identity"], result_sha256=sha(results_file), protocol_sha256=sha(out/"protocol.json"))
    dst=out/f"{results_file.stem}_comparison.json"
    dst.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("n","passed","checks","metrics","within_2e_5","gross_batches","changed_offers")},indent=2))
    if not report["passed"]:
        raise ValueError(f"Fixed-seed parity checks failed: {dst}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","check"))
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--result",type=Path)
    args=parser.parse_args()
    if args.command=="freeze":
        freeze(args.run)
    else:
        check(args.run,args.result or args.run/"cloud_parity/result.json")
