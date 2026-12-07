"""Export pending paired trial batches and collect verified shard results for the larger benchmark."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from large_labels import BATCHES, ROOT, SPLITS, TRIALS, trial_seeds
import preroll_labels as ref
from preroll_population import read, sha, write_lines, assemble
from preroll_reference_audit import run as audit


def states_for(split):
    rows = read(ROOT/split/"draw.jsonl")
    return rows, {ref.key(r):r for r in rows}


def all_jobs():
    used = set()
    for split, _, preferred in SPLITS:
        rows, states = states_for(split)
        master, seeds = trial_seeds(rows, preferred, used)
        used.update(seeds)
        for state, row in states.items():
            for rep in range(BATCHES):
                digest = hashlib.sha256(ref.serialize([master,state,rep]).encode()).digest()
                seed = int.from_bytes(digest[:4],"big")
                yield dict(split=split,state=state,rep=rep,seed=seed,
                           **{k:row[k] for k in ("board","cube_value","owner","jacoby","beaver","can_offer")})


def capture():
    aws = ROOT/"aws"
    aws.mkdir(exist_ok=True)
    if (aws/"plan.json").exists():
        old = json.loads((aws/"plan.json").read_bytes())
        if sha(aws/"cloud_plan.jsonl") != old["sha256"]:
            raise ValueError("Cloud plan fingerprint changed")
        print(old)
        return
    completed = set()
    for split,_,_ in SPLITS:
        p = ROOT/split/"labels/batches.sqlite"
        if p.exists():
            with sqlite3.connect(p.resolve().as_uri()+"?mode=ro", uri=True) as db:
                completed.update((split,k,i) for k,i in db.execute("SELECT state,rep FROM batches"))
    jobs = [j for j in all_jobs() if (j["split"],j["state"],j["rep"]) not in completed]
    write_lines(aws/"cloud_plan.jsonl",jobs)
    info = dict(sha256=sha(aws/"cloud_plan.jsonl"), pending=Counter(j["split"] for j in jobs),
                already_completed=len(completed), created_utc=ref.now())
    (aws/"plan.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info)


def validate_payload(data, seed):
    if data["seed"] != seed or len(data["probs"]) != 5:
        raise ValueError("Shard seed or probability shape differs from request")
    numeric = ["nd","dt","cl","cf_policy_cl","native_nd_se","native_dt_se",
               "native_cl_se","native_cf_policy_cl_se","seconds"]
    if not all(math.isfinite(v) for v in [*(data[k] for k in numeric), *data["probs"]]):
        raise ValueError("Nonfinite shard estimate")
    p, gw, bw, gl, bl = data["probs"]
    if abs(2*p-1+gw+bw-gl-bl-data["cl"]) > 2e-5:
        raise ValueError("Shard cubeless probabilities disagree with signed equity")
    if min(data[k] for k in numeric if k.endswith("_se") or k == "seconds") < 0:
        raise ValueError("Invalid native standard error or duration")


def collect(result_dir, identity_path):
    """Merge into a separate recoverable store, leaving the active local writer alone."""
    root = ROOT/"aws"
    if sha(root/"cloud_plan.jsonl") != json.loads((root/"plan.json").read_bytes())["sha256"]:
        raise ValueError("Cloud plan changed")
    jobs = {(r["split"],r["state"],r["rep"]):r["seed"] for r in read(root/"cloud_plan.jsonl")}
    accepted = json.loads(identity_path.read_bytes())
    with sqlite3.connect(root/"cloud_batches.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS batches(split TEXT,state TEXT,rep INTEGER,payload TEXT,PRIMARY KEY(split,state,rep))")
        db.execute("CREATE TABLE IF NOT EXISTS files(name TEXT PRIMARY KEY,sha256 TEXT)")
        known = dict(db.execute("SELECT name,sha256 FROM files"))
        for path in sorted(result_dir.glob("*.json")):
            digest = sha(path)
            if path.name in known:
                if digest!=known[path.name]:
                    raise ValueError(f"Changed shard {path.name}")
                continue
            result = json.loads(path.read_bytes())
            identity = result["identity"]
            for field in ("model","engine_sha256","weights","bearoff_sha256","config","worker_sha256","system","machine"):
                if identity[field]!=accepted[field]:
                    raise ValueError(f"{path.name}: mismatched {field}")
            with db:
                for r in result["rows"]:
                    key = (r["split"],r["state"],r["rep"])
                    validate_payload(r["payload"], jobs[key])
                    db.execute("INSERT INTO batches VALUES (?,?,?,?)", (*key,ref.serialize(r["payload"])))
                db.execute("INSERT INTO files VALUES (?,?)",(path.name,digest))
        print("Collected AWS batches:",dict(db.execute("SELECT split,count(*) FROM batches GROUP BY split")),flush=True)


def finalize(split, identity_path):
    """Publish locally generated plus AWS batches only when their union covers every frozen seed."""
    _, states = states_for(split)
    rows = read(ROOT/split/"draw.jsonl")
    aws = ROOT/"aws"
    path = ROOT/split/"labels"
    path.mkdir(exist_ok=True)
    local = path/"batches.sqlite"
    # Read the template from the original local labeler, including the exact config and assets.
    val_path = ROOT/"validation/labels/batches.sqlite"
    with sqlite3.connect(val_path.resolve().as_uri()+"?mode=ro",uri=True) as db:
        protocol, start = db.execute("SELECT protocol,started FROM manifest").fetchone()
    protocol = json.loads(protocol)
    used=set()
    for name,_,preferred in SPLITS:
        draw = rows if name==split else read(ROOT/name/"draw.jsonl")
        master, seeds = trial_seeds(draw, preferred, used)
        if name==split: break
        used.update(seeds)
    accepted = json.loads(identity_path.read_bytes())
    protocol.update(seed=master,draw_sha256=sha(ROOT/split/"draw.jsonl"),
                    platforms={"Windows":protocol["native_sha256"],"Linux":accepted["engine_sha256"]},
                    cloud_identity_sha256=sha(identity_path))
    seeds_for_job = {}
    for k in states:
        for i in range(BATCHES):
            h = hashlib.sha256(ref.serialize([master,k,i]).encode()).digest()
            seeds_for_job[k,i] = int.from_bytes(h[:4],"big")
    with sqlite3.connect(local) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS manifest(protocol TEXT PRIMARY KEY, started TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS batches(state TEXT,rep INTEGER,payload TEXT,PRIMARY KEY(state,rep))")
        # A separate provenance table records the exact origin of each accepted cloud batch.
        db.execute("CREATE TABLE IF NOT EXISTS aws_origin(state TEXT,rep INTEGER,PRIMARY KEY(state,rep))")
        cloud = sqlite3.connect((aws/"cloud_batches.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        existing = set(db.execute("SELECT state,rep FROM batches"))
        delivered = {(k,i) for k,i in cloud.execute("SELECT state,rep FROM batches WHERE split=?", (split,))}
        if existing | delivered != set(seeds_for_job):
            raise ValueError(f"{split}: {len(set(seeds_for_job)-existing-delivered)} outstanding batches")
        with db:
            if db.execute("SELECT count(*) FROM manifest").fetchone()[0] == 0:
                db.execute("INSERT INTO manifest VALUES (?,?)",(ref.serialize(protocol),start))
            for k,i,payload in cloud.execute("SELECT state,rep,payload FROM batches WHERE split=?", (split,)):
                if (k,i) not in existing:
                    db.execute("INSERT INTO batches VALUES(?,?,?)",(k,i,payload))
                    db.execute("INSERT INTO aws_origin VALUES(?,?)",(k,i))
        cloud.close()
        aws_count=db.execute("SELECT count(*) FROM aws_origin").fetchone()[0]
        groups={}
        for k,i,payload in db.execute("SELECT state,rep,payload FROM batches ORDER BY state,rep"):
            data=json.loads(payload)
            validate_payload(data,seeds_for_job[k,i])
            groups.setdefault(k,[]).append(data)
    summaries = {k:ref.summary(states[k],batches) for k,batches in groups.items()}
    output = []
    for r in rows:
        k=ref.key(r)
        output.append(dict(id=r["id"],split=split,state_key=k,n_trials=BATCHES*TRIALS,**summaries[k]))
    write_lines(path/"labels.jsonl",output)
    origin = dict(local=len(seeds_for_job)-aws_count,aws=aws_count)
    note = dict(protocol=protocol,publisher_sha256=sha(Path(__file__)),created_utc=start,updated_utc=ref.now(),
                n_states=len(states),n_occurrences=len(rows),complete_states=len(states),
                completed_occurrences={split:len(rows)},completed_batches=len(seeds_for_job),
                planned_batches=len(seeds_for_job),batches_by_origin=origin)
    ref.write_atomic(path/"manifest.json",json.dumps(note,indent=2)+"\n")
    assemble(ROOT/split,path/"labels.jsonl")
    audit(path)
    print(split,origin,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["capture","collect","finalize"])
    cli.add_argument("--result-dir",type=Path,default=ROOT/"aws/results")
    cli.add_argument("--identity",type=Path,default=ROOT/"aws/accepted_identity.json")
    cli.add_argument("--split",choices=[p for p,_,_ in SPLITS])
    args=cli.parse_args()
    if args.action=="capture":
        capture()
    elif args.action=="collect":
        collect(args.result_dir,args.identity)
    elif args.split:
        finalize(args.split,args.identity)
    else:
        cli.error("finalize requires --split")
