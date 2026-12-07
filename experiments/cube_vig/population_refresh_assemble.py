"""Assemble the bounded native rollouts from the verified, fully new AWS shards."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import shutil
import sqlite3

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "logs/cube_vig_population_bounded_refresh"
OLD = ROOT.parent / "cube_vig_population_large"
BOUNDED = ROOT.parent / "cube_vig_population_bounded"
AWS = ROOT / "aws"
os.environ.setdefault("BGSAGE_BUILD_DIR", str(BOUNDED/"native"))
import large_shards
from large_labels import BATCHES, SPLITS, TRIALS, trial_seeds
import preroll_labels as ref
from preroll_population import assemble, read, sha, write_lines
from preroll_reference_audit import run as audit


def load_plan():
    plan = json.loads((AWS/"plan.json").read_bytes())
    path = AWS/"cloud_plan.jsonl"
    if sha(path) != plan["sha256"]:
        raise ValueError("Fresh cloud plan changed")
    jobs = {}
    for row, expected in zip(read(path), large_shards.all_jobs(), strict=True):
        if row != expected:
            raise ValueError(f"Split, board or trial seed changed: {row}")
        jobs[row["split"],row["state"],row["rep"]] = row["seed"]
    if len(jobs) != plan["n"] or len(set(jobs.values())) != len(jobs) or len(jobs)!=62320:
        raise ValueError("Expected 62,320 independent split/state/replicate batches")
    return jobs, plan


def install_draws():
    for split, _, _ in SPLITS:
        folder = ROOT/split
        folder.mkdir(exist_ok=True)
        for name in ("manifest.json","draw.jsonl"):
            src, dest = OLD/split/name, folder/name
            if not dest.exists():
                temp = dest.with_name(dest.name+".pending")
                shutil.copyfile(src,temp)
                temp.replace(dest)
            if sha(dest)!=sha(src):
                raise ValueError(f"Draw frame differed: {dest}")


def harvest(db, jobs, identity):
    db.execute("CREATE TABLE IF NOT EXISTS shard(name TEXT PRIMARY KEY,sha TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS batch(split TEXT,state TEXT,rep INTEGER,payload TEXT NOT NULL,"
               "source_shard TEXT NOT NULL, PRIMARY KEY(split,state,rep))")
    db.execute("CREATE TABLE IF NOT EXISTS metadata(name TEXT PRIMARY KEY,value TEXT NOT NULL)")
    run_ids = {"plan":sha(AWS/"cloud_plan.jsonl"),"native":identity["engine_sha256"],
               "identity":sha(AWS/"accepted_identity.json")}
    for name, value in run_ids.items():
        previous = db.execute("SELECT value FROM metadata WHERE name=?", (name,)).fetchone()
        if previous and previous != (value,):
            raise ValueError(f"Shard store predates {name}")
        db.execute("INSERT OR IGNORE INTO metadata VALUES(?,?)",(name,value))
    db.commit()
    existing = dict(db.execute("SELECT name,sha FROM shard"))
    for file in sorted((AWS/"results").glob("*.json")):
        if not file.stem.isdecimal():
            continue
        digest = sha(file)
        if file.name in existing:
            if existing[file.name] != digest:
                raise ValueError(f"Previously processed shard changed: {file.name}")
            continue
        shard = json.loads(file.read_bytes())
        if any(shard["identity"][k] != value for k,value in identity.items()):
            raise ValueError(f"Unexpected fresh worker identity: {file.name}")
        batch_rows = []
        for r in shard["rows"]:
            key = r["split"], r["state"], r["rep"]
            large_shards.validate_payload(r["payload"], jobs[key])
            batch_rows.append((*key,ref.serialize(r["payload"]), file.name))
        with db:
            db.executemany("INSERT INTO batch VALUES(?,?,?,?,?)", batch_rows)
            db.execute("INSERT INTO shard VALUES(?,?)", (file.name,digest))
    return dict(db.execute("SELECT split,count(*) FROM batch GROUP BY split"))


def finalize(split, master, store, jobs, identity):
    folder = ROOT/split
    labels = folder/"labels"
    labels.mkdir(exist_ok=True)
    rows = read(folder/"draw.jsonl")
    states = {ref.key(r):r for r in rows}
    seeds = {(k,n):v for (sp,k,n),v in jobs.items() if sp==split}
    expected = {(s,rep) for s in states for rep in range(BATCHES)}
    if expected != set(seeds):
        raise ValueError(f"Fresh jobs differ from {split} frame")
    provenance = {"plan_sha256":sha(AWS/"cloud_plan.jsonl"), "identity_sha256":sha(AWS/"accepted_identity.json")}
    manifest_path = labels/"manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_bytes())
        if any(saved.get(k) != v for k,v in provenance.items()) or sha(labels/"labels.jsonl") != saved["output_sha256"]:
            raise ValueError(f"Stored {split} labels changed")
        if not (folder/"label_manifest.json").exists():
            assemble(folder, labels/"labels.jsonl")
        if not (labels/"reference_quality.json").exists():
            audit(labels)
        return
    raw = list(store.execute("SELECT state,rep,payload,source_shard FROM batch WHERE split=? ORDER BY state,rep",(split,)))
    if {(k,i) for k,i,_,_ in raw}!=expected:
        raise ValueError(f"Incomplete AWS batches for {split}")
    pooled = defaultdict(list)
    for k,rep,payload,_ in raw:
        batch = json.loads(payload)
        if batch["seed"] != seeds[k,rep]:
            raise ValueError("Signed batch seed changed")
        pooled[k].append(batch)
    protocol = dict(schema=1, native_sha256=identity["engine_sha256"], model=identity["model"],
        weights=identity["weights"], bearoff_sha256=identity["bearoff_sha256"], config=identity["config"],
        platforms={"Linux":identity["engine_sha256"]}, worker_sha256=identity["worker_sha256"],
        seed=master, batches=BATCHES, test_batches=BATCHES, draw_sha256=sha(folder/"draw.jsonl"),
        early_late_checker_cube_ply=2, generator_sha256=sha(Path(ref.__file__)),
        cubeless_reference="Flipped zero-cube full-game rollout, signed to roller",
        rule="Pool ND and doubled-stake DT across replicates before deciding the root cube action")
    temp = labels/"batches.pending.sqlite"
    with sqlite3.connect(temp) as db:
        db.execute("DROP TABLE IF EXISTS batches")
        db.execute("DROP TABLE IF EXISTS manifest")
        db.execute("CREATE TABLE batches(state TEXT,rep INTEGER,payload TEXT,source_shard TEXT,"
                   "PRIMARY KEY(state,rep))")
        db.execute("CREATE TABLE manifest(protocol TEXT PRIMARY KEY, started TEXT)")
        db.execute("INSERT INTO manifest VALUES (?,?)",(ref.serialize(protocol),ref.now()))
        db.executemany("INSERT INTO batches VALUES(?,?,?,?)",raw)
    db.close()
    temp.replace(labels/"batches.sqlite")
    summaries = {k:ref.summary(states[k],batches) for k,batches in pooled.items()}
    out = []
    for row in rows:
        k = ref.key(row)
        out.append(dict(id=row["id"],split=split,state_key=k,n_trials=BATCHES*TRIALS,**summaries[k]))
    write_lines(labels/"labels.jsonl",out)
    manifest = dict(protocol=protocol, publisher_sha256=sha(Path(__file__)), updated_utc=ref.now(),
        n_states=len(states),n_occurrences=len(rows),complete_states=len(states),
        completed_occurrences={split:len(rows)},completed_batches=len(raw),planned_batches=len(raw),
        batches_by_origin={"fresh_linux":len(raw)}, output_sha256=sha(labels/"labels.jsonl"), **provenance)
    ref.write_atomic(manifest_path,json.dumps(manifest,indent=2)+"\n")
    assemble(folder, labels/"labels.jsonl")
    audit(labels)
    print(f"Published {split}: {len(raw)} fresh batches, {len(rows)} occurrences",flush=True)


def run():
    jobs, _ = load_plan()
    install_draws()
    identity = json.loads((AWS/"accepted_identity.json").read_bytes())
    old_identity = json.loads((OLD/"aws/accepted_identity.json").read_bytes())
    if (identity["engine_sha256"]==old_identity["engine_sha256"] or identity["system"]!="Linux"
            or identity["config"]["n_trials"]!=TRIALS or identity["config"]!=old_identity["config"]
            or identity["weights"]!=old_identity["weights"] or identity["bearoff_sha256"]!=old_identity["bearoff_sha256"]):
        raise ValueError("Fresh reference policy, assets, or engine identity unexpected")
    with sqlite3.connect(AWS/"assembled_shards.sqlite") as store:
        counts = harvest(store,jobs,identity)
        print("Fresh verified batches:",counts,flush=True)
        required = Counter(k[0] for k in jobs)
        used_seeds = set()
        for split,_,preferred in SPLITS:
            master,seeds = trial_seeds(read(ROOT/split/"draw.jsonl"),preferred,used_seeds)
            used_seeds.update(seeds)
            if counts.get(split)==required[split]:
                finalize(split,master,store,jobs,identity)


if __name__=="__main__":
    run()
