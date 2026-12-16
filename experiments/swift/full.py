"""Complete paired money benchmark with transactional, position-level resume."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["SWIFT_BUILD"] = "1"

import argparse
import concurrent.futures as futures
import datetime as dt
import json
import sqlite3
import time
from pathlib import Path
from bench import HERE,ROOT,OUT,cpp,money,player,sample
from report import compare,digest

STORE = OUT/"full"
DB = STORE/"decisions.sqlite3"
LEVELS = ("1ply","2ply","3ply","4ply","truncated1","truncated2","truncated3","rollout")
TAGS = ("S13","scoutE")
LABELS = ("1P","2P","3P","4P","1T","2T","3T","Full rollout")
N = 16889


def atomic(path,content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content,encoding="utf8")
    for i in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i==19:
                raise
            time.sleep(.1)


def write_json(path,obj):
    atomic(path,json.dumps(obj,indent=2,allow_nan=False)+"\n")


def inputs():
    files = [ROOT/"models/sl_s13_cubeful.dcfn",Path(cpp.__file__),
             *[OUT/name for name in ("screen1.bin","sieve2.bin","absolute2.bin")]]
    old = json.loads((HERE/"results.json").read_text())["sha256"]
    for f in files:
        if digest(f)!=old[f.name]:
            raise ValueError(f"Changed binary or weights {f.name}")
    files += [ROOT/"data/money_benchmark/benchmark.json.gz",ROOT/"scripts/benchmark_money.py",
              ROOT/"python/bgsage/direct_cubeful.py",HERE/"bench.py",HERE/"fusion.py"]
    return {f.relative_to(ROOT).as_posix():digest(f) for f in files}


def init(tag,level):
    global bot
    bot = player(tag,level,1)


def score(row):
    s = money._score_entry(bot,row)
    if not s or not s["scored"]:
        raise ValueError(row["key"])
    return s


def check(row,s):
    k = row["kind"]
    n = 1 if k=="checker" else int(row.get("has_double",False))+int(row.get("has_take",False))
    if (row["key"]!=s["key"] or k!=s["kind"] or n!=len(s["scored"]) or
            not n or any(a["bucket"]!=k or not 0<=a["error"]<float("inf") for a in s["scored"])):
        raise ValueError(row["key"])


def connect(signature):
    STORE.mkdir(exist_ok=True)
    db = sqlite3.connect(DB,timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS provenance (id INTEGER PRIMARY KEY, signature TEXT)")
    db.execute("""CREATE TABLE IF NOT EXISTS scores (
        level TEXT,tag TEXT,k TEXT,record TEXT,PRIMARY KEY(level,tag,k)) WITHOUT ROWID""")
    with db:
        db.execute("INSERT OR IGNORE INTO provenance VALUES (1,?)",(json.dumps(signature),))
    if json.loads(db.execute("SELECT signature FROM provenance WHERE id=1").fetchone()[0])!=signature:
        raise ValueError("Inputs differ from saved run")
    return db


def info(**state):
    state.update(pid=os.getpid(),time=dt.datetime.now().astimezone().isoformat(timespec="seconds"))
    write_json(STORE/"progress.json",state)
    print(state,flush=True)


def evaluate(db,data,tag,level,jobs):
    have = {r[0] for r in db.execute("SELECT k FROM scores WHERE level=? AND tag=?",(level,tag))}
    todo = [r for r in data if r["key"] not in have]
    if not todo:
        return
    if len(have)+len(todo)!=len(data):
        raise ValueError("Unrecognized position in checkpoint")
    start = last = time.monotonic()
    count = 0
    info(level=level,tag=tag,done=len(have),total=len(data),jobs=jobs)
    source = iter(todo)
    with futures.ProcessPoolExecutor(jobs,initializer=init,initargs=(tag,level)) as pool:
        pending = {}
        while True:
            while len(pending)<jobs*3:
                row = next(source,None)
                if row is None:
                    break
                pending[pool.submit(score,row)] = row
            if not pending:
                break
            completed,_ = futures.wait(pending,timeout=20,return_when=futures.FIRST_COMPLETED)
            with db:
                for task in completed:
                    row = pending.pop(task)
                    s = task.result()
                    check(row,s)
                    db.execute("INSERT INTO scores VALUES (?,?,?,?)",
                               (level,tag,row["key"],json.dumps(s,allow_nan=False)))
                    count += 1
            now = time.monotonic()
            if count==len(todo) or now-last>=30:
                info(level=level,tag=tag,done=len(have)+count,total=len(data),jobs=jobs,
                     elapsed=round(now-start,1),rate=round(count/(now-start),4))
                last = now


def aggregate(db,data,level,cloud=None):
    both = []
    for t in TAGS:
        if cloud and level.startswith("truncated"):
            values = json.loads((cloud/f"{t}-{level}.json").read_text())
            if len(values)!=N:
                raise ValueError("Incomplete cloud level")
            records = {s["key"]:s for s in values}
        else:
            records = {k:json.loads(v) for k,v in db.execute(
                "SELECT k,record FROM scores WHERE level=? AND tag=?",(level,t))}
        if len(records)!=N:
            raise ValueError("Incomplete level")
        rows = [records[r["key"]] for r in data]
        for r,s in zip(data,rows,strict=True):
            check(r,s)
        both.append(rows)
    report = compare(data,*both)
    if report["n"]!=17535 or report["groups"]!=500 or report["S13"]["n_checker"]!=14693:
        raise ValueError("Unexpected benchmark size")
    indices = [i for i,r in enumerate(data) if r["tier"] in ("3T","rollout")]
    report["rollout_references"] = compare(*[[a[i] for i in indices] for a in (data,*both)])
    return report


def publish(report):
    write_json(HERE/"full_results.json",report)
    lines = ["# Stage 14 full money benchmark","",
             "Only completed pairs appear here. Each covers 16,889 positions in 500 games,",
             "including 14,693 checker and 2,842 cube decisions. Lower PR is better.",
             "The gain is S13 PR minus Stage 14 PR. Intervals use 4,000 paired game resamples.",
             "The rollout subset uses the 9,269 decisions with 3T or full rollout references.","",
             "| Level | Decisions | S13 | Stage 14 | Gain | 95% interval | S13 / Stage 14 blunders | Rollout subset gain |",
             "|---|---:|---:|---:|---:|---|---:|---:|"]
    for level,label in zip(LEVELS,LABELS):
        if level not in report["levels"]:
            continue
        z = report["levels"][level]
        a,b = z["S13"],z["Swift"]
        lo,hi = z["interval"]
        lines.append(f"| {label} | 17,535 | {a['total_pr']:.4f} | {b['total_pr']:.4f} | {z['gain']:+.4f} "
                     f"| {lo:+.4f} to {hi:+.4f} | {a['blunders']['total']} / {b['blunders']['total']} "
                     f"| {z['rollout_references']['gain']:+.4f} |")
    lines += ["",f"Completed {len(report['levels'])} of {len(LEVELS)} levels. [Detailed results](full_results.json)",
              "include checker and cube components, model hashes and the rollout-reference subset.",
              "This is an accuracy run. See [the original timing comparison](README.md#speed) for latency.",""]
    atomic(HERE/"FULL.md","\n".join(lines))


def refresh(db,signature,data,cloud):
    report = dict(settings=dict(signature),levels={})
    if cloud:
        plan,archive = (cloud/"plan.txt").read_text().split()
        if plan[:16]!=cloud.name:
            raise ValueError("Unexpected cloud plan")
        report["settings"]["truncated"] = dict(plan=plan,payload_sha256=archive,threads=8)
    for level in LEVELS:
        if cloud and level.startswith("truncated"):
            if not all((cloud/f"{t}-{level}.json").exists() for t in TAGS):
                continue
        elif db.execute("SELECT COUNT(*) FROM scores WHERE level=?",(level,)).fetchone()[0]!=2*N:
            continue
        report["levels"][level] = aggregate(db,data,level,cloud)
    publish(report)
    print("Published",list(report["levels"]),flush=True)


def run(jobs,local_rollout=False,refresh_only=False):
    import msvcrt
    STORE.mkdir(exist_ok=True)
    cloud = None
    if local_rollout or refresh_only:
        cloud = OUT/"aws"/(OUT/"aws/run.txt").read_text().strip()
    with (STORE/("refresh.lock" if refresh_only else "run.lock")).open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        signature = dict(files=inputs(),seed=42,threads=1,models=TAGS,
                         rollout_trials=1296,rollout_decision_ply=1)
        signature["models"] = list(TAGS)
        db = connect(signature)
        data = sample("unlimited",0)
        if len(data)!=N or len({r["key"] for r in data})!=N:
            raise ValueError("Unexpected keys")
        if cloud:
            if local_rollout:
                for tag in TAGS:
                    evaluate(db,data,tag,"rollout",jobs)
                info(complete=True,levels=["rollout"])
            refresh(db,signature,data,cloud)
            db.close()
            return
        report = dict(settings=signature,levels={})
        for level in LEVELS:
            for tag in TAGS:
                evaluate(db,data,tag,level,jobs)
            report["levels"][level] = aggregate(db,data,level)
            publish(report)
            print("Complete",level,report["levels"][level]["gain"],flush=True)
        db.close()
        info(complete=True,levels=list(LEVELS))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=24)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--local-rollout",action="store_true")
    mode.add_argument("--refresh-only",action="store_true")
    run(**vars(ap.parse_args()))
