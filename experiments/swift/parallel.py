"""Independent native processes for PR only. Never interpret this as latency."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
os.environ["SWIFT_BUILD"] = "1"
from bench import OUT,player,sample,money


def worker(tag,level):
    global p
    p = player(tag,level,1)


def grade(row):
    result = money._score_entry(p,row)
    if not result:
        raise ValueError(row["key"])
    return result


def run(tag,level,games,jobs,suite):
    d = sample(suite,games)
    with ProcessPoolExecutor(jobs,initializer=worker,initargs=(tag,level)) as pool:
        result = []
        for item in pool.map(grade,d,chunksize=8):
            result.append(item)
            if len(result)%1000==0:
                print(tag,level,len(result),len(d),flush=True)
    stats = money._aggregate(result)
    print(tag,level,{k:stats[k] for k in ("total_pr","checker_pr","cube_pr","n_decisions")},flush=True)
    file = f"native-{tag}-{suite}-{level}-{games}-0-0of1.json"
    (OUT/file).write_text(json.dumps(dict(jobs=jobs,stats=stats,rows=result)))


if __name__=="__main__":
    args = argparse.ArgumentParser()
    args.add_argument("level")
    args.add_argument("tags",nargs="+")
    args.add_argument("--suite",default="unlimited")
    args.add_argument("--games",type=int,default=0)
    args.add_argument("--jobs",type=int,default=12)
    opts = args.parse_args()
    for name in opts.tags:
        run(name,opts.level,opts.games,opts.jobs,opts.suite)
