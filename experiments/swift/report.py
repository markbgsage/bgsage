"""Paired whole-game bootstrap, rollout-only diagnostics and repeated latency."""
from collections import defaultdict
import hashlib
import json
import numpy as np
from bench import OUT,ROOT,money,sample


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(data,left,right):
    by_game = defaultdict(lambda: np.zeros(2))
    assert len(data)==len(left)==len(right)
    for i,(r,a,b) in enumerate(zip(data,left,right,strict=True)):
        assert a["key"]==r["key"]==b["key"] and len(a["scored"])==len(b["scored"])
        g = by_game[r.get("seed",i)]
        for u,v in zip(a["scored"],b["scored"],strict=True):
            assert u["bucket"]==v["bucket"]
            g += [500*(u["error"]-v["error"]),1]
    d = np.array(list(by_game.values()))
    delta,n = d.sum(0)
    stats = dict(n=int(n),groups=len(d),gain=delta/n)
    if len(d)>=8:
        rng = np.random.default_rng(45301)
        idx = rng.integers(len(d),size=(4000,len(d)))
        a,b = d[idx].sum(1).T
        stats["interval"] = np.quantile(a/b,[.025,.975]).tolist()
    for name,values in (("S13",left),("Swift",right)):
        s = money._aggregate(values)
        stats[name] = {k:v for k,v in s.items() if k in (
            "total_pr","checker_pr","cube_pr","n_checker","n_cube","blunders")}
    return stats


def accuracy(suite,level,tag,games):
    data = sample(suite,games)
    x,y = [json.loads((OUT/f"native-{t}-{suite}-{level}-{games}-0-0of1.json").read_text())["rows"]
           for t in ("S13",tag)]
    stats = compare(data,x,y)
    if suite=="unlimited":
        ids = [i for i,r in enumerate(data) if r["tier"] in ("3T","rollout")]
        stats["rollout_references"] = compare(*[[d[i] for i in ids] for d in (data,x,y)])
    stats["tag"] = tag
    return stats


def timings(tag,n):
    from timing import LEVELS
    results = {}
    for level,(c,k,threads) in LEVELS.items():
        s = dict(threads=threads,checker=c,cube=k)
        for name in ("S13",tag):
            reports = [json.loads((OUT/f"time-{name}-{level}-{i}.json").read_text()) for i in range(n)]
            assert all(r["threads"]==threads for r in reports)
            if name=="S13":
                keys = [r["key"] for r in reports[0]["rows"]]
            assert all(keys==[r["key"] for r in p["rows"]] for p in reports)
            times = np.array([[p["seconds"][a] for a in ("checker","cube")] for p in reports])
            s[name] = dict(seconds=times.tolist(),median_ms=1000*np.median(times.sum(1))/(c+k),
                           checker_ms=1000*np.median(times[:,0])/c,cube_ms=1000*np.median(times[:,1])/k)
        s["speedup"] = s["S13"]["median_ms"]/s[tag]["median_ms"]
        results[level] = s
    return results


def main(tag,runs):
    from rollout import held
    result = dict(engine="0c4b3be",sha256={p.name:digest(p) for p in (
        ROOT/"models/sl_s13_cubeful.dcfn",OUT/"screen1.bin",OUT/"sieve2.bin",OUT/"absolute2.bin",
        ROOT/"data/money_benchmark/benchmark.json.gz",ROOT/"data/pasko_money_benchmark/benchmark.json.gz",
        next((OUT/"build").glob("bgbot_cpp*.pyd")))})
    for suite in ("unlimited","pasko"):
        out = result[suite] = {}
        for level,games in zip(["1ply","2ply","3ply","4ply","truncated1","truncated2","truncated3"],
                                [0,0,0,24,16,3,1]):
            if suite=="pasko" and games:
                break
            source = "scoutD" if level=="2ply" else tag if level=="truncated1" else "scoutC"
            a = out[level] = accuracy(suite,level,source,games)
            print(suite,level,a["n"],round(a["S13"]["total_pr"],4),round(a["Swift"]["total_pr"],4),
                  np.round(a.get("interval",[]),4))
    result["additional_rollout_references"] = {}
    for level in ("truncated3","rollout"):
        files = [OUT/f"extra-{t}-{level}.json" for t in ("S13",tag)]
        details = compare(held(level),*(json.loads(f.read_text()) for f in files))
        result["additional_rollout_references"][level] = details
        print("additional",level,details["n"],details["S13"]["total_pr"],details["Swift"]["total_pr"])
    result["latency"] = timings(tag,runs)
    for k,s in result["latency"].items():
        print(k,round(s["S13"]["median_ms"],5),round(s[tag]["median_ms"],5),round(s["speedup"],3))
    (OUT.parent/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    main(sys.argv[1],int(sys.argv[2]))
