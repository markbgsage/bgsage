"""Paired end-to-end player calls in fresh processes. Score outside the timer."""
import argparse
import os
import subprocess
import sys
import json
import time
import numpy as np
os.environ["SWIFT_BUILD"] = "1"
from bench import player,OUT,money,sample,cpp

# Count checker and cube requests separately. The RNG is independent of all scores.
LEVELS = {
    "1ply": (6500,975,1), "2ply": (1150,172,1), "3ply": (140,21,1),
    "4ply": (35,5,12), "truncated1": (45,7,12), "truncated2": (12,2,12),
    "truncated3": (6,1,12), "rollout": (6,1,12),
}


def rows(data,level):
    checker,cube,_ = LEVELS[level]
    rng = np.random.default_rng(320181)
    for kind,n in (("checker",checker),("cube",cube)):
        ids = [i for i,r in enumerate(data) if r["kind"]==kind]
        yield [data[i] for i in rng.choice(ids,n+1,replace=False)]


def measure(tag,levels,number):
    data = sample("unlimited",0)
    assert cpp.DirectCubefulEngine and str(OUT/"build") in cpp.__file__
    for level in levels:
        n = LEVELS[level][-1]
        p = player(tag,level,n)
        assert p._analyzer.engine.uses_avx_vnni
        timing = {}
        results = []
        for warm,*group in rows(data,level):
            def decide(r):
                args = (r["cube_value"],r["cube_owner"])
                if r["kind"]=="cube":
                    return p.cube_action(r["board"],*args)
                return p.checker_play(r["board"],*r["dice"],*args)
            decide(warm)
            t = time.perf_counter()
            outputs = [decide(r) for r in group]
            duration = time.perf_counter()-t
            timing[warm["kind"]] = duration
            print(tag,level,number,warm["kind"],len(group),round(duration,5),flush=True)
            class Replay:
                def checker_play(self,*args):
                    return prediction
                def cube_action(self,*args):
                    return prediction
            for r,prediction in zip(group,outputs,strict=True):
                result = money._score_entry(Replay(),r)
                assert result
                results.append(result)
            del outputs
        target = OUT/f"time-{tag}-{level}-{number}.json"
        target.write_text(json.dumps(dict(tag=tag,level=level,threads=n,seconds=timing,
                                          rows=results,stats=money._aggregate(results))))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("levels",nargs="+",choices=LEVELS)
    ap.add_argument("--tags",nargs="+",default=["S13","scoutE"])
    ap.add_argument("--runs",type=int,default=3)
    ap.add_argument("--single",type=int)
    opts = ap.parse_args()
    if opts.single is not None:
        measure(opts.tags[0],opts.levels,opts.single)
    else:
        for i in range(opts.runs):
            for tag in opts.tags[::(-1 if i%2 else 1)]:
                subprocess.run([sys.executable,__file__,*opts.levels,"--tags",tag,"--single",str(i)],check=True)
