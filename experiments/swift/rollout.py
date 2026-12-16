"""Additional disjoint-game accuracy check against full rollout references."""
import argparse
import json
import os
import numpy as np
os.environ["SWIFT_BUILD"] = "1"
from bench import OUT,sample,money,player


def held(level):
    all_rows = sample("unlimited",0)
    # Exclude games in the small deeper-ply panels. Sample a single decision
    # from each remaining game with rollout labels, without looking at gaps.
    skip = {r["seed"] for r in sample("unlimited",24)}
    groups = {}
    for r in all_rows:
        if r["seed"] not in skip and r["tier"]=="rollout":
            groups.setdefault(r["seed"],[]).append(r)
    rng = np.random.default_rng(6247)
    rows = [g[rng.integers(len(g))] for g in groups.values()]
    indices = rng.permutation(len(rows))
    n = 12 if level=="rollout" else 48
    return [rows[i] for i in indices[:n]]


def evaluate(tag,level):
    p = player(tag,level,12)
    d = held(level)
    data = []
    for r in d:
        s = money._score_entry(p,r)
        assert s
        data.append(s)
        if len(data)%6==0:
            print(tag,level,len(data),len(d),flush=True)
    print(tag,level,money._aggregate(data)["total_pr"],flush=True)
    (OUT/f"extra-{tag}-{level}.json").write_text(json.dumps(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    opts = parser.parse_args()
    for level in ("truncated3","rollout"):
        evaluate(opts.tag,level)
