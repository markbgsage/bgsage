"""Time public scalar S11R3 1P cube_action on matched held-out visits."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np

from janowski_fit_audit import ARCHIVE, DRAW, ROOT, SCENARIOS, open_engine, read_locked, write
from match_fast_latency import pin_cpu


def time_calls(fn, positions):
    start=time.perf_counter_ns()
    for kwargs in positions:
        fn(**kwargs)
    return (time.perf_counter_ns()-start) / (1000*len(positions))


def main(args):
    pin_cpu(args.cpu)
    native,janowski,weights,handles=open_engine(args.build)
    from bgsage import BgBotAnalyzer
    models={"janowski":janowski.cube_action,
            "branch_net":BgBotAnalyzer(weights=weights,eval_level="1ply",cube_vig="branch_net",
                                       parallel_threads=1).cube_action}
    lock=json.loads((ARCHIVE/"manifest.json").read_bytes())["prediction_locks"]["test"]
    rows=read_locked(DRAW,lock["draw_sha256"])
    rng=random.Random(20261209)
    sample=rng.sample(rows,args.positions+128)
    warmup=sample[:128]
    chosen=sample[128:]
    options={}
    for setting,(a,b) in SCENARIOS.items():
        on=setting=="money_on"
        def kwargs(row):
            return dict(board=row["board"],cube_value=row["cube_value"],cube_owner=row["owner"],
                        away1=a,away2=b,jacoby=on,beaver=on)
        options[setting]=[kwargs(r) for r in chosen]
        for call in models.values():
            for r in warmup:
                call(**kwargs(r))
    times={s:{m:[] for m in models} for s in SCENARIOS}
    paired_ratios={s:[] for s in SCENARIOS}
    gc.disable()
    try:
        for rep in range(args.rounds):
            settings=list(SCENARIOS)
            rng.shuffle(settings)
            for s in settings:
                permutation=options[s].copy()
                rng.shuffle(permutation)
                elapsed={m:0. for m in models}
                for j,start in enumerate(range(0,len(permutation),args.block)):
                    block=permutation[start:start+args.block]
                    order=list(models)
                    if (j+rep)%2:
                        order.reverse()
                    for model in order:
                        elapsed[model]+=time_calls(models[model],block)*len(block)/len(permutation)
                for name,value in elapsed.items():
                    times[s][name].append(value)
                paired_ratios[s].append(elapsed["branch_net"]/elapsed["janowski"])
    finally:
        gc.enable()
    per_rule={}
    for s in SCENARIOS:
        ratio=paired_ratios[s]
        per_rule[s]={"median_us_per_public_call":{m:round(statistics.median(v),4) for m,v in times[s].items()},
                     "median_paired_branch_net_over_janowski":round(statistics.median(ratio),5),
                     "round_ratio_q10_q90":np.round(np.quantile(ratio,[.1,.9]),5).tolist(),
                     "round_means_us":{m:[round(x,3) for x in v] for m,v in times[s].items()}}
    result=dict(model="stage11r3",native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        analyzer_sha256=hashlib.sha256((ROOT/"python/bgsage/analyzer.py").read_bytes()).hexdigest(),
        draw_sha256=lock["draw_sha256"],rng_seed=20261209,positions_per_rule=args.positions,repetitions=args.rounds,
        calls_per_rule_per_model=args.positions*args.rounds,paired_block_size=args.block,logical_cpu=args.cpu,
        hardware=os.environ.get("PROCESSOR_IDENTIFIER"),python=sys.version.split()[0],
        method="One search thread, CPU pinned. Random test occurrences without replacement; same visits across rules and models. Both engines preloaded, warmed on 128 disjoint boards per rule. Prebuilt public keyword arguments; time includes Python result construction. Shuffle visit and rule order each repetition; alternate model order in each paired block and across repetitions. Median of repetition means and paired within-repetition ratios.",
        per_rule=per_rule)
    write(args.output,result)
    print(json.dumps({s:{k:v for k,v in d.items() if k!="round_means_us"} for s,d in per_rule.items()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=ROOT/"build_msvc")
    parser.add_argument("--cpu",type=int,default=6)
    parser.add_argument("--positions",type=int,default=1024)
    parser.add_argument("--rounds",type=int,default=15)
    parser.add_argument("--block",type=int,default=128)
    parser.add_argument("--output",type=Path,default=ARCHIVE.parent/"artifacts_janowski_life/latency.json")
    main(parser.parse_args())
