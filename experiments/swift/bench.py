"""Score native checker and cube decisions with the official benchmark scorer."""
import argparse
import os
import sys
import json
import time
from typing import NamedTuple
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT,ROOT = HERE/"local",HERE.parents[1]
sys.path[:0] = [str(ROOT/n) for n in ("build","python","scripts")]
if os.environ.get("SWIFT_BUILD"):
    sys.path.insert(0,str(OUT/"build"))
import bgbot_cpp as cpp
if os.environ.get("SWIFT_BUILD") and Path(cpp.__file__).resolve().parent!=OUT/"build":
    raise ImportError("Import the experimental player first in a fresh Python process")
from bgsage import DirectCubefulAnalyzer
import benchmark_money as money


_active = None


def configure(tag):
    # The isolated native module owns one immutable model and thread-local
    # caches. Never reuse a process for a different player configuration.
    global _active
    if _active is not None and _active!=tag:
        raise RuntimeError("Start a new process before changing engine configuration")
    if tag in ("scoutC","scoutD","scoutE"):
        for k,v in dict(ABS=1,SCALE=40,ROOT=12,LEAF=8,DEEP=2,ENHANCED=1,
                        GAP=45,FINAL=3,RO=6).items():
            os.environ["SWIFT_"+k] = str(v)
    if tag.startswith("scout"):
        if not os.environ.get("SWIFT_BUILD"):
            raise RuntimeError("Use the isolated build")
        os.environ["SWIFT_DIR"] = str(OUT)
    else:
        os.environ.pop("SWIFT_DIR",None)
    _active = tag


class Pick(NamedTuple):
    board: list[int]


class Player(money.SageBot):
    def __init__(self,tag,level,threads):
        self.pick = bool(os.environ.get("SWIFT_BUILD")) and level=="1ply"
        configure(tag)
        path = ROOT/"models/sl_s13_cubeful.dcfn" if tag=="S13" or tag.startswith("scout") else OUT/f"{tag}.dcfn"
        self.eval_level = level
        self._analyzer = DirectCubefulAnalyzer(dcfn_path=str(path),eval_level=level,
                                               parallel_threads=threads,seed=42)

    def checker_play(self,board,die1,die2,cube_value,cube_owner):
        if self.pick:
            b = self._analyzer.engine.swift_pick(board,die1,die2,cube_value,
                                               ("centered","player","opponent").index(cube_owner))
            return [] if list(b)==list(board) else [Pick(list(b))]
        return self._analyzer.checker_play(board,die1,die2,cube_value=cube_value,
                                          cube_owner=cube_owner,jacoby=True,beaver=True)


def player(tag,level,threads):
    p = Player(tag,level,threads)
    if tag in ("scoutD","scoutE") and level=="2ply":
        from fusion import Blend
        q = Player(tag,"1ply",threads)
        q.pick = False
        return Blend(q,p)
    if tag=="scoutE" and level=="truncated1":
        from fusion import Blend
        return Blend(Player(tag,"3ply",threads),p,.25,.25)
    return p


def sample(name,count):
    from paths import DATA
    from prepare import dataset
    d = dataset(name)["decisions"]
    games = {}
    for i,r in enumerate(d):
        games.setdefault(r.get("seed",i),[]).append(r)
    order = np.random.default_rng(84037).permutation(len(games))
    rows = list(games.values())
    return [r for i in order[:count or None] for r in rows[i]]


def run(args):
    d = sample(args.suite,args.games)
    d = d[args.part::args.parts]
    if args.limit:
        d = d[:args.limit]
    p = player(args.tag,args.level,args.threads)
    print(cpp.__file__,p._analyzer.engine.uses_avx_vnni,args.tag,args.level,len(d),flush=True)
    result = []
    start = time.perf_counter()
    for i,r in enumerate(d):
        score = money._score_entry(p,r)
        if score is None:
            raise RuntimeError(r["key"])
        result.append(score)
        if i+1 in (10,100,1000,5000):
            print(i+1,time.perf_counter()-start,flush=True)
    duration = time.perf_counter()-start
    stats = money._aggregate(result)
    print(duration,{k:stats[k] for k in ("total_pr","checker_pr","cube_pr","n_decisions")})
    file = f"{args.tag}-{args.suite}-{args.level}-{args.games}-{args.limit}-{args.part}of{args.parts}"
    if os.environ.get("SWIFT_BUILD"):
        file = "native-"+file
    (OUT/f"{file}.json").write_text(json.dumps(dict(elapsed=duration,args=vars(args),
                                                    stats=stats,rows=result)))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("level",nargs="?",default="1ply")
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--games",type=int,default=0)
    parser.add_argument("--limit",type=int,default=0)
    parser.add_argument("--suite",default="unlimited")
    parser.add_argument("--part",type=int,default=0)
    parser.add_argument("--parts",type=int,default=1)
    run(parser.parse_args())
