"""Generate additional training targets from the exhaustive b640d97 branch_net engine.

Point --build at that revision's Python extension, built for the running interpreter.
Each score draws independently from the original occurrence-weighted split.
Targets are final no-double and ordinary accept equities in *each branch's own* units.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCORES = {
    "train": [(1,5),(5,1),(2,2),(2,3),(3,2),(2,5),(5,2),(3,3),(3,4),(4,3),(4,4),
              (4,6),(6,4),(5,5),(5,7),(7,5),(7,9),(9,7),(9,9),(3,11),(11,3),
              (11,15),(15,11),(17,17)],
    "validation": [(1,7),(7,1),(2,6),(6,2),(4,5),(6,9),(13,7)],
    "test": [(4,7),(6,5),(2,8),(9,3),(15,5)],
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"logs/cube_vig_match_fast")
    parser.add_argument("--count", type=int, default=1800)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--split", choices=SCORES, action="append")
    args = parser.parse_args()
    build = args.build.resolve()
    sys.path[:0] = [str(build), str(ROOT/"python")]
    if os.name == "nt":
        dll_dirs = [build]
        if cuda := os.environ.get("CUDA_PATH"):
            dll_dirs.extend([Path(cuda)/"bin", Path(cuda)/"bin/x64"])
        handles = [os.add_dll_directory(str(p)) for p in dll_dirs if p.is_dir()]
    import bgbot_cpp as native
    from bgsage import WeightConfig, batch_cube_action
    if Path(native.__file__).resolve().parent != build:
        raise ValueError("Unexpected native build")
    weights = WeightConfig.from_model("stage11r")
    # A later branch_net can have the same API and different prices. Check a
    # frozen set of live training turns before generating new teacher labels.
    with gzip.open(HERE/"artifacts_rule_transfer/forecasts/train.jsonl.gz", "rt") as f:
        import itertools
        probes = list(itertools.islice((p for line in f if (p := json.loads(line))["scenario"] == "match_2_4"
                      and not p["nd_dead"] and not p["exact"]), 24))
    with gzip.open(HERE/"artifacts/cube_vig_population_bounded_refresh/train/draw.jsonl.gz", "rt") as f:
        boards = {r["id"]: r["board"] for line in f if (r := json.loads(line))}
    positions = [dict(board=boards[p["id"]], cube_owner=p["owner"], cube_value=p["cube_value"],
                      away1=2, away2=4) for p in probes]
    check = batch_cube_action(positions, weights=weights, cube_vig="branch_net", jacoby=False, beaver=False,
                              n_threads=args.threads)
    if any(abs(d.equity_nd-p["roll21"]["nd"]) > 3e-6 or abs(d.equity_dt-p["roll21"]["dt"]) > 3e-6
           for p,d in zip(probes, check, strict=True)):
        raise ValueError("The requested extension does not reproduce the published 21-roll teacher")
    args.output.mkdir(parents=True, exist_ok=True)
    for split, scores in SCORES.items():
        if args.split and split not in args.split:
            continue
        with gzip.open(HERE/"artifacts/cube_vig_population_bounded_refresh"/split/"draw.jsonl.gz", "rt") as f:
            draw = [json.loads(row) for row in f]
        target = args.output/f"{split}_extra.jsonl.gz"
        temp = target.with_suffix(".partial")
        with gzip.open(temp, "wt", newline="\n", encoding="utf8") as out:
            for a,b in scores:
                count = min(args.count, 512) if split == "test" else args.count
                rows = random.Random(716189 + a*100 + b).sample(draw, min(count, len(draw)))
                positions = [dict(board=r["board"], cube_owner=r["owner"], cube_value=r["cube_value"],
                                  away1=a, away2=b) for r in rows]
                decisions = batch_cube_action(positions, weights=weights, cube_vig="branch_net",
                                              jacoby=False, beaver=False, n_threads=args.threads)
                for r,d in zip(rows, decisions, strict=True):
                    stake = r["cube_value"]
                    mwc = native.eq2mwc(d.equity_dt, a, b, stake, False)
                    dt = native.mwc2eq(mwc, a, b, 2*stake, False)
                    row = dict(id=r["id"],away1=a,away2=b,nd=d.equity_nd,dt=dt)
                    out.write(json.dumps(row, separators=(",",":"), allow_nan=False)+"\n")
                print(split, a, b, len(rows), flush=True)
        temp.replace(target)

if __name__ == "__main__":
    main()
