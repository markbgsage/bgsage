"""Time public S11 cube actions on identical held-out turns across builds.

Run once per extension in a fresh process. Keep --positions, --seed, --threads,
--cpu, --repetitions and --ply fixed for comparisons. Example:

    python experiments/cube_vig/match_fast_latency.py --build build --ply 2 \
        --positions 64 --output logs/timing_2ply.json
"""
import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time

from verify_native_rule_transfer import ARCHIVE, DRAW, ROOT, SCENARIOS, read_locked


def pin_cpu(index):
    if index is None:
        return
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << index):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.sched_setaffinity(0, {index})


def summary(values):
    ordered = sorted(values)
    return dict(n=len(values), mean_us=statistics.fmean(values),
                median_us=statistics.median(values), p95_us=ordered[math.ceil(.95 * len(values)) - 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ply", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--positions", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=261207)
    parser.add_argument("--cpu", type=int, help="Pin this process to one logical CPU")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--scenario", choices=SCENARIOS, action="append")
    parser.add_argument("--model", choices=("janowski", "branch_net"), action="append")
    args = parser.parse_args()
    if min(args.positions, args.repetitions, args.threads) < 1 or args.positions > 4000:
        parser.error("Expected 1–4,000 positions and positive repetitions and threads")
    if args.cpu is not None and args.threads != 1:
        parser.error("Pinning one CPU requires a single search thread")
    pin_cpu(args.cpu)
    scenarios = args.scenario or list(SCENARIOS)
    models = args.model or ["janowski", "branch_net"]
    build = args.build.resolve()
    os.environ["BGSAGE_BUILD_DIR"] = str(build)
    sys.path[:0] = [str(build), str(ROOT / "python")]
    if os.name == "nt":
        dirs = [build]
        if cuda := os.environ.get("CUDA_PATH"):
            dirs.extend([Path(cuda) / "bin", Path(cuda) / "bin/x64"])
        dll_handles = [os.add_dll_directory(str(p)) for p in dirs if p.is_dir()]
    import bgbot_cpp
    from bgsage import BgBotAnalyzer, WeightConfig

    extension = Path(bgbot_cpp.__file__).resolve()
    if extension.parent != build:
        raise ValueError(f"Wrong extension loaded: {extension}")
    lock = json.loads((ARCHIVE / "manifest.json").read_bytes())["prediction_locks"]["test"]
    draw = read_locked(DRAW, lock["draw_sha256"])
    forecasts = read_locked(ARCHIVE / "forecasts/test.jsonl.gz", lock["predictions_sha256"])
    dead = {(p["id"], p["scenario"]): p["nd_dead"] for p in forecasts}
    rng = random.Random(args.seed)
    indices = list(range(len(draw)))
    rng.shuffle(indices)
    indices = indices[:args.positions]
    order = {index: n for n, index in enumerate(indices)}
    weights = WeightConfig.from_model("stage11r")
    engines = {model: BgBotAnalyzer(weights=weights, eval_level=f"{args.ply}ply",
                                    cube_vig=model, parallel_threads=args.threads) for model in models}
    tasks = [(i, s) for i in indices for s in scenarios]

    def position(i, scenario):
        row = draw[i]
        a1, a2 = SCENARIOS[scenario]
        both_on = scenario == "money_on"
        return dict(board=row["board"], cube_value=row["cube_value"], cube_owner=row["owner"],
                    away1=a1, away2=a2, jacoby=both_on, beaver=both_on)

    # Warm code paths and allocations. The 2P/3P public analyzer clears the
    # native search caches after each action. Also clear before the timed call.
    def clear(engine):
        if args.ply > 1:
            engine._analyzer._inner._strategy_nply.clear_cache()

    for engine in engines.values():
        for scenario in scenarios:
            engine.cube_action(**position(indices[0], scenario))
            clear(engine)
    values = {(s, m): [] for s in scenarios for m in models}
    by_position = []
    wall = time.perf_counter()
    cpu = time.process_time()
    gc.disable()
    try:
        for rep in range(args.repetitions):
            rng.shuffle(tasks)
            for i, s in tasks:
                pos = position(i, s)
                seq = list(models)
                if (order[i] + scenarios.index(s) + rep) % 2:
                    seq.reverse()
                entry = dict(id=draw[i]["id"], scenario=s, rep=rep, dead=dead[draw[i]["id"], s])
                for m in seq:
                    engine = engines[m]
                    clear(engine)
                    start = time.perf_counter_ns()
                    answer = engine.cube_action(**pos)
                    duration = (time.perf_counter_ns() - start) / 1000
                    if not math.isfinite(answer.optimal_equity):
                        raise ValueError(f"Nonfinite equity for {entry}")
                    values[s, m].append(duration)
                    entry[m] = duration
                by_position.append(entry)
    finally:
        gc.enable()
    result = dict(build=str(build), native_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),
                  draw_sha256=lock["draw_sha256"], positions=len(indices), seed=args.seed,
                  ply=args.ply, threads=args.threads, cpu_affinity=args.cpu, repetitions=args.repetitions,
                  platform=platform.platform(), processor=platform.processor(), python=sys.version,
                  wall_s=time.perf_counter() - wall, cpu_s=time.process_time() - cpu,
                  statistics={s: {m: summary(values[s, m]) for m in models} for s in scenarios},
                  measured_calls=by_position)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "measured_calls"}, indent=2))


if __name__ == "__main__":
    main()
