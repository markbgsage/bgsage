"""Interleave old and new public S11 evaluations on one CPU and identical positions.

Each --before/--after directory holds a native extension. Supply matching analyzer.py
sources if the public wrapper changed. Output files retain every measured call.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import os
import statistics
import subprocess
import sys


def summarize(before, after):
    if before["draw_sha256"] != after["draw_sha256"]:
        raise ValueError("Draw hashes differ")
    stats = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for old, new in zip(before["measured_calls"], after["measured_calls"], strict=True):
        for key in ("id", "rep", "scenario"):
            if old[key] != new[key]:
                raise ValueError(f"Unmatched timed position or repetition for {key}")
        for tag, row in (("before", old), ("after", new)):
            for model in ("janowski", "branch_net"):
                stats[row["scenario"]][f"{tag}_{model}_us"][row["id"]].append(row[model])
    # Each draw occurrence has the same weight even if a scheduler interruption
    # lands inside one of its repetitions.
    return {scenario: {name: round(statistics.fmean(statistics.median(v) for v in cells.values()), 5)
                       for name, cells in columns.items()} for scenario, columns in stats.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--before-analyzer", type=Path)
    parser.add_argument("--after-analyzer", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--disjoint-boards", action="store_true",
                        help="Time each distinct board at one rule only in each fresh process.")
    args = parser.parse_args()
    driver = Path(__file__).with_name("match_fast_latency.py")
    args.output.mkdir(parents=True, exist_ok=True)
    profiles = [
        ("1p", "cube", 1, 4000, 4, 0, 200),
        ("2p", "cube", 2, 384, 4, 0, 16),
        ("checker1-cap0", "checker", 1, 384, 4, 0, 32),
        ("cube2-cap4", "cube", 2, 384, 4, 4, 16),
        ("3p", "cube", 3, 32, 2, 0, 2),
    ]
    if args.disjoint_boards:
        profiles = [(label, action, ply, min(count * 5, 4000), 1, cap, block)
                    for label, action, ply, count, _, cap, block in profiles]
    report = dict(cpu=args.cpu, aggregate="Mean across draw occurrences of per-occurrence median elapsed microseconds",
                  disjoint_boards=args.disjoint_boards,
                  workloads={})
    for label, action, ply, count, reps, cap, block in profiles:
        processes = []
        working = []
        try:
            for tag, build, source in [("before", args.before, args.before_analyzer),
                                       ("after", args.after, args.after_analyzer)]:
                cmd = [sys.executable, str(driver), "--build", str(build), "--action", action,
                       "--ply", str(ply), "--positions", str(count), "--repetitions", str(reps),
                       "--cpu", str(args.cpu), "--max-cube-value", str(cap), "--paired-block", str(block),
                       "--output", str(args.output / f"{tag}_{label}.json")]
                if source:
                    cmd += ["--analyzer-source", str(source)]
                if args.disjoint_boards:
                    cmd.append("--disjoint-boards")
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                        creationflags=subprocess.ABOVE_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0)
                processes.append(proc)
                if proc.stdout.readline().strip() != "READY":
                    raise RuntimeError(f"{tag} failed to initialize for {label}")
                working.append(True)
            round_number = 0
            while any(working):
                for side in ((0, 1) if round_number % 2 == 0 else (1, 0)):
                    if not working[side]:
                        continue
                    proc = processes[side]
                    proc.stdin.write("\n")
                    proc.stdin.flush()
                    working[side] = proc.stdout.readline().strip() == "READY"
                if working[0] != working[1]:
                    raise RuntimeError("Expected both builds to run the same number of blocks")
                round_number += 1
            for proc in processes:
                proc.stdout.read()
                if proc.wait():
                    raise RuntimeError(f"Failed to collect {label}")
            before, after = [json.loads((args.output / f"{tag}_{label}.json").read_bytes())
                             for tag in ("before", "after")]
            report["draw_sha256"] = before["draw_sha256"]
            report["models"] = {tag: {key: row[key] for key in ("native_sha256", "analyzer_sha256")}
                                for tag, row in (("before", before), ("after", after))}
            report["workloads"][label] = dict(positions=before["positions"], repetitions=reps, action=action, ply=ply,
                                              max_cube_value=cap, paired_block=block, stats=summarize(before, after))
            print(label, flush=True)
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
