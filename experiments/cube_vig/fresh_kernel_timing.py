"""Compare two cube-kernel executables in fresh processes on one logical CPU.

Build fresh_kernel.cpp with the same Release and architecture flags as the
engine, linking each revision's bgbot_lib and CUDA stub. For example, from
an x64 Visual Studio developer shell (replace BUILD with the revision):

    cl /EHsc /MD /O2 /arch:AVX2 /std:c++17 /Icpp/include experiments/cube_vig/fresh_kernel.cpp /FeBUILD/kernel.exe /link BUILD/bgbot_lib.lib BUILD/bgbot_cuda_stub.lib

Generate a frozen input file with fresh_kernel_inputs.py --build BEFORE
--output INPUTS. Run this script with --before BEFORE/kernel.exe, --after
AFTER/kernel.exe, --inputs INPUTS, --cpu INDEX and --output REPORT. It
alternates revisions every block of distinct boards, restarts both processes
for each repetition and model, and returns median nanoseconds per fresh board.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
import statistics
import subprocess

from match_fast_latency import pin_cpu
from verify_native_rule_transfer import SCENARIOS


def paired_trial(builds, inputs, model, block_size, reverse):
    """Time identical virgin boards on both revisions back-to-back."""
    processes = []
    results = {tag: {} for tag, _ in builds}
    flags = subprocess.ABOVE_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    try:
        for _, exe in builds:
            command = [str(exe.resolve()), str(inputs), model, str(block_size)]
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    creationflags=flags, text=True)
            processes.append(proc)
            if proc.stdout.readline().strip() != "READY":
                raise RuntimeError(f"{exe} failed during warmup")
        block = 0
        while True:
            rows = {}
            for side in ((1, 0) if ((block + reverse) % 2) else (0, 1)):
                proc = processes[side]
                proc.stdin.write("\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if line:
                    scenario, n, ns, cycles = map(int, line.split())
                    rows[side] = (scenario, n, ns, cycles)
            if not rows:
                break
            if len(rows) != 2 or rows[0][:2] != rows[1][:2]:
                raise ValueError(f"Mismatched paired native block {rows}")
            for side, (scenario, n, ns, cycles) in rows.items():
                tag = builds[side][0]
                total = results[tag].setdefault(scenario, [0, 0, 0])
                total[0] += n
                total[1] += ns
                total[2] += cycles
            block += 1
        for proc in processes:
            if proc.wait():
                raise RuntimeError(f"Native timing failed for {model}")
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--block", type=int, default=512)
    args = parser.parse_args()
    if args.repetitions < 2 or args.block < 1:
        parser.error("At least two repetitions and a positive block size are required")
    pin_cpu(args.cpu)
    cells = {s: {} for s in SCENARIOS}
    cycles = {s: {} for s in SCENARIOS}
    positions = {}
    builds = [("before", args.before), ("after", args.after)]
    models = ["janowski", "branch_net"]
    for rep in range(args.repetitions):
        for model in models if rep % 2 == 0 else reversed(models):
            trial = paired_trial(builds, args.inputs, model, args.block, rep + models.index(model))
            for tag, totals in trial.items():
                if len(totals) != len(SCENARIOS):
                    raise ValueError(f"Expected five scenarios, got {len(totals)}")
                for index, scenario in enumerate(SCENARIOS):
                    n, ns, cpu_cycles = totals[index]
                    if n < 1 or positions.setdefault(scenario, n) != n:
                        raise ValueError(f"Mismatched case count for {scenario}")
                    cells[scenario].setdefault(f"{tag}_{model}", []).append(ns / n)
                    if cpu_cycles:
                        cycles[scenario].setdefault(f"{tag}_{model}", []).append(cpu_cycles / n)
    report = dict(cpu=args.cpu, repetitions=args.repetitions, paired_block=args.block,
                  input_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
                  executable_sha256={tag:hashlib.sha256(exe.read_bytes()).hexdigest() for tag,exe in builds},
                  positions=positions, median_ns={s:{k:round(statistics.median(v),4) for k,v in c.items()}
                                                 for s,c in cells.items()}, repetitions_ns=cells,
                  median_thread_cycles={s:{k:round(statistics.median(v), 2) for k,v in c.items()}
                                        for s,c in cycles.items()})
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report["median_ns"], indent=2))


if __name__ == "__main__":
    main()
