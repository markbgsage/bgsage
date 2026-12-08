"""Prepare disjoint physical boards for the one-pass native cube stopwatch.

Use the pre-optimization extension; both benchmark executables consume its
identical frozen probabilities. The stopwatch measures the cube calculation
after checker probabilities are already available.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

from verify_native_rule_transfer import ARCHIVE, DRAW, ROOT, SCENARIOS, read_locked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build = args.build.resolve()
    sys.path[:0] = [str(build), str(ROOT / "python")]
    if os.name == "nt":
        dirs = [build]
        if cuda := os.environ.get("CUDA_PATH"):
            dirs.extend([Path(cuda) / "bin", Path(cuda) / "bin/x64"])
        handles = [os.add_dll_directory(str(d)) for d in dirs if d.is_dir()]
    import bgbot_cpp
    from bgsage import BgBotAnalyzer, WeightConfig
    assert Path(bgbot_cpp.__file__).resolve().parent == build
    # Checker probabilities entering the vig calculation precede its optional
    # exact-cube settlement. The fixed Janowski selector exposes that input.
    engine = BgBotAnalyzer(weights=WeightConfig.from_model("stage11r"), cube_vig="janowski", parallel_threads=1)
    locks = json.loads((ARCHIVE / "manifest.json").read_bytes())["prediction_locks"]
    rows = []
    for split in ("train", "validation", "test"):
        path = DRAW.parents[1] / split / DRAW.name
        rows.extend(read_locked(path, locks[split]["draw_sha256"]))
    random.Random(261208).shuffle(rows)
    seen = set()
    owners = ["centered", "player", "opponent"]
    counts = [0] * len(SCENARIOS)
    with args.output.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            board = tuple(row["board"])
            if board in seen:
                continue
            seen.add(board)
            # Reserve 200 disjoint positions for startup, ensuring lazy table
            # initialization is complete before the first timed fresh board.
            i = len(seen)-1
            scenario = i % len(SCENARIOS)
            query = engine.cube_action(list(board), row["cube_value"], row["owner"])
            if i >= 200:
                counts[scenario] += 1
            print(int(i < 200), scenario, row["cube_value"], owners.index(row["owner"]), *board,
                  *query.probs.to_list(), file=f)
    print(json.dumps({"distinct_boards":len(seen), "timed_per_rule":counts, "warmup":200,
                      "sha256":hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
