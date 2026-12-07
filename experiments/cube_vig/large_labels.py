"""Generate and verify the three larger population rollout datasets on the frozen S11R2."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("BGSAGE_BUILD_DIR", str(REPO / "logs/cube_vig_population_preroll/native"))
import preroll_labels
import preroll_population
import preroll_reference_audit

ROOT = REPO / "logs/cube_vig_population_large"
FROZEN_NATIVE = "a11a9f77404c61308553728d36a94099632c6c4405948891b8b875a48762fd50"
# The order allows training to begin as soon as the first two label sets finish.
SPLITS = (("validation", 2000, 1509418), ("train", 10000, 2509418), ("test", 4000, 3509418))
BATCHES = 4
TRIALS = 144


def trial_seeds(draw, preferred, previous):
    keys = sorted({preroll_labels.key(row) for row in draw})
    # Native rollouts accept 32-bit seeds. At this sample size independently
    # truncated hashes can collide. Choose the first collision-free master
    # using only frozen board IDs, before looking at any labels.
    while True:
        seeds = set()
        for key in keys:
            for rep in range(BATCHES):
                digest = hashlib.sha256(preroll_labels.serialize([preferred, key, rep]).encode()).digest()
                seeds.add(int.from_bytes(digest[:4], "big"))
        if len(seeds) == BATCHES * len(keys) and not seeds.intersection(previous):
            return preferred, seeds
        preferred += 1


def run(out, workers, threads):
    if preroll_labels.sha(preroll_labels.native.__file__) != FROZEN_NATIVE:
        raise ValueError("Select the frozen S11R2 reference extension with BGSAGE_BUILD_DIR")
    used_seeds = set()
    for split, size, preferred in SPLITS:
        path = out / split
        manifest = path / "manifest.json"
        while not manifest.is_file():
            time.sleep(10)
        draw_path = path / "draw.jsonl"
        frozen = json.loads(manifest.read_bytes())
        if frozen["outputs"]["draw.jsonl"] != preroll_labels.sha(draw_path):
            raise ValueError(f"{split} draw hash changed since freeze")
        rows = preroll_population.read(draw_path)
        if len(rows) != size or any(r["split"] != split for r in rows):
            raise ValueError(f"Incomplete {split} draw")
        master, seeds = trial_seeds(rows, preferred, used_seeds)
        used_seeds.update(seeds)
        labels = path / "labels"
        print(f"{split}: {len(rows)} visits, {len(seeds)} batches, master seed {master}", flush=True)
        rollout_args = argparse.Namespace(draw=draw_path, out=labels, batches=BATCHES, test_batches=BATCHES,
                                         trials=TRIALS, workers=workers, threads=threads, seed=master, final_only=True)
        if not (path / "label_manifest.json").exists():
            preroll_labels.run(rollout_args)
        preroll_population.assemble(path, labels / "labels.jsonl")
        preroll_reference_audit.run(labels)
    print("Complete: 16000 occurrence labels in three disjoint game partitions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=9)
    args = parser.parse_args()
    if min(args.workers, args.threads) < 1:
        sys.exit("workers and threads must be positive")
    run(args.out, args.workers, args.threads)
