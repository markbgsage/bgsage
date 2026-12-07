"""Generate and freeze whole-game partitions for the larger S11R2 cube-vig experiment."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import heapq
import json
import math
import os
from pathlib import Path
import random

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("BGSAGE_BUILD_DIR", str(REPO / "logs/cube_vig_population_preroll/native"))
import replication_games as generation
from bgsage import STARTING_BOARD, possible_moves
from bgsage.weights import default_weights, bearoff_db_path
from features import native, BgBotAnalyzer
from network_routes import OnePlyRouter
from preroll_population import sha, state_id, write_lines
from replication_games import Panel, digest_key, owner_for, write_json

OUT = REPO / "logs/cube_vig_population_large"
PANELS = {
    split: Panel(f"large-{split}", games, draw, seed, 3103052991, f"large-{split}-turn-draw-v1")
    for split, games, draw, seed in (
        ("train", 4000, 10000, 2519967338),
        ("validation", 800, 2000, 3054798101),
        ("test", 1600, 4000, 2035591254),
    )
}
NATIVE_SHA = "a11a9f77404c61308553728d36a94099632c6c4405948891b8b875a48762fd50"


def write_frozen(path, content):
    if path.exists():
        if json.loads(path.read_bytes()) != content:
            raise ValueError(f"Frozen specification changed in {path}")
    else:
        write_json(path, content)


def init_worker(threads):
    global engine
    engine = BgBotAnalyzer(eval_level="2ply", cubeful=True, parallel_threads=threads)


def generate_one(task):
    out, split, number = task
    panel = PANELS[split]
    path = out / split / "games" / f"{number:04d}.json"
    if not path.exists():
        write_json(path, generation.game(number, engine, panel))
    return number


def generate(out, split, workers, threads):
    out.mkdir(exist_ok=True, parents=True)
    digest = sha(Path(native.__file__))
    if digest != NATIVE_SHA:
        raise ValueError(f"Select the prior study's S11R2 reference extension. Actual SHA256 {digest}")
    protocol = dict(algorithm="Janowski", model="stage11r", depth=2,
                    jacoby=True, beavers=True, max_cube_value=0, native_sha256=digest,
                    weights={Path(p).name: sha(Path(p)) for p in default_weights().weight_paths_list},
                    bearoff_sha256=sha(Path(bearoff_db_path())),
                    game_generator_sha256=sha(Path(generation.__file__)),
                    panels={k:dict(game_count=p.game_count, sample=p.draw_size, game_seed=p.dice_seed,
                                   game_key=p.game_key, draw_key=p.draw_key) for k,p in PANELS.items()},
                    sampling="Uniform SHA-ranked nonopening realized pre-offer turns without replacement within each whole-game split.")
    write_frozen(out/"sampling_plan.json",protocol)
    (out/split/"games").mkdir(exist_ok=True,parents=True)
    count = PANELS[split].game_count
    with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(threads,)) as executor:
        tasks = ((out,split,n) for n in range(1,count+1))
        for n in executor.map(generate_one, tasks, chunksize=4):
            if n % 100 == 0:
                print(f"{split}: generated {n}/{count}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=list(PANELS))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    generate(args.out, args.split, args.workers, args.threads)
