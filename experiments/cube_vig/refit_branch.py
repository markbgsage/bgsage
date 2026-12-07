"""Refit the S11 branch network from frozen training features and rollout labels."""
import argparse
import json
import os
from pathlib import Path
import pickle

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
os.environ.setdefault("BGSAGE_BUILD_DIR", str(REPO/"build"))
from benchmark import sha
from population_models import data, fit_direct, read_labels


def refit(run):
    lock = json.loads((run/"models/lock.json").read_bytes())
    train = run/"train"
    features = train/"features"
    labels_path = train/"labels/labels.jsonl"
    if sha(labels_path) != lock["label_sha256"]["train"]:
        raise ValueError("Training labels differ from the locked experiment")
    rows, features = data(train, features)
    refs = read_labels(rows, labels_path, {"train"})
    epochs = int(lock["selected"]["branch_net"])
    model = fit_direct(features, refs, "neural", epochs)
    frozen_path = run/"models/winner.pkl"
    if sha(frozen_path) != lock["winner_sha256"]:
        raise ValueError("Reference parameters differ from the locked experiment")
    frozen = pickle.loads(frozen_path.read_bytes())
    for key in ("weights", "scale"):
        for result, expected in zip(model[key], frozen["model"][key], strict=True):
            np.testing.assert_allclose(result, expected, atol=2e-6, rtol=2e-6)
    print(f"Reproduced branch parameters from {len(rows):,} training turns and {epochs} epochs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=REPO/"logs/cube_vig_population_bounded_refresh")
    with threadpool_limits(1):
        refit(parser.parse_args().run)
