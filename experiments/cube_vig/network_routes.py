"""Recover the actual production 1P probability source for each cube-vig record.

A slot is the native routing index. Several slots load the same file;
`network` names the actual weights. -1 denotes bearoff DB, -2 terminal.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from features import PRODUCTION_MODEL, REPO, native
from bgsage.weights import bearoff_db_path, default_weights

RUN = REPO / "logs" / "cube_vig"
BEAROFF, TERMINAL = -1, -2


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _boards(row):
    if row["perspective"] == "pre_roll":
        # The NN is trained from the previous mover's perspective. The native
        # cube-decision call routes and evaluates that flipped board, then inverts.
        previous_mover = native.flip_board(row["board"])
        return previous_mover, previous_mover
    if row["perspective"] == "post_move":
        board = row["board"]
        return board, row.get("parent_board") or board
    raise ValueError(f"Unknown perspective: {row['perspective']}")


class OnePlyRouter:
    def __init__(self):
        self.config = default_weights()
        cfg = self.config
        if PRODUCTION_MODEL != "stage11r" or cfg.strategy_type != "backgame_pair_phased":
            raise ValueError("This experiment is pinned to phased Stage 11R2")
        self.strategy = native.create_strategy(cfg.strategy_type, cfg.weight_paths_list, cfg.hidden_sizes_list)
        self.db = native.BearoffDB()
        self.db_path = bearoff_db_path()
        if not self.db_path or not self.db.load(self.db_path):
            raise RuntimeError("The frozen 1P analyzer requires the game's bearoff database")
        self.names = {}
        for i, path in enumerate(cfg.weight_paths_list):
            filename = Path(path).name
            name = filename.split("_", 2)[2].split(".weights")[0]
            self.names[i] = (cfg.plan_names[i], name, filename)
        self.names[BEAROFF] = ("bearoff_db", "bearoff_db", "")
        self.names[TERMINAL] = ("terminal", "terminal", "")

    def slot(self, row):
        board, route_board = _boards(row)
        # Mirror the actual BearoffStrategy wrapper order. The inner network
        # has a separate terminal shortcut; a DB-eligible terminal uses DB.
        if self.db.is_bearoff(board):
            return BEAROFF
        if native.check_game_over(board):
            return TERMINAL
        return self.strategy.select_nn_idx(route_board)


def build_routes(rows, router=None):
    """Return arrays in the supplied order; suitable for unlabelled inference."""
    if router is None:
        router = OnePlyRouter()
    route = np.array([router.slot(row) for row in rows], dtype=np.int16)
    return dict(row_ids=np.array([r["id"] for r in rows]), route=route,
                route_name=np.array([router.names[s][0] for s in route]),
                network=np.array([router.names[s][1] for s in route]),
                weight_file=np.array([router.names[s][2] for s in route]))


def verify_probabilities(rows, routes, router, frozen_probs):
    """Independently forward each declared physical file to reproduce the frozen outputs."""
    cfg = router.config
    models = {}
    for slot in set(routes["route"]):
        if slot < 0:
            continue
        path = cfg.weight_paths_list[slot]
        if path not in models:
            models[path] = native.NNStrategy(path, cfg.hidden_sizes_list[slot], 196 if slot == 0 else 244)
    max_difference = 0.0
    for i, row in enumerate(rows):
        board, parent = _boards(row)
        slot = routes["route"][i]
        if slot == BEAROFF:
            q = router.db.lookup_probs(board, post_move=True)
        elif slot == TERMINAL:
            outcome = native.check_game_over(board)
            q = [outcome > 0, outcome >= 2, outcome == 3, outcome <= -2, outcome == -3]
        else:
            # Single-network strategy cannot switch to a different slot. With
            # the correct model on the board it must agree with phased dispatch.
            q = models[cfg.weight_paths_list[slot]].evaluate_board(board, parent)["probs"]
        if row["perspective"] == "pre_roll":
            q = [np.float32(1.-q[0]), q[3], q[4], q[1], q[2]]
        difference = np.max(np.abs(np.asarray(q) - frozen_probs[i]))
        if not np.isfinite(difference) or difference > 2e-6:
            raise RuntimeError(f"{row['id']}: selected slot {slot} differs by {difference}")
        max_difference = max(max_difference, float(difference))
    return max_difference


def freeze(run):
    feature_info = json.loads((run / "features.provenance.json").read_bytes())
    assert _sha(run / "dataset.jsonl") == feature_info["source_sha256"]
    assert _sha(run / "features.npz") == feature_info["features_sha256"]
    assert _sha(native.__file__) == feature_info["binary_sha256"]
    for relative, digest in feature_info["inputs"].items():
        assert _sha(REPO / relative) == digest
    with (run / "dataset.jsonl").open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream]
    router = OnePlyRouter()
    result = build_routes(rows, router)
    with np.load(run / "features.npz", allow_pickle=False) as z:
        assert np.array_equal(result["row_ids"], z["row_ids"])
        error = verify_probabilities(rows, result, router, z["probs"])
    output = run / "network_routes.npz"
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **result)
    temporary.replace(output)
    summary = {"rows_verified":len(rows), "max_abs_probability_difference":error,
               "model":PRODUCTION_MODEL, "binary_sha256":feature_info["binary_sha256"],
               "dataset_sha256":feature_info["source_sha256"], "features_sha256":feature_info["features_sha256"],
               "routes_sha256":_sha(output), "script_sha256":_sha(__file__),
               "nominal_slot_counts":dict(Counter(map(str, result["route"]))),
               "physical_network_counts":dict(Counter(result["network"].tolist())),
               "weights_by_slot":{str(s):list(t) for s,t in router.names.items()}}
    (run / "network_routes.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{len(rows)} rows, maximum probability difference {error:g}, {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    freeze(parser.parse_args().run)

