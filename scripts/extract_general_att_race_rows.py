#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Pull the rows S11R2 routes to net 05 (att_race) out of the GNUbg corpus.

The att_race retraining data from Sage self-play (``data/s11-att-race-*``,
see ATT_RACE_RETRAIN.md) covers the positions 1-ply play has net 05 value.
N-ply leaves and standalone evaluations route a board by ITSELF, so net 05
also serves every board whose own plan pair is (attacking, racing). This
script writes those rows of ``contact-train-data`` / ``crashed-train-data``
-- GNUbg targets, the data net 05 was originally trained on -- in the
rollout row format (26 ints + 5 probs) ``run_s11_containment_sl.py`` reads,
to train alongside the new rows as the "general" group (the containment
net's lesson: a net trained only on its new family rows regressed on the
ordinary positions its old data covered).

Usage:
    py -3.14 scripts/extract_general_att_race_rows.py [--data-dir DIR]
    -> data/s11-att-race-general-rollout
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_DATA = _PROJECT_ROOT / "data"
if str(_PROJECT_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "python"))

NET = 5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(_DATA),
                        help="Folder holding contact-train-data and crashed-train-data "
                             "(git-ignored; the Dropbox copy of bgsage/data has them)")
    parser.add_argument("--model", default="stage11r", help="Model whose routing defines net 05")
    parser.add_argument("--out", default="s11-att-race-general-rollout")
    args = parser.parse_args()

    import bgbot_cpp
    from bgsage.data import load_gnubg_training_data
    from bgsage.weights import WeightConfig

    w = WeightConfig.from_model(args.model)
    router = bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    t0, n_out = time.time(), 0
    with (_DATA / args.out).open("w", encoding="utf-8", newline="\n") as out:
        for name in ("contact-train-data", "crashed-train-data"):
            boards, targets = load_gnubg_training_data(str(Path(args.data_dir) / name))
            n_file = 0
            for b, p in zip(boards.tolist(), targets.tolist()):
                b = [int(x) for x in b]
                if router.select_nn_idx(b) != NET:
                    continue
                out.write(" ".join(str(x) for x in b) + " "
                          + " ".join(f"{float(x):.4f}" for x in p) + "\n")
                n_file += 1
            print(f"  {name}: {n_file} of {len(boards)} rows route to net {NET:02d} "
                  f"({100 * n_file / len(boards):.2f}%)", flush=True)
            n_out += n_file
    print(f"wrote data/{args.out}: {n_out} rows in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
