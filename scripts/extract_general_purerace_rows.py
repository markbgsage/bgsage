#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Sample the GNUbg pure-race corpus as a guard set for retraining net 00.

The new pure-race data (``data/s11-purerace-*``, see PURERACE_RETRAIN.md) comes
from Sage 1-ply self-play and is weighted towards long races. Net 00 also
values every pure race an N-ply search or a standalone evaluation reaches,
which that data covers only in part. This script writes a deterministic
sample of ``purerace-train-data`` -- GNUbg targets, the data net 00 was
originally trained on -- in the rollout row format (26 ints + 5 probs)
``run_s11_containment_sl.py`` reads, to train alongside the new rows as the
"general" group (the containment net's lesson: a net trained only on its new
family rows regressed on the ordinary positions its old data covered).

The whole corpus is 516,818 rows, about 48 MB in this format, and is
git-ignored; the sample is what gets committed. Rows are kept by a salted
hash of the board, so the sample is stable and independent of the trainer's
own holdout split (MD5 of the unsalted board).

Usage:
    py -3.14 scripts/extract_general_purerace_rows.py [--data-dir DIR] [--keep 0.2]
    -> data/s11-purerace-general-rollout
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_DATA = _PROJECT_ROOT / "data"
if str(_PROJECT_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "python"))

NET = 0


def kept(board, keep: float) -> bool:
    key = ("purerace-guard " + " ".join(str(x) for x in board)).encode()
    return int.from_bytes(hashlib.sha1(key).digest()[:4], "big") < keep * 2**32


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(_DATA),
                        help="Folder holding purerace-train-data (git-ignored; the Dropbox copy "
                             "of bgsage/data has it)")
    parser.add_argument("--keep", type=float, default=0.2, help="Fraction of the corpus to keep")
    parser.add_argument("--model", default="stage11r", help="Model whose routing defines net 00")
    parser.add_argument("--out", default="s11-purerace-general-rollout")
    args = parser.parse_args()

    import bgbot_cpp
    from bgsage.data import load_gnubg_training_data
    from bgsage.weights import WeightConfig

    w = WeightConfig.from_model(args.model)
    router = bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    t0 = time.time()
    boards, targets = load_gnubg_training_data(str(Path(args.data_dir) / "purerace-train-data"))
    n_out = other_net = 0
    with (_DATA / args.out).open("w", encoding="utf-8", newline="\n") as out:
        for b, p in zip(boards.tolist(), targets.tolist()):
            b = [int(x) for x in b]
            if router.select_nn_idx(b) != NET:
                other_net += 1
                continue
            if not kept(b, args.keep):
                continue
            out.write(" ".join(str(x) for x in b) + " "
                      + " ".join(f"{float(x):.4f}" for x in p) + "\n")
            n_out += 1
    print(f"purerace-train-data: {len(boards)} rows, {other_net} not routed to net {NET:02d}; "
          f"wrote data/{args.out}: {n_out} rows ({100 * n_out / len(boards):.1f}%) "
          f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
