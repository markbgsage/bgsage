# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Fixed-seed rollout cases guarding the shared cubeful trial driver.

The recorded-rollout work (``RolloutStrategy.record_paths``) moved the body of
``cubeful_cube_decision`` into a driver shared with the recorder, and added
recording hooks to the trial loop. These cases pin production behavior with
recording off. The current fixtures include the next roller's cube option
when scoring checker plays and valuing the paired roll-luck controls. They also
cover S11's board-bounded checker probabilities and final cubeless estimates.
Unlimited fixtures use the rollout-calibrated Janowski contact and race indices.

Capture after verifying an intended change in play or evaluation:

    python tests/record_paths_regression_cases.py --write

Check by hand:

    python tests/record_paths_regression_cases.py --check
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
FIXTURE = TESTS_DIR / "fixtures" / "record_paths_regression.json"
_CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64"


def ensure_engine_importable() -> None:
    """Put the compiled module and the bgsage package on the import path.

    ``BGBOT_BUILD_DIR`` names the directory holding ``bgbot_cpp``; without it
    the repo's own ``build/`` is used. The CUDA build needs its runtime DLLs.
    """
    build = os.environ.get("BGBOT_BUILD_DIR") or str(ROOT / "build")
    if sys.platform == "win32":
        for d in (build, _CUDA_BIN):
            if os.path.isdir(d):
                os.add_dll_directory(d)
    for p in (build, str(ROOT / "python")):
        if p not in sys.path:
            sys.path.insert(0, p)


ensure_engine_importable()

import bgbot_cpp  # noqa: E402
from bgsage import STARTING_BOARD, BgBotAnalyzer, TrialEvalConfig  # noqa: E402
from bgsage.weights import WeightConfigPair  # noqa: E402

SEED = 20261128
# The fixtures were captured with this model. They guard the trial driver, not
# the model, so they stay on it when PRODUCTION_MODEL moves on. Likewise the
# cube vig: they were captured under Janowski, which S11 no longer defaults to.
MODEL = "stage11"
CUBE_VIG = "janowski"
THREADS = 8

OPENING = list(STARTING_BOARD)
CONTACT = [0, 0, -1, 0, 0, 2, 3, 3, 3, -1, 2, 0, -4, 0, 0, 0, 0, -3, 0, -4, -2, 0, 0, 0, 2, 0]
PRIMING = [0, -2, 0, 2, 0, 0, 4, 3, 2, 0, 0, 0, -4, 2, 0, 0, -1, -2, 2, -3, 0, -2, -1, 0, 0, 0]
RACE = [0, 1, 0, 3, 3, 3, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, -1, -2, -4, -1, -3, -1, -2, 0]
CHECKER_CONTACT = [0, 0, 0, -2, 2, 0, 4, 2, 2, 2, 1, 0, 0, 0, 0, 0, -3, -2, -2, -4, 2, -1, -1, 0, 0, 0]
CHECKER_MATCH = [0, 0, 0, 0, -1, 2, 4, -2, 2, 0, 2, 0, -2, 3, 1, 0, 0, -3, 0, -5, -2, 0, 0, 1, 0, 0]
CHECKER_RACE = [0, 3, 3, 3, 1, 2, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, -2, 0, -2, -3, 0]

MONEY = dict(away1=0, away2=0, is_crawford=False, jacoby=True, beaver=True)
MATCH_5_3 = dict(away1=5, away2=3, is_crawford=False, jacoby=False, beaver=False)

# (name, analyzer spec, api, kwargs)
CASES = [
    # Full rollouts (the simulator's configuration), cube and checker plies equal.
    ("cube_opening_1p", ("full", 1, 144), "cube_action",
     dict(board=OPENING, cube_value=1, cube_owner="centered", **MONEY)),
    ("cube_contact_1p", ("full", 1, 144), "cube_action",
     dict(board=CONTACT, cube_value=1, cube_owner="centered", **MONEY)),
    ("cube_match_1p", ("full", 1, 144), "cube_action",
     dict(board=PRIMING, cube_value=1, cube_owner="centered", **MATCH_5_3)),
    ("cube_race_1p", ("full", 1, 144), "cube_action",
     dict(board=RACE, cube_value=1, cube_owner="centered", **MONEY)),
    ("cube_contact_owned_1p", ("full", 1, 72), "cube_action",
     dict(board=CONTACT, cube_value=2, cube_owner="player", **MONEY)),
    ("cube_opening_2p", ("full", 2, 72), "cube_action",
     dict(board=OPENING, cube_value=1, cube_owner="centered", **MONEY)),
    ("cube_contact_2p", ("full", 2, 72), "cube_action",
     dict(board=CONTACT, cube_value=1, cube_owner="centered", **MONEY)),
    ("cube_match_2p", ("full", 2, 72), "cube_action",
     dict(board=PRIMING, cube_value=1, cube_owner="centered", **MATCH_5_3)),
    ("cube_race_2p", ("full", 2, 72), "cube_action",
     dict(board=RACE, cube_value=1, cube_owner="centered", **MONEY)),
    ("checker_opening_1p", ("full", 1, 72), "checker_play",
     dict(board=OPENING, die1=3, die2=1, cube_value=1, cube_owner="centered", **MONEY)),
    ("checker_contact_1p", ("full", 1, 72), "checker_play",
     dict(board=CHECKER_CONTACT, die1=6, die2=5, cube_value=1, cube_owner="centered", **MONEY)),
    ("checker_match_1p", ("full", 1, 72), "checker_play",
     dict(board=CHECKER_MATCH, die1=4, die2=5, cube_value=1, cube_owner="centered", **MATCH_5_3)),
    ("checker_race_1p", ("full", 1, 72), "checker_play",
     dict(board=CHECKER_RACE, die1=2, die2=2, cube_value=4, cube_owner="player", **MONEY)),
    ("checker_contact_2p", ("full", 2, 72), "checker_play",
     dict(board=CHECKER_CONTACT, die1=6, die2=5, cube_value=1, cube_owner="centered", **MONEY)),
    ("checker_match_2p", ("full", 2, 72), "checker_play",
     dict(board=CHECKER_MATCH, die1=4, die2=5, cube_value=1, cube_owner="centered", **MATCH_5_3)),
    # cubeful_evaluate_board (post-move, opponent's cube decision first).
    ("postmove_contact_1p", ("full", 1, 144), "post_move",
     dict(board=CHECKER_CONTACT, cube_value=1, cube_owner="centered",
          away1=0, away2=0, is_crawford=False, jacoby=True)),
    ("postmove_match_2p", ("full", 2, 72), "post_move",
     dict(board=CHECKER_MATCH, cube_value=1, cube_owner="centered",
          away1=5, away2=3, is_crawford=False, jacoby=False)),
    # Cubeless rollout_position (run_trials_parallel, no branches).
    ("cubeless_contact_1p", ("full", 1, 72), "cubeless",
     dict(board=CHECKER_CONTACT)),
    # Truncated levels exercise the truncation paths of the trial loop.
    ("cube_contact_1t", ("level", "truncated1", 0), "cube_action",
     dict(board=CONTACT, cube_value=1, cube_owner="centered", **MONEY)),
    ("checker_contact_2t", ("level", "truncated2", 0), "checker_play",
     dict(board=CHECKER_CONTACT, die1=6, die2=5, cube_value=1, cube_owner="centered", **MONEY)),
    # Target-SE batch mode (its own driver; shares the trial loop).
    ("cube_contact_batched_1p", ("batched", 1, 36), "cube_action",
     dict(board=CONTACT, cube_value=1, cube_owner="centered", **MONEY)),
]

_ANALYZERS: dict = {}


def analyzer_for(spec) -> BgBotAnalyzer:
    if spec in _ANALYZERS:
        return _ANALYZERS[spec]
    weights = WeightConfigPair.from_model(MODEL)
    kind = spec[0]
    if kind == "full":
        _, ply, n_trials = spec
        a = BgBotAnalyzer(
            eval_level="rollout", cubeful=True, parallel_threads=THREADS,
            n_trials=n_trials, truncation_depth=0, decision_ply=1,
            checker=TrialEvalConfig(ply=ply), cube=TrialEvalConfig(ply=ply),
            ultra_late_threshold=9999, seed=SEED, weights=weights, cube_vig=CUBE_VIG)
    elif kind == "batched":
        _, ply, n_trials = spec
        a = BgBotAnalyzer(
            eval_level="rollout", cubeful=True, parallel_threads=THREADS,
            n_trials=n_trials, truncation_depth=0, decision_ply=1,
            checker=TrialEvalConfig(ply=ply), cube=TrialEvalConfig(ply=ply),
            ultra_late_threshold=9999, seed=SEED, target_se=1e-9, max_batches=2,
            weights=weights, cube_vig=CUBE_VIG)
    else:
        a = BgBotAnalyzer(eval_level=spec[1], cubeful=True,
                          parallel_threads=THREADS, seed=SEED, weights=weights,
                          cube_vig=CUBE_VIG)
    _ANALYZERS[spec] = a
    return a


def _plain(x):
    if dataclasses.is_dataclass(x):
        return {k: _plain(v) for k, v in dataclasses.asdict(x).items()}
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def compute_case(case) -> dict:
    name, spec, api, kwargs = case
    a = analyzer_for(spec)
    a.reset_cancel()
    a.set_seed(SEED)
    kw = dict(kwargs)
    if api == "cube_action":
        return _plain(a.cube_action(kw.pop("board"), **kw))
    if api == "checker_play":
        board = kw.pop("board")
        return _plain(a.checker_play(board, kw.pop("die1"), kw.pop("die2"), **kw))
    if api == "post_move":
        return _plain(a.post_move_analytics(kw.pop("board"), **kw))
    if api == "cubeless":
        inner = a._analyzer._inner
        board = kw["board"]
        return _plain(dict(inner._rollout_strategy.evaluate_board(board, board)))
    raise ValueError(api)


def compute_all(names=None) -> dict:
    out = {}
    for case in CASES:
        if names is None or case[0] in names:
            out[case[0]] = compute_case(case)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true", help="capture the fixtures")
    g.add_argument("--check", action="store_true", help="compare against the fixtures")
    args = ap.parse_args()
    print(f"bgbot_cpp: {bgbot_cpp.__file__}")
    results = compute_all()
    if args.write:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        payload = {"seed": SEED, "threads": THREADS, "module": Path(bgbot_cpp.__file__).name,
                   "cases": results}
        FIXTURE.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                           encoding="utf-8")
        print(f"wrote {len(results)} cases to {FIXTURE}")
        return 0
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]
    bad = [n for n in expected if json.loads(json.dumps(results.get(n))) != expected[n]]
    for n in bad:
        print(f"MISMATCH {n}")
    print(f"{len(expected) - len(bad)}/{len(expected)} cases identical")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
