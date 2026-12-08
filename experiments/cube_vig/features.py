"""1P features for held-out cube-vig research; units are per active cube.

CLI: python features.py dataset.jsonl features.npz
BGSAGE_BUILD_DIR can specify a compatible native engine build.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
if os.name == "nt" and os.environ.get("CUDA_PATH"):
    cuda_bin = Path(os.environ["CUDA_PATH"]) / "bin"
    dll_paths = [os.add_dll_directory(str(p)) for p in (cuda_bin, cuda_bin / "x64") if p.is_dir()]
frozen_build = REPO / "logs" / "cube_vig" / "native"
default_build = frozen_build if frozen_build.is_dir() else REPO / "build"
build = Path(os.environ.get("BGSAGE_BUILD_DIR", default_build))
sys.path.insert(0, str(build))

import bgbot_cpp as native
from bgsage import BgBotAnalyzer, PRODUCTION_MODEL, WeightConfig

REFERENCE_MODEL = "stage11r"

OWNERS = {"centered": native.CubeOwner.CENTERED, "player": native.CubeOwner.PLAYER,
          "opponent": native.CubeOwner.OPPONENT}
PLANS = ("purerace", "racing", "attacking", "priming", "anchoring")
PROB_NAMES = ("win", "gammon_win", "bg_win", "gammon_loss", "bg_loss")
SMALL_NAMES = (
    *PROB_NAMES, "player_pips", "opponent_pips", "pip_lead", "race", "pre_roll",
    "centered", "player_owns", "opponent_owns", "log2_cube", "away1", "away2",
    "crawford", "centered_jacoby", "cubeless", "dead", "live", "live_minus_dead",
    "player_bar", "opponent_bar", "player_off", "opponent_off",
    "player_hit_shots", "opp_hit_shots", "player_back_checker", "opp_back_checker",
    "backgame_deep", "backgame_middle", "backgame_double", "containment", "snake", "massive",
    *(f"player_{p}" for p in PLANS), *(f"opponent_{p}" for p in PLANS),
)


def reference_cube_life(race, player_pips, opponent_pips):
    # Archived binaries expose this same training basis only as cube_efficiency.
    if hasattr(native, "fitted_reference_cube_life"):
        return native.fitted_reference_cube_life(race, player_pips, opponent_pips)
    return native.cube_efficiency([], race, player_pips, opponent_pips)


def _endpoints(probs, cube, owner, a1, a2, craw, jacoby):
    args = (a1, a2, craw, jacoby)
    return (native.cl2cf(probs, cube, owner, 0.0, *args),
            native.cl2cf(probs, cube, owner, 1.0, *args))


@lru_cache(maxsize=512)
def _settlement(points, cube, a1, a2, craw):
    if a1 == 0:
        return float(points)
    mwc = native.get_met_after(a1, a2, abs(points) * cube, points > 0, craw)
    return native.mwc2eq(mwc, a1, a2, cube, craw)


def _outcome_limits(board):
    """Maximum single-game award each side can still win before cube rules."""
    player_off = 15 - board[25] - sum(max(n, 0) for n in board[1:25])
    opp_off = 15 - board[0] - sum(max(-n, 0) for n in board[1:25])
    if min(player_off, opp_off) < 0:
        raise ValueError(f"More than 15 checkers on board: {board}")
    race = native.is_race(board)
    max_loss = 1 if player_off else (2 if race and max(board[19:25]) <= 0 else 3)
    max_win = 1 if opp_off else (2 if race and min(board[1:7]) >= 0 else 3)
    return max_win, max_loss, player_off, opp_off


def _board_probabilities(p, max_win, max_loss, terminal):
    """Apply the strategy.h board exclusions to cumulative probabilities."""
    from bgsage.types import Probabilities
    if terminal:
        return [float(terminal > 0), float(terminal >= 2), float(terminal == 3),
                float(terminal <= -2), float(terminal == -3)]
    win, gw, bw, gl, bl = Probabilities.clamp_list(np.clip(p, 0., 1.))
    return [win, gw if max_win >= 2 else 0., bw if max_win == 3 else 0.,
            gl if max_loss >= 2 else 0., bl if max_loss == 3 else 0.]


def _limits(outcomes, terminal, cube, owner, a1, a2, craw, centered_jacoby, cubeless):
    """Apply cube rules and ownership after computing board-specific payout limits."""
    max_win, max_loss, player_off, opp_off = outcomes
    if terminal:
        prize = (1 if terminal > 0 else -1) if centered_jacoby else terminal
        eq = _settlement(prize, cube, a1, a2, craw)
        return eq, eq, eq, eq, player_off, opp_off
    if centered_jacoby:
        max_win = max_loss = 1
    lo = _settlement(-max_loss, cube, a1, a2, craw)
    hi = _settlement(max_win, cube, a1, a2, craw)
    # Option sign is exact relative to minimax CL, approximate relative to the
    # fixed NN. Payout limits take precedence if native probabilities err.
    anchored_cl = min(hi, max(lo, cubeless))
    dead_cube = a1 > 0 and (craw or (
        (owner == "opponent" or a1 <= cube) and (owner == "player" or a2 <= cube)))
    if dead_cube:
        return lo, hi, anchored_cl, anchored_cl, player_off, opp_off
    option_lo = anchored_cl if owner == "player" else lo
    option_hi = anchored_cl if owner == "opponent" else hi
    return lo, hi, option_lo, option_hi, player_off, opp_off


def build_features(rows, *, bound_probabilities=False):
    """Row-aligned arrays. Only oracle_* uses rollout probabilities (diagnostics).

    Full cubeless money equity includes gammons even under centered Jacoby.
    In match play use native MET-weighted cubeless normalized equity. The
    244 native contact-encoding features are oriented toward the labelled
    player and move timing is a separate input. Checker candidates are
    evaluated using their parent board to select the production network.
    """
    if not rows:
        raise ValueError("No positions")
    # This displaced straggler exercises the S11R2 routing change. Stale
    # local extensions accept S11R2 weights but route these boards differently.
    snake_probe = [0,0,0,0,0,0,0,-1,0,0,1,0,2,2,2,2,3,2,1,0,0,0,0,-5,-9,0]
    if not native.snake_category(snake_probe):
        raise RuntimeError("Stale native snake routing; select the current Sage extension with BGSAGE_BUILD_DIR")
    analyzer = BgBotAnalyzer(weights=WeightConfig.from_model(REFERENCE_MODEL), eval_level="1ply", cubeful=False,
                             cube_vig="janowski")
    strategy = analyzer._analyzer._strategy_1ply
    boards = np.array([r["board"] for r in rows], dtype=np.int32, order="C")
    if boards.shape != (len(rows), 26):
        raise ValueError("Expected 26 integers per board")
    enc = native.encode_boards_batch(boards, 244)
    plan = native.classify_game_plans_batch(boards)
    flipped = np.array([native.flip_board(b) for b in boards.tolist()], dtype=np.int32)
    opp_plan = native.classify_game_plans_batch(flipped)
    keys = ("probs", "cubeless", "dead", "live", "baseline", "cube_x", "race", "pips",
            "absolute_lower", "absolute_upper", "hard_lower", "hard_upper", "lower", "upper",
            "small", "oracle_dead", "oracle_live")
    values = {key: [] for key in keys}
    for i, row in enumerate(rows):
        board, perspective = row["board"], row["perspective"]
        cube, owner = int(row["cube_value"]), row["owner"]
        a1, a2 = int(row["away1"]), int(row["away2"])
        craw = bool(row["is_crawford"])
        jacoby = bool(row["jacoby"]) and not a1
        if bool(a1) != bool(a2) or cube < 1 or cube & (cube - 1):
            raise ValueError(f"Inconsistent score/cube: {row['id']}")
        if row.get("max_cube_value", 0):
            raise ValueError("Capped-cube records require cap-specific handling")
        if perspective == "pre_roll":
            # evaluate_cube_decision_unified evaluates the previous mover and
            # inverts the probabilities in single precision.
            rev = flipped[i].tolist()
            q = strategy.evaluate_board(rev, rev)["probs"]
            p = [float(np.float32(1.0 - q[0])), q[3], q[4], q[1], q[2]]
        elif perspective == "post_move":
            p = strategy.evaluate_board(board, row.get("parent_board") or board)["probs"]
        else:
            raise ValueError(f"Invalid perspective: {perspective}")
        outcomes = _outcome_limits(board)
        terminal = native.check_game_over(board)
        if bound_probabilities:
            p = _board_probabilities(p, outcomes[0], outcomes[1], terminal)
        own = OWNERS[owner]
        race = native.is_race(board)
        pp, op = native.pip_counts(board)
        x = reference_cube_life(race, pp, op)
        dead, live = _endpoints(p, cube, own, a1, a2, craw, jacoby)
        baseline = native.cl2cf(p, cube, own, x, a1, a2, craw, jacoby)
        if abs(baseline - ((1 - x) * dead + x * live)) > 2e-5:
            raise ValueError(f"Native interpolation mismatch: {row['id']}")
        centered_jacoby = jacoby and owner == "centered"
        cubeless = (2*p[0] - 1 + p[1] + p[2] - p[3] - p[4]) if not a1 else dead
        lo, hi, hlo, hhi, player_off, opp_off = _limits(
            outcomes, terminal, cube, owner, a1, a2, craw, centered_jacoby, cubeless)
        elo, ehi = np.clip(sorted((dead, live)), hlo, hhi)
        category = native.backgame_category(board)
        small = [*p, pp, op, op-pp, race, perspective == "pre_roll",
                 owner == "centered", owner == "player", owner == "opponent",
                 cube.bit_length()-1, a1, a2, craw, centered_jacoby, cubeless, dead, live, live-dead,
                 board[25], board[0], player_off, opp_off,
                 enc[i,102], enc[i,224], enc[i,105], enc[i,227],
                 category == "deep", category == "middle", category == "double",
                 native.containment_category(board), native.snake_category(board), native.massive_category(board),
                 *(plan[i] == j for j in range(5)), *(opp_plan[i] == j for j in range(5))]
        oracle = row.get("rollout_probs")
        oracle_dead, oracle_live = (_endpoints(oracle, cube, own, a1, a2, craw, jacoby)
                                    if oracle is not None else (np.nan, np.nan))
        columns = (p, cubeless, dead, live, baseline, x, race, (pp, op), lo, hi, hlo, hhi,
                   elo, ehi, small, oracle_dead, oracle_live)
        for key, value in zip(keys, columns, strict=True):
            values[key].append(value)
    result = {k: np.asarray(v) for k, v in values.items()}
    if not all(np.isfinite(v).all() for k,v in result.items() if not k.startswith("oracle_")):
        raise ValueError("Nonfinite deployable feature")
    assert result["small"].shape[1] == len(SMALL_NAMES)
    result.update(board_inputs=np.asarray(enc, dtype=np.float32), plan=plan, opp_plan=opp_plan,
                  plan_names=np.array(PLANS), plan_name=np.array(PLANS)[plan],
                  small_names=np.array(SMALL_NAMES), row_ids=np.array([r["id"] for r in rows]),
                  model=np.array(REFERENCE_MODEL),
                  binary_sha256=np.array(hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.rows.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    arrays = build_features(rows)
    # Make interrupted reruns harmless; only expose a fully written feature set.
    tmp = args.output.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(args.output)
    from bgsage.weights import bearoff_db_path
    def digest(path):
        with Path(path).open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()
    files = [*WeightConfig.from_model(REFERENCE_MODEL).weight_paths_list, bearoff_db_path()]
    files = {str(Path(p).relative_to(REPO)): digest(p) for p in files if p}
    provenance = dict(model=REFERENCE_MODEL, binary=str(native.__file__),
                      binary_sha256=str(arrays["binary_sha256"]), inputs=files,
                      source_sha256=digest(args.rows), features_sha256=digest(args.output),
                      extraction_sha256=digest(__file__))
    args.output.with_suffix(".provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"{len(rows)} rows, {arrays['model']}, {native.__file__}, {arrays['binary_sha256']}")

