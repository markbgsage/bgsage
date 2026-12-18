# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Batch position evaluation for the Open Sage bot engine.

Evaluates lists of positions in parallel, returning cubeless probabilities,
cubeless equity, cubeful equity, and (for pre-roll) cube decisions.

Parallelization happens in C++ across positions.  Individual multi-ply
evaluations run serially so there is no double-parallelization.

Typical usage::

    from bgsage.batch import batch_evaluate, batch_post_move_evaluate

    # Pre-roll positions (with cube decisions)
    positions = [
        {"board": STARTING_BOARD, "cube_value": 1, "cube_owner": "centered"},
        {"board": other_board,    "cube_value": 2, "cube_owner": "player"},
    ]
    results = batch_evaluate(positions, eval_level="3ply")
    for r in results:
        print(f"Eq: {r.cubeless_equity:+.3f}  CF: {r.cubeful_equity:+.3f}")

    # Post-move positions (after a player moves, before opponent rolls)
    post_positions = [
        {"board": post_move_board1, "cube_owner": "centered"},
        {"board": post_move_board2, "cube_owner": "player"},
    ]
    results = batch_post_move_evaluate(post_positions, eval_level="1ply")
    for r in results:
        print(f"CL={r.cubeless_equity:+.3f}  CF={r.cubeful_equity:+.3f}")
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any

import bgbot_cpp

from .analyzer import (
    _cube_vig_kwargs,
    _load_bearoff_db,
    _optimal_action,
    _validate_cube_limit,
    resolve_owner,
)
from .direct_cubeful import (
    _gammonless_mode,
    IntuitiveCubefulAnalytics,
    _ArrayLazyIntuitiveCubefulAnalytics,
    _eval_ply_to_label,
    _flip_owner_str,
    resolve_direct_weights,
)
from .types import CheckerPlayResult, CubeActionResult, MoveAnalysis, PostMoveAnalysis, Probabilities
from .weights import WeightConfig, WeightConfigPair, default_weights

_PLY_LABEL_TABLE: tuple[str, ...] = ("Rollout", "1-ply", "2-ply", "3-ply", "4-ply")


_DIRECT_ENGINE_CACHE: dict[tuple[str, ...], Any] = {}
_DIRECT_ENGINE_LOCK = threading.Lock()


def _get_cached_direct_engine(weights: WeightConfig | WeightConfigPair) -> Any:
    key = resolve_direct_weights(weights=weights)
    with _DIRECT_ENGINE_LOCK:
        eng = _DIRECT_ENGINE_CACHE.get(key)
        if eng is None:
            eng = bgbot_cpp.DirectCubefulEngine(*key)
            eng.set_bifurcation_policy(1, 0.005)
            _DIRECT_ENGINE_CACHE[key] = eng
        return eng


def _parse_batch_nplies(eval_level: str, *, for_checker: bool = False) -> int:
    if eval_level in ("1ply", "2ply", "3ply", "4ply"):
        return int(eval_level[0])
    prefix = "Unsupported eval_level" if for_checker else "Unsupported eval_level for batch"
    raise ValueError(
        f"{prefix}: {eval_level!r}. "
        f"Use '1ply', '2ply', '3ply', or '4ply'."
    )


@dataclass
class PositionEval:
    """Result of evaluating a single pre-roll position."""

    probs: Probabilities | None
    cubeless_equity: float | None
    cubeful_equity: float
    equity_nd: float
    equity_dt: float
    equity_dp: float
    should_double: bool
    should_take: bool
    optimal_action: str
    is_beaver: bool = False
    outcomes_nd: Any | None = None
    outcomes_dt: Any | None = None
    outcomes_optimal: Any | None = None


def _batch_strategy_1ply(weights, vig_kwargs, db):
    strategy = bgbot_cpp.create_strategy(
        weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
        **vig_kwargs)
    return bgbot_cpp.BearoffStrategy(strategy, db) if db is not None else strategy


def batch_evaluate(
    positions: list[dict],
    eval_level: str = "1ply",
    weights: WeightConfig | WeightConfigPair | None = None,
    *,
    cube_vig: str | None = None,
    n_threads: int = 0,
    filter_max_moves: int = 5,
    filter_threshold: float = 0.08,
    jacoby: bool = True,
    gammonless: bool | str = False,
    beaver: bool = True,
    max_cube_value: int = 0,
) -> list[PositionEval]:
    """Evaluate a batch of pre-roll positions in parallel.

    Each position dict must contain:
        board: list[int]  — 26-element board from mover's perspective
        cube_value: int   — current cube value (1, 2, 4, ...)
        cube_owner: str   — "centered", "player", or "opponent"

    Optional match play fields:
        away1: int        — points player needs (0 = money game)
        away2: int        — points opponent needs (0 = money game)
        is_crawford: bool — True if Crawford game

    Args:
        positions: List of position dicts.
        eval_level: ``"1ply"``, ``"2ply"``, ``"3ply"``, or ``"4ply"``.
        weights: Weight configuration (defaults to production model).
        cube_vig: S11 1-ply cube estimator, ``"janowski"``, ``"ridge"`` or
            ``"branch_net"``. ``None`` (the default) selects ``"branch_net"`` for
            S11 models and ``"janowski"`` for older models.
        n_threads: Number of threads for position-level parallelism
            (0 = auto-detect all cores).
        filter_max_moves: Max moves for N-ply move filter.
        filter_threshold: Equity threshold for N-ply move filter.
        jacoby: If True, gammons/backgammons don't count when cube is
            centered (money games only). Auto-disabled for match play.
        beaver: If True, opponent can beaver after being doubled
            (money games only). Auto-disabled for match play.
        max_cube_value: Maximum cube, or 0 for uncapped play. Each position
            can override this value using its own ``max_cube_value`` field.

    Returns:
        List of :class:`PositionEval`, one per input position. The
        ``cubeful_equity`` field holds the no-double continuation.
        :func:`batch_cube_action` reports the optimal legal cube equity.
    """
    if weights is None:
        weights = default_weights()
    vig_kwargs = _cube_vig_kwargs(weights, cube_vig)
    _validate_cube_limit(1, max_cube_value)

    if weights.strategy_type != "direct_cubeful" and (
        gammonless or any(p.get("gammonless") for p in positions)
    ):
        raise ValueError("gammonless requires Stage 13 or Stage 14 unlimited play")
    if weights.strategy_type == "direct_cubeful":
        n_plies = _parse_batch_nplies(eval_level)
        eng = _get_cached_direct_engine(weights)
        direct_reqs = []
        for p in positions:
            cv = p.get("cube_value", 1)
            ow = resolve_owner(p.get("cube_owner", "centered"))
            cap = p.get("max_cube_value", max_cube_value)
            _validate_cube_limit(cv, cap)
            direct_reqs.append({
                "board": list(p["board"]),
                "cube_value": cv,
                "cube_owner": ow,
                "away1": p.get("away1", 0),
                "away2": p.get("away2", 0),
                "is_crawford": p.get("is_crawford", False),
                "max_cube_value": cap,
                "gammonless": _gammonless_mode(p.get("gammonless", gammonless)),
                "beaver": p.get("beaver", beaver),
            })
        raw_cds = eng.batch_cube_action(
            direct_reqs,
            n_plies=n_plies,
            n_threads=n_threads,
            jacoby=jacoby,
            beaver=beaver,
            max_cube_value=max_cube_value,
        )
        return [
            PositionEval(
                probs=(Probabilities.from_list(list(cd.probs)) if getattr(cd, "has_cubeless", False) else None),
                cubeless_equity=(float(cd.cubeless_equity) if getattr(cd, "has_cubeless", False) else None),
                cubeful_equity=float(cd.equity_nd),
                equity_nd=float(cd.equity_nd),
                equity_dt=float(cd.equity_dt),
                equity_dp=float(cd.equity_dp),
                should_double=bool(cd.should_double),
                should_take=bool(cd.should_take),
                optimal_action=_optimal_action(
                    bool(cd.should_double), bool(cd.should_take), bool(cd.is_beaver)
                ),
                is_beaver=bool(cd.is_beaver),
                outcomes_nd=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_nd),
                outcomes_dt=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_dt),
                outcomes_optimal=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_optimal),
            )
            for cd in raw_cds
        ]

    db = _load_bearoff_db(vig_kwargs.get("cube_vig") == "branch_net")
    is_pair = isinstance(weights, WeightConfigPair)
    cap_kwargs = {"max_cube_value": max_cube_value} if max_cube_value else {}

    # Build (board, cube_value, CubeOwner[, away1, away2, is_crawford]) tuples for C++
    cpp_positions = []
    for p in positions:
        board = list(p["board"])
        cube_value = p.get("cube_value", 1)
        cube_owner = resolve_owner(p.get("cube_owner", "centered"))
        cap = p.get("max_cube_value", max_cube_value)
        _validate_cube_limit(cube_value, cap)
        away1 = p.get("away1", 0)
        away2 = p.get("away2", 0)
        is_crawford = p.get("is_crawford", False)
        if cap != max_cube_value:
            # An explicit keyword also rejects a stale native build which
            # would otherwise ignore the seventh tuple element.
            cap_kwargs["max_cube_value"] = max_cube_value
            cpp_positions.append((board, cube_value, cube_owner, away1, away2, is_crawford, cap))
        elif away1 > 0 or away2 > 0 or is_crawford:
            cpp_positions.append((board, cube_value, cube_owner,
                                  away1, away2, is_crawford))
        else:
            cpp_positions.append((board, cube_value, cube_owner))

    # Native fitted estimators dispatch by each row's rules, including mixed batches.
    # Preserve legacy batch-wide rule handling for the default API.
    has_match = any(p.get("away1", 0) > 0 or p.get("away2", 0) > 0 for p in positions)
    effective_jacoby = jacoby and (bool(vig_kwargs) or not has_match)
    effective_beaver = beaver and (bool(vig_kwargs) or not has_match)

    if eval_level == "1ply":
        strategy = _batch_strategy_1ply(weights, vig_kwargs, db)
        raw_results = bgbot_cpp.batch_evaluate_positions(
            cpp_positions, strategy, n_threads,
            jacoby=effective_jacoby, beaver=effective_beaver, **cap_kwargs,
        )
    elif eval_level in ("2ply", "3ply", "4ply"):
        n_plies = int(eval_level[0])
        # parallel_evaluate=False so each N-ply eval is serial;
        # parallelism is across positions in the C++ batch function.
        if is_pair:
            paths, hiddens = weights.weight_args
            strategy = bgbot_cpp.create_multipy(
                getattr(weights, "strategy_type", "pair"), paths, hiddens,
                n_plies=n_plies,
                filter_max_moves=filter_max_moves,
                filter_threshold=filter_threshold,
                parallel_evaluate=False,
                parallel_threads=0,
                **vig_kwargs,
            )
        else:
            strategy = bgbot_cpp.create_multipy_5nn(
                *weights.weight_args,
                n_plies=n_plies,
                filter_max_moves=filter_max_moves,
                filter_threshold=filter_threshold,
                parallel_evaluate=False,
                parallel_threads=0,
            )
        if db is not None:
            bgbot_cpp.multipy_set_bearoff_db(strategy, db)
        raw_results = bgbot_cpp.batch_evaluate_positions(
            cpp_positions, strategy, n_threads,
            jacoby=effective_jacoby, beaver=effective_beaver, **cap_kwargs,
        )
    else:
        raise ValueError(
            f"Unsupported eval_level for batch: {eval_level!r}. "
            f"Use '1ply', '2ply', '3ply', or '4ply'."
        )

    return [
        PositionEval(
            probs=Probabilities.from_list(list(r["probs"])),
            cubeless_equity=r["cubeless_equity"],
            cubeful_equity=r["cubeful_equity"],
            equity_nd=r["equity_nd"],
            equity_dt=r["equity_dt"],
            equity_dp=r["equity_dp"],
            should_double=bool(r["should_double"]),
            should_take=bool(r["should_take"]),
            optimal_action=r["optimal_action"],
            is_beaver=bool(r.get("is_beaver", False)),
        )
        for r in raw_results
    ]


def batch_post_move_evaluate(
    positions: list[dict],
    eval_level: str = "1ply",
    weights: WeightConfig | WeightConfigPair | None = None,
    *,
    cube_vig: str | None = None,
    n_threads: int = 0,
    filter_max_moves: int = 5,
    filter_threshold: float = 0.08,
    jacoby: bool = True,
    gammonless: bool | str = False,
    beaver: bool = True,
    max_cube_value: int = 0,
) -> list[PostMoveAnalysis]:
    """Evaluate a batch of post-move positions in parallel.

    "Post-move" means the board is from the perspective of the player who
    just moved, right before the opponent rolls.  The NN is evaluated
    directly (no flip/invert), producing post-move probabilities.

    Each position dict must contain:
        board: list[int]   — 26-element post-move board (mover's perspective)
        cube_owner: str    — "centered", "player", or "opponent"

    Optional match play fields:
        cube_value: int    — current cube value (default 1)
        away1: int         — points player needs (0 = money game)
        away2: int         — points opponent needs (0 = money game)
        is_crawford: bool  — True if Crawford game

    Args:
        positions: List of position dicts.
        eval_level: ``"1ply"``, ``"2ply"``, ``"3ply"``, or ``"4ply"``.
        weights: Weight configuration (defaults to production model).
        n_threads: Number of threads for position-level parallelism
            (0 = auto-detect all cores).
        filter_max_moves: Max moves for N-ply move filter.
        filter_threshold: Equity threshold for N-ply move filter.
        jacoby: If True, gammons/backgammons don't count when cube is
            centered (money games only). Auto-disabled for match play.
        beaver: Allow a beaver in unlimited play.
        max_cube_value: Maximum cube, or 0 for uncapped play. Each position
            can override this value using its own ``max_cube_value`` field.

    Returns:
        List of :class:`~bgsage.types.PostMoveAnalysis`, one per input position.
    """
    if weights is None:
        weights = default_weights()
    vig_kwargs = _cube_vig_kwargs(weights, cube_vig)
    _validate_cube_limit(1, max_cube_value)

    if weights.strategy_type != "direct_cubeful" and (
        gammonless or any(p.get("gammonless") for p in positions)
    ):
        raise ValueError("gammonless requires Stage 13 or Stage 14 unlimited play")
    if weights.strategy_type == "direct_cubeful":
        n_plies = _parse_batch_nplies(eval_level)
        level_label = f"{n_plies}-ply"
        eng = _get_cached_direct_engine(weights)
        direct_reqs = []
        for p in positions:
            board = list(p["board"])
            ow_raw = p.get("cube_owner", "centered")
            resolve_owner(ow_raw)
            opp_owner_str = _flip_owner_str(ow_raw)
            cv = p.get("cube_value", 1)
            cap = p.get("max_cube_value", max_cube_value)
            _validate_cube_limit(cv, cap)
            away1 = p.get("away1", 0)
            away2 = p.get("away2", 0)
            direct_reqs.append({
                "board": list(bgbot_cpp.flip_board(board)),
                "cube_value": cv,
                "cube_owner": opp_owner_str,
                "away1": away2,
                "away2": away1,
                "is_crawford": p.get("is_crawford", False),
                "max_cube_value": cap,
                "gammonless": _gammonless_mode(p.get("gammonless", gammonless)),
                "beaver": p.get("beaver", beaver),
            })
        raw_cds = eng.batch_cube_action(
            direct_reqs,
            n_plies=n_plies,
            n_threads=n_threads,
            jacoby=jacoby,
            beaver=beaver,
            max_cube_value=max_cube_value,
        )
        out_pm: list[PostMoveAnalysis] = []
        for cd in raw_cds:
            pm_p: Probabilities | None = None
            pm_cl: float | None = None
            if getattr(cd, "has_cubeless", False):
                cp = list(cd.probs)
                pm_p = Probabilities.from_list([1.0 - cp[0], cp[3], cp[4], cp[1], cp[2]])
                pm_cl = -float(cd.cubeless_equity)
            out_pm.append(
                PostMoveAnalysis(
                    probs=pm_p,
                    cubeless_equity=pm_cl,
                    cubeful_equity=-float(cd.optimal_equity),
                    eval_level=level_label,
                    outcomes=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_optimal).flip_perspective(),
                )
            )
        return out_pm

    db = _load_bearoff_db(vig_kwargs.get("cube_vig") == "branch_net")
    cpp_positions = []
    for p in positions:
        board = list(p["board"])
        cube_owner = resolve_owner(p.get("cube_owner", "centered"))
        away1 = p.get("away1", 0)
        away2 = p.get("away2", 0)
        is_crawford = p.get("is_crawford", False)
        cube_value = p.get("cube_value", 1)
        cap = p.get("max_cube_value", max_cube_value)
        _validate_cube_limit(cube_value, cap)
        cpp_positions.append((board, cube_owner, cube_value, away1, away2, is_crawford, cap))

    # Auto-disable Jacoby for match play positions
    has_match = any(p.get("away1", 0) > 0 or p.get("away2", 0) > 0 for p in positions)
    effective_jacoby = jacoby and (bool(vig_kwargs) or not has_match)

    # Strategy construction goes through the unified ``create_strategy`` /
    # ``create_multipy`` factories — same path BgBotAnalyzer uses — so all
    # registered model types (5nn, pair, 19-NN backgame_pair) work
    # transparently against the production model.
    if eval_level == "1ply":
        strategy = _batch_strategy_1ply(weights, vig_kwargs, db)
        raw_results = bgbot_cpp.batch_evaluate_post_move(
            cpp_positions, strategy, n_threads,
            jacoby=effective_jacoby, beaver=beaver, max_cube_value=max_cube_value,
        )
        level_label = "1-ply"
    elif eval_level in ("2ply", "3ply", "4ply"):
        n_plies = int(eval_level[0])
        # parallel_evaluate=False so each N-ply eval is serial;
        # parallelism is across positions in the C++ batch function.
        strategy = bgbot_cpp.create_multipy(
            weights.strategy_type,
            weights.weight_paths_list,
            weights.hidden_sizes_list,
            n_plies=n_plies,
            filter_max_moves=filter_max_moves,
            filter_threshold=filter_threshold,
            parallel_evaluate=False,
            parallel_threads=0,
            **vig_kwargs,
        )
        if db is not None:
            bgbot_cpp.multipy_set_bearoff_db(strategy, db)
        raw_results = bgbot_cpp.batch_evaluate_post_move(
            cpp_positions, strategy, n_threads,
            jacoby=effective_jacoby, beaver=beaver, max_cube_value=max_cube_value,
        )
        level_label = f"{n_plies}-ply"
    else:
        raise ValueError(
            f"Unsupported eval_level for batch: {eval_level!r}. "
            f"Use '1ply', '2ply', '3ply', or '4ply'."
        )

    return [
        PostMoveAnalysis(
            probs=Probabilities.from_list(list(r["probs"])),
            cubeless_equity=r["cubeless_equity"],
            cubeful_equity=r["cubeful_equity"],
            eval_level=level_label,
        )
        for r in raw_results
    ]


def batch_cube_action(
    positions: list[dict],
    eval_level: str = "1ply",
    weights: WeightConfig | WeightConfigPair | None = None,
    *,
    cube_vig: str | None = None,
    n_threads: int = 0,
    filter_max_moves: int = 5,
    filter_threshold: float = 0.08,
    jacoby: bool = True,
    gammonless: bool | str = False,
    beaver: bool = True,
    max_cube_value: int = 0,
) -> list[CubeActionResult]:
    """Evaluate cube decisions for a batch of pre-roll positions in parallel.

    This is a convenience wrapper around :func:`batch_evaluate` that returns
    :class:`~bgsage.types.CubeActionResult` objects (the same type returned by
    ``BgBotAnalyzer.cube_action()``).

    At 1-ply, S11 supports the same ``cube_vig`` choice as
    :class:`BgBotAnalyzer`. The deeper batch levels apply Janowski to the
    probabilities returned by the requested search depth.

    Each position dict must contain:
        board: list[int]  — 26-element board from mover's perspective
        cube_value: int   — current cube value (1, 2, 4, ...)
        cube_owner: str   — "centered", "player", or "opponent"

    Optional match play fields:
        away1: int        — points player needs (0 = money game)
        away2: int        — points opponent needs (0 = money game)
        is_crawford: bool — True if Crawford game

    Args:
        positions: List of position dicts.
        eval_level: ``"1ply"``, ``"2ply"``, ``"3ply"``, or ``"4ply"``.
        weights: Weight configuration (defaults to production model).
        n_threads: Number of threads for position-level parallelism
            (0 = auto-detect all cores).
        filter_max_moves: Max moves for N-ply move filter.
        filter_threshold: Equity threshold for N-ply move filter.

    Returns:
        List of :class:`~bgsage.types.CubeActionResult`, one per input position.
    """
    evals = batch_evaluate(
        positions,
        eval_level=eval_level,
        weights=weights,
        cube_vig=cube_vig,
        n_threads=n_threads,
        filter_max_moves=filter_max_moves,
        filter_threshold=filter_threshold,
        jacoby=jacoby,
        gammonless=gammonless,
        beaver=beaver,
        max_cube_value=max_cube_value,
    )

    n_plies = int(eval_level[0])
    level_label = f"{n_plies}-ply"

    return [
        CubeActionResult(
            probs=e.probs,
            cubeless_equity=e.cubeless_equity,
            equity_nd=e.equity_nd,
            equity_dt=e.equity_dt,
            equity_dp=e.equity_dp,
            should_double=e.should_double,
            should_take=e.should_take,
            optimal_equity=(
                e.equity_nd if not e.should_double
                else e.equity_dt if e.should_take
                else e.equity_dp
            ),
            optimal_action=e.optimal_action,
            eval_level=level_label,
            is_beaver=e.is_beaver,
            outcomes_nd=e.outcomes_nd,
            outcomes_dt=e.outcomes_dt,
            outcomes_optimal=e.outcomes_optimal,
        )
        for e in evals
    ]


def batch_checker_play(
    positions: list[dict],
    eval_level: str = "1ply",
    weights: WeightConfig | WeightConfigPair | None = None,
    *,
    cube_vig: str | None = None,
    n_threads: int = 0,
    filter_max_moves: int = 5,
    filter_threshold: float = 0.08,
    jacoby: bool = True,
    gammonless: bool | str = False,
    beaver: bool = True,
    max_cube_value: int = 0,
) -> list[CheckerPlayResult]:
    """Evaluate checker play for a batch of positions in parallel.

    For each input position (board + dice + cube), generates all legal moves,
    scores them, applies filtering, and optionally re-scores survivors at
    N-ply.  Returns the full ranked move list for each position.

    Each position dict must contain:
        board: list[int]    — 26-element pre-move board (mover's perspective)
        die1: int           — first die value (1-6)
        die2: int           — second die value (1-6)
        cube_value: int     — current cube value (1, 2, 4, ...)
        cube_owner: str     — "centered", "player", or "opponent"

    Optional match play fields:
        away1: int          — points player needs (0 = money game)
        away2: int          — points opponent needs (0 = money game)
        is_crawford: bool   — True if Crawford game

    Args:
        positions: List of position dicts.
        eval_level: ``"1ply"``, ``"2ply"``, ``"3ply"``, or ``"4ply"``.
        weights: Weight configuration (defaults to production model).
        n_threads: Number of threads for position-level parallelism
            (0 = auto-detect all cores).
        filter_max_moves: Max moves for N-ply move filter.
        filter_threshold: Equity threshold for N-ply move filter.
        jacoby: Apply the Jacoby rule in unlimited play.
        beaver: Allow a beaver in unlimited play.
        max_cube_value: Maximum cube, or 0 for uncapped play. Each position
            can override this value using its own ``max_cube_value`` field.

    Returns:
        List of :class:`~bgsage.types.CheckerPlayResult`, one per input
        position.  Each contains a ``moves`` list sorted best-first by
        cubeful equity, with survivors evaluated at the requested ply and
        the rest at 1-ply.
    """
    if weights is None:
        weights = default_weights()
    vig_kwargs = _cube_vig_kwargs(weights, cube_vig)
    _validate_cube_limit(1, max_cube_value)

    if weights.strategy_type != "direct_cubeful" and (
        gammonless or any(p.get("gammonless") for p in positions)
    ):
        raise ValueError("gammonless requires Stage 13 or Stage 14 unlimited play")
    if weights.strategy_type == "direct_cubeful":
        n_plies = _parse_batch_nplies(eval_level, for_checker=True)
        level_label = f"{n_plies}-ply"
        eng = _get_cached_direct_engine(weights)
        direct_reqs = []
        for p in positions:
            cv = p.get("cube_value", 1)
            ow = resolve_owner(p.get("cube_owner", "centered"))
            cap = p.get("max_cube_value", max_cube_value)
            _validate_cube_limit(cv, cap)
            direct_reqs.append({
                "board": list(p["board"]),
                "die1": p["die1"],
                "die2": p["die2"],
                "cube_value": cv,
                "cube_owner": ow,
                "away1": p.get("away1", 0),
                "away2": p.get("away2", 0),
                "is_crawford": p.get("is_crawford", False),
                "max_cube_value": cap,
                "gammonless": _gammonless_mode(p.get("gammonless", gammonless)),
                "beaver": p.get("beaver", beaver),
            })
        (
            offs_arr,
            boards_arr,
            eq_arr,
            diff_arr,
            ply_arr,
            has_cl,
            cl_eq_arr,
            probs_arr,
            p78_arr,
            sc_arr,
            so_arr,
        ) = eng.batch_checker_play_arrays(
            direct_reqs,
            n_plies=n_plies,
            n_threads=n_threads,
            jacoby=jacoby,
            beaver=beaver,
            max_cube_value=max_cube_value,
            filter_max_moves=filter_max_moves,
            filter_threshold=filter_threshold,
        )
        offs_list = offs_arr.tolist()
        boards_list = boards_arr.tolist()
        eq_list = eq_arr.tolist()
        diff_list = diff_arr.tolist()
        ply_list = ply_arr.tolist()
        sc_list = sc_arr.tolist()
        so_list = so_arr.tolist()
        ply_tbl = _PLY_LABEL_TABLE
        new_prob = object.__new__
        if has_cl:
            cl_list = cl_eq_arr.tolist()
            pr_list = probs_arr.tolist()
            all_moves = []
            for k in range(len(eq_list)):
                pr_k = pr_list[k]
                p_obj = new_prob(Probabilities)
                p_obj.win, p_obj.gammon_win, p_obj.backgammon_win, p_obj.gammon_loss, p_obj.backgammon_loss = pr_k
                pl_code = ply_list[k]
                lbl = ply_tbl[pl_code] if 0 <= pl_code < 5 else _eval_ply_to_label(pl_code)
                all_moves.append(
                    MoveAnalysis(
                        board=boards_list[k],
                        equity=eq_list[k],
                        cubeless_equity=cl_list[k],
                        probs=p_obj,
                        equity_diff=diff_list[k],
                        eval_level=lbl,
                        outcomes=_ArrayLazyIntuitiveCubefulAnalytics(p78_arr, k, sc_list[k], so_list[k]),
                    )
                )
        else:
            all_moves = [
                MoveAnalysis(
                    board=boards_list[k],
                    equity=eq_list[k],
                    cubeless_equity=None,
                    probs=None,
                    equity_diff=diff_list[k],
                    eval_level=(ply_tbl[ply_list[k]] if 0 <= ply_list[k] < 5 else _eval_ply_to_label(ply_list[k])),
                    outcomes=_ArrayLazyIntuitiveCubefulAnalytics(p78_arr, k, sc_list[k], so_list[k]),
                )
                for k in range(len(eq_list))
            ]

        results = []
        for i in range(len(positions)):
            p = positions[i]
            s0 = offs_list[i]
            s1 = offs_list[i + 1]
            mvs_i = all_moves[s0:s1]
            results.append(
                CheckerPlayResult(
                    moves=mvs_i,
                    board=direct_reqs[i]["board"],
                    die1=p["die1"],
                    die2=p["die2"],
                    eval_level=mvs_i[0].eval_level if mvs_i else level_label,
                )
            )
        return results

    db = _load_bearoff_db(vig_kwargs.get("cube_vig") == "branch_net")
    is_pair = isinstance(weights, WeightConfigPair)

    # Build input dicts with CubeOwner enum for C++
    cpp_inputs = []
    for p in positions:
        d = {
            "board": list(p["board"]),
            "die1": p["die1"],
            "die2": p["die2"],
            "cube_value": p.get("cube_value", 1),
            "cube_owner": resolve_owner(p.get("cube_owner", "centered")),
            "max_cube_value": p.get("max_cube_value", max_cube_value),
        }
        _validate_cube_limit(d["cube_value"], d["max_cube_value"])
        away1 = p.get("away1", 0)
        away2 = p.get("away2", 0)
        is_crawford = p.get("is_crawford", False)
        if away1 > 0 or away2 > 0:
            d["away1"] = away1
            d["away2"] = away2
            d["is_crawford"] = is_crawford
        cpp_inputs.append(d)

    strategy_1ply = _batch_strategy_1ply(weights, vig_kwargs, db)

    # Auto-disable Jacoby for match play positions
    has_match = any(p.get("away1", 0) > 0 or p.get("away2", 0) > 0 for p in positions)
    effective_jacoby = jacoby and (bool(vig_kwargs) or not has_match)

    if eval_level == "1ply":
        raw_results = bgbot_cpp.batch_checker_play(
            cpp_inputs, strategy_1ply,
            filter_max_moves, filter_threshold, n_threads,
            jacoby=effective_jacoby, beaver=beaver, max_cube_value=max_cube_value,
        )
        level_label = "1-ply"
    elif eval_level in ("2ply", "3ply", "4ply"):
        n_plies = int(eval_level[0])
        if is_pair:
            paths, hiddens = weights.weight_args
            strategy_nply = bgbot_cpp.create_multipy(
                getattr(weights, "strategy_type", "pair"), paths, hiddens,
                n_plies=n_plies,
                filter_max_moves=filter_max_moves,
                filter_threshold=filter_threshold,
                parallel_evaluate=False,
                parallel_threads=0,
                **vig_kwargs,
            )
        else:
            strategy_nply = bgbot_cpp.create_multipy_5nn(
                *weights.weight_args,
                n_plies=n_plies,
                filter_max_moves=filter_max_moves,
                filter_threshold=filter_threshold,
                parallel_evaluate=False,
                parallel_threads=0,
            )
        if db is not None:
            bgbot_cpp.multipy_set_bearoff_db(strategy_nply, db)
        raw_results = bgbot_cpp.batch_checker_play(
            cpp_inputs, strategy_1ply, strategy_nply,
            filter_max_moves, filter_threshold, n_threads,
            jacoby=effective_jacoby, beaver=beaver, max_cube_value=max_cube_value,
        )
        level_label = f"{n_plies}-ply"
    else:
        raise ValueError(
            f"Unsupported eval_level: {eval_level!r}. "
            f"Use '1ply', '2ply', '3ply', or '4ply'."
        )

    results = []
    for i, raw in enumerate(raw_results):
        p = positions[i]
        moves = [
            MoveAnalysis(
                board=list(m["board"]),
                equity=m["equity"],
                cubeless_equity=m["cubeless_equity"],
                probs=Probabilities.from_list(list(m["probs"])),
                equity_diff=m["equity_diff"],
                eval_level=m["eval_level"],
            )
            for m in raw["moves"]
        ]
        results.append(CheckerPlayResult(
            moves=moves,
            board=list(p["board"]),
            die1=p["die1"],
            die2=p["die2"],
            eval_level=level_label,
        ))
    return results
