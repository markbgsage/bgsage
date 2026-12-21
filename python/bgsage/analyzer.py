# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""High-level analysis interface for the Open Sage bot engine.

This module provides :class:`BgBotAnalyzer`, the main entry point for
checker play and cube action analysis at any evaluation level (1-ply
through N-ply and Monte Carlo rollout).

Typical usage::

    from bgsage import BgBotAnalyzer

    analyzer = BgBotAnalyzer()                       # 1-ply, cubeful
    result = analyzer.checker_play(STARTING_BOARD, 3, 1)
    for m in result.moves:
        print(f"{m.equity:+.3f}  {m.probs.win:.1%}")
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import bgbot_cpp

from ._threads import _default_parallel_threads
from .direct_cubeful import (
    _gammonless_mode,
    DirectCubefulAnalyzer,
    _ArrayLazyIntuitiveCubefulAnalytics,
    _eval_ply_to_label,
)
from .luck import roll_luck as _roll_luck
from .types import (
    CheckerPlayResult,
    CubeActionResult,
    LuckResult,
    MoveAnalysis,
    PostMoveAnalysis,
    Probabilities,
)
from .weights import WeightConfig, WeightConfigPair, bearoff_db_path, default_weights

# ---------------------------------------------------------------------------
# Cube owner mapping
# ---------------------------------------------------------------------------

OWNER_MAP: dict[str, Any] = {
    "centered": bgbot_cpp.CubeOwner.CENTERED,
    "player": bgbot_cpp.CubeOwner.PLAYER,
    "opponent": bgbot_cpp.CubeOwner.OPPONENT,
}

_FLIP_OWNER: dict[Any, Any] = {
    bgbot_cpp.CubeOwner.CENTERED: bgbot_cpp.CubeOwner.CENTERED,
    bgbot_cpp.CubeOwner.PLAYER: bgbot_cpp.CubeOwner.OPPONENT,
    bgbot_cpp.CubeOwner.OPPONENT: bgbot_cpp.CubeOwner.PLAYER,
}


def resolve_owner(cube_owner: str | Any) -> Any:
    """Convert a string cube owner to a ``bgbot_cpp.CubeOwner`` enum value."""
    if isinstance(cube_owner, str):
        return OWNER_MAP[cube_owner.lower()]
    return cube_owner


def _validate_cube_limit(cube_value: int, max_cube_value: int) -> None:
    if (not isinstance(max_cube_value, int) or isinstance(max_cube_value, bool)
            or max_cube_value < 0 or max_cube_value == 1
            or (max_cube_value and max_cube_value & (max_cube_value - 1))):
        raise ValueError("max_cube_value must be 0 or a power of two >= 2")
    if max_cube_value and cube_value > max_cube_value:
        raise ValueError("cube_value exceeds max_cube_value")


def _cube_limit_kwargs(max_cube_value: int) -> dict:
    return {"max_cube_value": max_cube_value} if max_cube_value else {}


def _load_bearoff_db(source: bool | str):
    if source:
        path = source if isinstance(source, str) else bearoff_db_path()
        if path:
            db = bgbot_cpp.BearoffDB()
            if db.load(path):
                return db
    return None


DEFAULT_CUBE_VIG = "branch_net"


def resolve_cube_vig(weights, cube_vig: str | None) -> str:
    """The estimator a call uses: ``None`` means the default for the model.

    Stage 13 (``direct_cubeful``) models cubeful equity directly (``"direct"``).
    S11/S12 models default to ``DEFAULT_CUBE_VIG``. Older models support only
    Janowski, so their default stays ``"janowski"``.
    """
    if cube_vig is None:
        if weights.strategy_type == "direct_cubeful":
            return "direct"
        return (
            DEFAULT_CUBE_VIG
            if weights.strategy_type in ("backgame_pair_phased", "hybrid_funnel")
            else "janowski"
        )
    return cube_vig


def _cube_vig_kwargs(weights, cube_vig: str | None) -> dict:
    """Keep the native default call compatible with existing Janowski builds."""
    cube_vig = resolve_cube_vig(weights, cube_vig)
    if weights.strategy_type == "direct_cubeful":
        if cube_vig != "direct":
            raise ValueError(
                f"cube_vig={cube_vig!r} is incompatible with direct_cubeful models (only None or 'direct')"
            )
        return {}
    if cube_vig == "janowski":
        return {}
    if cube_vig not in ("ridge", "branch_net"):
        raise ValueError("cube_vig must be 'janowski', 'ridge', or 'branch_net'")
    if weights.strategy_type not in ("backgame_pair_phased", "hybrid_funnel"):
        raise ValueError(f"cube_vig={cube_vig!r} requires an S11 or Stage 12 strategy")
    return {"cube_vig": cube_vig}


def _match_cubeless_equity(probs, away1, away2, cube_value, is_crawford):
    mwc = bgbot_cpp.cubeless_mwc(probs, away1, away2, cube_value, is_crawford)
    return bgbot_cpp.mwc2eq(mwc, away1, away2, cube_value, is_crawford)


def _direct_progress(progress_callback):
    """Adapt a ``callback(completed, total, partial)`` to the Stage 13 engine's
    ``(completed, total)``. Partial move results are not available there."""
    if progress_callback is None or progress_callback is False:
        return None
    return lambda completed, total: progress_callback(completed, total, [])


def _direct_rollout_plies(
    eval_level, decision_ply, late_ply, truncation_ply,
    checker, checker_late, cube, cube_late,
) -> dict:
    """Map a full rollout's per-purpose ``TrialEvalConfig``s onto the Stage 13
    engine's in-trial depths, by the Stage 12 engine's own rules
    (``build_rollout_strategies`` in ``rollout.cpp``), so the same arguments mean
    the same rollout on either engine:

    * checker play: ``checker`` (else ``decision_ply``) before ``late_threshold``,
      then ``checker_late``, else ``checker``, else ``late_ply``, else ``decision_ply``;
    * cube decisions: ``cube`` (else ``decision_ply``), then ``cube_late``, else
      ``cube``, else the same late fallback;
    * truncation: ``truncation_ply``, else ``decision_ply``.

    The Stage 13 engine has no truncated rollout as an in-trial evaluator, so a
    ``TrialEvalConfig`` with ``rollout_trials`` (1T) raises rather than being
    silently replaced. 1T-3T keep their fixed settings and ignore all of this.
    """
    if str(eval_level).strip().lower() not in ("rollout", "r"):
        return dict(decision_ply=decision_ply, late_ply=late_ply, truncation_ply=truncation_ply)

    def ply_of(cfg, name):
        if cfg is None or not cfg.is_set():
            return 0
        if cfg.is_rollout():
            raise ValueError(
                f"Stage 13 rollouts cannot use a truncated rollout as the in-trial {name} "
                "evaluation; choose an N-ply depth (1-4) instead"
            )
        return int(cfg.ply)

    c = ply_of(checker, "checker")
    c_late = ply_of(checker_late, "late checker")
    q = ply_of(cube, "cube")
    q_late = ply_of(cube_late, "late cube")
    late_base = late_ply if late_ply >= 1 else decision_ply
    return dict(
        decision_ply=c or decision_ply,
        late_ply=c_late or c or late_base,
        truncation_ply=truncation_ply if truncation_ply > 0 else decision_ply,
        cube_ply=q or decision_ply,
        cube_late_ply=q_late or q or late_base,
    )


class RolloutCancelled(Exception):
    """Raised when a rollout is cancelled via cancel()."""
    pass


# ---------------------------------------------------------------------------
# Internal cubeless analyzers
# ---------------------------------------------------------------------------



def _move_order_key(m: dict):
    """Deterministic total order for a checker-play result list.

    Cubeful equity alone is not a total order: it saturates at the pass value in
    lost positions, so entire candidate lists tie exactly and the "best" move
    then depends on list insertion order. Ties break on cubeless equity, then on
    the board itself, so the same position always yields the same ranking -- and
    so batch_checker_play can agree with this path exactly.
    """
    return (-m["equity"], -m.get("cubeless_equity", m["equity"]), tuple(m["board"]))


class _CubelessBase:
    """Shared infrastructure for cubeless analyzers."""

    def __init__(self, weights: WeightConfig | WeightConfigPair, cube_vig: str | None = None,
                 *, strategy_1ply=None):
        self._weights = weights
        self._cube_vig_kwargs = _cube_vig_kwargs(weights, cube_vig)
        if strategy_1ply is None:
            strategy_1ply = bgbot_cpp.create_strategy(
                weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
                **self._cube_vig_kwargs)
        self._strategy_1ply = strategy_1ply
        self._bearoff_db = None  # Set by BgBotAnalyzer after construction

    def _post_move_values(self, board, probs, cubeless, cube_value, owner,
                          away1, away2, is_crawford, jacoby, beaver, max_cube_value):
        if self._cube_vig_kwargs:
            result = bgbot_cpp.post_move_evaluate_1ply(
                board, probs, cube_value, owner, away1, away2, is_crawford,
                jacoby, beaver, max_cube_value, loaded_strategy=self._strategy_1ply)
            return result["cubeful_equity"], result["cubeless_equity"], list(result["probs"])
        cf = bgbot_cpp.post_move_cubeful_equity_1ply(
            board, probs, cube_value, owner, away1, away2, is_crawford,
            jacoby, beaver, max_cube_value)
        return cf, cubeless, probs

    def _score_candidates(
        self,
        candidates: list,
        board: list[int],
        cube_owner: str | None = None,
        cube_value: int = 1,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        beaver: bool = True,
        max_cube_value: int = 0,
        strategy=None,
    ) -> list[tuple[float, float, list[int], list[float]]]:
        if strategy is None:
            strategy = self._strategy_1ply
        owner = resolve_owner(cube_owner) if cube_owner else None
        scored = []
        for b in candidates:
            bl = list(b)
            r = strategy.evaluate_board(bl, board)
            cl_eq = r["equity"]
            probs = list(r["probs"])
            if owner is not None and strategy is self._strategy_1ply:
                cf_eq, cl_eq, probs = self._post_move_values(
                    bl, probs, cl_eq, cube_value, owner, away1, away2, is_crawford,
                    jacoby, beaver, max_cube_value)
            elif owner is not None:
                cf_eq = bgbot_cpp.post_move_cubeful_equity_1ply(
                    bl, probs, cube_value, owner, away1, away2, is_crawford,
                    jacoby, beaver, max_cube_value,
                )
            else:
                cf_eq = cl_eq
            scored.append((cf_eq, cl_eq, bl, probs))
        scored.sort(key=lambda item: -item[0])
        return scored

    @staticmethod
    def _filter_candidates(
        scored_1ply: list,
        threshold: float,
        max_moves: int,
    ) -> tuple[list, set]:
        best_eq = scored_1ply[0][0]
        survivors = [
            item
            for item in scored_1ply
            if (best_eq - item[0]) < threshold
        ][:max_moves]
        survivor_set = {tuple(item[2]) for item in survivors}
        return survivors, survivor_set

    @staticmethod
    def _force_include(
        scored_pool: list,
        survivors: list,
        survivor_set: set,
        force_boards,
    ) -> None:
        """Force caller-specified post-move boards into the deep-eval survivor
        set so they are always evaluated at the full (N-ply / rollout) level,
        even when the move filter would otherwise drop them.

        Used by the app's expert re-evaluation to guarantee the move a player
        actually made is scored at the expert level — i.e. apples-to-apples with
        the best move, instead of carrying only its cheap 1-ply filter equity.

        ``scored_pool`` is the list of ``(cf_eq, cl_eq, board, probs)`` tuples
        from which survivors are drawn (the 1-ply scored list, or the 2-ply
        rescored list for the rollout prefilter path). Boards not present in the
        pool (already a survivor, or not a legal candidate) are skipped. Mutates
        ``survivors`` / ``survivor_set`` in place.
        """
        if not force_boards:
            return
        force_set = {tuple(b) for b in force_boards}
        for item in scored_pool:
            tb = tuple(item[2])
            if tb in force_set and tb not in survivor_set:
                survivors.append(item)
                survivor_set.add(tb)

    @staticmethod
    def _first_stale_top_two(results: list) -> dict | None:
        """The highest-ranked of the top two entries still carrying a 1-ply value.

        A candidate the filter pruned keeps its 1-ply equity while the survivors
        are re-scored at N-ply. The two scales are not comparable: whenever the
        deeper search values every survivor below a pruned move's 1-ply number,
        that move tops the list on a value the search never checked — and it is
        exactly in the positions where N-ply matters most (the leaves discover
        what 1-ply missed) that the survivors' values fall the furthest. Measured
        on the snake benchmark, 2026-09-04: 312 of 795 cubeless 2-ply picks were
        such unevaluated moves, and they carried 55 of the level's 68 PR points.
        So nothing may sit in the top two on a 1-ply value: the best move must be
        a full-depth value, and the runner-up too, since callers read both.
        """
        for r in results[:2]:
            if r.get("is_1ply_only"):
                return r
        return None

    @staticmethod
    def _promote_second_best(results: list, board: list[int], evaluate_fn) -> None:
        results.sort(key=_move_order_key)
        while (r := _CubelessBase._first_stale_top_two(results)) is not None:
            equity, probs, eval_level, extra = evaluate_fn(r["board"], board)
            r["equity"] = equity
            r["probs"] = probs
            r["eval_level"] = eval_level
            r.pop("is_1ply_only", None)
            r.update(extra)
            results.sort(key=_move_order_key)

    @staticmethod
    def _finalize_results(results: list[dict]) -> list[dict]:
        results.sort(key=_move_order_key)
        if results:
            best = results[0]["equity"]
            for r in results:
                r["equity_diff"] = r["equity"] - best
        return results

    @staticmethod
    def _format_cube_result(r: dict, eval_level: str = "1-ply") -> dict:
        return {
            "probs": list(r["probs"]),
            "cubeless_equity": r.get("cubeless_equity", 0),
            "equity_nd": r["equity_nd"],
            "equity_dt": r["equity_dt"],
            "equity_dp": r["equity_dp"],
            "should_double": bool(r["should_double"]),
            "should_take": bool(r["should_take"]),
            "optimal_equity": r["optimal_equity"],
            "is_beaver": bool(r.get("is_beaver", False)),
            "cubeless_se": r.get("cubeless_se", None),
            "equity_nd_se": r.get("equity_nd_se", None),
            "equity_dt_se": r.get("equity_dt_se", None),
            "equity_double_gap_se": r.get("equity_double_gap_se", None),
            "eval_level": eval_level,
        }


class _OnePlyAnalyzer(_CubelessBase):

    def checker_play_analytics(
        self, board, die1, die2, cube_value=1, cube_owner="centered",
        progress_callback=None,
        away1=0, away2=0, is_crawford=False, jacoby=True, beaver=True, max_cube_value=0,
        force_boards=None, finalize_progress=None,
    ) -> list[dict]:
        # ``force_boards`` is a no-op at 1-ply: every candidate is already
        # evaluated at the full level, so there's nothing to force into a
        # filtered deep-eval set. Accepted for call-signature symmetry, as is
        # ``finalize_progress`` — only the cubeful wrapper has a finalizing
        # phase to report.
        del force_boards, finalize_progress
        candidates = bgbot_cpp.possible_moves(board, die1, die2)
        if not candidates:
            return []
        results = []
        for b in candidates:
            bl = list(b)
            r = self._strategy_1ply.evaluate_board(bl, board)
            results.append({
                "board": bl,
                "equity": r["equity"],
                "probs": list(r["probs"]),
                "eval_level": "1-ply",
            })
        return self._finalize_results(results)

    def cube_action_analytics(
        self, board, cube_value=1, cube_owner="centered",
        progress_callback=None,
        away1=0, away2=0, is_crawford=False, jacoby=True, beaver=True, max_cube_value=0,
        incl_2ply_details=False,
    ) -> dict:
        if incl_2ply_details:
            raise ValueError("incl_2ply_details requires at least 2-ply evaluation")
        owner = resolve_owner(cube_owner)
        # The evaluator already owns the checker weights. The native binding
        # only reads paths and widths when constructing a new strategy.
        r = bgbot_cpp.evaluate_cube_decision_unified(
            board, cube_value, owner,
            self._weights.strategy_type, (), (),
            away1=away1, away2=away2, is_crawford=is_crawford,
            jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
            bearoff_db=self._bearoff_db, loaded_strategy=self._strategy_1ply,
        )
        return self._format_cube_result(r, eval_level="1-ply")


class _MultiPlyAnalyzer(_CubelessBase):

    FILTER_MAX_MOVES = 5
    FILTER_THRESHOLD = 0.08

    def __init__(self, weights, n_plies, parallel_evaluate=True, parallel_threads=0,
                 cube_vig=None):
        super().__init__(weights, cube_vig)
        self._n_plies = n_plies
        self._parallel_evaluate = parallel_evaluate
        self._parallel_threads = parallel_threads if parallel_threads > 0 else _default_parallel_threads()
        self._strategy_nply = bgbot_cpp.create_multipy(
            weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
            n_plies=n_plies,
            parallel_evaluate=parallel_evaluate,
            parallel_threads=self._parallel_threads,
            **self._cube_vig_kwargs,
        )

    def checker_play_analytics(
        self, board, die1, die2, cube_value=1, cube_owner="centered",
        progress_callback=None,
        away1=0, away2=0, is_crawford=False, jacoby=True, beaver=True, max_cube_value=0,
        force_boards=None, finalize_progress=None,
    ) -> list[dict]:
        # Only the cubeful wrapper runs the finalizing (promotion) phase, so
        # there is nothing here to report against ``finalize_progress``.
        del finalize_progress
        candidates = bgbot_cpp.possible_moves(board, die1, die2)
        if not candidates:
            return []

        scored_1ply = self._score_candidates(
            candidates, board, cube_owner,
            cube_value=cube_value, away1=away1, away2=away2,
            is_crawford=is_crawford, jacoby=jacoby, beaver=beaver, max_cube_value=max_cube_value,
        )
        survivors, survivor_set = self._filter_candidates(
            scored_1ply, self.FILTER_THRESHOLD, self.FILTER_MAX_MOVES
        )
        # Force-include caller-specified boards (e.g. the move actually played
        # in an expert re-eval) so they're evaluated at N-ply even when the
        # filter dropped them.
        self._force_include(scored_1ply, survivors, survivor_set, force_boards)

        results = []
        for feq, cleq, b, p0 in survivors:
            r = self._strategy_nply.evaluate_board(b, board)
            results.append({
                "board": b,
                "equity": r["equity"],
                "probs": list(r["probs"]),
                "eval_level": f"{self._n_plies}-ply",
            })

        for feq, cleq, b, p in scored_1ply:
            if tuple(b) not in survivor_set:
                results.append({
                    "board": b,
                    "equity": cleq,
                    "probs": p,
                    "is_1ply_only": True,
                    "eval_level": "1-ply",
                })

        n_plies = self._n_plies
        strategy = self._strategy_nply

        def _nply_eval(b, board_ref):
            r = strategy.evaluate_board(b, board_ref)
            return r["equity"], list(r["probs"]), f"{n_plies}-ply", {}

        self._promote_second_best(results, board, _nply_eval)
        self._strategy_nply.clear_cache()
        return self._finalize_results(results)

    def cube_action_analytics(
        self, board, cube_value=1, cube_owner="centered",
        progress_callback=None,
        away1=0, away2=0, is_crawford=False, jacoby=True, beaver=True, max_cube_value=0,
        incl_2ply_details=False,
    ) -> dict:
        owner = resolve_owner(cube_owner)
        r = bgbot_cpp.cube_decision_nply_unified(
            board, cube_value, owner, self._n_plies,
            self._weights.strategy_type,
            self._weights.weight_paths_list,
            self._weights.hidden_sizes_list,
            n_threads=self._parallel_threads,
            away1=away1, away2=away2, is_crawford=is_crawford,
            jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
            bearoff_db=self._bearoff_db,
            incl_2ply_details=incl_2ply_details,
            **({"loaded_strategy": self._strategy_1ply}
               if self._cube_vig_kwargs or getattr(bgbot_cpp, "supports_loaded_cube_strategy", False) else {}),
        )
        result = self._format_cube_result(r, eval_level=f"{self._n_plies}-ply")

        # Pass through 2-ply details if present
        if "details" in r:
            result["details"] = r["details"]

        # The C++ binding reports the cube decision's own probabilities (the
        # bearoff DB's for an exact bearoff position). No need to recompute.

        # Always clear the shared position cache after cube analysis.
        # cube_decision_nply() fills the cache internally; without clearing,
        # subsequent analyses (especially on bearoff positions where the
        # non-bearoff branch above is skipped) can return stale cached values.
        self._strategy_nply.clear_cache()

        return result


class _RolloutAnalyzer(_CubelessBase):

    FILTER_MAX_MOVES = 5
    FILTER_THRESHOLD = 0.08

    def __init__(
        self, weights, n_trials=1296, truncation_depth=0,
        decision_ply=1, truncation_ply=-1, n_threads=0, seed=42,
        late_ply=-1, late_threshold=20,
        parallelize_trials=True,
        checker=None, checker_late=None,
        cube=None, cube_late=None,
        ultra_late_threshold=9999,
        cubeful_trial_moves=True,
        cubeful_late_threshold=0,
        prefilter_threshold=0.0,
        target_se=0.0,
        max_batches=50,
        filter_max_moves=None,
        filter_threshold=None,
        move1_full_ply=False,
        cube_vig=None,
    ):
        # Candidate-selection filter for checker_play_analytics: how many of
        # the top scored moves get rolled out (the rest keep their filter-stage
        # equity). Instance attrs shadow the TINY class defaults when a wider
        # search interval is requested.
        if filter_max_moves is not None:
            self.FILTER_MAX_MOVES = int(filter_max_moves)
        if filter_threshold is not None:
            self.FILTER_THRESHOLD = float(filter_threshold)
        # Two-stage candidate filter for checker_play_analytics: when
        # prefilter_threshold > 0, stage 1 is a loose 1-ply cull at that
        # threshold (no max_moves cap), stage 2 is the standard TINY filter
        # at 2-ply on stage 1's survivors. Survivors of stage 2 are rolled
        # out. When 0, the legacy single-stage 1-ply TINY filter is used.
        self._prefilter_threshold = float(prefilter_threshold)
        self._parallel_threads = max(1, n_threads if n_threads > 0 else _default_parallel_threads())
        self._parallelize_trials = bool(parallelize_trials)
        self._rollout_config = {
            "n_trials": n_trials,
            "truncation_depth": truncation_depth,
            "decision_ply": decision_ply,
            "truncation_ply": truncation_ply,
            "n_threads": self._parallel_threads,
            "seed": seed,
            "late_ply": late_ply,
            "late_threshold": late_threshold,
        }
        self._cancel_event = threading.Event()

        # Convert None to default TrialEvalConfig
        _empty = bgbot_cpp.TrialEvalConfig()
        checker_cfg = checker if checker is not None else _empty
        checker_late_cfg = checker_late if checker_late is not None else _empty
        cube_cfg = cube if cube is not None else _empty
        cube_late_cfg = cube_late if cube_late is not None else _empty

        self._rollout_strategy = bgbot_cpp.create_rollout(
            weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
            **_cube_vig_kwargs(weights, cube_vig),
            n_trials=n_trials,
            truncation_depth=truncation_depth,
            decision_ply=decision_ply,
            truncation_ply=truncation_ply,
            n_threads=self._parallel_threads,
            seed=seed,
            late_ply=late_ply,
            late_threshold=late_threshold,
            parallelize_trials=parallelize_trials,
            checker=checker_cfg,
            checker_late=checker_late_cfg,
            cube=cube_cfg,
            cube_late=cube_late_cfg,
            ultra_late_threshold=ultra_late_threshold,
            cubeful_trial_moves=cubeful_trial_moves,
            cubeful_late_threshold=cubeful_late_threshold,
            target_se=target_se,
            max_batches=max_batches,
            move1_full_ply=move1_full_ply,
        )
        # Rank the root checker candidates and score filtered moves with the
        # same estimator that the native rollout chose for its opening policy.
        # Older extensions used the configured estimator throughout.
        trial = self._rollout_strategy
        if hasattr(trial, "trial_evaluator"):
            super().__init__(weights, trial.effective_cube_vig, strategy_1ply=trial.trial_evaluator())
        else:
            super().__init__(weights, cube_vig)
        self._strategy_2ply = None
        if self._prefilter_threshold > 0:
            self._strategy_2ply = bgbot_cpp.create_multipy(
                weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
                n_plies=2, parallel_evaluate=True, parallel_threads=self._parallel_threads,
                **self._cube_vig_kwargs,
            )

    def set_seed(self, seed):
        """Reseed the rollout RNG (for independent seeded batches; keeps the
        SharedPosCache warm). Clears the strategy's cached stratified dice."""
        self._rollout_strategy.set_seed(int(seed))

    def _rollout_cubeless_values(self, board, result, *, post_move):
        """Return probabilities and cubeless equity from the same source."""
        if self._bearoff_db is not None and self._bearoff_db.is_bearoff(board):
            probs = self._bearoff_db.lookup_probs(board, post_move=post_move)
            return probs, Probabilities.from_list(probs).equity
        return list(result["probs"]), result["equity" if post_move else "cubeless_equity"]

    def cancel(self):
        """Request cancellation of in-progress rollout."""
        self._cancel_event.set()
        self._rollout_strategy.cancel()

    def reset_cancel(self):
        """Clear cancellation flag for reuse."""
        self._cancel_event.clear()
        self._rollout_strategy.reset_cancel()

    def _check_cancel(self):
        """Raise RolloutCancelled if cancellation was requested."""
        if self._cancel_event.is_set():
            raise RolloutCancelled()

    def checker_play_analytics(
        self, board, die1, die2, cube_value=1, cube_owner="centered",
        progress_callback=None,
        away1=0, away2=0, is_crawford=False, jacoby=True, beaver=True, max_cube_value=0,
        force_boards=None, finalize_progress=None,
    ) -> list[dict]:
        # Only the cubeful wrapper runs the finalizing (promotion) phase, so
        # there is nothing here to report against ``finalize_progress``.
        del finalize_progress
        candidates = bgbot_cpp.possible_moves(board, die1, die2)
        if not candidates:
            return []

        scored_1ply = self._score_candidates(
            candidates, board, cube_owner,
            cube_value=cube_value, away1=away1, away2=away2,
            is_crawford=is_crawford, jacoby=jacoby, beaver=beaver, max_cube_value=max_cube_value,
        )

        # Stage 1: 1-ply filter. If prefilter_threshold > 0, this is a loose
        # cull (no max_moves cap) that just drops obvious garbage; stage 2 at
        # 2-ply then applies the TINY filter. Otherwise it's a single-stage
        # TINY filter at 1-ply.
        if self._prefilter_threshold > 0:
            stage1_survivors, _ = self._filter_candidates(
                scored_1ply, self._prefilter_threshold, max_moves=len(scored_1ply)
            )
        else:
            stage1_survivors = scored_1ply

        # Stage 2: 2-ply rescore + TINY filter (only when prefilter is on and
        # more than one candidate survived stage 1).
        scored_2ply = None
        scored_2ply_set: set = set()
        if self._prefilter_threshold > 0 and len(stage1_survivors) > 1:
            stage1_boards = [item[2] for item in stage1_survivors]
            scored_2ply = self._score_candidates(
                stage1_boards, board, cube_owner,
                cube_value=cube_value, away1=away1, away2=away2,
                is_crawford=is_crawford, jacoby=jacoby, beaver=beaver, max_cube_value=max_cube_value,
                strategy=self._strategy_2ply,
            )
            scored_2ply_set = {tuple(item[2]) for item in scored_2ply}
            survivors, survivor_set = self._filter_candidates(
                scored_2ply, self.FILTER_THRESHOLD, self.FILTER_MAX_MOVES
            )
            self._strategy_2ply.clear_cache()
        else:
            survivors, survivor_set = self._filter_candidates(
                stage1_survivors, self.FILTER_THRESHOLD, self.FILTER_MAX_MOVES
            )

        # Ensure at least 2 candidates get rolled out so the cubeful sort
        # always has at least two rollout-quality entries to compare.
        fallback_pool = scored_2ply if scored_2ply is not None else scored_1ply
        if len(survivors) < 2 and len(fallback_pool) >= 2:
            for item in fallback_pool:
                if tuple(item[2]) not in survivor_set:
                    survivors.append(item)
                    survivor_set.add(tuple(item[2]))
                    if len(survivors) >= 2:
                        break
        # Force-include caller-specified boards (e.g. the move actually played
        # in an expert re-eval) so they're rolled out even when the filter
        # dropped them. Pulls from the same pool survivors are drawn from so the
        # forced entry is rolled out (not left at its 2-ply / 1-ply fallback).
        self._force_include(fallback_pool, survivors, survivor_set, force_boards)
        # A forced board the stage-1 prefilter culled is not in that pool at
        # all (scored_2ply holds only stage-1 survivors), so it was silently
        # skipped — measured 2026-09-02 on the candidate-completion run: 134 of
        # 912 forced boards never rolled. Score those at the pool's ply and add
        # them, so "forced" means rolled out, whatever the filter thought.
        if force_boards:
            legal = {tuple(b) for b in candidates}
            missing = [list(b) for b in {tuple(fb) for fb in force_boards}
                       if b in legal and b not in survivor_set]
            if missing:
                scored_missing = self._score_candidates(
                    missing, board, cube_owner,
                    cube_value=cube_value, away1=away1, away2=away2,
                    is_crawford=is_crawford, jacoby=jacoby, beaver=beaver, max_cube_value=max_cube_value,
                    **({"strategy": self._strategy_2ply}
                       if scored_2ply is not None else {}),
                )
                for item in scored_missing:
                    survivors.append(item)
                    survivor_set.add(tuple(item[2]))
        self._check_cancel()

        n_trials = self._rollout_config["n_trials"]
        results = []
        total_moves = len(survivors)
        # When cube info is present, use cubeful_evaluate_board: the C++
        # function returns rollout-level cubeful equity that already
        # incorporates the opponent's optimal cube action at the start of
        # their turn (it delegates to cubeful_cube_decision on the flipped
        # opp position and collapses ND/DT/DP into opp's optimal). Cubeless
        # probs/equity come from the same trials, already inverted to SP's
        # perspective at the post-move board `b`. No perspective fiddling
        # needed at the python layer.
        owner = resolve_owner(cube_owner) if cube_owner else None
        use_cubeful_rollout = owner is not None
        for i, (feq, cleq, b, p0) in enumerate(survivors):
            self._check_cancel()

            # Trial-level progress callback: maps trial progress within
            # the current move to overall progress across all moves.
            _trial_progress = None
            if progress_callback:
                def _trial_progress(completed_trials, total_trials, _move_idx=i):
                    overall = _move_idx * n_trials + completed_trials
                    overall_total = total_moves * n_trials
                    progress_callback(overall, overall_total, results)

            try:
                if use_cubeful_rollout:
                    r = self._rollout_strategy.cubeful_evaluate_board(
                        b, board,
                        cube_value=cube_value, owner=owner,
                        away1=away1, away2=away2, is_crawford=is_crawford,
                        jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
                        progress=_trial_progress,
                    )
                else:
                    r = self._rollout_strategy.evaluate_board(
                        b, board, _trial_progress)
            except bgbot_cpp.RolloutCancelled:
                raise RolloutCancelled()

            probs, cl_eq = self._rollout_cubeless_values(b, r, post_move=True)
            entry = {
                "board": b,
                "equity": cl_eq,
                "probs": probs,
                "std_error": r.get("std_error", 0),
                "prob_std_errors": list(r.get("prob_std_errors", [0] * 5)),
                "eval_level": "Rollout",
            }
            if use_cubeful_rollout:
                # cubeful_evaluate_board returns rollout-level cubeful that
                # already accounts for opp's optimal cube action — store it
                # so _CubefulAnalyzer uses it directly instead of recomputing.
                entry["rollout_cubeful_equity"] = r["cubeful_equity"]
                entry["rollout_cubeful_se"] = r["cubeful_se"]
            results.append(entry)

        # Non-rolled-out moves: those that survived stage 1 (1-ply prefilter)
        # but failed stage 2 (2-ply TINY) get their 2-ply equity; those that
        # failed stage 1 keep their 1-ply equity. When prefilter is off, all
        # non-survivors get their 1-ply equity (legacy single-stage path).
        if scored_2ply is not None:
            for feq, cleq, b, p in scored_2ply:
                if tuple(b) not in survivor_set:
                    results.append({
                        "board": b,
                        "equity": cleq,
                        "probs": p,
                        "eval_level": "2-ply",
                    })
        for feq, cleq, b, p in scored_1ply:
            t = tuple(b)
            if t in survivor_set or t in scored_2ply_set:
                continue
            results.append({
                "board": b,
                "equity": cleq,
                "probs": p,
                "eval_level": "1-ply",
            })

        return self._finalize_results(results)

    def cube_action_analytics(
        self, board, cube_value=1, cube_owner="centered",
        progress_callback=None,
        away1=0, away2=0, is_crawford=False, jacoby=True, beaver=True, max_cube_value=0,
        incl_2ply_details=False,
    ) -> dict:
        self._check_cancel()
        owner = resolve_owner(cube_owner)

        # Wire trial-level progress for cube rollout
        def _cube_trial_progress(completed_trials, total_trials):
            if progress_callback:
                progress_callback(completed_trials, total_trials, [])

        try:
            r = self._rollout_strategy.cube_decision(
                board, cube_value, owner,
                away1=away1, away2=away2, is_crawford=is_crawford,
                jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
                progress=_cube_trial_progress if progress_callback else None,
            )
        except bgbot_cpp.RolloutCancelled:
            raise RolloutCancelled()
        result = self._format_cube_result(r, eval_level="Rollout")

        result["probs"], result["cubeless_equity"] = self._rollout_cubeless_values(
            board, result, post_move=False)

        return result


class _CubefulAnalyzer:
    """Cubeful wrapper around any cubeless analyzer."""

    def __init__(self, inner: _CubelessBase):
        self._inner = inner
        self._weights = inner._weights
        if isinstance(inner, _MultiPlyAnalyzer):
            self._cubeful_ply = inner._n_plies
        elif isinstance(inner, _RolloutAnalyzer):
            # Use the rollout's decision_ply for cubeful equity per-move.
            # This gives N-ply cubeful evaluation matching the rollout's strength,
            # rather than falling back to crude 1-ply Janowski.
            dp = inner._rollout_config["decision_ply"]
            self._cubeful_ply = max(dp, 1)
        else:
            self._cubeful_ply = 1

    def set_seed(self, seed):
        """Delegate reseeding to the wrapped (rollout) analyzer if supported."""
        if hasattr(self._inner, "set_seed"):
            self._inner.set_seed(seed)

    def _cubeful_equity(
        self, post_move_board, probs, owner,
        cube_value=1, away1=0, away2=0, is_crawford=False, jacoby=True,
        beaver=True, max_cube_value=0,
    ) -> float:
        is_match = away1 > 0 or away2 > 0
        if self._cubeful_ply == 1:
            return bgbot_cpp.post_move_cubeful_equity_1ply(
                post_move_board, probs, cube_value, owner, away1, away2,
                is_crawford, jacoby, beaver, max_cube_value,
            )
        else:
            opp_pre_roll = bgbot_cpp.flip_board(post_move_board)
            opp_owner = _FLIP_OWNER[owner]
            db = getattr(self._inner, '_bearoff_db', None)
            n_threads = getattr(self._inner, '_parallel_threads', 1)
            if is_match:
                opp_eq = bgbot_cpp.cubeful_equity_nply(
                    opp_pre_roll, opp_owner,
                    self._inner._strategy_1ply, self._cubeful_ply,
                    n_threads=n_threads,
                    cube_value=cube_value,
                    away1=away2, away2=away1, is_crawford=is_crawford,
                    jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
                    bearoff_db=db,
                )
            else:
                opp_eq = bgbot_cpp.cubeful_equity_nply(
                    opp_pre_roll, opp_owner,
                    self._inner._strategy_1ply, self._cubeful_ply,
                    n_threads=n_threads,
                    cube_value=cube_value,
                    jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
                    bearoff_db=db,
                )
            return -opp_eq

    def checker_play_analytics(
        self, board, die1, die2, cube_value=1, cube_owner="centered",
        progress_callback=None,
        away1=0, away2=0, is_crawford=False, jacoby=True, beaver=True, max_cube_value=0,
        force_boards=None, finalize_progress=None,
    ) -> list[dict]:
        owner = resolve_owner(cube_owner)
        inner = self._inner
        is_rollout = isinstance(inner, _RolloutAnalyzer)

        if isinstance(inner, _OnePlyAnalyzer) and inner._cube_vig_kwargs.get("cube_vig") == "branch_net":
            position = dict(board=board, die1=die1, die2=die2, cube_value=cube_value,
                            cube_owner=owner, away1=away1, away2=away2, is_crawford=is_crawford)
            return bgbot_cpp.batch_checker_play(
                [position], inner._strategy_1ply, n_threads=1, jacoby=jacoby, beaver=beaver,
                max_cube_value=max_cube_value)[0]["moves"]

        use_cube_aware_probs = (
            isinstance(inner, _MultiPlyAnalyzer) and self._cubeful_ply > 1 and owner is not None
        )
        if use_cube_aware_probs:
            raw_moves = bgbot_cpp.cubeful_checker_moves_nply(
                board, die1, die2, _FLIP_OWNER[owner], inner._strategy_1ply,
                self._cubeful_ply, inner._parallel_threads or 1, cube_value,
                away2, away1, is_crawford, jacoby, beaver, inner._bearoff_db, max_cube_value,
            )
            results = []
            for endpoint, p, equity in raw_moves:
                probs = [1.0 - p[0], p[3], p[4], p[1], p[2]]
                cubeless = 2.0 * probs[0] - 1.0 + probs[1] - probs[3] + probs[2] - probs[4]
                if away1 and inner._cube_vig_kwargs.get("cube_vig") == "branch_net":
                    cubeless = _match_cubeless_equity(probs, away1, away2, cube_value, is_crawford)
                results.append({
                    "board": endpoint, "probs": probs, "cubeless_equity": cubeless,
                    "equity": -equity, "eval_level": f"{inner._n_plies}-ply",
                })
            results.sort(key=_move_order_key)
            for move in results:
                move["equity_diff"] = move["equity"] - results[0]["equity"]
            return results

        results = inner.checker_play_analytics(
            board, die1, die2, cube_value, cube_owner, progress_callback,
            away1=away1, away2=away2, is_crawford=is_crawford, jacoby=jacoby,
            beaver=beaver, max_cube_value=max_cube_value, force_boards=force_boards,
        )
        if not results:
            return results

        if is_rollout:
            # Rollout path: survivors carry rollout-level cubeful equity from
            # cube_decision (set in _RolloutAnalyzer.checker_play_analytics).
            # Non-survivors fall back to N-ply cubeful_equity_nply at the
            # rollout's decision_ply — faster than running cube_decision per
            # candidate, but at a lower ply than the rollout itself, so the
            # cubeful values may disagree with the rollout-level cube action
            # (e.g. 3-ply says D/T where 3T says D/P).
            for m in results:
                cubeless_eq = m["equity"]
                if "rollout_cubeful_equity" in m:
                    cf_eq = m["rollout_cubeful_equity"]
                elif self._cubeful_ply == 1 and m["eval_level"] == "1-ply":
                    cf_eq, cubeless_eq, m["probs"] = inner._post_move_values(
                        m["board"], m["probs"], cubeless_eq, cube_value, owner,
                        away1, away2, is_crawford, jacoby, beaver, max_cube_value)
                else:
                    cf_eq = self._cubeful_equity(
                        m["board"], m["probs"], owner,
                        cube_value=cube_value, away1=away1, away2=away2,
                        is_crawford=is_crawford, jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
                    )
                m["cubeless_equity"] = cubeless_eq
                m["equity"] = cf_eq

            results.sort(key=_move_order_key)

            # Promote non-rollout entries that rank above any rollout entry,
            # so the top of the displayed list is at rollout-level cubeful and
            # the symmetry checker_play.best.cubeful == -cube_action.optimal
            # holds (required for parity with the multi-ply path that uses
            # cubeful_equity_nply uniformly across survivors and non-survivors).
            # Pathological positions where many candidates flip cube action
            # between decision_ply and rollout-level can trigger many extra
            # rollouts here — that's the cost of getting the displayed best
            # right at the rollout level.
            inner_ro = inner  # _RolloutAnalyzer
            # The trial loop's denominator (survivors x n_trials) was fixed
            # before any promotion, so it cannot cover the extra rollouts below
            # — and promotions are discovered one at a time, so no honest
            # percentage exists here. Keep reporting past that total instead:
            # ``completed > total`` is the caller's signal that the planned
            # trials are done and we are finalizing the best move. Without this
            # the caller sees a legitimate 100% and then silence for however
            # long the promotions take.
            #
            # Each promotion IS a full rollout, though, so its own trials do
            # have an honest percentage: ``finalize_progress`` reports that
            # 0 -> n_trials arc, restarting per promoted move, which is what
            # lets a caller show a live bar through the finalizing phase
            # instead of a motionless full one.
            n_trials_ro = inner_ro._rollout_config["n_trials"]
            trial_total = n_trials_ro * sum(
                1 for r in results if r.get("eval_level") == "Rollout"
            )
            promoted = 0
            while (results and "rollout_cubeful_equity" not in results[0]):
                promoted += 1
                if progress_callback:
                    progress_callback(trial_total + promoted, trial_total, results)
                if finalize_progress:
                    # Restart the sub-arc before the trials begin, so the bar
                    # drops to 0 as this move's rollout starts rather than
                    # sitting at the previous promotion's 100%.
                    finalize_progress(0, n_trials_ro)
                m = results[0]
                try:
                    pr = inner_ro._rollout_strategy.cubeful_evaluate_board(
                        m["board"], m["board"],
                        cube_value=cube_value, owner=owner,
                        away1=away1, away2=away2, is_crawford=is_crawford,
                        jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
                        progress=finalize_progress,
                    )
                except bgbot_cpp.RolloutCancelled:
                    raise RolloutCancelled()
                m["probs"], m["cubeless_equity"] = inner_ro._rollout_cubeless_values(
                    m["board"], pr, post_move=True)
                m["prob_std_errors"] = list(pr.get("prob_std_errors", [0] * 5))
                m["std_error"] = pr.get("std_error") or 0
                m["equity"] = pr["cubeful_equity"]
                m["rollout_cubeful_equity"] = pr["cubeful_equity"]
                m["rollout_cubeful_se"] = pr["cubeful_se"]
                m["eval_level"] = "Rollout"
                m.pop("is_1ply_only", None)
                results.sort(key=_move_order_key)

            if results:
                best = results[0]["equity"]
                for r in results:
                    r["equity_diff"] = r["equity"] - best
            return results

        def convert_move(m: dict) -> float:
            if self._cubeful_ply == 1:
                cf, cl, m["probs"] = inner._post_move_values(
                    m["board"], m["probs"], m["equity"], cube_value, owner,
                    away1, away2, is_crawford, jacoby, beaver, max_cube_value)
                m["cubeless_equity"] = cl
                return cf
            return self._cubeful_equity(
                m["board"], m["probs"], owner,
                cube_value=cube_value, away1=away1, away2=away2,
                is_crawford=is_crawford, jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
            )

        workers = getattr(inner, "_parallel_threads", 1)
        if self._cubeful_ply == 1 or workers == 1:
            converted = [convert_move(move) for move in results]
        else:
            if workers <= 0:
                workers = _default_parallel_threads() or (os.cpu_count() or 1)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                converted = list(pool.map(convert_move, results))

        for m, cf_eq in zip(results, converted):
            m.setdefault("cubeless_equity", m["equity"])
            m["equity"] = cf_eq

        results.sort(key=_move_order_key)

        def _nply_eval(b, board_ref):
            if isinstance(inner, _MultiPlyAnalyzer):
                r = inner._strategy_nply.evaluate_board(b, board_ref)
                eval_level = f"{inner._n_plies}-ply"
                extra = {}
            else:
                return None
            probs = list(r["probs"])
            cf_eq = self._cubeful_equity(
                b, probs, owner,
                cube_value=cube_value, away1=away1, away2=away2,
                is_crawford=is_crawford, jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
            )
            extra["cubeless_equity"] = r["equity"]
            return cf_eq, probs, eval_level, extra

        # Same rule as _promote_second_best: no 1-ply value may sit in the top
        # two. (With cube-aware probs every entry was already re-scored at
        # N-ply above, so nothing is stale here and the loop is a no-op.)
        while (r := _CubelessBase._first_stale_top_two(results)) is not None:
            ret = _nply_eval(r["board"], board)
            if ret is None:
                break
            cf_eq, probs, eval_level, extra = ret
            r["equity"] = cf_eq
            r["probs"] = probs
            r["eval_level"] = eval_level
            r.pop("is_1ply_only", None)
            r.update(extra)
            results.sort(key=_move_order_key)

        if results:
            best = results[0]["equity"]
            for r in results:
                r["equity_diff"] = r["equity"] - best

        return results

    def cube_action_analytics(
        self, board, cube_value=1, cube_owner="centered",
        progress_callback=None,
        away1=0, away2=0, is_crawford=False, jacoby=True, beaver=True, max_cube_value=0,
        incl_2ply_details=False,
    ) -> dict:
        return self._inner.cube_action_analytics(
            board, cube_value, cube_owner,
            progress_callback=progress_callback,
            away1=away1, away2=away2, is_crawford=is_crawford,
            jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
            incl_2ply_details=incl_2ply_details,
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _classify_move_game_plans(b: list[int]) -> tuple[str, str]:
    gp = bgbot_cpp.classify_game_plan(b)
    player_gp = gp.name.lower() if hasattr(gp, "name") else str(gp).lower()
    flipped = bgbot_cpp.flip_board(b)
    gp2 = bgbot_cpp.classify_game_plan(flipped)
    opponent_gp = gp2.name.lower() if hasattr(gp2, "name") else str(gp2).lower()
    return player_gp, opponent_gp


def _dict_to_move_analysis(d: dict, include_game_plans: bool = False) -> MoveAnalysis:
    """Convert an internal result dict to a :class:`MoveAnalysis`."""
    player_gp = None
    opponent_gp = None
    if include_game_plans:
        player_gp, opponent_gp = _classify_move_game_plans(d["board"])

    return MoveAnalysis(
        board=d["board"],
        equity=d["equity"],
        cubeless_equity=d.get("cubeless_equity", d["equity"]),
        probs=Probabilities.from_list(d["probs"]),
        equity_diff=d.get("equity_diff", 0.0),
        eval_level=d["eval_level"],
        player_game_plan=player_gp,
        opponent_game_plan=opponent_gp,
        std_error=d.get("std_error"),
        prob_std_errors=d.get("prob_std_errors"),
    )


def _optimal_action(should_double: bool, should_take: bool,
                    is_beaver: bool = False) -> str:
    if not should_double:
        return "No Double"
    if is_beaver:
        return "Double/Beaver"
    if should_take:
        return "Double/Take"
    return "Double/Pass"


import struct as _struct


def _make_fast_cube_cls(eng: Any):
    class _FastCubeActionResult(CubeActionResult):
        def __init__(
            self,
            cubeless_equity,
            equity_nd,
            equity_dt,
            equity_dp,
            should_double,
            should_take,
            optimal_equity,
            optimal_action,
            eval_level,
            is_beaver,
            pack_bytes,
        ):
            self.cubeless_equity = cubeless_equity
            self.equity_nd = equity_nd
            self.equity_dt = equity_dt
            self.equity_dp = equity_dp
            self.should_double = should_double
            self.should_take = should_take
            self.optimal_equity = optimal_equity
            self.optimal_action = optimal_action
            self.eval_level = eval_level
            self.is_beaver = is_beaver
            self.cubeless_se = None
            self.equity_nd_se = None
            self.equity_dt_se = None
            self.equity_double_gap_se = None
            self.details = None
            self._pack = pack_bytes
            self._probs_c = False
            self._outs_c = None

        @property
        def probs(self) -> Probabilities | None:
            v = self._probs_c
            if v is not False:
                return v
            if self.cubeless_equity is None:
                self._probs_c = None
                return None
            p = Probabilities(*_struct.unpack_from("<5f", self._pack, 4))
            self._probs_c = p
            return p

        @probs.setter
        def probs(self, val: Probabilities | None) -> None:
            self._probs_c = val

        def _ensure_outs(self):
            outs = self._outs_c
            if outs is not None:
                return outs
            pb = self._pack
            if pb[0] == 1:
                p78, sc0, so0, sc1, so1, sc2, so2 = eng.materialize_v6_cube_outcomes(pb)
            else:
                p78 = pb[24 : 24 + 936]
                sc0, so0, sc1, so1, sc2, so2 = _struct.unpack_from("<6i", pb, 24 + 936)
            outs = (
                _ArrayLazyIntuitiveCubefulAnalytics(p78, 0, sc0, so0),
                _ArrayLazyIntuitiveCubefulAnalytics(p78, 1, sc1, so1),
                _ArrayLazyIntuitiveCubefulAnalytics(p78, 2, sc2, so2),
            )
            self._outs_c = outs
            return outs

        @property
        def outcomes_nd(self):
            return self._ensure_outs()[0]

        @outcomes_nd.setter
        def outcomes_nd(self, val) -> None:
            o = self._ensure_outs()
            self._outs_c = (val, o[1], o[2])

        @property
        def outcomes_dt(self):
            return self._ensure_outs()[1]

        @outcomes_dt.setter
        def outcomes_dt(self, val) -> None:
            o = self._ensure_outs()
            self._outs_c = (o[0], val, o[2])

        @property
        def outcomes_optimal(self):
            return self._ensure_outs()[2]

        @outcomes_optimal.setter
        def outcomes_optimal(self, val) -> None:
            o = self._ensure_outs()
            self._outs_c = (o[0], o[1], val)

    return _FastCubeActionResult


def _make_fast_move_cls(eng: Any):
    class _FastMoveAnalysis(MoveAnalysis):
        def __init__(self, board, equity, cubeless_equity, equity_diff, eval_level, pack_bytes, idx):
            self.board = board
            self.equity = equity
            self.cubeless_equity = cubeless_equity
            self.equity_diff = equity_diff
            self.eval_level = eval_level
            self.player_game_plan = None
            self.opponent_game_plan = None
            self.std_error = None
            self.prob_std_errors = None
            self._pack = pack_bytes
            self._idx = idx
            self._probs_c = False
            self._out_c = None

        @property
        def probs(self) -> Probabilities | None:
            v = self._probs_c
            if v is not False:
                return v
            if self.cubeless_equity is None:
                self._probs_c = None
                return None
            p = Probabilities(*eng.unpack_v6_move_probs5(self._pack, self._idx))
            self._probs_c = p
            return p

        @probs.setter
        def probs(self, val: Probabilities | None) -> None:
            self._probs_c = val

        @property
        def outcomes(self):
            o = self._out_c
            if o is not None:
                return o
            pb = self._pack
            idx = self._idx
            if pb[0] == 1:
                p78, sc, so = eng.materialize_v6_move_outcome(pb, idx)
                o = _ArrayLazyIntuitiveCubefulAnalytics(p78, 0, sc, so)
            else:
                (nm,) = _struct.unpack_from("<I", pb, 4)
                p78_end = 8 + nm * 312
                prb_end = p78_end + nm * 20
                sc, so = _struct.unpack_from("<2i", pb, prb_end + idx * 8)
                o = _ArrayLazyIntuitiveCubefulAnalytics(memoryview(pb)[8:p78_end], idx, sc, so)
            self._out_c = o
            return o

        @outcomes.setter
        def outcomes(self, val) -> None:
            self._out_c = val

    return _FastMoveAnalysis


class BgBotAnalyzer:
    """High-level interface to the Open Sage bot engine.

    Thread-safe: multiple threads can call methods concurrently.

    Args:
        weights: Weight file configuration (defaults to production model).
        eval_level: ``'1ply'``, ``'2ply'``, ``'3ply'``, ``'4ply'``,
            ``'truncated1'``, ``'truncated2'``, ``'truncated3'``, or ``'rollout'``.
        cubeful: If True, compute cubeful checker equities.
        cube_vig: S11's 1-ply cube estimator: ``"janowski"``, ``"ridge"`` or
            ``"branch_net"``. ``None`` (the default) selects ``"branch_net"``
            for S11 models and ``"janowski"`` for older models, which support
            only Janowski. ``"ridge"`` fits the two branches in uncapped unlimited play with
            Jacoby and beavers. ``"branch_net"`` prices those branches with a
            16-unit neural network. It applies a static Janowski adjustment for
            other unlimited rules. In matches, a second network estimates the
            21-roll adjustment from the current position. Match equities use
            the score and stake of each branch. A cube cap limits future turns
            and the stake of a beaver. At the cap both branches settle at the
            fixed stake. Known settlements use their exact payouts. Ridge uses
            Janowski outside its fit. A rollout uses the configured estimator
            throughout its trials if its opening checker or cube decisions use
            1-ply. If both opening evaluators are deeper, the simulation uses
            Janowski throughout, including later 1-ply turns.
            Thus 1T uses the configured estimator, and 2T and 3T use Janowski.
        filter_max_moves: Candidate-selection filter width for
            ``eval_level='rollout'`` checker play — how many of the top
            scored moves are rolled out (default 5; the rest keep their
            filter-stage equity). Ignored by other eval levels.
        filter_threshold: Equity window for the same filter — candidates
            more than this far below the best are dropped even within the
            ``filter_max_moves`` cap (default 0.08).
        parallel_threads: Thread count (0 = auto-detect).
        n_trials: Rollout trial count.
        truncation_depth: Rollout truncation (0 = play to completion).
        decision_ply: Ply depth for move selection during rollout trials.
        truncation_ply: Ply depth for evaluation at the truncation point
            (-1 = same as ``decision_ply``). Only used by ``eval_level='rollout'``;
            the named ``truncated1/2/3`` levels fix their own truncation ply.
        late_ply: Ply for move selection after ``late_threshold`` half-moves
            (-1 = same as ``decision_ply``).
        late_threshold: Half-move index where decision ply switches to ``late_ply``.
        seed: RNG seed for rollout.
        checker: TrialEvalConfig for checker play during rollout trials.
        checker_late: TrialEvalConfig for late-game checker play.
        cube: TrialEvalConfig for cube decisions during rollout trials.
        cube_late: TrialEvalConfig for late-game cube decisions.
        prefilter_threshold: Two-stage checker_play filter for rollout levels.
            When > 0, stage 1 culls candidates with > prefilter_threshold
            1-ply equity error from best (no count cap), then stage 2 applies
            the TINY filter at 2-ply on the survivors before rollout. Defaults
            to 0.15 for truncated2, truncated3, and any non-truncated rollout
            (eval_level="rollout" with truncation_depth=0); 0.0 (legacy
            single-stage 1-ply TINY) for truncated1 and user-configured
            truncated rollouts. Pass an explicit value to override.
        move1_full_ply: ``eval_level='rollout'`` only. Play each trial's
            second half-move with the trial's own checker strategy instead of
            the engine's default 1-ply pick for that move (the move-1 cache),
            so a rollout configured never to play at 1-ply really never does.
    """

    def __init__(
        self,
        weights: WeightConfig | WeightConfigPair | None = None,
        eval_level: str = "1ply",
        cubeful: bool = True,
        *,
        cube_vig: str | None = None,
        filter_max_moves: int = 5,
        filter_threshold: float = 0.08,
        parallel_threads: int = 0,
        n_trials: int = 1296,
        truncation_depth: int = 0,
        decision_ply: int = 1,
        truncation_ply: int = -1,
        late_ply: int = -1,
        late_threshold: int = 20,
        seed: int = 42,
        bearoff_db: bool | str = True,
        checker=None,
        checker_late=None,
        cube=None,
        cube_late=None,
        ultra_late_threshold: int = 9999,
        cubeful_trial_moves: bool = True,
        cubeful_late_threshold: int = 0,
        prefilter_threshold: float | None = None,
        target_se: float = 0.0,
        max_batches: int = 50,
        move1_full_ply: bool = False,
    ):
        if weights is None:
            weights = default_weights()
        self._weights = weights
        self._cube_vig = cube_vig = resolve_cube_vig(weights, cube_vig)
        _cube_vig_kwargs(weights, cube_vig)
        self._eval_level = eval_level
        self._direct_analyzer: DirectCubefulAnalyzer | None = None

        if weights.strategy_type == "direct_cubeful":
            if not cubeful:
                raise ValueError(
                    "direct_cubeful models (stage13 and stage14) model cubeful equity directly and do not support cubeful=False"
                )
            self._prefilter_threshold = 0.0
            self._cubeful_trial_moves = True
            self._cubeful_late_threshold = 0
            self._bearoff_db = None
            # The direct model never consults the database for evaluations.
            # Keep it available on demand for Sage Pro's standalone EPC tool.
            self._epc_source = bearoff_db
            self._record_full_depth = (
                ultra_late_threshold >= 200
                and (cubeful_late_threshold == 0 or cubeful_late_threshold >= 200)
                and cubeful_trial_moves
            )
            self._analyzer = None
            self._scalar_cube_strategy = None
            plies = _direct_rollout_plies(
                eval_level, decision_ply, late_ply, truncation_ply,
                checker, checker_late, cube, cube_late,
            )
            self._direct_analyzer = DirectCubefulAnalyzer(
                weights=weights,
                eval_level=eval_level,
                filter_max_moves=filter_max_moves,
                filter_threshold=filter_threshold,
                parallel_threads=parallel_threads,
                n_trials=n_trials,
                truncation_depth=truncation_depth,
                late_threshold=late_threshold,
                seed=seed,
                **plies,
            )
            self._fast_cube_cls = _make_fast_cube_cls(self._direct_analyzer._engine)
            self._fast_move_cls = _make_fast_move_cls(self._direct_analyzer._engine)
            return
        # Two-stage checker_play filter: 1-ply loose cull (prefilter_threshold)
        # then 2-ply TINY. Defaults to 0.15 for truncated2, truncated3, and
        # any non-truncated rollout (eval_level="rollout" with
        # truncation_depth=0); 0.0 (disabled, legacy single-stage 1-ply
        # TINY) elsewhere. Rationale: the rollout is expensive enough at all
        # those levels that pre-rollout filtering is worth the small 2-ply
        # cost; 1T and user-configured truncated rollouts are cheap enough
        # that the extra 2-ply scoring isn't worth it. User-supplied value
        # overrides the per-level default.
        if prefilter_threshold is None:
            is_full_rollout = (
                eval_level == "rollout" and truncation_depth == 0
            )
            if is_full_rollout:
                # Keep the loose stage-1 cull comfortably wider than the
                # final candidate filter so a widened filter_threshold
                # (wide/gigantic search interval) is never strangled by the
                # prefilter. The default filter (0.08) yields the historical
                # 0.15.
                prefilter_threshold = max(0.15, filter_threshold + 0.05)
            elif eval_level in ("truncated2", "truncated3"):
                prefilter_threshold = 0.15
            else:
                prefilter_threshold = 0.0
        self._prefilter_threshold = float(prefilter_threshold)
        # Flag-gated cube-aware trial moves (see ROLLOUT.md). Default
        # False keeps existing rollout behavior. When True, all rollout-based
        # eval levels select trial moves by cubeful equity against the trial's
        # cube state instead of cubeless equity.
        self._cubeful_trial_moves = bool(cubeful_trial_moves)
        # Per-move drop-to-cubeless threshold for full-game rollouts where
        # ultra_late_threshold=9999 keeps cubeful active for ~50 half-moves.
        # 0 = inherit from ultra_late_threshold (no separate drop).
        self._cubeful_late_threshold = int(cubeful_late_threshold)
        # Load bearoff database
        self._bearoff_db = _load_bearoff_db(bearoff_db)

        if eval_level == "1ply":
            inner: _CubelessBase = _OnePlyAnalyzer(weights, cube_vig)
        elif eval_level in ("2ply", "3ply", "4ply"):
            n_plies = int(eval_level[0])
            inner = _MultiPlyAnalyzer(
                weights, n_plies=n_plies,
                parallel_threads=parallel_threads,
                cube_vig=cube_vig,
            )
        elif eval_level == "truncated1":
            # 1T: 72 trials (2x36) -- a multiple of 36, so the first roll is
            # exactly stratified. XG Roller's 42 is not, which 2x over-weights
            # 6 ordered first rolls and biases the result (benchmark PR 2.23 ->
            # 0.50 going 42 -> 72). Otherwise XG-Roller-style: trunc-5, 1-ply.
            inner = _RolloutAnalyzer(
                weights,
                cube_vig=cube_vig,
                n_trials=72,
                truncation_depth=5,
                decision_ply=1,
                n_threads=parallel_threads,
                seed=seed,
                ultra_late_threshold=2,
                cubeful_trial_moves=self._cubeful_trial_moves,
                cubeful_late_threshold=self._cubeful_late_threshold,
            )
        elif eval_level == "truncated2":
            # 2T: trunc-7, 360 trials. Checker 2-ply on the first ply then
            # 1-ply (late_threshold=1); cube 2-ply throughout; 2-ply truncation
            # eval; no ultra-late 1-ply drop (ultra_late=9999). Beats XG Roller+
            # (benchmark PR 0.89 -> 0.36). Was: late_threshold=2, ultra_late=2,
            # 1-ply late cube + 1-ply truncation eval (the ply-drop economies
            # that cost ~0.5 PR).
            inner = _RolloutAnalyzer(
                weights,
                cube_vig=cube_vig,
                n_trials=360,
                truncation_depth=7,
                decision_ply=2,
                truncation_ply=2,
                n_threads=parallel_threads,
                seed=seed,
                late_ply=1,
                late_threshold=1,
                cube=bgbot_cpp.TrialEvalConfig(ply=2),
                cube_late=bgbot_cpp.TrialEvalConfig(ply=2),
                ultra_late_threshold=9999,
                cubeful_trial_moves=self._cubeful_trial_moves,
                cubeful_late_threshold=self._cubeful_late_threshold,
                prefilter_threshold=self._prefilter_threshold,
            )
        elif eval_level == "truncated3":
            # 3T: trunc-7, 3-ply early then 2-ply late (ultra_late=9999 disables
            # the 1-ply drop). Closer to XG Roller++. (Was trunc-5 / 1-ply late.)
            inner = _RolloutAnalyzer(
                weights,
                cube_vig=cube_vig,
                n_trials=360,
                truncation_depth=7,
                decision_ply=3,
                n_threads=parallel_threads,
                seed=seed,
                late_ply=2,
                late_threshold=2,
                ultra_late_threshold=9999,
                cubeful_trial_moves=self._cubeful_trial_moves,
                cubeful_late_threshold=self._cubeful_late_threshold,
                prefilter_threshold=self._prefilter_threshold,
            )
        elif eval_level == "rollout":
            inner = _RolloutAnalyzer(
                weights,
                cube_vig=cube_vig,
                n_trials=n_trials,
                truncation_depth=truncation_depth,
                decision_ply=decision_ply,
                truncation_ply=truncation_ply,
                n_threads=parallel_threads,
                seed=seed,
                late_ply=late_ply,
                late_threshold=late_threshold,
                checker=checker,
                checker_late=checker_late,
                cube=cube,
                cube_late=cube_late,
                ultra_late_threshold=ultra_late_threshold,
                cubeful_trial_moves=self._cubeful_trial_moves,
                cubeful_late_threshold=self._cubeful_late_threshold,
                prefilter_threshold=self._prefilter_threshold,
                target_se=target_se,
                max_batches=max_batches,
                filter_max_moves=filter_max_moves,
                filter_threshold=filter_threshold,
                move1_full_ply=move1_full_ply,
            )
        else:
            raise ValueError(f"Unknown eval_level: {eval_level!r}")

        # Set bearoff DB on inner analyzer and its C++ strategies
        if self._bearoff_db is not None:
            inner._bearoff_db = self._bearoff_db
            # Wrap the 1-ply strategy in BearoffStrategy so 1-ply scoring used
            # for filter ranking returns exact DB probs at bearoff positions.
            # Without this, the 1-ply NN can mis-rank candidates whose post-move
            # boards are bearoff (e.g. a position the NN says has P(GL)=0.01 but
            # the DB knows is exactly 0.139), causing the filter to drop near-
            # equivalent moves before N-ply evaluation.
            inner._strategy_1ply = bgbot_cpp.BearoffStrategy(
                inner._strategy_1ply, self._bearoff_db)
            if isinstance(inner, _MultiPlyAnalyzer):
                bgbot_cpp.multipy_set_bearoff_db(inner._strategy_nply, self._bearoff_db)
            elif isinstance(inner, _RolloutAnalyzer):
                bgbot_cpp.rollout_set_bearoff_db(inner._rollout_strategy, self._bearoff_db)
                if inner._strategy_2ply is not None:
                    bgbot_cpp.multipy_set_bearoff_db(inner._strategy_2ply, self._bearoff_db)

        if cubeful:
            self._analyzer = _CubefulAnalyzer(inner)
        else:
            self._analyzer = inner
        # The scalar cube path can use the existing bearoff-aware strategy
        # directly. Older extensions keep using the unified analyzer below.
        self._scalar_cube_strategy = (inner._strategy_1ply if isinstance(inner, _OnePlyAnalyzer)
                                      and hasattr(bgbot_cpp, "cube_action_1ply_loaded") else None)

    @property
    def cube_vig(self) -> str:
        """Configured 1-ply cube-vig estimator."""
        return self._cube_vig

    def cancel(self):
        """Request cancellation of an in-progress rollout.

        Thread-safe. Only effective when the analyzer uses rollout evaluation.
        After calling cancel(), the next or in-progress checker_play() or
        cube_action() call will raise :class:`RolloutCancelled`.
        Call :meth:`reset_cancel` before reusing the analyzer.
        """
        if self._direct_analyzer is not None:
            self._direct_analyzer.cancel()
            return
        inner = self._analyzer
        if isinstance(inner, _CubefulAnalyzer):
            inner = inner._inner
        if isinstance(inner, _RolloutAnalyzer):
            inner.cancel()

    def reset_cancel(self):
        """Clear cancellation flag so the analyzer can be reused."""
        if self._direct_analyzer is not None:
            self._direct_analyzer.reset_cancel()
            return
        inner = self._analyzer
        if isinstance(inner, _CubefulAnalyzer):
            inner = inner._inner
        if isinstance(inner, _RolloutAnalyzer):
            inner.reset_cancel()

    def epc(self, board: list[int], player: int = 0) -> float | None:
        """Return Effective Pip Count for a player in a bearoff position.

        EPC = mean_rolls × (49/6), where mean_rolls is the expected number
        of rolls to bear off all checkers (including the upcoming roll).

        Args:
            board: 26-element board array.
            player: 0 = player on roll, 1 = opponent.

        Returns:
            EPC as a float, or None if the position is not in the bearoff DB.
        """
        if self._direct_analyzer is not None and self._epc_source:
            self._bearoff_db = _load_bearoff_db(self._epc_source)
            self._epc_source = False
        if self._bearoff_db is None or not self._bearoff_db.is_bearoff(board):
            return None
        return self._bearoff_db.lookup_epc(board, player)

    def set_seed(self, seed: int) -> None:
        """Reseed the underlying rollout RNG, if this analyzer is rollout-based.

        Used to run independent seeded batches of the same position while
        keeping the rollout SharedPosCache warm (e.g. lockstep target-SE checker
        rollouts). No-op for non-rollout eval levels.
        """
        if self._direct_analyzer is not None:
            self._direct_analyzer.set_seed(seed)
            return
        inner = getattr(self, "_analyzer", None)
        if inner is not None and hasattr(inner, "set_seed"):
            inner.set_seed(seed)

    def choose_move(
        self, board: list[int], die1: int, die2: int,
        cube_value: int = 1, cube_owner: str = "centered", *,
        jacoby: bool = True, beaver: bool = True, max_cube_value: int = 0,
        gammonless: bool | str = False,
    ) -> list[int] | None:
        """Choose one unlimited play, returning None on a forced pass.

        At 1P Stage 14 can shortlist moves. Use checker_play for a complete
        ranking or for match play.
        """
        rules = dict(jacoby=jacoby, beaver=beaver, max_cube_value=max_cube_value,
                     gammonless=gammonless)
        direct = self._direct_analyzer
        if direct is not None and direct._mode == "ply":
            return direct.choose_move(board, die1, die2, cube_value, cube_owner, **rules)
        # Keep legacy strategies and rollout cancellation on the analyzer path.
        result = self.checker_play(board, die1, die2, cube_value, cube_owner, **rules)
        if not result.moves:
            return None
        chosen = list(result.moves[0].board)
        return None if chosen == list(board) else chosen

    def checker_play(
        self,
        board: list[int],
        die1: int,
        die2: int,
        cube_value: int = 1,
        cube_owner: str = "centered",
        include_game_plans: bool = False,
        progress_callback: Any | None = None,
        *,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
        force_boards: list[list[int]] | None = None,
        finalize_progress: Any | None = None,
    ) -> CheckerPlayResult:
        """Analyze all legal moves for a checker play decision.

        Returns moves sorted by equity (best first). Each move includes
        post-move probabilities and equity difference from the best move.

        Args:
            board: 26-element board array.
            die1, die2: Dice values (1-6).
            cube_value: Current cube value.
            cube_owner: ``'centered'``, ``'player'``, or ``'opponent'``.
            include_game_plans: If True, populate ``player_game_plan`` and
                ``opponent_game_plan`` on each :class:`MoveAnalysis`.
            progress_callback: Optional ``callback(completed, total, partial)``
                for rollout progress.
            finalize_progress: Optional ``callback(completed, total)`` for the
                rollout's finalizing phase, where moves the filter dropped are
                promoted and rolled out one at a time (see
                ``_CubefulAnalyzer.checker_play_analytics``). Reports each
                promotion's own 0 -> n_trials trial arc, restarting per move,
                so a UI can keep a live progress bar through a phase that
                ``progress_callback`` can only report as "past 100%".
            away1: Points player needs to win (0 = money game).
            away2: Points opponent needs to win (0 = money game).
            is_crawford: True if this is the Crawford game.
            gammonless: Stage 13 or Stage 14 unlimited only. All wins pay one current cube. Ignores Jacoby.
            jacoby: If True, gammons/backgammons don't count when cube is
                centered (money games only). Auto-disabled for match play.
            max_cube_value: Maximum cube (0 = unlimited), or a power of two >= 2.
            beaver: If True, opponent can beaver after being doubled
                (money games only). Auto-disabled for match play.
            force_boards: Optional list of post-move boards (mover's
                perspective) to always evaluate at the full level, bypassing
                the move filter. Boards that aren't legal candidates are
                ignored. Used by the app's expert re-evaluation so the move a
                player actually made is always scored at the expert level.
        """
        if max_cube_value != 0 or max_cube_value is False:
            _validate_cube_limit(cube_value, max_cube_value)
        if away1 > 0 or away2 > 0:
            jacoby = False
            beaver = False
        if gammonless and self._direct_analyzer is None:
            raise ValueError("gammonless requires Stage 13 or Stage 14 unlimited play")
        if self._direct_analyzer is not None:
            da = self._direct_analyzer
            if da._mode == "ply" and not include_game_plans and not gammonless:
                return da._engine.bgbot_checker_play_fast(
                    board, die1, die2, cube_value, cube_owner, away1, away2, is_crawford,
                    jacoby, beaver, max_cube_value, da._code,
                    da._filter_max_moves, da._filter_threshold, force_boards, da._threads,
                    da._level_label, CheckerPlayResult, self._fast_move_cls,
                )
            if da._mode == "ply":
                rows, p78 = da._engine.checker_play_fast(
                    board, die1, die2, cube_value, cube_owner, away1, away2, is_crawford,
                    jacoby, beaver, max_cube_value, da._code,
                    da._filter_max_moves, da._filter_threshold, force_boards, da._threads,
                    _gammonless_mode(gammonless),
                )
                moves = []
                for idx, (b_py, eq, eq_diff, eply, p_tup, cl_eq, has_cl, sc, so) in enumerate(rows):
                    pgp, ogp = _classify_move_game_plans(b_py) if include_game_plans else (None, None)
                    moves.append(
                        MoveAnalysis(
                            board=b_py,
                            equity=eq,
                            cubeless_equity=(cl_eq if has_cl else None),
                            probs=(Probabilities(*p_tup) if has_cl else None),
                            equity_diff=eq_diff,
                            eval_level=_eval_ply_to_label(eply),
                            player_game_plan=pgp,
                            opponent_game_plan=ogp,
                            std_error=None,
                            prob_std_errors=None,
                            outcomes=_ArrayLazyIntuitiveCubefulAnalytics(p78, idx, sc, so),
                        )
                    )
                eval_level = moves[0].eval_level if moves else da.level_label
                return CheckerPlayResult(
                    moves=moves,
                    board=board if isinstance(board, list) else list(board),
                    die1=die1,
                    die2=die2,
                    eval_level=eval_level,
                )
            try:
                dmoves = da.checker_play(
                    board,
                    die1,
                    die2,
                    cube_value=cube_value,
                    cube_owner=cube_owner,
                    away1=away1,
                    away2=away2,
                    is_crawford=is_crawford,
                    jacoby=jacoby,
                    gammonless=gammonless,
                    beaver=beaver,
                    max_cube_value=max_cube_value,
                    force_boards=force_boards,
                    progress=_direct_progress(progress_callback),
                )
            except bgbot_cpp.RolloutCancelled:
                raise RolloutCancelled()
            moves = []
            for m in dmoves:
                pgp, ogp = _classify_move_game_plans(m.board) if include_game_plans else (None, None)
                moves.append(
                    MoveAnalysis(
                        board=m.board,
                        equity=m.equity,
                        cubeless_equity=m.cubeless_equity,
                        probs=m.probs,
                        equity_diff=m.equity_diff,
                        eval_level=m.eval_level,
                        player_game_plan=pgp,
                        opponent_game_plan=ogp,
                        std_error=m.std_error,
                        prob_std_errors=None,
                        outcomes=m.outcomes,
                    )
                )
            eval_level = moves[0].eval_level if moves else self._direct_analyzer.level_label
            return CheckerPlayResult(
                moves=moves,
                board=list(board),
                die1=die1,
                die2=die2,
                eval_level=eval_level,
            )
        raw = self._analyzer.checker_play_analytics(
            board, die1, die2, cube_value, cube_owner, progress_callback,
            away1=away1, away2=away2, is_crawford=is_crawford, jacoby=jacoby,
            beaver=beaver, **_cube_limit_kwargs(max_cube_value), force_boards=force_boards,
            finalize_progress=finalize_progress,
        )
        moves = [_dict_to_move_analysis(d, include_game_plans) for d in raw]
        eval_level = moves[0].eval_level if moves else self._eval_level
        return CheckerPlayResult(
            moves=moves, board=board, die1=die1, die2=die2,
            eval_level=eval_level,
        )

    def post_move_analytics(
        self,
        board: list[int],
        cube_owner: str = "centered",
        cube_value: int = 1,
        *,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
        progress_callback: Any | None = None,
    ) -> PostMoveAnalysis:
        """Evaluate a post-move position (right before the opponent's turn).

        Returns cubeless probabilities, cubeless equity, and cubeful equity
        from the perspective of the player who just moved.

        Args:
            board: 26-element post-move board array (player who moved's perspective).
            cube_owner: ``'centered'``, ``'player'``, or ``'opponent'``.
            cube_value: Current cube value.
            away1: Points player needs to win (0 = money game).
            away2: Points opponent needs to win (0 = money game).
            is_crawford: True if this is the Crawford game.
            gammonless: Stage 13 or Stage 14 unlimited only. All wins pay one current cube. Ignores Jacoby.
            jacoby: If True, gammons/backgammons don't count when cube is
                centered (money games only). Auto-disabled for match play.
            beaver: Allow a beaver in unlimited play.
            max_cube_value: Maximum cube value, or 0 for an unlimited cube.
            progress_callback: Optional ``callback(completed, total)`` called
                from inside the rollout's worker threads.  Only meaningful for
                rollout eval levels — N-ply and 1-ply paths return synchronously
                and don't emit progress.
        """
        if max_cube_value != 0 or max_cube_value is False:
            _validate_cube_limit(cube_value, max_cube_value)
        if away1 > 0 or away2 > 0:
            jacoby = False
            beaver = False
        if gammonless and self._direct_analyzer is None:
            raise ValueError("gammonless requires Stage 13 or Stage 14 unlimited play")
        if self._direct_analyzer is not None:
            try:
                dpm = self._direct_analyzer.post_move_analytics(
                    board,
                    cube_owner=cube_owner,
                    cube_value=cube_value,
                    away1=away1,
                    away2=away2,
                    is_crawford=is_crawford,
                    jacoby=jacoby,
                    gammonless=gammonless,
                    beaver=beaver,
                    max_cube_value=max_cube_value,
                    progress=_direct_progress(progress_callback),
                )
            except bgbot_cpp.RolloutCancelled:
                raise RolloutCancelled() from None
            return PostMoveAnalysis(
                probs=dpm.probs,
                cubeless_equity=dpm.cubeless_equity,
                cubeful_equity=dpm.cubeful_equity,
                eval_level=dpm.eval_level,
                cubeless_se=None,
                cubeful_se=dpm.cubeful_se,
                outcomes=dpm.outcomes,
            )

        inner = self._analyzer
        if isinstance(inner, _CubefulAnalyzer):
            inner = inner._inner

        # Evaluate the post-move board (NN outputs from mover's perspective).
        # When the inner analyzer is a rollout AND cube-aware trial moves is
        # enabled, route through cubeful_evaluate_board so the trial loop
        # receives the cube state and selects moves by cubeful equity. The
        # cubeless probs and cubeful equity both come from the same trials.
        # Otherwise derive the cubeful value from the returned probabilities.
        owner = resolve_owner(cube_owner)
        use_cubeful_rollout = (
            isinstance(inner, _RolloutAnalyzer)
            and self._cubeful_trial_moves
        )

        tree_cf = None
        if isinstance(inner, _MultiPlyAnalyzer):
            n_plies = inner._n_plies
            inner._strategy_nply.clear_cache()
            # Route through cubeful_probs_nply (N-ply CUBE-AWARE tree) when
            # cube info is meaningful so the returned probs reflect match-aware
            # interior picks. Falls back to cubeless evaluate_board when no
            # cube info is present (no-op for 1-ply where there's nothing to
            # change).
            if owner is not None and n_plies > 1:
                # Mirror the flip/perspective dance in _cubeful_equity: flip
                # the board to opp's POV, flip the cube owner, swap away
                # scores; cubeful_probs_nply returns probs in opp's POV at the
                # flipped pre-roll position; invert to get back to ours.
                opp_pre_roll = bgbot_cpp.flip_board(board)
                opp_owner = _FLIP_OWNER[owner]
                tree_kwargs = dict(
                    n_threads=getattr(inner, '_parallel_threads', 1),
                    cube_value=cube_value,
                    away1=away2, away2=away1, is_crawford=is_crawford,
                    jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
                    bearoff_db=getattr(inner, '_bearoff_db', None),
                )
                if inner._cube_vig_kwargs.get("cube_vig") == "branch_net":
                    value = bgbot_cpp.cubeful_probs_and_equity_nply(
                        opp_pre_roll, opp_owner, inner._strategy_1ply, n_plies, **tree_kwargs)
                    opp_probs = value["probs"]
                    tree_cf = -value["equity"]
                else:
                    opp_probs = bgbot_cpp.cubeful_probs_nply(
                        opp_pre_roll, opp_owner, inner._strategy_1ply, n_plies, **tree_kwargs)
                # invert_probs from bgsage.board: [W, gW, bW, gL, bL] in opp's
                # POV → [1-W, gL, bL, gW, bW] in our POV
                probs = [1.0 - opp_probs[0],
                         opp_probs[3], opp_probs[4],
                         opp_probs[1], opp_probs[2]]
                cl_eq = (2.0 * probs[0] - 1.0
                         + probs[1] - probs[3]
                         + probs[2] - probs[4])
                if tree_cf is not None and away1:
                    cl_eq = _match_cubeless_equity(probs, away1, away2, cube_value, is_crawford)
                r = {"probs": probs, "equity": cl_eq}
            else:
                r = inner._strategy_nply.evaluate_board(board, board)
            eval_level = f"{n_plies}-ply"
        elif isinstance(inner, _RolloutAnalyzer):
            if use_cubeful_rollout:
                r = inner._rollout_strategy.cubeful_evaluate_board(
                    board, board,
                    cube_value=cube_value, owner=owner,
                    away1=away1, away2=away2, is_crawford=is_crawford,
                    jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
                    progress=progress_callback,
                )
            else:
                r = inner._rollout_strategy.evaluate_board(
                    board, board,
                    progress=progress_callback,
                )
            eval_level = "Rollout"
        else:
            r = inner._strategy_1ply.evaluate_board(board, board)
            eval_level = "1-ply"

        if isinstance(inner, _RolloutAnalyzer):
            probs_list, cl_eq = inner._rollout_cubeless_values(board, r, post_move=True)
        else:
            probs_list = list(r["probs"])
            cl_eq = r["equity"]

        if tree_cf is not None:
            cf_eq = tree_cf
        elif use_cubeful_rollout:
            # cubeful_evaluate_board returns cubeful_equity in basis-cube
            # units already (computed from the rollout's own trial paths,
            # including the opponent's optimal cube action at the start of
            # their turn). No post-hoc Janowski needed.
            cf_eq = float(r["cubeful_equity"])
        elif isinstance(inner, _OnePlyAnalyzer):
            cf_eq, cl_eq, probs_list = inner._post_move_values(
                board, probs_list, cl_eq, cube_value, owner, away1, away2,
                is_crawford, jacoby, beaver, max_cube_value)
        else:
            cf_eq = bgbot_cpp.post_move_cubeful_equity_1ply(
                board, probs_list, cube_value, owner, away1, away2,
                is_crawford, jacoby, beaver, max_cube_value,
                **({"loaded_strategy": inner._strategy_1ply} if inner._cube_vig_kwargs else {}),
            )

        return PostMoveAnalysis(
            probs=Probabilities.from_list(probs_list),
            cubeless_equity=cl_eq,
            cubeful_equity=cf_eq,
            eval_level=eval_level,
            cubeless_se=(float(r["std_error"])
                         if isinstance(r, dict) and r.get("std_error") is not None
                         else None),
            cubeful_se=(float(r["cubeful_se"])
                        if isinstance(r, dict) and r.get("cubeful_se") is not None
                        else None),
        )

    def cube_action(
        self,
        board: list[int],
        cube_value: int = 1,
        cube_owner: str = "centered",
        *,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
        incl_2ply_details: bool = False,
        progress_callback=None,
    ) -> CubeActionResult:
        """Analyze the cube decision for a pre-roll position.

        Returns cubeful equities for No Double, Double/Take, Double/Pass,
        with the optimal action and pre-roll cubeless probabilities.
        Rollouts also report equity_double_gap_se for the paired difference
        equity_dt - equity_nd, before considering a pass.

        Args:
            board: 26-element board array.
            cube_value: Current cube value.
            cube_owner: ``'centered'``, ``'player'``, or ``'opponent'``.
            away1: Points player needs to win (0 = money game).
            away2: Points opponent needs to win (0 = money game).
            is_crawford: True if this is the Crawford game.
            gammonless: Stage 13 or Stage 14 unlimited only. All wins pay one current cube. Ignores Jacoby.
            jacoby: If True, gammons/backgammons don't count when cube is
                centered (money games only). Auto-disabled for match play.
            max_cube_value: Maximum cube (0 = unlimited), or a power of two >= 2.
            beaver: If True, opponent can beaver (redouble while retaining
                ownership) after being doubled. Money games only.
                Auto-disabled for match play.
            incl_2ply_details: Capture player rolls for ND and legal DT.
                Direct N-ply results use the actual first-roll choices and
                backed-up equities. Probabilities come from the 1-ply head
                on each chosen board. Legacy 3-ply and deeper searches may
                also return opponent rolls.
        """
        if max_cube_value != 0 or max_cube_value is False:
            _validate_cube_limit(cube_value, max_cube_value)
        if away1 > 0 or away2 > 0:
            jacoby = False
            beaver = False
        if gammonless and self._direct_analyzer is None:
            raise ValueError("gammonless requires Stage 13 or Stage 14 unlimited play")
        if self._direct_analyzer is not None:
            da = self._direct_analyzer
            if da._mode == "ply" and not incl_2ply_details and not gammonless:
                return da._engine.bgbot_cube_action_fast(
                    board, cube_value, cube_owner, away1, away2, is_crawford,
                    jacoby, beaver, max_cube_value, da._code, da._threads,
                    da._level_label, self._fast_cube_cls,
                )
            try:
                dca = da.cube_action(
                    board,
                    cube_value=cube_value,
                    cube_owner=cube_owner,
                    away1=away1,
                    away2=away2,
                    is_crawford=is_crawford,
                    jacoby=jacoby,
                    gammonless=gammonless,
                    beaver=beaver,
                    max_cube_value=max_cube_value,
                    incl_2ply_details=incl_2ply_details,
                    progress=_direct_progress(progress_callback),
                )
            except bgbot_cpp.RolloutCancelled:
                raise RolloutCancelled()
            return CubeActionResult(
                probs=dca.probs,
                cubeless_equity=dca.cubeless_equity,
                equity_nd=dca.equity_nd,
                equity_dt=dca.equity_dt,
                equity_dp=dca.equity_dp,
                should_double=dca.should_double,
                should_take=dca.should_take,
                optimal_equity=dca.optimal_equity,
                optimal_action=_optimal_action(
                    dca.should_double, dca.should_take, dca.is_beaver
                ),
                eval_level=dca.eval_level,
                is_beaver=dca.is_beaver,
                cubeless_se=None,
                equity_nd_se=dca.equity_nd_se,
                equity_dt_se=dca.equity_dt_se,
                equity_double_gap_se=dca.equity_double_gap_se,
                details=dca.details,
                outcomes_nd=dca.outcomes_nd,
                outcomes_dt=dca.outcomes_dt,
                outcomes_optimal=dca.outcomes_optimal,
            )
        if self._scalar_cube_strategy is not None:
            if incl_2ply_details:
                raise ValueError("incl_2ply_details requires at least 2-ply evaluation")
            probs, cl, nd, dt, dp, double, take, optimal, is_beaver = bgbot_cpp.cube_action_1ply_loaded(
                board, self._scalar_cube_strategy, cube_value, resolve_owner(cube_owner), away1, away2,
                is_crawford, jacoby, beaver, max_cube_value)
            return CubeActionResult(
                probs=Probabilities(*probs), cubeless_equity=cl, equity_nd=nd, equity_dt=dt, equity_dp=dp,
                should_double=double, should_take=take, optimal_equity=optimal,
                optimal_action=_optimal_action(double, take, is_beaver), eval_level="1-ply", is_beaver=is_beaver)
        raw = self._analyzer.cube_action_analytics(
            board, cube_value, cube_owner,
            progress_callback=progress_callback,
            away1=away1, away2=away2, is_crawford=is_crawford,
            jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
            incl_2ply_details=incl_2ply_details,
        )
        probs = Probabilities.from_list(raw["probs"])
        is_beaver = raw.get("is_beaver", False)
        return CubeActionResult(
            probs=probs,
            cubeless_equity=raw["cubeless_equity"],
            equity_nd=raw["equity_nd"],
            equity_dt=raw["equity_dt"],
            equity_dp=raw["equity_dp"],
            should_double=raw["should_double"],
            should_take=raw["should_take"],
            optimal_equity=raw["optimal_equity"],
            optimal_action=_optimal_action(
                raw["should_double"], raw["should_take"], is_beaver),
            eval_level=raw["eval_level"],
            is_beaver=is_beaver,
            cubeless_se=raw.get("cubeless_se"),
            equity_nd_se=raw.get("equity_nd_se"),
            equity_dt_se=raw.get("equity_dt_se"),
            equity_double_gap_se=raw.get("equity_double_gap_se"),
            details=raw.get("details"),
        )

    def record_paths(
        self,
        board: list[int],
        cube_value: int = 1,
        cube_owner: str = "centered",
        *,
        basis_cube_value: int | None = None,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
        progress_callback: Any | None = None,
    ) -> dict:
        """Play ``n_trials`` games of one cubeful branch out and keep them all.

        The Rollout Simulator plays one branch using the rollout's dice and
        decision policy and returns the games as flat numpy arrays. Stage 13
        and Stage 14 use the same checker policy for a recorded branch and
        its counterpart in a cube rollout. Record ND and DT with the same
        seed to pair their dice even when their checker plays differ.
        Requires a full rollout, a positive multiple of 36 trials, cube-aware
        moves and N-ply evaluators. See ROLLOUT.md "Recorded rollouts".

        Args:
            board: 26-element PRE-ROLL board; the player on roll is the
                *starting mover* (SP).
            cube_value, cube_owner: the cube the games play with, AFTER the
                root cube decision, which is the caller's (move 0 has no cube
                check). E.g. a Double/Take from a centred 1-cube is
                ``cube_value=2, cube_owner="opponent"``.
            basis_cube_value: the cube BEFORE that decision (default:
                ``cube_value``). Money values are points per basis cube.
            away1, away2, is_crawford: match score from SP's perspective
                (0, 0 = unlimited game; jacoby/beaver are then disabled).
            jacoby, beaver: Cube rules for unlimited play.
            max_cube_value: Maximum cube in unlimited or match play, or 0 for
                an uncapped cube. The recorded branch starts below this limit.
            progress_callback: optional ``callback(completed, total)``.

        Indexing: N = trials, S = total steps, C = total candidates. Trial t's
        steps are ``[step_offset[t], step_offset[t] + n_steps[t])``; step s's
        candidates are ``[cand_offset[s], cand_offset[s] + cand_count[s])``.
        Step j is one half-move: an optional cube action, then the roll and
        the play. The mover of step j is SP when j is even.

        Perspectives and units:
          * "SP view": the starting mover's perspective, exactly as the engine
            accumulates it. Money: points per basis cube. Match: SP's MWC
            (luck in MWC differences).
          * "mover view": the player on roll at that step. Boards are 26-int
            mover-perspective boards (mover positive, mover's bar at 25).
            Cube and candidate values: money equity per CURRENT cube
            (normalised to cube 1; DP = +1); match: the mover's MWC.
          * Probabilities are [win, gammon win, backgammon win, gammon loss,
            backgammon loss] (gammons include backgammons).

        Returns a dict with:

        Scalars: ``n_trials`` (int), ``seed`` (int), ``basis_cube`` (int).

        Trial arrays, shape [N]:
          * ``n_steps`` int32: recorded steps.
          * ``step_offset`` int64: first step index in the step arrays.
          * ``end_kind`` uint8: 1 bear-off, 2 pass, 3 move cap (200 half-moves).
          * ``winner`` int8: +1 SP, -1 the other side, 0 at the cap.
          * ``multiplier`` uint8: 1/2/3 (single/gammon/backgammon) at a
            bear-off, 1 for a pass, 0 at the cap.
          * ``jacoby_single`` bool: a gammon/backgammon scored as a single
            (Jacoby, centred cube).
          * ``final_cube`` int32: the cube the game was scored at (for a pass,
            the cube before the offer).
          * ``final_owner`` int8: cube owner then -- 0 centred, +1 SP, -1 other.
          * ``offered_cube`` int32: the cube offered when the game ended by a
            pass, else 0.
          * ``raw`` float64: the game's raw (not variance-reduced) cubeful
            result, SP view. ``raw - sum(luck[steps j >= 1])`` is the trial's
            variance-reduced value.
          * ``cl_raw`` float64 [N, 5]: raw cubeless outcome, SP view: the
            finished game's terminal probs (0/1), or after a pass the
            continuation's (see below), or the 1-ply estimate where the
            continuation itself was passed, or the truncation estimate at the
            cap.
          * ``cl_cont_luck`` float64 [N, 5]: cubeless roll luck accumulated
            after a pass, SP view, as added. After a pass the board plays on
            for cubeless accounting only (doubled cube, owned by the taker);
            the cubeless VR value is ``cl_raw - sum(luck_cl) - cl_cont_luck``.

        Step arrays, shape [S]:
          * ``board_after`` int8 [S, 26]: the board after the play, mover
            view; on a pass, the pre-roll board.
          * ``dice`` uint8 [S, 2]: the dice as rolled; 0, 0 on a pass.
          * ``cube_action`` uint8: 0 none (no cube access, or step 0), 1 no
            double, 2 double/take, 3 double/beaver, 4 double/pass (the game
            ends at this step; no dice, no play).
          * ``cube_value_before`` int32, ``cube_owner_before`` int8,
            ``cube_value_after`` int32, ``cube_owner_after`` int8: the cube
            around this step's cube action; owners mover-relative (0 centred,
            1 mover, 2 opponent). After a pass the cube is unchanged.
          * ``can_double`` bool: the mover had cube access.
          * ``cd_values`` float32 [S, 3]: the ND, DT, DP values the decision
            used, mover view (DT holds double/beaver when the taker would
            beaver); NaN without a decision.
          * ``cd_probs`` float32 [S, 5]: the mover's pre-roll probabilities
            behind it (1-ply, or exact bearoff); NaN without a decision.
          * ``cd_ply`` uint8: 1 = the 1-ply decision/screen alone, N = the
            screen escalated to the N-ply cube evaluator, 255 = screen-only on
            exact bearoff probabilities, 0 = no decision.
          * ``probs_after`` float32 [S, 5]: 1-ply post-move probabilities of
            the played board, mover view; NaN on a pass.
          * ``value_after`` float32: its 1-ply cubeful value, SP view (money:
            points per basis cube; match: SP's MWC); NaN on a pass.
          * ``luck`` float64: cubeful ROLL luck, SP view, as added (the
            1-ply cubeful value of the 1-ply-best play of the actual roll minus
            the mean over the 21 rolls). Zero mean given the position.
          * ``luck_cl`` float64 [S, 5]: the cubeless roll luck, SP view.
          * ``luck_valid`` bool: False at step 0 (the stratified first roll's
            luck sums to zero over all games and is never subtracted; the
            values are shown for display) and on a pass.
          * ``cand_offset`` int64, ``cand_count`` uint8 (``min(5, n_legal)``;
            0 on a pass), ``n_legal`` uint16 (distinct legal plays of the
            roll; a roll with no legal move counts one, the unchanged board).

        Candidate arrays, shape [C] -- the plays as the engine scored them,
        the played move FIRST, then the rest best first:
          * ``cand_board`` int8 [C, 26]: post-move board, mover view.
          * ``cand_equity`` float32: cubeful value, mover view (money: equity
            per current cube; match: MWC), under the cube the play was chosen
              with. Direct rollouts use the cube after the action. Legacy
              step 1 uses the cube before the action.
          * ``cand_probs`` float32 [C, 5]: post-move probabilities, mover
              view. Direct rollouts keep the 1-ply probability head when
              the top two candidate equities are rescored more deeply.
          * ``cand_ply`` uint8: 1 = 1-ply (the 1-ply checker, or the N-ply
            selection's 1-ply screen), N = rescored at N-ply, 255 = exact
            probabilities (terminal or bearoff database).
        """
        if gammonless and self._direct_analyzer is None:
            raise ValueError("gammonless requires Stage 13 or Stage 14 unlimited play")
        if self._direct_analyzer is not None:
            direct = self._direct_analyzer
            if direct._mode != "rollout" or direct._code != 0:
                raise ValueError("record_paths requires eval_level='rollout'")
            if direct._truncation_depth != 0:
                raise ValueError("record_paths requires truncation_depth=0")
            if not self._record_full_depth:
                raise ValueError("record_paths requires cube-aware trial moves through step 200")
            _validate_cube_limit(cube_value, max_cube_value)
            if away1 > 0 or away2 > 0:
                jacoby = beaver = False
            basis = int(cube_value if basis_cube_value is None else basis_cube_value)
            try:
                return direct.engine.record_paths(
                    board, int(cube_value), resolve_owner(cube_owner),
                    away1, away2, is_crawford, jacoby, beaver, max_cube_value,
                    basis, direct._n_trials, direct._seed, direct._threads,
                    direct._decision_ply, direct._late_ply, direct._late_threshold,
                    direct._cube_ply, direct._cube_late_ply, direct._truncation_ply,
                    progress_callback, _gammonless_mode(gammonless),
                )
            except bgbot_cpp.RolloutCancelled:
                raise RolloutCancelled() from None
        inner = self._analyzer
        if isinstance(inner, _CubefulAnalyzer):
            inner = inner._inner
        if self._eval_level != "rollout" or not isinstance(inner, _RolloutAnalyzer):
            raise ValueError("record_paths requires eval_level='rollout'")
        if inner._rollout_config["truncation_depth"] != 0:
            raise ValueError("record_paths requires truncation_depth=0")
        _validate_cube_limit(cube_value, max_cube_value)
        if away1 > 0 or away2 > 0:
            jacoby = False
            beaver = False
        owner = resolve_owner(cube_owner)
        basis = int(cube_value if basis_cube_value is None else basis_cube_value)
        inner._check_cancel()
        try:
            out = inner._rollout_strategy.record_paths(
                board, int(cube_value), owner,
                away1=away1, away2=away2, is_crawford=is_crawford,
                jacoby=jacoby, beaver=beaver, max_cube_value=max_cube_value,
                basis_cube=basis, progress=progress_callback,
            )
        except bgbot_cpp.RolloutCancelled:
            raise RolloutCancelled()
        return dict(out)

    def roll_luck(
        self,
        board: list[int],
        die1: int,
        die2: int,
        *,
        cube_value: int = 1,
        cube_owner: str = "centered",
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        is_opening_roll: bool = False,
    ) -> LuckResult | None:
        """Compute how lucky ``(die1, die2)`` was from ``board``.

        Convenience wrapper: runs the cube analysis this analyzer's eval level
        implies (with per-roll details) and computes luck from it. Callers that
        already hold a ``cube_action(incl_2ply_details=True)`` result should call
        :func:`bgsage.roll_luck` on it directly to avoid a second evaluation.

        ``is_opening_roll=True`` excludes doubles (an opening roll has 15 rolls,
        not 21). Returns ``None`` on a degenerate position. See
        :func:`bgsage.luck.roll_luck` for the meaning of the result.
        """
        cube = self.cube_action(
            board, cube_value, cube_owner,
            away1=away1, away2=away2, is_crawford=is_crawford,
            jacoby=jacoby, beaver=beaver, gammonless=gammonless, incl_2ply_details=True,
        )
        return _roll_luck(cube, die1, die2, is_opening_roll=is_opening_roll)


def create_analyzer(
    level: str = "1ply",
    weights: WeightConfig | WeightConfigPair | None = None,
    cubeful: bool = True,
    **kwargs: Any,
) -> BgBotAnalyzer:
    """Convenience factory for creating analyzers."""
    return BgBotAnalyzer(weights=weights, eval_level=level, cubeful=cubeful, **kwargs)
