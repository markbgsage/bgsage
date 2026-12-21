# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Run luck-adjusted head-to-head games with the Open Sage engine."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from functools import partial
from hashlib import sha256
from itertools import islice
import json
from math import fsum, isfinite, sqrt
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
from statistics import NormalDist, covariance, mean, stdev, variance
import sys
from time import perf_counter, process_time, thread_time

import bgbot_cpp

from .analyzer import BgBotAnalyzer
from .board import STARTING_BOARD, flip_board
from .gnubg import GNUBG_PLIES_BY_LEVEL, GnuBgPolicy, gnubg_version, resolve_gnubg_cli
from .simulation import GameConfig, SimulationLimitExceeded, simulate_game, simulate_match
from .weights import MODELS, PRODUCTION_MODEL, WeightConfig, is_direct_cubeful_model
from .xg_h2h import XG_LEVELS, play_xg_games


_LEVEL_ALIASES = {
    "1p": "1ply", "2p": "2ply", "3p": "3ply", "4p": "4ply",
    "1t": "truncated1", "2t": "truncated2", "3t": "truncated3",
    "r": "rollout",
}
_BOT_NAMES = ("sage", "gnubg", "xg", "puretd")
_ROLLS = {(lo, hi) for hi in range(1, 7) for lo in range(1, hi + 1)}
_OPENING_ROLLS = sorted((lo, hi) for lo, hi in _ROLLS if lo != hi)
_NORMAL_95 = NormalDist().inv_cdf(0.975)


def _level_name(level: str) -> str:
    level = level.lower()
    return _LEVEL_ALIASES.get(level, level)


def _game_config(*, match_length=0, jacoby=True, gammonless=False, beaver=False, max_cube_value=1024, max_turns=1000,
                 start_board=None, first_roll=None, start_board_perspective="on_roll", fast_selector=True,
                 start_scores=(0, 0), is_crawford=None):
    if start_board is not None and not isinstance(start_board, (list, tuple)):
        raise ValueError("start_board must contain 26 integers")
    if start_board_perspective not in ("on_roll", "off_roll"):
        raise ValueError("start_board_perspective must be on_roll or off_roll")
    if (not isinstance(start_scores, (list, tuple)) or len(start_scores) != 2
            or any(type(score) is not int or not 0 <= score < max(match_length, 1) for score in start_scores)):
        raise ValueError("start_scores must contain two integers below the match length")
    at_match_point = list(start_scores).count(match_length - 1) if match_length > 1 else 0
    if is_crawford is None:
        if at_match_point == 1:
            raise ValueError("One player starts a point from winning. Set is_crawford "
                             "(--crawford or --no-crawford) to say whether this is the Crawford game")
        is_crawford = match_length == 1
    elif is_crawford and at_match_point == 2:
        raise ValueError("Double match point can't be the Crawford game")
    config = GameConfig(jacoby=False if match_length or gammonless else jacoby,
                        gammonless=gammonless, beaver=beaver, max_cube_value=max_cube_value,
                        max_turns=max_turns, match_length=match_length, is_crawford=is_crawford,
                        score1=start_scores[0], score2=start_scores[1],
                        start_board=start_board, first_roll=first_roll, fast_selector=fast_selector)
    if config.start_board is not None and start_board_perspective == "off_roll":
        config = replace(config, start_board=tuple(flip_board(list(config.start_board))),
                         score1=config.score2, score2=config.score1)
    return config


class _LuckScorer:
    """Score chance events using the ND roll table of a fixed 2-ply analyzer."""

    def __init__(self, reference, config: GameConfig):
        self.reference = reference
        self.config = config
        self.openings = {}

    def _match_context(self, game, player):
        """Return the player's away scores for this game, or {} in unlimited play."""
        length = self.config.match_length
        if length < 2:
            return dict(away1=1, away2=1, is_crawford=self.config.is_crawford) if length else {}
        scores = game["start_scores"]
        return dict(away1=length - scores[player - 1], away2=length - scores[2 - player],
                    is_crawford=game["is_crawford"])

    @staticmethod
    def _stake(cube_value, match):
        """Edge units per unit of cube-normalized equity.

        In a match, equity is linear in match-winning chance (MWC) between losing
        (-1) and winning (+1) the cube at this score. With results at -1 and +1,
        one unit of equity is worth the difference between those two MWCs.
        """
        if not match:
            return cube_value
        won, lost = (bgbot_cpp.get_met_after(match["away1"], match["away2"], cube_value,
                                             player_wins, match["is_crawford"])
                     for player_wins in (True, False))
        return won - lost

    def _table(self, board, cube_value, cube_owner, match=None):
        match_context = dict(self._match_context({}, 1) if match is None else match)
        if self.config.gammonless:
            match_context["gammonless"] = True
        result = self.reference.cube_action(
            board, cube_value=cube_value, cube_owner=cube_owner,
            jacoby=self.config.jacoby and not self.config.match_length, beaver=self.config.beaver,
            max_cube_value=self.config.max_cube_value, incl_2ply_details=True,
            **match_context,
        )
        rows = (result.details or {}).get("nd", [])
        scores = {
            tuple(sorted((row["die1"], row["die2"]))): row["cubeful_equity"]
            for row in rows
        }
        if (len(rows) != len(_ROLLS) or scores.keys() != _ROLLS
                or not all(isfinite(value) for value in scores.values())):
            raise ValueError("Luck scoring requires a complete, finite 21-roll ND table")
        return scores

    def _opening_table(self, a_match=None, b_match=None):
        a_board = list(STARTING_BOARD)
        b_board = flip_board(a_board)
        a_scores = self._table(a_board, 1, "centered", a_match)
        b_scores = (a_scores if a_board == b_board and a_match == b_match
                    else self._table(b_board, 1, "centered", b_match))
        # Each of the 15 non-doubles can be rolled by either opener, with
        # equal probability. Convert B's branch to A's perspective first.
        values = {(1, roll): a_scores[roll] for roll in _OPENING_ROLLS}
        values.update({(2, roll): -b_scores[roll] for roll in _OPENING_ROLLS})
        baseline = fsum(values.values()) / len(values)
        stake = self._stake(1, a_match)
        return {event: stake * (value - baseline) for event, value in values.items()}

    def score_match(self, match: dict) -> list[float]:
        """Score each game. Only the first can have the configured custom start."""
        first, *later = match["games"]
        return [self.score(first), *(self.score(game, standard_opening=True) for game in later)]

    def score(self, game: dict, standard_opening: bool = False) -> float:
        matches = {player: self._match_context(game, player) for player in (1, 2)}
        turns = iter(game["turns"])
        deltas = []
        if self.config.start_board is None or standard_opening:
            key = tuple(matches[1].values())
            if key not in self.openings:
                self.openings[key] = self._opening_table(matches[1], matches[2])
            opening_turn = next(turns)
            opening_roll = tuple(sorted(opening_turn["dice"]))
            deltas.append(self.openings[key][(opening_turn["player"], opening_roll)])
        elif self.config.first_roll is not None:
            next(turns)  # The first roll is fixed by design and contributes zero luck.
        for turn in turns:
            if turn["dice"] is None:  # A cube pass occurs before the roll.
                break
            cube = turn["checker_cube_value"]
            match = matches[turn["player"]]
            scores = self._table(turn["board"], cube, turn["checker_cube_owner"], match)
            baseline = fsum(value * (1 if lo == hi else 2)
                            for (lo, hi), value in scores.items()) / 36
            roll = tuple(sorted(turn["dice"]))
            sign = 1 if turn["player"] == 1 else -1
            deltas.append(sign * self._stake(cube, match) * (scores[roll] - baseline))
        return fsum(deltas)


class _GammonlessDecisions:
    """Sage policy that decides as if gammons do (False) or don't (True) count.

    The game's own rules, settlement and luck reference are unchanged; only
    this seat's checker and cube decisions see the overridden ``gammonless``.
    """

    def __init__(self, analyzer, gammonless: bool):
        self.analyzer = analyzer
        self.gammonless = gammonless

    def _context(self, kwargs):
        kwargs = dict(kwargs)
        if self.gammonless:
            kwargs["gammonless"] = True
        else:
            kwargs.pop("gammonless", None)
        return kwargs

    def choose_move(self, board, die1, die2, **kwargs):
        return self.analyzer.choose_move(board, die1, die2, **self._context(kwargs))

    def checker_play(self, board, die1, die2, **kwargs):
        return self.analyzer.checker_play(board, die1, die2, **self._context(kwargs))

    def cube_action(self, board, **kwargs):
        return self.analyzer.cube_action(board, **self._context(kwargs))


def _roll_count(game):
    return sum(turn["dice"] is not None for turn in game["turns"])


class _GameRunner:
    def __init__(self, player_a, player_b, config, beta, bot_a="sage", bot_b="sage", gnubg_cli=None,
                 model_a=None, model_b=None, reference_model=None, gnubg_policy_factory=None,
                 gammonless_a=None, gammonless_b=None, *, xg_policy=None):
        def create_player(bot, level, model, gammonless_override=None):
            if bot == "xg":
                return xg_policy
            if bot == "gnubg":
                if gnubg_policy_factory is not None:
                    return gnubg_policy_factory(level)
                return GnuBgPolicy(level, gnubg_cli)
            if bot == "puretd":
                from .puretd import PureTDPolicy

                return PureTDPolicy(level)
            weights = None if model is None else WeightConfig.from_model(model)
            analyzer = BgBotAnalyzer(weights=weights, eval_level=level, parallel_threads=1)
            if gammonless_override is None or gammonless_override == config.gammonless:
                return analyzer
            return _GammonlessDecisions(analyzer, gammonless_override)

        self.players = (create_player(bot_a, player_a, model_a, gammonless_a),
                        create_player(bot_b, player_b, model_b, gammonless_b))
        ref_weights = None if reference_model is None else WeightConfig.from_model(reference_model)
        self.scorer = _LuckScorer(BgBotAnalyzer(weights=ref_weights, eval_level="2ply", parallel_threads=1), config)
        self.config = config
        self.beta = beta
        self.cpu_clock = thread_time if xg_policy is not None else process_time

    def play(self, seed: int, start_player: int | None = None) -> dict:
        """Play one game or match. ``start_player`` is the seat (1 for A, 2 for B) that
        takes player 1's side of the configured start: its first turn and its score."""
        started = self.cpu_clock()
        wall_start = perf_counter()
        config = self.config
        if start_player is not None:
            scores = (config.score1, config.score2)
            config = replace(config, player_on_roll=start_player,
                             score1=scores[start_player - 1], score2=scores[2 - start_player])
        full_match = config.match_length > 1
        try:
            if full_match:
                game = simulate_match(seed=seed, config=config, players=self.players)
            else:
                game = simulate_game(seed=seed, config=config, players=self.players)
        except SimulationLimitExceeded as exc:
            raise SimulationLimitExceeded(f"Seed {seed}: {exc}") from exc
        wall_played = perf_counter()
        played = self.cpu_clock()
        if full_match:
            game_lucks = self.scorer.score_match(game)
            luck = fsum(game_lucks)
        else:
            luck = self.scorer.score(game)
        scored = self.cpu_clock()
        wall_scored = perf_counter()
        first_game = game["games"][0] if full_match else game
        if full_match:
            details = {
                "start_player": first_game["start_player"], "start_scores": first_game["start_scores"],
                "winner": game["winner"], "final_scores": game["final_scores"],
                "rolls": sum(_roll_count(leg) for leg in game["games"]),
                "games": [
                    {**{key: leg[key] for key in ("seed", "start_scores", "is_crawford", "start_player", "winner",
                                                  "win_type", "termination", "cube_at_end", "points_awarded")},
                     "rolls": _roll_count(leg), "luck_points": leg_luck}
                    for leg, leg_luck in zip(game["games"], game_lucks)
                ],
            }
        else:
            details = {
                "start_player": game["start_player"],
                "winner": game["winner"], "win_type": game["win_type"],
                "termination": game["termination"], "cube_at_end": game["cube_at_end"],
                "rolls": _roll_count(game),
            }
        if config.start_board is not None:
            details["first_roll"] = first_game["turns"][0]["dice"]
        points = 1 if config.match_length else game["points"]
        raw = points if game["winner"] == 1 else -points
        return {
            "seed": seed, **details,
            "raw_points": raw, "luck_points": luck, "adjusted_points": raw - self.beta * luck,
            "play_cpu_seconds": played - started, "luck_cpu_seconds": scored - played,
            "play_elapsed_seconds": wall_played - wall_start,
            "luck_elapsed_seconds": wall_scored - wall_played,
        }


_worker: _GameRunner | None = None


def _initialize_worker(*args):
    global _worker
    _worker = _GameRunner(*args)


def _play_in_worker(seed, start_player=None):
    assert _worker is not None
    return _worker.play(seed, start_player)


def _available_cpus() -> int:
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        count = process_cpu_count()
        if count:
            return count
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _worker_count(workers: int | None, games: int, *, uses_xg: bool = False) -> int:
    if workers is None:
        workers = _available_cpus()
    elif type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer or None for automatic selection")
    if sys.platform == "win32" and not uses_xg:
        workers = min(workers, 61)  # ProcessPoolExecutor limit on Windows.
    return min(workers, games)


def _parallel_games(pool, jobs, workers, *, play=_play_in_worker):
    def submit(job):
        return pool.submit(play, *job) if isinstance(job, tuple) else pool.submit(play, job)

    remaining = enumerate(jobs)
    pending = {submit(job): index for index, job in islice(remaining, 2 * workers)}
    results = {}
    while pending:
        finished, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in finished:
            results[pending.pop(future)] = future.result()
        for index, job in islice(remaining, len(finished)):
            pending[submit(job)] = index
    return [results[index] for index in range(len(results))]


def _game_seeds(seed: int, games: int):
    # simulate_game currently accepts 31-bit seeds. Avoid collisions within a
    # run and preserve the seed prefix when rerunning at a larger game count.
    rng = Random(seed)
    used = set()
    while len(used) < games:
        game_seed = rng.getrandbits(31)
        if game_seed not in used:
            used.add(game_seed)
            yield game_seed


def _game_schedule(seed: int, games: int, *, alternate_openers: bool = False,
                   start_board_perspective: str = "on_roll"):
    first = 1 if start_board_perspective == "on_roll" else 2
    for index, game_seed in enumerate(_game_seeds(seed, games)):
        opener = first if index % 2 == 0 else 3 - first
        yield game_seed, (opener if alternate_openers else None)


def _estimate(values, groups=None):
    average = mean(values)
    sd = stdev(values)
    se = sd / sqrt(len(values))
    if groups is not None:
        strata = [[values[index] for index in group] for group in groups]
        average = mean(mean(stratum) for stratum in strata)
        se = (sqrt(fsum(variance(stratum) / len(stratum) for stratum in strata)) / 2
              if min(map(len, strata)) >= 2 else None)
    return {"mean_ppg": average, "sd_ppg": sd, "se_ppg": se,
            "ci95_ppg": (None if se is None else
                         [average - _NORMAL_95 * se, average + _NORMAL_95 * se])}


def _summarize(records, *, external_bot=False, alternate_openers=False, one_point=False, start_scores=None):
    """``one_point`` marks match results, reported as win rates too. ``start_scores`` is the
    uneven score that A and B take turns to start from without a custom board."""
    raw = [game["raw_points"] for game in records]
    luck = [game["luck_points"] for game in records]
    adjusted = [game["adjusted_points"] for game in records]
    groups = None
    if alternate_openers:
        groups = [[], []]
        for index, game in enumerate(records):
            groups[game["start_player"] - 1].append(index)
    elif start_scores is not None:
        groups = [[], []]
        for index, game in enumerate(records):
            groups[game["start_scores"] != list(start_scores)].append(index)
    raw_stats, luck_stats, adjusted_stats = (_estimate(values, groups) for values in (raw, luck, adjusted))
    raw_se, adj_se = raw_stats["se_ppg"], adjusted_stats["se_ppg"]
    have_se = raw_se is not None and adj_se is not None
    variance_ratio = (raw_se / adj_se) ** 2 if have_se and adj_se > 0 else None
    play_time = fsum(game["play_cpu_seconds"] for game in records)
    score_time = fsum(game["luck_cpu_seconds"] for game in records)
    total_cpu = play_time + score_time
    summary = {
        "raw": raw_stats, "luck": luck_stats, "adjusted": adjusted_stats,
        "raw_luck_sample_covariance": covariance(raw, luck),
        "se_reduction_ppg": raw_se - adj_se if have_se else None,
        "se_reduction_percent": 100 * (1 - adj_se / raw_se) if have_se and raw_se > 0 else None,
        "variance_ratio": variance_ratio,
        "play_cpu_seconds": play_time, "luck_cpu_seconds": score_time,
        "estimated_cpu_speedup_at_equal_se": (
            variance_ratio * play_time / total_cpu
            if not external_bot and variance_ratio is not None and total_cpu > 0 else None
        ),
    }
    if groups is not None:
        summary["opening_counts" if alternate_openers else "first_score_counts"] = {"player_a": len(groups[0]), "player_b": len(groups[1])}
    if one_point:
        rates = {}
        for label, stats in (("raw", raw_stats), ("adjusted", adjusted_stats)):
            rate = (1 + stats["mean_ppg"]) / 2
            interval = stats["ci95_ppg"]
            rates[label] = {"player_a": rate, "player_b": 1 - rate,
                            "player_a_ci95": ([(1 + limit) / 2 for limit in interval]
                                              if interval is not None else None)}
        summary["win_rates"] = rates
    if "play_elapsed_seconds" in records[0]:
        play_elapsed = fsum(game["play_elapsed_seconds"] for game in records)
        luck_elapsed = fsum(game["luck_elapsed_seconds"] for game in records)
        total_elapsed = play_elapsed + luck_elapsed
        summary.update(
            play_worker_seconds=play_elapsed, luck_worker_seconds=luck_elapsed,
            estimated_worker_time_speedup_at_equal_se=(
                variance_ratio * play_elapsed / total_elapsed
                if variance_ratio is not None and total_elapsed > 0 else None
            ),
        )
    return summary


def run_head_to_head(
    *, player_a: str = "1ply", player_b: str = "2ply", games: int = 100,
    seed: int = 42, workers: int | None = None, beta: float = 1.0, jacoby: bool = True,
    max_cube_value: int = 1024, max_turns: int = 1000, bot_a: str = "sage",
    bot_b: str = "sage", model_a: str | None = None, model_b: str | None = None,
    reference_model: str | None = None, gnubg_cli: str | None = None,
    xg_profile: str | None = None, xg_exe: str | None = None, xg_template: str | None = None,
    xg_session_factory=None, xg_direct: bool = False, gnubg_policy_factory=None,
    match_length: int = 0, gammonless: bool = False, beaver: bool = False,
    gammonless_a: bool | None = None, gammonless_b: bool | None = None,
    start_board: tuple[int, ...] | list[int] | None = None,
    first_roll: tuple[int, int] | list[int] | None = None,
    start_board_perspective: str = "on_roll",
    fast_selector: bool = True,
    start_scores: tuple[int, int] | list[int] = (0, 0), is_crawford: bool | None = None,
) -> dict:
    """Run unlimited games (0) or complete matches to ``match_length`` for player A.

    Unlimited edges are in points per game. In match play ``games`` counts
    matches, and an edge e is the average of +1 per match won and -1 per match
    lost, so A's match-winning rate is (1 + e) / 2.

    Matches can start in the middle. ``start_scores`` are the points already
    won by the player whose perspective ``start_board`` uses, then by the
    opponent. When exactly one of them needs a single point, ``is_crawford``
    says whether the first game is the Crawford game. ``start_board`` and
    ``first_roll`` apply to that first game. A takes the first score and the
    supplied side of the board in every other match, and B in the rest.

    Unlimited Sage seats use choose_move by default. Set fast_selector=False
    to play the first move from the complete checker_play ranking instead.

    ``gammonless`` sets the scoring rules (and the luck reference). By default
    each seat decides under those rules; ``gammonless_a`` / ``gammonless_b``
    override one seat's decisions only, e.g. ``gammonless=True,
    gammonless_b=False`` has B play as if gammons still counted while every
    game is scored gammonless.
    """
    if type(match_length) is not int or not 0 <= match_length <= 99:
        raise ValueError("Head-to-head match length must be 0 (unlimited) or from 1 to 99")
    if "gnubg" in (bot_a, bot_b):
        if match_length > 64:
            raise ValueError("GNUbg plays matches of up to 64 points")
        if max_cube_value < match_length:
            raise ValueError("GNUbg match play has no cube cap. Set max_cube_value to at least the match length")
    player_a, player_b = _level_name(player_a), _level_name(player_b)
    overrides = {"a": gammonless_a, "b": gammonless_b}
    for seat, value in overrides.items():
        if value is not None and type(value) is not bool:
            raise ValueError(f"gammonless_{seat} must be a bool or None")
    decides_gammonless = {seat: gammonless if value is None else value for seat, value in overrides.items()}
    for seat, bot, model in (("a", bot_a, model_a), ("b", bot_b, model_b)):
        if overrides[seat] is not None and overrides[seat] != gammonless:
            if bot != "sage":
                raise ValueError(f"gammonless_{seat} requires a Sage seat")
            if match_length:
                raise ValueError(f"gammonless_{seat} requires unlimited play")
            if overrides[seat] and not is_direct_cubeful_model(model or PRODUCTION_MODEL):
                raise ValueError(f"gammonless_{seat} requires a Stage 13 or Stage 14 player")
    if gammonless or beaver:
        if bot_a != "sage" or bot_b != "sage":
            raise ValueError("gammonless and beaver comparisons require two Sage seats")
        if gammonless and any(not is_direct_cubeful_model(m or PRODUCTION_MODEL)
                              for m in (model_a, model_b, reference_model)):
            raise ValueError("gammonless requires Stage 13 or Stage 14 players and luck reference")
    players = []
    for bot, level, model in ((bot_a, player_a, model_a), (bot_b, player_b, model_b)):
        if bot not in _BOT_NAMES:
            raise ValueError(f"Unknown bot {bot!r}. Choose Sage, GNUbg, XG or PureTD.")
        if level not in _LEVEL_ALIASES.values():
            raise ValueError("Choose an evaluation level from 1P–4P, 1T–3T, or R")
        if model is not None:
            if bot != "sage":
                raise ValueError("--model-a/--model-b requires a Sage seat")
            WeightConfig.from_model(model)
        info = {"bot": bot, "eval_level": level}
        if bot == "sage":
            info["model"] = model or PRODUCTION_MODEL
            info["checker_selection"] = "choose_move" if fast_selector and not match_length else "checker_play"
            seat = "a" if len(players) == 0 else "b"
            if decides_gammonless[seat] != gammonless:
                info["decides_gammonless"] = decides_gammonless[seat]
        if bot == "gnubg":
            if level not in GNUBG_PLIES_BY_LEVEL:
                raise ValueError("GNUbg requires an evaluation level from 1P to 4P")
            info["native_plies"] = GNUBG_PLIES_BY_LEVEL[level]
        if bot == "puretd":
            from .puretd import PURETD_PLIES_BY_LEVEL

            if level not in PURETD_PLIES_BY_LEVEL:
                raise ValueError("PureTD requires an evaluation level of 1P or 2P")
            if match_length:
                raise ValueError("PureTD head-to-head supports unlimited games only")
            info["native_plies"] = PURETD_PLIES_BY_LEVEL[level]
        if bot == "xg" and level not in XG_LEVELS:
            raise ValueError("XG requires a level from 1P to 4P or 1T to 3T")
        players.append(info)
    if reference_model is not None:
        WeightConfig.from_model(reference_model)
    uses_xg = "xg" in (bot_a, bot_b)
    if xg_direct:
        if not uses_xg or any(arg is not None for arg in (xg_session_factory, xg_profile, xg_template)):
            raise ValueError("Direct XG analysis requires an XG player and takes no profile, template or session factory")
        from .xg_direct import direct_session
        xg_session_factory, xg_exe = partial(direct_session, executable=xg_exe), None
    if xg_session_factory is not None:
        if not uses_xg or not callable(xg_session_factory):
            raise ValueError("An XG session factory requires an XG player and a callable")
        if any(arg is not None for arg in (xg_profile, xg_exe, xg_template)):
            raise ValueError("Batch Analyze options cannot be combined with an XG session factory")
    if uses_xg and {bot_a, bot_b} != {"sage", "xg"}:
        raise ValueError("XG head-to-head pairs one XG seat with Sage")
    if uses_xg and not jacoby:
        raise ValueError("XG head-to-head uses the audited Jacoby-on rules")
    if type(games) is not int or not 2 <= games <= (1 << 31):
        raise ValueError("games must be between 2 and 2**31")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not isfinite(beta):
        raise ValueError("beta must be finite")
    workers = _worker_count(workers, games, uses_xg=uses_xg)
    config = _game_config(jacoby=jacoby, gammonless=gammonless, beaver=beaver,
                          max_cube_value=max_cube_value, max_turns=max_turns,
                          match_length=match_length, start_board=start_board, first_roll=first_roll,
                          start_board_perspective=start_board_perspective, fast_selector=fast_selector,
                          start_scores=start_scores, is_crawford=is_crawford)
    alternate_openers = config.start_board is not None
    alternate_scores = not alternate_openers and config.score1 != config.score2
    external_bot = bot_a != "sage" or bot_b != "sage"
    gnubg = None
    if gnubg_policy_factory is not None:
        if "gnubg" not in (bot_a, bot_b) or not callable(gnubg_policy_factory):
            raise ValueError("A GNUbg policy factory requires a GNUbg player and a callable")
        if gnubg_cli is not None:
            raise ValueError("--gnubg-cli cannot be combined with a GNUbg policy factory")
        gnubg = dict(getattr(gnubg_policy_factory, "info", {}))
    elif "gnubg" in (bot_a, bot_b):
        gnubg_cli = resolve_gnubg_cli(gnubg_cli)
        gnubg = {"executable": gnubg_cli, "version": gnubg_version(gnubg_cli),
                 "executable_sha256": sha256(Path(gnubg_cli).read_bytes()).hexdigest()}

    started = perf_counter()
    jobs = _game_schedule(seed, games, alternate_openers=alternate_openers or alternate_scores,
                          start_board_perspective=start_board_perspective)
    args = (player_a, player_b, config, beta, bot_a, bot_b, gnubg_cli,
            model_a, model_b, reference_model, gnubg_policy_factory, gammonless_a, gammonless_b)
    xg = None
    if uses_xg:
        records, xg = play_xg_games(
            jobs, workers, lambda policy: _GameRunner(*args, xg_policy=policy), _parallel_games,
            level=player_a if bot_a == "xg" else player_b,
            profile=xg_profile, executable=xg_exe, template=xg_template, max_cube=max_cube_value,
            match_length=match_length, session_factory=xg_session_factory,
        )
    elif workers == 1:
        runner = _GameRunner(*args)
        records = [runner.play(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=_initialize_worker, initargs=args) as pool:
            records = _parallel_games(pool, jobs, workers)

    result = {
        "schema_version": 1, "model": PRODUCTION_MODEL,
        "engine_sha256": sha256(Path(bgbot_cpp.__file__).read_bytes()).hexdigest(),
        "player_a": players[0], "player_b": players[1],
        "reference": "sage_2ply_nd",
        "reference_model": reference_model or PRODUCTION_MODEL,
        "beta": beta, "seed": seed, "workers": workers,
        "rules": {"jacoby": config.jacoby, "beaver": config.beaver, "max_cube_value": max_cube_value,
                  "max_turns": max_turns},
        "game_count": games, "games": records,
        "summary": _summarize(records, external_bot=external_bot, alternate_openers=alternate_openers,
                              one_point=bool(match_length),
                              start_scores=start_scores if alternate_scores else None),
        "wall_seconds": perf_counter() - started,
    }
    if gammonless:
        result["rules"]["gammonless"] = True
    if match_length:
        result["rules"].update(match_length=match_length, start_scores=list(start_scores),
                               is_crawford=config.is_crawford)
    if alternate_scores:
        result["rules"]["start_scores_policy"] = "alternating"
    if alternate_openers:
        result["rules"].update(start_board=list(start_board),
                               start_board_perspective=start_board_perspective,
                               start_player_policy="alternating")
    if config.first_roll is not None:
        result["rules"]["first_roll"] = list(config.first_roll)
    if gnubg is not None:
        result["gnubg"] = gnubg
        result["cpu_timing_scope"] = "H2H worker processes only"
    if "puretd" in (bot_a, bot_b):
        from .puretd import puretd_info

        result["puretd"] = puretd_info()
        result["cpu_timing_scope"] = "H2H worker processes only"
    if xg is not None:
        result["xg"] = xg
        result["cpu_timing_scope"] = "H2H game threads only"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    levels = tuple(_LEVEL_ALIASES.values())
    parser.add_argument("--a", dest="player_a", type=_level_name, choices=levels, default="1ply",
                        help="evaluation level for A, whose perspective is reported")
    parser.add_argument("--b", dest="player_b", type=_level_name, choices=levels, default="2ply",
                        help="evaluation level for B")
    parser.add_argument("--bot-a", choices=_BOT_NAMES, default="sage", help="engine for A (default: sage)")
    parser.add_argument("--bot-b", choices=_BOT_NAMES, default="sage", help="engine for B (default: sage)")
    parser.add_argument("--model-a", choices=tuple(MODELS), help="Sage model name for A (default: PRODUCTION_MODEL)")
    parser.add_argument("--model-b", choices=tuple(MODELS), help="Sage model name for B (default: PRODUCTION_MODEL)")
    parser.add_argument("--reference-model", choices=tuple(MODELS),
                        help="Sage model name for 2-ply ND luck reference (default: PRODUCTION_MODEL)")
    parser.add_argument("--gnubg-cli", help="GNU Backgammon command-line executable")
    parser.add_argument("--xg-direct", action="store_true",
                        help="call XG's engine directly instead of driving Batch Analyze (see XG_DIRECT.md)")
    parser.add_argument("--xg-profile", help="exact existing XG custom profile name")
    parser.add_argument("--xg-exe", help="path to the installed eXtreme Gammon 2 executable")
    parser.add_argument("--xg-template", help="path to a complete .xg game for Batch Analyze record templates")
    parser.add_argument("--games", type=int, default=100, help="number of unlimited games or complete matches")
    parser.add_argument("--match-length", type=int, default=0,
                        help="0 for unlimited games (default), or points to win a match")
    parser.add_argument("--start-scores", type=int, nargs=2, default=(0, 0), metavar=("PLAYER", "OPPONENT"),
                        help="points already won in the match, starting with the --start-board player")
    parser.add_argument("--crawford", dest="is_crawford", action=argparse.BooleanOptionalAction, default=None,
                        help="whether a start with one player at match point is the Crawford game")
    parser.add_argument("--start-board", type=json.loads, metavar="JSON",
                        help="26 integers in the supplied player's perspective, including both bars")
    parser.add_argument("--start-board-perspective", choices=("on_roll", "off_roll"), default="on_roll",
                        help="whether the supplied player rolls first (default: on_roll)")
    parser.add_argument("--first-roll", type=int, nargs=2, metavar=("DIE1", "DIE2"),
                        help="fixed dice for the custom start's first turn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int,
                        help="concurrent game streams (default: one per available CPU)")
    parser.add_argument("--fast-selector", action=argparse.BooleanOptionalAction, default=True,
                        help="use choose_move for unlimited Sage play (default on). Disable for full rankings")
    parser.add_argument("--beta", type=float, default=1.0, help="fixed multiplier on total game luck")
    parser.add_argument("--jacoby", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gammonless", action="store_true", help="Stage 13 or Stage 14 unlimited, all wins count once")
    parser.add_argument("--gammonless-a", action=argparse.BooleanOptionalAction, default=None,
                        help="A decides as if gammonless (or not), overriding the game rules for A only")
    parser.add_argument("--gammonless-b", action=argparse.BooleanOptionalAction, default=None,
                        help="B decides as if gammonless (or not), overriding the game rules for B only")
    parser.add_argument("--beaver", action="store_true", help="allow the taker to immediately redouble and retain the cube")
    parser.add_argument("--max-cube-value", type=int, default=1024)
    parser.add_argument("--max-turns", type=int, default=1000)
    args = parser.parse_args()
    try:
        result = run_head_to_head(**vars(args))
    except (ValueError, OSError, RuntimeError, SimulationLimitExceeded) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
