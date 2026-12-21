# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Seeded, recorded games and matches using the public analysis interface.

Python owns rules and records; legal moves, terminal detection and decisions use
the native engine. No app, network, account or persistence dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import random
from typing import Callable

from .board import STARTING_BOARD, can_double_match, check_game_over, flip_board, possible_moves


class SimulationCancelled(Exception):
    """A caller cancelled between decisions; no fabricated final score."""


class SimulationLimitExceeded(Exception):
    """A game reached its turn limit without a result."""


def _integer(name, value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in [{low}, {high}]')


@dataclass(frozen=True)
class GameConfig:
    """Custom start is a pre-roll board in ``player_on_roll``'s perspective.

    ``start_board=None`` uses a standard opening contest (reroll ties; no cube
    offer before the opening checker play). An explicit board uses ordinary
    dice including doubles. Cube ownership is relative to that initial mover.
    ``first_roll`` can fix the first dice of an explicit board.
    Gammonless unlimited play scores all wins as singles. Optional beavers
    keep the cube with the responder. Raccoons and resignations are excluded.
    """
    start_board: tuple[int, ...] | None = None
    player_on_roll: int = 1
    cube_value: int = 1
    cube_owner: str = 'centered'
    jacoby: bool = True
    max_cube_value: int = 1024
    max_turns: int = 1000
    match_length: int = 0
    score1: int = 0
    score2: int = 0
    is_crawford: bool = False
    first_roll: tuple[int, int] | None = None
    gammonless: bool = False
    beaver: bool = False
    fast_selector: bool = True

    def __post_init__(self):
        _integer('player_on_roll', self.player_on_roll, 1, 2)
        _integer('max_turns', self.max_turns, 1, 10000)
        _integer('match_length', self.match_length, 0, 99)
        _integer('cube_value', self.cube_value, 1, 1024)
        _integer('max_cube_value', self.max_cube_value, 2, 1024)
        for name in ('cube_value', 'max_cube_value'):
            value = getattr(self, name)
            if value & (value - 1):
                raise ValueError(f'{name} must be a power of two')
        if self.cube_value > self.max_cube_value:
            raise ValueError('cube_value exceeds max_cube_value')
        if self.cube_owner not in ('centered', 'player', 'opponent'):
            raise ValueError('invalid cube_owner')
        if type(self.jacoby) is not bool or type(self.is_crawford) is not bool:
            raise ValueError('jacoby and is_crawford must be booleans')
        if type(self.gammonless) is not bool or type(self.beaver) is not bool:
            raise ValueError('gammonless and beaver must be booleans')
        if type(self.fast_selector) is not bool:
            raise ValueError('fast_selector must be a boolean')
        if self.match_length and (self.gammonless or self.beaver):
            raise ValueError('gammonless and beavers require unlimited play')
        for name in ('score1', 'score2'):
            _integer(name, getattr(self, name), 0, max(0, self.match_length - 1))
        if self.is_crawford and (not self.match_length or
                self.match_length - 1 not in (self.score1, self.score2) or
                self.cube_value != 1 or self.cube_owner != 'centered'):
            raise ValueError('invalid Crawford context')
        if self.start_board is None:
            if self.cube_value != 1 or self.cube_owner != 'centered':
                raise ValueError('a standard opening starts with a centered cube at 1')
        else:
            board = tuple(self.start_board)
            object.__setattr__(self, 'start_board', board)
            if len(board) != 26 or any(type(p) is not int for p in board):
                raise ValueError('start_board must contain 26 integers')
            if board[0] < 0 or board[25] < 0 or (
                    board[25] + sum(max(0, p) for p in board[1:25]) > 15 or
                    board[0] + sum(max(0, -p) for p in board[1:25]) > 15):
                raise ValueError('invalid checker counts')
            if (not (board[25] + sum(max(0, p) for p in board[1:25])) or
                    not (board[0] + sum(max(0, -p) for p in board[1:25])) or
                    check_game_over(list(board))):
                raise ValueError('start_board must be nonterminal')
        if self.first_roll is not None:
            if self.start_board is None:
                raise ValueError('first_roll requires an explicit start_board')
            if (not isinstance(self.first_roll, (list, tuple)) or len(self.first_roll) != 2 or
                    any(type(die) is not int or not 1 <= die <= 6 for die in self.first_roll)):
                raise ValueError('first_roll must contain two integers between 1 and 6')
            object.__setattr__(self, 'first_roll', tuple(self.first_roll))


def _players(players):
    if players is None:
        from .analyzer import BgBotAnalyzer
        players = (BgBotAnalyzer(parallel_threads=1),) * 2
    if len(players) != 2:
        raise ValueError('players must contain two analyzer-compatible policies')
    return players


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise SimulationCancelled('simulation cancelled')


def simulate_game(*, seed: int = 42, config: GameConfig | None = None,
                  players=None, cancel: Callable[[], bool] | None = None) -> dict:
    """Return a JSON-serializable game with every cube/checker decision.

    Policies implement ``checker_play`` and ``cube_action`` like BgBotAnalyzer.
    Unlimited games prefer ``choose_move`` when available unless
    ``GameConfig(fast_selector=False)`` requests the full ranking.
    The responder policy evaluates the doubler's board: ``should_take`` is the
    opponent's response, as in the public cube API. Returned moves are checked
    against native legal moves. In a match, policies are asked about the cube only
    when doubling can matter at the score. Same seed/policies/engine build reproduce dice
    and decisions. Cancellation is checked before each engine call.
    """
    _integer('seed', seed, 0, 2147483647)
    cfg = config or GameConfig()
    players = _players(players)
    rng = random.Random(seed)
    board = list(cfg.start_board or STARTING_BOARD)
    active = cfg.player_on_roll
    owner, cube = cfg.cube_owner, cfg.cube_value
    jacoby = cfg.jacoby and not cfg.match_length and not cfg.gammonless
    opening = cfg.start_board is None
    opening_dice = cfg.first_roll
    if opening:
        while True:
            _check_cancel(cancel)
            d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
            if d1 != d2:
                break
        active = 1 if d1 > d2 else 2
        if active == 2:
            board = flip_board(board)
        opening_dice = [d1, d2] if active == 1 else [d2, d1]
    turns = []
    start_board = list(board)
    def finish(winner, multiplier, reason):
        if cfg.gammonless or (jacoby and owner == 'centered'):
            multiplier = 1
        return {'schema_version': 1, 'seed': seed, 'winner': winner,
                'win_type': {1: 'single', 2: 'gammon', 3: 'backgammon'}[multiplier],
                'termination': reason, 'points': cube * multiplier,
                'cube_at_end': cube, 'start_board': start_board,
                'start_player': turns[0]['player'],
                'start_scores': [cfg.score1, cfg.score2],
                'match_length': cfg.match_length, 'is_crawford': cfg.is_crawford,
                'jacoby': jacoby, 'beaver': cfg.beaver, 'gammonless': cfg.gammonless,
                'max_cube_value': cfg.max_cube_value, 'turns': turns}
    for number in range(cfg.max_turns):
        _check_cancel(cancel)
        scores = (cfg.score1, cfg.score2) if active == 1 else (cfg.score2, cfg.score1)
        context = dict(cube_value=cube, cube_owner=owner,
                       away1=cfg.match_length - scores[0] if cfg.match_length else 0,
                       away2=cfg.match_length - scores[1] if cfg.match_length else 0,
                       is_crawford=cfg.is_crawford,
                       jacoby=jacoby, beaver=cfg.beaver,
                       max_cube_value=cfg.max_cube_value)
        if cfg.gammonless:
            context['gammonless'] = True
        turn = {'turn': number, 'player': active, 'board': list(board),
                **context, 'cube_action': None, 'dice': None, 'post_board': None}
        turns.append(turn)
        if (not opening and not cfg.is_crawford and owner != 'opponent' and cube < cfg.max_cube_value and
                (not cfg.match_length or
                 can_double_match(context['away1'], context['away2'], cube, owner))):
            offer = players[active - 1].cube_action(list(board), **context)
            turn['cube_action'] = 'no_double'
            if offer.should_double:
                _check_cancel(cancel)
                response = players[2 - active].cube_action(list(board), **context)
                if not response.should_take:
                    turn['cube_action'] = 'double/pass'
                    return finish(active, 1, 'pass')
                beaver = cfg.beaver and cube * 4 <= cfg.max_cube_value and response.is_beaver
                turn['cube_action'] = 'double/beaver' if beaver else 'double/take'
                cube *= 4 if beaver else 2
                owner = 'opponent'  # taker owns it; doubler is still on roll
                context.update(cube_value=cube, cube_owner=owner)
        dice = opening_dice if number == 0 and opening_dice is not None else [rng.randint(1, 6), rng.randint(1, 6)]
        opening = False
        _check_cancel(cancel)
        legal = possible_moves(board, *dice)
        player = players[active - 1]
        choose = getattr(player, 'choose_move', None) if cfg.fast_selector and not cfg.match_length else None
        if choose is not None:
            chosen = choose(list(board), *dice, cube_value=cube, cube_owner=owner,
                            jacoby=jacoby, beaver=cfg.beaver, max_cube_value=cfg.max_cube_value,
                            gammonless=cfg.gammonless)
            # The selector returns None on a dance. Native legality still applies.
            post = list(board if chosen is None else chosen)
        else:
            result = player.checker_play(list(board), *dice, **context)
            post = list(result.moves[0].board) if result.moves else None
        if post not in legal:
            raise ValueError('policy returned an illegal checker move')
        turn.update(dice=list(dice), post_board=post,
                    checker_cube_value=cube, checker_cube_owner=owner)
        outcome = check_game_over(post)
        if outcome:
            return finish(active if outcome > 0 else 3 - active, abs(outcome), 'bearoff')
        board = flip_board(post)
        active = 3 - active
        owner = {'centered': 'centered', 'player': 'opponent', 'opponent': 'player'}[owner]
    raise SimulationLimitExceeded(f'game exceeded {cfg.max_turns} turns')


def simulate_match(*, match_length: int = 5, seed: int = 42, players=None,
                   max_turns: int = 1000, max_cube_value: int = 1024,
                   max_total_turns: int = 10000,
                   cancel: Callable[[], bool] | None = None,
                   config: GameConfig | None = None) -> dict:
    """Play a complete match, with one Crawford game then post-Crawford.

    The match starts at 0-0 unless ``config`` describes its first game. That
    sets the match length, score and Crawford state, and optionally a board,
    its first dice and the cube, and replaces ``match_length``, ``max_turns``
    and ``max_cube_value``. A first game with a player at match point that
    isn't the Crawford game is post-Crawford. Later games use standard openings.

    Game points are raw cube times win multiplier. Scores are capped at the
    target; ``points_awarded`` records the actual score increment separately.
    Games have derived seeds; each can be replayed independently.
    """
    _integer('seed', seed, 0, 2147483647)
    _integer('max_total_turns', max_total_turns, 1, 100000)
    # Validate limits before allocating/loading analyzers.
    if config is None:
        _integer('match_length', match_length, 1, 99)
        config = GameConfig(match_length=match_length, is_crawford=match_length == 1,
                            max_turns=max_turns, max_cube_value=max_cube_value)
    elif not config.match_length:
        raise ValueError('config must set a match_length')
    match_length = config.match_length
    players = _players(players)
    scores, games = [config.score1, config.score2], []
    crawford_done = not config.is_crawford and match_length - 1 in scores
    rng = random.Random(seed)
    turns_used = 0
    while max(scores) < match_length:
        _check_cancel(cancel)
        if turns_used >= max_total_turns:
            raise SimulationLimitExceeded('match exceeded total turn limit')
        crawford = not crawford_done and match_length - 1 in scores
        if games:
            config = replace(config, start_board=None, first_roll=None, cube_value=1, cube_owner='centered',
                             score1=scores[0], score2=scores[1], is_crawford=crawford)
        game = simulate_game(seed=rng.randrange(2147483648), players=players,
                             config=replace(config, jacoby=False,
                                            max_turns=min(config.max_turns, max_total_turns - turns_used)),
                             cancel=cancel)
        side = game['winner'] - 1
        game['points_awarded'] = min(game['points'], match_length - scores[side])
        scores[side] += game['points_awarded']
        game['end_scores'] = list(scores)
        games.append(game)
        turns_used += len(game.get('turns', []))
        crawford_done |= crawford
    return {'schema_version': 1, 'seed': seed, 'match_length': match_length,
            'winner': 1 if scores[0] == match_length else 2,
            'final_scores': scores, 'games': games}
