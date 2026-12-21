# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Call the engine of an installed eXtreme Gammon 2 directly, without its dialogs or files.

Windows only. See XG_DIRECT.md for setup, the supported XG build and limits.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
import math
import struct
from time import perf_counter
from typing import Iterable

from . import xg_file as xf
from .board import STARTING_BOARD, possible_moves
from .types import CheckerPlayResult, CubeActionResult, MoveAnalysis, Probabilities

_CODES = {xf.player_level_label(k): k for k in (0, 1, 2, 3, 1000, 1001, 1002)}
_CODES.update(truncated1=1000, truncated2=1001, truncated3=1002)
_OWNERS = {"centered": 0, "player": 1, "opponent": -1}


def _code(level):
    key = level.lower().replace("-", "").replace(" ", "")
    if key not in _CODES:
        raise ValueError(f"Unsupported XG level {level!r}. Choose from {list(_CODES)}")
    return _CODES[key]


def _label(code):
    if code in range(7):
        return f"{code+1}-ply"
    if code not in xf.PLAYER_LEVEL_LABELS or code < 0:
        raise ValueError(f"XG returned invalid level {code}")
    return xf.player_level_label(code)


@dataclass(frozen=True)
class Position:
    """Mover's perspective. Omit dice for a pre-roll cube decision."""
    board: list[int]
    dice: tuple[int, int] | None = None
    cube_value: int = 1
    cube_owner: str = "centered"
    away1: int = 0
    away2: int = 0
    is_crawford: bool = False
    jacoby: bool = True
    beaver: bool = True
    eval_level: str | None = None

    def _encode(self, default):
        level = _code(self.eval_level) if self.eval_level is not None else default
        b = self.board
        if (len(b) != 26 or any(type(v) is not int for v in b)
                or b[0] < 0 or b[25] < 0
                or not 1 <= b[0] - sum(min(v, 0) for v in b[1:25]) <= 15
                or not 1 <= b[25] + sum(max(v, 0) for v in b[1:25]) <= 15):
            raise ValueError("Expected a live 26-entry Sage board with positive bar counts")
        value = self.cube_value
        if (type(value) is not int or not 1 <= value <= 1024 or value & (value-1)
                or self.cube_owner not in _OWNERS or (value == 1) != (self.cube_owner == "centered")):
            raise ValueError("Use a centered 1-cube or an owned power of two up to 1024")
        if any(type(f) is not bool for f in (self.is_crawford, self.jacoby, self.beaver)):
            raise ValueError("Rule flags must be booleans")
        a, z = self.away1, self.away2
        if (type(a) is not int or type(z) is not int
                or not ((a == z == 0) or (1 <= a <= 25 and 1 <= z <= 25))):
            raise ValueError("Use 0/0 for unlimited or two away scores in 1..25")
        if self.is_crawford and (1 not in (a, z) or value != 1):
            raise ValueError("Crawford requires a 1-away player and a centered cube")
        common = (level, a or -1, z or -1, value, _OWNERS[self.cube_owner])
        jacoby = int(not a and self.jacoby)
        signed = xf.sign_bars(b)
        if self.dice is None:
            # A player whose score is covered can still offer a cube when
            # the opponent needs more points. The match benchmark grades it.
            if self.is_crawford or self.cube_owner == "opponent" or (a and value >= max(a, z)):
                raise ValueError("The player cannot offer a live double here")
            rules = jacoby | (2 if not a and self.beaver else 0)
            return 2, struct.pack("<26b2x6i2h", *signed, *common, rules, 0, 0)
        if len(self.dice) != 2 or any(type(d) is not int or not 1 <= d <= 6 for d in self.dice):
            raise ValueError("Expected two dice in 1..6")
        return 1, struct.pack("<26b2x9i", *signed, *self.dice, *common,
                              self.is_crawford, jacoby)


def _probs(ev):
    if (not all(map(math.isfinite, ev)) or abs(ev[2]+ev[3]-1) > .01
            or any(not -.25 <= p <= 1.25 for p in ev[:6])):
        raise ValueError(f"Invalid probabilities from XG {ev}")
    return Probabilities(*(min(1., max(0., v)) for v in xf.xg_eval_to_probs(ev)))


def _decode(request, data):
    kind, inputs = request
    board = xf.norm_bars(struct.unpack_from("<26b", inputs))
    if kind == 1:
        d1, d2, requested = struct.unpack_from("<3i", inputs, 28)
        n, = struct.unpack_from("<i", data, 64)
        if (len(data) != 2184 or not 1 <= n <= 32 or data[:36] != inputs[:36]
                or data[40:64] != inputs[40:64]):
            raise ValueError("Incomplete or mismatched XG checker result")
        legal = {tuple(b) for b in possible_moves(board, d1, d2)}
        moves = []
        for i in range(n):
            post = xf.norm_bars(struct.unpack_from("<26b", data, 68+i*26))
            if tuple(post) not in legal:
                raise ValueError("XG returned an illegal move")
            level, = struct.unpack_from("<h", data, 1156+i*4)
            ev = struct.unpack_from("<7f", data, 1284+i*28)
            # A filtered candidate can appear in the record without an evaluation.
            if i and not any(ev[:6]):
                continue
            probs = _probs(ev)
            diff = ev[6] - moves[0].equity if moves else 0.
            moves.append(MoveAnalysis(post, ev[6], probs.equity, probs, diff, _label(level)))
        return CheckerPlayResult(moves, board, d1, d2, _label(requested))
    if len(data) != 132 or data[:28] != inputs[:28] or data[32:56] != inputs[32:56]:
        raise ValueError("Mismatched XG cube result")
    level, = struct.unpack_from("<i", data, 28)
    flag, beaver = struct.unpack_from("<2h", data, 56)
    nd, dt, dp = struct.unpack_from("<3f", data, 88)
    if flag not in (-1, 0, 1, 2, 3) or beaver not in (0, 1) or not all(map(math.isfinite, (nd, dt, dp))):
        raise ValueError("Invalid XG cube recommendation")
    probs = _probs(struct.unpack_from("<7f", data, 60))
    double = flag in (1, 2, 3)
    take = dt <= dp
    action = ("No Double" if not double else "Double/Pass" if not take else
              "Double/Beaver" if beaver else "Double/Take")
    return CubeActionResult(probs, probs.equity, nd, dt, dp, double, take,
                            min(dt, dp) if double else nd, action, _label(level),
                            is_beaver=bool(beaver), details={"xg_flag_double": flag})


class XGAnalyzer:
    """One dedicated XG process per context. Reuse it across batches."""
    def __init__(self, eval_level="3ply", *, timeout=180, executable=None):
        from ._xg_direct_host import CAPACITY, Host

        self._level = _code(eval_level)
        self._capacity = CAPACITY
        self._host = Host(timeout, executable)

    def __enter__(self):
        self._host.__enter__()
        return self

    def __exit__(self, *exc):
        self._host.close()

    def analyze(self, positions: Iterable[Position]) -> list[CheckerPlayResult | CubeActionResult]:
        items = iter(positions)
        output = []
        while chunk := list(islice(items, self._capacity)):
            requests = [p._encode(self._level) for p in chunk]
            results = self._host.exchange(requests)
            for req, data in zip(requests, results, strict=True):
                try:
                    output.append(_decode(req, data))
                except ValueError as ex:
                    raise ValueError(f"Position {len(output)}: {ex}") from ex
        return output

    def checker_play(self, board, die1, die2, cube_value=1, cube_owner="centered", **rules):
        return self.analyze([Position(board, (die1, die2), cube_value, cube_owner, **rules)])[0]

    def cube_action(self, board, cube_value=1, cube_owner="centered", **rules):
        return self.analyze([Position(board, None, cube_value, cube_owner, **rules)])[0]


class _DirectBatch:
    """Answer the head-to-head runner's XG requests at each mover's match score."""

    reads_match_scores = True

    def __init__(self, analyzer, level, max_cube, info):
        self.analyzer = analyzer
        self.max_cube = max_cube
        self.level = _code(level)
        self.info = info
        self.rounds = 0
        self.seconds = 0.
        self.deeper = Counter()

    def analyze(self, requests):
        start = perf_counter()
        positions = []
        for item in requests:
            if item["max_cube_value"] != self.max_cube or item["cube_value"] > self.max_cube:
                raise ValueError("Inconsistent H2H cube cap")
            positions.append(Position(
                item["pre"], item.get("dice"), item["cube_value"], item["cube_owner"],
                away1=item["away1"], away2=item["away2"], is_crawford=item["is_crawford"], beaver=False))
        answers = []
        for pos, result in zip(positions, self.analyzer.analyze(positions), strict=True):
            if pos.dice:
                best = result.moves[0]
                actual = best.eval_level
                answers.append({"board": best.board})
                if actual in ("2-ply", "3-ply") and _code(actual) > self.level:
                    self.deeper[_code(actual)] += 1
            else:
                actual = result.eval_level
                answers.append({"should_double": result.should_double, "should_take": result.should_take})
            if actual != _label(self.level) and actual not in ("1-ply", "2-ply", "3-ply", "4-ply", "3ply_red"):
                if not (pos.dice and actual == "book"):
                    raise RuntimeError(f"Unexpected XG evaluation level {actual}")
            levels = self.info["checker_levels" if pos.dice else "cube_levels"]
            levels[actual] = levels.get(actual, 0) + 1
        self.rounds += 1
        self.seconds += perf_counter() - start
        self.info["decision_count"] += len(answers)
        return answers


@contextmanager
def direct_session(*, level, max_cube, match_length=0, executable=None):
    """Provide one shared XG evaluator to ``bgsage.h2h``, with no game file or UI operations."""
    if match_length > 25:
        raise ValueError("XG evaluates matches of up to 25 points")
    from ._xg_direct_host import DIGEST, DLL, EXE

    with XGAnalyzer(level, executable=executable) as analyzer:
        opening = analyzer.checker_play(STARTING_BOARD, 6, 4, beaver=False)
        if opening.moves[0].eval_level != "book":
            raise RuntimeError("XG's opening book must be enabled for H2H")
        info = dict(transport="direct", executable=str(executable or EXE), executable_sha256=DIGEST,
                    plugin_sha256=sha256(DLL.read_bytes()).hexdigest(), opening_book=True,
                    checker_levels={}, cube_levels={}, decision_count=0,
                    cube_cap_scope="simulator and Sage; no XG record field")
        yield _DirectBatch(analyzer, level, max_cube, info), info
