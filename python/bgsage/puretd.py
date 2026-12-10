# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""PureTD (github.com/alexstrehl/puretd) as a head-to-head policy.

PureTD is not bundled. Build its C API (``libpuretd_<backend>.so``) in a local
checkout and point ``PURETD_HOME`` at that checkout; ``PURETD_MODEL`` names
the net (a ``.bin`` export, or a ``.pt`` checkpoint, which needs torch to
export). PureTD's ctypes binding, ``c_api/puretd_py.py``, is loaded from the
checkout and needs only numpy.

PureTD plays with its own net, move generator and money cube logic, at its
0-ply or 1-ply. Like GNUbg its plies are numbered one lower than Sage's:
Sage 1P = PureTD 0-ply, Sage 2P = PureTD 1-ply. It plays unlimited games
only, without beavers.
"""

from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from .board import possible_moves

PURETD_PLIES_BY_LEVEL = {"1ply": 0, "2ply": 1}
DEFAULT_MODEL = "best_models/cubeful_money_512_512_256_256.pt"
_OWNERS = {"centered": 0, "player": 1, "opponent": 2}  # bgc_cube: WHITE (the mover) = 1


def resolve_puretd_home(home=None) -> Path:
    home = home or os.environ.get("PURETD_HOME")
    if not home:
        raise ValueError("Set PURETD_HOME to a PureTD checkout with its C API built")
    path = Path(home).resolve()
    if not (path / "c_api" / "puretd_py.py").is_file():
        raise ValueError(f"{path} is not a PureTD checkout (no c_api/puretd_py.py)")
    return path


def resolve_puretd_model(home: Path, model=None) -> Path:
    model = model or os.environ.get("PURETD_MODEL") or str(home / DEFAULT_MODEL)
    path = Path(model).resolve()
    if not path.is_file():
        raise ValueError(f"PureTD model not found: {path}")
    return path


def _import_binding(home: Path):
    for entry in (str(home / "c_api"), str(home)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import puretd_py
    from backgammon_engine import BoardState, WHITE

    return puretd_py, BoardState, WHITE


def puretd_info(home=None, model=None, backend="simd") -> dict:
    """What a run played against: checkout commit, model and library hashes."""
    home = resolve_puretd_home(home)
    model = resolve_puretd_model(home, model)
    library = home / "c_api" / f"libpuretd_{backend}.so"
    try:
        commit = subprocess.run(["git", "-C", str(home), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"home": str(home), "commit": commit, "model": str(model),
            "model_sha256": sha256(model.read_bytes()).hexdigest(), "backend": backend,
            "library_sha256": sha256(library.read_bytes()).hexdigest() if library.is_file() else None}


class PureTDPolicy:
    """Choose plays and cube actions with PureTD's C API, in-process."""

    def __init__(self, eval_level, home=None, model=None, *, backend="simd"):
        if eval_level not in PURETD_PLIES_BY_LEVEL:
            raise ValueError("PureTD plays at 1P (its 0-ply) or 2P (its 1-ply)")
        self.plies = PURETD_PLIES_BY_LEVEL[eval_level]
        home = resolve_puretd_home(home)
        self._ptd, self._BoardState, self._white = _import_binding(home)
        self.engine = self._ptd.Engine(str(resolve_puretd_model(home, model)), backend=backend)
        if self.engine.kind != self._ptd.KIND_CUBEFUL:
            raise ValueError(f"PureTD model {self.engine.model} is not a cubeful money net")
        # Plays PureTD chose that Sage's move generator does not list; each is
        # replaced by PureTD's best-scoring play that it does list.
        self.movegen_mismatches = 0

    def _state(self, board):
        """Sage board (player on roll positive) -> BoardState with the mover as WHITE."""
        points = list(board[1:25])
        bar = [board[25], board[0]]
        on_white = sum(p for p in points if p > 0) + bar[0]
        on_black = -sum(p for p in points if p < 0) + bar[1]
        return self._BoardState(points=points, bar=bar, off=[15 - on_white, 15 - on_black],
                                turn=self._white)

    @staticmethod
    def _board(state):
        """BoardState (WHITE = the mover) -> Sage post-move board in the mover's frame."""
        return [state.bar[1], *state.points, state.bar[0]]

    def _cube(self, cube_value, cube_owner, *, away1=0, away2=0, is_crawford=False, jacoby=True,
              beaver=False, max_cube_value=0):
        if away1 or away2 or is_crawford or beaver:
            raise ValueError("PureTD head-to-head supports unlimited games without beavers")
        return SimpleNamespace(cube_owner=_OWNERS[cube_owner], cube_value=int(cube_value),
                               jacoby=bool(jacoby))

    def checker_play(self, board, die1, die2, cube_value=1, cube_owner="centered", **rules):
        ms = self._cube(cube_value, cube_owner, **rules)
        legal = possible_moves(board, die1, die2)
        if len(legal) == 1:
            return SimpleNamespace(moves=[SimpleNamespace(board=legal[0])])
        state = self._state(board)
        index, chosen, _ = self.engine.best_move(state, (die1, die2), ms, self.plies)
        if index < 0:
            raise ValueError(f"PureTD found no legal play where Sage lists {len(legal)}")
        chosen = self._board(chosen)
        if chosen not in legal:
            self.movegen_mismatches += 1
            scores, states = self.engine.score_moves(state, (die1, die2), ms, self.plies)
            ranked = sorted(range(len(states)), key=lambda i: -scores[i])
            chosen = next((self._board(states[i]) for i in ranked if self._board(states[i]) in legal), None)
            if chosen is None:
                raise ValueError("None of PureTD's plays is legal under Sage's move generator")
        return SimpleNamespace(moves=[SimpleNamespace(board=chosen)])

    def cube_action(self, board, cube_value=1, cube_owner="centered", **rules):
        """Both halves on the doubler's board: whether to double, and PureTD's take."""
        ms = self._cube(cube_value, cube_owner, **rules)
        state = self._state(board)
        should_double, evaluation = self.engine.offer_double(state, ms, self.plies)
        should_take = self.engine.respond_to_double(state, ms, self.plies, hint=evaluation)
        return SimpleNamespace(should_double=should_double, should_take=should_take)
