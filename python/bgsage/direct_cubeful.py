# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Stage 13 and Stage 14 direct cubeful engines and 78-way outcome analytics.

Unlike traditional backgammon engines that predict 5 cubeless probabilities
[W, GW, BW, GL, BL] and bolt on a post-hoc cube-vig heuristic, Stage 13
(`DirectCubefulAnalyzer`, or `BgBotAnalyzer(weights=WeightConfig.from_model("stage13"))`)
models cubeful continuation equity directly across all evaluation levels
(1P..4P / 1ply..4ply, 1T..3T / truncated1..3, and rollout), all unlimited rules
(Jacoby, beaver, max_cube_value), and all match scores (including >25-away),
without a BearoffDB lookup table. A separate head supplies cubeless probabilities.
Stage 14 adds learned move screening and close-play evaluation in unlimited
play. The Stage 13 network still supplies the outcome distributions at 1P.

Every evaluation returns detailed cubeful game and cube-state outcome probabilities
(`CubefulOutcomes`, 78 mutually exclusive buckets) covering settled cube levels
`1, 2, 4, 8, 16, 32+`, final cube ownership (`centered`, `player`, `opponent`),
settlement mode (`pass` vs `bearoff`), and realized game multiplier (`single`,
`gammon-only`, `backgammon`).
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path
import struct
from typing import Any

import bgbot_cpp

from ._threads import _default_parallel_threads
from .types import Probabilities
from .weights import WeightConfig, WeightConfigPair

CUBE_LABELS: tuple[str, ...] = ("1", "2", "4", "8", "16", "32+")
OWNER_NAMES: tuple[str, ...] = ("centered", "player", "opponent")
_ROLLS_21: tuple[tuple[int, int, int], ...] = (
    (1, 1, 1), (1, 2, 2), (2, 2, 1), (1, 3, 2), (2, 3, 2), (3, 3, 1),
    (1, 4, 2), (2, 4, 2), (3, 4, 2), (4, 4, 1), (1, 5, 2), (2, 5, 2),
    (3, 5, 2), (4, 5, 2), (5, 5, 1), (1, 6, 2), (2, 6, 2), (3, 6, 2),
    (4, 6, 2), (5, 6, 2), (6, 6, 1),
)

LEVEL_ALIASES: dict[str, tuple[str, int, str]] = {
    "1p": ("ply", 1, "1-ply"),
    "1ply": ("ply", 1, "1-ply"),
    "2p": ("ply", 2, "2-ply"),
    "2ply": ("ply", 2, "2-ply"),
    "3p": ("ply", 3, "3-ply"),
    "3ply": ("ply", 3, "3-ply"),
    "4p": ("ply", 4, "4-ply"),
    "4ply": ("ply", 4, "4-ply"),
    "1t": ("rollout", 1, "Rollout"),
    "truncated1": ("rollout", 1, "Rollout"),
    "2t": ("rollout", 2, "Rollout"),
    "truncated2": ("rollout", 2, "Rollout"),
    "3t": ("rollout", 3, "Rollout"),
    "truncated3": ("rollout", 3, "Rollout"),
    "r": ("rollout", 0, "Rollout"),
    "rollout": ("rollout", 0, "Rollout"),
}


_PLY_LABELS: tuple[str, ...] = ("Rollout", "1-ply", "2-ply", "3-ply", "4-ply", "5-ply", "6-ply")
_OWNER_CODE_MAP: dict[str, int] = {
    "centered": 0,
    "player": 1,
    "opponent": 2,
    "CENTERED": 0,
    "PLAYER": 1,
    "OPPONENT": 2,
}


def _eval_ply_to_label(eval_ply: int) -> str:
    if eval_ply <= 0:
        return "Rollout"
    if eval_ply < len(_PLY_LABELS):
        return _PLY_LABELS[eval_ply]
    return f"{eval_ply}-ply"


def _normalize_owner_code(owner: str | Any) -> int:
    if isinstance(owner, str):
        c = _OWNER_CODE_MAP.get(owner)
        if c is not None:
            return c
        c = _OWNER_CODE_MAP.get(owner.lower())
        if c is not None:
            return c
        raise KeyError(owner)
    if owner == bgbot_cpp.CubeOwner.CENTERED:
        return 0
    if owner == bgbot_cpp.CubeOwner.PLAYER:
        return 1
    if owner == bgbot_cpp.CubeOwner.OPPONENT:
        return 2
    raise KeyError(owner)


def _normalize_owner_str(owner: str | Any) -> str:
    if isinstance(owner, str):
        low = owner.lower()
        if low in OWNER_NAMES:
            return low
        raise KeyError(owner)
    if owner == bgbot_cpp.CubeOwner.CENTERED:
        return "centered"
    if owner == bgbot_cpp.CubeOwner.PLAYER:
        return "player"
    if owner == bgbot_cpp.CubeOwner.OPPONENT:
        return "opponent"
    raise KeyError(owner)


def _validate_direct_cube_limit(cube_value: int, max_cube_value: int) -> None:
    if (
        not isinstance(max_cube_value, int)
        or isinstance(max_cube_value, bool)
        or max_cube_value < 0
        or max_cube_value == 1
        or (max_cube_value and max_cube_value & (max_cube_value - 1))
    ):
        raise ValueError("max_cube_value must be 0 or a power of two >= 2")
    if max_cube_value and cube_value > max_cube_value:
        raise ValueError("cube_value exceeds max_cube_value")


def _flip_owner_str(owner: str | Any) -> str:
    low = _normalize_owner_str(owner)
    if low == "player":
        return "opponent"
    if low == "opponent":
        return "player"
    return "centered"


@dataclass(frozen=True)
class CubeLevelBreakdown:
    """Complete game-outcome and cube-ownership decomposition at a settled cube level in {1, 2, 4, 8, 16, 32+}."""

    cube_label: str
    prob: float
    prob_at_least: float
    win: float
    loss: float
    win_pass: float
    loss_pass: float
    win_single: float
    win_gammon: float
    win_bg: float
    loss_single: float
    loss_gammon: float
    loss_bg: float
    owner_centered: float
    owner_player: float
    owner_opponent: float


@dataclass(frozen=True)
class IntuitiveCubefulAnalytics:
    """Human-intuitive decomposition of the 78 mutually exclusive cubeful game & cube-state outcomes out to 32+."""

    # Evaluated cube state
    start_cube: int
    start_owner: str

    # Overall Win / Loss (win + loss == 1.0)
    win: float
    loss: float

    # How Wins Happen (win_by_pass + single_win + gammon_only_win + bg_win == win; gammon_win = gammon_only_win + bg_win)
    win_by_pass: float
    win_at_bearoff: float
    single_win: float
    gammon_only_win: float
    gammon_win: float
    bg_win: float

    # How Losses Happen (loss_by_pass + single_loss + gammon_only_loss + bg_loss == loss; gammon_loss = gammon_only_loss + bg_loss)
    loss_by_pass: float
    loss_at_bearoff: float
    single_loss: float
    gammon_only_loss: float
    gammon_loss: float
    bg_loss: float

    # Cube Trajectory & Escalation Metrics
    settled_by_pass: float
    cube_unturned: float
    immediate_pass_1x: float
    cube_escalated: float
    expected_final_cube: float
    expected_cube_turns: float

    # Final Cube Ownership at Settlement (sum == 1.0)
    final_owner_centered: float
    final_owner_player: float
    final_owner_opponent: float

    # Exact Settled Cube Distributions across (1, 2, 4, 8, 16, 32+)
    cube_probs: tuple[float, ...]
    cube_at_least_probs: tuple[float, ...]
    relative_tier_probs: tuple[float, ...]
    by_cube: dict[str, CubeLevelBreakdown]

    # Raw 78-way mutually exclusive joint probabilities (plus backwards-compatible 14-way projection)
    probs78: tuple[float, ...]
    probs14: tuple[float, ...]

    @classmethod
    def _eager_from_cpp(cls, o: Any) -> "IntuitiveCubefulAnalytics":
        p78 = tuple(float(x) for x in o.probs78)
        p14 = tuple(float(x) for x in o.probs14)
        c_probs = tuple(float(x) for x in o.cube_probs)
        c_ge = tuple(float(x) for x in o.cube_at_least_probs)
        rel_t = tuple(float(x) for x in o.relative_tier_probs)

        w_c = tuple(float(x) for x in o.win_by_cube)
        l_c = tuple(float(x) for x in o.loss_by_cube)
        wp_c = tuple(float(x) for x in o.win_pass_by_cube)
        lp_c = tuple(float(x) for x in o.loss_pass_by_cube)
        ws_c = tuple(float(x) for x in o.win_single_by_cube)
        wg_c = tuple(float(x) for x in o.win_gammon_by_cube)
        wb_c = tuple(float(x) for x in o.win_bg_by_cube)
        ls_c = tuple(float(x) for x in o.loss_single_by_cube)
        lg_c = tuple(float(x) for x in o.loss_gammon_by_cube)
        lb_c = tuple(float(x) for x in o.loss_bg_by_cube)
        oc_c = tuple(float(x) for x in o.owner_centered_by_cube)
        op_c = tuple(float(x) for x in o.owner_player_by_cube)
        oo_c = tuple(float(x) for x in o.owner_opponent_by_cube)

        by_cube: dict[str, CubeLevelBreakdown] = {}
        for idx, lbl in enumerate(CUBE_LABELS):
            by_cube[lbl] = CubeLevelBreakdown(
                cube_label=lbl,
                prob=c_probs[idx],
                prob_at_least=c_ge[idx],
                win=w_c[idx],
                loss=l_c[idx],
                win_pass=wp_c[idx],
                loss_pass=lp_c[idx],
                win_single=ws_c[idx],
                win_gammon=wg_c[idx],
                win_bg=wb_c[idx],
                loss_single=ls_c[idx],
                loss_gammon=lg_c[idx],
                loss_bg=lb_c[idx],
                owner_centered=oc_c[idx],
                owner_player=op_c[idx],
                owner_opponent=oo_c[idx],
            )

        ow_code = int(o.start_owner)
        ow_str = OWNER_NAMES[ow_code] if 0 <= ow_code < len(OWNER_NAMES) else "centered"

        return IntuitiveCubefulAnalytics(
            start_cube=int(o.start_cube),
            start_owner=ow_str,
            win=float(o.win),
            loss=float(o.loss),
            win_by_pass=float(o.win_by_pass),
            win_at_bearoff=float(o.win_at_bearoff),
            single_win=float(o.single_win),
            gammon_only_win=float(o.gammon_only_win),
            gammon_win=float(o.gammon_win),
            bg_win=float(o.bg_win),
            loss_by_pass=float(o.loss_by_pass),
            loss_at_bearoff=float(o.loss_at_bearoff),
            single_loss=float(o.single_loss),
            gammon_only_loss=float(o.gammon_only_loss),
            gammon_loss=float(o.gammon_loss),
            bg_loss=float(o.bg_loss),
            settled_by_pass=float(o.settled_by_pass),
            cube_unturned=float(o.cube_unturned),
            immediate_pass_1x=float(p78[0] + p78[4]),
            cube_escalated=float(o.cube_escalated),
            expected_final_cube=float(o.expected_final_cube),
            expected_cube_turns=float(o.expected_cube_turns),
            final_owner_centered=float(o.final_owner_centered),
            final_owner_player=float(o.final_owner_player),
            final_owner_opponent=float(o.final_owner_opponent),
            cube_probs=c_probs,
            cube_at_least_probs=c_ge,
            relative_tier_probs=rel_t,
            by_cube=by_cube,
            probs78=p78,
            probs14=p14,
        )

    @classmethod
    def from_cpp(cls, o: Any) -> "IntuitiveCubefulAnalytics":
        return _LazyIntuitiveCubefulAnalytics(o)

    @classmethod
    def from_probs78_array(
        cls, p78_arr: Any, row_idx: int, start_cube: int, start_owner: int
    ) -> "IntuitiveCubefulAnalytics":
        return _ArrayLazyIntuitiveCubefulAnalytics(p78_arr, row_idx, start_cube, start_owner)

    def flip_perspective(self) -> "IntuitiveCubefulAnalytics":
        """Exact 78-way perspective inversion (player <-> opponent, matching C++ flip_outcomes)."""
        inp = self.probs78
        p = [0.0] * 78
        for j in range(4):
            p[j] = inp[4 + j]
            p[4 + j] = inp[j]
        for k in range(1, 6):
            b = 8 + (k - 1) * 14
            p[b + 0] = inp[b + 7]
            p[b + 7] = inp[b + 0]
            for j in range(3):
                p[b + 1 + j] = inp[b + 11 + j]
                p[b + 11 + j] = inp[b + 1 + j]
                p[b + 4 + j] = inp[b + 8 + j]
                p[b + 8 + j] = inp[b + 4 + j]

        p14 = self.probs14
        fp14 = (
            p14[7], p14[8], p14[9], p14[10], p14[11], p14[12], p14[13],
            p14[0], p14[1], p14[2], p14[3], p14[4], p14[5], p14[6],
        )
        new_by_cube: dict[str, CubeLevelBreakdown] = {}
        for lbl, b in self.by_cube.items():
            new_by_cube[lbl] = CubeLevelBreakdown(
                cube_label=lbl,
                prob=b.prob,
                prob_at_least=b.prob_at_least,
                win=b.loss,
                loss=b.win,
                win_pass=b.loss_pass,
                loss_pass=b.win_pass,
                win_single=b.loss_single,
                win_gammon=b.loss_gammon,
                win_bg=b.loss_bg,
                loss_single=b.win_single,
                loss_gammon=b.win_gammon,
                loss_bg=b.win_bg,
                owner_centered=b.owner_centered,
                owner_player=b.owner_opponent,
                owner_opponent=b.owner_player,
            )
        return IntuitiveCubefulAnalytics(
            start_cube=self.start_cube,
            start_owner=_flip_owner_str(self.start_owner),
            win=self.loss,
            loss=self.win,
            win_by_pass=self.loss_by_pass,
            win_at_bearoff=self.loss_at_bearoff,
            single_win=self.single_loss,
            gammon_only_win=self.gammon_only_loss,
            gammon_win=self.gammon_loss,
            bg_win=self.bg_loss,
            loss_by_pass=self.win_by_pass,
            loss_at_bearoff=self.win_at_bearoff,
            single_loss=self.single_win,
            gammon_only_loss=self.gammon_only_win,
            gammon_loss=self.gammon_win,
            bg_loss=self.bg_win,
            settled_by_pass=self.settled_by_pass,
            cube_unturned=self.cube_unturned,
            immediate_pass_1x=self.immediate_pass_1x,
            cube_escalated=self.cube_escalated,
            expected_final_cube=self.expected_final_cube,
            expected_cube_turns=self.expected_cube_turns,
            final_owner_centered=self.final_owner_centered,
            final_owner_player=self.final_owner_opponent,
            final_owner_opponent=self.final_owner_player,
            cube_probs=self.cube_probs,
            cube_at_least_probs=self.cube_at_least_probs,
            relative_tier_probs=self.relative_tier_probs,
            by_cube=new_by_cube,
            probs78=tuple(p),
            probs14=fp14,
        )

    def format_summary(self, *, include_cube_table: bool = True, min_cube_prob: float = 1e-4) -> str:
        """Intuitive cubeful game + cube-state (1..32+) readout replacing traditional cubeless W/G/BG."""
        c_bar = " | ".join(
            f"{lbl}: {self.cube_probs[i]*100:4.1f}%" for i, lbl in enumerate(CUBE_LABELS)
        )
        lines = [
            (
                f"Win  {self.win*100:5.1f}%  "
                f"[Pass: {self.win_by_pass*100:4.1f}% | Single: {self.single_win*100:4.1f}% | "
                f"Gammon: {self.gammon_only_win*100:4.1f}% | BG: {self.bg_win*100:3.1f}%]"
            ),
            (
                f"Loss {self.loss*100:5.1f}%  "
                f"[Pass: {self.loss_by_pass*100:4.1f}% | Single: {self.single_loss*100:4.1f}% | "
                f"Gammon: {self.gammon_only_loss*100:4.1f}% | BG: {self.bg_loss*100:3.1f}%]"
            ),
            (
                f"Cube State   "
                f"[Start: {self.start_cube} ({self.start_owner}) | E[Cube]: {self.expected_final_cube:4.2f} | "
                f"E[Turns]: {self.expected_cube_turns:4.2f} | "
                f"Final Owner Ctr/You/Opp: {self.final_owner_centered*100:4.1f}%/"
                f"{self.final_owner_player*100:4.1f}%/{self.final_owner_opponent*100:4.1f}%]"
            ),
            f"Settled Cube [{c_bar}]",
        ]
        if include_cube_table:
            lines.append(
                "  Cube |  P(=C)  P(>=C) |  Win (Pass / 1x / 2x / 3x)        |  Loss (Pass / 1x / 2x / 3x)       | Final Owner (Ctr/You/Opp)"
            )
            for lbl in CUBE_LABELS:
                b = self.by_cube[lbl]
                if b.prob < min_cube_prob and lbl != str(self.start_cube):
                    continue
                lines.append(
                    f"  {lbl:>4s} | {b.prob*100:5.1f}%  {b.prob_at_least*100:5.1f}% | "
                    f"{b.win*100:5.1f}% ({b.win_pass*100:4.1f}/{b.win_single*100:4.1f}/{b.win_gammon*100:4.1f}/{b.win_bg*100:3.1f}) | "
                    f"{b.loss*100:5.1f}% ({b.loss_pass*100:4.1f}/{b.loss_single*100:4.1f}/{b.loss_gammon*100:4.1f}/{b.loss_bg*100:3.1f}) | "
                    f"{b.owner_centered*100:4.1f}% / {b.owner_player*100:4.1f}% / {b.owner_opponent*100:4.1f}%"
                )
        return "\n".join(lines)


class _LazyIntuitiveCubefulAnalytics(IntuitiveCubefulAnalytics):
    """Zero-cost lazy proxy over C++ CubefulOutcomes that materializes all 31 IntuitiveCubefulAnalytics
    fields into __dict__ on first attribute/repr/eq access (~25x faster batch_checker_play & H2H!).
    """

    def __init__(self, cpp_outcomes: Any):
        object.__setattr__(self, "_cpp_outcomes", cpp_outcomes)
        object.__setattr__(self, "_materialized", False)

    def _materialize(self) -> None:
        if object.__getattribute__(self, "_materialized"):
            return
        real = IntuitiveCubefulAnalytics._eager_from_cpp(object.__getattribute__(self, "_cpp_outcomes"))
        for k, v in real.__dict__.items():
            object.__setattr__(self, k, v)
        object.__setattr__(self, "_materialized", True)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        self._materialize()
        return object.__getattribute__(self, name)

    def __repr__(self) -> str:
        self._materialize()
        return super().__repr__()

    def __eq__(self, other: object) -> bool:
        self._materialize()
        if isinstance(other, (_LazyIntuitiveCubefulAnalytics, _ArrayLazyIntuitiveCubefulAnalytics)):
            other._materialize()
        return super().__eq__(other)


class _ArrayLazyIntuitiveCubefulAnalytics(IntuitiveCubefulAnalytics):
    """Zero-pybind-copy lazy proxy backed by a shared `bytes` buffer (`cube_action_fast` / `checker_play_fast`)
    or shared `float32[M, 78]` NumPy array (`batch_checker_play_arrays`).
    """

    def __init__(self, p78_arr: Any, row_idx: int, start_cube: int, start_owner: int):
        object.__getattribute__(self, "__dict__")["_raw"] = (p78_arr, row_idx, start_cube, start_owner)

    def _materialize(self) -> None:
        d = object.__getattribute__(self, "__dict__")
        raw = d.pop("_raw", None)
        if raw is None:
            return
        p78_src, r_idx, sc, so = raw
        if isinstance(p78_src, (bytes, bytearray, memoryview)):
            vals78 = list(struct.unpack_from("<78f", p78_src, r_idx * 312))
        else:
            vals78 = p78_src[r_idx]
        cpp_o = bgbot_cpp.CubefulOutcomes.from_probs78(vals78, sc, so)
        real = IntuitiveCubefulAnalytics._eager_from_cpp(cpp_o)
        d.update(real.__dict__)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        self._materialize()
        return object.__getattribute__(self, name)

    def __repr__(self) -> str:
        self._materialize()
        return super().__repr__()

    def __eq__(self, other: object) -> bool:
        self._materialize()
        if isinstance(other, (_LazyIntuitiveCubefulAnalytics, _ArrayLazyIntuitiveCubefulAnalytics)):
            other._materialize()
        return super().__eq__(other)


@dataclass(frozen=True)
class DirectCubeResult:
    equity_nd: float
    equity_dt: float
    equity_dp: float
    optimal_equity: float
    should_double: bool
    should_take: bool
    is_beaver: bool
    outcomes_nd: IntuitiveCubefulAnalytics
    outcomes_dt: IntuitiveCubefulAnalytics
    outcomes_optimal: IntuitiveCubefulAnalytics
    eval_level: str
    equity_nd_se: float | None = None
    equity_dt_se: float | None = None
    details: dict | None = None
    probs: Probabilities | None = None
    cubeless_equity: float | None = None
    equity_double_gap_se: float | None = None


@dataclass(frozen=True)
class DirectCheckerMove:
    board: list[int]
    equity: float
    equity_diff: float
    outcomes: IntuitiveCubefulAnalytics
    eval_level: str = "1-ply"
    std_error: float | None = None
    probs: Probabilities | None = None
    cubeless_equity: float | None = None


@dataclass(frozen=True)
class DirectPostMoveResult:
    cubeful_equity: float
    outcomes: IntuitiveCubefulAnalytics
    eval_level: str
    cubeful_se: float | None = None
    probs: Probabilities | None = None
    cubeless_equity: float | None = None


# The engine's fast calls return their probabilities and outcomes packed. Reading
# them only when asked for keeps a 1P analysis from spending its time on Python objects.
def _read_cube_outcomes(engine: Any, pack: bytes) -> tuple[IntuitiveCubefulAnalytics, ...]:
    """No double, double and best action."""
    if pack[0] == 1:
        p78, *starts = engine.materialize_v6_cube_outcomes(pack)
    else:
        p78, starts = pack[24 : 24 + 936], struct.unpack_from("<6i", pack, 24 + 936)
    return tuple(_ArrayLazyIntuitiveCubefulAnalytics(p78, i, starts[2 * i], starts[2 * i + 1]) for i in range(3))


def _read_move_outcomes(engine: Any, pack: bytes, idx: int) -> IntuitiveCubefulAnalytics:
    if pack[0] == 1:
        p78, sc, so = engine.materialize_v6_move_outcome(pack, idx)
        return _ArrayLazyIntuitiveCubefulAnalytics(p78, 0, sc, so)
    (nm,) = struct.unpack_from("<I", pack, 4)
    p78_end = 8 + nm * 312
    sc, so = struct.unpack_from("<2i", pack, p78_end + nm * 20 + idx * 8)
    return _ArrayLazyIntuitiveCubefulAnalytics(memoryview(pack)[8:p78_end], idx, sc, so)


def _as_plain(obj: Any, cls: type) -> tuple[type, tuple[Any, ...]]:
    return cls, tuple(getattr(obj, f.name) for f in fields(cls))


class _PackedCheckerMove(DirectCheckerMove):
    @cached_property
    def probs(self) -> Probabilities | None:
        engine, pack, idx = self._src
        return None if self.cubeless_equity is None else Probabilities(*engine.unpack_v6_move_probs5(pack, idx))

    @cached_property
    def outcomes(self) -> IntuitiveCubefulAnalytics:
        return _read_move_outcomes(*self._src)

    def __reduce__(self):
        return _as_plain(self, DirectCheckerMove)


class _PackedCubeResult(DirectCubeResult):
    @cached_property
    def probs(self) -> Probabilities | None:
        return None if self.cubeless_equity is None else Probabilities(*struct.unpack_from("<5f", self._src[1], 4))

    @cached_property
    def _outcomes(self) -> tuple[IntuitiveCubefulAnalytics, ...]:
        return _read_cube_outcomes(*self._src)

    @cached_property
    def outcomes_nd(self) -> IntuitiveCubefulAnalytics:
        return self._outcomes[0]

    @cached_property
    def outcomes_dt(self) -> IntuitiveCubefulAnalytics:
        return self._outcomes[1]

    @cached_property
    def outcomes_optimal(self) -> IntuitiveCubefulAnalytics:
        return self._outcomes[2]

    def __reduce__(self):
        return _as_plain(self, DirectCubeResult)


def _packed_results(engine: Any):
    """Constructors for the engine's fast calls. The classes are frozen, so fill `__dict__`."""
    new = object.__new__

    def move(board, equity, cubeless_equity, equity_diff, eval_level, pack, idx):
        m = new(_PackedCheckerMove)
        d = m.__dict__
        d["board"] = board
        d["equity"] = equity
        d["equity_diff"] = equity_diff
        d["eval_level"] = eval_level
        d["cubeless_equity"] = cubeless_equity
        d["_src"] = (engine, pack, idx)
        return m

    def cube(cubeless_equity, equity_nd, equity_dt, equity_dp, should_double, should_take,
             optimal_equity, optimal_action, eval_level, is_beaver, pack):
        r = new(_PackedCubeResult)
        d = r.__dict__
        d["equity_nd"] = equity_nd
        d["equity_dt"] = equity_dt
        d["equity_dp"] = equity_dp
        d["optimal_equity"] = optimal_equity
        d["should_double"] = should_double
        d["should_take"] = should_take
        d["is_beaver"] = is_beaver
        d["eval_level"] = eval_level
        d["cubeless_equity"] = cubeless_equity
        d["_src"] = (engine, pack)
        return r

    return move, cube


def _moves_only(moves, board, die1, die2, eval_level):
    return moves


def resolve_direct_weights(
    race_hnfl: str | Path | None = None,
    cont_hnfl: str | Path | None = None,
    dcfn_path: str | Path | None = None,
    *,
    weights: WeightConfig | WeightConfigPair | None = None,
    model: str = "stage13",
) -> tuple[str, str, str] | tuple[str, str]:
    """Resolve native constructor arguments, including Stage 14's search weights."""
    if dcfn_path is not None and race_hnfl is None and cont_hnfl is None:
        return "", "", str(dcfn_path)
    if race_hnfl is not None and cont_hnfl is None and dcfn_path is None and str(race_hnfl).endswith(".dcfn"):
        return "", "", str(race_hnfl)
    if race_hnfl is not None or cont_hnfl is not None or dcfn_path is not None:
        if race_hnfl is None or cont_hnfl is None or dcfn_path is None:
            raise ValueError("Provide either dcfn_path alone (.dcfn v4) or all three (race_hnfl, cont_hnfl, dcfn_path)")
        return str(race_hnfl), str(cont_hnfl), str(dcfn_path)
    if weights is None:
        weights = WeightConfig.from_model(model)
    if getattr(weights, "strategy_type", None) != "direct_cubeful":
        raise ValueError(f"Expected direct_cubeful model config, got strategy_type={getattr(weights, 'strategy_type', None)!r}")
    weights.validate()
    paths = weights.weight_paths_list
    if len(paths) == 1:
        return "", "", str(paths[0])
    if len(paths) == 2:
        return str(paths[0]), str(paths[1])
    if len(paths) == 3:
        return str(paths[0]), str(paths[1]), str(paths[2])
    raise ValueError(f"Expected 1, 2 or 3 weight files for direct_cubeful, got {len(paths)}")


def _gammonless_mode(value: bool | str) -> int:
    """Native Gammonless enum. Named policies are for research comparisons."""
    if type(value) is bool:
        return int(value)
    if value == "janowski":
        return 2
    if value == "zero_price":
        return 3
    raise ValueError("gammonless must be a bool, 'janowski' or 'zero_price'")


class DirectCubefulAnalyzer:
    """Python wrapper for Stage 13 and Stage 14 across 1P-4P and 1T-3T/rollout.

    Can be constructed straight from the model registry (`DirectCubefulAnalyzer()` defaults to `"stage13"`),
    from a `WeightConfigPair` (`DirectCubefulAnalyzer(weights=WeightConfig.from_model("stage13"))`),
    or from explicit weight paths (`DirectCubefulAnalyzer(race_hnfl, cont_hnfl, dcfn_path)`).
    """

    def __init__(
        self,
        race_hnfl: str | Path | None = None,
        cont_hnfl: str | Path | None = None,
        dcfn_path: str | Path | None = None,
        *,
        weights: WeightConfig | WeightConfigPair | None = None,
        model: str = "stage13",
        eval_level: str = "1ply",
        filter_max_moves: int = 5,
        filter_threshold: float = 0.08,
        parallel_threads: int = 0,
        bifurcation_policy: int = 1,
        n_trials: int = 1296,
        truncation_depth: int = 0,
        decision_ply: int = 1,
        truncation_ply: int = -1,
        late_ply: int = -1,
        late_threshold: int = 20,
        seed: int = 42,
        cube_ply: int = -1,
        cube_late_ply: int = -1,
    ):
        """``cube_ply`` / ``cube_late_ply`` set the depth of the cube decisions made
        inside a full rollout's trials, before and after ``late_threshold``
        (-1 = the engine's default: ``cube_ply`` follows ``decision_ply``, and
        ``cube_late_ply`` follows ``cube_ply`` when that is set, else ``late_ply``).
        They apply to ``eval_level="rollout"`` only; 1T-3T use their fixed settings."""
        key = eval_level.strip().lower()
        if key not in LEVEL_ALIASES:
            raise ValueError(
                f"Unsupported eval_level={eval_level!r}; expected one of "
                f"1ply..4ply (1P..4P), truncated1..3 (1T..3T), or rollout"
            )
        paths = resolve_direct_weights(
            race_hnfl, cont_hnfl, dcfn_path, weights=weights, model=model
        )
        self._mode, self._code, self._level_label = LEVEL_ALIASES[key]
        self._filter_max_moves = int(filter_max_moves)
        self._filter_threshold = float(filter_threshold)
        self._threads = int(parallel_threads) if parallel_threads > 0 else max(1, _default_parallel_threads())
        self._n_trials = int(n_trials)
        self._truncation_depth = int(truncation_depth)
        self._decision_ply = int(decision_ply)
        self._truncation_ply = int(truncation_ply)
        self._late_ply = int(late_ply)
        self._late_threshold = int(late_threshold)
        self._cube_ply = int(cube_ply)
        self._cube_late_ply = int(cube_late_ply)
        self._seed = int(seed)
        self._engine = bgbot_cpp.DirectCubefulEngine(*paths)
        self._engine.set_bifurcation_policy(int(bifurcation_policy), 0.005)
        self._new_move, self._new_cube = _packed_results(self._engine)

    @property
    def engine(self):
        return self._engine

    @property
    def level_label(self) -> str:
        return self._level_label

    def cancel(self) -> None:
        """Stop an in-progress rollout (thread-safe). The call raises
        ``bgbot_cpp.RolloutCancelled``, and so does every later rollout until
        reset_cancel()."""
        self._engine.cancel()

    def reset_cancel(self) -> None:
        self._engine.reset_cancel()

    def set_seed(self, seed: int) -> None:
        self._seed = int(seed)

    def _rollout_overrides(self, n_trials_override: int) -> dict[str, int]:
        if self._code == 0:
            nt = n_trials_override if n_trials_override > 0 else self._n_trials
            return dict(
                n_trials_override=nt,
                truncation_depth=self._truncation_depth,
                decision_ply=self._decision_ply,
                late_ply=self._late_ply if self._late_ply > 0 else self._decision_ply,
                late_threshold=self._late_threshold,
                truncation_ply=self._truncation_ply if self._truncation_ply > 0 else self._decision_ply,
                cube_ply=self._cube_ply if self._cube_ply > 0 else -1,
                cube_late_ply=self._cube_late_ply if self._cube_late_ply > 0 else -1,
            )
        return dict(
            n_trials_override=n_trials_override,
            truncation_depth=-1,
            decision_ply=-1,
            late_ply=-1,
            late_threshold=-1,
            truncation_ply=-1,
            cube_ply=-1,
            cube_late_ply=-1,
        )

    def _compute_2ply_details(
        self,
        board: list[int],
        *,
        cube_value: int,
        cube_owner: str,
        away1: int,
        away2: int,
        is_crawford: bool,
        jacoby: bool,
        beaver: bool,
        max_cube_value: int,
        is_beaver: bool,
        gammonless: int,
    ) -> dict[str, list[dict[str, Any]]]:
        """Builds the 21-roll ND (and legal DT) per-roll cubeful equity table for roll_luck / h2h."""
        sub_ply = max(1, (self._code - 1) if self._mode == "ply" else 1)
        is_m = away1 > 0 or away2 > 0
        eff_jac = False if is_m or gammonless else jacoby
        eff_bev = False if is_m else beaver

        def branch_table(cv_b: int, ow_b: str, jac_b: bool, scale_to_root: str) -> list[dict[str, Any]]:
            inps = [
                dict(
                    board=board,
                    die1=hi,
                    die2=lo,
                    cube_value=cv_b,
                    cube_owner=ow_b,
                    away1=away1,
                    away2=away2,
                    is_crawford=is_crawford,
                    gammonless=gammonless,
                    jacoby=jac_b,
                    beaver=eff_bev,
                    max_cube_value=max_cube_value,
                )
                for lo, hi, _w in _ROLLS_21
            ]
            batch_mvs = self._engine.batch_checker_play(
                inps,
                n_plies=sub_ply,
                n_threads=self._threads,
                jacoby=jac_b,
                beaver=eff_bev,
                max_cube_value=max_cube_value,
                filter_max_moves=self._filter_max_moves,
                filter_threshold=self._filter_threshold,
            )
            opp_ow = _flip_owner_str(ow_b)
            rows: list[dict[str, Any]] = []
            for (lo, hi, _w), mvs in zip(_ROLLS_21, batch_mvs):
                if mvs:
                    best_b = list(mvs[0].board)
                    eq_b = float(mvs[0].equity)
                else:
                    opp_b = bgbot_cpp.flip_board(board)
                    opp_cd = self._engine.cube_action(
                        opp_b,
                        cube_value=cv_b,
                        cube_owner=opp_ow,
                        away1=away2,
                        away2=away1,
                        is_crawford=is_crawford,
                        gammonless=gammonless,
                        jacoby=jac_b,
                        beaver=eff_bev,
                        max_cube_value=max_cube_value,
                        n_plies=sub_ply,
                    )
                    best_b = list(board)
                    eq_b = -float(opp_cd.optimal_equity)

                if scale_to_root == "dt":
                    if not is_m:
                        eq_b *= 4.0 if is_beaver else 2.0
                    else:
                        mwc = float(bgbot_cpp.eq2mwc(eq_b, away1, away2, cv_b, is_crawford))
                        eq_b = float(bgbot_cpp.mwc2eq(mwc, away1, away2, cube_value, is_crawford))

                rows.append({
                    "die1": lo,
                    "die2": hi,
                    "board": best_b,
                    "checkers": best_b,
                    "cubeful_equity": eq_b,
                })
            return rows

        nd_rows = branch_table(cube_value, cube_owner, eff_jac, "nd")
        can_dbl = (
            cube_owner.lower() != "opponent"
            and (max_cube_value == 0 or cube_value < max_cube_value)
            and (not is_m or (not is_crawford and away1 > cube_value))
        )
        # The receiver decides before the dice are known.
        dt_cube = (4 if is_beaver else 2) * cube_value
        dt_rows = branch_table(dt_cube, "opponent", False, "dt") if can_dbl else []
        return {"nd": nd_rows, "dt": dt_rows}

    def cube_action(
        self,
        board: list[int],
        cube_value: int = 1,
        cube_owner: str | Any = "centered",
        *,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
        n_trials_override: int = 0,
        incl_2ply_details: bool = False,
        progress: Any = None,
        _checker_candidate: bool = False,
    ) -> DirectCubeResult:
        """Cube action. At rollout levels ``progress(completed, total)`` reports
        trials as they finish, and a cancel() raises ``bgbot_cpp.RolloutCancelled``."""
        if type(max_cube_value) is not int or max_cube_value:
            _validate_direct_cube_limit(cube_value, max_cube_value)
        mode = 0 if gammonless is False else _gammonless_mode(gammonless)
        if incl_2ply_details and self._mode == "ply" and self._code < 2:
            raise ValueError("incl_2ply_details requires at least 2-ply evaluation")
        is_m = away1 > 0 or away2 > 0
        eff_jac = False if is_m or gammonless else jacoby
        eff_bev = False if is_m else beaver
        nd_se: float | None = None
        dt_se: float | None = None
        gap_se: float | None = None
        if self._mode == "ply" and not incl_2ply_details:
            return self._engine.bgbot_cube_action_fast(
                board, cube_value, cube_owner, away1, away2, is_crawford,
                eff_jac, eff_bev, max_cube_value, self._code, self._threads,
                self._level_label, self._new_cube, mode,
            )
        ow_str = _normalize_owner_str(cube_owner)
        captured = {} if incl_2ply_details and self._mode == "ply" else None
        if self._mode == "ply":
            cd = self._engine.cube_action(
                board,
                cube_value=cube_value,
                cube_owner=ow_str,
                away1=away1,
                away2=away2,
                is_crawford=is_crawford,
                jacoby=eff_jac,
                beaver=eff_bev,
                max_cube_value=max_cube_value,
                n_plies=self._code,
                n_threads=self._threads,
                details=captured, gammonless=mode,
            )
        else:
            req = dict(
                gammonless=mode,
                board=board,
                cube_value=cube_value,
                cube_owner=ow_str,
                away1=away1,
                away2=away2,
                is_crawford=is_crawford,
                jacoby=eff_jac,
                beaver=eff_bev,
                max_cube_value=max_cube_value,
            )
            ro_kw = self._rollout_overrides(n_trials_override)
            if _checker_candidate and self._code == 3:
                # A separately re-evaluated move must use the same fixed
                # horizon as evaluate_checker_rollout, even if it retains
                # a deep anchor that another candidate breaks.
                ro_kw["truncation_depth"] = 7
            cd = self._engine.batch_rollout_cube(
                [req],
                level_code=self._code,
                n_threads=self._threads,
                jacoby=eff_jac,
                beaver=eff_bev,
                seed=self._seed,
                max_cube_value=max_cube_value,
                progress=progress,
                **ro_kw,
            )[0]
            nd_se = float(cd.equity_nd_se)
            dt_se = float(cd.equity_dt_se)
            gap_se = getattr(cd, "equity_double_gap_se", None)

        details = captured or (
            self._compute_2ply_details(
                board,
                cube_value=cube_value,
                cube_owner=ow_str,
                away1=away1,
                away2=away2,
                is_crawford=is_crawford,
                jacoby=eff_jac,
                beaver=eff_bev,
                max_cube_value=max_cube_value,
                is_beaver=bool(cd.is_beaver), gammonless=mode,
            )
            if incl_2ply_details
            else None
        )
        has_cl = bool(getattr(cd, "has_cubeless", False))
        return DirectCubeResult(
            equity_nd=float(cd.equity_nd),
            equity_dt=float(cd.equity_dt),
            equity_dp=float(cd.equity_dp),
            optimal_equity=float(cd.optimal_equity),
            should_double=bool(cd.should_double),
            should_take=bool(cd.should_take),
            is_beaver=bool(cd.is_beaver),
            outcomes_nd=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_nd),
            outcomes_dt=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_dt),
            outcomes_optimal=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_optimal),
            eval_level=self._level_label,
            equity_nd_se=nd_se,
            equity_dt_se=dt_se,
            equity_double_gap_se=gap_se,
            details=details,
            probs=(Probabilities.from_list(list(cd.probs)) if has_cl else None),
            cubeless_equity=(float(cd.cubeless_equity) if has_cl else None),
        )

    def choose_move(
        self, board: list[int], die1: int, die2: int,
        cube_value: int = 1, cube_owner: str | Any = "centered", *,
        jacoby: bool = True, beaver: bool = True, max_cube_value: int = 0,
        gammonless: bool | str = False,
    ) -> list[int] | None:
        """Choose an unlimited play, returning None on a forced pass.

        Stage 14 uses its fast shortlist at 1P. Use checker_play for an
        analysis of every legal play, including moves outside that shortlist.
        """
        if not 1 <= die1 <= 6 or not 1 <= die2 <= 6:
            raise ValueError("Dice must be in 1..6")
        _validate_direct_cube_limit(cube_value, max_cube_value)
        owner = _normalize_owner_str(cube_owner)
        if self._mode == "ply" and self._code == 1:
            chosen = self._engine.choose_move_1ply(
                board, die1, die2, cube_value, owner, jacoby, beaver, max_cube_value,
                _gammonless_mode(gammonless))
        else:
            moves = self.checker_play(board, die1, die2, cube_value, owner, jacoby=jacoby,
                                      beaver=beaver, max_cube_value=max_cube_value, gammonless=gammonless)
            if not moves:
                return None
            chosen = moves[0].board
        return None if list(chosen) == list(board) else list(chosen)

    def checker_play(
        self,
        board: list[int],
        die1: int,
        die2: int,
        cube_value: int = 1,
        cube_owner: str | Any = "centered",
        *,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
        n_trials_override: int = 0,
        force_boards: list[list[int]] | None = None,
        progress: Any = None,
    ) -> list[DirectCheckerMove]:
        """Checker play. At rollout levels ``progress(completed, total)`` reports
        trials as they finish (across every candidate rolled out), and a cancel()
        raises ``bgbot_cpp.RolloutCancelled``."""
        _validate_direct_cube_limit(cube_value, max_cube_value)
        mode = _gammonless_mode(gammonless)
        is_m = away1 > 0 or away2 > 0
        eff_jac = False if is_m or gammonless else jacoby
        eff_bev = False if is_m else beaver
        if self._mode == "ply":
            return self._engine.bgbot_checker_play_fast(
                board, die1, die2, cube_value, cube_owner, away1, away2, is_crawford,
                eff_jac, eff_bev, max_cube_value, self._code,
                self._filter_max_moves, self._filter_threshold, force_boards, self._threads,
                self._level_label, _moves_only, self._new_move, mode,
            )
        ow_str = _normalize_owner_str(cube_owner)
        req = dict(
            gammonless=mode,
            board=board,
            die1=die1,
            die2=die2,
            cube_value=cube_value,
            cube_owner=ow_str,
            away1=away1,
            away2=away2,
            is_crawford=is_crawford,
            jacoby=eff_jac,
            beaver=eff_bev,
            max_cube_value=max_cube_value,
        )
        ro_kw = self._rollout_overrides(n_trials_override)
        mvs = self._engine.batch_rollout_checker(
            [req],
            level_code=self._code,
            n_threads=self._threads,
            jacoby=eff_jac,
            beaver=eff_bev,
            seed=self._seed,
            max_cube_value=max_cube_value,
            filter_max_moves=self._filter_max_moves,
            filter_threshold=self._filter_threshold,
            force_boards=force_boards,
            progress=progress,
            **ro_kw,
        )[0]
        return [
            DirectCheckerMove(
                board=list(m.board),
                equity=float(m.equity),
                equity_diff=float(m.equity_diff),
                outcomes=IntuitiveCubefulAnalytics.from_cpp(m.outcomes),
                eval_level=_eval_ply_to_label(int(m.eval_ply)),
                std_error=(float(m.std_error) if int(m.eval_ply) == 0 else None),
                probs=(Probabilities.from_list(list(m.probs)) if getattr(m, "has_cubeless", False) else None),
                cubeless_equity=(float(m.cubeless_equity) if getattr(m, "has_cubeless", False) else None),
            )
            for m in mvs
        ]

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
        n_trials_override: int = 0,
        progress: Any = None,
    ) -> DirectPostMoveResult:
        """Evaluates a completed checker play (mover's perspective) including opponent's optimal cube option."""
        opp_board = list(bgbot_cpp.flip_board(board))
        opp_owner = _flip_owner_str(cube_owner)
        opp_cd = self.cube_action(
            opp_board,
            cube_value=cube_value,
            cube_owner=opp_owner,
            away1=away2,
            away2=away1,
            is_crawford=is_crawford,
            jacoby=jacoby,
            beaver=beaver,
            max_cube_value=max_cube_value,
            gammonless=gammonless,
            n_trials_override=n_trials_override,
            progress=progress,
            _checker_candidate=True,
        )
        se: float | None = None
        if self._mode == "rollout":
            se = opp_cd.equity_nd_se if not opp_cd.should_double else (opp_cd.equity_dt_se if opp_cd.should_take else 0.0)
        pm_probs: Probabilities | None = None
        pm_cl_eq: float | None = None
        if opp_cd.probs is not None:
            op = opp_cd.probs
            pm_probs = Probabilities.from_list([
                1.0 - op.win,
                op.gammon_loss,
                op.backgammon_loss,
                op.gammon_win,
                op.backgammon_win,
            ])
            pm_cl_eq = -float(opp_cd.cubeless_equity) if opp_cd.cubeless_equity is not None else pm_probs.equity
        return DirectPostMoveResult(
            cubeful_equity=-float(opp_cd.optimal_equity),
            outcomes=opp_cd.outcomes_optimal.flip_perspective(),
            eval_level=self._level_label,
            cubeful_se=se,
            probs=pm_probs,
            cubeless_equity=pm_cl_eq,
        )
