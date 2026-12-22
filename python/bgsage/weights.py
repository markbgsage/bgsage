# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Weight configuration for the 5-NN game plan strategy.

The PRODUCTION_MODEL constant defines which model all scripts and the analyzer
use by default.  Change it here — and only here — to promote a new model.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
# Each entry maps a short name to (hidden_sizes, weight_file_pattern).
# weight_file_pattern uses {plan} as placeholder for the plan name
# (purerace, racing, attacking, priming, anchoring).

MODELS: dict[str, dict[str, Any]] = {
    "stage13": {
        # Stage 13 (THE production model since 2026-12-12) — Single-file Hard-Routed Multi-Stem AVX-VNNI
        # INT8 Direct Cubeful Engine (22.88 MB total, zero BearoffDB at runtime):
        #   - sl_s13_cubeful.dcfn (.dcfn v6.3, flags |= 32|64|128: 14 standard Contact
        #     FP16 NNUE stems S=160 + 2 Pure-Race FP16 NNUE stems S=128 + 6 role-
        #     asymmetric Deep-BG checker stems/trunks (specs 29..34, glob144) +
        #     6 decoupled Deep-BG 1P cube stems/trunks (specs 37..42, glob144):
        #     29 frozen standard contact + 6 deep-BG checker + 2 race + 6 deep-BG
        #     cube trunks -> Context-Factored ReGLU direct cubeful readout
        #     G=32, E=16, Rh=32 + 78-way settled cube 1..32+ x owner x pass/bearoff
        #     x outcome simplex + read-only 6-class masked cubeless head, with
        #     its own race readouts from experiments/s13_race_chances).
        "hidden": (160,),
        "files": ("sl_s13_cubeful.dcfn",),
        "plans": "direct_cubeful",
    },
    "stage14": {
        # Stage 14 adds three search networks to the Stage 13 value model.
        # The additional weights apply only to unlimited play.
        "hidden": (160, 64),
        "files": ("sl_s13_cubeful.dcfn", "sl_s14_search.s14"),
        "plans": "direct_cubeful",
    },
    "stage12": {
        # Stage 12 (production 2026-12-09 to 2026-12-12, superseded by Stage 13)
        # — 2-file Dual-Stem HybridNNUE-Funnel architecture (4.96 MB
        # total vs 7.89 MB S11R3, L3-cache resident): sl_s12_purerace.hnfl
        # (S=64, B=16, 1 ResReGLU block, 6 O(1) race globals) + HNF2 dual-stem
        # sl_s12_contact_20h.hnfl:
        #   - Block 0 (standard contact heads 0..12): S=160, B=24, 2 ResReGLU
        #     blocks, 56 EXT56 tactical globals (2T-72 CRN calibrated).
        #   - Block 1 (dedicated backgame specialist heads 13..26 -> 27 total
        #     contact heads): S=160, B=64, 2 ResReGLU blocks, 112 BG112 globals
        #     (EXT88 21-roll constructive tactics + 24 O(1) Snake/Far-Prime/
        #     Backgame geometry features), 14 specialist heads covering all 10
        #     individual 2-anchor pairs (21..54) + bg_p3 + Containment + Snake
        #     (root-pinned at head 18) + Massive, with 2T-54 CRN calibration.
        # Default cube vig is branch_net (unlimited 16-unit PointTable + TLS
        # CheckerTactics and 64x32 match distilled directly onto Stage 12).
        "hidden": (64, 160),
        "files": ("sl_s12_purerace.hnfl", "sl_s12_contact_20h.hnfl"),
        "plans": "hybrid_funnel",
    },
    "stage11": {
        # S11R1 — Stage 11's first round, the back-game-aware phased layout
        # (24 NNs), superseded as the production model by S11R2 ("stage11r"):
        # Stage 9's 17 standard pair NNs carried UNCHANGED (indices 0-16) plus
        #   17 bg_deep    21/31/32  (both anchors on the 1/2/3 points)
        #   18 bg_middle  41/42/51/52 (one anchor on the 1/2 point, one higher)
        #   19 bg_double  43/53/54  (two anchors, none deeper than the 3-pt)
        #   20 bg_p3      early-containment positions the plan-pair gate rejects
        #   21 bg_containment  the escaper-centric containment rule
        #   22 bg_snake   a far-side prime trapping a straggler (root-routed)
        #   23 bg_massive the benchmark's massive family (per-node routed)
        # Routing: snake -> containment -> massive -> trio (by category) ->
        # P3 -> standard pair NN; see select_nn_idx() in neural_net.cpp. The
        # intermediate layouts this grew through (the 20-NN trio, 22-NN
        # "stage11p", 23-NN "stage11s", 24-NN "stage11m") are history in
        # CLAUDE.md; the strategy still accepts 22 or 23 paths for A/B work.
        "hidden": (100,) + (400,) * 23,   # 17 standard + 3 trio + 2 phase + snake + massive = 24
        "pattern": "sl_s9_{plan}.weights.best",   # standard NNs are Stage 9's
        "plans": "backgame_pair_phased",
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12],
        "extra_backgame": ["sl_s11_bg_deep.weights.best",
                           "sl_s11_bg_middle.weights.best",
                           "sl_s11_bg_double.weights.best",
                           "sl_s11_bg_p3.weights.best",
                           "sl_s11_bg_containment.weights.best",
                           "sl_s11_bg_snake.weights.best",
                           "sl_s11_bg_massive.weights.best"],
    },
    "stage11r": {
        # S11R2 (production until 2026-12-08, superseded by S11R3,
        # "stage11r3") — Stage 11 with its seven
        # specialists retrained on Stage-11-played targets (5,184 paths, 3-ply
        # then 2-ply, never 1-ply; the "s11v2" piles), each by its installed
        # net's own recipe. The snake net was retrained again after the snake
        # rule was widened (straggler anywhere behind the prime, 2026-12-02),
        # on rollouts S11R2 played under that rule (data/s11-bg-snake-broad-
        # rollout + s11-bg-snake-exit1-broad-rollout). Same layout and routing
        # as stage11; only the seven specialist files differ.
        "hidden": (100,) + (400,) * 23,
        "pattern": "sl_s9_{plan}.weights.best",
        "plans": "backgame_pair_phased",
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12],
        "extra_backgame": ["sl_s11r_bg_deep.weights.best",
                           "sl_s11r_bg_middle.weights.best",
                           "sl_s11r_bg_double.weights.best",
                           "sl_s11r_bg_p3.weights.best",
                           "sl_s11r_bg_containment.weights.best",
                           "sl_s11r_bg_snake.weights.best",
                           "sl_s11r_bg_massive.weights.best"],
    },
    "stage11r3": {
        # S11R3 (production 2026-12-08 to 2026-12-09, superseded by Stage 12)
        # — S11R2 with its nets that
        # were retrained on rollouts S11R2 played swapped in. Every such
        # retraining goes into this entry's overrides, not into a new model.
        # So far: net 05 (att_race), the Stage 8 net retrained per
        # ATT_RACE_RETRAIN.md, round 1 on the 100k in-filter positions,
        # round 2 adding the 40k continuation positions; att_race benchmark,
        # 1-ply ER 29.89 -> 21.80 (pre-move routing), 24.38 -> 21.46 (own
        # routing). Net 00 (purerace), the Stage 6 net (100 hidden) retrained
        # per PURERACE_RETRAIN.md on the 250k Sage-played race candidates
        # only (no GNUbg rows); purerace benchmark, 1-ply ER 12.67 -> 9.29,
        # decision loss 0.89 -> 0.82 x1000. Its default cube vig is branch_net
        # (resolve_cube_vig), as for every S11 model.
        "hidden": (100,) + (400,) * 23,
        "pattern": "sl_s9_{plan}.weights.best",
        "plans": "backgame_pair_phased",
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12],
        "overrides": {"att_race": "sl_s11r3_att_race.weights.best",
                      "purerace": "sl_s11r3_purerace.weights.best"},
        "extra_backgame": ["sl_s11r_bg_deep.weights.best",
                           "sl_s11r_bg_middle.weights.best",
                           "sl_s11r_bg_double.weights.best",
                           "sl_s11r_bg_p3.weights.best",
                           "sl_s11r_bg_containment.weights.best",
                           "sl_s11r_bg_snake.weights.best",
                           "sl_s11r_bg_massive.weights.best"],
    },
    "stage10": {
        # Gated blended backgame hybrid (21 NNs): Stage 9's full 19-NN model
        # carried UNCHANGED (indices 0-18, including sl_s9_player_bg/opponent_bg
        # at 17/18), plus two extra Paskogammon-trained backgame NNs at 19/20.
        # A detected backgame is checked against a precision gate (3+ anchors,
        # or 2 anchors with >=7 back checkers and >=200 pips); OUTSIDE the gate
        # the eval is bit-identical to Stage 9. Inside, both backgame NNs run
        # and their probs are mixed with an anchor-zone weight (0.8/0.7/0.6)
        # scaled by a pip ramp — see the BACKGAME_GATE_*/BACKGAME_BLEND_*
        # constants in neural_net.h. Keeps standard play byte-equal to Stage 9
        # outside rare deep backgames while upgrading exactly the positions the
        # Paskogammon nets are provably better at.
        "hidden": (100,) + (400,) * 20,   # 19 base + 2 extra backgame NNs = 21
        "pattern": "sl_s9_{plan}.weights.best",   # all 19 base NNs are Stage 9's
        "plans": "backgame_pair",
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12,17,18],
        # v3 = the pasko nets retrained on the S10-gated benchmark/train sets and
        # warm-restarted twice (see CLAUDE.md Stage 10). Gated-benchmark 1-ply ER:
        # 31.62 (v1 shipped nets) -> 28.97 (v3). The gate/blend logic is unchanged.
        "extra_backgame": ["sl_s10_player_bg_v3.weights.best",
                           "sl_s10_opponent_bg_v3.weights.best"],
    },
    "stage9": {
        "hidden": (100,) + (400,) * 18,  # 1 purerace + 18 contact (incl 2 backgame)
        "pattern": "sl_s9_{plan}.weights.best",
        "plans": "backgame_pair",  # uses _BACKGAME_PAIR_PLANS (19 NNs)
        # NN sharing: same as S8 for standard pairs + 2 backgame NNs
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12,17,18],
    },
    "stage8": {
        "hidden": (100,) + (400,) * 16,
        "pattern": "sl_s8_{plan}.weights.best",
        "plans": "pair",  # uses _PAIR_PLANS (17 NNs)
        # NN sharing: same as S7 — indices 11, 15, 16 share index 12.
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12],
    },
    "stage7": {
        "hidden": (100,) + (300,) * 16,
        "pattern": "sl_s7_{plan}.weights.best",
        "plans": "pair",  # uses _PAIR_PLANS (17 NNs)
        # NN sharing: indices 11 (prim_prim), 15 (anch_prim), 16 (anch_anch)
        # share the NN at index 12 (prim_anch).
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12],
    },
    "stage6": {
        "hidden": (100, 300, 300, 300, 300),
        "pattern": "sl_s6_{plan}.weights.best",
    },
    "stage5": {
        "hidden": (200, 400, 400, 400, 400),
        "pattern": "sl_s5_{plan}.weights.best",
    },
    "stage5small": {
        "hidden": (100, 200, 200, 200, 200),
        "pattern": "sl_s5s_{plan}.weights.best",
    },
    "stage4": {
        "hidden": (120, 250, 250, 250, 250),
        "pattern": "sl_s4_{plan}.weights.best",
    },
    "stage3": {
        "hidden": (120, 250, 250, 250, 250),
        "pattern": "sl_{plan}.weights.best",
    },
}

# *** THE production model — change this single line to promote a new model ***
PRODUCTION_MODEL: str = "stage13"

_PLANS = ("purerace", "racing", "attacking", "priming", "anchoring")

# 17-NN pair plan names (1 purerace + 16 ordered contact pairs)
_PAIR_PLANS = (
    "purerace",
    "race_race", "race_att", "race_prim", "race_anch",
    "att_race", "att_att", "att_prim", "att_anch",
    "prim_race", "prim_att", "prim_prim", "prim_anch",
    "anch_race", "anch_att", "anch_prim", "anch_anch",
)

# 19-NN backgame-aware pair plan names (17 standard + 2 backgame)
_BACKGAME_PAIR_PLANS = _PAIR_PLANS + ("player_bg", "opponent_bg")
# Stage 10 pip-routed hybrid: the 19 base NNs plus two extra Paskogammon-trained
# backgame NNs, used only when the backgame side's pip count is high (see the
# C++ BackgameAwarePairStrategy pip routing).
_BACKGAME_PAIR_PLANS_HYBRID = _BACKGAME_PAIR_PLANS + ("player_bg_pasko", "opponent_bg_pasko")
# Stage 11 categorized trio: the 17 standard pair NNs plus one backgame NN per
# category (deep / middle / double-anchor), shared by both sides.
_BACKGAME_PAIR_PLANS_CATEGORIZED = _PAIR_PLANS + ("bg_deep", "bg_middle", "bg_double")
# Stage 11 phased: the trio plus an early-containment NN that takes the
# containment positions Stage 9's plan-pair gate would hand to the standard
# nets. Same length as the Stage 10 hybrid — the strategy type, not the count,
# tells the C++ which layout it is.
_BACKGAME_PAIR_PLANS_PHASED = _BACKGAME_PAIR_PLANS_CATEGORIZED + ("bg_p3", "bg_containment")
# ... and with the snake NN at index 22 (23 NNs; the count tells them apart).
_BACKGAME_PAIR_PLANS_PHASED_SNAKE = _BACKGAME_PAIR_PLANS_PHASED + ("bg_snake",)
_BACKGAME_PAIR_PLANS_PHASED_MASSIVE = _BACKGAME_PAIR_PLANS_PHASED_SNAKE + ("bg_massive",)

# Bearoff database filename (stored in data/ directory)
BEAROFF_DB_FILENAME = "bearoff_1sided.db"


def _models_dir() -> str:
    """Return the absolute path to the directory containing weight files.

    Prefers the bundled-asset location (``bgsage/_assets/models/`` inside the
    installed package) when present — this is what ``pip install bgsage``
    produces. Falls back to the source-tree layout (``bgsage/models/``) for
    editable installs and in-repo execution.
    """
    pkg_dir = os.path.dirname(__file__)
    bundled = os.path.join(pkg_dir, "_assets", "models")
    if os.path.isdir(bundled):
        return bundled
    return os.path.normpath(
        os.path.join(pkg_dir, os.pardir, os.pardir, "models")
    )


def _data_dir() -> str:
    """Return the absolute path to the directory containing data files.

    Same discovery order as :func:`_models_dir`: bundled assets first, then the
    source-tree ``bgsage/data/`` directory.
    """
    pkg_dir = os.path.dirname(__file__)
    bundled = os.path.join(pkg_dir, "_assets", "data")
    if os.path.isdir(bundled):
        return bundled
    return os.path.normpath(
        os.path.join(pkg_dir, os.pardir, os.pardir, "data")
    )


def bearoff_db_path() -> str | None:
    """Return the path to the bearoff database file, or None if not found."""
    path = os.path.join(_data_dir(), BEAROFF_DB_FILENAME)
    return path if os.path.exists(path) else None


def is_direct_cubeful_model(name: str) -> bool:
    """Return True if the named model uses the probability-free direct cubeful engine."""
    return MODELS.get(name, {}).get("plans") == "direct_cubeful"


def is_pair_model(name: str) -> bool:
    """Return True if the named model uses a pair, hybrid-funnel, or direct-cubeful config."""
    return MODELS.get(name, {}).get("plans") in (
        "pair", "backgame_pair", "backgame_pair_categorized",
        "backgame_pair_phased", "hybrid_funnel", "direct_cubeful")


def is_backgame_pair_model(name: str) -> bool:
    """Return True if the named model uses the backgame-aware pair strategy
    (19, 20 or 21 NNs — the C++ BackgameAwarePairStrategy class)."""
    return MODELS.get(name, {}).get("plans") in (
        "backgame_pair", "backgame_pair_categorized", "backgame_pair_phased")


def default_weights() -> "WeightConfig | WeightConfigPair":
    """Return the production model's weight config (correct type auto-detected).

    Returns a :class:`WeightConfig` for 5-NN models and a
    :class:`WeightConfigPair` for pair models (17- or 19-NN).
    """
    if is_pair_model(PRODUCTION_MODEL):
        return WeightConfigPair.from_model(PRODUCTION_MODEL)
    return WeightConfig.from_model(PRODUCTION_MODEL)


@dataclass
class WeightConfig:
    """Paths to the 5-NN weight files and their hidden-layer sizes."""

    purerace: str
    racing: str
    attacking: str
    priming: str
    anchoring: str
    n_hidden_purerace: int = 200
    n_hidden_racing: int = 400
    n_hidden_attacking: int = 400
    n_hidden_priming: int = 400
    n_hidden_anchoring: int = 400

    #: Strategy type for unified C++ factory functions.
    strategy_type: str = "5nn"

    @property
    def weight_args(self) -> tuple:
        """10-tuple for passing to C++ factory functions."""
        return (
            self.purerace,
            self.racing,
            self.attacking,
            self.priming,
            self.anchoring,
            self.n_hidden_purerace,
            self.n_hidden_racing,
            self.n_hidden_attacking,
            self.n_hidden_priming,
            self.n_hidden_anchoring,
        )

    @property
    def hidden_sizes(self) -> tuple[int, int, int, int, int]:
        """(purerace, racing, attacking, priming, anchoring) hidden sizes."""
        return (
            self.n_hidden_purerace,
            self.n_hidden_racing,
            self.n_hidden_attacking,
            self.n_hidden_priming,
            self.n_hidden_anchoring,
        )

    @property
    def weight_paths(self) -> dict[str, str]:
        """Dict mapping plan name to weight file path."""
        return {
            "purerace": self.purerace,
            "racing": self.racing,
            "attacking": self.attacking,
            "priming": self.priming,
            "anchoring": self.anchoring,
        }

    @property
    def weight_paths_list(self) -> list[str]:
        """Weight paths as a list (for unified C++ factory)."""
        return [self.purerace, self.racing, self.attacking,
                self.priming, self.anchoring]

    @property
    def hidden_sizes_list(self) -> list[int]:
        """Hidden sizes as a list (for unified C++ factory)."""
        return list(self.hidden_sizes)

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def default(cls) -> WeightConfig:
        """Return the production model's WeightConfig.

        Uses the PRODUCTION_MODEL constant defined at the top of this module.
        """
        return cls.from_model(PRODUCTION_MODEL)

    @classmethod
    def from_model(cls, name: str) -> "WeightConfig | WeightConfigPair":
        """Build a weight config from a registered model name.

        Auto-dispatches to :class:`WeightConfigPair` for pair/backgame_pair
        models, so callers don't need to know the model type.

        Raises KeyError if the name is not in MODELS.
        """
        if name not in MODELS:
            available = ", ".join(sorted(MODELS))
            raise KeyError(
                f"Unknown model {name!r}. Available: {available}"
            )
        cfg = MODELS[name]
        if is_pair_model(name):
            return WeightConfigPair.from_model(name)
        hidden = cfg["hidden"]
        pattern = cfg["pattern"]
        models_dir = _models_dir()
        paths = {
            plan: os.path.join(models_dir, pattern.format(plan=plan))
            for plan in _PLANS
        }
        return cls(
            purerace=paths["purerace"],
            racing=paths["racing"],
            attacking=paths["attacking"],
            priming=paths["priming"],
            anchoring=paths["anchoring"],
            n_hidden_purerace=hidden[0],
            n_hidden_racing=hidden[1],
            n_hidden_attacking=hidden[2],
            n_hidden_priming=hidden[3],
            n_hidden_anchoring=hidden[4],
        )

    # ------------------------------------------------------------------
    # argparse helpers for scripts
    # ------------------------------------------------------------------

    @staticmethod
    def add_model_arg(parser: argparse.ArgumentParser) -> None:
        """Add a ``--model`` argument that defaults to the production model."""
        parser.add_argument(
            "--model",
            type=str,
            default=PRODUCTION_MODEL,
            help=(
                f"Model name from the registry (default: {PRODUCTION_MODEL}). "
                f"Available: {', '.join(sorted(MODELS))}"
            ),
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> WeightConfig:
        """Build a WeightConfig from parsed argparse args (expects ``args.model``)."""
        return cls.from_model(args.model)

    def validate(self) -> None:
        """Check that all weight files exist. Raises FileNotFoundError if not."""
        for plan, path in self.weight_paths.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"{plan} weights not found: {path}")

    def print_summary(self, label: str | None = None) -> None:
        """Print a short summary of the model configuration."""
        if label:
            print(f"=== {label} ===")
        for plan in _PLANS:
            path = self.weight_paths[plan]
            h = getattr(self, f"n_hidden_{plan}")
            print(f"  {plan:10s}: {path} ({h}h)")
        print()


@dataclass
class WeightConfigPair:
    """Paths and hidden sizes for pair strategy models (17-NN or 19-NN).

    Stores weight paths and hidden sizes as lists. For 17-NN: index 0 =
    purerace, indices 1-16 = ordered contact pairs. For 19-NN: same plus
    index 17 = player backgame, index 18 = opponent backgame.
    """

    paths: list[str]         # 17 or 19 weight file paths
    hiddens: list[int]       # 17 or 19 hidden sizes
    strategy_type: str = "pair"  # "pair" or "backgame_pair"

    @property
    def weight_args(self) -> tuple[list[str], list[int]]:
        """(weight_paths, hidden_sizes) for passing to C++ pair bindings."""
        return (self.paths, self.hiddens)

    @property
    def weight_paths_list(self) -> list[str]:
        """Weight paths as a list (for unified C++ factory)."""
        return self.paths

    @property
    def hidden_sizes_list(self) -> list[int]:
        """Hidden sizes as a list (for unified C++ factory)."""
        return self.hiddens

    @property
    def plan_names(self) -> tuple[str, ...]:
        """Tuple of plan names matching this config's length."""
        if self.strategy_type == "direct_cubeful":
            if len(self.paths) == 1:
                return ("unified_dcfn",)
            if len(self.paths) == 2:
                return ("unified_dcfn", "stage14_search")
            return ("purerace", "contact_20h", "cubeful_dcfn")[:len(self.paths)]
        if self.strategy_type == "hybrid_funnel":
            return ("purerace", "contact_20h", "pc_dovn")[:len(self.paths)]
        n = len(self.paths)
        if self.strategy_type == "backgame_pair_phased":
            if n == 24:
                return _BACKGAME_PAIR_PLANS_PHASED_MASSIVE
            return (_BACKGAME_PAIR_PLANS_PHASED_SNAKE if n == 23
                    else _BACKGAME_PAIR_PLANS_PHASED)
        if n == 21:
            return _BACKGAME_PAIR_PLANS_HYBRID
        if n == 20:
            return _BACKGAME_PAIR_PLANS_CATEGORIZED
        return _BACKGAME_PAIR_PLANS if n == 19 else _PAIR_PLANS

    @property
    def weight_paths(self) -> dict[str, str]:
        """Dict mapping pair name to weight file path."""
        return {name: path for name, path in zip(self.plan_names, self.paths)}

    @classmethod
    def from_model(cls, name: str) -> WeightConfigPair:
        """Build from a registered pair model name.

        Handles NN sharing via canonical_map: aliased indices use the
        canonical plan's weight file path.
        """
        if name not in MODELS:
            raise KeyError(f"Unknown model {name!r}")
        cfg = MODELS[name]
        plans_type = cfg.get("plans")
        if plans_type in ("hybrid_funnel", "direct_cubeful"):
            models_dir = _models_dir()
            paths = [
                fn if os.path.isabs(fn) else os.path.join(models_dir, fn)
                for fn in cfg["files"]
            ]
            return cls(paths=paths, hiddens=list(cfg["hidden"]), strategy_type=plans_type)
        if plans_type not in ("pair", "backgame_pair", "backgame_pair_categorized",
                              "backgame_pair_phased"):
            raise ValueError(f"Model {name!r} is not a pair model")
        # The pattern-formatted names: 19 for the backgame pair; 17 for the
        # plain pair AND the categorized trio (whose backgame NNs come in via
        # extra_backgame, like Stage 10's).
        plan_names = _BACKGAME_PAIR_PLANS if plans_type == "backgame_pair" else _PAIR_PLANS
        hidden = list(cfg["hidden"])
        pattern = cfg["pattern"]
        models_dir = _models_dir()
        canonical_map = cfg.get("canonical_map", list(range(len(plan_names))))
        overrides = cfg.get("overrides", {})  # plan name -> explicit weight filename
        paths = []
        for i, plan in enumerate(plan_names):
            if plan in overrides:
                paths.append(os.path.join(models_dir, overrides[plan]))
            else:
                canonical_plan = plan_names[canonical_map[i]]
                paths.append(os.path.join(models_dir, pattern.format(plan=canonical_plan)))
        # Pip-routed hybrid models append extra backgame NNs (indices 19, 20).
        for extra in cfg.get("extra_backgame", []):
            paths.append(os.path.join(models_dir, extra))
        # The categorized model is still the C++ BackgameAwarePairStrategy
        # (it branches on the path count), so it dispatches as backgame_pair;
        # the phased layout shares the hybrid's count, so it keeps its own
        # strategy type and the C++ constructor takes a flag.
        strategy_type = ("backgame_pair"
                         if plans_type == "backgame_pair_categorized"
                         else plans_type)
        return cls(paths=paths, hiddens=hidden, strategy_type=strategy_type)

    def validate(self) -> None:
        """Check that all weight files exist."""
        for name, path in zip(self.plan_names, self.paths):
            if not os.path.exists(path):
                raise FileNotFoundError(f"{name} weights not found: {path}")

    def print_summary(self, label: str | None = None) -> None:
        """Print a short summary of the model configuration."""
        if label:
            print(f"=== {label} ===")
        for name, path, h in zip(self.plan_names, self.paths, self.hiddens):
            print(f"  {name:14s}: {path} ({h}h)")
        print()
