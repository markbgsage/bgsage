# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""
Tests for incl_2ply_details in cube action analytics.

Verifies that the per-roll details returned by cube_action(incl_2ply_details=True)
are consistent with independent checker play and cube action evaluations at the
corresponding ply levels.

The details are captured from the same search that produces the headline
equities (cubeful_eval_recursive in cpp/src/cube_eval.cpp). At every node it
narrows big candidate sets (>16) to the top 15 by PubEval
(cube_decision_nply_unified always passes the PubEval filter), then picks the
best 1-ply cubeful equity against the node's primary cube state, breaking ties
on cubeless equity. This test mirrors that:
- Board verification: PubEval keep-15 prefilter + 1-ply cubeful checker play
  with the cube centred (the No Double state, Jacoby on)
- Equity verification: cube_action at (n-1)-ply on the resulting board

Run with:
    python -m pytest bgsage/tests/test_2ply_details.py -v
    python -m unittest bgsage.tests.test_2ply_details -v
"""

import os
import sys
import unittest

# Setup paths — tests/ lives at the bgsage repo root, so one level up is the repo.
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_dir = os.path.dirname(script_dir)  # bgsage repo root
build_dir = os.path.join(repo_dir, "build")

if sys.platform == "win32":
    cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64"
    if os.path.isdir(cuda_bin):
        os.add_dll_directory(cuda_bin)
    if os.path.isdir(build_dir):
        os.add_dll_directory(build_dir)
sys.path.insert(0, build_dir)
sys.path.insert(0, os.path.join(repo_dir, "python"))

import bgbot_cpp
from bgsage import BgBotAnalyzer
from bgsage.board import flip_board, check_game_over, is_race, possible_moves

# Test position: contact/priming position with non-trivial cube dynamics
BOARD = [0, 0, 0, 2, 3, 0, 4, -2, 2, 0, 0, 0, -4, 2, -3, 0, -1, 0, 0, -3, 2, 0, -2, 0, 0, 0]

# Per-roll equity tolerance, by analysis ply. Each per-roll value is a subtree
# of the details call's own search, and the reference is a standalone
# cube_action on that subtree's root at (n-1)-ply. The ND player rolls agree
# exactly. The search picks every move against its first cube state -- the No
# Double one -- so inside the DT branch it plays as if the cube were centred,
# while the DT reference plays with the cube on 2; on the test position that
# moves a DT roll by up to 0.020 at 3-ply and 0.018 at 4-ply (the headline
# equity_dt is the same search, so the DT average still matches it exactly).
# A plumbing bug (wrong perspective, scaling, or roll mapping) produces diffs
# of 0.1+, so these tolerances still catch real breakage.
EQUITY_TOL = {2: 0.001, 3: 0.02, 4: 0.05}
DT_EQUITY_TOL = {2: 0.001, 3: 0.03, 4: 0.05}

# The 21 dice combinations (matching C++ ALL_ROLLS order)
DICE_ROLLS = [
    (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6),
    (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
    (2, 3), (2, 4), (2, 5), (2, 6),
    (3, 4), (3, 5), (3, 6),
    (4, 5), (4, 6),
    (5, 6),
]


# PubEval prefilter constants — mirror MOVE_FILTER_THRESHOLD / MOVE_FILTER_KEEP
# in cubeful_eval_recursive (cpp/src/cube_eval.cpp).
PREFILTER_THRESHOLD = 16
PREFILTER_KEEP = 15
# pick_best_with_tiebreak (cpp/include/bgbot/cube.h)
MOVE_TIE_EPSILON = 1e-6


def _load_pubeval_weights():
    """Parse the Tesauro PubEval weights from cpp/src/pubeval.cpp (the default
    weights of the PubEval prefilter passed by cube_decision_nply_unified)."""
    import re
    src_path = os.path.join(repo_dir, "cpp", "src", "pubeval.cpp")
    with open(src_path, encoding="utf-8") as f:
        src = f.read()
    weights = {}
    for name in ("CONTACT_TESAURO", "RACE_TESAURO"):
        m = re.search(name + r"\[122\]\s*=\s*\{(.*?)\};", src, re.S)
        vals = [float(x) for x in m.group(1).split(",") if x.strip()]
        assert len(vals) == 122, f"{name}: parsed {len(vals)} weights"
        weights[name] = vals
    return weights["CONTACT_TESAURO"], weights["RACE_TESAURO"]


_PUBEVAL_CONTACT, _PUBEVAL_RACE = _load_pubeval_weights()


def _pubeval_score(board, pre_move_is_race):
    """Python port of PubEval::evaluate (cpp/src/pubeval.cpp), Tesauro weights."""
    go = check_game_over(board)
    if go != 0:
        # Terminals always survive the prefilter (scored 1e30 in C++).
        return 1e30
    x = [0.0] * 122
    for i in range(24):
        n = board[24 - i]
        if n == 0:
            continue
        if n == -1:
            x[5 * i] = 1.0
        if n == 1:
            x[5 * i + 1] = 1.0
        if n >= 2:
            x[5 * i + 2] = 1.0
        if n == 3:
            x[5 * i + 3] = 1.0
        if n >= 4:
            x[5 * i + 4] = (n - 3) / 2.0
    x[120] = board[0] / 2.0
    borne_off = 15 - sum(v for v in board[1:25] if v > 0) - board[25]
    x[121] = borne_off / 15.0
    w = _PUBEVAL_RACE if pre_move_is_race else _PUBEVAL_CONTACT
    return sum(wi * xi for wi, xi in zip(w, x))


def _post_move_probs(cand, post_move_analyzer):
    """1-ply post-move probs of `cand` (terminal boards: the game's result)."""
    go = check_game_over(cand)
    if go != 0:
        # A post-move terminal is the mover's win.
        return [1.0, float(go >= 2), float(go >= 3), 0.0, 0.0]
    return post_move_analyzer.post_move_analytics(cand).probs.to_list()


def best_move_1ply_cubeful(board, d1, d2, post_move_analyzer):
    """Pick the move the cube search picks: PubEval keep-15 prefilter for >16
    candidates, then the best 1-ply cubeful equity with the cube centred and
    Jacoby on, ties broken by cubeless equity."""
    candidates = [list(c) for c in possible_moves(board, d1, d2)]
    if not candidates:
        return board  # no moves: standing pat
    if len(candidates) > PREFILTER_THRESHOLD:
        pre_race = is_race(board)
        order = sorted(
            range(len(candidates)),
            key=lambda i: (-_pubeval_score(candidates[i], pre_race), i),
        )
        candidates = [candidates[i] for i in order[:PREFILTER_KEEP]]
    scored = []
    for cand in candidates:
        probs = _post_move_probs(cand, post_move_analyzer)
        cubeful = bgbot_cpp.post_move_cubeful_equity_1ply(
            cand, probs, cube_value=1, owner=bgbot_cpp.CubeOwner.CENTERED,
            jacoby=True, beaver=True)
        cubeless = 2 * probs[0] - 1 + probs[1] - probs[3] + probs[2] - probs[4]
        scored.append((cand, cubeful, cubeless))
    best_cubeful = max(s[1] for s in scored)
    best_board, best_cubeless = None, -1e30
    for cand, cubeful, cubeless in scored:
        if cubeful >= best_cubeful - MOVE_TIE_EPSILON and cubeless > best_cubeless:
            best_board, best_cubeless = cand, cubeless
    return best_board


class TestTwoPlyDetailsND(unittest.TestCase):
    """Verify ND section of 2-ply details against independent per-roll evaluations."""

    def _run_nd_test(self, n_plies: int):
        """Core ND test logic for a given ply level."""
        tol = EQUITY_TOL[n_plies]
        # best_move_1ply_cubeful picks with the Janowski-only
        # post_move_cubeful_equity_1ply, so the engine under test is pinned to it.
        analyzer = BgBotAnalyzer(eval_level=f"{n_plies}ply", cubeful=True, cube_vig="janowski")

        result = analyzer.cube_action(
            BOARD, cube_value=1, cube_owner="centered",
            jacoby=True, beaver=True, incl_2ply_details=True,
        )

        self.assertIsNotNone(result.details, "details should be present")
        self.assertIn("nd", result.details, "details should have 'nd' key")
        nd_rolls = result.details["nd"]
        self.assertEqual(len(nd_rolls), 21, "Should have 21 ND player rolls")

        # Verify weighted average of ND player-roll equities matches equity_nd
        weighted_sum = sum(
            pr["cubeful_equity"] * (1 if pr["die1"] == pr["die2"] else 2)
            for pr in nd_rolls
        )
        avg_equity = weighted_sum / 36.0
        self.assertAlmostEqual(
            avg_equity, result.equity_nd, places=3,
            msg=f"ND weighted average ({avg_equity:.6f}) should match equity_nd ({result.equity_nd:.6f})",
        )

        post_move_analyzer = BgBotAnalyzer(eval_level="1ply", cubeful=False)
        opp_cube_analyzer = BgBotAnalyzer(eval_level=f"{n_plies - 1}ply", cubeful=True, cube_vig="janowski")
        # The opponent-roll level is captured only at 3-ply and above (at
        # 2-ply it would sit below the 1-ply leaf).
        player_cube_analyzer = (
            BgBotAnalyzer(eval_level=f"{n_plies - 2}ply", cubeful=True, cube_vig="janowski")
            if n_plies >= 3 else None
        )

        for roll_idx, pr in enumerate(nd_rolls):
            d1, d2 = DICE_ROLLS[roll_idx]
            self.assertEqual(pr["die1"], d1)
            self.assertEqual(pr["die2"], d2)

            # --- Verify player's best move board ---
            candidates = possible_moves(BOARD, d1, d2)

            if not candidates:
                self.assertEqual(
                    list(pr["checkers"]), list(BOARD),
                    f"Roll {d1}-{d2}: no moves, board should be unchanged",
                )
            else:
                best_board = best_move_1ply_cubeful(BOARD, d1, d2, post_move_analyzer)
                self.assertEqual(
                    list(pr["checkers"]), list(best_board),
                    f"Roll {d1}-{d2}: post-move board should match 1-ply cubeful best",
                )

                game_over = check_game_over(best_board)
                if game_over != 0:
                    self.assertNotIn(
                        "opponent_rolls", pr,
                        f"Roll {d1}-{d2}: terminal should not have opponent_rolls",
                    )
                    continue

            # --- Verify player-roll equity via opponent's cube action ---
            post_move_board = list(pr["checkers"])
            opp_board = flip_board(post_move_board)

            opp_cube = opp_cube_analyzer.cube_action(
                opp_board, cube_value=1, cube_owner="centered",
                jacoby=True, beaver=True,
            )

            expected_player_eq = -opp_cube.optimal_equity
            self.assertAlmostEqual(
                pr["cubeful_equity"], expected_player_eq, delta=tol,
                msg=f"Roll {d1}-{d2}: ND player equity {pr['cubeful_equity']:.4f} "
                    f"vs expected {expected_player_eq:.4f} "
                    f"(opp optimal_action={opp_cube.optimal_action})",
            )

            if n_plies == 2:
                # No opponent-roll level at 2-ply: the field must be absent.
                self.assertNotIn(
                    "opponent_rolls", pr,
                    f"Roll {d1}-{d2}: 2-ply details should not carry opponent_rolls",
                )
                continue

            is_opp_dp = (opp_cube.should_double and not opp_cube.should_take)

            if is_opp_dp:
                self.assertTrue(
                    pr.get("opponent_dp", False) or "opponent_rolls" not in pr,
                    f"Roll {d1}-{d2}: opponent D/P but opponent_rolls present",
                )
            else:
                self.assertIn(
                    "opponent_rolls", pr,
                    f"Roll {d1}-{d2}: no D/P but opponent_rolls missing",
                )
                opp_rolls = pr["opponent_rolls"]
                self.assertEqual(len(opp_rolls), 21)

                for opp_idx, opp_r in enumerate(opp_rolls):
                    od1, od2 = DICE_ROLLS[opp_idx]
                    self.assertEqual(opp_r["die1"], od1)
                    self.assertEqual(opp_r["die2"], od2)

                    opp_candidates = possible_moves(opp_board, od1, od2)
                    if not opp_candidates:
                        expected_board = flip_board(opp_board)
                    else:
                        opp_best = best_move_1ply_cubeful(opp_board, od1, od2, post_move_analyzer)
                        expected_board = flip_board(opp_best)

                    self.assertEqual(
                        list(opp_r["checkers"]), list(expected_board),
                        f"Roll {d1}-{d2}, opp {od1}-{od2}: board mismatch",
                    )

                    player_post_opp_board = list(opp_r["checkers"])
                    opp_post = flip_board(player_post_opp_board)
                    game_over_opp = check_game_over(opp_post)
                    if game_over_opp != 0:
                        continue

                    player_cube = player_cube_analyzer.cube_action(
                        player_post_opp_board, cube_value=1, cube_owner="centered",
                        jacoby=True, beaver=True,
                    )

                    if opp_cube.should_double and opp_cube.should_take:
                        player_cube_dt = player_cube_analyzer.cube_action(
                            player_post_opp_board, cube_value=2, cube_owner="player",
                            jacoby=True, beaver=True,
                        )
                        expected_opp_eq = 2.0 * player_cube_dt.optimal_equity
                    else:
                        expected_opp_eq = player_cube.optimal_equity

                    self.assertAlmostEqual(
                        opp_r["cubeful_equity"], expected_opp_eq, delta=tol,
                        msg=f"Roll {d1}-{d2}, opp {od1}-{od2}: "
                            f"equity {opp_r['cubeful_equity']:.4f} "
                            f"vs expected {expected_opp_eq:.4f}",
                    )

    def test_2ply_nd(self):
        """Test ND 2-ply details at 2-ply (true 2-ply, no opponent rolls)."""
        self._run_nd_test(2)

    def test_3ply_nd(self):
        """Test ND 2-ply details at 3-ply."""
        self._run_nd_test(3)

    def test_4ply_nd(self):
        """Test ND 2-ply details at 4-ply."""
        self._run_nd_test(4)


class TestTwoPlyDetailsDT(unittest.TestCase):
    """Verify DT section of 2-ply details against independent per-roll evaluations."""

    def _run_dt_test(self, n_plies: int):
        """Core DT test logic for a given ply level."""
        tol = DT_EQUITY_TOL[n_plies]
        # best_move_1ply_cubeful picks with the Janowski-only
        # post_move_cubeful_equity_1ply, so the engine under test is pinned to it.
        analyzer = BgBotAnalyzer(eval_level=f"{n_plies}ply", cubeful=True, cube_vig="janowski")

        result = analyzer.cube_action(
            BOARD, cube_value=1, cube_owner="centered",
            jacoby=True, beaver=True, incl_2ply_details=True,
        )

        self.assertIsNotNone(result.details, "details should be present")
        self.assertIn("dt", result.details, "details should have 'dt' key")
        dt_rolls = result.details["dt"]
        self.assertEqual(len(dt_rolls), 21, "Should have 21 DT player rolls")

        # Verify weighted average of DT player-roll equities matches equity_dt
        weighted_sum = sum(
            pr["cubeful_equity"] * (1 if pr["die1"] == pr["die2"] else 2)
            for pr in dt_rolls
        )
        avg_equity = weighted_sum / 36.0
        self.assertAlmostEqual(
            avg_equity, result.equity_dt, places=3,
            msg=f"DT weighted average ({avg_equity:.6f}) should match equity_dt ({result.equity_dt:.6f})",
        )

        # Boards should match ND (one pick per roll, against the ND cube state)
        nd_rolls = result.details["nd"]
        for roll_idx in range(21):
            self.assertEqual(
                dt_rolls[roll_idx]["checkers"], nd_rolls[roll_idx]["checkers"],
                f"Roll {roll_idx}: DT and ND boards should be identical",
            )

        post_move_analyzer = BgBotAnalyzer(eval_level="1ply", cubeful=False)
        # For DT, opponent's cube action is at (n-1)-ply with cube=2, opponent owns
        opp_cube_analyzer = BgBotAnalyzer(eval_level=f"{n_plies - 1}ply", cubeful=True, cube_vig="janowski")

        for roll_idx, pr in enumerate(dt_rolls):
            d1, d2 = DICE_ROLLS[roll_idx]

            candidates = possible_moves(BOARD, d1, d2)
            if candidates:
                best_board = best_move_1ply_cubeful(BOARD, d1, d2, post_move_analyzer)
                game_over = check_game_over(best_board)
                if game_over != 0:
                    # Terminal: DT equity should be 2x the cubeless equity
                    nd_eq = nd_rolls[roll_idx]["cubeful_equity"]
                    # For terminal, ND equity = cubeless_equity (with Jacoby if active)
                    # DT equity should be 2x cubeless_equity (Jacoby inactive since cube turned)
                    # Just verify DT is present
                    continue

            post_move_board = list(pr["checkers"])
            opp_board = flip_board(post_move_board)

            # In DT scenario, cube is 2, opponent owns
            opp_cube = opp_cube_analyzer.cube_action(
                opp_board, cube_value=2, cube_owner="player",
                jacoby=True, beaver=True,
            )

            # Player's equity per initial cube = 2 * (-opp_optimal_equity)
            expected_player_eq = 2.0 * (-opp_cube.optimal_equity)
            self.assertAlmostEqual(
                pr["cubeful_equity"], expected_player_eq, delta=tol,
                msg=f"Roll {d1}-{d2}: DT player equity {pr['cubeful_equity']:.4f} "
                    f"vs expected {expected_player_eq:.4f}",
            )

    def test_2ply_dt(self):
        """Test DT 2-ply details at 2-ply (true 2-ply, no opponent rolls)."""
        self._run_dt_test(2)

    def test_3ply_dt(self):
        """Test DT 2-ply details at 3-ply."""
        self._run_dt_test(3)

    def test_4ply_dt(self):
        """Test DT 2-ply details at 4-ply."""
        self._run_dt_test(4)


class TestDetailsHeadlineMatchesPlain(unittest.TestCase):
    """A details call returns exactly what the plain call returns.

    Both run the same search; the details are captured from it. Regression for
    two bugs of the old separate details traversal: at 2-ply it silently
    returned 3-ply-grade headline equities, and it ignored root routing, so on
    a snake (sl_s11_bg_snake pins the tree) it reported ND +0.921 / DT +1.095
    (Double/Pass) where the plain call said ND +0.867 / DT +0.924 (Double/Take).
    """

    def _run_headline_test(self, n_plies: int):
        analyzer = BgBotAnalyzer(eval_level=f"{n_plies}ply", cubeful=True)
        plain = analyzer.cube_action(
            BOARD, cube_value=1, cube_owner="centered",
            jacoby=True, beaver=True,
        )
        detailed = analyzer.cube_action(
            BOARD, cube_value=1, cube_owner="centered",
            jacoby=True, beaver=True, incl_2ply_details=True,
        )
        for field in ("equity_nd", "equity_dt", "equity_dp", "probs",
                      "cubeless_equity", "optimal_action"):
            self.assertEqual(
                getattr(detailed, field), getattr(plain, field),
                msg=f"{n_plies}-ply {field}: details {getattr(detailed, field)} "
                    f"vs plain {getattr(plain, field)}",
            )

    def test_2ply_headline(self):
        """2-ply details headline == plain 2-ply (the original bug)."""
        self._run_headline_test(2)

    def test_3ply_headline(self):
        """3-ply details headline == plain 3-ply."""
        self._run_headline_test(3)

    def test_4ply_headline(self):
        """4-ply details headline == plain 4-ply."""
        self._run_headline_test(4)

    def test_root_routed_snake_headline(self):
        """The details call honours root routing (the snake net pins the tree)."""
        snake = flip_board([0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                            1, 0, 1, 0, 2, 3, 3, 2, 2, 1, -7, -7, 0])
        self.assertTrue(bgbot_cpp.snake_category(snake))
        for n_plies in (3, 4):
            analyzer = BgBotAnalyzer(eval_level=f"{n_plies}ply", cubeful=True)
            plain = analyzer.cube_action(snake, cube_value=1, cube_owner="centered")
            detailed = analyzer.cube_action(snake, cube_value=1, cube_owner="centered",
                                            incl_2ply_details=True)
            for field in ("equity_nd", "equity_dt", "probs", "optimal_action"):
                self.assertEqual(getattr(detailed, field), getattr(plain, field),
                                 msg=f"{n_plies}-ply {field}")

    def test_2ply_headline_dancing(self):
        """2-ply headline equality on a position with dancing rolls.

        Player on the bar against a 5-point board (only a 1 enters), so the
        no-legal-moves branch of the 2-ply details path is exercised.
        """
        dancing_board = [
            0,
            0, 0, 0, 0, -2, 5, 0, 4, 0, 0, 0, 0,
            3, 0, 0, 0, -3, 0, -2, -2, -2, -2, -2, 2,
            1,
        ]
        analyzer = BgBotAnalyzer(eval_level="2ply", cubeful=True)
        plain = analyzer.cube_action(
            dancing_board, cube_value=1, cube_owner="centered",
            jacoby=True, beaver=True,
        )
        detailed = analyzer.cube_action(
            dancing_board, cube_value=1, cube_owner="centered",
            jacoby=True, beaver=True, incl_2ply_details=True,
        )
        for field in ("equity_nd", "equity_dt", "probs"):
            self.assertEqual(
                getattr(detailed, field), getattr(plain, field),
                msg=f"dancing {field}: details {getattr(detailed, field)} "
                    f"vs plain {getattr(plain, field)}",
            )
        # A roll without a 1 dances: standing pat, board unchanged.
        for pr in detailed.details["nd"]:
            if pr["die1"] == 2 and pr["die2"] == 3:
                self.assertEqual(list(pr["checkers"]), dancing_board)
                self.assertNotIn("opponent_rolls", pr)
                break
        else:
            self.fail("Roll 2-3 not found in nd details")


class TestTwoPlyDetailsErrors(unittest.TestCase):
    """Test error handling for 2-ply details."""

    def test_error_below_2ply(self):
        """Verify that incl_2ply_details raises an error for 1-ply.

        2-ply and above are allowed: at 2-ply the details path captures only
        the player-roll level, evaluating each post-move position at the
        1-ply Janowski leaf (true 2-ply — headline matches the plain call).
        """
        analyzer = BgBotAnalyzer(eval_level="1ply", cubeful=True)
        with self.assertRaises(Exception):
            analyzer.cube_action(
                BOARD, cube_value=1, cube_owner="centered",
                incl_2ply_details=True,
            )

    def test_2ply_details_allowed(self):
        """Verify that incl_2ply_details works at 2-ply.

        At 2-ply only the player-roll level is captured (the opponent-roll
        level would sit below the 1-ply leaf), so opponent_rolls is absent
        from every entry.
        """
        analyzer = BgBotAnalyzer(eval_level="2ply", cubeful=True)
        result = analyzer.cube_action(
            BOARD, cube_value=1, cube_owner="centered",
            jacoby=True, beaver=True, incl_2ply_details=True,
        )
        self.assertIsNotNone(result.details)
        self.assertEqual(len(result.details["nd"]), 21)
        self.assertEqual(len(result.details["dt"]), 21)
        for section in ("nd", "dt"):
            for pr in result.details[section]:
                self.assertNotIn("opponent_rolls", pr)


if __name__ == "__main__":
    unittest.main()
