"""Native GNUbg decisions in the head-to-head simulator."""

import pytest

from bgsage import STARTING_BOARD, possible_moves
from bgsage.gnubg import GnuBgPolicy, _hint_board, resolve_gnubg_cli
from bgsage.h2h import run_head_to_head


@pytest.fixture(scope="module")
def gnubg_cli():
    try:
        return resolve_gnubg_cli()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def test_hint_notation_handles_repeated_paths_and_intermediate_hits():
    before = [0] * 26
    before[13], before[7], before[1] = 2, -1, -1
    after = _hint_board(before, "13/7*/1*(2)")
    assert after[0] == 2
    assert after[13] == after[7] == 0
    assert after[1] == 2

    before[25], before[22], before[23] = 2, -1, -1
    after = _hint_board(before, "bar/23* bar/22*")
    assert after[25] == 0
    assert after[22] == after[23] == 1
    assert after[0] == 2


@pytest.mark.parametrize("action,should_double,should_take", [
    ("No redouble, take (43.8%)", False, True),
    ("Too good to double, pass", False, False),
    ("Redouble, pass", True, False),
    ("Double, take", True, True),
])
def test_cube_verdict_uses_gnubg_recommendation(monkeypatch, action, should_double, should_take):
    monkeypatch.setattr(GnuBgPolicy, "_hint", lambda *args, **kwargs: f"Proper cube action: {action}\n")
    policy = object.__new__(GnuBgPolicy)
    result = policy.cube_action(STARTING_BOARD)
    assert result.should_double is should_double
    assert result.should_take is should_take


def test_native_dice_depth_board_orientation_and_cube(gnubg_cli):
    policy = GnuBgPolicy("3ply", gnubg_cli)
    output = policy._hint(STARTING_BOARD, 1, "centered", (6, 4))
    assert "Cubeful 2-ply" in output
    play = policy.checker_play(STARTING_BOARD, 6, 4).moves[0]
    assert play.board in possible_moves(STARTING_BOARD, 6, 4)

    asymmetric = [0] * 26
    asymmetric[0], asymmetric[8], asymmetric[13], asymmetric[22], asymmetric[25] = 1, 3, -2, -1, 2
    result = policy.cube_action(asymmetric, 4, "player")
    assert result.should_take
    reached_cap = policy.checker_play(STARTING_BOARD, 6, 4, 2, "opponent", max_cube_value=2)
    assert reached_cap.moves[0].board in possible_moves(STARTING_BOARD, 6, 4)


def test_gnubg_level_validation_precedes_executable_lookup():
    with pytest.raises(ValueError, match="GNUbg requires"):
        run_head_to_head(bot_b="gnubg", player_b="1T", games=2)


def test_gnubg_one_point_matches(gnubg_cli):
    policy = GnuBgPolicy("2ply", gnubg_cli)
    output = policy._hint(STARTING_BOARD, 1, "centered", (6, 4),
                          away1=1, away2=1, is_crawford=True)
    assert "Cubeful 1-ply" in output
    echo = next(line for line in reversed(output.splitlines()) if line.startswith("board:"))
    assert echo.split(":")[3:6] == ["1", "0", "0"]

    result = run_head_to_head(bot_b="gnubg", games=2, workers=1, seed=42,
                              gnubg_cli=gnubg_cli, match_length=1)
    assert result["rules"]["match_length"] == 1
    for game in result["games"]:
        assert game["cube_at_end"] == 1 and game["termination"] == "bearoff"
        assert game["raw_points"] == (1 if game["winner"] == 1 else -1)


@pytest.mark.parametrize("away1,away2,crawford,state", [
    (5, 3, False, ["0", "1"]), (3, 1, True, ["0", "0"]), (1, 3, True, ["0", "0"]),
    (3, 1, False, ["1", "1"]), (1, 1, False, ["1", "1"]),
])
def test_gnubg_receives_the_match_score_and_crawford_state(gnubg_cli, away1, away2, crawford, state):
    policy = GnuBgPolicy("1ply", gnubg_cli)
    output = policy._hint(STARTING_BOARD, 1, "centered", (6, 4), away1=away1, away2=away2, is_crawford=crawford)
    fields = next(line for line in reversed(output.splitlines()) if line.startswith("board:")).split(":")
    length = max(away1, away2)
    assert fields[3:6] == [str(length), str(length - away1), str(length - away2)]
    assert fields[51:53] == state


def test_gnubg_match_cube_decisions_use_the_score(gnubg_cli):
    policy = GnuBgPolicy("1ply", gnubg_cli)
    # Trailing 1-away post-Crawford, the opening position is already a double.
    assert policy.cube_action(STARTING_BOARD, away1=3, away2=1, is_crawford=False).should_double
    assert not policy.cube_action(STARTING_BOARD, away1=3, away2=3, is_crawford=False).should_double
    owned = policy._hint(STARTING_BOARD, 2, "opponent", (3, 1), away1=4, away2=7, max_cube_value=1024)
    assert "Cubeful 0-ply" in owned


def test_gnubg_plays_matches_from_the_middle(gnubg_cli):
    result = run_head_to_head(bot_b="gnubg", player_b="1P", games=2, workers=1, seed=8, gnubg_cli=gnubg_cli,
                              match_length=4, start_scores=(3, 2), is_crawford=False)
    assert [match["start_scores"] for match in result["games"]] == [[3, 2], [2, 3]]
    for match in result["games"]:
        assert max(match["final_scores"]) == 4
        assert match["raw_points"] == (1 if match["winner"] == 1 else -1)


class _FirstLegalPolicy:
    """Stand-in for an injected GNUbg engine: first legal play, never doubles."""

    def checker_play(self, board, die1, die2, cube_value=1, cube_owner="centered", **rules):
        from types import SimpleNamespace
        return SimpleNamespace(moves=[SimpleNamespace(board=possible_moves(board, die1, die2)[0])])

    def cube_action(self, board, cube_value=1, cube_owner="centered", **rules):
        from types import SimpleNamespace
        return SimpleNamespace(should_double=False, should_take=True)


class _Factory:
    info = {"engine": "fake", "version": "test"}

    def __init__(self):
        self.levels = []

    def __call__(self, level):
        self.levels.append(level)
        return _FirstLegalPolicy()


@pytest.mark.parametrize("workers", [1, 2])
def test_gnubg_policy_factory_replaces_the_cli(monkeypatch, workers):
    import bgsage.h2h as h2h

    def no_cli(*args, **kwargs):
        raise AssertionError("the CLI must not be used with a policy factory")
    monkeypatch.setattr(h2h, "resolve_gnubg_cli", no_cli)
    factory = _Factory()
    report = run_head_to_head(player_a="1P", bot_b="gnubg", player_b="2P", games=2, seed=7,
                              workers=workers, gnubg_policy_factory=factory)
    assert report["gnubg"] == {"engine": "fake", "version": "test"}
    assert report["game_count"] == 2
    if workers == 1:
        assert factory.levels == ["2ply"]


def test_gnubg_policy_factory_validation():
    with pytest.raises(ValueError, match="requires a GNUbg player"):
        run_head_to_head(games=2, gnubg_policy_factory=_Factory())
    with pytest.raises(ValueError, match="cannot be combined"):
        run_head_to_head(bot_b="gnubg", games=2, gnubg_cli="x", gnubg_policy_factory=_Factory())
