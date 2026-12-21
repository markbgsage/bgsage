"""Offline checks of the direct XG binding. Nothing here starts XG or touches its settings."""
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import pytest

from bgsage import h2h, xg_direct
from bgsage import xg_file as xf
from bgsage.board import STARTING_BOARD, possible_moves
from bgsage.xg_direct import Position, XGAnalyzer, _decode

# One analyzed checker record and one analyzed cube record written by XG.
_RECORDS = Path(__file__).with_name("xg_direct_records.bin").read_bytes()
MOVE, CUBE = _RECORDS[:2184], _RECORDS[2184:]
_EVEN = 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0


@pytest.fixture
def host(monkeypatch, tmp_path):
    """Stand in for the Windows XG process. ``exchange`` is replaceable."""
    class Host:
        exchange = None

        def __init__(self, timeout, executable):
            self.executable = executable

        def __enter__(self):
            return self

        def close(self):
            pass

    plugin = tmp_path / "xg_local.dll"
    plugin.write_bytes(b"plug-in")
    fake = SimpleNamespace(CAPACITY=32, Host=Host, DIGEST="digest", DLL=plugin, EXE="xg.exe")
    monkeypatch.setitem(sys.modules, "bgsage._xg_direct_host", fake)
    monkeypatch.setattr("bgsage._xg_direct_host", fake, raising=False)
    return Host


def test_real_xg_records_keep_their_order_across_batches(host):
    board = xf.norm_bars(struct.unpack_from("<26b", MOVE))
    dice = struct.unpack_from("<2i", MOVE, 28)
    requests = [Position(board, dice), Position(xf.norm_bars(struct.unpack_from("<26b", CUBE)), eval_level="2ply")]
    sizes = []

    def exchange(self, entries):
        assert all(payload == (MOVE[:64] if kind == 1 else CUBE[:56]) for kind, payload in entries)
        sizes.append(len(entries))
        return [MOVE if kind == 1 else CUBE for kind, _ in entries]

    host.exchange = exchange
    analyzer = XGAnalyzer()
    assert analyzer.analyze([]) == []
    answers = analyzer.analyze(iter(requests * 17))
    assert sizes == [32, 2] and len(answers) == 34
    move, cube = answers[-2:]
    assert move.moves[0].board == xf.norm_bars(struct.unpack_from("<26b", MOVE, 68))
    evaluation = struct.unpack_from("<7f", MOVE, 1284)
    assert (move.moves[0].equity, move.moves[0].equity_diff) == (evaluation[6], 0)
    assert move.moves[0].probs.to_list() == xf.xg_eval_to_probs(evaluation)
    nd, dt, dp = struct.unpack_from("<3f", CUBE, 88)
    assert (cube.equity_nd, cube.equity_dt, cube.equity_dp) == (nd, dt, dp)
    assert cube.should_double == (struct.unpack_from("<h", CUBE, 56)[0] > 0)
    assert cube.should_take == (dt <= dp)


def test_match_context_and_signed_bars():
    board = list(STARTING_BOARD)
    board[0], board[1] = 1, -1
    _, move = Position(board, (6, 3), away1=1, away2=5, is_crawford=True)._encode(2)
    assert struct.unpack_from("<b", move)[0] == -1
    assert struct.unpack_from("<9i", move, 28) == (6, 3, 2, 1, 5, 1, 0, 1, 0)
    _, cube = Position(board, cube_value=2, cube_owner="player", beaver=False)._encode(1)
    assert struct.unpack_from("<6i", cube, 28) == (1, -1, -1, 2, 1, 1)


@pytest.mark.parametrize("bad", [
    Position([0] * 26), Position(STARTING_BOARD, (0, 5)), Position(STARTING_BOARD, away1=3),
    Position(STARTING_BOARD, cube_value=3), Position(STARTING_BOARD, is_crawford=True),
    Position(STARTING_BOARD, eval_level="rollout"),
    Position(STARTING_BOARD, cube_value=2, cube_owner="opponent"),
])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        bad._encode(1)


def test_too_good_is_no_double_and_invalid_answers_are_refused():
    request = 2, CUBE[:56]
    data = bytearray(CUBE)
    struct.pack_into("<h", data, 56, -1)
    assert not _decode(request, data).should_double
    struct.pack_into("<f", data, 88, float("nan"))
    with pytest.raises(ValueError):
        _decode(request, data)
    # XG echoes its inputs. An answer for another score is refused.
    data = bytearray(CUBE)
    struct.pack_into("<2i", data, 32, 5, 3)
    with pytest.raises(ValueError, match="Mismatched"):
        _decode(request, data)


def _answering(seen):
    """Answer like XG, with the first legal play and no doubles, and note each request's context."""
    def exchange(self, entries):
        answers = []
        for kind, payload in entries:
            board = xf.norm_bars(struct.unpack_from("<26b", payload))
            if kind == 1:
                die1, die2, level, *context, jacoby = struct.unpack_from("<9i", payload, 28)
                data = bytearray(payload + bytes(2184 - 64))
                struct.pack_into("<i", data, 64, 1)
                struct.pack_into("<26b", data, 68, *xf.sign_bars(possible_moves(board, die1, die2)[0]))
                struct.pack_into("<h", data, 1156, 998 if board == STARTING_BOARD else level)
                struct.pack_into("<7f", data, 1284, *_EVEN)
            else:
                *context, jacoby, crawford, _ = struct.unpack_from("<5i2h", payload, 32)
                context.append(crawford)
                data = bytearray(payload + bytes(132 - 56))
                struct.pack_into("<7f3f", data, 60, *_EVEN, 0.0, -0.1, 1.0)
            seen.append((kind, *context, jacoby))
            answers.append(bytes(data))
        return answers
    return exchange


@pytest.mark.parametrize("seat", ["a", "b"])
def test_direct_xg_plays_matches_at_each_score(host, seat):
    seen = []
    host.exchange = _answering(seen)
    report = h2h.run_head_to_head(**{f"bot_{seat}": "xg"}, player_a="2P", player_b="2P", games=4, seed=3, workers=2,
                                  match_length=4, start_scores=(2, 1), xg_direct=True)
    assert report["xg"]["transport"] == "direct" and report["xg"]["decision_count"] == len(seen) - 1
    xg = 0 if seat == "a" else 1
    expected = {(4 - game["start_scores"][xg], 4 - game["start_scores"][1 - xg], int(game["is_crawford"]))
                for match in report["games"] for game in match["games"]}
    startup, *requests = seen
    assert startup[1:3] == (-1, -1)       # The opening-book check is an unlimited position.
    contexts = {(away1, away2, crawford) for _, away1, away2, _, _, crawford, _ in requests}
    assert contexts <= expected and {(2, 3), (3, 2)} <= {context[:2] for context in contexts}
    assert all(jacoby == 0 for *_, jacoby in requests)
    assert any(kind == 2 for kind, *_ in requests)
    assert not any(kind == 2 and crawford for kind, _, _, _, _, crawford, _ in requests)


@pytest.mark.parametrize("match_length,context", [(0, (-1, -1, 0, 1)), (1, (1, 1, 1, 0))])
def test_direct_xg_context_in_unlimited_and_one_point_play(host, match_length, context):
    seen = []
    host.exchange = _answering(seen)
    h2h.run_head_to_head(bot_b="xg", player_b="1P", games=2, seed=5, workers=1, match_length=match_length,
                         xg_direct=True, xg_exe="elsewhere.exe")
    assert {(a, b, crawford, jacoby) for _, a, b, _, _, crawford, jacoby in seen[1:]} == {context}
    assert match_length == 0 or all(kind == 1 for kind, *_ in seen)


@pytest.mark.parametrize("options,error", [
    (dict(bot_b="sage"), "XG player"), (dict(xg_profile="P"), "profile"),
    (dict(xg_session_factory=xg_direct.direct_session), "session factory"),
    (dict(match_length=26), "25 points"),
])
def test_direct_xg_options_are_checked(host, options, error):
    with pytest.raises(ValueError, match=error):
        h2h.run_head_to_head(**{"bot_b": "xg", "games": 2, "workers": 1, "xg_direct": True, **options})
