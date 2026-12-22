"""Regression checks for XG profile pinning and the shared game runner."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from bgsage import xg_h2h
from bgsage.h2h import run_head_to_head


def test_select_xg_profiles_by_name_and_report_staged_depths():
    profiles = {1: "XG 1P:0:-1:-1:-1:-1:-1::0:-1:-1:-1:-1",
                2: "XG 4P:2:3:-1:-1:-1:0::2:3:-1:-1:-1",
                3: "Roller+:1001:-1:-1:-1:-1:-1::1001:-1:-1:-1:-1"}
    selected = xg_h2h._select_profile(profiles, "4ply", "XG 4P")
    assert selected["index"] == 7
    assert selected["stages"] == {"move": (2, 3), "cube": (2, 3)}
    assert xg_h2h._select_profile(profiles, "truncated2", None)["name"] == "Roller+"
    with pytest.raises(ValueError, match="custom profile"):
        xg_h2h._select_profile(profiles, "2ply", "XG 1P")


def test_level_validation_admits_book_and_early_exit_but_rejects_drift():
    profile = {"move": (1001,), "cube": (1001,)}
    assert not xg_h2h._check_level({"level": 998, "level_request": 998}, {"kind": "move"}, profile)
    assert not xg_h2h._check_level({"level": 12, "level_request": 1001}, {"kind": "cube"}, profile)
    with pytest.raises(ValueError, match="returned level"):
        xg_h2h._check_level({"level": 1002, "level_request": 1002}, {"kind": "cube"}, profile)


def test_level_validation_flags_deeper_book_checker_plays_only():
    # XG's opening book answers some early 1-ply plays at 3-ply (level 2); the play
    # is admitted and flagged so the run can count it. Cube answers, truncated
    # levels and rollouts deeper than requested still fail.
    one_ply = {"move": (0,), "cube": (0,)}
    assert xg_h2h._check_level({"level": 2, "level_request": 0}, {"kind": "move"}, one_ply)
    assert not xg_h2h._check_level({"level": 0, "level_request": 0}, {"kind": "move"}, one_ply)
    for answer, kind in (({"level": 2, "level_request": 0}, "cube"),
                         ({"level": 1000, "level_request": 1000}, "move"),
                         ({"level": 100, "level_request": 100}, "move")):
        with pytest.raises(ValueError, match="returned level"):
            xg_h2h._check_level(answer, {"kind": kind}, one_ply)


def test_batch_counts_deeper_book_plays_in_games_not_calibration(monkeypatch):
    calls = []

    def harvest(path, items, *args):
        # 1-ply answers, except the calibration opening (book, 998), items tagged
        # with a test level, and the first checker play of the calibration batch
        calls.append(items)
        first_move = next(i for i, item in enumerate(items) if item["kind"] == "move")
        answers = []
        for index, item in enumerate(items):
            level = 998 if item is calls[0][-1] else item.get("test_level", 0)
            if len(calls) == 1 and index == first_move:
                level = 2
            answers.append({"level": level, "level_request": level if level == 998 else 0})
        return answers

    monkeypatch.setattr(xg_h2h._xg_shard, "templates", lambda template: None)
    monkeypatch.setattr(xg_h2h._xg_shard, "write_shard", lambda *args, **kwargs: None)
    monkeypatch.setattr(xg_h2h._xg_shard, "harvest", harvest)
    profile = {"name": "P", "stages": {"move": (0,), "cube": (0,)}}
    batch = xg_h2h._XgBatch(SimpleNamespace(pid=1), SimpleNamespace(run_batch=lambda *args: None),
                            None, profile, None, None, 64)
    monkeypatch.setattr(batch, "_verify_profile", lambda: None)
    batch.calibrate()
    assert batch.deeper == {}           # a deeper calibration answer is not a game decision
    batch.analyze([{"kind": "move", "test_level": 2}, {"kind": "move"}, {"kind": "cube"}])
    batch.analyze([{"kind": "move", "test_level": 2}])
    assert batch.deeper == {2: 2}


@pytest.mark.parametrize("xg_seat", ["a", "b"])
def test_xg_uses_standard_game_records_and_fixed_sage_luck(monkeypatch, xg_seat):
    class Batch:
        rounds = 0
        seconds = 0.0
        deeper = {}

        def analyze(self, requests):
            self.rounds += 1
            assert all(request["max_cube_value"] == 4 for request in requests)
            return [({"board": item["post"]} if item["kind"] == "move"
                     else {"should_double": False, "should_take": True}) for item in requests]

    @contextmanager
    def session(level, name, executable, template, max_cube, match_length=0):
        assert (level, name, max_cube, match_length) == ("2ply", "My profile", 4, 0)
        yield Batch(), {"profile": {"name": name}}

    monkeypatch.setattr(xg_h2h, "_session", session)
    args = {"bot_" + xg_seat: "xg", "player_" + xg_seat: "2P"}
    report = run_head_to_head(**args, games=2, seed=11, workers=2, max_cube_value=4,
                              xg_profile="My profile")
    assert report["player_" + xg_seat] == {"bot": "xg", "eval_level": "2ply"}
    assert report["reference"] == "sage_2ply_nd"
    assert report["xg"]["batch_count"] > 0
    assert report["xg"]["deeper_checker_answers"] == {}
    assert report["summary"]["estimated_cpu_speedup_at_equal_se"] is None
    for game in report["games"]:
        assert game["adjusted_points"] == pytest.approx(game["raw_points"] - game["luck_points"])


def test_direct_xg_session_uses_plain_positions_and_stage13_luck(monkeypatch):
    class Batch:
        rounds = 0
        seconds = 0.0
        deeper = {}

        def analyze(self, requests):
            self.rounds += 1
            answers = []
            for item in requests:
                assert "post" not in item and "half_moves" not in item
                if item["kind"] == "move":
                    moves = xg_h2h.possible_moves(item["pre"], *item["dice"])
                    answers.append({"board": moves[0]})
                else:
                    answers.append({"should_double": False, "should_take": True})
            return answers

    @contextmanager
    def direct(*, level, max_cube, match_length):
        assert (level, max_cube, match_length) == ("3ply", 64, 0)
        yield Batch(), {"transport": "direct"}

    monkeypatch.setattr(xg_h2h, "_session", lambda *a, **kw: pytest.fail("Unexpected UI session"))
    report = run_head_to_head(player_a="3P", player_b="3P", bot_b="xg", games=2, workers=2,
                              model_a="stage13", reference_model="stage13", max_cube_value=64,
                              xg_session_factory=direct)
    assert report["xg"]["transport"] == "direct" and report["xg"]["batch_count"] > 0
    assert report["reference_model"] == report["player_a"]["model"] == "stage13"
    for game in report["games"]:
        assert game["adjusted_points"] == pytest.approx(game["raw_points"] - game["luck_points"])


def test_direct_xg_refuses_mixed_options():
    with pytest.raises(ValueError, match="Batch Analyze options"):
        run_head_to_head(bot_b="xg", xg_profile="Sage3P", xg_session_factory=lambda: None)


def test_batch_failure_stops_game_streams(monkeypatch):
    class BrokenBatch:
        def analyze(self, requests):
            raise ValueError("invalid XG response")

    @contextmanager
    def session(*args, **kwargs):
        yield BrokenBatch(), {}

    monkeypatch.setattr(xg_h2h, "_session", session)
    with pytest.raises(ValueError, match="invalid XG response"):
        run_head_to_head(bot_b="xg", games=2, workers=2)


def test_one_point_matches_reach_xg_as_match_shards(monkeypatch):
    class Batch:
        rounds = 0
        seconds = 0.0
        deeper = {}

        def analyze(self, requests):
            self.rounds += 1
            assert all(item["kind"] == "move" for item in requests)  # no cube play
            return [{"board": item["post"]} for item in requests]

    @contextmanager
    def session(level, name, executable, template, max_cube, match_length=0):
        assert match_length == 1
        yield Batch(), {"profile": {"name": name}}

    monkeypatch.setattr(xg_h2h, "_session", session)
    report = run_head_to_head(bot_b="xg", player_b="2P", games=2, seed=3, workers=2,
                              match_length=1, xg_profile="P")
    assert report["rules"]["match_length"] == 1
    assert all(game["raw_points"] in (-1, 1) for game in report["games"])


# The sample XG game isn't part of the repo.
needs_template = pytest.mark.skipif(not xg_h2h._DEFAULT_TEMPLATE.is_file(), reason="needs a sample .xg game")


def _match_session(seen, **attributes):
    class Batch:
        rounds = 0
        seconds = 0.0
        deeper = {}

        def analyze(self, requests):
            self.rounds += 1
            seen.extend(requests)
            return [({"board": item["post"]} if item["kind"] == "move"
                     else {"should_double": False, "should_take": True}) for item in requests]

    for name, value in attributes.items():
        setattr(Batch, name, value)

    @contextmanager
    def session(level, name, executable, template, max_cube, match_length=0):
        yield Batch(), {"profile": {"name": name}}

    return session


def test_longer_matches_send_xg_each_movers_score(monkeypatch):
    seen = []
    monkeypatch.setattr(xg_h2h, "_session", _match_session(seen, reads_match_scores=True))
    report = run_head_to_head(bot_b="xg", player_b="2P", games=2, seed=3, workers=2, match_length=4,
                              start_scores=(2, 1), xg_profile="P")
    scores = {(match["start_scores"][1], match["start_scores"][0]) for match in report["games"]}
    assert scores == {(1, 2), (2, 1)}
    contexts = {(4 - item["away1"], 4 - item["away2"], item["is_crawford"]) for item in seen}
    # XG is player B, so its own score comes first in every request.
    expected = {(*reversed(game["start_scores"]), game["is_crawford"])
                for match in report["games"] for game in match["games"]}
    assert contexts <= expected and {(a, b) for a, b, _ in contexts} >= scores
    assert any(item["kind"] == "cube" for item in seen)
    assert not any(item["kind"] == "cube" and item["is_crawford"] for item in seen)


def test_longer_matches_refuse_an_xg_session_that_ignores_scores(monkeypatch):
    monkeypatch.setattr(xg_h2h, "_session", _match_session([]))
    with pytest.raises(ValueError, match="match scores"):
        run_head_to_head(bot_b="xg", games=2, workers=2, match_length=3, xg_profile="P")


def _analyzed(tx, contexts):
    """Fill a written shard's records as XG does, with the given evaluation contexts."""
    from struct import pack_into

    from bgsage import xg_file as xf

    tx, contexts = bytearray(tx), iter(contexts)
    even = (0.1, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0)
    for off, record in list(xf.iter_records(tx)):
        if record == xf.TS_MOVE:
            data = off + xf._MOVE_DATAMOVES
            away1, away2, cube, owner, crawford = next(contexts)
            pack_into("<6i", tx, data + 40, away1, away2, cube, owner, crawford, 0)
            pack_into("<i", tx, data + xf._BM_NMOVES, 1)
            post = list(xf.parse_move_record(tx, off)["mover_board"])
            post[24], post[14] = post[24] - 1, post[14] + 1
            pack_into("<26b", tx, data + xf._BM_POS_PLAYED, *xf.sign_bars(post))
            pack_into("<7f", tx, data + xf._BM_EVAL, *even)
            pack_into("<i", tx, off + xf._MOVE_ANALYZE_M, 1)
        elif record == xf.TS_CUBE and xf.parse_cube_record(tx, off)["double"] == 0:
            data = off + xf._CUBE_DOUBLE_ACTION
            away1, away2, cube, owner, crawford = next(contexts)
            pack_into("<26b", tx, data, *xf.read_position(tx, off + xf._CUBE_POSITION))
            pack_into("<5i", tx, data + 32, away1, away2, cube, owner, 0)
            pack_into("<h", tx, data + 52, crawford)
            pack_into("<i", tx, data + xf._DA_LEVEL, 1)
            pack_into("<h", tx, data + xf._DA_FLAG_DOUBLE, 3 if away2 <= cube else 1)
            pack_into("<3f", tx, data + xf._DA_EQU_ND, 0.1, 0.2, 1.0)
            for offset in (xf._DA_EVAL, xf._DA_EVAL_DT):
                pack_into("<7f", tx, data + offset, *even)
            pack_into("<i", tx, off + xf._CUBE_ANALYZE_C, 1)
    return bytes(tx)


@needs_template
def test_match_shard_writes_and_checks_each_positions_score(tmp_path):
    from bgsage import _xg_shard, xg_file as xf
    from bgsage.board import STARTING_BOARD, possible_moves

    legal = possible_moves(STARTING_BOARD, 6, 4)
    items = [
        xg_h2h._move_item(xg_h2h._position(STARTING_BOARD, 2, "opponent", 64, 5, 2), (6, 4), legal),
        dict(xg_h2h._position(STARTING_BOARD, 1, "centered", 64, 3, 1), kind="cube"),
        xg_h2h._move_item(xg_h2h._position(STARTING_BOARD, 1, "centered", 64, 1, 4, True), (6, 4), legal),
        xg_h2h._move_item(xg_h2h._position(STARTING_BOARD, 1, "centered", 64, 1, 1), (6, 4), legal),
    ]
    out = tmp_path / "m.xg"
    _xg_shard.write_shard(items, out, xg_h2h._DEFAULT_TEMPLATE, match_length=5)
    tx = xf.XgArchive.load(out).get("temp.xg")
    headers = [xf.parse_game_header(tx, off) for off, kind in xf.iter_records(tx) if kind == xf.TS_HEADER_GAME]
    assert [(h["score1"], h["score2"], h["crawford"]) for h in headers] == [
        (0, 3, False), (2, 4, False), (4, 1, True), (4, 4, False)]

    contexts = [(5, 2, 2, -1, 0), (3, 1, 1, 0, 0), (1, 4, 1, 0, 1), (1, 1, 1, 0, 0)]
    analyzed = xf.XgArchive.load(out)
    analyzed.set("temp.xg", _analyzed(tx, contexts))
    analyzed.save(out)
    double = _xg_shard.harvest(out, items, match_length=5)[1]
    assert double["should_double"] and double["should_take"]
    for index, wrong in ((0, (2, 5, 2, -1, 0)), (1, (3, 3, 1, 0, 0)), (2, (1, 4, 1, 0, 0))):
        changed = contexts[:index] + [wrong] + contexts[index + 1:]
        with pytest.raises(_xg_shard.IncompleteAnalysis, match="game state"):
            _xg_shard.validate_shard(_analyzed(tx, changed), items, match_length=5)

    dead = dict(xg_h2h._position(STARTING_BOARD, 1, "centered", 64, 1, 3), kind="cube")
    with pytest.raises(ValueError, match="can't be turned"):
        _xg_shard.write_shard([dead], out, xg_h2h._DEFAULT_TEMPLATE, match_length=5)
    with pytest.raises(ValueError, match="match score"):
        _xg_shard.write_shard([items[0]], out, xg_h2h._DEFAULT_TEMPLATE, match_length=3)
    assert {item["kind"] for item in xg_h2h._calibration_items(64, 5)} == {"move", "cube"}


@needs_template
def test_one_point_match_shard_header_and_no_cube_items(tmp_path):
    from bgsage import _xg_shard, xg_file as xf
    from bgsage.board import STARTING_BOARD, possible_moves

    pos = xg_h2h._position(STARTING_BOARD, 1, "centered", 64, 1, 1, True)
    item = xg_h2h._move_item(pos, (6, 4), possible_moves(STARTING_BOARD, 6, 4))
    out = tmp_path / "m.xg"
    _xg_shard.write_shard([item], out, xg_h2h._DEFAULT_TEMPLATE, match_length=1)
    tx = xf.XgArchive.load(out).get("temp.xg")
    header = xf.parse_header(tx)
    assert header["match_length"] == 1 and not header["jacoby"] and not header["beaver"]
    assert tuple(tx[100:104]) == (1, 0, 0, 0)
    assert all(item["kind"] == "move" for item in xg_h2h._calibration_items(64, 1))
    with pytest.raises(ValueError, match="can't be turned"):
        _xg_shard.write_shard([dict(pos, kind="cube")], out, xg_h2h._DEFAULT_TEMPLATE, match_length=1)
