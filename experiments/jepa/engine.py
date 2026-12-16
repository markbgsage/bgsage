"""Standalone research bot for the unlimited and match PR benchmark interfaces."""
import numpy as np
import torch

from prepare import LOCAL, encode, on_roll
from model import Scorer
from cube import actions, cube_net
from score import context
from benchmark_money import CheckerCandidate, CubeAssessment
import bgbot_cpp as cpp


class Bot:
    """1P only. No search, S13 fallback, outcome probabilities or rollout support."""
    def __init__(self, arm="jepa", tag="run", device="cpu"):
        self.device = device
        if tag == "reply":
            from reply_model import ReplyScorer, RoutedScorer
            self.checker = RoutedScorer() if arm == "routed" else ReplyScorer()
        else:
            self.checker = Scorer()
        self.cube = cube_net(tag)
        ck = torch.load(LOCAL / f"{tag}_{arm}.pt", map_location="cpu", weights_only=True)
        self.checker.load_state_dict(ck["weights"])
        cube_arm = "plain" if tag == "reply" and arm == "routed" else arm
        self.cube.load_state_dict(torch.load(LOCAL / f"{tag}_{cube_arm}_cube.pt",
                                             map_location="cpu", weights_only=True))
        self.checker.to(device).eval()
        self.cube.to(device).eval()

    @staticmethod
    def _ctx(cv, owner, away1, away2, crawford):
        state = dict(cube_value=cv, cube_owner=owner)
        if away1 or away2:
            state.update(away1=away1, away2=away2, is_crawford=crawford)
        return np.array([context(state)], np.int16)

    @torch.no_grad()
    def _predict(self, net, features):
        x = torch.from_numpy(features.astype(np.float16)).to(self.device).float()
        return net(x)[0].cpu().numpy()

    def checker_play(self, board, die1, die2, cube_value=1, cube_owner="centered",
                     away1=0, away2=0, is_crawford=False):
        moves = cpp.possible_moves(board, die1, die2)
        if not moves:
            return []
        ctx = self._ctx(cube_value, cube_owner, away1, away2, is_crawford)
        x = encode(np.array(moves, np.int8), np.repeat(ctx, len(moves), axis=0))
        scores = self._predict(self.checker, x)
        return [CheckerCandidate(moves[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")]

    def cube_action(self, board, cube_value=1, cube_owner="centered",
                    away1=0, away2=0, is_crawford=False):
        ctx = self._ctx(cube_value, cube_owner, away1, away2, is_crawford)
        if (cube_owner == "opponent" or is_crawford or (0 < away1 <= cube_value)):
            raise ValueError("Bot requires a legal doubling decision")
        x = on_roll(np.array([board], np.int8), ctx)
        double, take = actions(self._predict(self.cube, x))
        return CubeAssessment(bool(double[0]), bool(take[0]))


class UnlimitedBlend:
    """Two static evaluations per position, no search. Research benchmark use only."""
    def __init__(self, arm="jepa", blend_cube=True):
        from bgsage import DirectCubefulAnalyzer
        self.model = Bot(arm=arm, tag="reply")
        self.s13 = DirectCubefulAnalyzer(model="stage13", eval_level="1ply", parallel_threads=1)
        self.blend_cube = blend_cube

    def checker_play(self, board, die1, die2, cube_value=1, cube_owner="centered"):
        from reply_score import blend
        native = self.s13.checker_play(board, die1, die2, cube_value=cube_value,
                                       cube_owner=cube_owner, jacoby=True, beaver=True)
        predicted = self.model.checker_play(board, die1, die2, cube_value, cube_owner)
        scores = {tuple(m.board): m.equity for m in predicted}
        moves = [CheckerCandidate(list(m.board), blend(m.equity, scores[tuple(m.board)]))
                 for m in native]
        return sorted(moves, key=lambda m: -m.equity)

    def cube_action(self, board, cube_value=1, cube_owner="centered"):
        from reply_score import blend
        c = self.s13.cube_action(board, cube_value=cube_value, cube_owner=cube_owner,
                                 jacoby=True, beaver=True)
        if not self.blend_cube:
            return CubeAssessment(c.should_double, c.should_take)
        ctx = self.model._ctx(cube_value, cube_owner, 0, 0, False)
        x = on_roll(np.array([board], np.int8), ctx)
        prediction = self.model._predict(self.model.cube, x)
        double, take = actions(blend(np.array([[c.equity_nd, c.equity_dt]]), prediction))
        return CubeAssessment(bool(double[0]), bool(take[0]))


class UnlimitedPhase:
    """Evaluate race turns with S13, contact turns and all cube offers with the new model."""
    def __init__(self):
        from benchmark_money import SageBot
        self.race = SageBot(model="stage13", eval_level="1ply", parallel_threads=1)
        self.contact = Bot(arm="routed", tag="reply")

    def checker_play(self, board, die1, die2, cube_value=1, cube_owner="centered"):
        bot = self.race if cpp.is_race(board) else self.contact
        return bot.checker_play(board, die1, die2, cube_value, cube_owner)

    def cube_action(self, board, cube_value=1, cube_owner="centered"):
        return self.contact.cube_action(board, cube_value, cube_owner)
