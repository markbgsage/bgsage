import unittest

import numpy as np
import torch

from model import Scorer, SiblingPrediction, quantiles, spread_loss, supervised
from prepare import LOCAL, encode, excluded, flip, remove_overlap
from score import context, pick
from cube import error
from cube_data import affine
import bgbot_cpp as cpp


class ExperimentTests(unittest.TestCase):
    def test_perspective_and_turn_exclusion(self):
        b = np.zeros((4, 26), np.int8)
        b[:, 10] = [1, 2, 3, 4]
        b[0, 0] = 2
        b[0, 25] = 1
        f = flip(b)
        np.testing.assert_array_equal(f[0, [0, 15, 25]], [1, -1, 2])
        np.testing.assert_array_equal(flip(f), b)
        data = b, np.arange(4), np.zeros((2, 6)), np.array([2, 2])
        clean = remove_overlap(data, excluded(f[1:2]))
        np.testing.assert_array_equal(clean[1], [2, 3])

    def test_context(self):
        b = np.zeros((1, 26), np.int8)
        b[0, [12, 18]] = [15, -15]
        ctx = context(dict(cube_owner="player", cube_value=2, away1=4, away2=3,
                           is_crawford=False))
        x = encode(b, np.array([ctx], np.int16))
        expected = cpp.encode_dcfn_v4_batch(flip(b), np.array([[2, 2, 3, 4, 0, 0]], np.int16),
                                             np.array([0], np.uint8), False, 1, 320)[0]
        np.testing.assert_array_equal(x, expected)

    def test_jepa_gradients_and_spread(self):
        torch.manual_seed(1)
        net = Scorer()
        aux = SiblingPrediction()
        x = torch.randn(256, 320)
        _, z = net(x)
        a, b = z.chunk(2)
        a.retain_grad()
        b.retain_grad()
        pred, inv = aux(a, b, x[128:, :196] - x[:128, :196])
        (pred+inv).backward()
        for g in (a.grad, b.grad, net.stem.weight.grad):
            self.assertTrue(g.isfinite().all() and g.norm() > 0)
        dirs = torch.randn(64, 32)
        q = quantiles(256, "cpu")
        self.assertGreater(spread_loss(torch.zeros_like(z), dirs, q),
                           spread_loss(torch.randn_like(z), dirs, q))

    def test_padding_and_ties(self):
        m = torch.tensor([[True, True, False]])
        y = torch.tensor([[.2, .3, .2]])
        s = y.clone()
        expected = supervised(s, y, m)
        s[:, 2] = 100.
        torch.testing.assert_close(supervised(s, y, m), expected)
        np.testing.assert_array_equal(pick(np.array([2, 2, 1, 2, 3]), np.array([2, 3])), [0, 4])

    def test_cube_conventions(self):
        # Double incorrectly into a take, then incorrectly pass a different offer.
        refs = np.array([[.6, .4, 1., 1, 0], [.5, .8, 1., 0, 1]])
        n, loss = error(np.array([[.2, .4], [.1, 1.2]]), refs)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(loss, .4)
        a, b = affine(np.array([[1, 0, 4, 3, 0, 0]], np.int16))[0]
        expected = cpp.mwc2eq(cpp.eq2mwc(.3, 4, 3, 2, False), 4, 3, 1, False)
        self.assertAlmostEqual(.3*a+b, expected, places=5)

    def test_response_features(self):
        from reply_data import pack, WEIGHT
        from reply_model import unpack, point_lookup
        from bgsage import STARTING_BOARD
        boards = np.array(cpp.possible_moves(list(STARTING_BOARD), 4, 3), np.int8)
        boards[0, [0, 25]] = 1
        boards[0, [6, 19]] += [-1, 1]
        ctx = np.tile(np.array([1, 0, 0, 0, 6, 0], np.int16), (len(boards), 1))
        t, a = pack(boards, ctx)
        decoded = unpack(torch.from_numpy(t), torch.from_numpy(a).float(), point_lookup("cpu"))
        np.testing.assert_array_equal(decoded.numpy(), encode(boards, ctx).astype(np.float16))
        self.assertAlmostEqual(float(WEIGHT.sum()), 1., places=6)
        np.testing.assert_allclose(WEIGHT[:6]*2, WEIGHT[6:12])

    def test_reply_jepa_gradients(self):
        from reply_model import ReplyScorer, ReplyTraining
        torch.manual_seed(352)
        scorer = ReplyScorer()
        head = ReplyTraining(64, True)
        z = scorer.features(torch.randn(64, 320))
        loss, _, _ = head(z, torch.randn(64, 26))
        loss.backward()
        for p in [scorer.stem.weight, head.predict[0].weight, head.encode[0].weight]:
            self.assertTrue(p.grad.isfinite().all() and p.grad.norm() > 0)

    def test_routed_start(self):
        from reply_model import ReplyScorer, RoutedScorer
        shared, routed = ReplyScorer(), RoutedScorer()
        routed.load_state_dict(shared.state_dict(), strict=False)
        x = torch.randn(32, 320)
        expected, _ = shared(x)
        result, _ = routed(x)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        result.sum().backward()
        self.assertGreater(routed.experts.weight.grad.norm().item(), 0)

    def test_position_bootstrap(self):
        from final_score import interval
        counts = np.array([1, 2, 1])
        losses = counts[:, None] * np.array([[.01, -.02]])
        np.testing.assert_allclose(interval(losses, counts), [[5, 5], [-10, -10]])

    @unittest.skipUnless((LOCAL / "run_jepa_cube.pt").exists(), "needs trained weights")
    def test_bot(self):
        from engine import Bot
        from bgsage import STARTING_BOARD
        bot = Bot()
        board = list(STARTING_BOARD)
        for away in [(0, 0), (5, 4)]:
            mv = bot.checker_play(board, 6, 1, 1, "centered", *away)
            self.assertEqual(set(map(tuple, cpp.possible_moves(board, 6, 1))),
                             {tuple(m.board) for m in mv})
            self.assertTrue(np.all(np.diff([m.equity for m in mv]) <= 0))
            c = bot.cube_action(board, 1, "centered", *away)
            self.assertIsInstance(c.should_double, bool)
            self.assertIsInstance(c.should_take, bool)

    @unittest.skipUnless((LOCAL / "reply_plain_cube.pt").exists(), "needs extended weights")
    def test_extended_bots(self):
        from engine import UnlimitedBlend
        from bgsage import STARTING_BOARD
        board = list(STARTING_BOARD)
        for arm in ("plain", "routed"):
            bot = UnlimitedBlend(arm)
            legal = cpp.possible_moves(board, 3, 1)
            moves = bot.checker_play(board, 3, 1)
            self.assertEqual(set(map(tuple, legal)), {tuple(m.board) for m in moves})
            self.assertTrue(np.all(np.diff([m.equity for m in moves]) <= 0))
            self.assertIsInstance(bot.cube_action(board).should_take, bool)
            self.assertIsInstance(bot.model.cube_action(board).should_double, bool)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
