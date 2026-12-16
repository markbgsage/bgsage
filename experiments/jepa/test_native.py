import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from freeze_data import BASE, LOCAL, extract, recover
from native_heads import Heads, tiles
from native_train import cube_contexts, cube_values, preference_loss
from paired_data import dead_equity
from prepare import HERE, encode, flip
from bgsage import STARTING_BOARD, DirectCubefulAnalyzer
import bgbot_cpp as cpp


class NativeTests(unittest.TestCase):
    def test_duel_reverses_and_is_bounded(self):
        from duel import Duel
        net = Duel()
        torch.nn.init.normal_(net.value.weight)
        x = torch.randn(17, 2, 208)
        torch.testing.assert_close(net(x), -net(x.flip(1)))
        self.assertTrue((net(x).abs() <= .04).all())

    def test_only_contact_heads_are_changed(self):
        from native_heads import Layout
        model = Heads(quant=True)
        with torch.no_grad():
            for d in model.delta.values():
                d.fill_(.01)
        with tempfile.TemporaryDirectory(dir=HERE) as dst:
            f = Path(dst) / "changed.dcfn"
            model.export(f)
            changed = f.read_bytes()
        expected = Layout()
        for tab in expected.tables[:29]:
            for name, a in tab.items():
                offset = a.ctypes.data-np.frombuffer(expected.data, dtype="u1").ctypes.data
                updated = np.frombuffer(changed, a.dtype, a.size, offset).reshape(a.shape)
                if name in ("q", "scale", "bias"):
                    np.testing.assert_array_equal(a[..., 80:], updated[..., 80:])
                self.assertTrue(np.any(a != updated))
                a[:] = updated
        self.assertEqual(bytes(expected.data), changed)

    def test_unmodified_export_is_identical(self):
        with tempfile.TemporaryDirectory(dir=HERE) as dst:
            f = Path(dst) / "copy.dcfn"
            Heads(quant=True).export(f)
            self.assertEqual(BASE.read_bytes(), f.read_bytes())

    def test_tiles(self):
        rng = np.random.default_rng(6)
        for n in (1, 64, 2049):
            ids = torch.from_numpy(rng.choice([0, 13, 23, 40], n))
            order, groups, undo = tiles(ids)
            self.assertTrue(torch.equal(order.flatten()[undo], torch.arange(n)))
            self.assertTrue(torch.equal(groups[undo//order.shape[1]], ids))

    def test_preference_invariant_to_target_offset(self):
        y = torch.tensor([[.3, .4, .1, 7.]])
        p = torch.tensor([[.38, .37, .11, 0.]], requires_grad=True)
        mask = torch.tensor([[True, True, True, False]])
        a = preference_loss(p, y, mask, p.detach())
        b = preference_loss(p, y+1, mask, p.detach())
        torch.testing.assert_close(a, b)
        a.backward()
        self.assertGreater(p.grad[0, 0].item(), 0)
        self.assertLess(p.grad[0, 1].item(), 0)
        self.assertEqual(p.grad[0, 3].item(), 0)

    def test_dead_payoffs(self):
        probs = np.array([[1, 1, 1, 0, 0], [0, 0, 0, 1, 1], [.5, .2, .1, .1, 0]])
        np.testing.assert_allclose(dead_equity(probs), [3, -3, .2])

    def test_cube_context(self):
        b = np.tile(np.array(STARTING_BOARD, np.int8), (2, 1))
        c = np.array([[1,0,0,0,6,0], [2,1,0,0,2,0]], np.int16)

        def encoded(ctx, legal):
            x = cpp.encode_dcfn_v4_batch(b, ctx, np.full(2, legal, np.uint8), False, 1, 320)[0]
            return torch.from_numpy(x[:, -23:])

        ctx = encoded(c, True)
        nd, tk = cube_contexts(ctx)
        torch.testing.assert_close(nd, encoded(c, False))
        c[:, 0] *= 2
        c[:, 1] = 2
        torch.testing.assert_close(tk, encoded(c, False))
        out = cube_values(torch.tensor([.2, .3, -.1, -.1]), ctx)
        torch.testing.assert_close(out, torch.tensor([[.2, -.4], [.3, -.2]]))

    @unittest.skipUnless((LOCAL / "freeze.dll").exists(), "build the capture helper first")
    @torch.no_grad()
    def test_native_checker_and_cube_parity(self):
        root = list(STARTING_BOARD)
        player = DirectCubefulAnalyzer(dcfn_path=str(BASE), eval_level="1ply", parallel_threads=1)
        model = Heads(quant=True)
        for owner, name, stake in [(0, "centered", 1), (1, "player", 2), (2, "opponent", 2)]:
            moves = player.checker_play(root, 3, 2, cube_value=stake, cube_owner=name,
                                        jacoby=True, beaver=True)
            b = np.array([m.board for m in moves], np.int8)
            ctx = np.tile(np.array([stake, owner, 0, 0, 6, 0], np.int16), (len(b), 1))
            x = encode(b, ctx)
            np.testing.assert_array_equal(recover(x), flip(b))
            d = extract(flip(b), check=True)
            data = [torch.from_numpy(d[k]) for k in ("ids", "tokens", "meta")]
            c = torch.from_numpy(x[:, -23:])
            head = model(*data, c, debug=True)
            np.testing.assert_allclose(head.numpy(), d["heads"], atol=1e-5)
            p = -model(*data, c).numpy()
            np.testing.assert_allclose(p, [m.equity for m in moves], atol=2e-5)
            if owner == 0:
                nd, tk = cube_contexts(c)
                q = cube_values(torch.cat([model(*data, nd), model(*data, tk)]), c)
                expected = [player.cube_action(row.tolist(), jacoby=True, beaver=True)
                            for row in flip(b)]
                np.testing.assert_allclose(q.numpy(), [(v.equity_nd, v.equity_dt)
                                                        for v in expected], atol=2e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
