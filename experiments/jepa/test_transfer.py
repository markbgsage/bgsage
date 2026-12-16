import numpy as np
import torch
import unittest

from compact import Compact, CompactBot, rerank
from contrast import Compare, eligible
from margin import Margin
from opportunity import Opportunity
from prepare import LOCAL, encode
from stems import lift, token_ids
from student import Student
from swings import Future, Forecast, ForecastTarget
from tactics import Masks
from model import quantiles
from bgsage import STARTING_BOARD
import bgbot_cpp as cpp


def opening():
    return np.asarray(cpp.possible_moves(list(STARTING_BOARD), 4, 2),np.int8)


class TransferTests(unittest.TestCase):
    def test_bounded_contact_only(self):
        s = np.array([[.4,.39,.33],[.4,.39,.32],[.4,.2,.1]])
        valid = np.ones_like(s,bool)
        ids = np.array([[0,29,1],[4,8,37],[0,0,0]])
        adjusted = rerank(s,s+np.array([-1.,1.,.2]),ids,valid)
        np.testing.assert_array_equal(adjusted[[0,2]],s[[0,2]])
        self.assertAlmostEqual(adjusted[1,2],s[1,2])
        self.assertEqual(adjusted[1].argmax(),1)
        self.assertLessEqual(np.abs(s-adjusted).max(),.0350001)
        inputs = [torch.from_numpy(z) for z in [s,ids,valid]]
        self.assertEqual(eligible(*inputs).tolist(),[[False]*3,[True,True,False],[False]*3])

    def test_contact_lift(self):
        b = opening()
        b[0,25] += 1
        b[0,np.flatnonzero(b[0,1:25]>0)[0]+1] -= 1
        b[1,np.flatnonzero(b[1,1:25]<0)[0]+1] += 1
        x = encode(b,np.tile(np.array([1,0,0,0,6,0],np.int16),(len(b),1)))
        table = np.vstack([lift(),np.zeros(196)])
        np.testing.assert_allclose(table[token_ids(x)].sum(1),x[:,:196],atol=1.e-6)

    def test_joint_equivariance(self):
        s = torch.tensor([[.11,.1,.08]])
        x = torch.randn(1,3,320)
        mask = torch.tensor([[True,True,False]])
        model = Compare()
        torch.nn.init.normal_(model.correction.weight)
        a,_ = model(x,s,mask)
        x[0,2] = 123.
        b,_ = model(x.flip(1),s.flip(1),mask.flip(1))
        torch.testing.assert_close(a,b.flip(1))
        self.assertEqual(a[0,2],0.)

    def test_opportunities(self):
        masks = Masks("cpu")
        b = torch.zeros(1,24,dtype=torch.int32)
        b[0,8],b[0,4] = 1,-1
        open_rolls = masks.side(b,torch.zeros(1,dtype=torch.int32))
        self.assertTrue(torch.equal(open_rolls[0,:,0], masks.hi==4))
        self.assertTrue(torch.equal(open_rolls[0,:,1], masks.lo==4))
        only = (masks.hi==3)&(masks.lo==1)
        self.assertTrue(open_rolls[0,only,2].item())
        b[0,5],b[0,7] = -2,-2
        self.assertFalse(masks.side(b,torch.zeros(1,dtype=torch.int32))[0,only,2].item())
        self.assertAlmostEqual(masks.weights.sum().item(),1.,places=6)
        same = torch.randint(2,(1,1,21,48)).expand(1,3,21,48)
        for mode in ("roll","pool"):
            net = Opportunity(mode)
            torch.nn.init.normal_(net.out.weight)
            d = net(torch.randn(1,3,91),same,torch.ones(1,3,dtype=torch.bool))
            torch.testing.assert_close(d,torch.zeros_like(d),atol=1.e-6,rtol=0.)

    def test_margin_identity(self):
        for board in (True,False):
            g = Margin(board)
            raw = torch.rand(4,2)
            torch.testing.assert_close(g(torch.randn(4,320),raw),raw)

    def test_jepa_both_branches_receive_gradients(self):
        net = Student()
        target = Future()
        loss = target.objective(net,torch.randn(64,320),torch.rand(64,26),quantiles(64,"cpu"),"jepa")
        loss.backward()
        for w in [net.stem.weight,net.gate.weight,target.view[0].weight,target.recover.weight]:
            self.assertTrue(torch.isfinite(w.grad).all() and w.grad.norm()>0)

    def test_forecast_is_the_only_board_input_to_readout(self):
        from unittest.mock import patch
        net = Forecast()
        target = ForecastTarget()
        x = torch.randn(64,320)
        x[:,-23:] = x[0,-23:].clone()
        v,z = net(x)
        self.assertEqual(z.shape,(64,27))
        self.assertGreater(v.std().item(),0)
        self.assertFalse(net.gate.weight[:,27:192].count_nonzero())
        with patch.object(net,"predict",return_value=z.flip(0)):
            torch.testing.assert_close(net(x)[0],v.flip(0))
        loss = target.objective(net,x,torch.rand(64,26),quantiles(64,"cpu"),"jepa")
        (loss+v.square().mean()).backward()
        self.assertFalse(net.gate.weight.grad[:,27:192].count_nonzero())
        self.assertGreater(target.view[0].weight.grad.norm().item(),0)

    @unittest.skipUnless((LOCAL / "compact_joint.bin").exists(), "requires compact build and weights")
    def test_native_export(self):
        from student_score import model, packed
        post = opening()
        native = Compact(LOCAL / "compact_joint.bin")
        net = model("joint")
        for owner in range(3):
            stake = 2 if owner else 1
            c = np.tile(np.array([stake,owner,0,0,6,0],np.int16),(len(post),1))
            scores,ids = native.predict(post,c[:,:2])
            x = torch.from_numpy(encode(post,c))
            self.assertTrue((ids<29).all())
            with torch.no_grad():
                np.testing.assert_allclose(scores,packed(net,x).numpy(),atol=.015)
        with self.assertRaises(ValueError):
            native.predict(post,c[:,:1])
        self.assertRaises(ValueError,Compact,LOCAL / "missing-model.bin")
        bot = CompactBot("joint")
        picks = bot.checker_play(list(STARTING_BOARD),4,2)
        self.assertEqual(set(map(tuple,post)),{tuple(m.board) for m in picks})
        self.assertTrue(np.all(np.isfinite([p.equity for p in picks])))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
