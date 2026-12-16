import unittest
import numpy as np
import torch

from base import DATA, OUT
from teacher import Teacher, objective
from predict import choose, predict
from improve import proposals
from contextual import TurnModel, features
from evaluate import grade
from prepare import encode
from score import cpp
from bgsage import STARTING_BOARD


class TurnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(4796)

    def test_equivariance_padding_and_loss(self):
        model = Teacher(32,2)
        torch.nn.init.normal_(model.compare[-1].weight,std=.5)
        x = torch.randn(2,6,320)
        y = torch.randn(2,6)
        m = torch.tensor([[1,1,0,0,0,0],[1,1,1,1,1,0]],dtype=torch.bool)
        s,v = model(x,m)
        order = torch.tensor([2,0,4,3,1,5])
        other = x.clone()
        other[~m] = 3.
        a,b = model(other[:,order],m[:,order])
        selected = m[:,order]
        torch.testing.assert_close(s[:,order][selected],a[selected])
        torch.testing.assert_close(v[:,order][selected],b[selected])
        loss = objective(s,y,m)
        torch.testing.assert_close(loss,objective(a,y[:,order],selected))
        loss.sum().backward()
        for w in (model.stem.weight,model.merge.weight,model.value.weight):
            self.assertTrue(torch.isfinite(w.grad).all() and w.grad.norm()>0)

    def test_variable_lengths_and_order(self):
        net = Teacher(32,1)
        torch.nn.init.normal_(net.compare[-1].weight)
        n = np.array([1,2,6,41,3,287])
        x = torch.randn(int(n.sum()),320)
        result = predict(net,n,x=x)
        j = 0
        for k in n:
            z,v = net.embed(x[j:j+k])
            mask = torch.zeros_like(v,dtype=torch.bool)
            mask[v.topk(min(6,int(k))).indices] = True
            for i,m in enumerate((mask,torch.ones_like(mask)),1):
                q = net.read(z[None],v[None],m[None])
                torch.testing.assert_close(torch.from_numpy(result[i,j:j+k]),q[0],atol=1e-5,rtol=1e-4)
            j += k
        np.testing.assert_array_equal(choose(np.array([0.,0.,-2.,1.,1.]),np.array([2,3])),[0,3])

    def test_no_padding_information_in_context(self):
        ctx = np.array([[1,0,0,0,6,0]],np.int16)
        b = np.array([STARTING_BOARD],np.int8)
        post = np.array(cpp.possible_moves(STARTING_BOARD,4,2),np.int8)
        p = features(b,np.array([[4,2]]),ctx)
        np.testing.assert_array_equal(p,features(b,np.array([[2,4]]),ctx))
        x = torch.from_numpy(encode(post,np.repeat(ctx,len(post),axis=0)))
        q = torch.from_numpy(p)
        v = torch.randn(len(post),3)
        for adapt in (False,True):
            model = TurnModel(adapt)
            s = model(q,x[None],v[None])[0]
            flat = model(q,x,v,torch.zeros(len(x),dtype=torch.long))
            torch.testing.assert_close(flat,s)
            if adapt:
                torch.testing.assert_close(flat,v[:,1])

    def test_forced_selection_keeps_both_proposals(self):
        n = np.array([2,3,5])
        pred = np.random.default_rng(1).random((3,n.sum()))
        order = [2,0,1]
        rows = proposals(n,np.zeros(n.sum()),pred,order)
        start = n.cumsum()-n
        for t,choices in zip(order,rows):
            self.assertEqual(start[t],choices[0])
            self.assertIn(choose(pred[1],n)[t],choices)
            self.assertEqual(len(choices),len(set(choices)))
            self.assertTrue(all(start[t]<=i<start[t]+n[t] for i in choices))

    @unittest.skipUnless((DATA/"panel_unlimited.npz").exists(),"requires local S13 captures")
    def test_scoring_baseline(self):
        p = np.load(DATA/"panel_unlimited.npz")
        row = grade(p,p["base"])
        self.assertEqual(row["n"],17535)
        self.assertAlmostEqual(row["pr"],1.1625637306)
        self.assertEqual(row["ci"],[0.,0.])

    @unittest.skipUnless((OUT/"roll_large_1.json").exists(),"requires local expert round")
    def test_queried_labels(self):
        import json
        a = np.load(OUT/"parents.npz")
        n = a["n"]
        start = n.cumsum()-n
        rows = json.loads((OUT/"labels_large_1.json").read_text())
        roll = json.loads((OUT/"roll_large_1.json").read_text())
        choices = {t:set(i) for t,i,_ in rows}
        self.assertEqual(len(choices),len(rows))
        for t,idx,y in rows+roll:
            self.assertTrue(set(idx)<=choices[t])
            self.assertTrue(all(start[t]<=i<start[t]+n[t] for i in idx))
            self.assertTrue(len(y)==len(idx) and np.isfinite(y).all())
        for t,_,_ in rows[::177]:
            legal = cpp.possible_moves(a["b"][t].tolist(),*map(int,a["dice"][t]))
            self.assertEqual(set(map(tuple,legal)),set(map(tuple,a["post"][start[t]:start[t]+n[t]])))


if __name__=="__main__":
    unittest.main()
