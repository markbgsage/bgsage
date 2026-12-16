"""Live integration and independent packed-network checks, outside the timed run."""
import ctypes as ct
import unittest
import numpy as np
from engine import Swift,cpp,OUT
from bench import player,configure
from paths import ROOT
from base import OUT as TURN
from bgsage import STARTING_BOARD


class TestSwift(unittest.TestCase):
    def test_openings(self):
        bot = Swift()
        for a in range(1,7):
            for b in range(a,7):
                moves = cpp.possible_moves(STARTING_BOARD,a,b)
                v = bot.choose_move(STARTING_BOARD,a,b)
                self.assertIn(v,moves)
                self.assertEqual(v,bot.choose_move(STARTING_BOARD,b,a))

    def test_pass(self):
        b = [0]*26
        b[25] = 1
        for i in range(19,25):
            b[i] = -2
        self.assertIsNone(Swift().choose_move(b,4,3))

    def test_context(self):
        bot = Swift("2ply")
        with self.assertRaises(ValueError):
            bot.cube_action(STARTING_BOARD,2,"opponent")
        for v,owner in ((1,"centered"),(2,"player"),(4,"opponent")):
            move = bot.choose_move(STARTING_BOARD,3,1,v,owner)
            self.assertIn(move,cpp.possible_moves(STARTING_BOARD,3,1))
        self.assertFalse(bot.cube_action(STARTING_BOARD).should_double)

    def test_process_guard(self):
        Swift()
        with self.assertRaises(RuntimeError):
            player("S13","1ply",1)

    def test_kernels(self):
        import torch
        torch.set_num_threads(1)
        from cascade import Screen,Sieve,Absolute
        from reply_model import point_lookup,unpack
        configure("scoutE")
        lib = ct.CDLL(str(OUT/"check.dll"))
        lib.probe.argtypes = [ct.c_int]+[ct.c_void_p]*3
        lib.probe.restype = None
        # New parent positions cover all three owners, including advanced cubes.
        raw = np.load(TURN/"parents.npz")
        idx = np.arange(0,len(raw["n"]),23)
        start = (raw["n"].cumsum()-raw["n"])[idx]
        b = np.ascontiguousarray(raw["post"][start],np.int8)
        ctx = np.ascontiguousarray(raw["ctx"][idx,:2],np.int32)
        values = np.empty((len(b),4),np.float32)
        lib.probe(len(b),b.ctypes.data,ctx.ctypes.data,values.ctypes.data)
        tok,aux = [torch.from_numpy(np.load(TURN/f"parents_{k}.npy",mmap_mode="r")[start])
                   for k in ("ids","aux")]
        x = unpack(tok,aux.float(),point_lookup("cpu"))
        keep = values[:,0]<25
        self.assertGreater(keep.sum(),1000)
        self.assertEqual(set(ctx[keep,1]),{0,1,2})
        for j,(kind,tag) in enumerate([(Screen,"screen1"),(Sieve,"sieve2"),(Absolute,"absolute2")],1):
            m = kind().requires_grad_(False)
            m.load_state_dict(torch.load(OUT/f"{tag}.pt",map_location="cpu",weights_only=True))
            m.quant = True
            pred = m(x,None).numpy()
            err = np.abs(values[keep,j]-pred[keep])
            print(tag,"mean and p99 absolute difference",err.mean(),np.quantile(err,.99))
            self.assertLess(err.mean(),.003)
            self.assertLess(np.quantile(err,.99),.015)


if __name__=="__main__":
    unittest.main()
