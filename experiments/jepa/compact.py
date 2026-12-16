"""Export the compact ranker and apply it to at most three close contact plays."""
import ctypes as ct
import weakref
import numpy as np
from prepare import LOCAL

TRUST = .22
LIMIT = .070


def export(arm):
    from student_score import model
    from stems import lift
    net = model(arm)
    dest = LOCAL / f"compact_{arm}.bin"
    with dest.open("wb") as f:
        forecast = arm.startswith("swing_forecast_")
        if forecast and net.gate.weight[:,27:192].count_nonzero():
            raise ValueError("forecast contains a bypass")
        f.write(b"JEPAF001" if forecast else b"JEPAC001")
        def put(x,dtype="<f4"):
            if not np.isfinite(x).all():
                raise ValueError("invalid export")
            f.write(np.asarray(x,dtype=dtype).tobytes())

        def matrix(layer, swap=False):
            w = layer.weight.detach().numpy().T
            b = layer.bias.detach().numpy()
            if swap:
                # Native ReGLU takes the gate first.
                w,b = np.roll(w,len(b)//2,1),np.roll(b,len(b)//2)
            return w,b

        w,b = matrix(net.stem, True)
        w = w.astype(np.float16).astype(np.float32)
        put(lift() @ w[:196],"<f2")
        put(w[196:283],"<f2")
        put(b)
        for layer,swap in [(net.proj,False),(net.up,True),(net.down,False),(net.gate,True)]:
            w,b = matrix(layer,swap)
            scale = np.maximum(np.abs(w).max(0),1e-8)/127
            put(np.round(w/scale).clip(-127,127),"i1")
            put(scale)
            put(b)
        w,b = matrix(net.out)
        put(w)
        put(b)
    return dest


class Compact:
    def __init__(self,path):
        lib = ct.CDLL(str(LOCAL / "compact_rank.dll"))
        lib.load_compact.argtypes = [ct.c_char_p]
        lib.load_compact.restype = ct.c_void_p
        lib.free_compact.argtypes = [ct.c_void_p]
        lib.free_compact.restype = None
        lib.evaluate_compact.argtypes = [ct.c_void_p,ct.c_int]+[ct.c_void_p]*4
        lib.evaluate_compact.restype = None
        self.ptr = lib.load_compact(bytes(path))
        if not self.ptr:
            raise ValueError(path)
        self.lib = lib
        self.release = weakref.finalize(self,lib.free_compact,self.ptr)

    def predict(self, post, context):
        boards = np.ascontiguousarray(post,np.int8)
        ctx = np.ascontiguousarray(context,np.int32)
        n = len(boards)
        if boards.shape!=(n,26) or ctx.shape!=(n,2):
            raise ValueError("invalid board or context shape")
        ids = np.empty(n,np.int32)
        values = np.empty(n,np.float32)
        self.lib.evaluate_compact(self.ptr,n,boards.ctypes.data,ctx.ctypes.data,
                                  ids.ctypes.data,values.ctypes.data)
        return values,ids


def rerank(scores, alt, ids, valid):
    near = valid & (scores >= scores[:,:1]-LIMIT)
    mask = near & ((ids<29) | ~near).all(1,keepdims=True) & (near.sum(1,keepdims=True)>=2)
    delta = alt-scores
    mean = (delta*mask).sum(1,keepdims=True)/mask.sum(1,keepdims=True).clip(min=1)
    return scores+np.clip(TRUST*(delta-mean),-.035,.035)*mask


class CompactBot:
    """Unlimited 1P decision adapter. Equities here are ranking scores only."""
    def __init__(self,arm,trigger=LIMIT):
        from panel import Player
        if not 0 <= trigger <= LIMIT:
            raise ValueError("invalid trigger")
        self.trigger = trigger
        self.native = Player(LOCAL / "native_paired.dcfn")
        self.aux = Compact(LOCAL / f"compact_{arm}.bin")

    def checker_play(self,board,d1,d2,cube_value=1,cube_owner="centered"):
        from benchmark_money import CheckerCandidate
        moves = self.native.checker_play(board,d1,d2,cube_value,cube_owner)
        if len(moves)<2 or moves[0].equity-moves[1].equity>self.trigger:
            return moves
        top = [m for m in moves[:3] if m.equity>=moves[0].equity-LIMIT]
        post = [m.board for m in top]
        ctx = [cube_value,("centered","player","opponent").index(cube_owner)]
        alt,ids = self.aux.predict(post,[ctx]*len(top))
        scores = np.array([[m.equity for m in top]])
        adjusted = rerank(scores,alt[None,:],ids[None,:],np.ones_like(scores,bool))[0]
        changed = [CheckerCandidate(list(m.board),float(s)) for m,s in zip(top,adjusted)]
        return sorted(changed,key=lambda m:-m.equity)+list(moves[len(top):])

    def cube_action(self,board,cube_value=1,cube_owner="centered"):
        return self.native.cube_action(board,cube_value,cube_owner)
