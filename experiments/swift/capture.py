"""Generate S13 training scores for residual learning, without evaluation positions."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from paths import DATA, OUT
from native_heads import Heads
from freeze_data import BASE


@torch.no_grad()
def run():
    lib = ct.CDLL(str(DATA/"freeze.dll"))
    lib.init_net.argtypes = [ct.c_char_p]
    if lib.init_net(bytes(BASE)):
        raise RuntimeError("S13 load")
    lib.capture.argtypes = [ct.c_int,ct.c_void_p,ct.c_int]+[ct.c_void_p]*4
    lib.capture.restype = None
    net = Heads().cuda().eval()
    def capture(sl):
        b = boards[sl]
        lib.capture(len(b),b.ctypes.data,0,ids[sl].ctypes.data,tokens[sl].ctypes.data,
                    meta[sl].ctypes.data,None)
    with ThreadPoolExecutor(max_workers=14) as pool:
        for prefix in ("unl","extra"):
            for k in range(10,4,-1):
                name = prefix+str(k)
                t,a = [np.load(DATA/f"{name}_{s}.npy",mmap_mode="c") for s in ("ids","aux")]
                boards = np.ascontiguousarray(np.column_stack([a[:,2]*2,t-15,a[:,0]*2]),np.int8)
                n = len(t)
                ids = np.empty(n,np.uint8)
                tokens = np.empty((n,256),np.uint8)
                meta = np.empty((n,17),np.float32)
                list(pool.map(capture,[slice(i,i+4096) for i in range(0,n,4096)]))
                scores = []
                for i in range(0,n,32768):
                    sl = slice(i,i+32768)
                    v = -net(*(torch.as_tensor(z[sl],device="cuda") for z in (ids,tokens,meta,a[:,-23:])))
                    scores.append(v.cpu().numpy())
                value = np.concatenate(scores)
                assert np.isfinite(value).all()
                np.savez(OUT/f"base_{name}.npz",s=value,ids=ids)
                print(name,n,flush=True)
                del tokens,meta,boards


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
