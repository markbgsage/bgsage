"""Capture S13's exact quantized head inputs and offline reply-teacher scores."""
import ctypes as ct
import hashlib

import numpy as np
import torch

from cube import cube_net
from prepare import ROOT, LOCAL, flip
from reply_model import RoutedScorer, point_lookup, unpack

BASE = ROOT / "models/sl_s13_cubeful.dcfn"
SHA = "37fe7c598f82e99f035afa568db827cbb234ed0fe96e78c15d7cc2db16b42c87"


def extract(boards, cube=False, check=False):
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the original S13")
    lib = ct.CDLL(str(LOCAL / "freeze.dll"))
    lib.init_net.argtypes = [ct.c_char_p]
    if lib.init_net(bytes(BASE)):
        raise RuntimeError("Failed to load S13")
    lib.capture.argtypes = [ct.c_int, ct.c_void_p, ct.c_int] + [ct.c_void_p]*4
    lib.capture.restype = None
    rows = np.ascontiguousarray(boards, np.int8)
    n = len(rows)
    assert rows.shape == (n, 26)
    ids = np.empty(n, np.uint8)
    tokens = np.empty((n, 256), np.uint8)
    meta = np.empty((n, 17), np.float32)
    heads = np.empty((n, 96), np.float32) if check else None
    lib.capture(n, rows.ctypes.data, cube, ids.ctypes.data, tokens.ctypes.data,
                meta.ctypes.data, heads.ctypes.data if check else None)
    data = dict(ids=ids, tokens=tokens, meta=meta)
    if check:
        data["heads"] = heads
    return data


def recover(x):
    def points(a):
        p = a.reshape(-1, 24, 4).astype(np.float32)
        return (p.sum(2)+p[:, :, 3]).round().astype(np.int8)
    pts = points(x[:, :96])-points(x[:, 98:194])[:, ::-1]
    return np.column_stack([2*x[:, 194], pts, 2*x[:, 96]]).astype(np.int8)


@torch.no_grad()
def build():
    rng = np.random.default_rng(10834)
    lut = point_lookup("cuda")
    net = RoutedScorer()
    net.load_state_dict(torch.load(LOCAL / "reply_routed.pt", weights_only=True,
                                    map_location="cpu")["weights"])
    net.cuda().eval()
    cube = cube_net("reply")
    cube.load_state_dict(torch.load(LOCAL / "reply_plain_cube.pt", weights_only=True,
                                     map_location="cpu"))
    cube.cuda().eval()

    def predict(model, x):
        return torch.cat([model(t.float())[0] for t in x.split(8192)]).cpu().numpy()

    with np.load(LOCAL / "val.npz") as val:
        n, c = val["lens"], val["ctx"]
        keep = (c[:, 2] == 0) & ((c[:, 4] & 2) != 0)
        mask = np.repeat(keep, n)
        x = np.load(LOCAL / "val.npy")[mask]
        b = flip(val["b"][mask])
        np.testing.assert_array_equal(recover(x), b)
        np.savez(LOCAL / "fixed_val.npz", **extract(b, check=True), ctx=x[:, -23:],
                 y=val["eq"][mask], n=n[keep])
    print("Validation complete", flush=True)
    for r in range(10, 4, -1):
        yfile = np.load(LOCAL / f"unl{r}.npz")
        lens = yfile["lens"]
        turns = np.sort(rng.choice(len(lens), 140000, replace=False))
        n = lens[turns]
        idx = ((np.cumsum(lens)-lens)[turns, None]+np.arange(6))[np.arange(6)<n[:, None]]
        t, a = [np.load(LOCAL / f"unl{r}_{k}.npy", mmap_mode="r")[idx] for k in ("ids", "aux")]
        b = np.column_stack([2*a[:, 2], t-15, 2*a[:, 0]]).astype(np.int8)
        x = unpack(torch.from_numpy(t).cuda(), torch.from_numpy(a).cuda(), lut)
        teach = predict(net, x)
        del x
        np.savez(LOCAL / f"fixed_{r}.npz", **extract(b), ctx=a[:, -23:],
                 y=yfile["eq"][idx], n=n, teacher=teach)
        print("Checker round", r, len(b), flush=True)

    source = np.load(LOCAL / "unl_cube.npy", mmap_mode="r")
    idx = np.sort(rng.choice(len(source), 600000, replace=False))
    x = source[idx]
    teacher = predict(cube, torch.from_numpy(x).cuda())
    np.savez(LOCAL / "fixed_cube.npz", **extract(recover(x), True), ctx=x[:, -23:],
             y=np.load(LOCAL / "unl_cube_y.npy")[idx], teacher=teacher)
    print("Cube complete", flush=True)


if __name__ == "__main__":
    build()
