"""Training-only candidate arrays. Use the tuned readout as a fixed baseline."""
import numpy as np
import torch
from prepare import LOCAL, encode
from native_train import KEYS, load, original
from native_heads import Layout, Heads
from reply_model import point_lookup, unpack


@torch.no_grad()
def current():
    layout = Layout()
    payload = (LOCAL / "native_paired.dcfn").read_bytes()
    if len(payload) != len(layout.data):
        raise ValueError("wrong weights")
    layout.data[:] = payload
    model = Heads()
    for key, p in model.frozen.items():
        p.copy_(layout.stacked(key))
    return model.cuda()


def source(tag, d, rng):
    if tag == "val":
        raw = np.load(LOCAL / "val.npz")
        ctx = raw["ctx"]
        mask = np.repeat((ctx[:, 2] == 0) & ((ctx[:, 4] & 2) != 0), raw["lens"])
        np.testing.assert_array_equal(raw["eq"][mask], d["y"].cpu().numpy())
        return torch.from_numpy(np.load(LOCAL / "val.npy")[mask]).cuda()
    if tag == "pairs":
        b = np.load(LOCAL / "fixed_pairs.npz")["b"]
        ctx = np.tile(np.array([1,0,0,0,6,0], np.int16), (len(b), 1))
        return torch.from_numpy(encode(b, ctx)).cuda().half()
    raw = np.load(LOCAL / f"unl{tag}.npz")
    n = raw["lens"]
    turns = np.sort(rng.choice(len(n), 140000, replace=False))
    idx = ((np.cumsum(n)-n)[turns, None]+np.arange(6))[np.arange(6)<n[turns, None]]
    np.testing.assert_array_equal(raw["eq"][idx], d["y"].cpu().numpy())
    t, a = [torch.from_numpy(np.load(LOCAL / f"unl{tag}_{k}.npy", mmap_mode="r")[idx]).cuda()
            for k in ("ids", "aux")]
    return unpack(t, a, point_lookup("cuda").half())


@torch.no_grad()
def prepare():
    rng = np.random.default_rng(10834)
    model = current()
    for tag in ("val", "pairs", *range(10, 4, -1)):
        d = load([tag], KEYS+("n", "y"))
        x = source(tag, d, rng)
        assert torch.equal(x[:, -23:], d["ctx"]) and torch.isfinite(x).all()
        base = original(model, d)
        with np.load(LOCAL / f"fixed_{tag}.npz") as raw:
            teacher = raw["teacher"] if "teacher" in raw else raw["y"]
        np.savez(LOCAL / f"contrast_{tag}.npz", x=x.cpu().numpy(), n=d["n"].cpu().numpy(),
                 base=base.cpu().numpy(), ids=d["ids"].cpu().numpy(), teacher=teacher,
                 y=d["y"].cpu().numpy())
        print(tag, len(x), flush=True)


if __name__ == "__main__":
    prepare()
