"""Turn-level rollout corrections for training. Never use cubeless equity as live money equity."""
import numpy as np
import torch

from freeze_data import extract
from native_heads import Heads
from prepare import LOCAL, encode, excluded, flip, reference_keys, remove_overlap
from native_train import KEYS


def dead_equity(probs):
    w, wg, wb, lg, lb = probs.T
    return 2*w-1+wg+wb-lg-lb


@torch.no_grad()
def prepare():
    def read(name):
        return np.load(LOCAL / f"crn_2t_{name}.npy")
    ids, n = read("cand_indices"), np.diff(read("offsets"))
    b = np.load(LOCAL / "sib_boards.npy", mmap_mode="r")[ids]
    assert len(ids) == n.sum() and 2 <= n.min() <= n.max() <= 4
    blocked = np.concatenate((reference_keys(), excluded(np.load(LOCAL / "val.npz")["b"])))
    ctx = np.tile(np.array([1, 0, 0, 0, 6, 0], np.int16), (len(n), 1))
    b, y, ctx, n = remove_overlap((b, dead_equity(read("probs")), ctx, n), blocked)
    data = extract(flip(b))
    net = Heads().cuda()

    def predict(ctx):
        x = encode(b, np.repeat(ctx, n, axis=0))[:, -23:].copy()
        data["ctx"] = x.astype(np.float16)
        return -net(*(torch.from_numpy(data[k]).cuda() for k in KEYS)).cpu().numpy()

    capped = ctx.copy()
    capped[:] = [2, 1, 0, 0, 0, 2]
    dead = predict(capped)
    live = predict(ctx)
    start = np.cumsum(n)-n
    diff = y-dead
    centered = diff-np.repeat(np.add.reduceat(diff, start)/n, n)
    print("dead correlation", np.corrcoef(y, dead)[0, 1], "centered residual quantiles",
          np.quantile(abs(centered), [.5, .9, .99]), flush=True)
    assert np.corrcoef(y, dead)[0, 1] > .9 and np.isfinite(centered).all()
    # Approximate the correction to checker skill as transferable across cube states.
    # Keep S13's estimate of the live-cube premium and suppress rollout outliers.
    corrected = live+np.clip(centered, -.04, .04).astype(np.float32)
    np.savez(LOCAL / "fixed_pairs.npz", **data, n=n, y=corrected, b=b)


if __name__ == "__main__":
    prepare()
