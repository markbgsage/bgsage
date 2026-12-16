"""Build an unlimited-only training set and disjoint 21-roll target examples."""
import numpy as np
import sys
from prepare import LOCAL, encode, excluded, flip, keys, reference_keys, remove_overlap

WEIGHT = np.array([1]*6 + [2]*15, np.float32)/36


def pack(boards, ctx):
    # Store one token per point and reconstruct the first 196 columns on GPU.
    # Preserve bar and off entries (four scalars) with the other continuous features.
    b = flip(boards)
    x = encode(boards, ctx)
    return b[:, 1:25]+15, np.column_stack([x[:, 96:98], x[:, 194:]]).astype(np.float16)


def write(prefix, boards, ctx):
    n = len(boards)
    tokens = np.lib.format.open_memmap(LOCAL / f"{prefix}_ids.npy", "w+", np.int8, (n, 24))
    extra = np.lib.format.open_memmap(LOCAL / f"{prefix}_aux.npy", "w+", np.float16, (n, 128))
    for i in range(0, n, 65536):
        sl = slice(i, i+65536)
        tokens[sl], extra[sl] = pack(boards[sl], ctx[sl])
    tokens.flush()
    extra.flush()
    print(prefix, "encoded", n, flush=True)


def replies(blocked, rng):
    for name in ("base", "sib"):
        b, r, p = (np.load(LOCAL / f"{name}_{key}.npy", mmap_mode="r")
                   for key in ("boards", "roll21", "probs"))
        idx = rng.choice(len(b), 1200000, replace=False)
        idx = idx[~np.isin(keys(b[idx]), blocked)]
        rolls = r[idx].astype(np.float32)
        probs = p[idx]
        true = 2*probs[:, 0]-1 + probs[:, 1]+probs[:, 2]-probs[:, 3]-probs[:, 4]
        shift = true - rolls @ WEIGHT
        # Correct means (some saved rows mix GNUBG probabilities with 2P).
        rolls += shift[:, None]
        assert np.isfinite(rolls).all() and np.isfinite(probs).all()
        print(name, "retained", len(idx), "mean correction", np.mean(abs(shift)), flush=True)
        np.save(LOCAL / f"{name}_response.npy", np.column_stack([rolls, probs]).astype(np.float32))
        ctx = np.tile(np.array([1, 0, 0, 0, 6, 0], np.int16), (len(idx), 1))
        write(name, b[idx], ctx)


def unlimited(blocked, rng, remainder=False):
    for r in [10, 9, 8, 7, 6, 5]:
        name = f"extra{r}" if remainder else f"unl{r}"
        with np.load(LOCAL / f"round{r}.npz") as d:
            ctx, off = d["turn_ctx"], d["offsets"]
            turns = np.flatnonzero((ctx[:, 2] == 0) & (ctx[:, 3] == 0) & ((ctx[:, 4] & 2) != 0))
            sel = rng.choice(turns, min(590000, len(turns)), replace=False)
            if remainder:
                sel = np.setdiff1d(turns, sel, assume_unique=True)
            lens = np.diff(off)[sel]
            assert lens.min() >= 2 and lens.max() <= 6
            ids = (off[sel, None] + np.arange(6))[np.arange(6) < lens[:, None]]
            data = d["cand_boards"][ids], d["mover_eq"][ids], ctx[sel], lens
        b, y, c, n = remove_overlap(data, blocked)
        assert np.isfinite(y).all()
        np.savez(LOCAL / f"{name}.npz", eq=y, lens=n)
        write(name, b, np.repeat(c, n, axis=0))


if __name__ == "__main__":
    with np.load(LOCAL / "val.npz") as d:
        blocked = np.concatenate([reference_keys(), excluded(d["b"])])
    print("blocked", len(blocked), flush=True)
    remainder = "--remainder" in sys.argv
    if not remainder:
        replies(blocked, np.random.default_rng(742))
    unlimited(blocked, np.random.default_rng(743), remainder)
