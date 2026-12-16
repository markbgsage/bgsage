"""Build double/take examples at root stake, using the engine's match equity table."""
import numpy as np
import sys
from prepare import LOCAL, SUITES, dataset, reference_keys, excluded, keys, on_roll
from score import context
import bgbot_cpp as cpp


def affine(ctx):
    # Convert take equity at 2c to root equity at c.
    unique, inv = np.unique(ctx, axis=0, return_inverse=True)
    out = []
    for cv, _, a, b, flags, _ in unique.tolist():
        if a == 0:
            out.append([2., 0.])
        else:
            def convert(x):
                mwc = cpp.eq2mwc(x, a, b, cv*2, bool(flags & 1))
                return cpp.mwc2eq(mwc, a, b, cv, bool(flags & 1))
            offset = convert(0.)
            out.append([convert(1.) - offset, offset])
    return np.array(out, np.float32)[inv.ravel()]


def prepare(unlimited=False):
    forbidden = reference_keys()
    with np.load(LOCAL / "val.npz") as val:
        forbidden = np.concatenate([forbidden, excluded(val["b"])])
    parts = []
    for r in (range(5, 11) if unlimited else [7, 10]):
        with np.load(LOCAL / f"cube{r}.npz") as raw:
            mask = raw["has_tk"].astype(bool)
            if unlimited:
                contexts = raw["ctx"]
                mask &= (contexts[:, 2] == 0) & ((contexts[:, 4] & 2) != 0)
            b = raw["boards"][mask]
            ctx = raw["ctx"][mask]
            nd = raw["nd_eq"][mask]
            tk = raw["tk_eq"][mask]
        ok = ~np.isin(keys(b), forbidden)
        print(r, len(b), "excluded", int((~ok).sum()), flush=True)
        ab = affine(ctx[ok])
        dt = tk[ok]*ab[:, 0]+ab[:, 1]
        # Uncapped beavers only affect negative take equities.
        beaver = (ctx[ok, 2] == 0) & ((ctx[ok, 4] & 4) != 0) & (ctx[ok, 5] == 0)
        dt = np.where(beaver & (dt < 0), 2*dt, dt)
        parts.append((b[ok], ctx[ok], np.column_stack([nd[ok], dt])))
    b, c, y = (np.concatenate(rows) for rows in zip(*parts))
    assert np.isfinite(y).all()
    name = "unl_cube" if unlimited else "cube"
    x = np.lib.format.open_memmap(LOCAL / f"{name}.npy", "w+", np.float16, (len(b), 320))
    for i in range(0, len(b), 65536):
        sl = slice(i, i+65536)
        x[sl] = on_roll(b[sl], c[sl])
    x.flush()
    np.save(LOCAL / f"{name}_y.npy", y)
    if unlimited:
        return
    for name in SUITES:
        entries = [d for d in dataset(name)["decisions"] if d["kind"] == "cube"]
        x = on_roll(np.array([d["board"] for d in entries], np.int8),
                    np.array([context(d) for d in entries], np.int16))
        refs = [[d["equity_nd"], d["equity_dt"], d["equity_dp"],
                 d.get("has_double", False), d.get("has_take", False)] for d in entries]
        np.savez(LOCAL / f"{name}_cube.npz", x=x.astype(np.float16), refs=refs)


if __name__ == "__main__":
    prepare("--unlimited" in sys.argv)
