"""Prepare sibling turns, excluding every turn touching a reference board."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = HERE / "local"
SUITES = {"unlimited": "money_benchmark", "match": "match_benchmark/5pt",
          "pasko": "pasko_money_benchmark"}
sys.path[:0] = [str(ROOT / name) for name in ("build", "python", "scripts")]


def dataset(name):
    path = ROOT / "data" / SUITES[name] / "benchmark.json.gz"
    with gzip.open(path, "rt", encoding="utf-8-sig") as f:
        return json.load(f)


def flip(b):
    result = b[:, ::-1].copy()
    result[:, 1:25] *= -1
    return result


def keys(b):
    # Collisions only cause conservative exclusions. Never use as feature IDs.
    a = np.ascontiguousarray(b, dtype=np.int8).view('<u2').reshape(-1, 13)
    return a @ np.random.default_rng(345).bit_generator.random_raw(13)


def excluded(b):
    return np.concatenate([keys(b), keys(flip(b))])


def reference_keys():
    parts = []

    def harvest(entries):
        rows = []
        for row in entries:
            for field in ('board', 'parent_board'):
                if field in row and row[field] is not None:
                    rows.append(row[field])
            rows.extend(m["board"] for m in row.get("moves", []))
        if rows:
            parts.append(excluded(np.array(rows, np.int8)))

    for name in SUITES:
        harvest(dataset(name)["decisions"])
    for path in sorted((ROOT / "backgame_ref_positions/benchmark").glob("*.jsonl")):
        with path.open(encoding="utf-8-sig") as f:
            harvest(json.loads(line) for line in f if line.strip())
    return np.unique(np.concatenate(parts))


def encode(boards, context):
    """Mover's post-play boards to opponent-on-roll features. Labels stay mover-relative."""
    ctx = context.copy()
    ctx[:, 1] = np.array([0, 2, 1])[ctx[:, 1]]
    ctx[:, [2, 3]] = context[:, [3, 2]]
    return on_roll(flip(boards), ctx)


def on_roll(boards, ctx):
    import bgbot_cpp as cpp
    if Path(cpp.__file__).resolve().parent != ROOT / "build":
        raise RuntimeError(cpp.__file__)
    cv, ow, a1, _, flags, cap = ctx.T
    can = ((ow != 2) & ((cap == 0) | (cv < cap))
           & ((a1 == 0) | (((flags & 1) == 0) & (a1 > cv))))
    return cpp.encode_dcfn_v4_batch(boards, ctx, can.astype('u1'), False, 1, 320)[0]


def collect(path, count, rng):
    with np.load(path) as raw:
        offs = raw["offsets"]
        n = np.diff(offs)
        assert n.min() >= 2 and n.max() <= 6
        turns = rng.choice(len(n), count, replace=False)
        lens = n[turns]
        idx = (offs[turns, None] + np.arange(6)).clip(max=offs[-1]-1)
        idx = idx[np.arange(6) < lens[:, None]]
        return raw["cand_boards"][idx], raw["mover_eq"][idx], raw["turn_ctx"][turns], lens


def remove_overlap(data, forbidden):
    boards, eq, ctx, lens = data
    hits = np.isin(keys(boards), forbidden)
    keep = ~np.logical_or.reduceat(hits, np.cumsum(lens)-lens)
    mask = np.repeat(keep, lens)
    print("excluded turns", int((~keep).sum()), "retained", int(keep.sum()), flush=True)
    return boards[mask], eq[mask], ctx[keep], lens[keep]


def save(name, data):
    b, eq, ctx, lens = data
    assert np.isfinite(eq).all()
    np.savez(LOCAL / (name + ".npz"), b=b, eq=eq, ctx=ctx, lens=lens)
    print(name, len(lens), len(b), flush=True)


def features(name):
    with np.load(LOCAL / (name + ".npz")) as d:
        b = d["b"]
        ctx = np.repeat(d["ctx"], d["lens"], axis=0)
    out = np.lib.format.open_memmap(LOCAL / (name + ".npy"), "w+", np.float16, (len(b), 320))
    for i in range(0, len(b), 65536):
        sl = slice(i, i+65536)
        out[sl] = encode(b[sl], ctx[sl])
        if not np.isfinite(out[sl]).all():
            raise ValueError(f"invalid features at {i}")
    out.flush()
    print(name, out.shape, flush=True)


if __name__ == "__main__":
    if "--features" not in sys.argv:
        rng = np.random.default_rng(1216)
        forbidden = reference_keys()
        print("reference keys", len(forbidden), flush=True)
        parts = []
        for r in [7, 10]:
            path = LOCAL / f"round{r}.npz"
            print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
            b, eq, ctx, lens = collect(path, 810000, rng)
            cut = lens[:10000].sum()
            parts.append(((b[:cut], eq[:cut], ctx[:10000], lens[:10000]),
                          (b[cut:], eq[cut:], ctx[10000:], lens[10000:])))
        val, train = [[np.concatenate(x) for x in zip(*group)] for group in zip(*parts)]
        val = remove_overlap(val, forbidden)
        save("val", val)
        save("train", remove_overlap(train, np.concatenate([forbidden, excluded(val[0])])))
    if "--split" not in sys.argv:
        features("val")
        features("train")
