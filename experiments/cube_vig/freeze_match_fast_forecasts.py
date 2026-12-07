"""Freeze held-out 1P match forecasts from the selected Python parameters."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from match_fast_features import DATA, FORECAST, NAMES, RUN, lines, native
from match_fast_fit import add_board, predict

HERE = Path(__file__).resolve().parent
DEST = HERE / "artifacts_match_fast"


def freeze(model_path, feature_path, destination):
    model_bytes = model_path.read_bytes()
    model = json.loads(model_bytes)
    with np.load(feature_path) as bundle:
        x, m = bundle["x"], bundle["meta"]
    extra = [int(name.removeprefix("board_")) for name in model["names"][len(NAMES):]]
    if extra:
        x = add_board(x, m, "test", extra)
    with threadpool_limits(1):
        branch = predict(model, x, m)

    draw = lines(DATA / "test/draw.jsonl.gz")
    rows = [r for r in lines(FORECAST / "test.jsonl.gz") if r["scenario"].startswith("match_")]
    outputs = []
    for i, row in enumerate(rows):
        meta = m[2*i]
        source = draw[int(meta[10])]
        a, b = int(meta[11]), int(meta[12])
        assert row["id"] == source["id"] and row["scenario"] == f"match_{a}_{b}"
        assert meta[8] == 0 and m[2*i+1,8] == 1
        nd, take = map(float, branch[2*i:2*i+2])
        stake = row["cube_value"]
        mwc = native.eq2mwc(take, a, b, 2*stake, False)
        dt = native.mwc2eq(mwc, a, b, stake, False)
        legal = bool(meta[5])
        offer = legal and min(dt, 1.) > nd
        cf = min(dt, 1.) if offer else nd
        forecast = dict(nd=nd, dt=dt, cf=cf, vig=cf-row["cl_1p"],
                        double=offer, take=not legal or dt <= 1., beaver=False)
        outputs.append(dict(id=row["id"], state=row["state"], scenario=row["scenario"], model=forecast))
    payload = "".join(json.dumps(r, separators=(",",":"), allow_nan=False)+"\n" for r in outputs).encode()
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "match_fast_test.jsonl.gz").write_bytes(gzip.compress(payload, mtime=0))
    lock = dict(rows=len(outputs), model_sha256=hashlib.sha256(model_bytes).hexdigest(),
                predictions_sha256=hashlib.sha256(payload).hexdigest())
    (destination / "match_fast_test.lock.json").write_text(json.dumps(lock, indent=2)+"\n",
                                                             encoding="utf8", newline="\n")
    return lock


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEST/"selected_model.json")
    p.add_argument("--features", type=Path, default=RUN/"test_features.npz")
    p.add_argument("--output", type=Path, default=DEST)
    args = p.parse_args()
    print(freeze(args.model, args.features, args.output))
