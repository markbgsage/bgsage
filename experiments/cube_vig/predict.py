"""Apply the frozen research estimators to a JSONL file of unlabeled positions."""
import argparse
import json
from pathlib import Path
import pickle

from benchmark import DEFAULT_RUN
from features import build_features
from jump_model import predict as predict_jump


def predict(rows, run):
    f = build_features(rows)
    with (run / "models.pkl").open("rb") as stream:
        fits = pickle.load(stream)
    preds = {name: obj.predict(rows, f) for name, obj in fits.items()}
    preds["jump"] = predict_jump(rows, f, json.loads((run / "jump.json").read_text()))
    preds["janowski"] = f["baseline"]
    for i, row in enumerate(rows):
        yield {"id": row["id"], "cubeless": float(f["cubeless"][i]),
               "models": {m: {"vig": float(cf[i] - f["cubeless"][i]), "cubeful": float(cf[i])}
                          for m, cf in preds.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(s) for s in stream if s.strip()]
    for row in predict(rows, args.run):
        print(json.dumps(row, allow_nan=False))

