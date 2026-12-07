"""Check frozen files and reconstruct held-out predictions from unlabeled boards."""
import argparse
import gzip
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import sklearn
import torch

from benchmark import DEFAULT_RUN, HERE, dump, sha
from predict import predict


def run_checks(run):
    frozen = json.loads((run / "fit.json").read_text())["artifacts"]
    assert all(sha(run / name) == h for name, h in frozen.items())
    manifest = json.loads((run / "dataset_manifest.json").read_text())
    for pack in manifest["split_files"].values():
        assert sha(run / pack["file"]) == pack["sha256"]
    rng = np.random.default_rng(541013)
    with gzip.open(run / "benchmark.jsonl.gz", "rt", encoding="utf-8") as s:
        bench = [json.loads(line) for line in s]
    indices = list(rng.choice(len(bench), 64, replace=False))
    # Cover infrequent branch/owner/rule combinations deliberately.
    found = set()
    for i, r in enumerate(bench):
        key = (r["kind"], r["owner"], int(bool(r["away1"])), r["is_crawford"])
        if key not in found:
            indices.append(i)
            found.add(key)
    subset = [bench[i] for i in sorted(set(indices))]
    fields = ["id", "board", "perspective", "parent_board", "owner", "cube_value",
              "away1", "away2", "is_crawford", "jacoby", "beaver"]
    preds = list(predict([{k:r[k] for k in fields} for r in subset], run))
    targets = {r["id"] for r in preds}
    with (run / "test_predictions.jsonl").open() as s:
        reference = {r["id"]:r for line in s if (r := json.loads(line))["id"] in targets}
    max_error = max(abs(ref - reference[r["id"]]["vig"][name])
                    for r in preds for name, data in r["models"].items()
                    for ref in [data["vig"]])
    assert max_error < 3e-6, max_error
    result = {"matched_cases":len(preds), "max_vig_discrepancy":max_error,
              "test_sha256":sha(run/"test_predictions.jsonl"),
              "versions":{"python":platform.python_version(), "numpy":np.__version__,
              "scipy":scipy.__version__, "torch":torch.__version__, "scikit_learn":sklearn.__version__},
              "source_sha256": {p.name:sha(p) for p in sorted(HERE.glob("*.py"))}}
    dump(run/"verification.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    run_checks(p.parse_args().run)

