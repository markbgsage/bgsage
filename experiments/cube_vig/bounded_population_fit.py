"""Refit the locked 10k recipes on BGSage's bounded S11 probability features."""
import json
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ORIGINAL = REPO/"logs/cube_vig_population_large"
OUT = REPO/"logs/cube_vig_population_bounded"
NATIVE_SHA = "e5644b535320afbfec6ab1b7f2248d615e22af30caa3714e2470bf6ab2ac44c6"
NATIVE_FILE = "bgbot_cpp.cp314-win_amd64.pyd"
os.environ["BGSAGE_BUILD_DIR"] = str(OUT/"native")


def copy_verified(source, target, expected):
    from hashlib import file_digest

    def checksum(path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    if target.exists():
        if checksum(target) != expected:
            raise ValueError(f"Existing frozen input differs: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial")
    shutil.copyfile(source, tmp)
    if checksum(tmp) != expected:
        raise ValueError(f"Input differs from the reference lock: {source}")
    tmp.replace(target)


if __name__ == "__main__":
    original_lock = json.loads((ORIGINAL/"models/lock.json").read_bytes())
    copy_verified(REPO/"build"/NATIVE_FILE, OUT/"native"/NATIVE_FILE, NATIVE_SHA)
    # Test labels stay in the scoring workspace. Feature extraction and
    # predictions use test positions only and never open their responses.
    for split, digest in original_lock["draw_sha256"].items():
        path = Path(split)/"draw.jsonl"
        copy_verified(ORIGINAL/path, OUT/path, digest)
    for split in ("train", "validation"):
        path = Path(split)/"labels/labels.jsonl"
        copy_verified(ORIGINAL/path, OUT/path, original_lock["label_sha256"][split])

    from large_population_fit import PLAN_FILE, lock, sha, threadpool_limits
    if sha(PLAN_FILE) != original_lock["plan_sha256"]:
        raise ValueError("The prespecified model or hyperparameter grid changed")
    with threadpool_limits(1):
        lock(OUT, native_sha=NATIVE_SHA, previous_run=ORIGINAL)
