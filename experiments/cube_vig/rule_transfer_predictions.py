"""Freeze static and exhaustive next-roll Janowski transfers of the S11 branch network.

Build rule_transfer_lookahead.cpp against bgbot_lib and the CPU stub, then run
this script from the engine checkout with --kernel PATH. Uses only source draws,
the pre-existing frozen money forecasts, and the engine assets.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.setdefault("BGSAGE_BUILD_DIR", str(ROOT/"build"))
from features import OWNERS, _limits, _outcome_limits, _settlement, native
from bgsage.weights import WeightConfig, bearoff_db_path

FROZEN = ROOT/"logs/cube_vig_population_bounded_refresh"
OUT = ROOT/"logs/cube_vig_rule_transfer/predictions"
SETTINGS = (("money_on", 0, 0), ("money_off", 0, 0), ("match_2_4", 2, 4),
            ("match_5_3", 5, 3), ("match_3_7", 3, 7))
SPLITS = ("test", "validation", "train")
OWNER_NUM = {"centered": 0, "player": 1, "opponent": 2}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def read(path):
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def write_kernel_input(path, states):
    w = WeightConfig.from_model("stage11r")
    with path.open("w", encoding="utf-8") as f:
        print(bearoff_db_path(), len(w.weight_paths_list), sep="\n", file=f)
        for n, p in zip(w.hidden_sizes_list, w.weight_paths_list, strict=True):
            print(n, p, file=f)
        for board, stake, owner in states:
            print(stake, OWNER_NUM[owner], *board, file=f)


def cubeless(probs, a1, a2, stake):
    if not a1:
        return native.cubeless_equity(probs)
    mwc = native.cubeless_mwc(probs, a1, a2, stake, False)
    return native.mwc2eq(mwc, a1, a2, stake, False)


def original_stake(eq, a1, a2, stake):
    if not a1:
        return 2 * eq
    mwc = native.eq2mwc(eq, a1, a2, 2*stake, False)
    return native.mwc2eq(mwc, a1, a2, stake, False)


def decide(nd, dt, legal, beavers, cl):
    beaver = beavers and dt < 0
    effective = 2 * dt if beaver else dt
    offer = min(1., effective)
    double = legal and offer > nd
    cf = offer if double else nd
    return dict(nd=nd, dt=dt, cf=cf, vig=cf-cl, double=double,
                take=(not legal or effective <= 1.), beaver=bool(beaver))


def dead(owner, stake, a1, a2):
    return bool(a1 and (owner == "opponent" or a1 <= stake)
                and (owner == "player" or a2 <= stake))


def predictions(row, frozen, values):
    probs, now, later = values[:5], values[5:15], values[15:25]
    assert len(values) == 25 and frozen["id"] == row["id"]
    board, stake, owner = row["board"], row["cube_value"], row["owner"]
    limit = _outcome_limits(board)
    base = frozen["models"]["branch_net"]
    anchors = (base["nd"], base["dt"]/2)
    exact = frozen["exact"]
    if abs(native.cubeless_equity(probs) - frozen["raw_cubeless"]) > 3e-6:
        raise ValueError(f"Wrong canonical probabilities: {row['id']}")
    for k, (scenario, a1, a2) in enumerate(SETTINGS):
        jacoby = beavers = k == 0
        legal = (owner != "opponent" and (not a1 or
                 native.can_double_match(a1, a2, stake, OWNERS[owner], False)))
        branches = {"static": [], "roll21": [], "janowski": [], "janowski21": []}
        for b, (branch_owner, branch_stake) in enumerate(((owner, stake), ("opponent", 2*stake))):
            cl = cubeless(probs, a1, a2, branch_stake)
            if exact:
                cl = _settlement(int(frozen["cubeless"]), branch_stake, a1, a2, False)
            if b == 0:
                root_cl = cl
            centered_jacoby = branch_owner == "centered" and jacoby
            _, _, lo, hi, *_ = _limits(limit, 0, branch_stake, branch_owner, a1, a2,
                                         False, centered_jacoby, cl)
            if exact:
                lo = hi = (1. if centered_jacoby else cl)
            for model, source in (("static", now), ("roll21", later),
                                  ("janowski", now), ("janowski21", later)):
                target = source[2*k+b]
                if model in ("static", "roll21"):
                    val = anchors[b] + (target - source[b])
                    val = min(hi, max(lo, val))
                else:
                    # Uncorrected native controls, with the same exact/dead shortcut.
                    val = lo if lo == hi else target
                branches[model].append(original_stake(val,a1,a2,stake) if b else val)
        out = dict(id=row["id"], group=row["group"], split=row["split"], scenario=scenario,
                   state=row["sampling_state_id"], cube_value=stake, owner=owner, cl_1p=root_cl,
                   race=frozen["race"], can_offer=bool(legal), nd_dead=dead(owner, stake, a1,a2),
                   take_dead=dead("opponent", 2*stake,a1,a2), exact=exact)
        for model, (nd, dt) in branches.items():
            out[model] = decide(nd, dt, legal, beavers, root_cl)
        if k == 0 and any(abs(base[field] - out["static"][field]) > 3e-6 for field in ("nd","dt","vig","cf")):
            raise ValueError(f"Reference fit failed to cancel: {row['id']}")
        yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--split", choices=SPLITS, action="append")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for split in args.split or SPLITS:
        draw_path = FROZEN/split/"draw.jsonl"
        base_path = FROZEN/"models"/(split+"_predictions.jsonl")
        rows, forecasts = read(draw_path), read(base_path)
        keys = [(tuple(r["board"]), r["cube_value"], r["owner"]) for r in rows]
        states = dict.fromkeys(keys)
        path = args.output/(split+".in")
        raw_path = args.output/(split+".raw")
        write_kernel_input(path, states)
        subprocess.run([str(args.kernel.resolve()), str(path), str(raw_path), str(args.threads)], check=True)
        with raw_path.open() as f:
            by_state = dict(zip(states, (list(map(float,line.split())) for line in f), strict=True))
        out_path = args.output/(split+".jsonl")
        temp = out_path.with_suffix(".partial")
        with temp.open("w", encoding="utf-8", newline="\n") as f:
            for r, forecast, key in zip(rows, forecasts, keys, strict=True):
                for prediction in predictions(r, forecast, by_state[key]):
                    print(encode(prediction), file=f)
        temp.replace(out_path)
        meta = dict(turns=len(rows), distinct_states=len(states), rows=len(rows)*len(SETTINGS),
                    draw_sha256=sha(draw_path), base_sha256=sha(base_path), predictions_sha256=sha(out_path),
                    script_sha256=sha(Path(__file__)), kernel_source_sha256=sha(HERE/"rule_transfer_lookahead.cpp"),
                    kernel_sha256=sha(args.kernel), raw_sha256=sha(raw_path))
        out_path.with_suffix(".lock.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
        print(split, encode(meta), flush=True)


if __name__ == "__main__":
    main()
