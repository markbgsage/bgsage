"""Accuracy only. Grade legal moves in generation order and both cube decisions."""
import argparse
import json
import numpy as np
from prepare import LOCAL, SUITES, dataset, encode
import bgbot_cpp as cpp
import benchmark_money as money
import benchmark_match as match


def context(d):
    return [d["cube_value"], ("centered", "player", "opponent").index(d["cube_owner"]),
            d.get("away1", 0), d.get("away2", 0),
            int(d["is_crawford"]) if "away1" in d else 6, 0]


def prepare(name):
    ds = dataset(name)
    api = match if name == "match" else money
    baseline = api.SageBot(eval_level="1ply", model="stage13", parallel_threads=1)
    print(name, ds["meta"]["rereferenced"], "stage13", flush=True)
    boards, contexts, lengths, regrets, baseline_errors, plans, cubes = [], [], [], [], [], [], []
    for d in ds["decisions"]:
        scored = api._score_entry(baseline, d)
        if scored is None:
            raise ValueError(f"missing S13 reference {d['key']}")
        if d["kind"] != "checker":
            cubes.append(scored)
            continue
        legal = cpp.possible_moves(d["board"], *d["dice"])
        reference = {tuple(m["board"]): m["equity"] for m in d["moves"]}
        if set(map(tuple, legal)) != set(reference):
            raise ValueError(f"legal move mismatch {d['key']} {len(legal)} {len(reference)}")
        best = d["moves"][0]["equity"]
        boards.extend(legal)
        contexts.extend([context(d)] * len(legal))
        regrets.extend(max(0, best-reference[tuple(b)]) for b in legal)
        lengths.append(len(legal))
        plans.append(d["game_plan"])
        baseline_errors.append(scored["scored"][0]["error"])
    cube = money._aggregate(cubes)
    assert len(lengths) + cube["n_cube"] == ds["meta"]["n_decisions"]
    b = np.array(boards, np.int8)
    c = np.array(contexts, np.int16)
    out = np.lib.format.open_memmap(LOCAL / f"{name}.npy", "w+", np.float16, (len(b), 320))
    for i in range(0, len(b), 65536):
        sl = slice(i, i+65536)
        out[sl] = encode(b[sl], c[sl])
    out.flush()
    np.savez(LOCAL / f"{name}.npz", lens=lengths, regret=regrets, s13=baseline_errors,
             plans=plans, cube_n=cube["n_cube"], cube_err=cube["cube_error"])
    print(name, len(lengths), len(b), "complete", flush=True)


def report(name, arm, d, errors, cube=None):
    base = d["s13"]
    cube_n, cube_err = int(d["cube_n"]), float(d["cube_err"])
    if cube is not None:
        assert cube[0] == cube_n
        cube_err = cube[1]
    n = len(errors)+cube_n
    row = dict(suite=name, arm=arm, n=n, n_checker=len(errors),
               total_pr=float(500*(errors.sum()+cube_err)/n),
               checker_pr=float(500*errors.mean()), cube_pr=500*cube_err/cube_n,
               delta_vs_s13=float(500*((errors-base).sum()+cube_err-float(d["cube_err"]))/n),
               checker_blunders=int((errors > money.BLUNDER_THRESHOLD).sum()))
    row["plans_checker"] = {}
    plans = d["plans"]
    for plan in np.unique(plans):
        sub = errors[plans == plan]
        row["plans_checker"][str(plan)] = [len(sub), float(500*sub.mean())]
    print(json.dumps(row), flush=True)
    return row


def pick(scores, lens):
    starts = np.cumsum(lens)-lens
    peaks = np.maximum.reduceat(scores, starts)
    # Stable tie breaking, entirely independent of reference sort order.
    return np.minimum.reduceat(np.where(scores == np.repeat(peaks, lens),
                                       np.arange(len(scores)), len(scores)), starts)


def score(args):
    import torch
    from model import Scorer
    from cube import cube_net, error
    torch.set_num_threads(1)
    results = []
    for name in (["unlimited"] if args.tag == "reply" else SUITES):
        with np.load(LOCAL / f"{name}.npz") as d:
            results.append(report(name, "s13", d, d["s13"]))
            inputs = torch.from_numpy(np.load(LOCAL / f"{name}.npy", mmap_mode="c"))
            for arm in args.arms:
                ck = torch.load(LOCAL / f"{args.tag}_{arm}.pt", map_location="cpu", weights_only=True)
                if args.tag == "reply":
                    from reply_model import ReplyScorer
                    net = ReplyScorer()
                else:
                    net = Scorer()
                net.load_state_dict(ck["weights"])
                net.cuda().eval()
                with torch.no_grad():
                    s = torch.cat([net(x.cuda().float())[0] for x in inputs.split(32768)]).cpu().numpy()
                assert np.isfinite(s).all()
                errors = d["regret"][pick(s, d["lens"])]
                cube = None
                if not args.s13_cube:
                    cn = cube_net(args.tag)
                    cn.load_state_dict(torch.load(LOCAL / f"{args.tag}_{arm}_cube.pt",
                                                  map_location="cpu", weights_only=True))
                    with np.load(LOCAL / f"{name}_cube.npz") as data, torch.no_grad():
                        values = cn.eval().cuda()(torch.from_numpy(data["x"]).cuda().float())[0]
                        cube = error(values.cpu().numpy(), data["refs"])
                row = report(name, arm, d, errors, cube)
                row["cube"] = "s13" if args.s13_cube else arm
                row["step"] = ck["step"]
                results.append(row)
    mode = "s13cube" if args.s13_cube else "full"
    (LOCAL / f"{args.tag}_{mode}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--s13-cube", action="store_true")
    parser.add_argument("--tag", default="run")
    parser.add_argument("--arms", nargs="+", default=["jepa", "control"])
    args = parser.parse_args()
    if args.prepare:
        for name in SUITES:
            prepare(name)
    else:
        score(args)
