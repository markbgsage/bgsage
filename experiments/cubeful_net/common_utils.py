#!/usr/bin/env python3
"""Shared utilities for PC-DOVN experiments:
  - Strict {b, flip(b)} zero-leakage benchmark hash set across all Open Sage benchmarks
    (.json, .json.gz, .jsonl, .jsonl.gz)
  - Exact .pcfn binary writer matching C++ PcfnHeader / PcDovnModel
  - Official Checker + Double + Take PR benchmark scorer matching benchmark_money.py
"""

from __future__ import annotations

import gzip
import json
import os
import struct
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
WT_BGSAGE = EXP_DIR.parent.parent
WT_BUILD = WT_BGSAGE / "build_worktree"
MAIN_BGSAGE = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\bgsage")
CORPUS_DIR = Path(r"D:\BGBotData\stage12_gen2_corpus")
ARTIFACTS_DIR = EXP_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

os.environ["BGBOT_BUILD_DIR"] = str(WT_BUILD)
sys.path.insert(0, str(WT_BUILD))
sys.path.insert(0, str(WT_BGSAGE / "python"))
sys.path.insert(0, str(WT_BGSAGE / "scripts"))

import bgbot_cpp as native
from benchmark_money import BLUNDER_THRESHOLD, TRIVIAL_SPREAD, _is_trivial_cube
from bgsage import batch_checker_play, batch_cube_action
from bgsage.weights import WeightConfigPair

assert Path(native.__file__).resolve().parent == WT_BUILD.resolve(), (
    f"Expected worktree bgbot_cpp in {WT_BUILD}, got {native.__file__}"
)

PCFN_MAGIC = 0x4E464350
VOID26 = np.dtype((np.void, 26))


def resolve_bgsage_path(rel: str) -> Path:
    p_wt = WT_BGSAGE / rel
    if p_wt.exists():
        return p_wt
    return MAIN_BGSAGE / rel


def read_jsonl_gz(p: Path) -> list[dict]:
    with gzip.open(p, "rt", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_benchmark_file(p: Path) -> list[dict]:
    name = p.name.lower()
    if name.endswith(".json.gz"):
        data = json.loads(gzip.decompress(p.read_bytes()).decode("utf-8-sig"))
        return data["decisions"] if isinstance(data, dict) and "decisions" in data else data
    if name.endswith(".jsonl.gz"):
        return read_jsonl_gz(p)
    if name.endswith(".jsonl"):
        return [json.loads(line) for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if name.endswith(".json"):
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        return data["decisions"] if isinstance(data, dict) and "decisions" in data else data
    return []


def flip_boards_np(b: np.ndarray) -> np.ndarray:
    fl = np.empty_like(b)
    fl[:, 0] = b[:, 25]
    fl[:, 25] = b[:, 0]
    fl[:, 1:25] = -b[:, 24:0:-1]
    return fl


def boards_to_void26(b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(b, dtype=np.int8).view(VOID26).ravel()


def build_all_benchmarks_forbidden_void26() -> np.ndarray:
    """Collects {b, flip(b)} for EVERY benchmark position across:
      - money_benchmark/benchmark.json.gz (17,535)
      - match_benchmark/5pt/benchmark.json.gz (18,292)
      - pasko_money_benchmark/benchmark.json.gz (2,556)
      - backgame_ref_positions/benchmark/*.jsonl (all 14+ specialist suites!)
      - cube_vig_population validation + test (6,000 turns -> 20k+30k rule_transfer)
      - logs/cube_vig/validation + benchmark
    Guarantees strict zero physical-board overlap in either orientation.
    """
    boards_list: list[list[int]] = []

    def harvest_records(items: list[dict]):
        for it in items:
            if not isinstance(it, dict):
                continue
            b = it.get("board")
            if isinstance(b, list) and len(b) == 26:
                boards_list.append(b)
            pb = it.get("parent_board")
            if isinstance(pb, list) and len(pb) == 26:
                boards_list.append(pb)
            for m in it.get("moves", []):
                if isinstance(m, dict):
                    mb = m.get("board")
                    if isinstance(mb, list) and len(mb) == 26:
                        boards_list.append(mb)

    for rel in [
        "data/money_benchmark/benchmark.json.gz",
        "data/match_benchmark/5pt/benchmark.json.gz",
        "data/pasko_money_benchmark/benchmark.json.gz",
    ]:
        fp = resolve_bgsage_path(rel)
        if fp.exists():
            harvest_records(load_benchmark_file(fp))

    spec_dir = resolve_bgsage_path("backgame_ref_positions/benchmark")
    if spec_dir.exists():
        for fp in sorted(spec_dir.iterdir()):
            if fp.is_file() and any(fp.name.endswith(ext) for ext in (".jsonl", ".jsonl.gz", ".json", ".json.gz")):
                if "manifest" not in fp.name and "summary" not in fp.name:
                    harvest_records(load_benchmark_file(fp))

    pop_dir = MAIN_BGSAGE / "experiments/cube_vig/artifacts/cube_vig_population_bounded_refresh"
    for sp in ("validation", "test"):
        fp = pop_dir / sp / "draw.jsonl.gz"
        if fp.exists():
            harvest_records(read_jsonl_gz(fp))

    cv_log_dir = MAIN_BGSAGE / "logs/cube_vig"
    for fn in ("validation.jsonl.gz", "benchmark.jsonl.gz"):
        fp = cv_log_dir / fn
        if fp.exists():
            harvest_records(read_jsonl_gz(fp))

    assert len(boards_list) > 100000, f"Unexpectedly few benchmark boards harvested: {len(boards_list)}"
    arr = np.array(boards_list, dtype=np.int8)
    arr_fl = flip_boards_np(arr)
    v_all = np.unique(np.concatenate([boards_to_void26(arr).copy(), boards_to_void26(arr_fl).copy()]))
    return v_all


def is_clean_both_orientations(boards_i8: np.ndarray, forbidden_v: np.ndarray) -> np.ndarray:
    vf = boards_to_void26(boards_i8)
    vr = boards_to_void26(flip_boards_np(boards_i8))
    return (~np.isin(vf, forbidden_v)) & (~np.isin(vr, forbidden_v))


def export_pcfn(
    out_path: Path,
    *,
    routing_mode: int,
    has_score_film: bool,
    canonical_1ply_checker: bool,
    has_race_spline: bool,
    cont_stem_pairs: int,
    cont_globals: int,
    race_stem_pairs: int,
    race_globals: int,
    n_contact_heads: int,
    board_hidden: int,
    hyper_hidden: int,
    film_rank: int,
    film_hidden: int,
    tensors_ordered: list[np.ndarray],
) -> Path:
    flags = (
        (1 if has_score_film else 0)
        | (2 if canonical_1ply_checker else 0)
        | (4 if has_race_spline else 0)
    )
    hdr = struct.pack(
        "<16I",
        PCFN_MAGIC,
        1,
        int(routing_mode),
        int(flags),
        int(cont_stem_pairs),
        int(cont_globals),
        int(race_stem_pairs),
        int(race_globals),
        int(n_contact_heads),
        18,
        16,
        int(hyper_hidden),
        int(board_hidden),
        int(film_rank),
        int(film_hidden),
        0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr)
        for arr in tensors_ordered:
            a = np.ascontiguousarray(arr, dtype=np.float32)
            f.write(a.tobytes())
    return out_path


def score_exact_benchmark(
    decs: list[dict],
    weights: WeightConfigPair,
    *,
    level: str = "1ply",
    vig: str = "branch_net",
    is_match: bool = False,
    n_threads: int = 6,
) -> dict:
    """Exact official scorer matching diag_deep_dive.py / benchmark_money.py (Checker + Double + Take PR,
    plus CF!=CL divergent vs CF==CL aligned checker buckets and owned-cube redouble PR).
    """
    t0 = time.perf_counter()
    chk_idx, chk_inp = [], []
    cub_idx, cub_inp = [], []
    for i, d in enumerate(decs):
        kind = d.get("kind", d.get("decision_type", "checker"))
        if kind == "checker":
            if len(d["moves"]) < 2:
                continue
            chk_idx.append(i)
            inp = dict(
                board=d["board"],
                die1=d["dice"][0],
                die2=d["dice"][1],
                cube_value=d["cube_value"],
                cube_owner=d["cube_owner"],
            )
            if is_match or d.get("away1", 0) > 0:
                inp.update(away1=d["away1"], away2=d["away2"], is_crawford=d.get("is_crawford", False))
            chk_inp.append(inp)
        elif kind == "cube":
            if d["cube_owner"] == "opponent":
                continue
            cub_idx.append(i)
            inp = dict(board=d["board"], cube_value=d["cube_value"], cube_owner=d["cube_owner"])
            if is_match or d.get("away1", 0) > 0:
                inp.update(away1=d["away1"], away2=d["away2"], is_crawford=d.get("is_crawford", False))
            cub_inp.append(inp)

    chk_out = batch_checker_play(chk_inp, eval_level=level, weights=weights, cube_vig=vig, n_threads=n_threads) if chk_inp else []
    cub_out = batch_cube_action(cub_inp, eval_level=level, weights=weights, cube_vig=vig, n_threads=n_threads) if cub_inp else []
    elapsed = time.perf_counter() - t0

    chk_err, chk_n, chk_bl = 0.0, 0, 0
    ro_chk_err, ro_chk_n, filt_chk_err = 0.0, 0, 0
    has_ro_labels = False
    div_err, div_n = 0.0, 0
    aln_err, aln_n = 0.0, 0
    dbl_err, dbl_n, dbl_bl = 0.0, 0, 0
    owned_err, owned_n = 0.0, 0
    tak_err, tak_n, tak_bl = 0.0, 0, 0
    cube_errs_detail = Counter()

    for r_i, i in enumerate(chk_idx):
        d = decs[i]
        moves = d["moves"]
        best_eq = max(m["equity"] for m in moves)
        best_cf_b = tuple(max(moves, key=lambda m: m["equity"])["board"])
        has_cl = all("cubeless_equity" in m and m["cubeless_equity"] is not None for m in moves)
        is_div = False
        if has_cl:
            best_cl_b = tuple(max(moves, key=lambda m: m["cubeless_equity"])["board"])
            is_div = best_cf_b != best_cl_b
        ref_map = {tuple(m["board"]): m for m in moves}
        pick = tuple(chk_out[r_i].moves[0].board)
        picked_ref = ref_map.get(pick)
        if picked_ref is None:
            continue
        err = max(0.0, best_eq - picked_ref["equity"])
        chk_err += err
        chk_n += 1
        if "eval_level" in picked_ref:
            has_ro_labels = True
            if picked_ref["eval_level"] == "Rollout":
                ro_chk_err += err
                ro_chk_n += 1
            else:
                filt_chk_err += err
        if err > BLUNDER_THRESHOLD:
            chk_bl += 1
        if is_div:
            div_err += err
            div_n += 1
        else:
            aln_err += err
            aln_n += 1

    for r_i, i in enumerate(cub_idx):
        d = decs[i]
        nd, dt, dp = d["equity_nd"], d["equity_dt"], d["equity_dp"]
        has_double = d.get("has_double")
        has_take = d.get("has_take")
        if has_double is None:
            has_double = not _is_trivial_cube(nd, dt, dp)
            sh_dbl_ref = bool(d["should_double_ref"]) if "should_double_ref" in d else (min(dt, dp) > nd)
            has_take = sh_dbl_ref and (abs(dt - dp) >= TRIVIAL_SPREAD or bool(d.get("is_beaver")))
        res = cub_out[r_i]
        if has_double:
            opt = max(nd, min(dt, dp))
            act = min(dt, dp) if res.should_double else nd
            err = max(0.0, opt - act)
            dbl_err += err
            dbl_n += 1
            if d.get("cube_owner") == "player":
                owned_err += err
                owned_n += 1
            if err > BLUNDER_THRESHOLD:
                dbl_bl += 1
                cube_errs_detail["false_double_blunder" if res.should_double else "missed_double_blunder"] += 1
            elif err > 1e-6:
                cube_errs_detail["false_double_err" if res.should_double else "missed_double_err"] += 1
        if has_take:
            opt_t = min(dt, dp)
            act_t = dt if res.should_take else dp
            err = max(0.0, act_t - opt_t)
            tak_err += err
            tak_n += 1
            if err > BLUNDER_THRESHOLD:
                tak_bl += 1
                cube_errs_detail["wrong_take_blunder" if res.should_take else "wrong_pass_blunder"] += 1
            elif err > 1e-6:
                cube_errs_detail["wrong_take_err" if res.should_take else "wrong_pass_err"] += 1

    tot_err = chk_err + dbl_err + tak_err
    tot_n = chk_n + dbl_n + tak_n
    cub_n = dbl_n + tak_n
    cub_err = dbl_err + tak_err
    pr = lambda e, n: (e / n) * 500.0 if n > 0 else 0.0
    return dict(
        total_pr=pr(tot_err, tot_n),
        pr_rollout_graded=pr(ro_chk_err + cub_err, ro_chk_n + cub_n) if has_ro_labels else None,
        rollout_grade_pct=(100.0 * ro_chk_n / max(1, chk_n)) if has_ro_labels else None,
        filter_graded_mass_pct=(100.0 * filt_chk_err / max(1e-12, tot_err)) if has_ro_labels and tot_err > 0 else None,
        checker_pr=pr(chk_err, chk_n),
        checker_div_pr=pr(div_err, div_n),
        checker_aln_pr=pr(aln_err, aln_n),
        cube_pr=pr(cub_err, cub_n),
        double_pr=pr(dbl_err, dbl_n),
        take_pr=pr(tak_err, tak_n),
        owned_double_pr=pr(owned_err, owned_n),
        blunders=chk_bl + dbl_bl + tak_bl,
        chk_blunders=chk_bl,
        cub_blunders=dbl_bl + tak_bl,
        details=dict(cube_errs_detail),
        counts=dict(total=tot_n, checker=chk_n, div=div_n, double=dbl_n, take=tak_n, owned=owned_n),
        elapsed_s=elapsed,
    )
