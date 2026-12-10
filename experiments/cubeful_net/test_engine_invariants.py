#!/usr/bin/env python3
"""Unit & algebraic invariant smoke tests for the worktree PC-DOVN C++ AVX2 engine."""

from __future__ import annotations

import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
WT_BGSAGE = EXP_DIR.parent.parent
WT_BUILD = WT_BGSAGE / "build_worktree"

os.environ["BGBOT_BUILD_DIR"] = str(WT_BUILD)
sys.path.insert(0, str(WT_BUILD))
sys.path.insert(0, str(WT_BGSAGE / "python"))

import bgbot_cpp as native
from bgsage import BgBotAnalyzer, batch_checker_play, batch_cube_action
from bgsage.weights import WeightConfigPair

assert Path(native.__file__).resolve().parent == WT_BUILD.resolve(), f"Wrong binary: {native.__file__}"
print(f"[OK] Loaded worktree bgbot_cpp: {native.__file__}")

# 1. Test Post-25-Away Analytic MET Continuation vs Legacy Clamping
native.set_analytic_long_met(False)
mwc_win_old = native.get_met_after(27, 27, 1, True, False)
mwc_lose_old = native.get_met_after(27, 27, 1, False, False)
eq_old = native.mwc2eq(0.55, 27, 27, 1, False)

native.set_analytic_long_met(True)
mwc_win_new = native.get_met_after(27, 27, 1, True, False)
mwc_lose_new = native.get_met_after(27, 27, 1, False, False)
eq_new = native.mwc2eq(mwc_win_new, 27, 27, 1, False)

assert mwc_win_old == mwc_lose_old == 0.5 and eq_old == 0.0, "Expected legacy clamp degeneracy at 27a-27a"
assert mwc_win_new > 0.52 and mwc_lose_new < 0.48 and abs(mwc_win_new + mwc_lose_new - 1.0) < 1e-6
assert abs(eq_new - 1.0) < 1e-5
for a1 in [1, 2, 5, 12, 25, 28, 35]:
    for a2 in [1, 3, 10, 25, 26, 29, 40]:
        m12 = native.get_met(a1, a2, False)
        m21 = native.get_met(a2, a1, False)
        assert abs((m12 + m21) - 1.0) < 1e-5, f"Antisymmetry broken at ({a1},{a2}): {m12} + {m21}"
    # Strict monotonicity across 24 -> 25 -> 26 -> 27
    vals = [native.get_met(a1, k, False) for k in (24, 25, 26, 27, 28)]
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)), f"Non-monotone row a1={a1}: {vals}"
print(f"[OK] Analytic post-25-away MET verified: 27a-27a win_mwc={mwc_win_new:.5f} (legacy was {mwc_win_old:.5f}, eq=0.0)")

# 2. Test zero-residual .pcfn file loading + exact algebraic invariants (dead cube, bounds, extract_post_h0_g44)
w12 = WeightConfigPair.from_model("stage12")
with tempfile.TemporaryDirectory() as td:
    pcfn_path = Path(td) / "zero_test.pcfn"
    # Header: magic=0x4E464350, ver=1, routing=0, flags=1|2|4=7, sc=160, gc=44, sr=64, gr=6, nh=20, psi=18, k=16, hh=128, bh=32, fr=8, fh=64, res=0
    hdr = struct.pack("<16I", 0x4E464350, 1, 0, 7, 160, 44, 64, 6, 20, 18, 16, 128, 32, 8, 64, 0)
    d_c, d_r = 204, 70
    n_floats = (
        (18 * 64 + 64 + 64 * 8 + 8 + 8 * d_c * 6 + 8 * 6)  # score film
        + (d_c * 32 + 32 + 32 * 16 + 16 + 32 * 8 + 8)      # contact board basis
        + (d_r * 16 + 16 + 16 * 16 + 16)                   # race board basis
        + (18 * 128 + 128 + 128 * 128 + 128 + 128 * 145 + 145 + 128 * 145 + 145)  # hypernet
    )
    with open(pcfn_path, "wb") as f:
        f.write(hdr)
        f.write(np.zeros(n_floats, dtype=np.float32).tobytes())

    w_pc = WeightConfigPair(paths=list(w12.paths) + [str(pcfn_path)], hiddens=[64, 160], strategy_type="hybrid_funnel")
    strat = native.HybridFunnelStrategy(w_pc.paths, w_pc.hiddens, "branch_net")
    assert strat.has_pc_dovn()

    start_board = [0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5, 5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0]
    cf, rf, irc = strat.extract_post_h0_g44(np.array([start_board], dtype=np.int8))
    assert cf.shape == (1, 204) and rf.shape == (1, 70) and not bool(irc[0])

    # Dead cube zero-vig check (Crawford, DMP, cap=1)
    res_craw = batch_cube_action(
        [dict(board=start_board, cube_value=1, cube_owner="centered", away1=1, away2=4, is_crawford=True)],
        weights=w_pc, cube_vig="branch_net", n_threads=1
    )[0]
    assert abs(res_craw.equity_nd - res_craw.cubeless_equity) < 1e-6, f"Dead Crawford vig!=0: {res_craw}"

    res_dmp = batch_cube_action(
        [dict(board=start_board, cube_value=1, cube_owner="centered", away1=1, away2=1, is_crawford=False)],
        weights=w_pc, cube_vig="branch_net", n_threads=1
    )[0]
    assert abs(res_dmp.equity_nd - res_dmp.cubeless_equity) < 1e-6, f"Dead DMP vig!=0: {res_dmp}"

    # Check 1P, 2P (with bifurcation=2), and 2T truncated rollout end-to-end execution
    chk_1p = batch_checker_play(
        [dict(board=start_board, die1=3, die2=1, cube_value=1, cube_owner="centered", away1=2, away2=4)],
        weights=w_pc, cube_vig="branch_net", n_threads=1
    )[0]
    assert len(chk_1p.moves) > 0

    native.set_nply_bifurcation_policy(2, 0.003)
    a2 = BgBotAnalyzer(eval_level="2ply", weights=w_pc, cube_vig="branch_net")
    cd2 = a2.cube_action(board=start_board, cube_value=1, cube_owner="centered", away1=3, away2=4)
    assert -1.5 <= cd2.optimal_equity <= 1.5
    native.set_nply_bifurcation_policy(0, 0.003)

    at2 = BgBotAnalyzer(eval_level="truncated2", n_trials=36, weights=w_pc, cube_vig="branch_net")
    cd_2t = at2.cube_action(board=start_board, cube_value=1, cube_owner="centered", away1=2, away2=4)
    assert -1.5 <= cd_2t.optimal_equity <= 1.5

print("[OK] All PC-DOVN C++ AVX2 invariants (1P, 2P bifurcated, 2T active rollout, dead-cube identities) passed!")
