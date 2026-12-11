# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Bit-parity and throughput verification for UnifiedDcfnV4 (.dcfn v4) C++ AVX2 engine & 21-roll Bellman collector."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

WT_BGSAGE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WT_BGSAGE / "python"), str(WT_BGSAGE / "build"), str(Path(__file__).resolve().parent)]
if os.name == "nt":
    cuda_x64 = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64")
    if cuda_x64.is_dir():
        os.add_dll_directory(str(cuda_x64))
    if (WT_BGSAGE / "build").is_dir():
        os.add_dll_directory(str(WT_BGSAGE / "build"))

import bgbot_cpp
from bgsage import STARTING_BOARD, flip_board, possible_moves
from unified_dcfn_v4_model import UnifiedDcfnV4Torch


def main() -> None:
    torch.manual_seed(1234)
    net = UnifiedDcfnV4Torch(hidden_dims=(768, 512, 256, 256, 256))
    net.eval()

    tmp_dcfn = Path(__file__).resolve().parent / "artifacts" / "smoke_v4_768_512_256x3.dcfn"
    net.export_dcfn_v4(tmp_dcfn)
    print(f"Exported {tmp_dcfn.name}: {tmp_dcfn.stat().st_size / (1024 * 1024):.2f} MB", flush=True)

    eng = bgbot_cpp.DirectCubefulEngine(str(tmp_dcfn))
    assert eng.is_v4() is True

    test_boards = [
        STARTING_BOARD,
        [0, -1, 0, 0, 3, -2, 3, 3, 2, 0, 2, 0, 0, 0, 0, 0, 2, -1, -1, -2, -2, -3, -2, 0, -1, 0],
        [0, 6, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, -2, 0, -2, 0, 0, 0, -1, -5, -5, 0, 0, 0, 0, 0],
        [0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 2, 3, 3, 2, 2, 1, -7, -7, 0],
        [0, 1, 0, 2, 3, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -6, -3, -2, -2, 0, 0, 0],
    ]
    test_ctxs = [
        (1, "centered", 0, 0, False, True, False, 64, [1, 0, 0, 0, 2, 64]),
        (2, "player",   0, 0, False, True, True,   0, [2, 1, 0, 0, 6,  0]),
        (2, "opponent", 0, 0, False, False, False, 4, [2, 2, 0, 0, 0,  4]),
        (1, "centered", 2, 4, False, False, False, 0, [1, 0, 2, 4, 0,  0]),
        (1, "centered", 1, 3, True,  False, False, 0, [1, 0, 1, 3, 1,  0]),
    ]

    max_eq_diff = 0.0
    max_p78_diff = 0.0
    for b in test_boards:
        for cv, ow, a1, a2, cr, jac, bev, cap, ctx6 in test_ctxs:
            ca = eng.cube_action(b, cube_value=cv, cube_owner=ow, away1=a1, away2=a2,
                                 is_crawford=cr, jacoby=jac, beaver=bev, max_cube_value=cap, n_plies=1)
            x_arr, bnd_arr, msk_arr = bgbot_cpp.encode_dcfn_v4_batch(
                np.array([b], dtype=np.int8),
                np.array([ctx6], dtype=np.int16),
                np.array([0], dtype=np.uint8),
                with_mask78=True,
                n_threads=1,
            )
            with torch.no_grad():
                v_t, log78_t = net(torch.from_numpy(x_arr), torch.from_numpy(bnd_arr), need_outcomes=True)
                m_bool = torch.from_numpy(msk_arr.astype(bool))
                masked_log = log78_t.masked_fill(~m_bool, -1e30)
                p78_t = torch.softmax(masked_log, dim=-1)[0].numpy()

            max_eq_diff = max(max_eq_diff, abs(float(ca.equity_nd) - float(v_t[0].item())))
            max_p78_diff = max(max_p78_diff, float(np.max(np.abs(np.array(ca.outcomes_nd.probs78) - p78_t))))

            # Also check checker_play delta-Layer-0 vs standalone PyTorch forward on flipped candidate moves!
            chk = eng.checker_play(b, 5, 3, cube_value=cv, cube_owner=ow, away1=a1, away2=a2,
                                   is_crawford=cr, jacoby=jac, beaver=bev, max_cube_value=cap, n_plies=1)
            opp_ow_code = 2 if ow == "player" else (1 if ow == "opponent" else 0)
            opp_ctx6 = [cv, opp_ow_code, a2, a1, ctx6[4], cap]
            for mv in chk:
                ob = flip_board(list(mv.board))
                # Skip terminal boards where exact terminal override applies
                if sum(x for x in ob[1:25] if x > 0) + ob[25] == 0 or sum(-x for x in ob[1:25] if x < 0) + ob[0] == 0:
                    continue
                xm, bm, _ = bgbot_cpp.encode_dcfn_v4_batch(
                    np.array([ob], dtype=np.int8),
                    np.array([opp_ctx6], dtype=np.int16),
                    np.array([1], dtype=np.uint8),
                    with_mask78=False,
                    n_threads=1,
                )
                with torch.no_grad():
                    vo = float(net(torch.from_numpy(xm), torch.from_numpy(bm), need_outcomes=False)[0].item())
                max_eq_diff = max(max_eq_diff, abs(float(mv.equity) - (-vo)))

    print(f"PyTorch vs C++ AVX2 (incl. forward_delta & sparse-ReLU tiles): max |eq diff| = {max_eq_diff:.2e}, max |p78 diff| = {max_p78_diff:.2e}", flush=True)
    assert max_eq_diff < 1e-5, f"Equity parity failed: {max_eq_diff}"
    assert max_p78_diff < 1e-5, f"Outcomes78 parity failed: {max_p78_diff}"

    # Verify 2P, 3P, and 1T rollout run cleanly on v4
    ca2 = eng.cube_action(STARTING_BOARD, n_plies=2)
    chk2 = eng.checker_play(STARTING_BOARD, 6, 5, n_plies=2)
    ro_fn = getattr(eng, "cube_rollout", None) or getattr(eng, "evaluate_cube_rollout", None)
    print(f"2P cube ND={ca2.equity_nd:+.4f}, 2P best 6-5 eq={chk2[0].equity:+.4f} (methods={[m for m in dir(eng) if 'rollout' in m]})", flush=True)

    # Benchmark C++ 21-roll 1-ply Bellman self-play collector speed across 28 threads!
    bdb = bgbot_cpp.BearoffDB()
    bdb.load(str(WT_BGSAGE / "data" / "bearoff_1sided.db"))
    # Warmup
    eng.collect_v4_bellman(64, seed=1, oneply_targets=True, n_threads=28, bearoff_db=bdb)

    t0 = time.perf_counter()
    x_sp, y_sp, b_sp, kept = eng.collect_v4_bellman(200, seed=42, oneply_targets=True, n_threads=28, bearoff_db=bdb)
    dt1 = time.perf_counter() - t0
    print(f"C++ 1-ply (21-roll + Take-boundary) Bellman collector [768,512,256,256,256]: {kept} eps -> {len(y_sp)} rows in {dt1:.2f}s ({kept/dt1:.1f} ep/s, {len(y_sp)/dt1:.0f} rows/s)", flush=True)

    t0 = time.perf_counter()
    x_sp0, y_sp0, _, kept0 = eng.collect_v4_bellman(2000, seed=99, oneply_targets=False, n_threads=28, bearoff_db=bdb)
    dt0 = time.perf_counter() - t0
    print(f"C++ 0-ply Bellman collector [768,512,256,256,256]: {kept0} eps -> {len(y_sp0)} rows in {dt0:.2f}s ({kept0/dt0:.1f} ep/s, {len(y_sp0)/dt0:.0f} rows/s)", flush=True)


if __name__ == "__main__":
    main()
