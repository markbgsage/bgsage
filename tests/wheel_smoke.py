# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Exercise the installed wheel without adding checkout paths to sys.path."""

import sys
from pathlib import Path

from bgsage import BgBotAnalyzer, DirectCubefulAnalyzer, GameConfig, STARTING_BOARD, simulate_game

analyzer = BgBotAnalyzer()
result = analyzer.checker_play(STARTING_BOARD, 3, 1)
board = [0] * 26
board[1], board[24] = 1, -1
game = simulate_game(players=(analyzer, analyzer), config=GameConfig(start_board=tuple(board)))
assert game["winner"] == 1
print("ok", result.moves[0].equity)

# GCC can emit both implementations while accidentally selecting only AVX2.
# Older kernels may omit the CPU flag, so only assert on a positive report.
if sys.platform == "linux":
    engine = DirectCubefulAnalyzer().engine
    print("Stage 13 uses AVX-VNNI", engine.uses_avx_vnni)
    if "avx_vnni" in Path("/proc/cpuinfo").read_text().split():
        assert engine.uses_avx_vnni
