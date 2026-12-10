// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// DirectCubefulEngine (.dcfn v2): Pure-neural direct cubeful backgammon engine
// with detailed 14-way cubeful game & cube outcome analytics (CubefulOutcomes).
//
// Models scalar cubeful continuation equity V(board, psi(cube, score, rules))
// and 14-way cubeful terminal game/cube outcome distributions directly from
// end-to-end trained incremental sparse NNUE board representations and the 20-D
// Universal Payoff-Algebra context descriptor psi.
//
// Fundamental invariants:
//   1. NO traditional cubeless probabilities [W, GW, BW, GL, BL], NO cubeless_equity,
//      and NO Janowski cl2cf formulas are computed, stored, or returned anywhere.
//   2. 100% pure neural engine: NO BearoffDB or cubeful endgame lookup table.
//   3. Every cube and checker evaluation (1P, 2P-4P, 1T-2T) returns mutually
//      consistent cubeful equities AND 14-way CubefulOutcomes analytics.
#pragma once

#include "board.h"
#include "cube.h"
#include "cube_vig_ridge.h"
#include "hybrid_nnue.h"
#include "match_equity.h"
#include "moves.h"
#include "multipy.h"
#include "pubeval.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define BGBOT_DCFN_AVX2 1
#endif

namespace bgbot {

// 14-way mutually exclusive & exhaustive cubeful game and cube outcome distribution
// measured relative to the evaluated position's current cube c_here (sum == 1.0f):
//   Wins (0..6):
//     0: win_pass_1x      (mover doubles c_here -> 2*c_here, opponent passes)
//     1: win_pass_mult    (cube turns >= 2*c_here, mover later wins by pass)
//     2: win_single_1x    (cube stays c_here, mover wins 1x single at bear-off, incl. Jacoby)
//     3: win_gammon_1x    (cube stays c_here, mover wins realized 2x gammon at bear-off)
//     4: win_bg_1x        (cube stays c_here, mover wins realized 3x backgammon at bear-off)
//     5: win_single_mult  (cube turns >= 2*c_here, mover wins single at bear-off)
//     6: win_gammon_mult  (cube turns >= 2*c_here, mover wins realized gammon/BG at bear-off)
//   Losses (7..13):
//     7: loss_pass_1x     (opponent doubles c_here -> 2*c_here, mover passes)
//     8: loss_pass_mult   (cube turns >= 2*c_here, opponent later wins by pass)
//     9: loss_single_1x   (cube stays c_here, opponent wins 1x single at bear-off, incl. Jacoby)
//    10: loss_gammon_1x   (cube stays c_here, opponent wins realized 2x gammon at bear-off)
//    11: loss_bg_1x       (cube stays c_here, opponent wins realized 3x backgammon at bear-off)
//    12: loss_single_mult (cube turns >= 2*c_here, opponent wins single at bear-off)
//    13: loss_gammon_mult (cube turns >= 2*c_here, opponent wins realized gammon/BG at bear-off)
// 78-way mutually exclusive & exhaustive cubeful game and cube-state outcome simplex
// covering settled cube tiers out to 32+ (1, 2, 4, 8, 16, 32+), final cube ownership
// (centered, player, opponent), settlement mode (pass vs bearoff), and realized
// game multiplier (single, gammon-only, backgammon) (sum(p) == 1.0f):
//
//   Tier k = 0 (settled at start_cube, 0 further accepted turns; final bearoff owner == start_owner):
//     0: win_pass_0        (player doubles start_cube -> 2*start_cube, opponent passes)
//     1: win_single_0      (bearoff single win at start_cube, incl. Jacoby)
//     2: win_gammon_0      (bearoff realized gammon-only win at start_cube)
//     3: win_bg_0          (bearoff realized backgammon win at start_cube)
//     4: loss_pass_0       (opponent doubles start_cube -> 2*start_cube, player passes)
//     5: loss_single_0     (bearoff single loss at start_cube, incl. Jacoby)
//     6: loss_gammon_0     (bearoff realized gammon-only loss at start_cube)
//     7: loss_bg_0         (bearoff realized backgammon loss at start_cube)
//
//   Escalated Tiers k in {1, 2, 3, 4, 5} (settled at start_cube * 2^k, base = 8 + (k - 1) * 14):
//     base +  0: win_pass[k]          (player owned 2^k*start_cube, redoubled to 2^(k+1), opp passed)
//     base +  1: win_single_pown[k]   (bearoff single win at 2^k*start_cube, player owns final cube)
//     base +  2: win_gammon_pown[k]   (bearoff realized gammon-only win, player owns final cube)
//     base +  3: win_bg_pown[k]       (bearoff realized backgammon win, player owns final cube)
//     base +  4: win_single_oown[k]   (bearoff single win at 2^k*start_cube, opponent owns final cube)
//     base +  5: win_gammon_oown[k]   (bearoff realized gammon-only win, opponent owns final cube)
//     base +  6: win_bg_oown[k]       (bearoff realized backgammon win, opponent owns final cube)
//     base +  7: loss_pass[k]         (opponent owned 2^k*start_cube, redoubled to 2^(k+1), player passed)
//     base +  8: loss_single_pown[k]  (bearoff single loss at 2^k*start_cube, player owns final cube)
//     base +  9: loss_gammon_pown[k]  (bearoff realized gammon-only loss, player owns final cube)
//     base + 10: loss_bg_pown[k]      (bearoff realized backgammon loss, player owns final cube)
//     base + 11: loss_single_oown[k]  (bearoff single loss at 2^k*start_cube, opponent owns final cube)
//     base + 12: loss_gammon_oown[k]  (bearoff realized gammon-only loss, opponent owns final cube)
//     base + 13: loss_bg_oown[k]      (bearoff realized backgammon loss, opponent owns final cube)
struct CubefulOutcomes {
    static constexpr int NUM_OUTCOMES = 78;
    std::array<float, NUM_OUTCOMES> p{};
    int32_t start_cube = 1;
    int8_t start_owner = 0; // 0 = centered, 1 = player, 2 = opponent

    static inline int base_cube_slot(int cv) {
        if (cv <= 1) return 0;
        if (cv <= 2) return 1;
        if (cv <= 4) return 2;
        if (cv <= 8) return 3;
        if (cv <= 16) return 4;
        return 5; // 32+
    }

    inline int abs_slot_for_tier(int k) const {
        return std::min(5, base_cube_slot(start_cube) + std::max(0, k));
    }

    float win() const {
        float s = p[0] + p[1] + p[2] + p[3];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            for (int j = 0; j < 7; ++j) s += p[b + j];
        }
        return s;
    }
    float loss() const {
        float s = p[4] + p[5] + p[6] + p[7];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            for (int j = 7; j < 14; ++j) s += p[b + j];
        }
        return s;
    }
    float win_by_pass() const {
        float s = p[0];
        for (int k = 1; k <= 5; ++k) s += p[8 + (k - 1) * 14];
        return s;
    }
    float loss_by_pass() const {
        float s = p[4];
        for (int k = 1; k <= 5; ++k) s += p[8 + (k - 1) * 14 + 7];
        return s;
    }
    float win_at_bearoff() const { return win() - win_by_pass(); }
    float loss_at_bearoff() const { return loss() - loss_by_pass(); }

    float single_win() const {
        float s = p[1];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 1] + p[b + 4];
        }
        return s;
    }
    float gammon_only_win() const {
        float s = p[2];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 2] + p[b + 5];
        }
        return s;
    }
    float bg_win() const {
        float s = p[3];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 3] + p[b + 6];
        }
        return s;
    }
    float gammon_win() const { return gammon_only_win() + bg_win(); }

    float single_loss() const {
        float s = p[5];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 8] + p[b + 11];
        }
        return s;
    }
    float gammon_only_loss() const {
        float s = p[6];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 9] + p[b + 12];
        }
        return s;
    }
    float bg_loss() const {
        float s = p[7];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 10] + p[b + 13];
        }
        return s;
    }
    float gammon_loss() const { return gammon_only_loss() + bg_loss(); }

    float settled_by_pass() const { return win_by_pass() + loss_by_pass(); }
    float cube_unturned() const { return p[1] + p[2] + p[3] + p[5] + p[6] + p[7]; }
    float cube_escalated() const {
        float s = 0.0f;
        for (int i = 8; i < NUM_OUTCOMES; ++i) s += p[i];
        return s;
    }

    // Relative tier probabilities [1x, 2x, 4x, 8x, 16x, >=32x] from start_cube
    std::array<float, 6> relative_tier_probs() const {
        std::array<float, 6> r{};
        for (int j = 0; j < 8; ++j) r[0] += p[j];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            for (int j = 0; j < 14; ++j) r[k] += p[b + j];
        }
        return r;
    }

    // Exact settled absolute cube distribution across {1, 2, 4, 8, 16, 32+} (sum == 1.0f)
    std::array<float, 6> cube_probs() const {
        std::array<float, 6> c{};
        const auto rt = relative_tier_probs();
        for (int k = 0; k <= 5; ++k) c[abs_slot_for_tier(k)] += rt[k];
        return c;
    }

    // Tail survival probabilities [P(C>=1), P(C>=2), P(C>=4), P(C>=8), P(C>=16), P(C>=32)]
    std::array<float, 6> cube_at_least_probs() const {
        const auto c = cube_probs();
        std::array<float, 6> ge{};
        float run = 0.0f;
        for (int a = 5; a >= 0; --a) {
            run += c[a];
            ge[a] = run;
        }
        return ge;
    }

    // Per-cube-level {1, 2, 4, 8, 16, 32+} win/loss/pass/bearoff/owner breakdowns!
    std::array<float, 6> win_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[0] + p[1] + p[2] + p[3];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            for (int j = 0; j < 7; ++j) c[a] += p[b + j];
        }
        return c;
    }
    std::array<float, 6> loss_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[4] + p[5] + p[6] + p[7];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            for (int j = 7; j < 14; ++j) c[a] += p[b + j];
        }
        return c;
    }
    std::array<float, 6> win_pass_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[0];
        for (int k = 1; k <= 5; ++k) c[abs_slot_for_tier(k)] += p[8 + (k - 1) * 14];
        return c;
    }
    std::array<float, 6> loss_pass_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[4];
        for (int k = 1; k <= 5; ++k) c[abs_slot_for_tier(k)] += p[8 + (k - 1) * 14 + 7];
        return c;
    }
    std::array<float, 6> win_single_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[1];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 1] + p[b + 4];
        }
        return c;
    }
    std::array<float, 6> win_gammon_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[2];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 2] + p[b + 5];
        }
        return c;
    }
    std::array<float, 6> win_bg_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[3];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 3] + p[b + 6];
        }
        return c;
    }
    std::array<float, 6> loss_single_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[5];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 8] + p[b + 11];
        }
        return c;
    }
    std::array<float, 6> loss_gammon_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[6];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 9] + p[b + 12];
        }
        return c;
    }
    std::array<float, 6> loss_bg_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[7];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 10] + p[b + 13];
        }
        return c;
    }

    // Final cube ownership across {1, 2, 4, 8, 16, 32+}
    std::array<float, 6> owner_centered_by_cube() const {
        std::array<float, 6> c{};
        if (start_owner == 0) {
            float s0 = 0.0f;
            for (int j = 0; j < 8; ++j) s0 += p[j];
            c[abs_slot_for_tier(0)] += s0;
        }
        return c;
    }
    std::array<float, 6> owner_player_by_cube() const {
        std::array<float, 6> c{};
        if (start_owner == 1) {
            float s0 = 0.0f;
            for (int j = 0; j < 8; ++j) s0 += p[j];
            c[abs_slot_for_tier(0)] += s0;
        }
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 0] + p[b + 1] + p[b + 2] + p[b + 3] + p[b + 8] + p[b + 9] + p[b + 10];
        }
        return c;
    }
    std::array<float, 6> owner_opponent_by_cube() const {
        std::array<float, 6> c{};
        if (start_owner == 2) {
            float s0 = 0.0f;
            for (int j = 0; j < 8; ++j) s0 += p[j];
            c[abs_slot_for_tier(0)] += s0;
        }
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 7] + p[b + 4] + p[b + 5] + p[b + 6] + p[b + 11] + p[b + 12] + p[b + 13];
        }
        return c;
    }

    float final_owner_centered() const {
        float s = 0.0f;
        for (float v : owner_centered_by_cube()) s += v;
        return s;
    }
    float final_owner_player() const {
        float s = 0.0f;
        for (float v : owner_player_by_cube()) s += v;
        return s;
    }
    float final_owner_opponent() const {
        float s = 0.0f;
        for (float v : owner_opponent_by_cube()) s += v;
        return s;
    }

    float expected_final_cube() const {
        static constexpr float CUBE_VALS[6] = {1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f};
        const auto c = cube_probs();
        float e = 0.0f;
        for (int a = 0; a < 6; ++a) e += CUBE_VALS[a] * c[a];
        return e;
    }
    float expected_cube_turns() const {
        const auto rt = relative_tier_probs();
        float e = 0.0f;
        for (int k = 1; k <= 5; ++k) e += static_cast<float>(k) * rt[k];
        return e;
    }

    // Backwards-compatible 14-way projection
    std::array<float, 14> to_probs14() const {
        std::array<float, 14> o14{};
        o14[0] = p[0];
        o14[2] = p[1];
        o14[3] = p[2];
        o14[4] = p[3];
        o14[7] = p[4];
        o14[9] = p[5];
        o14[10] = p[6];
        o14[11] = p[7];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            o14[1]  += p[b + 0];
            o14[5]  += p[b + 1] + p[b + 4];
            o14[6]  += p[b + 2] + p[b + 3] + p[b + 5] + p[b + 6];
            o14[8]  += p[b + 7];
            o14[12] += p[b + 8] + p[b + 11];
            o14[13] += p[b + 9] + p[b + 10] + p[b + 12] + p[b + 13];
        }
        return o14;
    }
};

struct DirectCubeDecision {
    float equity_nd = 0.0f;
    float equity_dt = 0.0f;
    float equity_dp = 1.0f;
    float optimal_equity = 0.0f;
    bool should_double = false;
    bool should_take = true;
    bool is_beaver = false;
    CubefulOutcomes outcomes_nd{};
    CubefulOutcomes outcomes_dt{};
    CubefulOutcomes outcomes_optimal{};
    float equity_nd_se = 0.0f;
    float equity_dt_se = 0.0f;
};

struct DirectMoveEval {
    Board board{};
    float equity = 0.0f;
    float equity_diff = 0.0f;
    CubefulOutcomes outcomes{};
    int16_t eval_ply = 1; // 1..4 = ply depth, 0 = Rollout
    float std_error = 0.0f;
};

struct DcfnHeader {
    uint32_t magic = 0x4E464344u; // "DCFN"
    uint32_t version = 3;
    uint32_t flags = 3;           // bit0: canonical_1ply_checker, bit1: has_outcomes78
    uint32_t cont_stem_pairs = 160;
    uint32_t cont_globals = 56;
    uint32_t cont_bottleneck = 24;
    uint32_t cont_tac_dim = 24;
    uint32_t race_stem_pairs = 128;
    uint32_t race_globals = 6;
    uint32_t race_bottleneck = 32;
    uint32_t race_tac_dim = 32;
    uint32_t psi_dim = 20;
    uint32_t hyper_hidden = 128;
    uint32_t cont_kinks = 24;
    uint32_t race_kinks = 16;
    uint32_t out_classes = 78;
};
static_assert(sizeof(DcfnHeader) == 64, "DcfnHeader must be 64 bytes");

namespace dcfn_detail {

struct Roll21 { int d1; int d2; int weight; };
static constexpr Roll21 ROLLS_21[21] = {
    {1,1,1},{2,1,2},{2,2,1},{3,1,2},{3,2,2},{3,3,1},
    {4,1,2},{4,2,2},{4,3,2},{4,4,1},{5,1,2},{5,2,2},
    {5,3,2},{5,4,2},{5,5,1},{6,1,2},{6,2,2},{6,3,2},
    {6,4,2},{6,5,2},{6,6,1}
};

static constexpr int PSI_DIM = 20;
static constexpr int OUT_CLASSES = 78;
static constexpr int OUT_PADDED = 80; // 10 AVX2 YMM registers
static constexpr int RACE_EXTRA_GEOM = 8;

static constexpr int CONT_PHI_DIM = 64;
static constexpr int RACE_PHI_DIM = 48;
static constexpr int CONT_KINKS = 24;
static constexpr int RACE_KINKS = 16;

static constexpr int CONT_OUT_FEAT = CONT_PHI_DIM + CONT_KINKS; // 88
static constexpr int RACE_OUT_FEAT = RACE_PHI_DIM + RACE_KINKS; // 64

static constexpr int CONT_EQ_OUT = CONT_PHI_DIM + 1 + CONT_KINKS * CONT_PHI_DIM + CONT_KINKS + CONT_KINKS; // 1649
static constexpr int RACE_EQ_OUT = RACE_PHI_DIM + 1 + RACE_KINKS * RACE_PHI_DIM + RACE_KINKS + RACE_KINKS; // 849

static constexpr int CONT_PROB_OUT = CONT_OUT_FEAT * OUT_CLASSES + OUT_CLASSES; // 88*78 + 78 = 6942
static constexpr int RACE_PROB_OUT = RACE_OUT_FEAT * OUT_CLASSES + OUT_CLASSES; // 64*78 + 78 = 5070

static constexpr int CONT_HEAD_OUT = CONT_EQ_OUT + CONT_PROB_OUT; // 8591
static constexpr int RACE_HEAD_OUT = RACE_EQ_OUT + RACE_PROB_OUT; // 5919

inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

inline uint64_t context_key(uint64_t engine_id, const CubeInfo& ci) {
    uint64_t h = engine_id ^ 0x9E3779B97F4A7C15ULL;
    auto mix = [&](uint64_t v) {
        h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<uint64_t>(ci.cube_value));
    mix(static_cast<uint64_t>(ci.owner));
    mix(static_cast<uint64_t>(ci.match.away1));
    mix(static_cast<uint64_t>(ci.match.away2));
    mix(static_cast<uint64_t>(ci.match.is_crawford ? 1 : 0));
    mix(static_cast<uint64_t>(ci.jacoby ? 1 : 0));
    mix(static_cast<uint64_t>(ci.beaver ? 1 : 0));
    mix(static_cast<uint64_t>(ci.max_cube_value));
    return h ? h : 1ULL;
}

// 20-D Universal Payoff-Algebra Context Vector covering all unlimited variations
// (Jacoby on/off, beaver on/off, finite max_cube_value) and all match scores/lengths.
inline std::array<float, PSI_DIM> universal_payoff_psi20(const CubeInfo& ci, bool* out_dead = nullptr) {
    const bool is_match = !ci.is_money();
    const int cv = std::max(1, ci.cube_value);
    const int cap = ci.max_cube_value;
    const bool struct_dead = cube_is_dead(ci);

    float gw0 = 0.f, bw0 = 0.f, gl0 = 0.f, bl0 = 0.f;
    float dWp1 = 0.f, dLp1 = 0.f, dWo1 = 0.f, dLo1 = 0.f;
    float dWp2 = 0.f, dLo2 = 0.f, rem_depth = 0.f;
    float bev_flag = 0.f, jac_jump = 0.f;
    float gw_turn = 1.f, gl_turn = 1.f;
    bool can_p = false, can_o = false, is_dead = false;

    if (!is_match) {
        const bool jac_act = ci.jacoby_active() && !struct_dead;
        can_p = !struct_dead && (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::PLAYER);
        can_o = !struct_dead && (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::OPPONENT);
        is_dead = !can_p && !can_o;

        gw0 = jac_act ? 0.f : 1.f;
        bw0 = jac_act ? 0.f : 2.f;
        gl0 = jac_act ? 0.f : 1.f;
        bl0 = jac_act ? 0.f : 2.f;

        dWp1 = can_p ? 1.f : 0.f;
        dLp1 = can_p ? 1.f : 0.f;
        dWo1 = can_o ? 1.f : 0.f;
        dLo1 = can_o ? 1.f : 0.f;

        dWp2 = (can_o && (cap == 0 || 2 * cv < cap)) ? 1.f : 0.f;
        dLo2 = (can_p && (cap == 0 || 2 * cv < cap)) ? 1.f : 0.f;
        if (!is_dead && cap == 0) {
            rem_depth = 1.0f;
        } else if (!is_dead) {
            rem_depth = std::min(4.0f, std::log2(std::max(1.0f, static_cast<float>(cap) / static_cast<float>(cv)))) * 0.25f;
        }
        bev_flag = (ci.beaver && can_p && (cap == 0 || cv <= cap / 4)) ? 1.f : 0.f;
        jac_jump = jac_act ? 1.f : 0.f;
        gw_turn = 1.f;
        gl_turn = 1.f;
    } else {
        const int a1 = ci.match.away1;
        const int a2 = ci.match.away2;
        const bool craw = ci.match.is_crawford;
        auto phi = [&](int pts, bool win) -> float {
            return mwc2eq(get_met_after(a1, a2, pts, win, craw), a1, a2, cv, craw);
        };
        can_p = !struct_dead && !craw &&
                (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::PLAYER) && (a1 > cv) &&
                (cap == 0 || cv < cap);
        can_o = !struct_dead && !craw &&
                (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::OPPONENT) && (a2 > cv) &&
                (cap == 0 || cv < cap);
        is_dead = !can_p && !can_o;

        gw0 = std::max(0.f, phi(2 * cv, true) - 1.f);
        bw0 = std::max(0.f, phi(3 * cv, true) - 1.f);
        gl0 = std::max(0.f, -1.f - phi(2 * cv, false));
        bl0 = std::max(0.f, -1.f - phi(3 * cv, false));

        dWp1 = can_p ? std::max(0.f, phi(2 * cv, true) - 1.f) : 0.f;
        dLp1 = can_p ? std::max(0.f, -1.f - phi(2 * cv, false)) : 0.f;
        dWo1 = can_o ? std::max(0.f, -1.f - phi(2 * cv, false)) : 0.f;
        dLo1 = can_o ? std::max(0.f, phi(2 * cv, true) - 1.f) : 0.f;
        dLo2 = (can_p && a2 > 2 * cv) ? std::max(0.f, -1.f - phi(4 * cv, false) - dLp1) : 0.f;
        dWp2 = (can_o && a1 > 2 * cv) ? std::max(0.f, phi(4 * cv, true) - 1.f - dLo1) : 0.f;

        const int max_need = std::max(can_p ? a1 : 0, can_o ? a2 : 0);
        rem_depth = is_dead ? 0.f
            : std::min(4.0f, std::ceil(std::log2(std::max(1.0f, static_cast<float>(max_need) / static_cast<float>(cv))))) * 0.25f;

        auto phi2 = [&](int pts, bool win) -> float {
            return mwc2eq(get_met_after(a1, a2, pts, win, craw), a1, a2, 2 * cv, craw);
        };
        gw_turn = (!is_dead && a1 > 2 * cv) ? std::max(0.f, phi2(4 * cv, true) - 1.f) : 0.f;
        gl_turn = (!is_dead && a2 > 2 * cv) ? std::max(0.f, -1.f - phi2(4 * cv, false)) : 0.f;
    }

    if (out_dead) *out_dead = is_dead;
    const float tau_p = can_p ? (dLp1 / std::max(1e-4f, dWp1 + dLp1)) : 0.5f;
    return {
        (ci.owner == CubeOwner::CENTERED && !is_dead) ? 1.f : 0.f,
        (ci.owner == CubeOwner::PLAYER   && !is_dead) ? 1.f : 0.f,
        (ci.owner == CubeOwner::OPPONENT && !is_dead) ? 1.f : 0.f,
        is_match ? 1.f : 0.f,
        gw0, bw0, gl0, bl0,
        dWp1, dLp1, dWo1, dLo1,
        dWp2, dLo2,
        rem_depth, bev_flag, jac_jump,
        tau_p,
        gw_turn, gl_turn
    };
}

// Exact O(1) pure-race / bearoff roll-count & crossover features on post_b (no lookup table!)
inline void compute_race_extra8(const Board& post_b, float* __restrict out8) {
    int p_on = post_b[25], o_on = post_b[0];
    int p_max_pt = (p_on > 0) ? 25 : 0;
    int o_max_pt = (o_on > 0) ? 25 : 0;
    int p_out_home = p_on, o_out_home = o_on;
    for (int i = 1; i <= 24; ++i) {
        const int v = post_b[i];
        if (v > 0) {
            p_on += v;
            p_max_pt = i;
            if (i > 6) p_out_home += v;
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            const int op = 25 - i;
            if (op > o_max_pt) o_max_pt = op;
            if (op > 6) o_out_home += av;
        }
    }
    const int p_min_rolls = (p_on + 1) / 2;
    const int o_min_rolls = (o_on + 1) / 2;
    out8[0] = static_cast<float>(15 - p_on) * (1.0f / 15.0f);
    out8[1] = static_cast<float>(15 - o_on) * (1.0f / 15.0f);
    out8[2] = static_cast<float>(o_min_rolls - p_min_rolls) * 0.25f;
    out8[3] = (p_on & 1) ? 0.5f : -0.5f;
    out8[4] = (o_on & 1) ? 0.5f : -0.5f;
    out8[5] = static_cast<float>(p_max_pt) * (1.0f / 12.0f);
    out8[6] = static_cast<float>(o_max_pt) * (1.0f / 12.0f);
    out8[7] = static_cast<float>(o_out_home - p_out_home) * (1.0f / 15.0f);
}

// Pure structural game-rule bounds [low, high] using ZERO cubeless probabilities!
inline ridge_detail::EquityBounds structural_bounds(
    const ridge_detail::OutcomeLimits& limits, const CubeInfo& ci)
{
    if (ci.is_money()) {
        if (ci.jacoby_active() && !cube_is_dead(ci)) return {-1.0f, 1.0f};
        return {-limits.max_loss, limits.max_win};
    }
    const int a1 = ci.match.away1, a2 = ci.match.away2, cv = ci.cube_value;
    const bool craw = ci.match.is_crawford;
    const float l0 = mwc2eq(get_met_after(a1, a2, cv * static_cast<int>(limits.max_loss), false, craw), a1, a2, cv, craw);
    const float h0 = mwc2eq(get_met_after(a1, a2, cv * static_cast<int>(limits.max_win),  true,  craw), a1, a2, cv, craw);
    return {l0, h0};
}

inline int8_t owner_to_code(CubeOwner ow) {
    return ow == CubeOwner::PLAYER ? 1 : (ow == CubeOwner::OPPONENT ? 2 : 0);
}

inline CubeOwner code_to_owner(int ow) {
    return ow == 1 ? CubeOwner::PLAYER : (ow == 2 ? CubeOwner::OPPONENT : CubeOwner::CENTERED);
}

inline int tier_from_cubes(int c_branch, int fc) {
    if (fc <= c_branch) return 0;
    int ratio = std::max(1, fc / std::max(1, c_branch));
    int k = 0;
    while (ratio > 1 && k < 5) {
        ratio >>= 1;
        ++k;
    }
    return std::clamp(k, 1, 5);
}

// Exact finite-state reachability mask over all 78 CubefulOutcomes buckets
inline std::array<bool, OUT_CLASSES> outcome_structural_mask78(
    const ridge_detail::OutcomeLimits& limits, const CubeInfo& ci)
{
    std::array<bool, OUT_CLASSES> m{};
    const bool is_money = ci.is_money();
    const int base_cv = std::max(1, ci.cube_value);
    const int lim_w = std::clamp(static_cast<int>(limits.max_win), 1, 3);
    const int lim_l = std::clamp(static_cast<int>(limits.max_loss), 1, 3);

    bool reach[6][3]{};
    reach[0][owner_to_code(ci.owner)] = true;

    for (int k = 0; k <= 5; ++k) {
        const int tier_cv = (base_cv >= (1 << 20)) ? (1 << 20)
                                                   : std::min(1 << 20, base_cv << k);
        for (int ow = 0; ow < 3; ++ow) {
            if (!reach[k][ow]) continue;
            const CubeInfo ci_p{
                tier_cv,
                code_to_owner(ow),
                ci.match,
                -1.0f,
                (k == 0) ? ci.jacoby : false,
                ci.beaver,
                ci.max_cube_value
            };
            const CubeInfo ci_o = flip_cube_perspective(ci_p);

            const bool can_p = can_double(ci_p);
            const bool can_o = can_double(ci_o);

            if (can_p) {
                if (k == 0) m[0] = true;
                else m[8 + (k - 1) * 14 + 0] = true;
                reach[std::min(5, k + 1)][2] = true;
                if (can_beaver(ci_p)) reach[std::min(5, k + 2)][2] = true;
            }
            if (can_o) {
                if (k == 0) m[4] = true;
                else m[8 + (k - 1) * 14 + 7] = true;
                reach[std::min(5, k + 1)][1] = true;
                if (can_beaver(ci_o)) reach[std::min(5, k + 2)][1] = true;
            }

            // Bearoff multiplier limits at (k, ow)
            const bool dead_here = !can_p && !can_o;
            const bool jac_here = is_money && (k == 0) && ci.jacoby_active() && !dead_here;
            int mw = jac_here ? 1 : lim_w;
            int ml = jac_here ? 1 : lim_l;
            if (!is_money) {
                mw = std::min(mw, (ci.match.away1 <= tier_cv) ? 1 : ((ci.match.away1 <= 2 * tier_cv) ? 2 : 3));
                ml = std::min(ml, (ci.match.away2 <= tier_cv) ? 1 : ((ci.match.away2 <= 2 * tier_cv) ? 2 : 3));
            }
            if (k == 0) {
                m[1] = true;
                if (mw >= 2) m[2] = true;
                if (mw >= 3) m[3] = true;
                m[5] = true;
                if (ml >= 2) m[6] = true;
                if (ml >= 3) m[7] = true;
            } else {
                const int bk = 8 + (k - 1) * 14;
                const int w_off = (ow == 1) ? 1 : 4;
                const int l_off = (ow == 1) ? 8 : 11;
                m[bk + w_off + 0] = true;
                if (mw >= 2) m[bk + w_off + 1] = true;
                if (mw >= 3) m[bk + w_off + 2] = true;
                m[bk + l_off + 0] = true;
                if (ml >= 2) m[bk + l_off + 1] = true;
                if (ml >= 3) m[bk + l_off + 2] = true;
            }
        }
    }
    return m;
}

inline CubefulOutcomes pass_outcomes(const CubeInfo& root_ci) {
    CubefulOutcomes o{};
    o.start_cube = std::max(1, root_ci.cube_value);
    o.start_owner = owner_to_code(root_ci.owner);
    o.p[0] = 1.0f;
    return o;
}

inline CubefulOutcomes flip_outcomes(const CubefulOutcomes& in) {
    CubefulOutcomes out{};
    out.start_cube = in.start_cube;
    out.start_owner = (in.start_owner == 1) ? 2 : ((in.start_owner == 2) ? 1 : 0);
    for (int j = 0; j < 4; ++j) {
        out.p[j] = in.p[4 + j];
        out.p[4 + j] = in.p[j];
    }
    for (int k = 1; k <= 5; ++k) {
        const int b = 8 + (k - 1) * 14;
        out.p[b + 0] = in.p[b + 7];
        out.p[b + 7] = in.p[b + 0];
        for (int j = 0; j < 3; ++j) {
            // in win_pown <-> out loss_oown; in win_oown <-> out loss_pown
            out.p[b + 1 + j]  = in.p[b + 11 + j];
            out.p[b + 11 + j] = in.p[b + 1 + j];
            out.p[b + 4 + j]  = in.p[b + 8 + j];
            out.p[b + 8 + j]  = in.p[b + 4 + j];
        }
    }
    return out;
}

inline CubefulOutcomes shift_outcomes_by_tiers(
    const CubefulOutcomes& sub, int delta_k, const CubeInfo& root_ci)
{
    if (delta_k <= 0) {
        CubefulOutcomes cpy = sub;
        cpy.start_cube = std::max(1, root_ci.cube_value);
        cpy.start_owner = owner_to_code(root_ci.owner);
        return cpy;
    }
    CubefulOutcomes out{};
    out.start_cube = std::max(1, root_ci.cube_value);
    out.start_owner = owner_to_code(root_ci.owner);

    const int k0_dst = std::min(5, delta_k);
    const int bd0 = 8 + (k0_dst - 1) * 14;
    const bool sub_p_owns = (sub.start_owner == 1);
    out.p[bd0 + 0] += sub.p[0];
    out.p[bd0 + 7] += sub.p[4];
    for (int j = 0; j < 3; ++j) {
        out.p[bd0 + (sub_p_owns ? 1 : 4) + j]  += sub.p[1 + j];
        out.p[bd0 + (sub_p_owns ? 8 : 11) + j] += sub.p[5 + j];
    }

    for (int k = 1; k <= 5; ++k) {
        const int bs = 8 + (k - 1) * 14;
        const int kd = std::min(5, k + delta_k);
        const int bd = 8 + (kd - 1) * 14;
        for (int j = 0; j < 14; ++j) {
            out.p[bd + j] += sub.p[bs + j];
        }
    }
    return out;
}

inline CubefulOutcomes escalate_take_outcomes(const CubefulOutcomes& tk, const CubeInfo& root_ci) {
    return shift_outcomes_by_tiers(tk, 1, root_ci);
}

inline CubefulOutcomes escalate_beaver_outcomes(const CubefulOutcomes& bv, const CubeInfo& root_ci) {
    return shift_outcomes_by_tiers(bv, 2, root_ci);
}

inline CubefulOutcomes terminal_award_outcomes(int signed_award, const CubeInfo& ci) {
    CubefulOutcomes out{};
    out.start_cube = std::max(1, ci.cube_value);
    out.start_owner = owner_to_code(ci.owner);
    const bool win = (signed_award > 0);
    int m = std::clamp(std::abs(signed_award), 1, 3);
    if (ci.is_money()) {
        if (ci.jacoby_active() && !cube_is_dead(ci)) m = 1;
    } else {
        const int aw = win ? ci.match.away1 : ci.match.away2;
        const int cv = std::max(1, ci.cube_value);
        const int max_m = (aw <= cv) ? 1 : ((aw <= 2 * cv) ? 2 : 3);
        m = std::min(m, max_m);
    }
    out.p[(win ? 1 : 5) + (m - 1)] = 1.0f;
    return out;
}

inline float award_equity_norm(int signed_award, const CubeInfo& ci) {
    if (ci.is_money()) {
        if (ci.jacoby_active() && !cube_is_dead(ci))
            return signed_award > 0 ? 1.0f : -1.0f;
        return static_cast<float>(signed_award);
    }
    const int pts = ci.cube_value * std::abs(signed_award);
    const float mwc = get_met_after(ci.match.away1, ci.match.away2, pts,
                                    signed_award > 0, ci.match.is_crawford);
    return mwc2eq(mwc, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
}

inline DirectCubeDecision combine_nd_take_direct(
    float nd, float take, const CubeInfo& ci,
    float beaver_capped_eq = std::numeric_limits<float>::infinity(),
    const CubefulOutcomes* out_nd = nullptr,
    const CubefulOutcomes* out_take_branch = nullptr)
{
    DirectCubeDecision cd{};
    cd.equity_nd = nd;
    cd.equity_dp = 1.0f;
    if (out_nd) cd.outcomes_nd = *out_nd;
    const bool legal = can_double(ci);
    if (!legal) {
        cd.equity_dt = nd;
        cd.should_double = false;
        cd.should_take = true;
        cd.optimal_equity = nd;
        if (out_nd) {
            cd.outcomes_dt = *out_nd;
            cd.outcomes_optimal = *out_nd;
        }
        return cd;
    }
    if (ci.is_money()) {
        cd.equity_dt = 2.0f * take;
        if (can_beaver(ci)) {
            const float bev_price = (ci.max_cube_value == 0) ? (4.0f * take) : beaver_capped_eq;
            if (bev_price < cd.equity_dt) {
                cd.equity_dt = bev_price;
                cd.is_beaver = (bev_price <= 1.0f);
            }
        }
    } else {
        const auto& m = ci.match;
        const float mwc = eq2mwc(take, m.away1, m.away2, 2 * ci.cube_value, m.is_crawford);
        cd.equity_dt = mwc2eq(mwc, m.away1, m.away2, ci.cube_value, m.is_crawford);
    }
    const float offer = std::min(1.0f, cd.equity_dt);
    cd.should_double = (offer > nd);
    cd.should_take = (cd.equity_dt <= 1.0f);
    cd.optimal_equity = cd.should_double ? offer : nd;

    if (out_take_branch) {
        if (cd.is_beaver) {
            // Receiver (opponent) beavers to 4x and retains cube ownership (start_owner = 2 = OPPONENT),
            // matching out_take_branch's start_owner shifted +2 tiers.
            cd.outcomes_dt = escalate_beaver_outcomes(*out_take_branch, ci);
        } else {
            cd.outcomes_dt = escalate_take_outcomes(*out_take_branch, ci);
        }
        if (!cd.should_double) {
            if (out_nd) cd.outcomes_optimal = *out_nd;
        } else if (!cd.should_take) {
            cd.outcomes_optimal = pass_outcomes(ci);
        } else {
            cd.outcomes_optimal = cd.outcomes_dt;
        }
    }
    return cd;
}

inline int exact_board_award(const Board& roller_board) {
    const int over = static_cast<int>(check_game_over(roller_board));
    if (over != 0) return over;
    return ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
}

#if defined(BGBOT_DCFN_AVX2)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}
#endif

struct CompiledContactReadout {
    alignas(32) float w_lin[CONT_PHI_DIM];                  // 64
    alignas(32) float w1_T[CONT_PHI_DIM][CONT_KINKS];       // [64, 24]
    alignas(32) float b1[CONT_KINKS];                       // 24
    alignas(32) float v1[CONT_KINKS];                       // 24
    float b0 = 0.0f;
    alignas(32) float w_out_T[CONT_OUT_FEAT][OUT_PADDED];   // [88, 80] padded (78 active)
    alignas(32) float b_out[OUT_PADDED];                    // 78 active
};

struct CompiledRaceReadout {
    alignas(32) float w_lin[RACE_PHI_DIM];                  // 48
    alignas(32) float w1_T[RACE_PHI_DIM][RACE_KINKS];       // [48, 16]
    alignas(32) float b1[RACE_KINKS];                       // 16
    alignas(32) float v1[RACE_KINKS];                       // 16
    float b0 = 0.0f;
    alignas(32) float w_out_T[RACE_OUT_FEAT][OUT_PADDED];   // [64, 80] padded (78 active)
    alignas(32) float b_out[OUT_PADDED];                    // 78 active
};

struct CompiledDirectContext {
    uint64_t key = 0;
    uint64_t stamp = 0;
    bool has_cont_eq = false;
    bool has_race_eq = false;
    bool has_cont_out = false;
    bool has_race_out = false;
    float h2[256]{};
    CompiledContactReadout contact{};
    CompiledRaceReadout race{};
};

// Per-thread 8,192-slot direct-mapped post-move board latent phi[64] cache
struct PhiCacheSlot {
    uint64_t engine_id = 0;
    uint64_t key = 0;
    Board post_b{};
    alignas(32) float phi[64]{};
};

// Lock-free atomic-seqlock cross-thread transposition table (262,144 entries, up to 16 cube slots)
struct SharedCacheSlot {
    std::atomic<uint64_t> seq{0};
    uint64_t key = 0;
    uint64_t gen = 0;
    Board board{};
    int16_t plies = 0;
    int16_t cci = 0;
    float vals[16]{};
};

} // namespace dcfn_detail

class DirectCubefulEngine {
public:
    static constexpr uint32_t DCFN_MAGIC = 0x4E464344u;

    DirectCubefulEngine() : shared_tt_(SHARED_TT_SIZE) {}
    DirectCubefulEngine(const std::string& race_hnfl_path,
                        const std::string& cont_hnfl_path,
                        const std::string& dcfn_path)
        : shared_tt_(SHARED_TT_SIZE)
    {
        load(race_hnfl_path, cont_hnfl_path, dcfn_path);
    }

    void load(const std::string& race_hnfl_path,
              const std::string& cont_hnfl_path,
              const std::string& dcfn_path)
    {
        init_escape_tables();
        auto r = std::make_shared<HybridNNUENet>();
        auto c = std::make_shared<HybridNNUENet>();
        r->load(race_hnfl_path);
        c->load(cont_hnfl_path);
        race_net_ = std::move(r);
        cont_net_ = std::move(c);

        std::ifstream f(dcfn_path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open DCFN file: " + dcfn_path);
        f.read(reinterpret_cast<char*>(&hdr_), sizeof(DcfnHeader));
        if (!f || hdr_.magic != DCFN_MAGIC || hdr_.version != 3 || hdr_.out_classes != dcfn_detail::OUT_CLASSES) {
            throw std::runtime_error("Invalid DCFN v3 (78-way outcomes) header in " + dcfn_path);
        }
        if (static_cast<int>(hdr_.cont_stem_pairs) != cont_net_->stem_pairs() ||
            static_cast<int>(hdr_.cont_bottleneck) != cont_net_->bottleneck() ||
            static_cast<int>(hdr_.race_stem_pairs) != race_net_->stem_pairs() ||
            static_cast<int>(hdr_.race_bottleneck) != race_net_->bottleneck())
        {
            throw std::runtime_error("DCFN v2 stem/bottleneck mismatch with .hnfl trunks");
        }

        const int dc = static_cast<int>(hdr_.cont_stem_pairs + hdr_.cont_globals);
        const int dr = static_cast<int>(hdr_.race_stem_pairs + hdr_.race_globals + dcfn_detail::RACE_EXTRA_GEOM);
        const int ct = static_cast<int>(hdr_.cont_tac_dim); // 24
        const int rt = static_cast<int>(hdr_.race_tac_dim); // 32
        const int hh = static_cast<int>(hdr_.hyper_hidden); // 128

        auto read_vec = [&](std::vector<float>& v, size_t n) {
            v.resize(n);
            f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
            if (!f) throw std::runtime_error("Truncated DCFN v2 payload in " + dcfn_path);
        };

        read_vec(ct_w_T_, static_cast<size_t>(dc) * ct);
        read_vec(ct_b_,   static_cast<size_t>(ct));
        read_vec(rt_w_T_, static_cast<size_t>(dr) * rt);
        read_vec(rt_b_,   static_cast<size_t>(rt));

        read_vec(hyp_w1_,     static_cast<size_t>(dcfn_detail::PSI_DIM) * hh);
        read_vec(hyp_b1_,     static_cast<size_t>(hh));
        read_vec(hyp_w2_,     static_cast<size_t>(hh) * hh);
        read_vec(hyp_b2_,     static_cast<size_t>(hh));
        read_vec(hyp_w_cont_, static_cast<size_t>(hh) * dcfn_detail::CONT_HEAD_OUT);
        read_vec(hyp_b_cont_, static_cast<size_t>(dcfn_detail::CONT_HEAD_OUT));
        read_vec(hyp_w_race_, static_cast<size_t>(hh) * dcfn_detail::RACE_HEAD_OUT);
        read_vec(hyp_b_race_, static_cast<size_t>(dcfn_detail::RACE_HEAD_OUT));

        canonical_1ply_ = (hdr_.flags & 1u) != 0;
        engine_id_ = next_id_.fetch_add(1, std::memory_order_relaxed);
        clear_search_cache();
    }

    void set_canonical_1ply(bool enabled) { canonical_1ply_ = enabled; }
    bool canonical_1ply() const { return canonical_1ply_; }

    void set_bifurcation_policy(int policy, float margin = 0.005f) {
        bif_policy_ = std::clamp(policy, 0, 3);
        bif_margin_ = std::max(0.0f, margin);
        clear_search_cache();
    }
    int bifurcation_policy() const { return bif_policy_; }
    float bifurcation_margin() const { return bif_margin_; }

    inline int select_contact_head(const Board& b) const {
        if (cont_net_->n_heads() >= 20) return hnfl_detail::classify_contact_regime20(b);
        return 0;
    }

    // 1,024-slot 4-way set-associative lazy AVX2 TLS Context HyperNetwork compiler
    // (~1.5 ns cache hit; compiles 78-way outcome weights lazily ONLY when outcomes are requested,
    // guaranteeing zero search/rollout overhead from expanding 14 -> 78 cube-state buckets!)
    const dcfn_detail::CompiledDirectContext& get_compiled_context(
        const CubeInfo& ci, bool race, bool need_outcomes) const
    {
        static constexpr size_t N_SETS = 256;
        static constexpr size_t WAYS = 4;
        static thread_local std::vector<dcfn_detail::CompiledDirectContext> cache;
        static thread_local uint64_t tls_stamp = 0;
        if (cache.size() != N_SETS * WAYS) cache.resize(N_SETS * WAYS);

        const uint64_t key = dcfn_detail::context_key(engine_id_, ci);
        const size_t base = (static_cast<size_t>(key) & (N_SETS - 1)) * WAYS;
        dcfn_detail::CompiledDirectContext* hit = nullptr;
        size_t lru_way = 0;
        uint64_t min_stamp = std::numeric_limits<uint64_t>::max();
        for (size_t w = 0; w < WAYS; ++w) {
            auto& cand = cache[base + w];
            if (cand.key == key) {
                hit = &cand;
                break;
            }
            if (cand.stamp < min_stamp) {
                min_stamp = cand.stamp;
                lru_way = w;
            }
        }

        const int hh = static_cast<int>(hdr_.hyper_hidden);
        if (!hit) {
            hit = &cache[base + lru_way];
            hit->key = key;
            hit->has_cont_eq = false;
            hit->has_race_eq = false;
            hit->has_cont_out = false;
            hit->has_race_out = false;

            const auto psi = dcfn_detail::universal_payoff_psi20(ci, nullptr);
            float h1[256];
            for (int j = 0; j < hh; ++j) {
                float acc = hyp_b1_[j];
                for (int i = 0; i < dcfn_detail::PSI_DIM; ++i)
                    acc += psi[i] * hyp_w1_[i * hh + j];
                h1[j] = dcfn_detail::silu_f(acc);
            }
            for (int j = 0; j < hh; ++j) {
                float acc = hyp_b2_[j];
                for (int i = 0; i < hh; ++i)
                    acc += h1[i] * hyp_w2_[i * hh + j];
                hit->h2[j] = dcfn_detail::silu_f(acc);
            }
        }
        hit->stamp = ++tls_stamp;

        auto matvec_slice = [&](const float* w_mat, const float* b_vec, int stride, int o_start, int o_len, float* dst) {
            int o = 0;
#if defined(BGBOT_DCFN_AVX2)
            for (; o + 8 <= o_len; o += 8) {
                __m256 acc = _mm256_loadu_ps(b_vec + o_start + o);
                const float* col = w_mat + o_start + o;
                for (int i = 0; i < hh; ++i) {
                    acc = _mm256_fmadd_ps(_mm256_broadcast_ss(hit->h2 + i), _mm256_loadu_ps(col + i * stride), acc);
                }
                _mm256_storeu_ps(dst + o, acc);
            }
#endif
            for (; o < o_len; ++o) {
                float acc = b_vec[o_start + o];
                const int col_idx = o_start + o;
                for (int i = 0; i < hh; ++i) acc += hit->h2[i] * w_mat[i * stride + col_idx];
                dst[o] = acc;
            }
        };

        if (!race) {
            if (!hit->has_cont_eq) {
                float raw_eq[dcfn_detail::CONT_EQ_OUT];
                matvec_slice(hyp_w_cont_.data(), hyp_b_cont_.data(), dcfn_detail::CONT_HEAD_OUT, 0, dcfn_detail::CONT_EQ_OUT, raw_eq);
                auto& cr = hit->contact;
                std::memcpy(cr.w_lin, raw_eq, 64 * sizeof(float));
                cr.b0 = raw_eq[64];
                std::memcpy(&cr.w1_T[0][0], raw_eq + 65, 64 * 24 * sizeof(float));
                std::memcpy(cr.b1, raw_eq + 65 + 64 * 24, 24 * sizeof(float));
                std::memcpy(cr.v1, raw_eq + 65 + 64 * 24 + 24, 24 * sizeof(float));
                hit->has_cont_eq = true;
            }
            if (need_outcomes && !hit->has_cont_out) {
                float raw_out[dcfn_detail::CONT_PROB_OUT];
                matvec_slice(hyp_w_cont_.data(), hyp_b_cont_.data(), dcfn_detail::CONT_HEAD_OUT,
                             dcfn_detail::CONT_EQ_OUT, dcfn_detail::CONT_PROB_OUT, raw_out);
                auto& cr = hit->contact;
                std::memset(cr.w_out_T, 0, sizeof(cr.w_out_T));
                for (int j = 0; j < dcfn_detail::CONT_OUT_FEAT; ++j) {
                    std::memcpy(cr.w_out_T[j], raw_out + j * dcfn_detail::OUT_CLASSES, dcfn_detail::OUT_CLASSES * sizeof(float));
                }
                std::memset(cr.b_out, 0, sizeof(cr.b_out));
                std::memcpy(cr.b_out, raw_out + dcfn_detail::CONT_OUT_FEAT * dcfn_detail::OUT_CLASSES, dcfn_detail::OUT_CLASSES * sizeof(float));
                hit->has_cont_out = true;
            }
        } else {
            if (!hit->has_race_eq) {
                float raw_eq[dcfn_detail::RACE_EQ_OUT];
                matvec_slice(hyp_w_race_.data(), hyp_b_race_.data(), dcfn_detail::RACE_HEAD_OUT, 0, dcfn_detail::RACE_EQ_OUT, raw_eq);
                auto& rr = hit->race;
                std::memcpy(rr.w_lin, raw_eq, 48 * sizeof(float));
                rr.b0 = raw_eq[48];
                std::memcpy(&rr.w1_T[0][0], raw_eq + 49, 48 * 16 * sizeof(float));
                std::memcpy(rr.b1, raw_eq + 49 + 48 * 16, 16 * sizeof(float));
                std::memcpy(rr.v1, raw_eq + 49 + 48 * 16 + 16, 16 * sizeof(float));
                hit->has_race_eq = true;
            }
            if (need_outcomes && !hit->has_race_out) {
                float raw_out[dcfn_detail::RACE_PROB_OUT];
                matvec_slice(hyp_w_race_.data(), hyp_b_race_.data(), dcfn_detail::RACE_HEAD_OUT,
                             dcfn_detail::RACE_EQ_OUT, dcfn_detail::RACE_PROB_OUT, raw_out);
                auto& rr = hit->race;
                std::memset(rr.w_out_T, 0, sizeof(rr.w_out_T));
                for (int j = 0; j < dcfn_detail::RACE_OUT_FEAT; ++j) {
                    std::memcpy(rr.w_out_T[j], raw_out + j * dcfn_detail::OUT_CLASSES, dcfn_detail::OUT_CLASSES * sizeof(float));
                }
                std::memset(rr.b_out, 0, sizeof(rr.b_out));
                std::memcpy(rr.b_out, raw_out + dcfn_detail::RACE_OUT_FEAT * dcfn_detail::OUT_CLASSES, dcfn_detail::OUT_CLASSES * sizeof(float));
                hit->has_race_out = true;
            }
        }

        return *hit;
    }

    // 4th-order rational energy resonance + active contrasts (zero expf, zero softmax, zero extinct-channel tail noise!)
    static inline void pack_contrast12_no_prob(const float* __restrict raw6, float* __restrict phi_out) {
        float m = raw6[0];
        for (int k = 1; k < 6; ++k) {
            if (raw6[k] > m) m = raw6[k];
        }
        float r[6];
        for (int k = 0; k < 6; ++k) {
            const float u = m - raw6[k];
            const float u2 = u * u;
            r[k] = 1.0f / (1.0f + u + 0.5f * u2 + 0.16666667f * (u2 * u) + 0.04166667f * (u2 * u2));
            phi_out[k] = r[k];
        }
        phi_out[6]  = r[2] - r[3];
        phi_out[7]  = r[1] - r[4];
        phi_out[8]  = r[0] - r[5];
        phi_out[9]  = (r[0] + r[1] + r[2]) - (r[3] + r[4] + r[5]);
        const float sw_sl = 0.5f * (raw6[2] - raw6[3]);
        phi_out[10] = sw_sl / (1.0f + std::abs(sw_sl));
        phi_out[11] = (r[0] + r[1] + r[2] + r[3] + r[4] + r[5]) * 0.25f;
    }

    // Build Contact latent vector phi_C[64] (8 YMM registers, zero expf!)
    inline void build_phi_contact64(
        const float* __restrict h0,
        const float* __restrict g_cont,
        int head_idx,
        const ridge_detail::OutcomeLimits& limits,
        int roller_pips,
        int other_pips,
        float* __restrict phi_out) const
    {
        alignas(32) float raw6[8]{};
        alignas(32) float z24[32]{};
        cont_net_->eval_head_latents_no_prob(h0, head_idx, raw6, z24);
        pack_contrast12_no_prob(raw6, phi_out);
        for (int k = 0; k < 24; ++k) {
            phi_out[12 + k] = std::clamp(0.25f * z24[k], -4.0f, 4.0f);
        }
        phi_out[36] = 0.5f * (limits.max_win - 1.0f);
        phi_out[37] = 0.5f * (limits.max_loss - 1.0f);
        phi_out[38] = 0.01f * static_cast<float>(other_pips - roller_pips);
        phi_out[39] = 0.005f * static_cast<float>(other_pips + roller_pips - 200);

        const int sc = static_cast<int>(hdr_.cont_stem_pairs);
        const int gc = static_cast<int>(hdr_.cont_globals);
#if defined(BGBOT_DCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        __m256 a0 = _mm256_loadu_ps(ct_b_.data());
        __m256 a1 = _mm256_loadu_ps(ct_b_.data() + 8);
        __m256 a2 = _mm256_loadu_ps(ct_b_.data() + 16);
        const float* w = ct_w_T_.data();
        for (int i = 0; i < sc; ++i) {
            const __m256 x = _mm256_broadcast_ss(h0 + i);
            const float* wi = w + i * 24;
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi),      a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 8),  a1);
            a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 16), a2);
        }
        const float* wg = w + sc * 24;
        for (int g = 0; g < gc; ++g) {
            const __m256 x = _mm256_broadcast_ss(g_cont + g);
            const float* wi = wg + g * 24;
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi),      a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 8),  a1);
            a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 16), a2);
        }
        _mm256_storeu_ps(phi_out + 40, _mm256_max_ps(a0, zero));
        _mm256_storeu_ps(phi_out + 48, _mm256_max_ps(a1, zero));
        _mm256_storeu_ps(phi_out + 56, _mm256_max_ps(a2, zero));
#else
        for (int j = 0; j < 24; ++j) phi_out[40 + j] = ct_b_[j];
        for (int i = 0; i < sc; ++i) {
            const float* wi = ct_w_T_.data() + i * 24;
            for (int j = 0; j < 24; ++j) phi_out[40 + j] += h0[i] * wi[j];
        }
        for (int g = 0; g < gc; ++g) {
            const float* wi = ct_w_T_.data() + (sc + g) * 24;
            for (int j = 0; j < 24; ++j) phi_out[40 + j] += g_cont[g] * wi[j];
        }
        for (int j = 0; j < 24; ++j) phi_out[40 + j] = std::max(0.0f, phi_out[40 + j]);
#endif
    }

    // Build Pure-Race latent vector phi_R[48] (6 YMM registers, zero expf, zero BearoffDB!)
    inline void build_phi_race48(
        const Board& post_b,
        const float* __restrict h0_r,
        const float* __restrict g_race,
        const ridge_detail::OutcomeLimits& limits,
        int roller_pips,
        int other_pips,
        float* __restrict phi_out) const
    {
        alignas(32) float raw6[8]{};
        alignas(32) float z_bot[64]{};
        race_net_->eval_head_latents_no_prob(h0_r, 0, raw6, z_bot);
        pack_contrast12_no_prob(raw6, phi_out);

        float extra8[8];
        dcfn_detail::compute_race_extra8(post_b, extra8);

        const int sr = static_cast<int>(hdr_.race_stem_pairs);
        const int gr = static_cast<int>(hdr_.race_globals);
        const int br = std::min(32, static_cast<int>(hdr_.race_bottleneck));
        alignas(32) float z_rtac[32];
#if defined(BGBOT_DCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        __m256 a0 = _mm256_loadu_ps(rt_b_.data());
        __m256 a1 = _mm256_loadu_ps(rt_b_.data() + 8);
        __m256 a2 = _mm256_loadu_ps(rt_b_.data() + 16);
        __m256 a3 = _mm256_loadu_ps(rt_b_.data() + 24);
        const float* w = rt_w_T_.data();
        for (int i = 0; i < sr; ++i) {
            const __m256 x = _mm256_broadcast_ss(h0_r + i);
            const float* wi = w + i * 32;
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi),      a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 8),  a1);
            a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 16), a2);
            a3 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 24), a3);
        }
        const float* wg = w + sr * 32;
        for (int g = 0; g < gr; ++g) {
            const __m256 x = _mm256_broadcast_ss(g_race + g);
            const float* wi = wg + g * 32;
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi),      a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 8),  a1);
            a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 16), a2);
            a3 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 24), a3);
        }
        const float* we = wg + gr * 32;
        for (int e = 0; e < dcfn_detail::RACE_EXTRA_GEOM; ++e) {
            const __m256 x = _mm256_broadcast_ss(extra8 + e);
            const float* wi = we + e * 32;
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi),      a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 8),  a1);
            a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 16), a2);
            a3 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 24), a3);
        }
        _mm256_store_ps(z_rtac,      _mm256_max_ps(a0, zero));
        _mm256_store_ps(z_rtac + 8,  _mm256_max_ps(a1, zero));
        _mm256_store_ps(z_rtac + 16, _mm256_max_ps(a2, zero));
        _mm256_store_ps(z_rtac + 24, _mm256_max_ps(a3, zero));
#else
        for (int j = 0; j < 32; ++j) z_rtac[j] = rt_b_[j];
        for (int i = 0; i < sr; ++i) {
            const float* wi = rt_w_T_.data() + i * 32;
            for (int j = 0; j < 32; ++j) z_rtac[j] += h0_r[i] * wi[j];
        }
        for (int g = 0; g < gr; ++g) {
            const float* wi = rt_w_T_.data() + (sr + g) * 32;
            for (int j = 0; j < 32; ++j) z_rtac[j] += g_race[g] * wi[j];
        }
        for (int e = 0; e < dcfn_detail::RACE_EXTRA_GEOM; ++e) {
            const float* wi = rt_w_T_.data() + (sr + gr + e) * 32;
            for (int j = 0; j < 32; ++j) z_rtac[j] += extra8[e] * wi[j];
        }
        for (int j = 0; j < 32; ++j) z_rtac[j] = std::max(0.0f, z_rtac[j]);
#endif
        for (int k = 0; k < 32; ++k) {
            const float zb = (k < br) ? std::clamp(0.25f * z_bot[k], -4.0f, 4.0f) : 0.0f;
            phi_out[12 + k] = zb + z_rtac[k];
        }
        phi_out[44] = 0.5f * (limits.max_win - 1.0f);
        phi_out[45] = 0.5f * (limits.max_loss - 1.0f);
        phi_out[46] = 0.01f * static_cast<float>(other_pips - roller_pips);
        phi_out[47] = 0.005f * static_cast<float>(other_pips + roller_pips - 200);
    }

    // Fast AVX2 Scalar-Only Branch Equity Readout (used throughout interior search & rollouts)
    inline float eval_branch_from_phi(
        const float* __restrict phi,
        const ridge_detail::OutcomeLimits& limits,
        bool race,
        const CubeInfo& ci,
        float* __restrict out_relu_kinks = nullptr) const
    {
        const auto bounds = dcfn_detail::structural_bounds(limits, ci);
        const auto& ctx = get_compiled_context(ci, race, false);

        if (!race) {
            const auto& cr = ctx.contact;
#if defined(BGBOT_DCFN_AVX2)
            const __m256 zero = _mm256_setzero_ps();
            __m256 lin = _mm256_setzero_ps();
            for (int j = 0; j < 64; j += 8) {
                lin = _mm256_fmadd_ps(_mm256_load_ps(phi + j), _mm256_load_ps(cr.w_lin + j), lin);
            }
            __m256 k0 = _mm256_load_ps(cr.b1);
            __m256 k1 = _mm256_load_ps(cr.b1 + 8);
            __m256 k2 = _mm256_load_ps(cr.b1 + 16);
            for (int j = 0; j < 64; ++j) {
                const __m256 pj = _mm256_broadcast_ss(phi + j);
                const float* w = cr.w1_T[j];
                k0 = _mm256_fmadd_ps(pj, _mm256_load_ps(w),      k0);
                k1 = _mm256_fmadd_ps(pj, _mm256_load_ps(w + 8),  k1);
                k2 = _mm256_fmadd_ps(pj, _mm256_load_ps(w + 16), k2);
            }
            const __m256 rk0 = _mm256_max_ps(k0, zero);
            const __m256 rk1 = _mm256_max_ps(k1, zero);
            const __m256 rk2 = _mm256_max_ps(k2, zero);
            if (out_relu_kinks) {
                _mm256_storeu_ps(out_relu_kinks,      rk0);
                _mm256_storeu_ps(out_relu_kinks + 8,  rk1);
                _mm256_storeu_ps(out_relu_kinks + 16, rk2);
            }
            if (bounds.high - bounds.low <= 1e-6f) return bounds.low;
            const __m256 r0 = _mm256_mul_ps(rk0, _mm256_load_ps(cr.v1));
            const __m256 r1 = _mm256_mul_ps(rk1, _mm256_load_ps(cr.v1 + 8));
            const __m256 r2 = _mm256_mul_ps(rk2, _mm256_load_ps(cr.v1 + 16));
            const float val = cr.b0 + dcfn_detail::hsum256_ps(_mm256_add_ps(_mm256_add_ps(lin, r0), _mm256_add_ps(r1, r2)));
            return bounds.apply(val);
#else
            float val = cr.b0;
            for (int j = 0; j < 64; ++j) val += phi[j] * cr.w_lin[j];
            for (int k = 0; k < 24; ++k) {
                float pre = cr.b1[k];
                for (int j = 0; j < 64; ++j) pre += phi[j] * cr.w1_T[j][k];
                const float rk = std::max(0.0f, pre);
                if (out_relu_kinks) out_relu_kinks[k] = rk;
                val += rk * cr.v1[k];
            }
            if (bounds.high - bounds.low <= 1e-6f) return bounds.low;
            return bounds.apply(val);
#endif
        } else {
            const auto& rr = ctx.race;
#if defined(BGBOT_DCFN_AVX2)
            const __m256 zero = _mm256_setzero_ps();
            __m256 lin = _mm256_setzero_ps();
            for (int j = 0; j < 48; j += 8) {
                lin = _mm256_fmadd_ps(_mm256_load_ps(phi + j), _mm256_load_ps(rr.w_lin + j), lin);
            }
            __m256 k0 = _mm256_load_ps(rr.b1);
            __m256 k1 = _mm256_load_ps(rr.b1 + 8);
            for (int j = 0; j < 48; ++j) {
                const __m256 pj = _mm256_broadcast_ss(phi + j);
                const float* w = rr.w1_T[j];
                k0 = _mm256_fmadd_ps(pj, _mm256_load_ps(w),     k0);
                k1 = _mm256_fmadd_ps(pj, _mm256_load_ps(w + 8), k1);
            }
            const __m256 rk0 = _mm256_max_ps(k0, zero);
            const __m256 rk1 = _mm256_max_ps(k1, zero);
            if (out_relu_kinks) {
                _mm256_storeu_ps(out_relu_kinks,     rk0);
                _mm256_storeu_ps(out_relu_kinks + 8, rk1);
            }
            if (bounds.high - bounds.low <= 1e-6f) return bounds.low;
            const __m256 r0 = _mm256_mul_ps(rk0, _mm256_load_ps(rr.v1));
            const __m256 r1 = _mm256_mul_ps(rk1, _mm256_load_ps(rr.v1 + 8));
            const float val = rr.b0 + dcfn_detail::hsum256_ps(_mm256_add_ps(lin, _mm256_add_ps(r0, r1)));
            return bounds.apply(val);
#else
            float val = rr.b0;
            for (int j = 0; j < 48; ++j) val += phi[j] * rr.w_lin[j];
            for (int k = 0; k < 16; ++k) {
                float pre = rr.b1[k];
                for (int j = 0; j < 48; ++j) pre += phi[j] * rr.w1_T[j][k];
                const float rk = std::max(0.0f, pre);
                if (out_relu_kinks) out_relu_kinks[k] = rk;
                val += rk * rr.v1[k];
            }
            if (bounds.high - bounds.low <= 1e-6f) return bounds.low;
            return bounds.apply(val);
#endif
        }
    }

    // 78-Way CubefulOutcomes Readout (10 in-register AVX2 YMM accumulators, ~65 ns!)
    inline CubefulOutcomes eval_outcomes_from_phi_and_kinks(
        const float* __restrict phi,
        const float* __restrict relu_kinks,
        const ridge_detail::OutcomeLimits& limits,
        bool race,
        const CubeInfo& ci) const
    {
        const auto& ctx = get_compiled_context(ci, race, true);
        alignas(32) float logits[dcfn_detail::OUT_PADDED]{};

        if (!race) {
            const auto& cr = ctx.contact;
#if defined(BGBOT_DCFN_AVX2)
            __m256 o0 = _mm256_load_ps(cr.b_out +  0);
            __m256 o1 = _mm256_load_ps(cr.b_out +  8);
            __m256 o2 = _mm256_load_ps(cr.b_out + 16);
            __m256 o3 = _mm256_load_ps(cr.b_out + 24);
            __m256 o4 = _mm256_load_ps(cr.b_out + 32);
            __m256 o5 = _mm256_load_ps(cr.b_out + 40);
            __m256 o6 = _mm256_load_ps(cr.b_out + 48);
            __m256 o7 = _mm256_load_ps(cr.b_out + 56);
            __m256 o8 = _mm256_load_ps(cr.b_out + 64);
            __m256 o9 = _mm256_load_ps(cr.b_out + 72);
            for (int j = 0; j < 64; ++j) {
                const __m256 x = _mm256_broadcast_ss(phi + j);
                const float* w = cr.w_out_T[j];
                o0 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  0), o0);
                o1 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  8), o1);
                o2 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 16), o2);
                o3 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 24), o3);
                o4 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 32), o4);
                o5 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 40), o5);
                o6 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 48), o6);
                o7 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 56), o7);
                o8 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 64), o8);
                o9 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 72), o9);
            }
            for (int k = 0; k < 24; ++k) {
                const __m256 x = _mm256_broadcast_ss(relu_kinks + k);
                const float* w = cr.w_out_T[64 + k];
                o0 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  0), o0);
                o1 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  8), o1);
                o2 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 16), o2);
                o3 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 24), o3);
                o4 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 32), o4);
                o5 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 40), o5);
                o6 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 48), o6);
                o7 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 56), o7);
                o8 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 64), o8);
                o9 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 72), o9);
            }
            _mm256_store_ps(logits +  0, o0);
            _mm256_store_ps(logits +  8, o1);
            _mm256_store_ps(logits + 16, o2);
            _mm256_store_ps(logits + 24, o3);
            _mm256_store_ps(logits + 32, o4);
            _mm256_store_ps(logits + 40, o5);
            _mm256_store_ps(logits + 48, o6);
            _mm256_store_ps(logits + 56, o7);
            _mm256_store_ps(logits + 64, o8);
            _mm256_store_ps(logits + 72, o9);
#else
            std::memcpy(logits, cr.b_out, dcfn_detail::OUT_CLASSES * sizeof(float));
            for (int j = 0; j < 64; ++j)
                for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) logits[c] += phi[j] * cr.w_out_T[j][c];
            for (int k = 0; k < 24; ++k)
                for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) logits[c] += relu_kinks[k] * cr.w_out_T[64 + k][c];
#endif
        } else {
            const auto& rr = ctx.race;
#if defined(BGBOT_DCFN_AVX2)
            __m256 o0 = _mm256_load_ps(rr.b_out +  0);
            __m256 o1 = _mm256_load_ps(rr.b_out +  8);
            __m256 o2 = _mm256_load_ps(rr.b_out + 16);
            __m256 o3 = _mm256_load_ps(rr.b_out + 24);
            __m256 o4 = _mm256_load_ps(rr.b_out + 32);
            __m256 o5 = _mm256_load_ps(rr.b_out + 40);
            __m256 o6 = _mm256_load_ps(rr.b_out + 48);
            __m256 o7 = _mm256_load_ps(rr.b_out + 56);
            __m256 o8 = _mm256_load_ps(rr.b_out + 64);
            __m256 o9 = _mm256_load_ps(rr.b_out + 72);
            for (int j = 0; j < 48; ++j) {
                const __m256 x = _mm256_broadcast_ss(phi + j);
                const float* w = rr.w_out_T[j];
                o0 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  0), o0);
                o1 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  8), o1);
                o2 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 16), o2);
                o3 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 24), o3);
                o4 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 32), o4);
                o5 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 40), o5);
                o6 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 48), o6);
                o7 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 56), o7);
                o8 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 64), o8);
                o9 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 72), o9);
            }
            for (int k = 0; k < 16; ++k) {
                const __m256 x = _mm256_broadcast_ss(relu_kinks + k);
                const float* w = rr.w_out_T[48 + k];
                o0 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  0), o0);
                o1 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  8), o1);
                o2 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 16), o2);
                o3 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 24), o3);
                o4 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 32), o4);
                o5 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 40), o5);
                o6 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 48), o6);
                o7 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 56), o7);
                o8 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 64), o8);
                o9 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 72), o9);
            }
            _mm256_store_ps(logits +  0, o0);
            _mm256_store_ps(logits +  8, o1);
            _mm256_store_ps(logits + 16, o2);
            _mm256_store_ps(logits + 24, o3);
            _mm256_store_ps(logits + 32, o4);
            _mm256_store_ps(logits + 40, o5);
            _mm256_store_ps(logits + 48, o6);
            _mm256_store_ps(logits + 56, o7);
            _mm256_store_ps(logits + 64, o8);
            _mm256_store_ps(logits + 72, o9);
#else
            std::memcpy(logits, rr.b_out, dcfn_detail::OUT_CLASSES * sizeof(float));
            for (int j = 0; j < 48; ++j)
                for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) logits[c] += phi[j] * rr.w_out_T[j][c];
            for (int k = 0; k < 16; ++k)
                for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) logits[c] += relu_kinks[k] * rr.w_out_T[48 + k][c];
#endif
        }

        const auto mask = dcfn_detail::outcome_structural_mask78(limits, ci);
        float max_l = -1e30f;
        for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) {
            if (mask[c] && logits[c] > max_l) max_l = logits[c];
        }
        CubefulOutcomes out{};
        out.start_cube = std::max(1, ci.cube_value);
        out.start_owner = dcfn_detail::owner_to_code(ci.owner);
        float sum_e = 0.0f;
        for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) {
            if (mask[c]) {
                const float e = std::exp(std::clamp(logits[c] - max_l, -40.0f, 0.0f));
                out.p[c] = e;
                sum_e += e;
            } else {
                out.p[c] = 0.0f;
            }
        }
        if (sum_e > 0.0f) {
            const float inv = 1.0f / sum_e;
            for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) out.p[c] *= inv;
        } else {
            out.p[1] = 0.5f;
            out.p[5] = 0.5f;
        }
        return out;
    }

    inline DirectCubeDecision eval_cube_from_phi(
        const Board& roller_board,
        const float* __restrict phi,
        const ridge_detail::OutcomeLimits& limits,
        bool race,
        const CubeInfo& roller_ci,
        bool with_outcomes = false) const
    {
        const GameResult over = check_game_over(roller_board);
        int award = static_cast<int>(over);
        if (!award) award = ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
        if (award != 0) {
            CubeInfo taken = roller_ci;
            taken.cube_value = 2 * roller_ci.cube_value;
            taken.owner = CubeOwner::OPPONENT;
            const float nd = dcfn_detail::award_equity_norm(award, roller_ci);
            const auto o_nd = dcfn_detail::terminal_award_outcomes(award, roller_ci);
            if (over != GameResult::NOT_OVER) {
                return {nd, nd, 1.0f, nd, false, true, false, o_nd, o_nd, o_nd};
            }
            const float tk = dcfn_detail::award_equity_norm(award, taken);
            const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
            return dcfn_detail::combine_nd_take_direct(nd, tk, roller_ci,
                                                        std::numeric_limits<float>::infinity(),
                                                        &o_nd, &o_tk);
        }

        alignas(32) float kinks_nd[24]{};
        const float nd = eval_branch_from_phi(phi, limits, race, roller_ci, with_outcomes ? kinks_nd : nullptr);
        CubefulOutcomes o_nd{};
        if (with_outcomes) {
            o_nd = eval_outcomes_from_phi_and_kinks(phi, kinks_nd, limits, race, roller_ci);
        }

        if (!can_double(roller_ci)) {
            return {nd, nd, 1.0f, nd, false, true, false, o_nd, o_nd, o_nd};
        }

        CubeInfo taken = roller_ci;
        taken.cube_value = 2 * roller_ci.cube_value;
        taken.owner = CubeOwner::OPPONENT;
        alignas(32) float kinks_tk[24]{};
        const float tk = eval_branch_from_phi(phi, limits, race, taken, with_outcomes ? kinks_tk : nullptr);
        CubefulOutcomes o_tk{};
        if (with_outcomes) {
            o_tk = eval_outcomes_from_phi_and_kinks(phi, kinks_tk, limits, race, taken);
        }

        float bev_cap = std::numeric_limits<float>::infinity();
        if (roller_ci.is_money() && roller_ci.max_cube_value > 0 && can_beaver(roller_ci)) {
            CubeInfo bev_ci = roller_ci;
            bev_ci.cube_value = 4 * roller_ci.cube_value;
            bev_ci.owner = CubeOwner::OPPONENT;
            bev_cap = 4.0f * eval_branch_from_phi(phi, limits, race, bev_ci);
        }
        return dcfn_detail::combine_nd_take_direct(
            nd, tk, roller_ci, bev_cap,
            with_outcomes ? &o_nd : nullptr,
            with_outcomes ? &o_tk : nullptr);
    }

    // 1-Ply Pre-Roll Cube Decision (always returns cubeful equities + 14-way CubefulOutcomes)
    DirectCubeDecision evaluate_cube_1ply(
        const Board& roller_board, const CubeInfo& roller_ci, bool with_outcomes = true) const
    {
        const GameResult over = check_game_over(roller_board);
        int award = static_cast<int>(over);
        if (!award) award = ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
        if (award != 0) {
            CubeInfo taken = roller_ci;
            taken.cube_value = 2 * roller_ci.cube_value;
            taken.owner = CubeOwner::OPPONENT;
            const float nd = dcfn_detail::award_equity_norm(award, roller_ci);
            const auto o_nd = dcfn_detail::terminal_award_outcomes(award, roller_ci);
            if (over != GameResult::NOT_OVER) {
                return {nd, nd, 1.0f, nd, false, true, false, o_nd, o_nd, o_nd};
            }
            const float tk = dcfn_detail::award_equity_norm(award, taken);
            const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
            return dcfn_detail::combine_nd_take_direct(nd, tk, roller_ci,
                                                        std::numeric_limits<float>::infinity(),
                                                        &o_nd, &o_tk);
        }

        const Board post_b = flip(roller_board);
        const bool race = is_race(roller_board);
        const auto limits = ridge_detail::outcome_limits(roller_board, race);
        const auto [rp, op] = pip_counts(roller_board);

        alignas(32) float phi[64];
        if (!probe_phi_cache(post_b, phi)) {
            alignas(32) float stem[1024];
            alignas(32) float inp[160]{};
            alignas(32) float h0[256];
            if (!race) {
                cont_net_->save_stem_base(post_b, stem, inp, false);
                cont_net_->stem_to_h0(stem, h0);
                build_phi_contact64(h0, inp, select_contact_head(post_b), limits, rp, op, phi);
            } else {
                race_net_->save_stem_base(post_b, stem, inp, false);
                race_net_->stem_to_h0(stem, h0);
                build_phi_race48(post_b, h0, inp, limits, rp, op, phi);
            }
            store_phi_cache(post_b, phi);
        }
        return eval_cube_from_phi(roller_board, phi, limits, race, roller_ci, with_outcomes);
    }

    // 1-Ply Checker Play using Incremental Sparse NNUE Stem Deltas + CubefulOutcomes
    std::vector<DirectMoveEval> evaluate_checker_1ply(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        bool with_outcomes = true) const
    {
        std::vector<Board> cands;
        cands.reserve(32);
        possible_boards_unsorted(mover_board, die1, die2, cands);
        std::vector<DirectMoveEval> out;
        if (cands.empty()) return out;

        const int n = static_cast<int>(cands.size());
        out.resize(n);
        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);

        const bool pre_race = is_race(mover_board);
        const int parent_head = (!pre_race && !canonical_1ply_) ? select_contact_head(mover_board) : -1;

        alignas(32) float cont_stem[1024], cont_inp[160]{};
        alignas(32) float race_stem[1024], race_inp[160]{};
        bool has_cont = false, has_race = false;

        for (int i = 0; i < n; ++i) {
            const Board& post_b = cands[i];
            const Board opp_b = flip(post_b);
            const GameResult over = check_game_over(opp_b);
            int award = static_cast<int>(over);
            if (!award) award = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
            if (award != 0) {
                if (over != GameResult::NOT_OVER) {
                    const float opp_opt = dcfn_detail::award_equity_norm(award, opp_ci);
                    const auto opp_o = dcfn_detail::terminal_award_outcomes(award, opp_ci);
                    out[i] = {post_b, -opp_opt, 0.0f, dcfn_detail::flip_outcomes(opp_o)};
                } else {
                    CubeInfo taken = opp_ci;
                    taken.cube_value = 2 * opp_ci.cube_value;
                    taken.owner = CubeOwner::OPPONENT;
                    const auto o_nd = dcfn_detail::terminal_award_outcomes(award, opp_ci);
                    const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
                    const auto cd = dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(award, opp_ci),
                        dcfn_detail::award_equity_norm(award, taken),
                        opp_ci, std::numeric_limits<float>::infinity(), &o_nd, &o_tk);
                    out[i] = {post_b, -cd.optimal_equity, 0.0f, dcfn_detail::flip_outcomes(cd.outcomes_optimal)};
                }
                continue;
            }

            const bool race = is_race(post_b);
            const auto limits = ridge_detail::outcome_limits(opp_b, race);
            const auto [rp, op] = pip_counts(opp_b);
            alignas(32) float h0[256];
            alignas(32) float phi[64];

            if (!race) {
                if (!has_cont) {
                    cont_net_->save_stem_base(mover_board, cont_stem, cont_inp, false);
                    has_cont = true;
                }
                int resolved_h = parent_head;
                cont_net_->forward_board_delta(post_b, mover_board, cont_stem, cont_inp,
                                               parent_head, true,
                                               (parent_head < 0) ? &resolved_h : nullptr,
                                               nullptr, h0);
                const auto* ce = cont_net_->lookup_h0_cache(post_b);
                const int h_use = (parent_head >= 0) ? parent_head : resolved_h;
                build_phi_contact64(h0, ce ? ce->g44 : cont_inp, h_use, limits, rp, op, phi);
            } else {
                if (!has_race) {
                    race_net_->save_stem_base(mover_board, race_stem, race_inp, false);
                    has_race = true;
                }
                race_net_->forward_board_delta(post_b, mover_board, race_stem, race_inp,
                                               0, true, nullptr, nullptr, h0);
                const auto* re = race_net_->lookup_h0_cache(post_b);
                build_phi_race48(post_b, h0, re ? re->g44 : race_inp, limits, rp, op, phi);
            }
            const auto opp_cd = eval_cube_from_phi(opp_b, phi, limits, race, opp_ci, with_outcomes);
            out[i] = {
                post_b,
                -opp_cd.optimal_equity,
                0.0f,
                with_outcomes ? dcfn_detail::flip_outcomes(opp_cd.outcomes_optimal) : CubefulOutcomes{}
            };
        }

        std::sort(out.begin(), out.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
            if (a.equity != b.equity) return a.equity > b.equity;
            return a.board < b.board;
        });
        const float best_eq = out[0].equity;
        for (auto& m : out) m.equity_diff = m.equity - best_eq;
        return out;
    }

    // =========================================================================
    // N-Ply (2P, 3P, 4P) Pure Scalar-Cubeful Expectiminimax + PV CubefulOutcomes
    // =========================================================================
    void clear_search_cache() const {
        cache_gen_.fetch_add(1, std::memory_order_relaxed);
    }

    DirectCubeDecision evaluate_cube_nply(
        const Board& roller_board, const CubeInfo& roller_ci, int n_plies,
        bool with_outcomes = true) const
    {
        if (n_plies <= 1) return evaluate_cube_1ply(roller_board, roller_ci, with_outcomes);
        const int award = dcfn_detail::exact_board_award(roller_board);
        if (award != 0) return evaluate_cube_1ply(roller_board, roller_ci, with_outcomes);

        CubeInfo branches[3];
        int cci = 1;
        branches[0] = roller_ci;
        const bool legal = can_double(roller_ci);
        bool has_cap_bev = false;
        if (legal) {
            CubeInfo tk = roller_ci;
            tk.cube_value = 2 * roller_ci.cube_value;
            tk.owner = CubeOwner::OPPONENT;
            branches[cci++] = tk;
            if (roller_ci.is_money() && roller_ci.max_cube_value > 0 && can_beaver(roller_ci)) {
                CubeInfo bv = roller_ci;
                bv.cube_value = 4 * roller_ci.cube_value;
                bv.owner = CubeOwner::OPPONENT;
                branches[cci++] = bv;
                has_cap_bev = true;
            }
        }

        float vals[3]{};
        eval_nply_recursive(roller_board, branches, cci, n_plies, /*is_root_fixed=*/true, vals, 0);

        const bool is_match = !roller_ci.is_money();
        auto to_branch_eq = [&](float v, const CubeInfo& bc) -> float {
            if (!is_match) return v;
            return mwc2eq(v, bc.match.away1, bc.match.away2, bc.cube_value, bc.match.is_crawford);
        };

        const float nd_eq = to_branch_eq(vals[0], branches[0]);
        CubefulOutcomes o_nd{};
        if (with_outcomes) {
            o_nd = propagate_branch_outcomes_21(roller_board, branches[0], 2);
        }
        if (!legal) {
            return {nd_eq, nd_eq, 1.0f, nd_eq, false, true, false, o_nd, o_nd, o_nd};
        }
        const float tk_eq = to_branch_eq(vals[1], branches[1]);
        CubefulOutcomes o_tk{};
        if (with_outcomes) {
            o_tk = propagate_branch_outcomes_21(roller_board, branches[1], 2);
        }
        const float bev_eq = has_cap_bev ? (4.0f * to_branch_eq(vals[2], branches[2]))
                                         : std::numeric_limits<float>::infinity();
        return dcfn_detail::combine_nd_take_direct(
            nd_eq, tk_eq, roller_ci, bev_eq,
            with_outcomes ? &o_nd : nullptr,
            with_outcomes ? &o_tk : nullptr);
    }

    std::vector<DirectMoveEval> evaluate_checker_nply(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        int n_plies, int filter_max_moves = 5, float filter_threshold = 0.08f,
        bool with_outcomes = true,
        const std::vector<Board>* force_boards = nullptr) const
    {
        auto moves_1p = evaluate_checker_1ply(mover_board, die1, die2, mover_ci, with_outcomes);
        if (n_plies <= 1 || moves_1p.size() <= 1) return moves_1p;

        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        const int n = static_cast<int>(moves_1p.size());
        int n_surv = 0;
        for (int i = 0; i < n; ++i) {
            if (i == 0 || (n_surv < filter_max_moves && -moves_1p[i].equity_diff <= filter_threshold)) {
                ++n_surv;
            }
        }
        n_surv = std::max(std::min(2, n), n_surv);

        auto rescore_move = [&](int idx) {
            const Board opp_b = flip(moves_1p[idx].board);
            const GameResult over = check_game_over(opp_b);
            moves_1p[idx].eval_ply = static_cast<int16_t>(n_plies);
            if (over != GameResult::NOT_OVER) {
                moves_1p[idx].equity = -dcfn_detail::award_equity_norm(static_cast<int>(over), opp_ci);
                if (with_outcomes) {
                    moves_1p[idx].outcomes = dcfn_detail::flip_outcomes(
                        dcfn_detail::terminal_award_outcomes(static_cast<int>(over), opp_ci));
                }
                return;
            }
            const auto cd = evaluate_cube_nply(opp_b, opp_ci, n_plies, false);
            moves_1p[idx].equity = -cd.optimal_equity;
        };

        std::vector<bool> rescored(n, false);
        for (int i = 0; i < n_surv; ++i) {
            rescore_move(i);
            rescored[i] = true;
        }
        if (force_boards && !force_boards->empty()) {
            for (int i = n_surv; i < n; ++i) {
                for (const auto& fb : *force_boards) {
                    if (moves_1p[i].board == fb) {
                        rescore_move(i);
                        rescored[i] = true;
                        break;
                    }
                }
            }
        }

        while (true) {
            int best1 = 0, best2 = (n > 1 ? 1 : 0);
            if (n > 1 && moves_1p[1].equity > moves_1p[0].equity) std::swap(best1, best2);
            for (int i = 2; i < n; ++i) {
                if (moves_1p[i].equity > moves_1p[best1].equity) {
                    best2 = best1;
                    best1 = i;
                } else if (moves_1p[i].equity > moves_1p[best2].equity) {
                    best2 = i;
                }
            }
            int promote = -1;
            if (!rescored[best1]) promote = best1;
            else if (n > 1 && !rescored[best2]) promote = best2;
            if (promote < 0) break;
            rescore_move(promote);
            rescored[promote] = true;
        }

        if (with_outcomes) {
            for (int i = 0; i < n; ++i) {
                if (!rescored[i]) continue;
                const Board opp_b = flip(moves_1p[i].board);
                if (check_game_over(opp_b) != GameResult::NOT_OVER) continue;
                const auto o_nd = propagate_branch_outcomes_21(opp_b, opp_ci, 2);
                if (!can_double(opp_ci)) {
                    moves_1p[i].outcomes = dcfn_detail::flip_outcomes(o_nd);
                } else {
                    const auto cd1 = evaluate_cube_1ply(opp_b, opp_ci, false);
                    if (!cd1.should_double) {
                        moves_1p[i].outcomes = dcfn_detail::flip_outcomes(o_nd);
                    } else if (!cd1.should_take) {
                        moves_1p[i].outcomes = dcfn_detail::flip_outcomes(dcfn_detail::pass_outcomes(opp_ci));
                    } else {
                        CubeInfo tk = opp_ci;
                        tk.cube_value = 2 * opp_ci.cube_value;
                        tk.owner = CubeOwner::OPPONENT;
                        const auto o_tk = propagate_branch_outcomes_21(opp_b, tk, 2);
                        const auto esc = cd1.is_beaver
                            ? dcfn_detail::escalate_beaver_outcomes(o_tk, opp_ci)
                            : dcfn_detail::escalate_take_outcomes(o_tk, opp_ci);
                        moves_1p[i].outcomes = dcfn_detail::flip_outcomes(esc);
                    }
                }
            }
        }

        std::sort(moves_1p.begin(), moves_1p.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
            if (a.equity != b.equity) return a.equity > b.equity;
            return a.board < b.board;
        });
        const float best_eq = moves_1p[0].equity;
        for (auto& m : moves_1p) m.equity_diff = m.equity - best_eq;
        return moves_1p;
    }

    // =========================================================================
    // 1T, 2T, 3T & Full Rollouts (Direct Cubeful + VR + Monte-Carlo Outcomes!)
    // =========================================================================
    DirectCubeDecision evaluate_cube_rollout(
        const Board& roller_board,
        const CubeInfo& roller_ci,
        int level_code, // 1 = 1T, 2 = 2T, 3 = 3T, 0 = full/custom rollout
        int n_trials_override = 0,
        uint32_t seed = 42,
        int n_inner_threads = 1,
        int trunc_depth_override = -1,
        int dec_ply_override = -1,
        int late_ply_override = -1,
        int late_thresh_override = -1,
        int leaf_ply_override = -1) const
    {
        const int award = dcfn_detail::exact_board_award(roller_board);
        if (award != 0) return evaluate_cube_1ply(roller_board, roller_ci, true);

        const int default_trials = (level_code == 0) ? 1296 : ((level_code >= 2) ? 360 : 72);
        const int n_trials = (n_trials_override > 0) ? std::max(36, (n_trials_override / 36) * 36) : default_trials;
        int trunc_depth = (level_code == 0) ? 200 : ((level_code >= 2) ? 7 : 5);
        if (trunc_depth_override >= 0) trunc_depth = (trunc_depth_override == 0) ? 200 : trunc_depth_override;

        int dec_ply = (level_code >= 3) ? 3 : ((level_code == 2) ? 2 : 1);
        if (dec_ply_override > 0) dec_ply = dec_ply_override;

        int late_ply = (level_code >= 3) ? 2 : ((level_code == 0) ? dec_ply : 1);
        if (late_ply_override > 0) late_ply = late_ply_override;

        int late_thresh = (level_code >= 3) ? 2 : ((level_code == 0) ? 20 : 1);
        if (late_thresh_override >= 0) late_thresh = late_thresh_override;

        int leaf_ply = (level_code >= 3) ? 3 : ((level_code == 2) ? 2 : dec_ply);
        if (leaf_ply_override > 0) leaf_ply = leaf_ply_override;

        CubefulOutcomes o_nd{};
        float se_nd = 0.0f;
        const float nd = rollout_branch_value(
            roller_board, roller_ci, n_trials, trunc_depth, dec_ply, late_ply, late_thresh, leaf_ply, seed, &o_nd, n_inner_threads, &se_nd);
        if (!can_double(roller_ci)) {
            DirectCubeDecision cd{nd, nd, 1.0f, nd, false, true, false, o_nd, o_nd, o_nd, se_nd, 0.0f};
            return cd;
        }
        CubeInfo taken = roller_ci;
        taken.cube_value = 2 * roller_ci.cube_value;
        taken.owner = CubeOwner::OPPONENT;
        CubefulOutcomes o_tk{};
        float se_tk = 0.0f;
        const float tk = rollout_branch_value(
            roller_board, taken, n_trials, trunc_depth, dec_ply, late_ply, late_thresh, leaf_ply, seed, &o_tk, n_inner_threads, &se_tk);
        auto cd = dcfn_detail::combine_nd_take_direct(
            nd, tk, roller_ci, std::numeric_limits<float>::infinity(), &o_nd, &o_tk);
        cd.equity_nd_se = se_nd;
        if (roller_ci.is_money()) {
            cd.equity_dt_se = (cd.is_beaver ? 4.0f : 2.0f) * se_tk;
        } else {
            const auto& m = roller_ci.match;
            const float mwc_hi = eq2mwc(tk + se_tk, m.away1, m.away2, 2 * roller_ci.cube_value, m.is_crawford);
            const float dt_hi = mwc2eq(mwc_hi, m.away1, m.away2, roller_ci.cube_value, m.is_crawford);
            cd.equity_dt_se = std::abs(dt_hi - cd.equity_dt);
        }
        return cd;
    }

    std::vector<DirectMoveEval> evaluate_checker_rollout(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        int level_code, int n_trials_override = 0, uint32_t seed = 42,
        int filter_max_moves = 5, float filter_threshold = 0.08f,
        int n_inner_threads = 1,
        int trunc_depth_override = -1,
        int dec_ply_override = -1,
        int late_ply_override = -1,
        int late_thresh_override = -1,
        int leaf_ply_override = -1,
        const std::vector<Board>* force_boards = nullptr) const
    {
        const int screen_ply = (level_code >= 2 || level_code == 0) ? 2 : 1;
        auto moves = evaluate_checker_nply(mover_board, die1, die2, mover_ci, screen_ply, 8, 0.16f, true);
        if (moves.size() <= 1) return moves;

        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        const int n = static_cast<int>(moves.size());
        int n_surv = 0;
        for (int i = 0; i < n; ++i) {
            if (i == 0 || (n_surv < filter_max_moves && -moves[i].equity_diff <= filter_threshold)) {
                ++n_surv;
            }
        }
        n_surv = std::max(std::min(2, n), n_surv);

        std::vector<bool> to_roll(n, false);
        for (int i = 0; i < n_surv; ++i) to_roll[i] = true;
        if (force_boards && !force_boards->empty()) {
            for (int i = n_surv; i < n; ++i) {
                for (const auto& fb : *force_boards) {
                    if (moves[i].board == fb) { to_roll[i] = true; break; }
                }
            }
        }

        auto rollout_one = [&](int idx) {
            const Board opp_b = flip(moves[idx].board);
            const GameResult over = check_game_over(opp_b);
            moves[idx].eval_ply = 0; // Rollout
            if (over != GameResult::NOT_OVER) {
                moves[idx].equity = -dcfn_detail::award_equity_norm(static_cast<int>(over), opp_ci);
                moves[idx].outcomes = dcfn_detail::flip_outcomes(
                    dcfn_detail::terminal_award_outcomes(static_cast<int>(over), opp_ci));
                moves[idx].std_error = 0.0f;
                return;
            }
            const auto cd = evaluate_cube_rollout(
                opp_b, opp_ci, level_code, n_trials_override, seed, n_inner_threads,
                trunc_depth_override, dec_ply_override, late_ply_override, late_thresh_override, leaf_ply_override);
            moves[idx].equity = -cd.optimal_equity;
            moves[idx].outcomes = dcfn_detail::flip_outcomes(cd.outcomes_optimal);
            moves[idx].std_error = (!cd.should_double) ? cd.equity_nd_se : (cd.should_take ? cd.equity_dt_se : 0.0f);
        };

        for (int i = 0; i < n; ++i) {
            if (to_roll[i]) rollout_one(i);
        }

        // Promote any stale filter-only move that floated into top 2!
        while (true) {
            int best1 = 0, best2 = (n > 1 ? 1 : 0);
            if (n > 1 && moves[1].equity > moves[0].equity) std::swap(best1, best2);
            for (int i = 2; i < n; ++i) {
                if (moves[i].equity > moves[best1].equity) { best2 = best1; best1 = i; }
                else if (moves[i].equity > moves[best2].equity) { best2 = i; }
            }
            int promote = -1;
            if (!to_roll[best1]) promote = best1;
            else if (n > 1 && !to_roll[best2]) promote = best2;
            if (promote < 0) break;
            rollout_one(promote);
            to_roll[promote] = true;
        }

        std::sort(moves.begin(), moves.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
            if (a.equity != b.equity) return a.equity > b.equity;
            return a.board < b.board;
        });
        const float best_eq = moves[0].equity;
        for (auto& m : moves) m.equity_diff = m.equity - best_eq;
        return moves;
    }

private:
    static constexpr size_t SHARED_TT_SIZE = (1u << 18);
    static constexpr size_t SHARED_TT_MASK = SHARED_TT_SIZE - 1u;

    inline static std::atomic<uint64_t> next_id_{1};
    mutable std::atomic<uint64_t> cache_gen_{1};

    uint64_t engine_id_ = 0;
    DcfnHeader hdr_{};
    bool canonical_1ply_ = false;
    int bif_policy_ = 1; // Default Policy 1: BifurcateTop (proven Phase-1 optimal!)
    float bif_margin_ = 0.005f;

    std::shared_ptr<const HybridNNUENet> race_net_;
    std::shared_ptr<const HybridNNUENet> cont_net_;
    mutable std::vector<dcfn_detail::SharedCacheSlot> shared_tt_;

    std::vector<float> ct_w_T_, ct_b_;
    std::vector<float> rt_w_T_, rt_b_;
    std::vector<float> hyp_w1_, hyp_b1_, hyp_w2_, hyp_b2_;
    std::vector<float> hyp_w_cont_, hyp_b_cont_;
    std::vector<float> hyp_w_race_, hyp_b_race_;

    static inline float branch_eq_to_tree_val(float eq, const CubeInfo& ci) {
        if (ci.is_money()) return eq;
        return eq2mwc(eq, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
    }

    static inline float award_to_tree_val(int signed_award, const CubeInfo& ci) {
        if (ci.is_money()) {
            if (ci.jacoby_active() && !cube_is_dead(ci))
                return signed_award > 0 ? 1.0f : -1.0f;
            return static_cast<float>(signed_award);
        }
        return get_met_after(ci.match.away1, ci.match.away2,
                             ci.cube_value * std::abs(signed_award),
                             signed_award > 0, ci.match.is_crawford);
    }

    inline uint64_t search_cache_key(const Board& b, const CubeInfo* aci, int cci, int plies, bool is_root_fixed) const {
        uint64_t h = engine_id_ ^ (static_cast<uint64_t>(plies) * 0x9E3779B97F4A7C15ULL) ^ (is_root_fixed ? 0xF00DULL : 0xCAFEULL);
        h ^= (static_cast<uint64_t>(bif_policy_) << 24);
        for (int i = 0; i < 26; ++i) {
            h ^= static_cast<uint64_t>(b[i] + 32);
            h *= 0x100000001B3ULL;
        }
        for (int s = 0; s < cci; ++s) {
            const auto& c = aci[s];
            uint64_t ck = (c.cube_value <= 0) ? 0xDEADULL : dcfn_detail::context_key(0, c);
            h ^= ck + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
        return h ? h : 1ULL;
    }

    inline bool probe_shared_tt(uint64_t key, uint64_t gen, const Board& b, int plies, int cci, float* out_vals) const {
        if (cci > 16) return false;
        const auto& slot = shared_tt_[static_cast<size_t>(key) & SHARED_TT_MASK];
        const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
        if ((s1 & 1ULL) || s1 == 0) return false;
        const uint64_t k = slot.key;
        const uint64_t g = slot.gen;
        const int16_t pl = slot.plies;
        const int16_t cc = slot.cci;
        const Board bd = slot.board;
        float tmp[16];
        for (int i = 0; i < cci; ++i) tmp[i] = slot.vals[i];
        const uint64_t s2 = slot.seq.load(std::memory_order_acquire);
        if (s1 != s2 || g != gen || k != key || pl != plies || cc != cci || bd != b) return false;
        std::memcpy(out_vals, tmp, static_cast<size_t>(cci) * sizeof(float));
        return true;
    }

    inline void store_shared_tt(uint64_t key, uint64_t gen, const Board& b, int plies, int cci, const float* vals) const {
        if (cci > 16) return;
        auto& slot = shared_tt_[static_cast<size_t>(key) & SHARED_TT_MASK];
        uint64_t cur = slot.seq.load(std::memory_order_relaxed);
        if (cur & 1ULL) return; // another thread currently writing this slot; skip without blocking
        if (!slot.seq.compare_exchange_strong(cur, cur + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
        slot.key = key;
        slot.gen = gen;
        slot.board = b;
        slot.plies = static_cast<int16_t>(plies);
        slot.cci = static_cast<int16_t>(cci);
        for (int i = 0; i < cci; ++i) slot.vals[i] = vals[i];
        slot.seq.store(cur + 2ULL, std::memory_order_release);
    }

    static inline uint64_t hash_post_board(const Board& b) {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int i = 0; i < 26; ++i) {
            h ^= static_cast<uint64_t>(b[i] + 32);
            h *= 0x100000001B3ULL;
        }
        return h ? h : 1ULL;
    }

    static inline std::vector<dcfn_detail::PhiCacheSlot>& tls_phi_table() {
        static constexpr size_t PHI_CACHE_SIZE = 8192;
        static thread_local std::vector<dcfn_detail::PhiCacheSlot> tbl;
        if (tbl.size() != PHI_CACHE_SIZE) tbl.resize(PHI_CACHE_SIZE);
        return tbl;
    }

    inline bool probe_phi_cache(const Board& post_b, float* __restrict phi_out) const {
        const uint64_t k = hash_post_board(post_b);
        auto& tbl = tls_phi_table();
        const auto& slot = tbl[static_cast<size_t>(k) & (tbl.size() - 1)];
        if (slot.engine_id == engine_id_ && slot.key == k && slot.post_b == post_b) {
            std::memcpy(phi_out, slot.phi, 64 * sizeof(float));
            return true;
        }
        return false;
    }

    inline void store_phi_cache(const Board& post_b, const float* __restrict phi_in) const {
        const uint64_t k = hash_post_board(post_b);
        auto& tbl = tls_phi_table();
        auto& slot = tbl[static_cast<size_t>(k) & (tbl.size() - 1)];
        slot.engine_id = engine_id_;
        slot.key = k;
        slot.post_b = post_b;
        std::memcpy(slot.phi, phi_in, 64 * sizeof(float));
    }

    inline void extract_post_phi(
        const Board& pre_b,
        const Board& post_b,
        const Board& opp_b,
        bool race,
        int parent_head,
        const ridge_detail::OutcomeLimits& limits,
        int rp, int op,
        float* __restrict cont_stem, float* __restrict cont_inp, bool& has_cont,
        float* __restrict race_stem, float* __restrict race_inp, bool& has_race,
        float* __restrict phi_out) const
    {
        const bool can_cache_phi = (parent_head < 0) || race;
        if (can_cache_phi && probe_phi_cache(post_b, phi_out)) {
            return;
        }
        alignas(32) float h0[256];
        if (!race) {
            if (!has_cont) {
                cont_net_->save_stem_base(pre_b, cont_stem, cont_inp, false);
                has_cont = true;
            }
            int resolved_h = parent_head;
            cont_net_->forward_board_delta(post_b, pre_b, cont_stem, cont_inp,
                                           parent_head, true,
                                           (parent_head < 0) ? &resolved_h : nullptr,
                                           nullptr, h0);
            const auto* ce = cont_net_->lookup_h0_cache(post_b);
            const int h_use = (parent_head >= 0) ? parent_head : resolved_h;
            build_phi_contact64(h0, ce ? ce->g44 : cont_inp, h_use, limits, rp, op, phi_out);
        } else {
            if (!has_race) {
                race_net_->save_stem_base(pre_b, race_stem, race_inp, false);
                has_race = true;
            }
            race_net_->forward_board_delta(post_b, pre_b, race_stem, race_inp,
                                           0, true, nullptr, nullptr, h0);
            const auto* re = race_net_->lookup_h0_cache(post_b);
            build_phi_race48(post_b, h0, re ? re->g44 : race_inp, limits, rp, op, phi_out);
        }
        if (can_cache_phi) {
            store_phi_cache(post_b, phi_out);
        }
    }

    // Fast principal-variation 21-roll CubefulOutcomes propagation for N-ply decisions
    CubefulOutcomes propagate_branch_outcomes_21(
        const Board& board, const CubeInfo& branch_ci, int plies_rem) const
    {
        const int award = dcfn_detail::exact_board_award(board);
        if (award != 0 || plies_rem <= 1) {
            return evaluate_cube_1ply(board, branch_ci, true).outcomes_nd;
        }

        const CubeInfo opp_ci = flip_cube_perspective(branch_ci);
        CubefulOutcomes acc{};
        acc.start_cube = std::max(1, branch_ci.cube_value);
        acc.start_owner = dcfn_detail::owner_to_code(branch_ci.owner);
        std::vector<Board> cands;
        cands.reserve(32);

        alignas(32) float cont_stem[1024], cont_inp[160]{};
        alignas(32) float race_stem[1024], race_inp[160]{};
        bool has_cont = false, has_race = false;
        const bool pre_race = is_race(board);
        const int parent_head = (!pre_race && !canonical_1ply_) ? select_contact_head(board) : -1;

        for (int r = 0; r < 21; ++r) {
            const auto& roll = dcfn_detail::ROLLS_21[r];
            const float w = static_cast<float>(roll.weight) * (1.0f / 36.0f);
            cands.clear();
            possible_boards_unsorted(board, roll.d1, roll.d2, cands);

            CubefulOutcomes mover_o{};
            if (cands.empty()) {
                const Board opp_b = flip(board);
                const auto opp_cd = (plies_rem - 1 <= 1)
                    ? evaluate_cube_1ply(opp_b, opp_ci, true)
                    : evaluate_cube_nply(opp_b, opp_ci, plies_rem - 1, true);
                mover_o = dcfn_detail::flip_outcomes(opp_cd.outcomes_optimal);
            } else {
                int best_c = 0;
                float best_eq = -1e30f;
                alignas(32) float best_phi[64]{};
                ridge_detail::OutcomeLimits best_lim{};
                bool best_rc = false;
                bool best_is_term = false;

                for (int c = 0, nc = static_cast<int>(cands.size()); c < nc; ++c) {
                    const Board& post_b = cands[c];
                    const Board opp_b = flip(post_b);
                    const GameResult over = check_game_over(opp_b);
                    int aw = static_cast<int>(over);
                    if (!aw) aw = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
                    if (aw != 0) {
                        const auto cd_t = evaluate_cube_1ply(opp_b, opp_ci, false);
                        const float v = -cd_t.optimal_equity;
                        if (v > best_eq) {
                            best_eq = v;
                            best_c = c;
                            best_is_term = true;
                        }
                        continue;
                    }
                    const bool rc = is_race(post_b);
                    const auto lim = ridge_detail::outcome_limits(opp_b, rc);
                    const auto [rp, op] = pip_counts(opp_b);
                    alignas(32) float phi[64];
                    extract_post_phi(board, post_b, opp_b, rc, parent_head, lim, rp, op,
                                     cont_stem, cont_inp, has_cont, race_stem, race_inp, has_race, phi);
                    const auto cd_c = eval_cube_from_phi(opp_b, phi, lim, rc, opp_ci, false);
                    const float v = -cd_c.optimal_equity;
                    if (v > best_eq) {
                        best_eq = v;
                        best_c = c;
                        best_is_term = false;
                        best_lim = lim;
                        best_rc = rc;
                        std::memcpy(best_phi, phi, 64 * sizeof(float));
                    }
                }

                const Board best_opp_b = flip(cands[best_c]);
                if (plies_rem - 1 <= 1) {
                    const auto opp_cd = best_is_term
                        ? evaluate_cube_1ply(best_opp_b, opp_ci, true)
                        : eval_cube_from_phi(best_opp_b, best_phi, best_lim, best_rc, opp_ci, true);
                    mover_o = dcfn_detail::flip_outcomes(opp_cd.outcomes_optimal);
                } else {
                    const auto opp_cd = evaluate_cube_nply(best_opp_b, opp_ci, plies_rem - 1, true);
                    mover_o = dcfn_detail::flip_outcomes(opp_cd.outcomes_optimal);
                }
            }
            for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) acc.p[k] += w * mover_o.p[k];
        }
        return acc;
    }

    // Pure scalar-cubeful expectiminimax recursion (zero probabilities, lock-free shared TT!)
    void eval_nply_recursive(
        const Board& board,
        const CubeInfo* aci_in,
        int cci,
        int plies,
        bool is_root_fixed,
        float* out_vals,
        int depth_idx) const
    {
        const uint64_t cur_gen = cache_gen_.load(std::memory_order_relaxed);
        const bool can_memo = (cci <= 16);
        uint64_t key = 0;
        if (can_memo) {
            key = search_cache_key(board, aci_in, cci, plies, is_root_fixed);
            if (probe_shared_tt(key, cur_gen, board, plies, cci, out_vals)) {
                return;
            }
        }

        CubeInfo exp_aci[24];
        int exp_cci = 0;
        if (is_root_fixed) {
            // Root branches are fixed (ND / DT / optional capped beaver): omit dead -1 padding slots
            // so child levels stay compact (cci=2 -> 2 -> 4 -> 8) and hit shared_tt_ cleanly!
            exp_cci = cci;
            for (int i = 0; i < cci; ++i) {
                if (aci_in[i].cube_value > 0) {
                    exp_aci[i] = flip_cube_perspective(aci_in[i]);
                } else {
                    exp_aci[i].cube_value = -1;
                }
            }
        } else {
            exp_cci = 2 * cci;
            for (int i = 0; i < cci; ++i) {
                if (aci_in[i].cube_value > 0) {
                    exp_aci[2 * i] = flip_cube_perspective(aci_in[i]);
                } else {
                    exp_aci[2 * i].cube_value = -1;
                }
                if (aci_in[i].cube_value > 0 && can_double(aci_in[i])) {
                    CubeInfo dt = aci_in[i];
                    dt.cube_value = 2 * aci_in[i].cube_value;
                    dt.owner = CubeOwner::OPPONENT;
                    exp_aci[2 * i + 1] = flip_cube_perspective(dt);
                    if (dt.is_money() && dt.max_cube_value > 0 && can_beaver(aci_in[i])) {
                        CubeInfo bv = aci_in[i];
                        bv.cube_value = 4 * aci_in[i].cube_value;
                        bv.owner = CubeOwner::OPPONENT;
                        exp_aci[exp_cci++] = flip_cube_perspective(bv);
                    }
                } else {
                    exp_aci[2 * i + 1].cube_value = -1;
                }
            }
        }

        const bool is_money = aci_in[0].is_money();
        float sum_cf[24]{};

        struct DepthStem {
            alignas(32) float cont_stem[1024], cont_inp[160];
            alignas(32) float race_stem[1024], race_inp[160];
            bool has_cont = false, has_race = false;
        };
        static thread_local std::array<DepthStem, 16> tls_stems;
        DepthStem local_stem{};
        DepthStem& ds = (depth_idx < 16) ? tls_stems[depth_idx] : local_stem;
        ds.has_cont = false;
        ds.has_race = false;

        const bool pre_race = is_race(board);
        const int parent_head = (!pre_race && !canonical_1ply_) ? select_contact_head(board) : -1;
        static PubEval pubeval_filter;
        // Never PubEval-prune root nodes (preserves full 2-ply & root 3P/4P NN accuracy!);
        // apply fast keep=4 prefiltering only on deep interior contact nodes (!is_root_fixed) of >=3-ply trees!
        const bool deep_interior = (!is_root_fixed) && !pre_race;
        const int pf_thresh = deep_interior ? 5 : 999;
        const int pf_keep = 4;

        CubeInfo prim_mover_ci = aci_in[0];
        for (int i = 0; i < cci; ++i) {
            if (aci_in[i].cube_value > 0) { prim_mover_ci = aci_in[i]; break; }
        }

        std::vector<Board> cands;
        std::vector<Board> filtered;
        cands.reserve(32);

        struct CandLatent {
            Board opp_b;
            ridge_detail::OutcomeLimits limits;
            bool race = false;
            int exact_award = 0;
            bool over = false;
            alignas(32) float phi[64];
        };
        std::vector<CandLatent> latents;
        latents.reserve(32);

        for (int r = 0; r < 21; ++r) {
            const auto& roll = dcfn_detail::ROLLS_21[r];
            const float w = static_cast<float>(roll.weight);
            cands.clear();
            possible_boards_unsorted(board, roll.d1, roll.d2, cands);
            const int n_cand = static_cast<int>(cands.size());

            float roll_cf[24]{};

            if (n_cand == 0) {
                const Board opp_b = flip(board);
                if (plies - 1 <= 1) {
                    eval_leaf_slots(board, opp_b, exp_aci, exp_cci, parent_head, ds, roll_cf);
                } else {
                    eval_nply_recursive(opp_b, exp_aci, exp_cci, plies - 1, false, roll_cf, depth_idx + 1);
                }
                for (int s = 0; s < exp_cci; ++s) {
                    if (exp_aci[s].cube_value <= 0) continue;
                    sum_cf[s] += w * (is_money ? -roll_cf[s] : (1.0f - roll_cf[s]));
                }
                continue;
            }

            const std::vector<Board>* eval_set = &cands;
            if (n_cand > pf_thresh) {
                std::pair<double, int> sc[64];
                const int nc = std::min(n_cand, 64);
                for (int c = 0; c < nc; ++c) {
                    const GameResult gr = check_game_over(cands[c]);
                    const double eq = (gr != GameResult::NOT_OVER) ? 1e30 : pubeval_filter.evaluate(cands[c], pre_race);
                    sc[c] = {-eq, c};
                }
                const int keep = std::min(pf_keep, nc);
                std::partial_sort(sc, sc + keep, sc + nc);
                filtered.clear();
                for (int k = 0; k < keep; ++k) filtered.push_back(cands[sc[k].second]);
                eval_set = &filtered;
            }

            const int n_eval = static_cast<int>(eval_set->size());
            latents.resize(n_eval);

            if (n_eval == 1 && (plies - 1 > 1)) {
                auto& L = latents[0];
                L.opp_b = flip((*eval_set)[0]);
                const GameResult over = check_game_over(L.opp_b);
                L.over = (over != GameResult::NOT_OVER);
                L.exact_award = static_cast<int>(over);
            } else {
                for (int c = 0; c < n_eval; ++c) {
                    const Board& post_b = (*eval_set)[c];
                    auto& L = latents[c];
                    L.opp_b = flip(post_b);
                    const GameResult over = check_game_over(L.opp_b);
                    L.over = (over != GameResult::NOT_OVER);
                    L.exact_award = static_cast<int>(over);
                    if (!L.exact_award) {
                        L.exact_award = ridge_detail::certain_next_award(L.opp_b, player_borne_off(L.opp_b));
                    }
                    if (L.exact_award != 0) continue;

                    L.race = is_race(post_b);
                    L.limits = ridge_detail::outcome_limits(L.opp_b, L.race);
                    const auto [rp, op] = pip_counts(L.opp_b);
                    extract_post_phi(board, post_b, L.opp_b, L.race, parent_head, L.limits, rp, op,
                                     ds.cont_stem, ds.cont_inp, ds.has_cont,
                                     ds.race_stem, ds.race_inp, ds.has_race, L.phi);
                }
            }

            auto score_cand_for_mover_ci = [&](int c, const CubeInfo& m_ci) -> float {
                const auto& L = latents[c];
                const CubeInfo o_ci = flip_cube_perspective(m_ci);
                if (L.exact_award != 0) {
                    if (L.over) return -dcfn_detail::award_equity_norm(L.exact_award, o_ci);
                    CubeInfo tk = o_ci;
                    tk.cube_value = 2 * o_ci.cube_value;
                    tk.owner = CubeOwner::OPPONENT;
                    return -dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(L.exact_award, o_ci),
                        dcfn_detail::award_equity_norm(L.exact_award, tk),
                        o_ci).optimal_equity;
                }
                return -eval_cube_from_phi(L.opp_b, L.phi, L.limits, L.race, o_ci, false).optimal_equity;
            };

            int prim_best = 0;
            if (n_eval > 1) {
                float best_v = -1e30f;
                for (int c = 0; c < n_eval; ++c) {
                    const float v = score_cand_for_mover_ci(c, prim_mover_ci);
                    if (v > best_v) { best_v = v; prim_best = c; }
                }
            }

            const bool allow_bif = (n_eval > 1) && (
                bif_policy_ == 2 ||
                bif_policy_ == 3 ||
                (bif_policy_ == 1 && is_root_fixed)
            );

            int slot_pick[24];
            bool any_diverged = false;
            for (int s = 0; s < exp_cci; ++s) slot_pick[s] = prim_best;

            if (allow_bif && exp_cci > 1) {
                for (int s = 0; s < exp_cci; ++s) {
                    if (exp_aci[s].cube_value <= 0) { slot_pick[s] = -1; continue; }
                    const CubeInfo m_ci = flip_cube_perspective(exp_aci[s]);
                    if (m_ci.cube_value == prim_mover_ci.cube_value &&
                        m_ci.owner == prim_mover_ci.owner &&
                        m_ci.jacoby_active() == prim_mover_ci.jacoby_active())
                    {
                        slot_pick[s] = prim_best;
                        continue;
                    }
                    int sec_best = 0;
                    float best_v = -1e30f;
                    float val_at_prim = -1e30f;
                    for (int c = 0; c < n_eval; ++c) {
                        const float v = score_cand_for_mover_ci(c, m_ci);
                        if (c == prim_best) val_at_prim = v;
                        if (v > best_v) { best_v = v; sec_best = c; }
                    }
                    if (bif_policy_ == 3 && sec_best != prim_best && (best_v - val_at_prim) < bif_margin_) {
                        sec_best = prim_best;
                    }
                    slot_pick[s] = sec_best;
                    if (sec_best != prim_best) any_diverged = true;
                }
            }

            auto eval_chosen_for_subset = [&](int pick_idx, const CubeInfo* sub_aci, int sub_cci, float* sub_out) {
                const auto& L = latents[pick_idx];
                if (L.over) {
                    for (int k = 0; k < sub_cci; ++k) {
                        if (sub_aci[k].cube_value <= 0) { sub_out[k] = 0.f; continue; }
                        sub_out[k] = award_to_tree_val(L.exact_award, sub_aci[k]);
                    }
                    return;
                }
                if (plies - 1 <= 1) {
                    for (int k = 0; k < sub_cci; ++k) {
                        if (sub_aci[k].cube_value <= 0) { sub_out[k] = 0.f; continue; }
                        const auto cd = eval_cube_from_phi(L.opp_b, L.phi, L.limits, L.race, sub_aci[k], false);
                        sub_out[k] = branch_eq_to_tree_val(cd.optimal_equity, sub_aci[k]);
                    }
                } else {
                    eval_nply_recursive(L.opp_b, sub_aci, sub_cci, plies - 1, false, sub_out, depth_idx + 1);
                }
            };

            if (!any_diverged) {
                eval_chosen_for_subset(prim_best, exp_aci, exp_cci, roll_cf);
            } else {
                bool done[24]{};
                for (int s = 0; s < exp_cci; ++s) {
                    if (done[s] || slot_pick[s] < 0) continue;
                    const int pk = slot_pick[s];
                    CubeInfo sub_aci[24];
                    int sub_idx[24];
                    int sub_n = 0;
                    for (int t = s; t < exp_cci; ++t) {
                        if (!done[t] && slot_pick[t] == pk) {
                            sub_aci[sub_n] = exp_aci[t];
                            sub_idx[sub_n++] = t;
                            done[t] = true;
                        }
                    }
                    float sub_res[24]{};
                    eval_chosen_for_subset(pk, sub_aci, sub_n, sub_res);
                    for (int k = 0; k < sub_n; ++k) roll_cf[sub_idx[k]] = sub_res[k];
                }
            }

            for (int s = 0; s < exp_cci; ++s) {
                if (exp_aci[s].cube_value <= 0) continue;
                sum_cf[s] += w * (is_money ? -roll_cf[s] : (1.0f - roll_cf[s]));
            }
        }

        for (int s = 0; s < exp_cci; ++s) {
            sum_cf[s] *= (1.0f / 36.0f);
            if (exp_aci[s].cube_value > 0) exp_aci[s] = flip_cube_perspective(exp_aci[s]);
        }

        if (is_root_fixed) {
            for (int i = 0; i < cci; ++i) {
                out_vals[i] = sum_cf[i];
            }
        } else {
            int next_bev = 2 * cci;
            for (int i = 0; i < cci; ++i) {
                const int nd_i = 2 * i;
                const int dt_i = 2 * i + 1;
                const float nd = sum_cf[nd_i];
                const CubeInfo& c_here = exp_aci[nd_i];
                const bool has_bev = (exp_aci[dt_i].cube_value > 0 && c_here.is_money() && c_here.max_cube_value > 0 && can_beaver(c_here));
                const int bev_i = has_bev ? next_bev++ : -1;
                if (exp_aci[dt_i].cube_value <= 0) {
                    out_vals[i] = nd;
                    continue;
                }
                float dt = sum_cf[dt_i];
                float dp = 1.0f;
                if (c_here.is_money()) {
                    const float scale = (c_here.max_cube_value == 0 && can_beaver(c_here) && dt < 0.0f) ? 4.0f : 2.0f;
                    dt *= scale;
                    if (bev_i >= 0 && 4.0f * sum_cf[bev_i] < dt) dt = 4.0f * sum_cf[bev_i];
                    dp = 1.0f;
                } else {
                    dp = dp_mwc(c_here.match.away1, c_here.match.away2, c_here.cube_value, c_here.match.is_crawford);
                }
                if (dt >= nd && dp >= nd) {
                    out_vals[i] = (dt > dp) ? dp : dt;
                } else {
                    out_vals[i] = nd;
                }
            }
        }

        if (can_memo) {
            store_shared_tt(key, cur_gen, board, plies, cci, out_vals);
        }
    }

    template <typename StemBuf>
    void eval_leaf_slots(
        const Board& post_b,
        const Board& opp_b,
        const CubeInfo* exp_aci,
        int exp_cci,
        int parent_head,
        StemBuf& ds,
        float* out_cf) const
    {
        const int award = dcfn_detail::exact_board_award(opp_b);
        if (award != 0) {
            const bool over = (check_game_over(opp_b) != GameResult::NOT_OVER);
            for (int k = 0; k < exp_cci; ++k) {
                if (exp_aci[k].cube_value <= 0) { out_cf[k] = 0.f; continue; }
                if (over) {
                    out_cf[k] = award_to_tree_val(award, exp_aci[k]);
                } else {
                    CubeInfo tk = exp_aci[k];
                    tk.cube_value = 2 * exp_aci[k].cube_value;
                    tk.owner = CubeOwner::OPPONENT;
                    const auto cd = dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(award, exp_aci[k]),
                        dcfn_detail::award_equity_norm(award, tk),
                        exp_aci[k]);
                    out_cf[k] = branch_eq_to_tree_val(cd.optimal_equity, exp_aci[k]);
                }
            }
            return;
        }
        const bool race = is_race(post_b);
        const auto limits = ridge_detail::outcome_limits(opp_b, race);
        const auto [rp, op] = pip_counts(opp_b);
        alignas(32) float h0[256];
        alignas(32) float phi[64];
        if (!race) {
            if (!ds.has_cont) {
                cont_net_->save_stem_base(post_b, ds.cont_stem, ds.cont_inp, false);
                ds.has_cont = true;
            }
            cont_net_->stem_to_h0(ds.cont_stem, h0);
            const int h_use = (parent_head >= 0) ? parent_head : select_contact_head(post_b);
            build_phi_contact64(h0, ds.cont_inp, h_use, limits, rp, op, phi);
        } else {
            if (!ds.has_race) {
                race_net_->save_stem_base(post_b, ds.race_stem, ds.race_inp, false);
                ds.has_race = true;
            }
            race_net_->stem_to_h0(ds.race_stem, h0);
            build_phi_race48(post_b, h0, ds.race_inp, limits, rp, op, phi);
        }
        for (int k = 0; k < exp_cci; ++k) {
            if (exp_aci[k].cube_value <= 0) { out_cf[k] = 0.f; continue; }
            const auto cd = eval_cube_from_phi(opp_b, phi, limits, race, exp_aci[k], false);
            out_cf[k] = branch_eq_to_tree_val(cd.optimal_equity, exp_aci[k]);
        }
    }

    // Pure probability-free truncated rollout with full-horizon 21-roll VR,
    // per-thread VR node memoization (eliminating 17x redundant step-1/2 work!),
    // and Monte-Carlo + leaf-bootstrapped 14-way CubefulOutcomes!
    float rollout_branch_value(
        const Board& start_board,
        const CubeInfo& branch_ci,
        int n_trials,
        int trunc_depth,
        int dec_ply,
        int late_ply,
        int late_thresh,
        int leaf_ply,
        uint32_t seed,
        CubefulOutcomes* out_mc_outcomes = nullptr,
        int n_inner_threads = 1,
        float* out_se = nullptr) const
    {
        static std::atomic<uint64_t> next_vr_call_id{1};
        const uint64_t vr_call_id = next_vr_call_id.fetch_add(1, std::memory_order_relaxed);
        const bool is_money = branch_ci.is_money();
        const int basis_cv = branch_ci.cube_value;

        auto sp_value_from_mover_eq = [&](float mover_eq_per_cur_cube, const CubeInfo& mover_ci, bool mover_is_sp) -> double {
            if (is_money) {
                const double scale = static_cast<double>(mover_ci.cube_value) / static_cast<double>(basis_cv);
                const double v = static_cast<double>(mover_eq_per_cur_cube) * scale;
                return mover_is_sp ? v : -v;
            } else {
                const float mover_mwc = eq2mwc(mover_eq_per_cur_cube, mover_ci.match.away1, mover_ci.match.away2,
                                               mover_ci.cube_value, mover_ci.match.is_crawford);
                return mover_is_sp ? static_cast<double>(mover_mwc) : static_cast<double>(1.0f - mover_mwc);
            }
        };

        Board first_moves[21];
        bool first_has_move[21]{};
        for (int r = 0; r < 21; ++r) {
            const auto& rl = dcfn_detail::ROLLS_21[r];
            auto mvs = evaluate_checker_nply(start_board, rl.d1, rl.d2, branch_ci, dec_ply, 5, 0.08f, false);
            if (!mvs.empty()) {
                first_moves[r] = mvs[0].board;
                first_has_move[r] = true;
            }
        }

        int ordered_to_r21[36];
        int k36 = 0;
        for (int r = 0; r < 21; ++r) {
            ordered_to_r21[k36++] = r;
            if (dcfn_detail::ROLLS_21[r].weight == 2) ordered_to_r21[k36++] = r;
        }

        struct VrMemoSlot {
            uint64_t call_id = 0;
            uint64_t key = 0;
            Board board{};
            bool has_cd = false;
            bool has_vr = false;
            DirectCubeDecision cd{};
            double mean_true_sp = 0.0;
            float roll_best_eq[21]{};
            Board roll_best_board[21]{};
            uint8_t roll_has_move[21]{};
        };

        auto hash_vr_node = [&](const Board& b, const CubeInfo& c) -> uint64_t {
            uint64_t h = dcfn_detail::context_key(engine_id_, c);
            for (int i = 0; i < 26; ++i) {
                h ^= static_cast<uint64_t>(b[i] + 32);
                h *= 0x100000001B3ULL;
            }
            return h ? h : 1ULL;
        };

        auto run_trial_range = [&](int tr0, int tr1, double& loc_sp, double& loc_sp_sq, double* loc_out78) {
            static constexpr size_t VR_MEMO_SIZE = 2048;
            static thread_local std::vector<VrMemoSlot> tls_vr_memo;
            if (tls_vr_memo.size() != VR_MEMO_SIZE) tls_vr_memo.resize(VR_MEMO_SIZE);

            std::vector<Board> step_cands;
            step_cands.reserve(32);

            for (int tr = tr0; tr < tr1; ++tr) {
                std::mt19937 rng(seed + static_cast<uint32_t>(tr) * 2654435761u);
                Board cur_b = start_board;
                CubeInfo cur_ci = branch_ci;
                bool sp_turn = true;
                double luck_sp = 0.0;
                double raw_sp = 0.0;
                bool settled = false;
                CubefulOutcomes trial_sp_out{};

                for (int step = 0; step < trunc_depth; ++step) {
                    if (step > 0 && can_double(cur_ci)) {
                        const uint64_t nk = hash_vr_node(cur_b, cur_ci);
                        auto& slot = tls_vr_memo[static_cast<size_t>(nk) & (VR_MEMO_SIZE - 1)];
                        DirectCubeDecision cd{};
                        if (slot.call_id == vr_call_id && slot.key == nk && slot.board == cur_b && slot.has_cd) {
                            cd = slot.cd;
                        } else {
                            cd = evaluate_cube_1ply(cur_b, cur_ci, false);
                            if (dec_ply > 1) {
                                const float offer_1p = std::min(1.0f, cd.equity_dt);
                                if (std::abs(offer_1p - cd.equity_nd) < 0.16f ||
                                    (cd.should_double && std::abs(cd.equity_dt - 1.0f) < 0.18f))
                                {
                                    cd = evaluate_cube_nply(cur_b, cur_ci, dec_ply, false);
                                }
                            }
                            if (slot.call_id != vr_call_id || slot.key != nk || slot.board != cur_b) {
                                slot.call_id = vr_call_id;
                                slot.key = nk;
                                slot.board = cur_b;
                                slot.has_vr = false;
                            }
                            slot.cd = cd;
                            slot.has_cd = true;
                        }
                        if (cd.should_double) {
                            if (!cd.should_take) {
                                raw_sp = sp_value_from_mover_eq(1.0f, cur_ci, sp_turn);
                                const int dk = dcfn_detail::tier_from_cubes(basis_cv, cur_ci.cube_value);
                                if (dk == 0) {
                                    trial_sp_out.p[sp_turn ? 0 : 4] = 1.0f;
                                } else {
                                    trial_sp_out.p[8 + (dk - 1) * 14 + (sp_turn ? 0 : 7)] = 1.0f;
                                }
                                settled = true;
                                break;
                            }
                            if (cd.is_beaver) {
                                cur_ci.cube_value *= 4;
                                cur_ci.owner = CubeOwner::OPPONENT;
                            } else {
                                cur_ci.cube_value *= 2;
                                cur_ci.owner = CubeOwner::OPPONENT;
                            }
                        }
                    }

                    int r_actual = 0;
                    if (step == 0) {
                        r_actual = ordered_to_r21[tr % 36];
                    } else {
                        const int d1 = static_cast<int>(rng() % 6) + 1;
                        const int d2 = static_cast<int>(rng() % 6) + 1;
                        const int hi = std::max(d1, d2), lo = std::min(d1, d2);
                        for (int r = 0; r < 21; ++r) {
                            if (dcfn_detail::ROLLS_21[r].d1 == hi && dcfn_detail::ROLLS_21[r].d2 == lo) { r_actual = r; break; }
                        }
                    }

                    Board chosen_post{};
                    bool has_move = false;
                    if (step == 0) {
                        has_move = first_has_move[r_actual];
                        chosen_post = first_moves[r_actual];
                    } else {
                        // Full-horizon 21-roll cubeful variance reduction with VR node memoization!
                        const uint64_t vnk = hash_vr_node(cur_b, cur_ci);
                        auto& vslot = tls_vr_memo[static_cast<size_t>(vnk) & (VR_MEMO_SIZE - 1)];
                        if (!(vslot.call_id == vr_call_id && vslot.key == vnk && vslot.board == cur_b && vslot.has_vr)) {
                            if (vslot.call_id != vr_call_id || vslot.key != vnk || vslot.board != cur_b) {
                                vslot.call_id = vr_call_id;
                                vslot.key = vnk;
                                vslot.board = cur_b;
                                vslot.has_cd = false;
                            }
                            const CubeInfo opp_vr_ci = flip_cube_perspective(cur_ci);
                            const bool vr_pre_race = is_race(cur_b);
                            const int vr_phead = (!vr_pre_race && !canonical_1ply_) ? select_contact_head(cur_b) : -1;
                            alignas(32) float vr_cstem[1024], vr_cinp[160]{};
                            alignas(32) float vr_rstem[1024], vr_rinp[160]{};
                            bool vr_hc = false, vr_hr = false;

                            double mean_true = 0.0;
                            for (int r = 0; r < 21; ++r) {
                                const auto& rl = dcfn_detail::ROLLS_21[r];
                                step_cands.clear();
                                possible_boards_unsorted(cur_b, rl.d1, rl.d2, step_cands);
                                if (step_cands.empty()) {
                                    const Board opp_pass = flip(cur_b);
                                    vslot.roll_best_eq[r] = -evaluate_cube_1ply(opp_pass, opp_vr_ci, false).optimal_equity;
                                    vslot.roll_has_move[r] = 0;
                                    mean_true += (static_cast<double>(rl.weight) / 36.0) *
                                                 sp_value_from_mover_eq(vslot.roll_best_eq[r], cur_ci, true);
                                    continue;
                                }
                                float best_eq = -1e30f;
                                int best_i = 0;
                                for (int c = 0, nc = static_cast<int>(step_cands.size()); c < nc; ++c) {
                                    const Board& pb = step_cands[c];
                                    const Board ob = flip(pb);
                                    const GameResult gov = check_game_over(ob);
                                    int aw = static_cast<int>(gov);
                                    if (!aw) aw = ridge_detail::certain_next_award(ob, player_borne_off(ob));
                                    float eq_c = 0.f;
                                    if (aw != 0) {
                                        if (gov != GameResult::NOT_OVER) {
                                            eq_c = -dcfn_detail::award_equity_norm(aw, opp_vr_ci);
                                        } else {
                                            CubeInfo tk = opp_vr_ci;
                                            tk.cube_value = 2 * opp_vr_ci.cube_value;
                                            tk.owner = CubeOwner::OPPONENT;
                                            eq_c = -dcfn_detail::combine_nd_take_direct(
                                                dcfn_detail::award_equity_norm(aw, opp_vr_ci),
                                                dcfn_detail::award_equity_norm(aw, tk), opp_vr_ci).optimal_equity;
                                        }
                                    } else {
                                        const bool rc = is_race(pb);
                                        const auto lim = ridge_detail::outcome_limits(ob, rc);
                                        const auto [rp, op] = pip_counts(ob);
                                        alignas(32) float phi[64];
                                        extract_post_phi(cur_b, pb, ob, rc, vr_phead, lim, rp, op,
                                                         vr_cstem, vr_cinp, vr_hc, vr_rstem, vr_rinp, vr_hr, phi);
                                        eq_c = -eval_cube_from_phi(ob, phi, lim, rc, opp_vr_ci, false).optimal_equity;
                                    }
                                    if (eq_c > best_eq || (eq_c == best_eq && pb < step_cands[best_i])) {
                                        best_eq = eq_c;
                                        best_i = c;
                                    }
                                }
                                vslot.roll_best_eq[r] = best_eq;
                                vslot.roll_best_board[r] = step_cands[best_i];
                                vslot.roll_has_move[r] = 1;
                                mean_true += (static_cast<double>(rl.weight) / 36.0) *
                                             sp_value_from_mover_eq(best_eq, cur_ci, true);
                            }
                            vslot.mean_true_sp = mean_true;
                            vslot.has_vr = true;
                        }

                        const double mean_sp = sp_turn ? vslot.mean_true_sp
                                                       : (is_money ? -vslot.mean_true_sp : (1.0 - vslot.mean_true_sp));
                        const double actual_sp = sp_value_from_mover_eq(vslot.roll_best_eq[r_actual], cur_ci, sp_turn);
                        luck_sp += (actual_sp - mean_sp);

                        const int cur_ply = (step < late_thresh) ? dec_ply : late_ply;
                        if (cur_ply <= 1) {
                            has_move = (vslot.roll_has_move[r_actual] != 0);
                            chosen_post = vslot.roll_best_board[r_actual];
                        } else {
                            const auto& rl = dcfn_detail::ROLLS_21[r_actual];
                            auto mn = evaluate_checker_nply(cur_b, rl.d1, rl.d2, cur_ci, cur_ply, 5, 0.08f, false);
                            has_move = !mn.empty();
                            if (has_move) chosen_post = mn[0].board;
                        }
                    }

                    Board next_roller_b = has_move ? flip(chosen_post) : flip(cur_b);
                    const GameResult over = check_game_over(next_roller_b);
                    if (over != GameResult::NOT_OVER) {
                        const CubeInfo next_ci = flip_cube_perspective(cur_ci);
                        const int aw = static_cast<int>(over);
                        const float next_eq = dcfn_detail::award_equity_norm(aw, next_ci);
                        raw_sp = sp_value_from_mover_eq(next_eq, next_ci, !sp_turn);
                        auto next_o = dcfn_detail::terminal_award_outcomes(aw, next_ci);
                        auto sp_o = (!sp_turn) ? next_o : dcfn_detail::flip_outcomes(next_o);
                        const int dk = dcfn_detail::tier_from_cubes(basis_cv, cur_ci.cube_value);
                        trial_sp_out = dcfn_detail::shift_outcomes_by_tiers(sp_o, dk, branch_ci);
                        settled = true;
                        break;
                    }

                    cur_b = next_roller_b;
                    cur_ci = flip_cube_perspective(cur_ci);
                    sp_turn = !sp_turn;
                }

                if (!settled) {
                    const auto cd_leaf = evaluate_cube_nply(cur_b, cur_ci, leaf_ply, false);
                    raw_sp = sp_value_from_mover_eq(cd_leaf.optimal_equity, cur_ci, sp_turn);
                    if (out_mc_outcomes) {
                        auto leaf_o = evaluate_cube_1ply(cur_b, cur_ci, true).outcomes_optimal;
                        auto sp_o = sp_turn ? leaf_o : dcfn_detail::flip_outcomes(leaf_o);
                        const int dk = dcfn_detail::tier_from_cubes(basis_cv, cur_ci.cube_value);
                        trial_sp_out = dcfn_detail::shift_outcomes_by_tiers(sp_o, dk, branch_ci);
                    }
                }
                const double vr_val = raw_sp - luck_sp;
                loc_sp += vr_val;
                loc_sp_sq += vr_val * vr_val;
                if (out_mc_outcomes) {
                    for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) loc_out78[k] += static_cast<double>(trial_sp_out.p[k]);
                }
            }
        };

        double acc_sp = 0.0;
        double acc_sp_sq = 0.0;
        double acc_out78[dcfn_detail::OUT_CLASSES]{};
        const int nt = std::max(1, std::min(n_inner_threads, n_trials / 12));
        if (nt <= 1) {
            run_trial_range(0, n_trials, acc_sp, acc_sp_sq, acc_out78);
        } else {
            std::vector<double> t_sp(nt, 0.0), t_sp_sq(nt, 0.0);
            std::vector<std::array<double, dcfn_detail::OUT_CLASSES>> t_out(nt);
            for (auto& a : t_out) a.fill(0.0);
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (int t = 0; t < nt; ++t) {
                const int tr0 = (n_trials * t) / nt;
                const int tr1 = (n_trials * (t + 1)) / nt;
                pool.emplace_back([&, t, tr0, tr1]() {
                    run_trial_range(tr0, tr1, t_sp[t], t_sp_sq[t], t_out[t].data());
                });
            }
            for (auto& th : pool) th.join();
            for (int t = 0; t < nt; ++t) {
                acc_sp += t_sp[t];
                acc_sp_sq += t_sp_sq[t];
                for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) acc_out78[k] += t_out[t][k];
            }
        }

        if (out_mc_outcomes) {
            out_mc_outcomes->start_cube = std::max(1, branch_ci.cube_value);
            out_mc_outcomes->start_owner = dcfn_detail::owner_to_code(branch_ci.owner);
            const double inv_n = 1.0 / static_cast<double>(n_trials);
            for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) out_mc_outcomes->p[k] = static_cast<float>(acc_out78[k] * inv_n);
        }

        const double mean_sp_d = acc_sp / static_cast<double>(n_trials);
        double se_sp_d = 0.0;
        if (n_trials > 1) {
            const double var_d = std::max(0.0, (acc_sp_sq - static_cast<double>(n_trials) * mean_sp_d * mean_sp_d) / static_cast<double>(n_trials - 1));
            se_sp_d = std::sqrt(var_d / static_cast<double>(n_trials));
        }
        const float mean_sp_val = static_cast<float>(mean_sp_d);
        if (is_money) {
            if (out_se) *out_se = static_cast<float>(se_sp_d);
            return mean_sp_val;
        }
        const float eq_m = mwc2eq(std::clamp(mean_sp_val, 0.0f, 1.0f),
                                  branch_ci.match.away1, branch_ci.match.away2,
                                  branch_ci.cube_value, branch_ci.match.is_crawford);
        if (out_se) {
            const float eq_hi = mwc2eq(std::clamp(static_cast<float>(mean_sp_d + se_sp_d), 0.0f, 1.0f),
                                       branch_ci.match.away1, branch_ci.match.away2,
                                       branch_ci.cube_value, branch_ci.match.is_crawford);
            *out_se = std::abs(eq_hi - eq_m);
        }
        return eq_m;
    }

public:
    const HybridNNUENet& contact_net() const { return *cont_net_; }
    const HybridNNUENet& race_net() const { return *race_net_; }
};

} // namespace bgbot
