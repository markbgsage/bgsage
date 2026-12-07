// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#pragma once

#include "board.h"
#include "cube.h"
#include "cube_vig_branch_weights.h"
#include "encoding.h"
#include "moves.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace bgbot {

// All values belong to the roller and use the stake before a cube offer,
// except for take, the continuation per unit of the hypothetical doubled cube.
struct RidgeCubeVig {
    CubeDecision decision;
    float cubeless;
    int exact_outcome;  // Signed cubeless payout when settled or certain, otherwise 0.
    float take;
};
using FittedCubeVig = RidgeCubeVig;

inline bool ridge_cube_vig_supported(const CubeInfo& cube) {
    return cube.is_money() && !cube.match.is_crawford && cube.jacoby && cube.beaver
        && cube.max_cube_value == 0 && cube.cube_x_override < 0.0f;
}
// The original strategy-free interface prices only the reference rules.
inline bool fitted_cube_vig_supported(const CubeInfo& cube) {
    return ridge_cube_vig_supported(cube);
}
inline bool fitted_cube_vig_supported(const CubeInfo& cube, CubeVigModel mode) {
    if (mode == CubeVigModel::Ridge) return ridge_cube_vig_supported(cube);
    return mode == CubeVigModel::BranchNet && cube.cube_value > 0 &&
           cube.max_cube_value == 0 && cube.cube_x_override < 0.0f;
}

namespace ridge_detail {

struct FeatureParameter {
    double mean;
    double scale;
    float slope;
};

// Shared ND/take ridge, alpha=64. Frozen direct_branch.pkl SHA-256
// 0b8a9cb3661cbb7b040bb5454c4f2f6e1eaa2f5ec7e7e4daa583d19530306d72.
// The first 17 features are common to both branches; the last 9 describe
// the cube state and its Janowski endpoints. See experiments/cube_vig/PREROLL_MODELS.md.
inline constexpr std::array<FeatureParameter, 26> parameters = {{
    {0.46401865398634995, 0.27019318553133403, 0.00330120231956f},   // win
    {0.1757009852314777, 0.086298652736737244, 0.000408422900364f}, // win * (1 - win)
    {0.25472124124061696, 0.22161285094020322, 0.00132302124985f},   // any gammon
    {-0.025393829794384783, 0.27142451331051848, -0.00641721952707f},// net gammon
    {0.01116838864427112, 0.025, 0.00058049778454f},                  // any backgammon
    {0.1442125237191651, 0.35130509777359431, -0.0000921021855902f}, // physical race
    {115.17457305502846, 46.194702606645166, -0.000659911194816f},   // roller pips
    {107.59582542694497, 45.680058695880497, -0.00185879319906f},    // opponent pips
    {-7.5787476280834918, 38.285392946169033, -0.00142156984657f},   // opponent minus roller pips
    {0.32447817836812143, 0.62295468979613766, -0.00252274237573f},  // roller on bar
    {0.11290322580645161, 0.37162716739438095, -0.000404795544455f}, // opponent on bar
    {0.79316888045540801, 2.4919054565726602, -0.00458425376564f},   // roller off
    {0.87666034155597727, 2.534761336425901, 0.00494335033f},        // opponent off
    {0.3302498435004273, 0.40291635586259777, 0.00214071525261f},    // roller hitting shots / 36
    {0.29988931296163535, 0.41010286694367543, -0.00171992846299f},  // opponent hitting shots / 36
    {0.73189438286058928, 0.28994756118840115, -0.00497353263199f},  // roller rear checker / 24
    {0.69354839813480229, 0.29741913287137878, 0.00615279842168f},   // opponent rear checker / 24
    {0.2049335863377609, 0.40365308314009762, -0.00247129425406f},   // cube centered
    {0.18785578747628084, 0.39059696694667551, -0.00799097679555f},  // roller owns
    {0.2049335863377609, 0.40365308314009762, -0.00247129425406f},   // Jacoby active
    {-0.099812644990693436, 0.75783235917378777, -0.0000562734203413f}, // raw 1P cubeless
    {-0.098738374626370015, 0.75373689974012814, -0.00155977439135f},// dead equity
    {-0.19022331506975235, 0.78990148322348819, 0.00309851160273f},  // live equity
    {-0.091484940443382345, 0.18491769424230783, 0.0195934660733f},  // live minus dead
    {0.67065169242346767, 0.025, 0.000257231178693f},                  // cube life
    {-0.16068841204777465, 0.773615791651726, 0.00168984755874f},    // interpolated Janowski
}};
inline constexpr float intercept = -0.009489404037594795f;

template<std::size_t N>
inline float contribution(const std::array<double, N>& features, std::size_t offset) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < N; ++i) {
        const auto& p = parameters[offset + i];
        float z = static_cast<float>(std::clamp((features[i] - p.mean) / p.scale, -6.0, 6.0));
        sum += z * p.slope;
    }
    return sum;
}

// First-layer weights are stored by input: both branches share all 244
// board inputs and 17 position inputs, so accumulate those just once.
using BranchHidden = std::array<float, 16>;

template<typename T, std::size_t N>
inline void add_branch_inputs(BranchHidden& hidden, const std::array<T,N>& inputs, std::size_t offset) {
    for (std::size_t i = 0; i < N; ++i) {
        const std::size_t j = offset + i;
        const float z = static_cast<float>(std::clamp(
            (inputs[i] - branch_weights::mean[j]) / branch_weights::scale[j], -6., 6.));
        for (std::size_t h = 0; h < hidden.size(); ++h)
            hidden[h] += z * branch_weights::hidden_weights[j][h];
    }
}

inline float branch_correction(BranchHidden hidden, const std::array<double,9>& branch) {
    add_branch_inputs(hidden, branch, 17);
    float residual = branch_weights::output_bias[0];
    for (std::size_t h = 0; h < hidden.size(); ++h)
        residual += std::tanh(hidden[h]) * branch_weights::output_weights[h];
    return residual;
}

struct OutcomeLimits {
    float max_win, max_loss;
    int player_off, opponent_off;
};

inline OutcomeLimits outcome_limits(const Board& board, bool race) {
    int off = player_borne_off(board), opp_off = opponent_borne_off(board);
    bool opp_in_home = std::any_of(board.begin()+1, board.begin()+7, [](int n){ return n < 0; });
    bool player_in_home = std::any_of(board.begin()+19, board.begin()+25, [](int n){ return n > 0; });
    return {opp_off ? 1.f : (race && !opp_in_home ? 2.f : 3.f),
            off ? 1.f : (race && !player_in_home ? 2.f : 3.f), off, opp_off};
}

struct EquityBounds {
    float low, high;
    float apply(float value) const { return std::clamp(value, low, high); }
};

inline EquityBounds bounds(const OutcomeLimits& limits, CubeOwner owner, float cubeless) {
    if (owner == CubeOwner::CENTERED) return {-1.f, 1.f}; // centered Jacoby
    float low = -limits.max_loss, high = limits.max_win;
    float anchor = std::clamp(cubeless, low, high);
    return owner == CubeOwner::PLAYER ? EquityBounds{anchor, high} : EquityBounds{low, anchor};
}

inline std::array<float, NUM_OUTPUTS> bounded_probs(
    const std::array<float, NUM_OUTPUTS>& raw, const OutcomeLimits& limits)
{
    auto p = raw;
    p[0] = std::clamp(p[0], 0.f, 1.f);
    p[1] = limits.max_win < 2 ? 0.f : std::clamp(p[1], 0.f, p[0]);
    p[2] = limits.max_win < 3 ? 0.f : std::clamp(p[2], 0.f, p[1]);
    p[3] = limits.max_loss < 2 ? 0.f : std::clamp(p[3], 0.f, 1.f - p[0]);
    p[4] = limits.max_loss < 3 ? 0.f : std::clamp(p[4], 0.f, p[3]);
    return p;
}

// Every legal move on every roll must immediately end the game at the same
// award. A non-double can bear off at most two checkers; try only candidates
// that can meet the proof, and return at the first counterexample.
inline int certain_next_award(const Board& board, int off) {
    if (off < 13 || board[25] != 0 || max_point(board) > 6) return 0;
    int payout = 0;
    std::vector<Board> moves;
    for (int d1 = 1; d1 <= 6; ++d1) {
        for (int d2 = 1; d2 <= d1; ++d2) {
            possible_boards(board, d1, d2, moves);
            if (moves.empty()) return 0;
            for (const Board& moved : moves) {
                int award = static_cast<int>(check_game_over(moved));
                if (award <= 0 || (payout && award != payout)) return 0;
                payout = award;
            }
        }
    }
    return payout;
}

inline CubeDecision decision(float nd, float take, const CubeInfo& cube) {
    CubeDecision result{};
    result.equity_nd = nd;
    result.equity_dp = 1.f;
    result.is_beaver = take < 0.f;
    result.equity_dt = (result.is_beaver ? 4.f : 2.f) * take;
    float offer = std::min(result.equity_dp, result.equity_dt);
    bool offer_legal = can_double(cube);
    result.should_double = offer_legal && offer > nd;
    result.should_take = !offer_legal || result.equity_dt <= result.equity_dp;
    result.optimal_equity = result.should_double ? offer : nd;
    return result;
}

} // namespace ridge_detail

// Both reference fits were trained with Jacoby and beavers enabled. Match
// transfer can reuse the board encoding for its own two continuations.
inline FittedCubeVig reference_cube_vig(const Board& board, const std::array<float, NUM_OUTPUTS>& raw,
                                        const CubeInfo& cube, CubeVigModel mode,
                                        std::array<float, EXTENDED_CONTACT_INPUTS>* shared_inputs)
{
    using namespace ridge_detail;
    const int terminal = static_cast<int>(check_game_over(board));
    if (terminal) {
        float cl = static_cast<float>(terminal);
        float payout = cube.jacoby_active() ? (terminal > 0 ? 1.f : -1.f) : cl;
        CubeDecision settled{};
        settled.equity_nd = settled.equity_dt = settled.optimal_equity = payout;
        settled.equity_dp = 1.f;
        settled.should_take = true;
        return {settled, cl, terminal, cl};
    }

    const bool race = is_race(board);
    const auto limits = outcome_limits(board, race);
    const int certain = certain_next_award(board, limits.player_off);
    if (certain) {
        float cl = static_cast<float>(certain);
        float nd = cube.jacoby_active() ? 1.f : cl;
        return {decision(nd, cl, cube), cl, certain, cl};
    }

    const auto p = bounded_probs(raw, limits);
    const float cl = cubeless_equity(raw);
    const auto [pp, op] = pip_counts(board);
    const float life = cube_efficiency(raw, race, pp, op);
    std::array<double, 17> position = {
        p[0], p[0] * (1.0 - p[0]), p[1] + p[3], p[1] - p[3], p[2] + p[4],
        double(race), double(pp), double(op), double(op - pp),
        double(board[25]), double(board[0]), double(limits.player_off), double(limits.opponent_off),
    };
    float shared_ridge = 0;
    BranchHidden shared_hidden;
    if (mode == CubeVigModel::BranchNet) {
        // The vig network was trained on the roller's canonical extended
        // contact encoding, even when the checker evaluator routes to a race NN.
        const auto inputs = compute_extended_contact_inputs(board);
        if (shared_inputs) *shared_inputs = inputs;
        static_assert(EXTENDED_CONTACT_INPUTS == 244, "branch network board inputs");
        position[13] = inputs[102];
        position[14] = inputs[224];
        position[15] = inputs[105];
        position[16] = inputs[227];
        std::copy_n(branch_weights::hidden_bias, shared_hidden.size(), shared_hidden.begin());
        add_branch_inputs(shared_hidden, position, 0);
        add_branch_inputs(shared_hidden, inputs, 26);
    } else {
        const Board other = flip(board);
        position[13] = race ? 0.f : hitting_shots(board) / 36.f;
        position[14] = race ? 0.f : hitting_shots(other) / 36.f;
        position[15] = max_point(board) / 24.f;
        position[16] = max_point(other) / 24.f;
        shared_ridge = intercept + contribution(position, 0);
    }
    auto estimate = [&](CubeOwner owner) {
        bool centered = owner == CubeOwner::CENTERED;
        double dead = cl2cf_money(p, owner, 0.f, centered);
        double live = cl2cf_money(p, owner, 1.f, centered);
        double span = live - dead, base = dead + life * span;
        const std::array<double, 9> branch = {
            double(centered), double(owner == CubeOwner::PLAYER), double(centered),
            cl, dead, live, span, life, base
        };
        auto bound = bounds(limits, owner, cl);
        float residual = mode == CubeVigModel::BranchNet
            ? branch_correction(shared_hidden, branch)
            : shared_ridge + contribution(branch, position.size());
        return bound.apply(bound.apply(static_cast<float>(base)) + residual);
    };
    const float take = estimate(CubeOwner::OPPONENT);
    const float nd = cube.owner == CubeOwner::OPPONENT ? take : estimate(cube.owner);
    return {decision(nd, take, cube), cl, 0, take};
}

inline FittedCubeVig fitted_cube_vig(const Board& board, const std::array<float, NUM_OUTPUTS>& raw,
                                     const CubeInfo& cube, CubeVigModel mode) {
    return reference_cube_vig(board, raw, cube, mode, nullptr);
}

inline RidgeCubeVig ridge_cube_vig(
    const Board& board, const std::array<float, NUM_OUTPUTS>& raw, const CubeInfo& cube)
{
    return fitted_cube_vig(board, raw, cube, CubeVigModel::Ridge);
}

// Preserve the mover's parent-selected cubeless evaluation when adding the
// other side's signed canonical vig. Certain payouts settle both equities.
inline float ridge_checker_equity(const Board& mover_board, const CubeInfo& mover_cube,
                                 float mover_cubeless, const RidgeCubeVig& next)
{
    if (next.exact_outcome != 0) return -next.decision.optimal_equity;
    const auto limits = ridge_detail::outcome_limits(mover_board, is_race(mover_board));
    const float mover_vig = next.cubeless - next.decision.optimal_equity;
    return ridge_detail::bounds(limits, mover_cube.owner, mover_cubeless).apply(mover_cubeless + mover_vig);
}

// The caller supplies the canonical pre-roll probabilities and the underlying
// 1P evaluator. Prices ND and ordinary take separately under the target rules.
FittedCubeVig fitted_cube_vig(const Board& board, const std::array<float, NUM_OUTPUTS>& raw,
                              const CubeInfo& cube, const Strategy& strategy);
float fitted_checker_equity(const Board& mover_board, const CubeInfo& mover_cube,
                            float mover_cubeless, const FittedCubeVig& next);

} // namespace bgbot
