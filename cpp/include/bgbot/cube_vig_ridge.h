// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#pragma once

#include "board.h"
#include "cube.h"
#include "cube_vig_branch_weights.h"
#include "cube_vig_math.h"
#include "encoding.h"
#include <algorithm>
#include <array>
#include <cmath>
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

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
           cube.max_cube_value != 1 && cube.cube_x_override < 0.0f;
}

namespace ridge_detail {

// The fitted residuals, match features and finite-cube corrections were
// trained against this Janowski interpolation.
inline float reference_cube_life(bool race, int player_pips, int opponent_pips) {
    if (!race) return 0.68f;
    const float average_pips = 0.5f * static_cast<float>(player_pips + opponent_pips);
    return std::clamp(0.55f + 0.00125f * average_pips, 0.60f, 0.70f);
}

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

inline constexpr auto branch_inv_scale = [] {
    std::array<double, 270> inverse{};
    for (std::size_t i = 0; i < inverse.size(); ++i)
        inverse[i] = 1.0 / branch_weights::scale[i];
    return inverse;
}();

inline float branch_standardized(double value, std::size_t j) {
    return static_cast<float>(std::clamp(
        (value - branch_weights::mean[j]) * branch_inv_scale[j], -6., 6.));
}

template<typename T>
inline void add_branch_inputs(BranchHidden& hidden, const T* inputs, std::size_t count, std::size_t offset) {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    // Keep both halves of the layer in registers across all input rows.
    auto low = _mm256_loadu_ps(hidden.data());
    auto high = _mm256_loadu_ps(hidden.data() + 8);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t j = offset + i;
        const auto z = _mm256_set1_ps(branch_standardized(inputs[i], j));
        low = _mm256_fmadd_ps(z, _mm256_loadu_ps(branch_weights::hidden_weights[j]), low);
        high = _mm256_fmadd_ps(z, _mm256_loadu_ps(branch_weights::hidden_weights[j] + 8), high);
    }
    _mm256_storeu_ps(hidden.data(), low);
    _mm256_storeu_ps(hidden.data() + 8, high);
#else
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t j = offset + i;
        const float z = branch_standardized(inputs[i], j);
        for (std::size_t h = 0; h < hidden.size(); ++h)
            hidden[h] += z * branch_weights::hidden_weights[j][h];
    }
#endif
}

// A signed checker count determines eight Tesauro point features, including
// the four always-zero inputs of the unoccupied colour. Tabulate their full
// clipped, standardized first-layer contribution for every legal count.
inline const auto& branch_point_weights() {
    static const auto weights = [] {
        std::array<std::array<BranchHidden, 31>, 24> table{};
        for (int point = 0; point < 24; ++point) {
            for (int count = -15; count <= 15; ++count) {
                auto& row = table[point][count + 15];
                for (int side = 0; side < 2; ++side) {
                    const int n = side ? -count : count;
                    const std::array<float, 4> features = {
                        float(n >= 1), float(n >= 2), float(n >= 3), std::max(0, n - 3) * 0.5f};
                    add_branch_inputs(row, features.data(), features.size(), 26 + 122 * side + 4 * point);
                }
            }
        }
        return table;
    }();
    return weights;
}

// Training intersperses the 17 position features and 52 tactical features
// with the cube and checker-count rows. Pack their frozen coefficients so the
// standardized values can be projected as one continuous matrix.
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
struct PackedBoardRows {
    static constexpr int size = 72;  // 69 live rows, padded to a multiple of eight
    alignas(32) std::array<float, size> means{}, inverse_scales{};
    alignas(32) std::array<BranchHidden, size> weights{};

    PackedBoardRows() {
        auto pack = [&](int dest, int src, int count) {
            for (int i = 0; i < count; ++i) {
                means[dest+i] = static_cast<float>(branch_weights::mean[src+i]);
                inverse_scales[dest+i] = static_cast<float>(branch_inv_scale[src+i]);
                std::copy_n(branch_weights::hidden_weights[src+i], 16, weights[dest+i].data());
            }
        };
        pack(0, 0, 17);
        pack(17, 26 + 96, 26);
        pack(43, 26 + 218, 26);
    }
};

inline __m256 sum_four(const __m256 (&v)[4]) {
    return _mm256_add_ps(_mm256_add_ps(v[0], v[1]), _mm256_add_ps(v[2], v[3]));
}
#endif

inline void add_board_features(BranchHidden& hidden, const std::array<double,17>& position,
                               const CubeVigTactics& tactics, const Board& board) {
    const auto& points = branch_point_weights();
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    static const PackedBoardRows rows;
    alignas(32) float values[rows.size];
    for (int i = 0; i < 17; ++i) values[i] = static_cast<float>(position[i]);
    std::copy(tactics.begin(), tactics.end(), values + 17);
    std::fill_n(values + 69, 3, 0.f);
    for (int i = 0; i < rows.size; i += 8) {
        const auto centered = _mm256_sub_ps(_mm256_load_ps(values+i), _mm256_load_ps(rows.means.data()+i));
        const auto z = _mm256_mul_ps(centered, _mm256_load_ps(rows.inverse_scales.data()+i));
        _mm256_store_ps(values+i, _mm256_min_ps(_mm256_max_ps(z, _mm256_set1_ps(-6.f)), _mm256_set1_ps(6.f)));
    }
    // Four independent streams avoid a 69-FMA dependency chain.
    __m256 low[4] = {_mm256_loadu_ps(hidden.data()), {}, {}, {}};
    __m256 high[4] = {_mm256_loadu_ps(hidden.data()+8), {}, {}, {}};
    for (int i = 0; i < rows.size; i += 4) {
        for (int k = 0; k < 4; ++k) {
            const auto z = _mm256_set1_ps(values[i+k]);
            const auto& w = rows.weights[i+k];
            low[k] = _mm256_fmadd_ps(z, _mm256_load_ps(w.data()), low[k]);
            high[k] = _mm256_fmadd_ps(z, _mm256_load_ps(w.data()+8), high[k]);
        }
    }
    for (int i = 0; i < 24; i += 4) {
        for (int k = 0; k < 4; ++k) {
            const auto& row = points[i+k][std::clamp(board[1+i+k], -15, 15)+15];
            low[k] = _mm256_add_ps(low[k], _mm256_loadu_ps(row.data()));
            high[k] = _mm256_add_ps(high[k], _mm256_loadu_ps(row.data()+8));
        }
    }
    _mm256_storeu_ps(hidden.data(), sum_four(low));
    _mm256_storeu_ps(hidden.data()+8, sum_four(high));
#else
    add_branch_inputs(hidden, position.data(), position.size(), 0);
    for (int i = 0; i < 24; ++i) {
        const auto& row = points[i][std::clamp(board[i+1], -15, 15)+15];
        for (std::size_t h = 0; h < row.size(); ++h) hidden[h] += row[h];
    }
    add_branch_inputs(hidden, tactics.data(), 26, 26 + 96);
    add_branch_inputs(hidden, tactics.data() + 26, 26, 26 + 218);
#endif
}

inline float branch_correction(BranchHidden hidden, const std::array<double,9>& branch) {
    add_branch_inputs(hidden, branch.data(), branch.size(), 17);
    for (float& unit : hidden) unit = cube_vig_math::tanh(unit);
    float residual = branch_weights::output_bias[0];
    for (std::size_t h = 0; h < hidden.size(); ++h)
        residual += hidden[h] * branch_weights::output_weights[h];
    return residual;
}

struct OutcomeLimits {
    float max_win, max_loss;
    int player_off, opponent_off;
    // Proved for this board, beyond the limits above. For reported chances only.
    bool no_backgammon_win = false, no_backgammon_loss = false;
};

inline OutcomeLimits outcome_limits(const Board& board, bool race) {
    int off = player_borne_off(board), opp_off = opponent_borne_off(board);
    bool opp_in_home = std::any_of(board.begin()+1, board.begin()+7, [](int n){ return n < 0; });
    bool player_in_home = std::any_of(board.begin()+19, board.begin()+25, [](int n){ return n > 0; });
    return {opp_off ? 1.f : (race && !opp_in_home ? 2.f : 3.f),
            off ? 1.f : (race && !player_in_home ? 2.f : 3.f), off, opp_off};
}

// Geometry belongs to the canonical roller. A checker evaluation uses the
// same bounds with wins and losses interchanged when it returns to the mover.
struct BoardFacts {
    OutcomeLimits limits{};
    bool race;
    int roller_pips, other_pips;
    float life;
};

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

// A 2-1 can remove at most two checkers and three pips. Of those positions,
// one on each of points 1 and 2 can legally play 2/1 1/off and leave a man.
// A lone checker on 2 or 3 must also have a clear path home with double ones.
inline int certain_next_award(const Board& board, int off) {
    if (off < 13 || board[25]) return 0;
    if (off == 13 && board[1] != 2) return 0;
    if (off == 14 && board[1] != 1
        && !(board[2] == 1 && board[1] >= -1)
        && !(board[3] == 1 && board[2] >= -1 && board[1] >= -1)) return 0;
    if (off != 13 && off != 14) return 0;
    if (opponent_borne_off(board) > 0) return 1;
    const bool in_home = std::any_of(board.begin() + 1, board.begin() + 7, [](int n){return n < 0;});
    return board[0] || in_home ? 3 : 2;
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
                                        CubeVigTactics* shared_inputs,
                                        bool need_take = true, ridge_detail::BoardFacts* facts = nullptr)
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
    const float life = reference_cube_life(race, pp, op);
    if (facts) *facts = {limits, race, pp, op, life};
    const auto position_inputs = [&](float our_shots, float their_shots, float our_back, float their_back) {
        return std::array<double, 17>{
            p[0], p[0] * (1.0 - p[0]), p[1] + p[3], p[1] - p[3], p[2] + p[4],
            double(race), double(pp), double(op), double(op - pp),
            double(board[25]), double(board[0]), double(limits.player_off), double(limits.opponent_off),
            our_shots, their_shots, our_back, their_back};
    };
    float shared_ridge = 0;
    BranchHidden shared_hidden;
    if (mode == CubeVigModel::BranchNet) {
        // The vig network was trained on the roller's canonical extended
        // contact encoding, even when the checker evaluator routes to a race NN.
        // A search leaf prices several states consecutively. Exactly the same
        // board and probabilities give the same shared first-layer activations
        // regardless of stake, owner, match score or checker network.
        struct SharedBranchInputs {
            bool valid = false;
            Board board;
            std::array<float, NUM_OUTPUTS> raw;
            BranchHidden hidden;
            CubeVigTactics tactics;
        };
        static thread_local SharedBranchInputs previous;
        if (!need_take && previous.valid && previous.board == board && previous.raw == raw) {
            shared_hidden = previous.hidden;
            if (shared_inputs) *shared_inputs = previous.tactics;
        } else {
            const auto inputs = compute_cube_vig_tactics(board);
            if (shared_inputs) *shared_inputs = inputs;
            static_assert(EXTENDED_CONTACT_INPUTS == 244, "branch network board inputs");
            const auto position = position_inputs(inputs[6], inputs[32], inputs[9], inputs[35]);
            std::copy_n(branch_weights::hidden_bias, shared_hidden.size(), shared_hidden.begin());
            add_board_features(shared_hidden, position, inputs, board);
            if (!need_take) previous = {true, board, raw, shared_hidden, inputs};
        }
    } else {
        const Board other = flip(board);
        const auto position = position_inputs(race ? 0.f : hitting_shots(board) / 36.f,
            race ? 0.f : hitting_shots(other) / 36.f, max_point(board) / 24.f, max_point(other) / 24.f);
        shared_ridge = intercept + contribution(position, 0);
    }
    float W, L;
    compute_WL(p, W, L);
    auto estimate = [&](CubeOwner owner) {
        bool centered = owner == CubeOwner::CENTERED;
        double dead = centered ? 2.f * p[0] - 1.f : cubeless_equity(p);
        double live = money_live(W, L, p[0], owner, centered);
        double span = live - dead, base = dead + life * span;
        const std::array<double, 9> branch = {
            double(centered), double(owner == CubeOwner::PLAYER), double(centered),
            cl, dead, live, span, life, base
        };
        auto bound = bounds(limits, owner, cl);
        float residual = mode == CubeVigModel::BranchNet
            ? branch_correction(shared_hidden, branch)
            : shared_ridge + contribution(branch, 17);
        return bound.apply(bound.apply(static_cast<float>(base)) + residual);
    };
    const float take = (need_take || cube.owner == CubeOwner::OPPONENT) ? estimate(CubeOwner::OPPONENT) : 0.f;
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
                              const CubeInfo& cube, const Strategy& strategy, bool need_take = true);
// Caller already evaluated the endpoint with its own checker network.
float checker_vig_from_endpoint_probs(const Board& endpoint, std::array<float, NUM_OUTPUTS>& mover_probs,
                                      const CubeInfo& cube, const Strategy& strategy);
float fitted_checker_equity(const Board& mover_board, const CubeInfo& mover_cube,
                            float mover_cubeless, const FittedCubeVig& next,
                            bool settle_pass = false);
// Pre-roll no-double value of a search leaf. The checker anchor can come
// from the parent-selected network even when the vig uses the endpoint net.
float fitted_leaf_continuation(const Board& board, const std::array<float, NUM_OUTPUTS>& canonical,
                               const std::array<float, NUM_OUTPUTS>& reported, const CubeInfo& cube,
                               const Strategy& strategy, int& exact_outcome);

} // namespace bgbot
