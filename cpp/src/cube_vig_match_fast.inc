// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
// Included inside cube.cpp's anonymous namespace after award_equity().
namespace match_fast {

using namespace match_fast_weights;
using Hidden = std::array<float, hidden1>;

constexpr auto inverse_scale = [] {
    std::array<float, input_count> result{};
    for (int i = 0; i < input_count; ++i) result[i] = 1.f / scale[i];
    return result;
}();

inline float standardized(float value, int index) {
    return std::clamp((value - mean[index]) * inverse_scale[index], -6.f, 6.f);
}

// Keep the entire 96- or 48-unit layer in registers across input rows.
// Both layers' weights use the training export's input-major layout.
template<int Rows, std::size_t Columns>
inline void add_rows(std::array<float, Columns>& out, const float* values,
                     const float weights[][Columns]) {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    static_assert(Columns % 8 == 0);
    __m256 sums[Columns/8];
    for (int j = 0; j < Columns/8; ++j) sums[j] = _mm256_loadu_ps(out.data() + 8*j);
    for (int i = 0; i < Rows; ++i) {
        const auto x = _mm256_set1_ps(values[i]);
        for (int j = 0; j < Columns/8; ++j)
            sums[j] = _mm256_fmadd_ps(x, _mm256_loadu_ps(weights[i] + 8*j), sums[j]);
    }
    for (int j = 0; j < Columns/8; ++j) _mm256_storeu_ps(out.data() + 8*j, sums[j]);
#else
    for (int i = 0; i < Rows; ++i)
        for (std::size_t j = 0; j < Columns; ++j) out[j] += values[i] * weights[i][j];
#endif
}

// The first 16 features and the extended checker inputs are identical
// for all branches. Evaluate their contribution once for this position.
struct BoardInputs {
    Probabilities probs, next;
    float life;
    Hidden first;
};

BoardInputs board_inputs(const Board& board, const Probabilities& raw,
                        const CubeVigTactics& inputs, bool race, const ridge_detail::OutcomeLimits& limits) {
    const auto [roller_pips, other_pips] = pip_counts(board);
    const auto p = ridge_detail::bounded_probs(raw, limits);
    BoardInputs shared;
    shared.probs = p;
    shared.next = invert_probs(p);
    shared.life = cube_efficiency(raw, race, roller_pips, other_pips);
    std::copy_n(b1, hidden1, shared.first.begin());
    float features[] = {
        p[0], p[1], p[2], p[3], p[4], float(race), float(roller_pips), float(other_pips),
        float(board[25]), float(board[0]), float(limits.player_off), float(limits.opponent_off),
        inputs[6], inputs[32], inputs[9], inputs[35]
    };
    for (int i = 0; i < 16; ++i) features[i] = standardized(features[i], i);
    add_rows<16>(shared.first, features, w1);
    float tactical[input_count-36];
    for (int i = 36; i < input_count; ++i)
        tactical[i-36] = standardized(inputs[cube_tactical_index(extended_indices[i-36])], i);
    add_rows<input_count-36>(shared.first, tactical, w1+36);
    return shared;
}

// A search leaf visits several owners and stakes for the same board. A
// public evaluation uses caller storage so unrelated boards bypass the cache.
const BoardInputs& get_board_inputs(const Board& board, const Probabilities& raw,
                                    const CubeVigTactics& tactics, bool race,
                                    const ridge_detail::OutcomeLimits& limits, bool reuse,
                                    BoardInputs& local) {
    if (!reuse) {
        local = board_inputs(board, raw, tactics, race, limits);
        return local;
    }
    struct Entry {
        bool valid = false;
        Board board;
        Probabilities raw;
        BoardInputs inputs;
    };
    static thread_local Entry last;
    if (!last.valid || last.board != board || last.raw != raw) {
        last.inputs = board_inputs(board, raw, tactics, race, limits);
        last.board = board;
        last.raw = raw;
        last.valid = true;
    }
    return last.inputs;
}

// The same score and stake recur for every candidate in a search. The MET
// is immutable, so their normalized gammon / backgammon / four-point awards
// are constants. Full keys also cover uncommon long matches and large cubes.
struct Awards {
    int away1 = 0, away2 = 0, stake = 0;
    bool crawford = false;
    std::array<float, 4> won, lost;
};

const Awards& score_awards(const CubeInfo& cube) {
    thread_local std::array<Awards, 16> cache{};
    const auto& m = cube.match;
    unsigned hash = unsigned(m.away1) * 17u + unsigned(m.away2) * 7u + unsigned(cube.cube_value);
    auto& a = cache[hash % cache.size()];
    if (a.away1 != m.away1 || a.away2 != m.away2 || a.stake != cube.cube_value ||
        a.crawford != m.is_crawford) {
        a.away1 = m.away1;
        a.away2 = m.away2;
        a.stake = cube.cube_value;
        a.crawford = m.is_crawford;
        for (int i = 0; i < 4; ++i) {
            a.won[i] = award_equity(i+1, cube);
            a.lost[i] = award_equity(-(i+1), cube);
        }
    }
    return a;
}

float branch(const BoardInputs& board, const ridge_detail::OutcomeLimits& limits,
             const CubeInfo& cube, float anchor, const ridge_detail::EquityBounds& bounds) {
    const auto& a = score_awards(cube);
    const auto& p = board.probs;
    const float cl = std::clamp(cube_vig_cubeless(p, cube),
                                a.lost[static_cast<int>(limits.max_loss)-1],
                                a.won[static_cast<int>(limits.max_win)-1]);
    CubeInfo money = cube;
    money.match = {};
    money.jacoby = true;
    // Auxiliary next-roller Janowski features use ordinary take decisions.
    money.beaver = false;
    const float static_money = cl2cf(p, money, board.life);
    const float static_match = cl2cf(p, cube, board.life);
    const auto next_money = cube_decision_1ply(board.next, flip_cube_perspective(money), board.life);
    const auto next_match = cube_decision_1ply(board.next, flip_cube_perspective(cube), board.life);
    const float pass_money = -next_money.optimal_equity;
    const float pass_match = -next_match.optimal_equity;
    const float static_value = bounds.apply(anchor + static_match - static_money);
    const float pass_value = bounds.apply(anchor + pass_match - pass_money);
    const float stake = static_cast<float>(cube.cube_value);
    float features[] = {
        float(cube.owner == CubeOwner::CENTERED), float(cube.owner == CubeOwner::PLAYER),
        std::min(32.f, cube.match.away1/stake), std::min(32.f, cube.match.away2/stake),
        a.won[1], a.lost[1], a.won[2], a.lost[2], a.won[3], a.lost[3],
        cl, anchor, static_money, static_match, static_value,
        pass_money, pass_match, pass_value, next_money.equity_dt, next_match.equity_dt
    };
    for (int i = 0; i < 20; ++i) features[i] = standardized(features[i], i+16);
    Hidden first = board.first;
    add_rows<20>(first, features, w1+16);
    for (float& x : first) x = cube_vig_math::tanh(x);
    std::array<float, hidden2> second;
    std::copy_n(b2, hidden2, second.begin());
    add_rows<hidden1>(second, first.data(), w2);
    for (float& x : second) x = cube_vig_math::tanh(x);
    float residual = b3[0];
    for (int i = 0; i < hidden2; ++i) residual += second[i] * w3[i];
    return bounds.apply((use_pass ? pass_value : static_value) + residual);
}
} // namespace match_fast
