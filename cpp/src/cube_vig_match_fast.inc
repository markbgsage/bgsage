// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
// Included inside cube.cpp's anonymous namespace after award_equity().
// Predict one branch in its own stake's normalized units. The same network
// serves no-double and ordinary take. The caller supplies the shared encoding.
float distilled_match_branch(const Board& board, const std::array<float, NUM_OUTPUTS>& raw,
                             const float* extended, const CubeInfo& cube,
                             float anchor, float low, float high) {
    using namespace match_fast_weights;
    if (low == high) return low;
    const auto [roller_pips, other_pips] = pip_counts(board);
    const bool race = is_race(board);
    const float life = cube_efficiency(raw, race, roller_pips, other_pips);
    const auto limits = ridge_detail::outcome_limits(board, race);
    const auto p = ridge_detail::bounded_probs(raw, limits);
    const float cl = std::clamp(cube_vig_cubeless(p, cube), award_equity(-static_cast<int>(limits.max_loss), cube),
                                award_equity(static_cast<int>(limits.max_win), cube));
    CubeInfo money = cube;
    money.match = {};
    money.jacoby = true;
    // The auxiliary next-roller Janowski features use ordinary take decisions.
    // The trained unlimited anchor itself includes the beaver option.
    money.beaver = false;
    const float static_money = cl2cf(p, money, life);
    const float static_match = cl2cf(p, cube, life);
    const auto next = invert_probs(p);
    const auto next_money = cube_decision_1ply(next, flip_cube_perspective(money), life);
    const auto next_match = cube_decision_1ply(next, flip_cube_perspective(cube), life);
    const float pass_money = -next_money.optimal_equity;
    const float pass_match = -next_match.optimal_equity;
    const float static_value = std::clamp(anchor + static_match - static_money, low, high);
    const float pass_value = std::clamp(anchor + pass_match - pass_money, low, high);
    const float stake = static_cast<float>(cube.cube_value);
    std::array<float, input_count> features = {
        p[0], p[1], p[2], p[3], p[4], float(race), float(roller_pips), float(other_pips),
        float(board[25]), float(board[0]), float(limits.player_off), float(limits.opponent_off),
        extended[102], extended[224], extended[105], extended[227],
        float(cube.owner == CubeOwner::CENTERED), float(cube.owner == CubeOwner::PLAYER),
        std::min(32.f, cube.match.away1/stake), std::min(32.f, cube.match.away2/stake),
        award_equity(2, cube), award_equity(-2, cube), award_equity(3, cube), award_equity(-3, cube),
        award_equity(4, cube), award_equity(-4, cube), cl, anchor, static_money, static_match, static_value,
        pass_money, pass_match, pass_value, next_money.equity_dt, next_match.equity_dt
    };
    for (int i = 36; i < input_count; ++i) features[i] = extended[extended_indices[i-36]];
    std::array<float, hidden1> first;
    std::copy_n(b1, hidden1, first.begin());
    for (int i = 0; i < input_count; ++i) {
        const float z = std::clamp((features[i] - mean[i]) / scale[i], -6.f, 6.f);
        for (int j = 0; j < hidden1; ++j) first[j] += z * w1[i][j];
    }
    std::array<float, hidden2> second;
    std::copy_n(b2, hidden2, second.begin());
    for (int i = 0; i < hidden1; ++i) {
        const float value = std::tanh(first[i]);
        for (int j = 0; j < hidden2; ++j) second[j] += value * w2[i][j];
    }
    float residual = b3[0];
    for (int i = 0; i < hidden2; ++i) residual += std::tanh(second[i]) * w3[i];
    return std::clamp((use_pass ? pass_value : static_value) + residual, low, high);
}
